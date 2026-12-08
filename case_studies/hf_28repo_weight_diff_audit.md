---
doc_id: case-study-hf-28repo-audit
tier: T3:RUN
arch: [DENSE, MOE_SHARED, MOE_NOSHARED, DELTANET, LOOPED]
obj: [SFT, MERGE, EVAL]
stage: [EVAL, DEBUG]
last_verified: 2026-12-07
---

# Case Study — 28-Repo Hugging Face Forensic Weight-Diff Audit

> **Non-normative Tier 3 (`T3:RUN`) empirical dossier.** Architecture rules derived from this audit live in `architectures/{dense,moe_shared_expert,moe_no_shared_expert,hybrid_linear_attn,looped_core}.md` and `core/05_merging_and_precision.md`.
>
> **Methodological caveat (snapshot 2026-12-06):** All third-party Hugging Face weight-diff entries below are point-in-time automated HTTP-Range tensor-norm and SVD-rank measurements taken on public snapshots as of `2026-12-06`, unverified by the respective repository authors. Structural characterizations (e.g., low-rank SVD signature, zero-norm `lora_B` tensors, or PEFT substring patterns) report observed tensor math on that snapshot and do not assert author intent; repositories may have been updated since this date.

**Scope (`FACT-HF-28REPO-AUDIT`, `n=28` repos, 30 total diff records including 2 stage-to-stage deltas):** Direct HTTP `Range` safetensors fetches across `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen3.8-27B`, and `thinkingmachines/Inkling-2-Mini` with zero full-model downloads, exact `NVFP4`/`MXFP8` dequantization, and `192x256` SVD spectral rank probes.

![28-Repo Hugging Face Empirical Weight-Diff Map](../assets/fig03_28repo_hf_weight_diff_map.png)

---

<a id="cross-family-summary"></a>
## 1. Cross-Family Summary of Actually Trained Modules

| Architecture Family | Repos (Diffs) | Routed MoE Experts | MLP / Shared Expert | Linear Attention (`DeltaNet`) | Core Full Attention | Norms, `embed`, `visual`, `mtp` | `lm_head` / `unembed` |
|---|---:|---|---|---|---|---|---|
| `Qwen4-35B-A3B` (40L, 256 routed + 1 shared) | 11 (+1 stage; 8 SFT/LoRA) | **0/8 SFT/LoRA** *(only rank-2 abliteration touched `down_proj`)* | `mlp.shared_expert` (5/8) | Split 3 ways: all 5 projs (`soyaakinohara`, `jamesarslan`, `Rhein` LoRA), partial (`HanaLLM`, `krush420`), or 0 (`Sypher760`, `Rhein` QSA) | 7/8 (`LPFchan` `lm_head`-only); `index_qk_proj` **0% active** | **100% frozen (0/11)** *(1 `modules_to_save` on `ple.*` + routers)* | 2/8: `LPFchan` (`r=29`, `lm_head`-only), `soyaakinohara` (`rel=0.035`) |
| `Qwen3.8-27B` (64L: 48 DeltaNet + 16 full, dense MLP) | 8 (+1 stage; 6 SFT/RL) | N/A (dense MLP hybrid) | All `gate/up/down` (6/6) | Split 3 ways: all 5 projs (`nerkyor` x2, `TeichAI`), `out_proj` only (`Jackrong` `r=64`), or 0 (`ukisai`, `harness-hub`) | All 4 (6/6) | **100% frozen** across 7/7 standard repos *(only `DavidAU` Cold-Fusion touched all 26/26 families)* | 0/6 SFT/RL *(only `DavidAU`)* |
| `Inkling-2-Mini` (24L 3x looped, 128 routed, `NVFP4` L0–19) | 9 (5 SFT/LoRA + merged/ablit) | 2/5 SFT/LoRA (`ccore` `r=16`, `nokeepai`); L0–19 `NVFP4` frozen in `Jackrong`, `harness-hub`, `AtomicChat`, `DavidAU` | No dense shared expert | N/A (looped `controllers.*`, `attn_res`, `sconv` **0/9 trained (9/9 frozen)**) | 5/5: `wq/wk/wv/wo` + `gate_attn` (`Jackrong`) + `wr_du` (`ccore`, `nokeepai`) | **100% frozen (0/9)** (`mlp.gate` 0/9 trained / 9/9 frozen) | 1/5 (`ccore` only, `rel=0.0110`) |

---

<a id="forensic-catches"></a>
## 2. Four Observed Weight-Diff Catches (Audit Tensors Directly, Not Config Alone)

1. **Zero-norm exported LoRA tensors:** In the `2026-12-06` snapshot, both `RheinIndustries/Qwen4-35B-A3B-EuroPolyglot-QSA-Shared-PLE` and `EuroPolyglot-LoRA` list `index_qk_proj` in `adapter_config.json` and save 10 layers of LoRA tensors for it, while every inspected `lora_B` tensor measured identically `0.00000`.
2. **PEFT substring-match pattern on DeltaNet:** In the `2026-12-06` snapshot, `Jackrong/Qwopus3.8-27B-Flash` (`r=64` merged LoRA, sharp 3.7–5.7x SVD cliff at `k=64`) showed non-zero deltas on `q/k/v/o_proj`, `gate/up/down_proj`, and `deltanet.out_proj`, while the four DeltaNet input projections (`in_proj_{qkv,z,a,b}`) measured `0.00000` — consistent with a PEFT `"out_proj"` substring match. Freezing norms, DeltaNet 1D params, `embed`, `lm_head`, and `mtp` coincided with the model card's reported **80.7%** native MTP acceptance without retraining MTP.
3. **Low-rank directional signatures & stage-delta decomposition via SVD:**
   - In the `2026-12-06` snapshot, `DavidAU`'s `Inkling-2-Mini-...-50X-V2-AGI` left all 24 layers of MoE experts `cos = 1.00000` unchanged after BF16 upcast and concentrated its delta on mid-layer `wo_ud` at **rank ~3** (`r95=2, r99=3`) — a tensor signature consistent with low-rank directional abliteration rather than broad SFT.
   - `nerkyor/EfficientThink-SimPO` showed residual-stream spikes (`rel = 0.024–0.025` on `o_proj`/`deltanet.out_proj` and `0.015` on L48 `down_proj` — `~137x` its `0.00018` `q_proj` max and `~40–137x` its `0.00018–0.00062` SFT deltas); differencing stage-2 `Coder390` against `EfficientThink-SimPO` cancelled that base spike and exposed uniform `0.0008–0.0032` SFT+RLOO updates across all 12 linear families.
4. **Dequantize `NVFP4`/`MXFP8` before diffing:** Raw byte diffs on `Jackrong/Inkling-2-Mini-DSFlash` false-positive on `+0.0` vs `-0.0` sign-bit repacks inside `U8` payloads; proper dequantization showed L0–19 `NVFP4` experts measured exact **`0.000000` unchanged** (`cos = 1.00000`), with a `0.00122` delta on L23 `MXFP8`.
