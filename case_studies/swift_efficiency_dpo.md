---
doc_id: case-study-swift-efficiency-dpo
tier: T3:RUN
arch: [MOE_NOSHARED, LOOPED]
obj: [DPO, MERGE, SERVE]
stage: [DATA, TRAIN, MERGE, EVAL]
last_verified: 2026-12-07
---

# Case Study — Pivot-Window Efficiency DPO & Universal `Q8_0` Washout (`Swift` on `Inkling-2-Mini`)

> **Non-normative Tier 3 (`T3:RUN`) empirical dossier.** Universal rules live in `core/04_rlvr_and_multiturn.md` and `core/05_merging_and_precision.md`. Note: Cold-Serve's `Swift` adapter on `Inkling-2-Mini` is distinct from the external `ukisai/Swift` checkpoint referenced below.

---

<a id="pivot-window-results"></a>
## 1. Surgical Pivot-Window Attention-Only DPO (`FACT-PIVOT-WINDOW-DPO`)

### Mechanism & External Literature Context
Backtrack-site studies (arXiv:2606.00206, arXiv:2512.12895, arXiv:2612.04220 — unverified preprints) report that verbose overthinking, BF16 rumination, and 4-bit loops share the same low-margin pivot triggers (`"Wait"`, `"Hold on"`, `"Actually"`, `"Let me double-check"`):
- External `Safasfly/Swiftfly` (`Qwen4-35B-A3B`, `UD-IQ3_S`) reported cutting mean think -38.9% (median -59.2%), overthink loops -58.5%, 8k caps -48.3% (`89 -> 46`), and net accuracy +4.2 pp (`LCB +12.0 pp`) — after discovering that naive `(short_correct > long_correct)` pairs dropped `AIME25 -10 pp` and `xhigh GPQA -14 pp` until balanced with anti-shortcut `(careful_correct > rushed_wrong)` pairs.
- External `ukisai/Swift` reported that banning even one math token in a loop-penalty list cost `-4.7 pp` on `AIME26` and aggressive pruning collapsed `MRCR 512K / 1M` to 28% / 33%.
- External `nerkyor EfficientThink` (asymmetric wrong-only RLOO: `+1.05` short-correct, `+1.00` long-correct, `-0.2..-0.9` wrong, `-1.0` empty) and `caveling-2-mini` difficulty-gated `OPCD` (arXiv:2602.12275, unverified preprint: -42.6% think, 0.2% max loop, `MRCR 1M +11.9 pp`) confirmed preserving long-correct reasoning on hard/long-context prompts.

### Cold-Serve `Swift` Ablations & Measured Results (`Inkling-2-Mini`, `r=32`, 144 `attn`-Only Modules)
- **Full-span `<think>` LN-DPO failed:** Stalled at `val_acc = 50%` because ~98% of chosen/rejected tokens are identical math steps, diluting 2–5 pivot tokens ~100x.
- **Trailing tag & narrow-window traps:** Non-zero `r_w = 1.0` on trailing closing tags penalized closing `<think>`; ultra-narrow `tail_win = 0` (3 tokens) over-concentrated gradients 10x and overshot (`vdr = +0.0316`).
- **Verified pivot-window recipe:** Hard-zero `r_w` on trailing `<|end_message|><|message_model|>` + final 12 body tokens; weight pure pivot phrases at `2.0` + 12 following tokens at `1.0` (mean 22.6 weighted tokens = 3.6%, 36 zero-conflict pairs `r_hits >= 1, c_hits == 0`, `lr = 3.5e-5`, `beta = 5.0`, 24 steps).
- **Measured evaluation (`n=50` `xhigh` GSM8K + MATH-500 L3–5; `n=541` `IFEval-541`):**
  - Token & pivot reduction: **598.5 vs 807.7 tokens (-25.9%)**, **0.42 vs 0.92 pivots (-54.3%)**, 1 vs 2 cutoffs.
  - Math accuracy (`n=50`, `K=1`): 84.0% vs 80.0% (+4.0 pp = 2 items — **directional only**, inside `n=50` MDE).
  - General instruction following (`IFEval-541`, `n=541`): **90.02% (+2.77 pp vs Base 87.25%)**; 3D Three.js pagoda and animated pelican-on-bicycle OOD probes passed 100%.

---

<a id="quant-survival"></a>
## 2. Universal On-Grid Quantization Washout Table (`FACT-QUANT-WASHOUT-UNIV`)

Auditing live `libggml-base.so` merges across both **attention-only `Swift`** (`144` BF16 attention tensors, `74.66 MB`, median `rel_dw = 0.00059`) and **`all-linear` `Mimic-Wilde` / `Mimic-Twain`** (`432` BF16 tensors, `1.36 GiB`, 95.2% of squared energy in 72 batched routed MoE expert tensors — 80.0% `L0..19 NVFP4` + 15.1% `L20..23 Q8_0` = 95.1% from rounded components vs. 95.2% unrounded total — plus 4.8% attention `Q8_0`) demonstrated that on-grid washout obeys **`|Delta_ij| / grid_step`** across both attention-only and routed-MoE adapters — not MoE routed experts alone:

![MoE and Attention-Only Quantization Washout Across NVFP4, Q8_0, and F16](../assets/fig01_moe_quant_washout.png)

| Adapter & Tensor Examined | Relative Delta `\|\|DeltaW\|\|/\|\|W\|\|` | Target Quant | `proj_kept` | `cos_delta` (`rho`) | Verdict |
|---|---:|---|---:|---:|---|
| `Mimic-Twain` (`L00–19` routed experts, `r=32`) | 0.00080 | RTN `NVFP4` | — | **0.0015** (directional collapse) | Total washout |
| `Mimic-Twain` (`L20–23` routed experts, `r=32`) | 0.00080 | `Q8_0` (on-quant) | — | **0.0446** (directional collapse) | Total washout |
| `Mimic-Wilde` (`L20 ffn_down_exps[0]`, expert 0) | 0.00019–0.00032 | `Q8_0` (on-quant) | **0.0024** (99.8% lost) | +0.014 (0.0142 full) | Total washout |
| `Mimic-Wilde` (`L12 mlp_w2[0]`, expert 0) | 0.00019–0.00032 | `Q8_0` (on-quant) | **0.0104** (99.0% lost) | +0.031 (0.1049 full) | Total washout |
| `Mimic-Wilde` (`L0 w2` / `L0–12 attn_q`, full) | 0.0003 / 0.0011 | `Q8_0` (on-quant) | — | 0.1059 / 0.0688–0.0760 | Severe directional washout |
| `Mimic-Wilde` (`L12 mlp_w2[0]` / `L20 down[0]`) | 0.00019–0.00032 | `F16` | 0.909 / 0.753 | +0.864 / +0.745 (0.737–0.986 full) | Preserved |
| **Attention-only `Swift`** (144 attn tensors) | **0.00059** (median) | **`Q8_0` (on-quant)** | **0.0251 (97.5% lost)** | **+0.0547** | **Total washout** |
| **Attention-only `Swift`** (144 attn tensors) | **0.00059** (median) | **Hybrid `F16` (+603.8 MB)** | **1.0000** | **0.9429–0.9985** | **Exact survival** |
| `Mimic-Human` (`lm_head`-only `r=64`, large delta) | 0.0105 (1.05%) | `Q8_0` / `Q6_K` | — | 0.999987 / 0.999850 *(full-W cos)* | Large delta clears grid |

**Deployment notes:**
- Standalone `attn`-only Hybrid `F16` fused cleanly into `11.38 GiB` (`IQ3_S`) or `16.98 GiB` (`UD-Q4_K_XL`); adding `lm_head` (145 BF16 tensors, 99.5 MB) merged losslessly on CPU in ~5.5s into a `17.6 GB` native `NVFP4` GGUF.
- For `all-linear` `Mimic-Wilde` / `Mimic-Twain`, mainline `llama.cpp b12973+` ran 3D MoE runtime `F16` `--lora` via `build_lora_mm_id` at `min cos_delta = 0.999995` (converting 432 PEFT BF16 tensors [1.36 GiB] into 384 `F16` GGUF tensors [1.51 GiB] because 24 `gate`/`up` layers share one fused `lora_A`).
