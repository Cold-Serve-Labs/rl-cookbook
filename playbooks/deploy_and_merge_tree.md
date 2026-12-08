---
doc_id: playbook-deploy-merge-tree
tier: T1:UNIV
arch: [ALL]
obj: [MERGE, SERVE]
stage: [MERGE, SERVE, EVAL]
last_verified: 2026-12-07
---

# Deploy & Merge Decision Tree (Architecture x Precision x VRAM)

On-grid quantization washout is governed by per-element `|delta| / grid_step` across adapted tensors, not solely by whether a model is MoE. Walk this tree before merging any LoRA into BF16, FP8, or GGUF weights.

## Visual Shipping Flowchart

```mermaid
flowchart TD
    S0["Unmerged Adapter Verified on Eval"] --> M0{"M0: Safetensors Keys and Config Valid?"}
    M0 -->|"No"| FIX_M0["Audit Keys, Norms, base_model_name_or_path"]
    FIX_M0 -->|"Retry <= 3"| M0
    FIX_M0 -->|"3 Misses"| STOP_M0["STOP: Escalate Export Bug"]
    M0 -->|"Yes"| RT{"M1: Serving Stack Supports Runtime LoRA?"}
    RT -->|"Yes and No VRAM Penalty"| SHIP_RT["Ship Runtime Unmerged --lora"]
    SHIP_RT --> EVAL
    RT -->|"No: Must Ship Merged Weights"| PREC{"M2: Target Format BF16 or GGUF?"}
    PREC -->|"BF16 (FP8 needs bespoke recipe)"| BF16_SR["Merge via BF16 Stochastic Rounding"]
    PREC -->|"Quantized GGUF or NVFP4"| VRAM{"M3: Extra 2.5-3.5 GiB Headroom?"}
    VRAM -->|"Yes"| HYB["Method 1: Hybrid F16-Body + F32-lm_head"]
    VRAM -->|"No: Tight Ceiling"| SMOOTH["Method 2: Smooth-BF16 FP32 Merge + Re-Quant"]
    SMOOTH --> KV["Write Native-BF16 attn_k/v as F16"]
    BF16_SR --> GATE{"M4: proj_kept in 0.90-1.10 and KL <= 1e-3?"}
    HYB --> GATE
    KV --> GATE
    GATE -->|"No"| T5["STOP: Route to T5 Quant Washout"]
    GATE -->|"Yes"| EVAL["Run 10-Call Pilot + Held-Out CI95"]
```

## Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | Ready to export trained LoRA | Verify unmerged adapter passes held-out eval + validity gate | Unmerged delta clears MDE | M0 | Do not merge a broken unmerged adapter |
| **M0** | Pre-merge tensor audit | Inspect `adapter_model.safetensors` keys/norms + `check_merge_retention` (G8) | Non-zero `lora_B`, non-null `base_model_name_or_path` | RT or FIX_M0 | Fix export config before merging |
| **FIX_M0** | Export config or tensor norm failure | Repair `adapter_config.json`, rank-doubling scale, or dead `lora_B` keys | Export audit passes under 3 tries | M0 or STOP_M0 | 3 misses -> `STOP_M0`: escalate export bug |
| **RT** | Runtime adapter option check | Check if target engine supports unmerged `--lora` within latency/VRAM budget | Supported cleanly without latency regression | SHIP_RT or PREC | Prefer `--lora` for no-shared-expert MoE `attn+MLP` |
| **SHIP_RT** | Unmerged `--lora` selected | Verify GGUF `--lora` parity against PEFT reference on 16 prompts | Logits parity & scale verified | EVAL | Never skip target-engine pilot on runtime `--lora` |
| **PREC** | Merged full-weight artifact required | Check target deployment dtype (`BF16` vs `Q2-Q8`/`IQ*`/`NVFP4`; note FP8 lacks validated SR recipe here) | Dtype classified | BF16_SR or VRAM | Never add deltas onto pre-quantized GGUF |
| **BF16_SR** | BF16 target checkpoint | Run `bf16_stochastic_round_merge` with distinct per-tensor seed | Per-tensor `proj_kept` in `[0.90, 1.10]` | GATE | Never use BF16 RTN on small deltas or between stages |
| **VRAM** | Quantized GGUF shipping | Compare base GGUF size + 3.5 GiB vs hard VRAM ceiling | Headroom available? | HYB or SMOOTH | Respect hard VRAM ceiling before quantizing |
| **HYB** | Ample VRAM headroom (Method 1) | Streaming Hybrid **`F16`-body + `F32`-`lm_head`** keeping untouched base tensors SHA-256 exact | `min cos_delta >= 0.98` & fits VRAM budget | GATE | Never use `Q8_0` `lm_head` on-quant (erases 98.3%); reserve `Q8_0` head for Method 2 |
| **SMOOTH** | Tight VRAM ceiling (Method 2) | Merge `delta` in `FP32` onto unquantized smooth `BF16`, then fresh `libggml` re-quant (`min-Q6_K` small-delta body, `Q8_0` `lm_head`) | Zero artificial dithering applied | KV | Never add artificial random noise on smooth BF16 |
| **KV** | Native-BF16 attention K/V audit | Check GGUF dtypes for native-BF16 `attn_k` / `attn_v` tensors | Convert adapted native-BF16 `attn_k/v` to `F16` (+0 bytes) | GATE | Skipping `F16` hits BF16 RTN grid-lock (0.41-0.64) |
| **GATE** | Post-merge survival & parity gate | Run `check_merge_survival` (`mode="hybrid_exact"` vs `"stochastic_round"`/`"smooth_requant"`) + G8 parity + 16-row logits KL | `proj_kept in [0.90, 1.10]` (`proj_kept / alpha` for WiSE-FT `alpha < 1`), `KL <= 1e-3` | EVAL or T5 | Fail-closed -> `playbooks/triage/T5_quant_washout.md` |
| **EVAL** | Final shipping verification | Run 10-call target-engine morphology pilot + held-out powered eval + optional `WiSE-FT` sweep | Validity gate green + CI95 passes | DONE | If OOD regresses mildly, sweep `merge_scale` `{0.25..1.0}` |

## Architecture x Precision Quick Matrix

| Architecture Class | Safe LoRA Target (Standalone GGUF) | Safe LoRA Target (BF16 SR / `--lora`) | Special Merge Constraint |
|---|---|---|---|
| `DENSE` | All adapted linears via Hybrid `F16`+`F32` or Smooth-BF16 + `F16` K/V | All adapted linears via BF16 SR | `F32` `lm_head` for Method 1; `Q8_0` min for Method 2 |
| `MOE_SHARED` | `full_attn + linear_attn + shared_expert` | `full_attn + linear_attn + shared_expert` | Never merge small routed-expert deltas into GGUF |
| `MOE_NOSHARED` | `attn`-only (`r=16-32`) via Hybrid `F16`+`F32` or Smooth-BF16 | `attn + MLP` via runtime `--lora` or BF16 SR | Routed experts lose 99.0-99.8% `proj_kept` (`Q8_0`) and collapse to `cos_delta 0.0015` (`NVFP4`) |
| `DELTANET` | Linear-attn + full-attn via Hybrid `F16`+`F32` or Smooth-BF16 | Linear-attn + full-attn via BF16 SR | Keep 1D `A_log`/`dt_bias`/`conv1d` frozen in FP32/F16 |
| `LOOPED` | Coda + bounded core via Hybrid `F16`+`F32` or Smooth-BF16 | Coda + bounded core via BF16 SR | Check per-layer energy before scaling merge alpha |

## Executable Commands
```bash
# Verify stochastic rounding + merge survival + G8 guard self-tests
python3 scripts/verify_pipeline.py --self-test

# Run integrated G8 guard against your merge trace directory (guard_merge_retention.json)
python3 scripts/verify_pipeline.py --trace-dir <merge_trace_dir> --required-guards G8
```
