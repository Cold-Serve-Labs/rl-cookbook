---
name: rl-merge-quant
description: "Gate LoRA merging, BF16 stochastic rounding vs RTN, smooth-BF16 GGUF re-quantization splicing, native-BF16 attention K/V F16 promotion, WiSE-FT merge-scale sweeps, and runtime --lora fallbacks using proj_kept, cos_delta, and G8 export parity checks."
license: Apache-2.0
doc_id: skill-rl-merge-quant
tier: T1:UNIV
arch: [ALL]
obj: [MERGE, SERVE]
stage: [MERGE, SERVE, EVAL]
last_verified: 2026-12-07
---

# Sub-Skill: `rl-merge-quant` (LoRA Merge, BF16 Stochastic Rounding & GGUF Shipping Gate)

Prevent silent adapter erasure when exporting LoRA weights into BF16, FP8, or low-bit GGUF formats. Measure amplitude survival (`proj_kept`) separately from directional purity (`cos_delta`) before shipping any weight file.

## Use When
- Merging a trained LoRA adapter into a BF16 or FP8 base checkpoint.
- Producing a standalone quantized GGUF (`Q2-Q8`, `IQ*`) or `NVFP4` model containing a post-trained adapter.
- Choosing between runtime `--lora`, hybrid `F16+F32` promotion, and smooth-BF16 fresh re-quantization under a VRAM ceiling.
- Running a post-hoc `WiSE-FT` merge-scale sweep (`{0.25, 0.50, 0.75, 1.0}`) to recover a Pareto frontier.

## Do NOT Use When
- You are still setting up training masks, rewards, or preflight checks -> use `skills/rl-preflight/SKILL.md`.
- The unmerged adapter already failed during training or unmerged eval -> use `skills/rl-debug/SKILL.md`.

## Inputs to Gather First
1. **Actual Adapter Tensors:** Inspect `adapter_model.safetensors` keys, tensor shapes, and Frobenius norms directly (never trust `adapter_config.json` `target_modules` alone).
2. **Architecture & Adapted Families:** Confirm whether routed experts, shared experts, attention, DeltaNet projections, or `lm_head` carry deltas (`#dense`, `#moe_shared`, `#moe_noshared`, `#deltanet`, `#looped`).
3. **Target Serving Stack & VRAM Budget:** Exact engine (`llama.cpp`, `vLLM`, `SGLang`, PyTorch), target precision (`BF16`, `FP8`, `Q4/Q6/Q8/IQ*`), and maximum model GiB.
4. **Update Magnitude (`|delta| / grid_step`):** Estimate per-element delta vs target format ULP (typical 30-50 step DPO/RL deltas have `||dW||/||W|| ~ 1.5e-4 to 4e-4`, sitting inside BF16's half-ULP dead zone).
5. **Scoped Rules Lookup:**
   ```bash
   python3 scripts/rlc.py build
   python3 scripts/rlc.py search "stochastic rounding proj_kept" --arch <ARCH> --obj MERGE --layer L1,L2 --max-bytes 4000
   ```

## Step 1 — Audit Adapter Metadata & Unmerged Baseline (`G8`)

Before touching base weights, verify the adapter itself is intact and matches the unmerged evaluation baseline:
- Assert `adapter_config.json` has a non-empty `base_model_name_or_path` and accurate `target_modules` matching `adapter_model.safetensors`.
- Assert adapted `lora_B` tensors are non-zero and exact tensor count matches expectation.
- Record unmerged FP32/BF16 reference logits on 16 fixed calibration prompts so export parity can be verified.

## Step 2 — Select the Shipping Path (`playbooks/deploy_and_merge_tree.md`)

Walk `playbooks/deploy_and_merge_tree.md` strictly by precision and VRAM budget:

| Shipping Scenario | Required Path | Key Mechanism / Guard |
|---|---|---|
| Serving engine supports runtime `--lora` cleanly | **Runtime `--lora`** (unmerged FP16/FP32 adapter) | Zero quantization washout; preferred for no-shared-expert MoE `attn+MLP` fact flips |
| Native `BF16` full-weight serving (FP8 SR unvalidated in our lab; merge to BF16/FP16 first or verify end-to-end) | **BF16 Stochastic Rounding Merge** (`bf16_stochastic_round_merge`) | Unbiased FP32 -> BF16 rounding with distinct per-tensor seed; preserves ~99-100% `proj_kept` vs 16-49% under RTN; pair with logits KL check |
| Quantized GGUF with `+2.5-3.5 GiB` VRAM headroom | **Hybrid `F16`-body + `F32`-`lm_head` Promotion** | Keeps adapted body tensors in `F16` and `lm_head` in `F32` (never `Q8_0` `lm_head` here) while untouched base routed experts remain byte-exact |
| Quantized GGUF with tight VRAM ceiling | **Smooth-BF16 Merge + Fresh Re-Quantization** (`min-Q6_K` body, `Q8_0` `lm_head`, native-BF16 `attn_k/v` written as `F16`) | Natural BF16 weight dithering preserves `proj_kept >= 0.96`; reserving `Q8_0` `lm_head` for smooth-BF16 fresh re-quant and writing native-BF16 `attn_k/v` as `F16` (+0 bytes) breaks grid-lock |

## Step 3 — Measure `proj_kept` Separately From `cos_delta`

Never use `cos_delta` alone after fresh re-quantization: fresh quantization from smooth BF16 adds zero-mean quantization noise that reduces `cos_delta` even when the macroscopic directional update is 100% intact (`proj_kept ~ 1.0`). Conversely, on-grid RTN erasure collapses `proj_kept` directly.

Use the zero-dependency functions in `scripts/verify_pipeline.py` and `scripts/rl_runtime_guard.py`:

```python
import numpy as np
from scripts.verify_pipeline import (
    bf16_stochastic_round_merge,
    check_kl_divergence,
    check_merge_survival,
)
from scripts.rl_runtime_guard import check_merge_retention, GuardSession

def _to_f32_np(tensor_or_arr):
    """Safely convert Torch BF16/CUDA tensors or NumPy arrays to CPU float32 NumPy."""
    if hasattr(tensor_or_arr, "detach"):
        return tensor_or_arr.detach().float().cpu().numpy()
    return np.asarray(tensor_or_arr, dtype=np.float32)

# 1. Merge EVERY adapted tensor according to target path:
#    - Hybrid F16/F32 path (is_hybrid_f16=True): exact FP32 addition -> F16 body / F32 lm_head
#    - BF16 merge path (is_hybrid_f16=False): unbiased BF16 stochastic rounding with distinct per-tensor seed
#    (merge_scale = alpha in (0, 1] for WiSE-FT shrinkage; 1.0 for unscaled merge)
merged_weights = {}
worst_proj_kept = float("inf")
for tensor_idx, (name, base_w) in enumerate(adapted_base_weights.items()):
    base_f32 = _to_f32_np(base_w)
    delta_f32 = _to_f32_np(delta_weights[name])
    if is_hybrid_f16:
        out_dtype = np.float32 if "lm_head" in name or "output.weight" in name else np.float16
        merged_w = (base_f32 + merge_scale * delta_f32).astype(out_dtype)
        check_mode = "hybrid_exact"
    else:
        merged_w = bf16_stochastic_round_merge(base_f32, merge_scale * delta_f32, seed=tensor_idx)
        check_mode = "stochastic_round"
    merged_weights[name] = merged_w
    delta_after = _to_f32_np(merged_w) - base_f32

    # 2. Check amplitude survival (proj_kept / merge_scale in [0.90, 1.10])
    #    mode="hybrid_exact" (default min_cos_delta=0.985) vs "stochastic_round" / "smooth_requant" (0.05)
    surv = check_merge_survival(
        delta_f32,
        delta_after,
        mode=check_mode,
        min_proj_kept=0.90,
        max_proj_kept=1.10,
        merge_scale=merge_scale,
    )
    if not surv.passed:
        raise RuntimeError(f"{name}: {surv.message}")
    worst_proj_kept = min(worst_proj_kept, surv.metrics["proj_kept"])

# 3. For BF16 SR or quantized exports, assert 16-row logits KL <= 1e-3 (use max_abs_diff <= 1e-4 only on lossless FP32 exports)
kl_res = check_kl_divergence(ref_logprobs_16, exp_logprobs_16, max_kl=1e-3)
if not kl_res.passed:
    raise RuntimeError(kl_res.message)

# 4. Fail-closed G8 receipt across all adapted tensors + adapter_config
with GuardSession(run_dir) as session:
    check_merge_retention(
        base_weights=adapted_base_weights,
        merged_weights=merged_weights,
        delta_weights=delta_weights,
        min_retention=0.90,
        max_retention=1.10,
        merge_scale=merge_scale,
        expected_tensor_count=expected_n,
        actual_tensor_count=len(merged_weights),
        adapter_config=adapter_config_path,
        session=session,
    )
```

Verify the self-test and trace guard pass locally:

```bash
python3 scripts/verify_pipeline.py --self-test
python3 scripts/verify_pipeline.py --trace-dir <merge_trace_dir> --required-guards G8
```

## Step 4 — Post-Hoc `WiSE-FT` Sweep, Morphology Pilot & Held-Out Ship Gate

1. **`WiSE-FT` Scale Sweep (Cheap Zero-Retrain Tuning):** Because KL from base scales roughly as `alpha^2`, sweep `merge_scale` across `{0.25, 0.50, 0.75, 1.0}` on a dedicated **checkpoint-selection split** (never the final report split) whenever full 1.0 scale shows mild OOD drift.
2. **Parity Gate:** Require per-tensor `proj_kept in [0.90, 1.10]` (`proj_kept / alpha in [0.90, 1.10]` for WiSE-FT) across all adapted tensors AND 16-row logits KL `<= 1e-3` via `check_kl_divergence` (use exact `max_abs_diff <= 1e-4` strictly on lossless/FP32 exports).
3. **Target-Engine Morphology Pilot (10 calls):** Run 10 prompts directly on the shipped GGUF/serving engine to verify quantization did not awaken verbatim loops (4-bit quantization can increase loop incidence relative to BF16 on hybrid MoEs; directional 14/60 vs 8/60 in pilot).
4. **Validity-First Powered Held-Out Eval:** Verify `validity_gate` (`empty_rate`, `trunc_rate`, `format_valid_rate`) and paired bootstrap 95% CI on `n >= 60` (`K >= 8-16`) before promoting the artifact.

## Hard Anti-Patterns (Never Do These)
- **NEVER** RTN-merge a prior LoRA into a BF16 base between sequential training stages; stack frozen prior adapters as unmerged PEFT layers instead.
- **NEVER** add small deltas onto an already-quantized GGUF (`Q2-Q8` / `NVFP4`) and re-quantize (on-grid dead zone erases 58%–87% of sub-8-bit body `proj_kept` and 97.5%–99.8% of small-delta `Q8_0` `proj_kept`; `FACT-GGUF-SMOOTH-REQUANT`, `FACT-QUANT-WASHOUT-UNIV`).
- **NEVER** add artificial random noise dithering on top of smooth BF16 before re-quantizing (hurts SNR by 3.1-3.5 dB).
- **NEVER** write native-BF16 attention K/V tensors back as BF16 via RTN during GGUF splicing; store them as `F16` (+0 bytes).
- **NEVER** skip `proj_kept` when `cos_delta` looks noisy or skip G8 parity when `proj_kept` looks high.

## Failure Handoff
If `proj_kept` falls outside `[0.90, 1.10]` (`proj_kept / alpha` for WiSE-FT), logits KL exceeds `1e-3`, or post-merge eval drops despite clean unmerged eval, jump directly to `playbooks/triage/T5_quant_washout.md` (or run `python3 scripts/rlc.py triage --symptom quant_washout`).
