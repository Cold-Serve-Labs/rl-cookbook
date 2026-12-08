---
doc_id: core-05-merging-precision
tier: T1:UNIV
arch: [ALL]
obj: [MERGE, SERVE]
stage: [MERGE, PREFLIGHT, EVAL]
preconditions: ["Base weights and LoRA adapter tensors accessible", "Target deployment precision or GGUF budget specified"]
last_verified: 2026-12-07
---

# Core 05 — Merging, Precision Survival & Quantization Arithmetic

## 1. Crux & Routing
- **Crux:** Preserve small LoRA updates across BF16 merges and quantized GGUF exports by matching element-wise delta magnitude `|Delta_ij|` against the target numeric grid.
- **Read when:** Merging any LoRA into BF16/FP8, converting adapters into standalone quantized GGUFs, stacking multi-stage adapters, or auditing adapter `safetensors` before release.
- **Skip when:** Serving unmerged FP32 adapters with zero merging or quantization.
- **Rule IDs:** `RLC-040` .. `RLC-046`

---

## 2. Mental Model & Invariants

### 2.1 Metric Definitions & Empirical Validation (`proj_kept` vs. `cos_delta`)
Never evaluate adapter merge survival using full-weight cosine `cos(W + Delta, Q(W + Delta))` because `||W||_F >> ||Delta||_F` masks total adapter erasure behind `0.9999+`. Always measure **two distinct delta-level quantities strictly over adapted tensors** (`FACT-QUANT-WASHOUT-UNIV`):
$$\text{proj\_kept} = \frac{\langle\, Q(W + \Delta) - Q(W),\;\; \Delta \,\rangle}{\|\Delta\|_F^2}, \qquad \cos_{\Delta} = \rho = \frac{\langle\, Q(W + \Delta) - Q(W),\;\; \Delta \,\rangle}{\|Q(W + \Delta) - Q(W)\|_F \,\|\Delta\|_F}$$
- **Signed projection retention (`proj_kept`):** Measures whether the **amplitude** of `Delta` survives along its intended direction (1.00 = unbiased survival; 0.00 = snapped back onto `Q(W)`). Under unbiased stochastic rounding or smooth-BF16 fresh re-quantization, zero-mean rounding noise cancels in expectation so `proj_kept ~ 1.00` even when noise lowers `cos_delta`.
- **Delta cosine similarity (`cos_delta` / `rho`):** Measures **directional signal-to-noise purity** of `Q(W + Delta) - Q(W)` against quantization noise (1.00 = collinear and noise-free). When merging onto an already-quantized base where `Q(W) = W`, the difference reduces to `Q(W + Delta) - W`.

![Universal On-Grid Quantization Washout Across NVFP4, Q8_0, and F16](../assets/fig01_moe_quant_washout.png)

### 2.2 Universal On-Grid Quantization Washout (`|Delta_ij| / grid_step`)
On-grid washout is a universal arithmetic law governed by **`|Delta_ij| / grid_step`**, not an MoE-only phenomenon (`FACT-QUANT-WASHOUT-UNIV`, arXiv:2609.04526 — unverified preprint; current local measurements cover MoE routed and attention-only adapters, with dense/DeltaNet cross-validation still pending):
- Whenever you add a small delta `Delta` to an **already-quantized** weight `W_quant` sitting directly on a discrete code plane (`Q4`, `Q8_0`, `NVFP4`) and re-quantize, any element satisfying `|Delta_ij| < 0.5 * grid_step` snaps right back to `W_quant`.
- Across small-delta routed MoE adapters (`rel_dw ~ 2–8e-4`, ~25x smaller than `Q8_0`'s ~0.8% step), on-grid `Q8_0` and `NVFP4` re-quantization erase nearly the entire adapter (`proj_kept` down to `<0.01`, `cos_delta` `0.0015–0.106`; [efficiency DPO case study](../case_studies/swift_efficiency_dpo.md#quant-survival)).
- Critically, even an **attention-only** small-delta adapter (`rel_dw = 5.9e-4`) lost **97.5%** of its amplitude (`proj_kept = 0.0251`) under on-grid `Q8_0` re-quantization, while Hybrid `F16` retained `proj_kept = 1.0000`. Conversely, large-delta updates (`rel_dw >= 0.01`) clear `Q8_0` cleanly.

### 2.3 Per-Element BF16 Half-ULP Dead Zone vs. Unbiased Stochastic Rounding
Even with zero integer quantization, standard BF16 round-to-nearest (`(W + Delta).to(torch.bfloat16)`) silently erases small LoRA adapters (`FACT-BF16-SR-01`):
- BF16 carries only 7 mantissa bits: the relative ULP of each element `W_ij` is `2^-8` to `2^-7` (0.39%–0.78% of `|W_ij|`), so the **per-element half-ULP dead zone** is `0.20%–0.39%` of `|W_ij|`.
- Because this threshold acts **per element** (relative to each `|W_ij|`, not the global tensor norm ratio `||DeltaW||_F / ||W||_F`), small LoRAs lose 51–84% of their projection under RTN rather than 100%, as only the tail of elements with small `|W_ij|` or large `|Delta_ij|` crosses a BF16 step. Larger adapters still lose ~16–17% (see [multilingual KL case study](../case_studies/qwen4_multilingual_kl.md#bf16-merge)).
- **Unbiased BF16 Stochastic Rounding (`bf16_stochastic_round_merge`):** Adding uniform 16-bit integer noise `[0, 65535]` to the 16 truncated FP32 mantissa bits before masking (`& ~0xFFFF`, preserving `NaN`/`Inf` payloads and using a distinct deterministic seed per tensor) makes `E[SR(W + Delta)] = W + Delta` exactly, lifting `proj_kept` into `[0.99, 1.01]`.
- **Stochastic-rounding variance & FP8 caveat:** Because SR adds zero-mean Bernoulli rounding variance $r(\mathrm{ULP} - r)$ per element, where $r = (W + \Delta) \bmod \mathrm{ULP} \in [0, \mathrm{ULP})$ (valid for all signs and magnitudes of $\Delta$, lowering per-tensor `cos_delta`), **always pair `proj_kept` with a 16-row logits KL / held-out parity gate** rather than gating on `proj_kept` alone. FP8 SR merging is unvalidated in our lab; merge into BF16/FP16 first or verify any bespoke FP8 merge explicitly with `check_merge_survival` and logits KL before shipping.

![BF16 Round-to-Nearest Erasure vs Unbiased Stochastic Rounding](../assets/fig02_bf16_rtn_vs_sr.png)

```python
import torch

# Canonical NumPy/Torch implementation ships in scripts/verify_pipeline.py:bf16_stochastic_round_merge
@torch.no_grad()
def merge_bf16_stochastic(w_bf16: torch.Tensor, delta_f32: torch.Tensor, seed: int = 0) -> torch.Tensor:
    x = w_bf16.float() + delta_f32.float()
    bits = x.view(torch.int32)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, device=x.device, generator=gen)
    finite = torch.isfinite(x)
    rounded_bits = torch.where(finite, (bits + noise) & ~0xFFFF, bits)
    return rounded_bits.view(torch.float32).to(torch.bfloat16)
```

### 2.4 Lossless GGUF Fusion Paths & `WiSE-FT` Scaling
1. **Method 1 — Streaming Hybrid `F16`-Body + `F32`-`lm_head` Fusion (`FACT-GGUF-HYBRID-FUSION`):** Promote only adapted body tensors to `F16` and adapted `lm_head` (`output.weight`) to `F32` (never `Q8_0` on-quant; `Q8_0` `lm_head` belongs strictly to Method 2 smooth-BF16 fresh re-quantization), keeping all untouched tensors SHA-256 bit-identical in their base quant. For `lm_head`-only updates, patch the exact byte span in-place with pre/post SHA-256 readback.
2. **Method 2 — Smooth-BF16 Re-Quant Splicing (`FACT-GGUF-SMOOTH-REQUANT`):** When VRAM cannot absorb Method 1's `F16`/`F32` size overhead, add `Delta` in FP32 onto unquantized smooth BF16 base weights and fresh-quantize via `libggml` (natural dispersion preserves `proj_kept` in `[0.96, 1.02]` including `Q8_0` `lm_head`; never add artificial random dither, which hurts SNR by >3 dB).
   - **Native-BF16 tensor catch:** Any tensor stored natively as `BF16` inside the target GGUF (such as `attn_k` and `attn_v`) hits BF16 RTN grid-lock if written back as `BF16`; promote those tensors to **`F16`** (+0 bytes/param) to restore `proj_kept >= 0.96`.
3. **Method 3 — Runtime `F16` `--lora`:** Required when routed MoE experts must remain adapted and cannot be promoted to `F16`.
4. **Post-hoc `WiSE-FT` scaling (arXiv:2109.01903):** Sweep `merge_scale` $\alpha \in \{0.25, 0.50, 0.75, 1.0\}$ before locking a final artifact (KL scales quadratically as $\alpha^2$, so $\alpha = 0.25$ cuts KL drift ~16x). Because raw `proj_kept` is normalized by the unscaled $\Delta$, a lossless scaled merge yields `proj_kept` $\approx \alpha$ by construction — always gate normalized **`proj_kept / alpha in [0.90, 1.10]`** when $\alpha < 1.0$.
5. **Audit tensors, fused projections & native precision:** Never trust `adapter_config.json` — inspect actual `safetensors` keys and norms to catch all-zero `lora_B` tensors, substring misses, fused interleaved projections that break 1-to-1 GGUF conversion, and block-diagonal fused projections that double rank (`2r`) and silently halve runtime LoRA scaling (`alpha / (2r)`) unless folded.

---

## 3. Decision Flowchart / Table

| Deployment Target & Budget | Element Delta `\|Delta\| / grid_step` | Required Merge / Ship Path |
|---|---|---|
| Multi-stage training (intermediate checkpoint) | Any | Stack prior LoRA unmerged as frozen PEFT layer (`RLC-043`); never RTN-merge mid-pipeline. |
| BF16 merged weights (FP8 SR unvalidated in our lab; merge to BF16/FP16 first or verify end-to-end) | `< 2x` BF16 ULP | `bf16_stochastic_round_merge` with distinct per-tensor seeds (`RLC-042`) + logits KL check. |
| Standalone quantized GGUF (headroom allows `F16`/`F32`) | `< 0.5` quant step | Streaming Hybrid `F16`-body + `F32`-`lm_head`; untouched tensors SHA-256 identical (`RLC-044`). |
| Standalone quantized GGUF (tight VRAM budget, smooth BF16 available) | `< 0.5` quant step | FP32 merge onto smooth BF16 + fresh `libggml` re-quant + promote native-`BF16` tensors to `F16` (`RLC-044`). |
| Quantized GGUF with adapted routed MoE experts | `<< 0.1` quant step | Ship runtime `F16` `--lora` (exact `general.architecture` match) (`RLC-041`, `RLC-044`). |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `RLC-040` · `[T1:UNIV | ALL | MERGE | MERGE,EVAL | DERIVED | HARD_ASSERT]`
  - **Action:** Quantify merge survival with both signed projection retention `proj_kept` and delta cosine `cos_delta` computed strictly over adapted tensors; never rely on full-weight cosine.
  - **Applies when:** Every LoRA merge, precision cast, or quantized GGUF export.
  - **Falsifier / Override (`wrong_if`):** Serving unmerged FP32 adapters with zero merging or quantization.
  - **Check:** `scripts/verify_pipeline.py:check_merge_survival`
  - **Evidence:** `FACT-QUANT-WASHOUT-UNIV`, `FACT-BF16-SR-01`.

- **ID & Scope:** `RLC-041` · `[T1:UNIV | ALL | MERGE | MERGE | MEASURED | HARD_ASSERT]`
  - **Action:** Never merge small-delta adapters onto already-quantized grids (`Q4`/`Q8_0`/`NVFP4`) and re-quantize when `|Delta| < 0.5 * grid_step` (half a grid step); on-grid washout obeys `|Delta|/grid_step` across both MoE and attention-only adapters.
  - **Applies when:** Per-element `|Delta|` falls below half the target quantization step (`|Delta| < 0.5 * grid_step`, typically `rel_dw < 0.005` for `Q8_0`).
  - **Falsifier / Override (`wrong_if`):** Per-element `|Delta|` exceeds 2x target step and `proj_kept >= 0.90` is verified.
  - **Check:** `scripts/rl_runtime_guard.py:check_merge_retention`
  - **Evidence:** `FACT-QUANT-WASHOUT-UNIV` ([efficiency DPO case study](../case_studies/swift_efficiency_dpo.md#quant-survival)).

- **ID & Scope:** `RLC-042` · `[T1:UNIV | ALL | MERGE | MERGE | MEASURED | HARD_ASSERT]`
  - **Action:** Merge small-delta adapters into BF16 using unbiased per-element stochastic rounding (`bf16_stochastic_round_merge`, distinct deterministic seed per tensor) to avoid the per-element half-ULP dead zone.
  - **Applies when:** Exporting or evaluating merged BF16 weights from LoRA adapters (FP8 SR merge is unvalidated in our lab; merge to BF16/FP16 first or verify explicitly with `check_merge_survival` and logits KL).
  - **Falsifier / Override (`wrong_if`):** Per-element `|Delta|` exceeds 2x BF16 ULP across >95% of adapted weights.
  - **Check:** `scripts/verify_pipeline.py:check_merge_survival`
  - **Evidence:** `FACT-BF16-SR-01` ([multilingual KL case study](../case_studies/qwen4_multilingual_kl.md#bf16-merge)).

- **ID & Scope:** `RLC-043` · `[T1:UNIV | ALL | MERGE,SFT,DPO,RLVR | TRAIN,MERGE | MEASURED | HIGH]`
  - **Action:** Stack prior stage LoRAs as frozen unmerged adapter layers during multi-stage training rather than RTN-merging into BF16 between stages.
  - **Applies when:** Sequential multi-stage post-training pipelines (e.g., SFT -> DPO -> RLVR).
  - **Falsifier / Override (`wrong_if`):** Prior stage merged via verified FP32 or BF16 SR with `proj_kept >= 0.98` and logits KL `<= 1e-3`.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-BF16-SR-01`.

- **ID & Scope:** `RLC-044` · `[T1:UNIV | ALL | MERGE,SERVE | MERGE,SERVE | MEASURED | HIGH]`
  - **Action:** Ship adapted GGUFs via Hybrid `F16`-body + `F32`-`lm_head`, Smooth-BF16 FP32 merge + fresh `libggml` re-quant promoting native-`BF16` tensors to `F16` (zero artificial dither), or runtime `F16` `--lora`.
  - **Applies when:** Packaging LoRA adapters for quantized local GGUF inference.
  - **Falsifier / Override (`wrong_if`):** Deployment serves pure FP16/BF16 weights on datacenter GPUs.
  - **Check:** `scripts/rl_runtime_guard.py:check_merge_retention`
  - **Evidence:** `FACT-GGUF-HYBRID-FUSION`, `FACT-GGUF-SMOOTH-REQUANT` ([multilingual KL case study](../case_studies/qwen4_multilingual_kl.md#smooth-bf16-requant)).

- **ID & Scope:** `RLC-045` · `[T1:UNIV | ALL | MERGE,EVAL | MERGE,EVAL | MEASURED | HIGH]`
  - **Action:** Sweep post-hoc `WiSE-FT` `merge_scale` $\alpha \in \{0.25, 0.50, 0.75, 1.0\}$ and gate every merged release on `proj_kept in [0.90, 1.10]` (or `proj_kept / alpha in [0.90, 1.10]` when $\alpha < 1.0$) and 16-row logits KL `<= 1e-3` against the unmerged reference.
  - **Applies when:** Finalizing any merged checkpoint for evaluation or public release.
  - **Falsifier / Override (`wrong_if`):** Serving unmerged runtime LoRA with verified export parity.
  - **Check:** `scripts/verify_pipeline.py:check_merge_survival`
  - **Evidence:** `FACT-BF16-SR-01`, `FACT-GGUF-HYBRID-FUSION`.

- **ID & Scope:** `RLC-046` · `[T1:UNIV | ALL | MERGE,SFT,DPO,RLVR | PREFLIGHT,MERGE | MEASURED | HIGH]`
  - **Action:** Inspect actual `named_parameters()` and `adapter_model.safetensors` keys, tensor norms, fused projections, and native-precision tensors before training and export; never trust `adapter_config.json` alone.
  - **Applies when:** Before Step 1 and before publishing or converting any LoRA adapter.
  - **Falsifier / Override (`wrong_if`):** Full-parameter fine-tuning with no LoRA adapter export.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-HF-28REPO-AUDIT`, `FACT-GGUF-SMOOTH-REQUANT` ([28-repo weight-diff audit](../case_studies/hf_28repo_weight_diff_audit.md#forensic-catches)).

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

- **Never add artificial random dithering when re-quantizing from smooth BF16** (`T1:UNIV | MEASURED`): Smooth BF16 already provides natural weight dispersion; added noise measurably degrades SNR (`FACT-GGUF-SMOOTH-REQUANT`).
- **Never write adapted native-BF16 tensors back as BF16 during GGUF splicing** (`T1:UNIV | MEASURED`): Hits BF16 RTN grid-lock; write them as `F16` for +0 bytes/param (`FACT-GGUF-SMOOTH-REQUANT`).
- **Never trust `adapter_config.json` `target_modules` without checking `safetensors`** (`T1:UNIV | MEASURED`): Frameworks can write `"all-linear"` when MLP is frozen or emit all-zero `lora_B` tensors (`FACT-HF-28REPO-AUDIT`).

### What Did NOT Work (revisit when...)

| Attempt | Failure Mode | Revisit When |
|---|---|---|
| On-grid `Q8_0` / `NVFP4` re-quantization of small LoRA | Severe projection washout across attention-only and routed MoE ([case study](../case_studies/swift_efficiency_dpo.md#quant-survival)) | `rel_dw >= 0.01` clearing >2x quant step (`proj_kept in [0.90, 1.10]`) |
| Standard BF16 RTN merge `(W + Delta).to(bf16)` | Severe amplitude erasure on small DPO/RL deltas ([case study](../case_studies/qwen4_multilingual_kl.md#bf16-merge)) | Element deltas exceed 2x BF16 ULP across >95% of entries |
| Artificial noise dithering on smooth BF16 re-quant | Noticeable quantization SNR drop ([case study](../case_studies/qwen4_multilingual_kl.md#smooth-bf16-requant)) | Only when merging onto already-discrete on-grid weights |
| `F16` / `BF16` `output.weight` fusion on tiny `lm_head` delta | Noticeable `lm_head` precision loss ([case study](../case_studies/qwen4_multilingual_kl.md#hybrid-gguf-fusion)) | Promote adapted `output.weight` to `F32` (Method 1) or smooth-`Q8_0` (Method 2) |

---

## 6. What to Check (Executable Gates & Exit Criteria)

1. **Merge survival gate:** Run `scripts/verify_pipeline.py:check_merge_survival(delta_orig, delta_after, mode=..., min_proj_kept=0.90, max_proj_kept=1.10)` with `mode="hybrid_exact"` for Hybrid F16+F32 (`min_cos_delta=0.985`), `mode="stochastic_round"` for BF16 SR (`min_cos_delta=0.05`), or `mode="smooth_requant"` for Method 2 (`min_cos_delta=0.05`), AND `scripts/rl_runtime_guard.py:check_merge_retention(min_retention=0.90, max_allowed_diff=1e-4, adapter_config=...)` (for WiSE-FT `alpha < 1.0`, pass `merge_scale=alpha` or verify `proj_kept / alpha in [0.90, 1.10]`).
2. **BF16 SR NaN/Inf & survival self-test:** Run `python3 scripts/verify_pipeline.py --self-test` verifying both `merge_bf16_sr_valid` (passes) and `merge_planted_bf16_rtn_washout_bug` (fails).
3. **Binary `GO` exit criteria:** Every adapted tensor clears `proj_kept in [0.90, 1.10]` (normalized by `alpha` for WiSE-FT), 16-row logits KL against the unmerged reference is `<= 1e-3`, all untouched GGUF tensors match SHA-256 bit-for-bit, and `adapter_config.json` `base_model_name_or_path` is non-empty and matches `safetensors` keys.

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Loop Link |
|---|---|---|---|
| Adapter effect vanishes after BF16/GGUF merge | BF16 RTN half-ULP lock or on-grid quant washout | Compute `proj_kept` via `check_merge_survival` | [T5_quant_washout.md](../playbooks/triage/T5_quant_washout.md) |
| Runtime `--lora` produces half expected effect | Fused QKV+gate `2r` block-diagonal scaling bug | Compare unmerged vs GGUF logits (`max_abs_diff`) | [T5_quant_washout.md](../playbooks/triage/T5_quant_washout.md) |
| Exported LoRA has zero delta on listed modules | Zero-gradient `lora_B` or PEFT substring miss | Inspect actual `safetensors` tensor L2 norms | [T1_flat_loss_reward.md](../playbooks/triage/T1_flat_loss_reward.md) |
| Eval drops after `lm_head` merge into quant | `F16`/`BF16` precision loss on `output.weight` | Check `output.weight` `proj_kept` and promote to `F32`/`Q8_0` | [T7_eval_drop.md](../playbooks/triage/T7_eval_drop.md) |
