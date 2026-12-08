---
doc_id: arch-moe-noshared
tier: T2:ARCH
arch: [MOE_NOSHARED]
obj: [SFT, DISTILL, DPO, RLVR, MERGE]
stage: [PREFLIGHT, TRAIN, MERGE]
preconditions: ["Sparse MoE architecture lacks a dense shared expert", "All core/ T1:UNIV laws loaded"]
last_verified: 2026-12-07
---

# Architecture Diff — Sparse MoE Without Shared Expert (`MOE_NOSHARED`)

## 1. Crux & Routing
- **Crux:** Navigate the unavoidable tradeoff on MoEs lacking a dense shared expert: `attn`-only for lossless standalone GGUF fusion versus `attn + MLP` runtime `--lora` for declarative fact flips and deep style shifts.
- **Read when:** Post-training a sparse MoE with routed experts only and NO dense shared expert (e.g., `Inkling-2-Mini`).
- **Skip when:** Model has a dense shared expert (`architectures/moe_shared_expert.md`) or is dense (`architectures/dense.md`).
- **Rule IDs:** `RLC-063`, `RLC-064`, `RLC-065` (inherits `core/01`..`core/06`; pair with `looped_core.md` if weight-tied looped layers are present)

---

## 2. Mental Model & Invariants (Diff Against `core/`)

Without a dense shared expert, every MLP parameter lives inside 64–128 routed experts. That creates a sharp architectural fork that must be decided **before Step 1**:
1. **The Target-vs-Deployment Fork (`RLC-063`):**
   - **`attn`-only (`train_attn=True, train_mlp=False`):** Exports a tiny BF16 attention adapter (~75 MB) that fuses losslessly into standalone quantized GGUFs via Hybrid `F16` (`proj_kept = 1.0000`, `cos_delta = 0.943–0.999`; `FACT-QUANT-WASHOUT-UNIV`). Sufficient for pivot-window efficiency DPO and light behavioral tuning, **but fails on declarative fact flips** (0/6 quiz facts fixed and -7.8 to -10.0 pp regression on held-out coding in controlled A/B; `FACT-SDFT-VS-FACTSFT`).
   - **`attn + MLP` (`train_attn=True, train_mlp=True`):** Unlocks routed experts (~15x more trainable parameters; 95.2% of squared adapter energy lands in routed experts), which is required for declarative fact flips (86 -> 93/100 unhinted recall) and rich literary voice shifts (`FACT-SDFT-VS-FACTSFT`).
   - **Routed-MLP shipping constraint:** Per-expert relative deltas drop to `rel_dw = 1.9–3.2e-4`, so on-grid `Q8_0` merging erases 99.0–99.8% of projection amplitude (`proj_kept` 0.002–0.010; `cos_delta` 0.014–0.106) and on-grid `NVFP4` collapses directional cosine to `cos_delta = 0.0015` (99.85% directional loss). Ship `attn + MLP` strictly as runtime `F16` `--lora` / PEFT (mainline `llama.cpp b12973+` runs 3D MoE `--lora` via `build_lora_mm_id` at `min cos_delta = 0.999995`), or BF16 merged with stochastic rounding (`RLC-042`).
2. **Routed-MLP RLVR Stability & LR Cap (`RLC-064`):**
   - Unlocking 128 routed experts multiplies trainable parameters ~15x while exposing discrete Top-K routing discontinuities. In a multi-factor RLVR run (`lr = 4.5e-5`, unnormalized summed PPO loss, 128 routed experts), loss spiked 5.6x at Step 45 (`FACT-RLVR-STEP45-CONF`, explicitly tagged `CONFOUNDED`).
   - As a conservative starting envelope (`HP-LR-MOE-NOSHARED-RLVR`, `DIRECTIONAL`), cap routed-MLP RLVR at `lr <= 1.0–1.5e-5` with `warmup >= 10` steps, keep routers frozen, and switch to sequence-level `GSPO` (arXiv:2507.18071) whenever `lp_gap_mean > 0.01`. For short SFT / `SDFT` (`HP-LR-MOE-NOSHARED-SFT`, `CONFOUNDED`), `lr = 5.0e-5` with 70/30 exact token-mass replay avoided the higher loop rate seen at `1.0e-4` (`FACT-SDFT-VS-FACTSFT`, confounded by LR/step/batch differences).
3. **Quantized Weight Diffing & K-Quant Alignment (`RLC-065`):**
   - Always dequantize `NVFP4`/`MXFP8` tensors before diffing (raw `U8` byte diffs false-positive on +0.0 vs -0.0 sign-bit repacks; `FACT-HF-28REPO-AUDIT`).
   - Avoid K-quant targets on expert dimensions not divisible by 256 (e.g., `1152 % 256 != 0`).
   - Compute `||DeltaW||_F / ||W||_F` strictly via broadcast-safe `[r, r]` Gram traces (`A[1,r,d]/B[E,d,r]` or `A[E,r,d]/B[1,d,r]`) over adapted tensors only.

---

## 3. Decision Flowchart / Table

| Objective & Deployment Need | Recommended Targets | Shipping Format & LR Envelope |
|---|---|---|
| Standalone quantized GGUF + efficiency / light alignment | `attn`-only (`lm_head` optional for `FTPO`) | Hybrid `F16` attention fusion (`+~600 MB`, `proj_kept = 1.00`) or Smooth-BF16 re-quant; `lr` 2–3.5e-5. |
| Declarative fact flips, domain knowledge, or deep voice | `attn + MLP` (`r=32`, freeze routers) | Runtime `F16` `--lora` / PEFT (`cos_delta 0.999995`) or BF16 SR merge; `SDFT` `5.0e-5`, `RLVR` `<= 1.0–1.5e-5`. |
| Surface lexical cliché ban + lossless standalone GGUF | `lm_head`-only `FTPO` (`Adam eps=1e-4`) | `F32` / `Q8_0` `output.weight` fusion (`rel_dw >= 0.01` clears `Q8_0`); `lr` `5.0e-5`. |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `RLC-063` · `[T2:ARCH | MOE_NOSHARED | SFT,DISTILL,DPO,RLVR,MERGE | PREFLIGHT,TRAIN,MERGE | MEASURED | HIGH]`
  - **Action:** Train `attn`-only for standalone quantized GGUF shipping; unlock `attn + MLP` only when declarative fact flips or deep style require MLP capacity, and ship strictly as runtime `F16` `--lora` / PEFT (or BF16 SR merge).
  - **Applies when:** Choosing LoRA target modules on sparse MoEs lacking a dense shared expert.
  - **Falsifier / Override (`wrong_if`):** Deployment serves unquantized BF16/FP16 weights with verified BF16 stochastic rounding.
  - **Check:** `scripts/rl_runtime_guard.py:check_model_state_and_device`
  - **Evidence:** `FACT-QUANT-WASHOUT-UNIV`, `FACT-SDFT-VS-FACTSFT` ([efficiency DPO case study](../case_studies/swift_efficiency_dpo.md), [scientific-coding RLVR case study](../case_studies/flumah_rlvr.md)).

- **ID & Scope:** `RLC-064` · `[T2:ARCH | MOE_NOSHARED | RLVR | TRAIN | CONFOUNDED | DIRECTIONAL]`
  - **Action:** When routed MoE experts are trainable during RLVR, start conservatively at `lr <= 1.0–1.5e-5` with `warmup >= 10` steps, keep routers frozen, and switch to sequence-level `GSPO` if routing flips push `lp_gap_mean > 0.01`.
  - **Applies when:** Running RLVR with `train_mlp=True` on routed MoE experts.
  - **Falsifier / Override (`wrong_if`):** Controlled single-variable LR sweep on the target model demonstrates clean KL stability above `1.5e-5`.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`; LR cap verified by `G5`).
  - **Evidence:** `FACT-RLVR-STEP45-CONF`.

- **ID & Scope:** `RLC-065` · `[T2:ARCH | MOE_NOSHARED,MOE_SHARED | MERGE,EVAL | MERGE,DEBUG | MEASURED | HIGH]`
  - **Action:** Dequantize `NVFP4`/`MXFP8` weights before diffing (avoiding `+0.0/-0.0` byte false positives) and avoid K-quants on tensor dimensions not divisible by 256.
  - **Applies when:** Auditing or converting quantized MoE checkpoints with `NVFP4`/`MXFP8` or non-256-aligned expert dimensions.
  - **Falsifier / Override (`wrong_if`):** Checkpoints are pure BF16/FP16 with 256-aligned dimensions.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-HF-28REPO-AUDIT`, `FACT-QUANT-WASHOUT-UNIV`.

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

- **Never merge `all-linear` routed-expert MoE LoRAs into `Q8_0` or `NVFP4` GGUFs** (`T2:ARCH | MEASURED`): 95.2% of adapter energy sits in routed experts (`rel_dw ~ 2e-4`), losing 99.0–99.8% `proj_kept` in `Q8_0` and collapsing directional cosine to `cos_delta = 0.0015` (`NVFP4`) / `0.014–0.106` (`Q8_0`) (`FACT-QUANT-WASHOUT-UNIV`).
- **Never attempt declarative fact flips using `attn`-only LoRA** (`T2:ARCH | MEASURED`): Fixed 0/6 quiz facts and regressed held-out coding -7.8 to -10.0 pp (`FACT-SDFT-VS-FACTSFT`).
- **Never trust raw byte diffs on `NVFP4`/`MXFP8` checkpoints** (`T2:ARCH | MEASURED`): Sign-bit repacks on zero create phantom diffs on exact-frozen experts (`FACT-HF-28REPO-AUDIT`).

### What Did NOT Work (revisit when...)

| Attempt | Failure Mode | Revisit When |
|---|---|---|
| `attn`-only SDFT/SFT for declarative fact flips | 0/6 facts fixed; -7.8 to -10.0 pp held-out coding drop | Architecture has a dense shared expert or `attn+MLP` is unlocked |
| Merging `all-linear` `r=32` routed MoE LoRA into `NVFP4`/`Q8_0` | `cos_delta = 0.0015` (`NVFP4`) / `0.014–0.106` (`Q8_0`) | Ship runtime `F16` `--lora` (`cos_delta = 0.999995`) |
| `train_mlp=True` RLVR at `lr = 4.5e-5` w/ summed PPO | Step-45 explosion (5.6x loss spike; 71.9% -> 38.5% at Step 45, 19.8% by Step 68) | Batch token-mean / `GSPO` + conservative LR sweep `<= 1.5e-5` |

---

## 6. What to Check (Executable Gates & Exit Criteria)

1. **Target & router freeze check:** Call `scripts/rl_runtime_guard.py:check_model_state_and_device(model, train_attn=True, train_mlp=<bool>, forbidden_substrings=("mlp.gate",))` (if the model is also looped, combine with `looped_core.md` controller freezes).
2. **Quant survival & `--lora` export check:** Run `scripts/verify_pipeline.py:check_merge_survival` on Hybrid `F16` (`attn`-only, `proj_kept in [0.90, 1.10]`) or runtime `F16` GGUF `--lora` (`attn+MLP`, verifying exact `general.architecture` match and `cos_delta >= 0.9999`).
3. **Binary `GO` exit criteria:** Deployment format (standalone Hybrid `F16` GGUF vs runtime `--lora`) locked before Step 1, routers frozen, and broadcast-safe Gram-trace Frobenius norm passes `P1`.

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Loop Link |
|---|---|---|---|
| Quantized GGUF behaves identically to Base | Routed-expert or `attn`-only `Q8_0`/`NVFP4` washout | Measure `proj_kept` via `check_merge_survival` | [T5_quant_washout.md](../playbooks/triage/T5_quant_washout.md) |
| Fact recall fails to budge despite clean loss | `attn`-only LoRA lacks MLP fact-storage capacity | Inspect `safetensors` keys for MLP/expert coverage | [T1_flat_loss_reward.md](../playbooks/triage/T1_flat_loss_reward.md) |
| Sudden mid-run KL/loss spike with `train_mlp=True` | Hot LR + discrete Top-K routing flip | Check `lp_gap_mean`, lower LR `<= 1.5e-5`, enable `GSPO` | [T2_kl_spike.md](../playbooks/triage/T2_kl_spike.md) |
