---
doc_id: arch-dense
tier: T2:ARCH
arch: [DENSE]
obj: [SFT, DISTILL, DPO, RLVR, MERGE]
stage: [PREFLIGHT, TRAIN, MERGE]
preconditions: ["Model has dense MLP blocks with zero routed MoE experts", "All core/ T1:UNIV laws loaded"]
last_verified: 2026-12-07
---

# Architecture Diff — Dense Transformers (`DENSE`)

## 1. Crux & Routing
- **Crux:** Apply all-linear LoRA (`attn + MLP`) cleanly on dense transformers while freezing auxiliary heads (`embed`, `lm_head`, `norms`, `visual`, `MTP`) and keeping LoRA batch sizes small.
- **Read when:** Post-training a dense-MLP transformer (every token activates 100% of MLP parameters; pair with `hybrid_linear_attn.md` if the model also contains Gated DeltaNet layers).
- **Skip when:** Model contains routed MoE experts (`moe_shared_expert.md`, `moe_no_shared_expert.md`) or looped blocks (`looped_core.md`).
- **Rule IDs:** `RLC-060` (inherits `core/01`..`core/06`)

---

## 2. Mental Model & Invariants (Diff Against `core/`)

Dense transformers have zero discrete Top-K routing discontinuities and activate 100% of MLP weights on every token. Four architectural diffs separate dense LoRA from sparse MoE LoRA:
1. **MLP LoRA strictly outperforms parameter-matched attention-only LoRA:** *LoRA Without Regret* (Thinking Machines, Sept 2025) proved on dense 8B+ models that `attn`-only LoRA (`r=256`, 0.25B params) still trails `mlp` LoRA (`r=128`, 0.24B params). Train `all-linear` (`q/k/v/o_proj` + `gate/up/down_proj`) by default (`FACT-HF-28REPO-AUDIT`).
2. **LoRA LR multiplier & batch-size penalty:** Optimal dense LoRA LR sits near ~10x FullFT LR (~15x on short ~100-step runs; `HP-LR-DENSE-SFT` default `5.0e-5`, range `2.0e-5..1.0e-4`; `HP-LR-DENSE-RLVR` default `1.5e-5`, range `5.0e-6..3.0e-5`), and LoRA pays a persistent sample-efficiency penalty at large batch sizes — keep effective batch `<= 32`.
3. **Auxiliary head preservation:** Across 6/6 dense-MLP hybrid checkpoints in the [28-repo weight-diff audit](../case_studies/hf_28repo_weight_diff_audit.md) (`Qwen3.8-27B`, a 48-DeltaNet + 16-attention hybrid with dense MLPs; pure softmax-only dense checkpoints were not directly ablated in local runs), freezing `norms`, `embed_tokens`, `lm_head`, `visual.*`, and `mtp.*` was universal (with model-card-reported >80% native Multi-Token Prediction draft acceptance preserved without retraining MTP). Avoid `r >= 128` in cold-start GRPO (rank collapse, arXiv:2611.27148 — unverified preprint).
4. **No MoE dilution, but precision grid law still holds:** Even without 128-way expert dilution, small dense deltas (`rel_dw < 0.005`) still suffer BF16 RTN erasure and on-grid `Q8_0` washout (`RLC-041`, `RLC-042`).

---

## 3. Decision Flowchart / Table

| Module Family | Dense Default | Exception / Override |
|---|---|---|
| Full Attention (`q/k/v/o_proj`) | **Train** (`r=16–32`) | Standard softmax projections; if the model also uses linear-attention blocks, apply `hybrid_linear_attn.md` to those layers. |
| Dense MLP (`gate/up/down_proj`) | **Train** (`r=16–32`) | Freeze only if shipping ultra-tiny `<20 MB` attention-only patch. |
| `norms`, `embed_tokens`, `visual.*`, `mtp.*` | **Freeze** | Use PEFT `trainable_token_indices` only when introducing brand-new tokens (`RLC-017`). |
| `lm_head` | **Freeze** | Unlock strictly for isolated `FTPO` (`Adam(eps=1e-4)`, `RLC-024`) or multilingual sparse KL. |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `RLC-060` · `[T2:ARCH | DENSE | SFT,DISTILL,DPO,RLVR | TRAIN | CITED | MEDIUM]`
  - **Action:** Adapt all linear attention and dense MLP projections (`r=16–32`), freeze norms, `embed_tokens`, `lm_head`, `visual.*`, and `mtp.*`, set LoRA LR ~10x FullFT (`HP-LR-DENSE-SFT`), and keep effective batch `<= 32`.
  - **Applies when:** LoRA post-training on dense transformer architectures.
  - **Falsifier / Override (`wrong_if`):** Explicit lexical `FTPO` targeting `lm_head` (`RLC-024`) or full-parameter pretraining.
  - **Check:** `scripts/rl_runtime_guard.py:check_model_state_and_device`
  - **Evidence:** `FACT-HF-28REPO-AUDIT` ([28-repo weight-diff audit](../case_studies/hf_28repo_weight_diff_audit.md#cross-family-summary)).

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

- **Never trust `adapter_config.json` `"all-linear"` strings without auditing `safetensors` keys** (`T2:ARCH | MEASURED`): Exported adapters can omit MLP projections or save zero-norm `lora_B` tensors while claiming `"all-linear"` (`FACT-HF-28REPO-AUDIT`).
- **Avoid unlocking `lm_head` alongside `all-linear` during AI-detector style runs** (`T2:ARCH | PILOT`): Amplifies lexical/memorization distortion without improving craft (`FACT-DETECTOR-COLLAPSE`).
- **Avoid `r >= 128` in cold-start GRPO** (`T2:ARCH | CITED`): Induces rank collapse (arXiv:2611.27148, unverified preprint).

### What Did NOT Work (revisit when...)

| Attempt | Failure Mode | Revisit When |
|---|---|---|
| Attention-only LoRA (`r=256`) on dense models | Underperformed parameter-matched MLP LoRA (`r=128`) | Extreme VRAM/merge constraints forbid MLP deltas |
| Large-batch (`>64`) LoRA SFT/RL on dense models | Persistent sample-efficiency loss vs `batch <= 32` | Full-parameter fine-tuning replaces LoRA |
| Retraining `mtp.*` jointly during small SFT runs | Unnecessary drift; freezing `mtp.*` keeps ~81% acceptance | Massive domain shift degrades draft acceptance >10 pp |

---

## 6. What to Check (Executable Gates & Exit Criteria)

1. **Module target verification:** Call `scripts/rl_runtime_guard.py:check_model_state_and_device(model, train_attn=True, train_mlp=True, train_unembed=False, forbidden_substrings=("embed_tokens", "norm", "mtp", "visual"))`.
2. **Merge verification:** Run `scripts/verify_pipeline.py:check_merge_survival` verifying `proj_kept in [0.90, 1.10]` when merging dense `all-linear` LoRAs into BF16 (use stochastic rounding) or smooth-BF16 re-quantized GGUF.
3. **Binary `GO` exit criteria:** Exact `q/k/v/o` + `gate/up/down` trainable counts confirmed from `named_parameters()`, zero trainable norm/embed/MTP parameters, and effective batch `<= 32`.

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Loop Link |
|---|---|---|---|
| Flat learning curve on dense LoRA | Batch size too large (`>64`) or LR set to FullFT scale (`3e-6–5e-6` instead of ~10x LoRA LR) | Check effective batch size and `rel_weight_delta` at Step 16 | [T1_flat_loss_reward.md](../playbooks/triage/T1_flat_loss_reward.md) |
| Speculative MTP acceptance collapses post-SFT | Unfrozen `mtp.*` or `embed_tokens` untied via `modules_to_save` | Audit `safetensors` keys for `mtp` / `embed_tokens` | [T7_eval_drop.md](../playbooks/triage/T7_eval_drop.md) |
| Small dense adapter vanishes in BF16/Q8_0 | BF16 RTN half-ULP lock or on-grid `Q8_0` snap-back | Compute `proj_kept` via `check_merge_survival` | [T5_quant_washout.md](../playbooks/triage/T5_quant_washout.md) |
