---
doc_id: arch-hybrid-linear-attn
tier: T2:ARCH
arch: [DELTANET]
obj: [SFT, DISTILL, DPO, RLVR]
stage: [PREFLIGHT, TRAIN]
preconditions: ["Model contains Gated DeltaNet, Mamba-2, or recurrent linear-attention blocks", "All core/ T1:UNIV laws loaded"]
last_verified: 2026-12-07
---

# Architecture Diff — Hybrid Linear Attention & DeltaNet (`DELTANET`)

## 1. Crux & Routing
- **Crux:** Prevent silent cross-sample recurrent state bleed during sequence packing and stabilize continuous-time decay dynamics via 1D parameter freezing and differential LR scaling.
- **Read when:** Post-training any hybrid softmax + Gated DeltaNet (arXiv:2412.06464) or Mamba-2 architecture (e.g., `Qwen3.8-27B`, `Qwen4-35B-A3B`).
- **Skip when:** Architecture contains exclusively quadratic softmax attention layers (`dense.md`, `looped_core.md`).
- **Rule IDs:** `RLC-066`, `RLC-067` (inherits `core/01`..`core/06`; pair with `moe_shared_expert.md` when MoE is also present)

---

## 2. Mental Model & Invariants (Diff Against `core/`)

Unlike quadratic softmax attention — where a 2D block-diagonal causal mask cleanly isolates packed sequences — Gated DeltaNet and Mamba-2 maintain a **persistent recurrent matrix state `S_t`** and a **causal `conv1d` buffer**. Two structural diffs override `core/` defaults:

1. **Sequence-Packing State Bleed (`RLC-066`, `FACT-DELTANET-PACKING-BLEED`):**
   - Three confirmed upstream kernel/framework bugs break packed training on hybrid DeltaNet stacks (pinned versions in `ops/framework_errata.md`):
     - Silent PyTorch fallback ignoring `cu_seqlens`/`seq_idx` (`transformers#49472`, `verl#8629`), leaking Sample A's recurrent state directly into Sample B with zero warnings.
     - `fla` chunkwise DeltaNet crash on `batch_size > 1` with `cu_seqlens` (`transformers#50185`).
     - 3D multimodal `position_ids` (`[3, B, L]`) triggering CUDA illegal memory access under packed detection (`transformers#44910`).
   - **Invariant:** Default to **`microbatch = 1` unpadded + gradient accumulation** (normalized by global active tokens via `RLC-010`). Enable sequence packing *only* after a Step-0 unit test proves Sample B's logits are bit-identical with versus without a prepended Sample A on the exact installed kernel stack.
2. **1D Decay Parameter Freeze & `0.1–0.5x` Differential LR (`RLC-067`):**
   - Freeze continuous-time 1D decay and convolution parameters (`A_log`, `dt_bias`, `conv1d`, `linear_attn.norm`) — hot updates destabilize long-context state retention and can trigger `NaN`s, and clamping `A_log`/`dt_bias` at inference is ineffective because GDN gates are the least sensitive component for loop control (arXiv:2609.04098, unverified preprint).
   - Never apply 4-bit QLoRA to DeltaNet gating layers.
   - Place trainable `linear_attn` projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`) in a `0.1x–0.5x` differential LR group (`HP-DELTANET-LR-MULT`: default 0.5x of full-attention LR, e.g., `1.5e-5` DeltaNet vs `3.0e-5` full attention + shared expert).
   - **Substring-match audit:** Verify explicitly whether you intended all 5 DeltaNet projections or `out_proj` only — passing `"out_proj"` in PEFT silently misses `in_proj_{qkv,z,a,b}` (`FACT-HF-28REPO-AUDIT`).

---

## 3. Decision Flowchart / Table

| Setting / Component | Safe `DELTANET` Default | When You May Override |
|---|---|---|
| Batching / Sequence Packing | `microbatch = 1` unpadded + token-normalized GA | Only after a bit-identical zero-cross-sample-bleed unit test passes on installed kernels. |
| 1D State Params (`A_log`, `dt_bias`, `conv1d`, `linear_attn.norm`) | **100% Frozen** | Never unfreeze on small LoRA post-training runs. |
| Linear-Attn Projections (`in_proj_*`, `out_proj`) | **Train** at 0.5x full-attn LR (range 0.1–0.5x) | May freeze entirely for tiny non-hybrid-style patches, but check `safetensors` keys explicitly. |
| Quantized Training on DeltaNet Gates | **BF16 / FP16** (no 4-bit QLoRA on gating) | Only if precision-verified zero-drift QAT kernel exists. |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `RLC-066` · `[T2:ARCH | DELTANET | SFT,DISTILL,DPO,RLVR | PREFLIGHT,TRAIN | CITED | MEDIUM]`
  - **Action:** Train hybrid Gated DeltaNet or Mamba-2 models with `microbatch = 1` unpadded + gradient accumulation unless an explicit unit test proves Sample B's logits are bit-identical with and without a prepended Sample A on the installed kernel stack.
  - **Applies when:** Any sequence training on architectures containing recurrent linear-attention or state-space layers.
  - **Falsifier / Override (`wrong_if`):** Installed `fla`/`causal-conv1d` kernel stack passes a zero-cross-sample-bleed unit test with `cu_seqlens`.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-DELTANET-PACKING-BLEED` ([framework errata](../ops/framework_errata.md#deltanet-packing)).

- **ID & Scope:** `RLC-067` · `[T2:ARCH | DELTANET | SFT,DISTILL,DPO,RLVR | TRAIN | MEASURED | MEDIUM]`
  - **Action:** Freeze 1D continuous-time parameters (`A_log`, `dt_bias`, `conv1d`, `linear_attn.norm`), never apply 4-bit QLoRA to DeltaNet gating layers, and put `linear_attn` projections in a 0.1–0.5x differential LR group (default 0.5x of full-attention LR).
  - **Applies when:** Fine-tuning hybrid softmax + Gated DeltaNet architectures.
  - **Falsifier / Override (`wrong_if`):** Architecture contains only quadratic softmax attention layers.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-DELTANET-PACKING-BLEED`, `FACT-MULTILINGUAL-KL-EVAL` ([multilingual KL case study](../case_studies/qwen4_multilingual_kl.md)).

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

- **Never enable sequence packing blindly on DeltaNet/Mamba-2** (`T2:ARCH | CITED`): Silent PyTorch fallbacks ignore `cu_seqlens` and contaminate downstream samples with earlier state `S_t` (`FACT-DELTANET-PACKING-BLEED`).
- **Avoid applying 4-bit QLoRA to DeltaNet gating projections** (`T2:ARCH | DERIVED`): Quantization noise risks corrupting continuous-time recurrent decay stability (unablated locally; keep gating layers in BF16/FP16).
- **Avoid tuning `A_log`/`dt_bias` clamping as a runtime loop fix** (`T2:ARCH | CITED`): GDN gates are reported as the least sensitive component for repetition control (arXiv:2609.04098, unverified preprint).

### What Did NOT Work (revisit when...)

| Attempt | Failure Mode | Revisit When |
|---|---|---|
| Multi-row packed batches (`B > 1`) with `cu_seqlens` on `fla` | `ValueError: batch size is expected to be 1` or silent state bleed | Upstream `fla`/`transformers` passes cross-sample zero-bleed test |
| Runtime `A_log`/`dt_bias` clamping for 4-bit repetition loops | Ineffective (arXiv:2609.04098, unverified preprint) | Use `DRY-C` or surgical router steering instead |
| PEFT substring target `"out_proj"` on hybrid DeltaNet | Silently left `in_proj_{qkv,z,a,b}` frozen at exact zero | Pass explicit full projection names and audit `safetensors` |

---

## 6. What to Check (Executable Gates & Exit Criteria)

1. **1D freeze verification:** Call `scripts/rl_runtime_guard.py:check_model_state_and_device(model, forbidden_substrings=("A_log", "dt_bias", "conv1d", "linear_attn.norm"))`.
2. **Differential LR & zero-bleed check:** Confirm optimizer param groups place `linear_attn` at `0.1–0.5x` of full-attention LR, and verify either `microbatch = 1` unpadded OR a passing bit-identical `(Sample B alone == Sample B after Sample A)` forward test.
3. **Binary `GO` exit criteria:** Zero trainable 1D decay/conv parameters, differential LR verified in Step-1 trace, and zero cross-sample recurrent state bleed proven before launch.

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Loop Link |
|---|---|---|---|
| Loss noisy or eval drops mysteriously under packing | Silent `fla` PyTorch fallback ignoring `cu_seqlens` | Run Sample B alone vs prepended Sample A logit diff | [T7_eval_drop.md](../playbooks/triage/T7_eval_drop.md) |
| `NaN` gradients or long-context collapse | Unfrozen `A_log`/`dt_bias`/`conv1d` or hot uniform LR | Inspect `named_parameters()` + optimizer LR groups | [T2_kl_spike.md](../playbooks/triage/T2_kl_spike.md) |
| DeltaNet input layers show 0.00000 delta post-run | PEFT `"out_proj"` substring accident | Inspect actual `adapter_model.safetensors` keys | [T1_flat_loss_reward.md](../playbooks/triage/T1_flat_loss_reward.md) |
