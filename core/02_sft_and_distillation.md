---
doc_id: core-02-sft-distill
tier: T1:UNIV
arch: [ALL]
obj: [SFT, DISTILL]
stage: [DATA, TRAIN, PREFLIGHT]
preconditions: ["Modality gate passed (E0 exhausted or schema/knowledge shift required)", "Target tokenizer and max_seq_len locked"]
last_verified: 2026-12-07
---

# Core 02 — SFT, Distillation & Token-Mass Accounting

## 1. Crux & Routing
- **Crux:** Inject domain structure, rules, or teacher knowledge without overwriting native reasoning circuits via off-policy shock, gradient-accumulation bias, replay dilution, or sparse-KL sign bugs.
- **Read when:** Designing any `E1` SFT, `DFT`, `OPD`, `SDFT`, or top-K logit distillation pipeline.
- **Skip when:** Aligning pairwise preferences (`core/03_preference_and_dpo.md`) or running verifiable reward RL (`core/04_rlvr_and_multiturn.md`).
- **Rule IDs:** `RLC-010` .. `RLC-017`

---

## 2. Mental Model & Invariants

<a id="dft-reweighting"></a>
### 2.1 Why Off-Policy Teacher CE Hurts Capable Reasoning Models
Four mechanisms drive SFT forgetting and loop inflation:
1. **Probability-Space Importance Reweighting (`DFT`, arXiv:2508.05629):** Note that in logit space the standard cross-entropy gradient `p - onehot` is bounded (`||p - onehot||_2 <= sqrt(2)`). The pathology appears when rewriting SFT's cross-entropy gradient as a policy gradient over expected reward:
   $$\nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t}) = \frac{1}{\pi_\theta(y_t \mid x, y_{<t})} \nabla_\theta \pi_\theta(y_t \mid x, y_{<t})$$
   Relative to uniform expected-reward optimization, CE implicitly weights every token by `1 / p_t` in probability space. Multiplying each token's loss by stop-gradient `sg(p_t)` cancels this `1 / p_t` factor (`dft_loss`), keeping optimization smooth on low-probability teacher tokens without memorization collapse.
2. **Exposure Bias (`GKD`, arXiv:2306.13649):** Offline SFT supervises only teacher prefixes; at inference time, small sampling deviations push the student off-manifold into repetition loops.
3. **Shifted Power-Law Forgetting (arXiv:2401.05605) & SFT Memorization (arXiv:2501.17161):** Forgetting grows as a shifted power law in `trainable_params * update_steps` regardless of LoRA rank, while offline SFT tends to memorize surface templates where online RL generalizes.
4. **RL's Razor (arXiv:2509.04259, arXiv:2510.18874):** Forgetting scales with KL divergence from the base policy on the target task. On-policy reverse-KL methods (`OPD`, `SDFT`) are mode-seeking and stay close to the KL-minimal solution.

```python
import torch
import torch.nn.functional as F

def dft_loss(shifted_logits: torch.Tensor, shifted_targets: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    """DFT token-reweighted CE; caller must pre-shift logits[:, :-1] and targets[:, 1:]."""
    active_mask = shifted_targets != ignore_index
    safe_targets = shifted_targets.clamp_min(0)
    log_probs = F.log_softmax(shifted_logits, dim=-1)
    token_logp = log_probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    token_prob = token_logp.exp().detach()  # stop-gradient sg(p_t) cancels 1/p_t PG factor
    weighted = torch.where(active_mask, token_prob * token_logp, torch.zeros_like(token_logp))
    return -weighted.sum() / active_mask.sum().clamp_min(1)
```

<a id="sparse-kl-34bin"></a>
### 2.2 Derivation: Exact 34-Bin Masked-Teacher Sparse KL + Log-Survival
When distilling sparse top-K (`K = 32`) logits from an exact same-vocabulary teacher while suppressing a forbidden token set `F`:
1. **Naive Top-32 renormalization fails:** Renormalizing Top-32 teacher probabilities against a full-vocabulary student softmax leaves non-zero Step-0 loss (`-log Z_32 > 0`) even at identical weights, breaking reference anchoring.
2. **33-bin tail complement STILL fails when `F` is masked:** Setting teacher `p(F) = 0` while leaving `F` inside the student's complement bin `q_tail` produces the analytical gradient on any forbidden logit `z_f` (`f in F`):
   $$\frac{\partial \mathrm{KL}}{\partial z_f} = q_f \left(1 - \frac{p_{\text{tail}}}{q_{\text{tail}}}\right)$$
   Whenever `p_tail > q_tail`, this gradient is **negative** — actively pushing forbidden token logits **UP** (`FACT-SPARSE-KL-34BIN`).
3. **Exact 34-bin partition + forbidden log-survival loss:** Exclude `in_top | forbidden_mask` from student `log_q_tail` (placing `F` in a dedicated 34th bin with teacher target 0) and add:
   $$L_{\text{forb}}(t) = -\lambda_{\text{forb}} \log\big(1 - q_t(F)\big)$$
   Its analytical gradient cancels `1 - q(F)` identically on forbidden tokens: `+lambda_forb * q_v` (strictly pushing down every `v in F`) and `-lambda_forb * q_v * q(F) / (1 - q(F))` on allowed tokens `v not in F`.

<a id="ga-length-bias"></a>
### 2.3 Token-Mass Accounting & Two Silent Replay Illusions
1. **Gradient accumulation length bias (`FACT-SFT-GA-LENGTH-BIAS`):** Averaging per-microbatch mean losses `(1/GA) sum_i (1/N_i) sum_t l_{i,t}` overweights short sequences by up to 50x when lengths span 150 to 8192 tokens. Accumulate raw summed token losses and divide by global active (`label != -100`) tokens across the effective batch (see framework notes in `ops/framework_errata.md`).
2. **Row-ratio vs. token-mass illusion (`FACT-SFT-REPLAY-DILUTION`):** Mixing 70% long domain rows with 30% short general replay rows at unit token weight yields <3% effective replay gradient share. Stratify every batch and scale replay token weights (`<= 10x`, normalized to constant weight sum) so replay carries exact target token mass (20–40%).
3. **Zero-CE self-replay illusion:** When Base already predicts its own self-replay rows at near-zero CE (`< 0.01` vs domain target CE `~0.7`), nominal 15% replay token mass collapses to <2% effective loss mass. Replace raw self-replay CE with explicit forward `ref_kl` `D_KL(P_base || P_theta)` (`lambda_kl` 0.05–0.15) plus `>= 1%` pretraining/student background data (arXiv:2502.06042) anchored strictly to unmodified base weights.

### 2.4 Thinking-Channel, Context-Card & Trace Hygiene
- **Structure over volume:** Curating 800–3000 high-difficulty verified traces with intact verification/backtracking structure outperforms 100k noisy traces (arXiv:2502.07374, arXiv:2503.01307, arXiv:2502.03387, arXiv:2501.19393). Small-active models (`<= 3B` active) benefit from Mix Distillation and redundant-branch pruning (arXiv:2502.12143, arXiv:2503.16385).
- **Drop, never mid-truncate:** Mid-truncating oversized traces supervises unclosed `<think>` trajectories and induces runaway generation to `max_tokens`. Audit tokenized lengths under the exact target tokenizer and assert `finish_reason == "stop"` with 100% unmasked EOS.
- **No empty or foreign `<think>`:** Supervising empty `<think>` collapses thinking on reasoning replay and inflates prose thinking; foreign-cadence boilerplate `<think>` clashes with native reasoning style (`FACT-EMPTY-THINK-COLLAPSE`). Use native short model-generated `<think>` or mask `<think>` strictly at 0.0 while keeping native replay traces active.
- **No numbered hints or pink-elephant prompts:** Numbered rule headers and `"Do NOT mention..."` instructions trigger 60–86% CoT attribution leaks (`FACT-SDFT-ATTR-LEAKS`). Strip context cards to plain unnumbered bullets; for cold-start wall-breaking, use lexicon-locked prefixes (`loss_mask = 0`) plus a 100% CoT attribution-leak gate.
- **No blind heterogeneous teacher pooling:** Mixing conflicting teacher cadences in one SFT batch degrades accuracy; train separate branches and merge in weight space via `TIES`/`DARE` (arXiv:2509.08814, arXiv:2306.01708, arXiv:2311.03099).

---

## 3. Decision Flowchart / Table

| Objective | Supervision Signal | Sample Efficiency vs. RL | When to Choose |
|---|---|---|---|
| **Offline `CE` + `ref_kl`** | Teacher tokens (O(N) bits) | High; needs `ref_kl` + replay | Cold-start tool schemas, new special tokens, or dramatic domain/style shift outside student support. |
| **`DFT` (`sg(p_t)` CE)** | Reweighted offline tokens | High; low memorization | Offline math/reasoning CoT distillation where base already has non-zero support on target tokens (never naked on brand-new special tokens). |
| **`OPD` (On-Policy Distill)** | Student rollouts + frozen teacher reverse KL | 7–10x fewer steps, 50–100x less compute | Same-tokenizer teacher (0.00 MAE); sample `T=1.0, top_p=1.0, G=2`; stay below the 15k OPD decay cliff (arXiv:2604.13016, unverified preprint). |
| **`SDFT` (Self-Distill)** | Student rollouts + in-context self-teacher reverse KL | O(N) dense KL; high retention | Targeted rule/fact injection or bug-fix transfer without losing general coding (arXiv:2601.19897, unverified preprint). Plateaus on radical persona shifts. |
| **34-Bin Sparse KL + Log-Survival** | Top-K teacher logits + forbidden mask `F` | Exact O(N) logit match | Suppressing forbidden token classes (e.g., script leakage) with a verified 100% matching vocabulary teacher. |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `RLC-010` · `[T1:UNIV | ALL | SFT,DISTILL | TRAIN,PREFLIGHT | DERIVED | HARD_ASSERT]`
  - **Action:** Accumulate summed token cross-entropy losses across all gradient accumulation microbatches and divide by total active (`label != -100`) tokens across the effective batch.
  - **Applies when:** Any SFT or distillation training with variable sequence lengths and `grad_accum > 1`.
  - **Falsifier / Override (`wrong_if`):** Every microbatch has strictly identical active token count.
  - **Check:** `scripts/verify_pipeline.py:check_grad_accum_length_invariance`
  - **Evidence:** `FACT-SFT-GA-LENGTH-BIAS`.

- **ID & Scope:** `RLC-011` · `[T1:UNIV | ALL | SFT,DISTILL | DATA,TRAIN | MEASURED | HARD_ASSERT]`
  - **Action:** Stratify batches and scale replay token weights (`<= 10x`, constant weight sum) so general replay carries its target share (20–40%) of active token mass rather than row count.
  - **Applies when:** Mixing long domain completions with shorter general replay examples.
  - **Falsifier / Override (`wrong_if`):** Domain and replay completions have matched token length distributions within +/-10%.
  - **Check:** `scripts/verify_pipeline.py:check_replay_token_mass`
  - **Evidence:** `FACT-SFT-REPLAY-DILUTION` ([scientific-coding RLVR case study](../case_studies/flumah_rlvr.md#replay-token-mass)).

- **ID & Scope:** `RLC-012` · `[T1:UNIV | ALL | SFT,DISTILL | TRAIN | MEASURED | HIGH]`
  - **Action:** Replace near-zero-CE (`<0.01`) self-replay with explicit forward `ref_kl` (`lambda_kl` 0.05–0.15) plus `>= 1%` background data anchored strictly to unmodified base logits.
  - **Applies when:** Base model already predicts its own self-replay rows at near-zero CE.
  - **Falsifier / Override (`wrong_if`):** External high-entropy replay matches domain target CE and prevents held-out drift.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-SFT-REPLAY-DILUTION`.

- **ID & Scope:** `RLC-013` · `[T1:UNIV | ALL | SFT,DISTILL | TRAIN | MEASURED | HIGH]`
  - **Action:** Prefer on-policy `OPD` (exact tokenizer match, `T=1.0`, `top_p=1.0`, `G=2`, `<=15k` steps) or `SDFT` on capable reasoning models; pilot `DFT` against `CE + ref_kl` when offline SFT is required.
  - **Applies when:** Base reasoning model solves tasks within `pass@k` and off-policy CE risks overwriting native verification.
  - **Falsifier / Override (`wrong_if`):** Cold-start new special tokens or dramatic persona shifts outside student support.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-SFT-OFFPOLICY-SHOCK`, `FACT-DFT-REWEIGHT`, `FACT-SDFT-VS-FACTSFT` ([scientific-coding RLVR case study](../case_studies/flumah_rlvr.md#sdft-vs-factsft)).

- **ID & Scope:** `RLC-014` · `[T1:UNIV | ALL | DISTILL | TRAIN | DERIVED | HARD_ASSERT]`
  - **Action:** Exclude both top-K and forbidden tokens `F` from the student tail bin (34th forbidden bin, target 0) and add `-lambda_forb * log(1 - q(F))` so forbidden logits get strictly positive push-down gradient.
  - **Applies when:** Sparse top-K logit distillation with an explicit forbidden-token mask `F`.
  - **Falsifier / Override (`wrong_if`):** Full dense teacher logits are distilled without top-K truncation or masking.
  - **Check:** `scripts/rl_runtime_guard.py:check_advantage_and_replay`
  - **Evidence:** `FACT-SPARSE-KL-34BIN`, `FACT-MULTILINGUAL-KL-EVAL` ([multilingual KL case study](../case_studies/qwen4_multilingual_kl.md#sparse-kl-eval)).

- **ID & Scope:** `RLC-015` · `[T1:UNIV | ALL | SFT,DISTILL | DATA,PREFLIGHT | MEASURED | DIRECTIONAL]`
  - **Action:** Audit tokenized lengths under the exact target tokenizer, drop (never mid-truncate) oversized rows, assert 100% unmasked EOS and `finish_reason == "stop"`, and never supervise empty or foreign boilerplate `<think>`.
  - **Applies when:** Preparing SFT or distillation training corpora for reasoning models.
  - **Falsifier / Override (`wrong_if`):** Target model has no thinking channel and explicitly trains truncated continuations.
  - **Check:** `scripts/rl_runtime_guard.py:check_batch_masks`
  - **Evidence:** `FACT-EMPTY-THINK-COLLAPSE`, `FACT-DOMAIN-SFT-CLEANROOM` ([domain SFT case study](../case_studies/kessan_domain_sft.md#domain-sft-pitfalls)).

- **ID & Scope:** `RLC-016` · `[T1:UNIV | ALL | DISTILL,SFT,RLVR | DATA | MEASURED | HIGH]`
  - **Action:** Strip numbering, titles, and negative pink-elephant instructions from context cards into plain technical bullets; use lexicon-locked prefixes (`loss_mask = 0`) and a 100% CoT attribution-leak gate for wall-breaking traces.
  - **Applies when:** Running `SDFT` or hint-bootstrapped trace generation on reasoning models.
  - **Falsifier / Override (`wrong_if`):** Model emits direct answers with no explicit reasoning channel.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-SDFT-ATTR-LEAKS`, `FACT-POS-SURPRISE-SFT`.

- **ID & Scope:** `RLC-017` · `[T1:UNIV | ALL | SFT,SERVE,EVAL | DATA,SERVE,TRAIN | MEASURED | DIRECTIONAL]`
  - **Action:** Decode with `skip_special_tokens=False` whenever models emit special thinking or XML tool tags, and avoid untying shared input/output embedding tables during adapter training (train only targeted token indices or an isolated low-LR `lm_head` LoRA; see `ops/framework_errata.md`).
  - **Applies when:** Decoding reasoning/tool models or extending embeddings/unembedding layers with PEFT.
  - **Falsifier / Override (`wrong_if`):** Tokenizer has zero special control tags in completions and embeddings are explicitly untied.
  - **Check:** `scripts/rl_runtime_guard.py:check_batch_masks`
  - **Evidence:** `FACT-DOMAIN-SFT-CLEANROOM` ([domain SFT case study](../case_studies/kessan_domain_sft.md#domain-sft-pitfalls)).

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

- **Never use raw 33-bin tail complement with masked forbidden tokens** (`T1:UNIV | DERIVED`): Negative gradient pushes forbidden logits upward whenever `p_tail > q_tail` (`FACT-SPARSE-KL-34BIN`).
- **Never train boilerplate template rationales or mid-JSON sliced prompts** (`T1:UNIV | MEASURED`): Identical rationale templates induce verbatim regurgitation and destroy rare-event reasoning (`FACT-DOMAIN-SFT-CLEANROOM`).
- **Never serve multilingual prose at `presence_penalty = 1.5`** (`T1:UNIV | MEASURED`): High presence penalty inflates cross-language foreign word leakage 3.4–13.9x (`FACT-PRESENCE-PENALTY-MIX`).
- **Never trust mismatched chat templates across teacher and student** (`T1:UNIV | MEASURED`): Encode answer tokens once with the student tokenizer, strip leading newlines, and append identical `ans_ids` to each model's official prompt IDs.

### What Did NOT Work (revisit when...)

| Attempt | Failure Mode | Revisit When |
|---|---|---|
| Positive-only surprise-weighted spliced-hint SFT | Sharp math regression and doubled repetition loops ([case study](../case_studies/flumah_rlvr.md#positive-surprise-sft)) | Signed reverse-KL negative gradients (`SDFT`) included |
| Off-policy sibling-teacher CE when student `pass@8` is already high | Regressed native verification and coding accuracy ([case study](../case_studies/flumah_rlvr.md#off-policy-shock)) | Student base `pass@k` near 0% (cold-start gap) |
| Pure on-policy `SDFT` for radical literary persona shift | Plateaued early without leaving base prose register ([case study](../case_studies/mimic_style_dpo.md#context-distilled-pairs)) | Pair with open-book context-distilled SFT + anti-loop DPO |
| Raw row-ratio replay & zero-CE self-replay | Effective replay mass collapsed to low single digits ([case study](../case_studies/flumah_rlvr.md#replay-token-mass)) | Exact token-mass weighting + forward `ref_kl` |
| Naked `DFT` on brand-new unseen special tokens | Near-zero `p_t` downweights gradients and stalls new syntax | Hybrid warmup or `CE + ref_kl` on novel tokens |

---

## 6. What to Check (Executable Gates & Exit Criteria)

1. **GA length-invariance & replay mass:** Run `scripts/verify_pipeline.py:check_grad_accum_length_invariance` and `check_replay_token_mass` asserting exact token-mean match (`tol <= 1e-6`) and replay token share within `+/- 0.05` of target.
2. **Mask, EOS, and special-token check:** Run `scripts/rl_runtime_guard.py:check_batch_masks` asserting 0 prompt leak, `require_eos_unmasked=True`, `skip_special_tokens=False`, `skipped_train_rate <= 0.01`, and `skipped_val_count == 0`.
3. **Forbidden gradient sign check (sparse KL):** Pass forbidden-token gradients to `scripts/rl_runtime_guard.py:check_advantage_and_replay(forbidden_token_grads=...)` asserting every forbidden gradient is strictly `> 0`.
4. **Binary `GO` exit criteria:** `verify_pipeline.py --self-test` exits 0, `skipped_val_count == 0`, effective replay token share sits in `[0.20, 0.40]` (or active `ref_kl` verified), and 0% CoT attribution leaks across 20 sampled teacher traces.

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Loop Link |
|---|---|---|---|
| General capability drops after domain SFT | Row-ratio replay dilution or zero-CE self-replay | Run `check_replay_token_mass` and check base replay CE | [T7_eval_drop.md](../playbooks/triage/T7_eval_drop.md) |
| Forbidden token rate rises during sparse KL | Forbidden set `F` left inside student 33rd `q_tail` bin | Check sign of `dL/dz_f` via `check_advantage_and_replay` | [T6_reward_hack.md](../playbooks/triage/T6_reward_hack.md) |
| `<think>` vanishes or explodes in 2 steps | Empty `<think>` supervision or `skip_special_tokens=True` | Run `check_batch_masks` on decoded `dataset[0]` | [T3_reasoning_collapse.md](../playbooks/triage/T3_reasoning_collapse.md) |
| Loops surge after offline SFT | Exposure bias, mid-truncated `<think>`, or high off-policy KL | Compare `loop_rate` on `4096t` eval vs `SDFT`/`DFT` | [T4_loops_and_cutoffs.md](../playbooks/triage/T4_loops_and_cutoffs.md) |
