---
doc_id: core-03-preference-dpo
tier: T1:UNIV
arch: [ALL]
obj: [DPO, FTPO]
stage: [DATA, TRAIN, EVAL, PREFLIGHT]
preconditions: ["Base or E1 checkpoint accessible", "Pairwise preference contrast verified above routing noise"]
last_verified: 2026-12-07
---

# Core 03 — Preference Optimization, Span-Weighted LN-DPO & FTPO

## 1. Crux & Routing
- **Crux:** Align pairwise preferences, suppress localized style tells or clichés, and eliminate long-form repetition loops without sigmoid saturation, length bloat, vocabulary spillover, or craft collapse.
- **Read when:** Designing `LN-DPO`, context-distilled preference pipelines, span-weighted style polish, `lm_head` `FTPO`, or long-form 4096-token anti-loop stages.
- **Skip when:** Injecting new factual knowledge or schemas (`core/02_sft_and_distillation.md`) or training against deterministic code/math oracles (`core/04_rlvr_and_multiturn.md`).
- **Rule IDs:** `RLC-020` .. `RLC-027`

---

## 2. Mental Model & Invariants

<a id="ln-dpo-mechanics"></a>
### 2.1 Length-Normalized DPO (`LN-DPO`) & Shifted Mask Coordinates
Standard sum-logprob DPO sums `log p` across every completion token. Over ~220-token responses, a modest +0.35 nat/token shift balloons to `dc = +80`, driving `1 - sigmoid(margin) ~ 1e-4` by Step 15 and freezing rejected gradients 25–33x below replay (`FACT-DPO-LNDPO-SATURATION`). **Length-Normalized Reference-Anchored DPO (`LN-DPO`)** computes the margin at the same `1/L` scale as replay:
$$\text{margin} = \beta \left(\frac{\Delta_c}{L_c} - \frac{\Delta_r}{L_r}\right), \qquad \Delta_y = \sum_{t} w_{y,t}\big(\log \pi_\theta(y_t) - \log \pi_{\text{ref}}(y_t)\big), \qquad L_y = \sum_t w_{y,t}$$
with `beta` in 2.0–10.0.

**Three masking invariants (shifted next-token coordinates `targets = full_ids[1:]`):**
1. **Prompt-anchored start (`comp_start = prompt_len - 1`):** Never search forward or backward for delimiter tokens (forward search hits system/user tags; backward search breaks when completions quote tags and leaks off-by-1 prompt tokens on pre-closed templates).
2. **Symmetric trailing EOS zeroing:** Assigning non-zero rejected weight to trailing stop/turn-boundary tokens teaches the model *not to stop*, directly inflating runaway cutoffs. Zero trailing EOS on **both** chosen and rejected DPO terms (keep EOS active only in an explicit separate chosen NLL/RPO anchor).
3. **`<think>` verbatim-copy guard:** Rigid word-count prompts cause reasoning models to draft the entire rejected essay inside `<think>`. Reusing that trace as `shared_think` drives `P(rejected | think) ~ 1.0`, teaching DPO to ignore `<think>`. Remove exact word-count prompts, generate neutral plan-only `shared_think` (0 6-gram overlap with `chosen`), and assert `-2.0 <= ref_r_mean <= -0.15`.

### 2.2 Pair SNR, Length Ratios & Surgical Span Weighting
- **Context-distilled on-policy pairs:** Unprompted `Base-vs-Base` pairs often have too little contrast to clear routing noise (staying flat across a 6x LR sweep even when 15-step overfit hits 100%). Sample `chosen` under a crisp style system prompt, sample `rejected` unprompted from the same base, **strip the system prompt at pairing time**, and blind-filter pairs (`FACT-DPO-CONTEXT-DISTILL`).
- **Anti-bloat length ratio & OOD preservation:** Training on near-1.00 chosen/rejected length ratios drives substantial held-out word-count inflation; constrain chosen length to 0.92–0.96x rejected (`FACT-DPO-LENGTH-RATIO`). Include preservation pairs for custom system prompts, explicit formatting requests, and multi-turn chat alongside balanced effort replay.
- **Span-weighted DPO (`build_span_dpo_weights`):** Uniform `1/N` pooling over a ~300-token response dilutes 1–5 token localized tells to `<1.5%` of gradient, trapping uniform DPO between under-fitting tells and wrecking surrounding fluency. Weight localized tell spans (`tell_w = 6.0` vs `base_w = 1.0` or 0.0) using `scripts/verify_pipeline.py:build_span_dpo_weights`.
- **Decoupled batching law:** Never mix ~30-token span-DPO pairs and ~3800-token anti-loop pairs in the same batch — short span pairs deliver ~100x stronger per-token gradients and drive anti-loop validation margin negative (`FACT-DPO-SPAN-VS-MIXED`).

### 2.3 Analytical Mechanism: `lm_head` `FTPO` & `Adam(eps=1e-4)` BF16-Dust Suppression
For lexical cliché suppression with lossless BF16/GGUF mergeability, Final-Token Preference Optimization (`FTPO`, arXiv:2510.15061) adapts `lm_head` alone. Two precision traps corrupt `lm_head` updates:
1. **Uncancelled `log Z` spillover:** Any CE or anchor MSE term on `lm_head` adds `+P(v|x) * h` across all ~200k vocabulary rows, concentrating most update energy off-target into a near-rank-1 matrix that degrades creative writing (`FACT-FTPO-ADAM-EPS`).
2. **BF16 `log_softmax` dust under `Adam(eps=1e-8)`:** Even with exact `log Z`-cancelling relative margins `(lp_c - lp_r) - (ref_c - ref_r)`, finite-precision BF16 `log_softmax` leaves `~1e-7` rounding dust `g_off` on untouched vocabulary rows.
   - Because Adam normalizes by `g / (sqrt(v) + eps)`, setting `eps = 1e-8 << |g_off|` amplifies dust to O(1) unit steps, spilling nearly half of total energy off-target. Raising `eps = 1e-4 >> |g_off|` damps dust by `g_off / eps ~ 1e-3`, cutting off-target energy to `<0.1%` (~1,570x below uncancelled `log Z` at 94.2%/0.06% and ~470–785x below `eps=1e-8` at 47.1%; `FACT-FTPO-ADAM-EPS`).
- **Lexical scope guardrails:** Target strictly whole-word single tokens (`<= 0.1%` corpus frequency — never subword stems or shared punctuation), ban only lexical clichés (never structural punctuation), and stop cleanly within `val_dr` in `[-3.0, -1.2]`.

### 2.4 Long-Form 4096-Token Anti-Loop Mining & Evaluation Integrity
- **Temperature mining blindspot:** Short 300-word evals hide 4096-token collapse, and mining loop pairs at `T=1.0` hides low-entropy clause-echo attractors that fire at eval temperatures (`T=0.50–0.80`). Mine on-policy `4096t` loop pairs at **`T=0.80` and `T=0.50`**, train pure anti-loop LN-DPO, and protect any subsequent gentle register polish with a **50/50 mix of pure `4096t` anti-loop pairs** (`FACT-ANTILOOP-TEMP-MINING`). Avoid stacking more than 3 sequential SFT/DPO passes.
- **Anti-detector & rubric-anchoring discipline:** Optimizing raw AI detectors trades craft for blunt prose and verbatim training-set recall (`FACT-DETECTOR-COLLAPSE`). Evaluate writing in randomized 4-way blind lineups (Candidate, Base, Style-Prompted Base, Frontier) judged by two distinct held-out model families, report per-slice breakdowns, and **never compare comparative side-by-side rubric scores across different judging batches** (judges anchor to the strongest story in the prompt).

---

## 3. Decision Flowchart / Table

| Alignment Target | Recommended Method | Key Scope Constraints |
|---|---|---|
| Global voice / tone shift (weak Base-vs-Base contrast) | Context-distilled `LN-DPO` (`RLC-020`..`RLC-022`) | Strip system prompt; chosen/rejected length 0.92–0.96x; add formatting & multi-turn preservation pairs. |
| Localized 1–5 token structural AI tells | Decoupled surgical span-weighted `LN-DPO` (`RLC-023`) | `tell_w = 6.0`; shifted coordinates; symmetric EOS zeroing; separate stage from `4096t` anti-loop. |
| Pure lexical cliché suppression (lossless GGUF merge) | `lm_head`-only `FTPO` (`RLC-024`) | Exact `log Z` cancellation + `Adam(eps=1e-4)` + whole-word tokens only + stop `val_dr` in `[-3.0, -1.2]`. |
| Long-form `4096t` repetition loops / cutoffs | Multi-temp (`T=0.80/0.50`) anti-loop `LN-DPO` (`RLC-025`) | Mine at `T=0.80/0.50`; low `alpha_nll` (~0.05) on small pools; protect register polish 50/50. |
| Small-active model pleasantness ceiling | Single-pass deterministic span lint or larger active base | Avoid 3-stage weight over-tuning when world-model scale limits craft. |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `RLC-020` · `[T1:UNIV | ALL | DPO | TRAIN | DERIVED | HIGH]`
  - **Action:** Compute DPO margin on mean per-token logprob ratios `beta * (dc/L_c - dr/L_r)` with `beta` in 2.0–10.0 to prevent sigmoid saturation and match replay `1/L` scale.
  - **Applies when:** Preference optimization on multi-sentence or long-form completions (>20 tokens).
  - **Falsifier / Override (`wrong_if`):** Single-token final-logit preference optimization (`FTPO`) where `L_c = L_r = 1`.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-DPO-LNDPO-SATURATION`.

- **ID & Scope:** `RLC-021` · `[T1:UNIV | ALL | DPO | DATA,PREFLIGHT,TRAIN | DERIVED | HARD_ASSERT]`
  - **Action:** Anchor completion masks strictly at shifted index `len(prompt_ids) - 1` (zeroing prompt and excluded `<think>`/prefix spans) and symmetrically zero trailing EOS tokens on both chosen and rejected DPO terms.
  - **Applies when:** All DPO, `LN-DPO`, and span-weighted preference runs.
  - **Falsifier / Override (`wrong_if`):** Supervising EOS strictly inside a separate chosen-only NLL/RPO anchor term.
  - **Check:** `scripts/verify_pipeline.py:check_dpo_prompt_anchored_mask`
  - **Evidence:** `FACT-DPO-SPAN-VS-MIXED`.

- **ID & Scope:** `RLC-022` · `[T1:UNIV | ALL | DPO | DATA | MEASURED | HIGH]`
  - **Action:** Generate `chosen` under a concise system prompt and `rejected` unprompted from the same base, strip the system prompt at pairing time, constrain length ratio to 0.92–0.96x, and add formatting/multi-turn preservation pairs.
  - **Applies when:** Style or voice DPO where unprompted Base-vs-Base contrast is weak.
  - **Falsifier / Override (`wrong_if`):** Unprompted draws already show >3x structural contrast or task intentionally increases output length.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-DPO-CONTEXT-DISTILL`, `FACT-DPO-LENGTH-RATIO` ([style DPO case study](../case_studies/mimic_style_dpo.md#context-distilled-pairs)).

- **ID & Scope:** `RLC-023` · `[T1:UNIV | ALL | DPO | DATA,TRAIN | MEASURED | HIGH]`
  - **Action:** Concentrate rejected weights on localized tell spans via `build_span_dpo_weights`, and decouple short span-polish and long-form `4096t` anti-loop into separate stages to avoid ~100x gradient dilution.
  - **Applies when:** Suppressing localized 1–5 token style tells or pivot phrases without harming fluent surrounding prose.
  - **Falsifier / Override (`wrong_if`):** Target preference shift is uniform across every token in the response.
  - **Check:** `scripts/verify_pipeline.py:check_dpo_prompt_anchored_mask`
  - **Evidence:** `FACT-DPO-SPAN-VS-MIXED` ([style DPO case study](../case_studies/mimic_style_dpo.md#span-weighted-dpo)).

- **ID & Scope:** `RLC-024` · `[T1:UNIV | ALL | FTPO,DPO | TRAIN | MEASURED | HIGH]`
  - **Action:** Train `lm_head` `FTPO` with exact `log Z`-cancelling margins and `Adam(eps=1e-4)` to damp BF16 rounding dust; target whole-word single tokens (`<= 0.1%` frequency) and stop within `val_dr` in `[-3.0, -1.2]`.
  - **Applies when:** Adapting `lm_head` weights under BF16 forward passes.
  - **Falsifier / Override (`wrong_if`):** Pure FP32 end-to-end training with verified off-target row energy `<1%`.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-FTPO-ADAM-EPS` ([style DPO case study](../case_studies/mimic_style_dpo.md#ftpo-adam-eps)).

- **ID & Scope:** `RLC-025` · `[T1:UNIV | ALL | DPO,EVAL | DATA,TRAIN,EVAL | MEASURED | HIGH]`
  - **Action:** Gate long-form prose on 3-seed 4096-token stress tests, mine on-policy loop pairs at `T=0.80` and `T=0.50` (never only `T=1.0`), and protect subsequent gentle register polish 50/50 with pure `4096t` anti-loop pairs.
  - **Applies when:** Aligning long-form writing or prose models susceptible to low-entropy repetition attractors.
  - **Falsifier / Override (`wrong_if`):** Deployment strictly caps generation below 512 tokens with zero `4096t` loops at `T=0.50`.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-ANTILOOP-TEMP-MINING` ([style DPO case study](../case_studies/mimic_style_dpo.md#anti-loop-mining)).

- **ID & Scope:** `RLC-026` · `[T1:UNIV | ALL | DPO,EVAL | EVAL,DATA | PILOT | DIRECTIONAL]`
  - **Action:** Do not optimize raw AI-detector scores; curate preferences with a calibrated judge, verify with an independent held-out model family in 4-way blind lineups, and compare comparative rubric scores only within matched batches.
  - **Applies when:** Evaluating or curating prose, voice, and anti-slop adapters.
  - **Falsifier / Override (`wrong_if`):** Deterministic code/math execution oracle replaces subjective LLM judges.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-DETECTOR-COLLAPSE` ([style DPO case study](../case_studies/mimic_style_dpo.md#detector-autopsy)).

- **ID & Scope:** `RLC-027` · `[T1:UNIV | ALL | DPO | DATA | MEASURED | HIGH]`
  - **Action:** Remove exact word-count prompts that trigger full-drafting inside `<think>`, generate neutral plan-only `shared_think` (0 6-gram overlap with `chosen`), and hard-gate `ref_r_mean` in `[-2.0, -0.15]`.
  - **Applies when:** Answer-only DPO on reasoning models that emit a `<think>` block before answers.
  - **Falsifier / Override (`wrong_if`):** Model has no thinking channel or trains jointly on unshared reasoning traces.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-DPO-CONTEXT-DISTILL`.

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

- **Avoid optimizing raw AI-detector probabilities** (`T1:UNIV | PILOT`): Drives models into blunt short prose and training-corpus memorization while hurting craft (`FACT-DETECTOR-COLLAPSE`).
- **Never mix `~30`-token span pairs and `~3800`-token anti-loop pairs in one batch** (`T1:UNIV | MEASURED`): Causes ~100x gradient dilution that flips anti-loop validation margin negative (`FACT-DPO-SPAN-VS-MIXED`).
- **Never pass a fixed `seed` with `num_samples > 1` on batched rollout APIs** (`T1:UNIV | MEASURED`): Returns byte-identical clones (`unique = 1/K`) and zero contrast pairs; assert `min_uniq >= 2`.
- **Never blindly trust "human" labels in public HF preference splits** (`T1:UNIV | MEASURED`): Inspect raw rows before ingestion — multiple public splits mix synthetic LLM text inside human-labeled subsets.
- **Never push `FTPO` past `val_dr = -3.0` or ban subword stems** (`T1:UNIV | MEASURED`): Over-pushing triggers degenerate token loops, and first-piece BPE bans poison hundreds of benign words.

### What Did NOT Work (revisit when...)

| Attempt | Failure Mode | Revisit When |
|---|---|---|
| Unprompted `Base-vs-Base` blind pairs on low-contrast style | Flat validation margin across wide LR sweep; degraded prose NLL ([case study](../case_studies/mimic_style_dpo.md#context-distilled-pairs)) | Unprompted draws exhibit >3x contrast on target feature |
| Offline prose SFT from reverse-engineered web prompts | Hallucinated unmentioned entities and poor blind coherence ([case study](../case_studies/mimic_style_dpo.md#context-distilled-pairs)) | Strict entity-supported corpora + shared-prefix DPO |
| Unprotected short-pair register polish after anti-loop stage | Re-inflated long-form `4096t` loop cutoffs ([case study](../case_studies/mimic_style_dpo.md#anti-loop-mining)) | 50/50 protection with pure `4096t` anti-loop pairs at low LR |
| Stacking a 4th sequential SFT/DPO pass onto converged adapter | Degraded blind wins, rubric scores, and long-form loops ([case study](../case_studies/mimic_style_dpo.md#anti-loop-mining)) | Fold changes into a clean from-scratch `<=3`-phase run |
| `FTPO` with uncancelled CE/MSE anchor or `Adam(eps=1e-8)` | Heavy off-target `lm_head` vocabulary energy spillover ([case study](../case_studies/mimic_style_dpo.md#ftpo-adam-eps)) | Exact `log Z` cancellation + `Adam(eps=1e-4)` |

---

## 6. What to Check (Executable Gates & Exit Criteria)

1. **Shifted mask & EOS symmetry:** Run `scripts/verify_pipeline.py:check_dpo_prompt_anchored_mask` and `check_dpo_pair_eos_symmetry` on `dataset[0]`, asserting 0 prompt leak, 0 `zero_spans` leak, and 0 trailing EOS weight on both chosen and rejected.
2. **Pair diversity & `<think>` leakage:** Run `scripts/rl_runtime_guard.py:check_rollout_diversity(min_uniq=2)` and `check_batch_masks(forbid_abstention_nll=True, forbidden_rejected_ids=...)` plus verify `-2.0 <= ref_r_mean <= -0.15`.
3. **Bucket balance & `FTPO` spillover:** Pass per-bucket validation losses to `check_advantage_and_replay(bucket_losses=..., max_bucket_ratio=3.0)` and assert `offtarget_vocab_energy <= 0.01` on `FTPO` Step-2 smoke.
4. **Binary `GO` exit criteria:** P0 mask/EOS checks pass, P2 15-step overfit reaches 100% `seen_acc` with clean positive margin, `val_acc > 80%`, and 3-seed `4096t` stress test confirms `loop_rate <= 0.10` at `T=0.80` and `T=0.50`.

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Loop Link |
|---|---|---|---|
| Validation margin flat despite 100% P2 overfit | Weak pair contrast (`Base-vs-Base`) or `1/N` tell dilution | Measure tell ratio between chosen and rejected | [T1_flat_loss_reward.md](../playbooks/triage/T1_flat_loss_reward.md) |
| Loops erupt at 4096 tokens or `T=0.80` | Asymmetric EOS weight, `T=1.0`-only mining, or unprotected polish | Run `check_dpo_pair_eos_symmetry` and `T=0.50` stress probe | [T4_loops_and_cutoffs.md](../playbooks/triage/T4_loops_and_cutoffs.md) |
| Writing quality collapses after `lm_head` `FTPO` | Uncancelled `log Z` or `Adam(eps=1e-8)` BF16 dust spillover | Compute `offtarget_vocab_energy` and `eff_rank` | [T2_kl_spike.md](../playbooks/triage/T2_kl_spike.md) |
| Model passes AI detector but fails blind human review | Detector Goodharting (blunt prose / memorization / `""` bug) | Inspect 10 raw completions (`LOOK`) + validity gate | [T6_reward_hack.md](../playbooks/triage/T6_reward_hack.md) |
