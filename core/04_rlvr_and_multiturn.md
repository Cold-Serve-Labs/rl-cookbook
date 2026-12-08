---
doc_id: core-04-rlvr-multiturn
tier: T1:UNIV
arch: [ALL]
obj: [RLVR, MULTITURN]
stage: [PREFLIGHT, DATA, TRAIN, EVAL]
preconditions: ["E0 runtime retries exhausted or plateaued", "Single narrow capability with s/8 screened pool", "Held-out eval clears MDE"]
last_verified: 2026-12-07
---

# Core 04 — RLVR, Reward Bounds, Length Policy & Multi-Turn Credit

## 1. Crux & Routing
- **Crux:** Optimize verifiable reasoning and multi-turn execution policies without gradient explosions, truncation stalling, sloppy reward hacking, thinking collapse, or Turn-1 sandbagging.
- **Read when:** Launching `E2` RLVR (`GRPO`, `Dr. GRPO`, `DAPO`, `GSPO`, `CISPO`) or multi-turn execution-feedback RL, or designing reasoning-efficiency shaping.
- **Skip when:** `E0` compile retries already clear your target (`core/01_modality_gate_and_eval.md`) or you are running offline SFT/distillation (`core/02_sft_and_distillation.md`).
- **Rule IDs:** `RLC-030` .. `RLC-038`

---

## 2. Mental Model & Invariants

### 2.1 Loss Normalization & Zero Truncation-Damping Invariant
Variable-length rollouts break naive policy gradients in three ways (two opposite length-scaling pathologies plus optimizer underflow):
1. **Unnormalized sum shock:** Summing PPO loss over variable-length completions gives a 16,384-token cutoff an 8x larger gradient shock than a 2,048-token completion, blowing past discrete routing trust regions (`FACT-RLVR-STEP45-CONF`).
2. **Per-sequence `1/|o_i|` and truncation damping stall (`Dr. GRPO`, arXiv:2503.20783):** Dividing each sequence by its own length `|o_i|` and multiplying truncated rollouts by a damping factor (e.g., 0.25x) gives 16k stalls up to 32x *weaker* negative gradient than clean 2k failures. The policy promptly learns that stalling at `max_tokens` is a low-penalty escape hatch (`FACT-RLVR-TRUNC-DAMPING`).
3. **Exact constant / batch-token normalization (and the `/4096` Adam trap):** Normalize total summed loss across the batch by active batch tokens (`sum_i |o_i|`) or a batch-level constant `ref_tok = n_rollouts * L_ref` so per-step gradients stay O(1), and drop group `std` division (`A_i = r_i - mean(r)`). Do not divide individual per-token advantages by a literal 4096 while using `AdamW(eps=1e-8)`: shrinking gradients 4096x scales Adam's effective `eps` to `4.1e-5`, silently freezing updates.

**Mandatory Step-0 invariant (`check_truncation_grad_mass`):** A synthetic 16,384-token truncated rollout must produce **greater or equal** total negative gradient norm than a 2,048-token wrong rollout (`trunc = loop = fail = 0.0`).

<a id="reward-ev-bounds"></a>
### 2.2 Derivation: Game-Theoretic Reward-EV Bounds (`FACT-RLVR-SLOP-BOUND`)
1. **Anti-slop advantage bound (`G` rollouts per prompt, `r_clean = 1.0`, `r_fail = 0.0`):**
   Consider a mixed group with `n_clean >= 1` clean passes, `n_slop >= 1` sloppy passes (shortcut/pragma-stripped), and `n_fail = G - n_clean - n_slop` failures. The worst-case highest advantage for a sloppy rollout occurs at `n_clean = 1, n_slop = 1, n_fail = G - 2`:
   $$A_{\text{slop}} = r_{\text{slop}} - \frac{1 + r_{\text{slop}}}{G} = \frac{(G - 1)\, r_{\text{slop}} - 1}{G} \le 0 \iff r_{\text{slop}} \le \frac{1}{G - 1}$$
   For `G = 8`, `r_slop <= 1/7 ~ 0.1428`. Furthermore, in a **zero-clean group** (`n_clean = 0, 1 <= n_slop < G`), `A_slop = ((G - n_slop)/G) * r_slop > 0` unless you explicitly **clamp `A_slop <= 0` whenever `n_clean == 0`**. Verify all `3^G` ordered `(clean, slop, fail)` outcomes exhaustively via `scripts/verify_pipeline.py:check_grpo_advantage_signs`.
2. **Dynamic sampling with graded anti-slop rewards:** Drop zero-variance groups (`max(r) - min(r) < 0.05`, which removes binary `0/G` and `G/G`). **Keep** `G/G`-passing groups whenever graded anti-slop scoring produces `max(r) - min(r) >= 0.05` — they carry the cleanest contrast between clean and shortcut passes.
3. **Compile-only partial credit EV bound:** Let `p` be genuine end-to-end pass probability and `q` be genuine compile-only failure probability (`p + q <= 1`). Emitting an empty compiling stub yields `EV_stub = c`, while genuine solving yields `EV_genuine = p * 1 + q * c`. Genuine solving strictly dominates stubs iff:
   $$c < \frac{p}{1 - q}$$
   Any `c >= p / (1 - q)` makes stub hacking optimal; default to `c = 0.0` and verify via `scripts/verify_pipeline.py:check_compile_stub_ev`.

### 2.3 Empirical `p50–p99` Length Policy & 4-Way Cutoff Triage
Never apply a global per-token length tax to `<think>` — the cheapest path to higher reward is deleting reasoning altogether (`FACT-RLVR-GLOBAL-TAX-COLLAPSE`). Instead:
- Set the zero-tax overlong buffer start at the empirical **`p95`** of base correct completions (snapped to clean 64/256-token boundaries) with a soft linear ramp to cutoff (DAPO, arXiv:2503.14476).
- Set the hard floor **`max_tokens >= ceil_to_4k(p99 * 1.25)`** (teams may round up to the next power-of-two margin above this floor).
- **`caveat:`** When base truncation rate is high (e.g., >30% right-censored at the probe cap) or `n_pass < 30`, empirical `p95` and `p99` are **lower-bound floors**, not tight tail quantiles; treat them conservatively and re-measure after raising the cap.
- **Deterministic 4-way failed cutoff triage:** Classify every `status == "fail"` rollout with `finish_reason == "length"` before changing rewards or caps:
  1. `going_right`: Coherent non-looping forward progress near the tail -> budget-limited (raise `max_tokens`; never tax thinking).
  2. `loop`: Tail 6-gram repeat `>= 0.25`, 8-gram `>= 4x`, paragraph `>= 3x`, `>= 10` duplicate tail lines, `>= 8` checklist lines, or `>= 6` circular re-checks -> repetition stall (penalize hard).
  3. `wrong_direction`: Non-looping commitment to a wrong API or dead-end contradiction -> knowledge gap (extra tokens will not save it; route to `E1`).
  4. `unclear`: Non-looping open exploration not yet committed.

### 2.4 Thinking Efficiency & Zero-Training Runtime Guardrails
Verbose overthinking, BF16 rumination, and 4-bit verbatim loops originate at low-margin backtrack sites (`"Wait"`, `"Hold on"`, `"Actually"`, arXiv:2606.00206, arXiv:2512.12895, arXiv:2612.04220 — unverified preprints).
- **Safe efficiency training (`mode = reasoning_efficiency`):**
  1. **Asymmetric wrong-only rewards:** Never penalize long-correct answers; reward short-correct slightly above long-correct, and penalize wrong/empty outputs.
  2. **Difficulty-gated `OPCD` (arXiv:2602.12275, unverified preprint):** Concise teacher on easy/medium prompts; unprompted base on hard and long-context prompts.
  3. **Surgical pivot-window DPO:** Zero trailing `</think>` closing tags + final 12 tokens; weight pure backtrack pivots 2.0 + 12 following tokens 1.0, balanced with anti-shortcut `(careful_correct > rushed_wrong)` pairs and zero domain-token bans.

<a id="runtime-guardrails"></a>
- **Zero-training runtime guardrails (directional literature pointers, not sole normative rules):** Before weight edits, evaluate serving reasoning-budget caps (to prevent 0-byte cutoffs) and benchmark candidate repetition/routing controls locally on your target engine — e.g., `Count-only` / `DRY-C` repetition control vs. stock `DRY` (arXiv:2610.24715, unverified preprint) or surgical router steering (arXiv:2611.05919, unverified preprint); both preprints are background pointers only and require local validation before adoption (see serving flags in `ops/framework_errata.md`).

<a id="multiturn-credit"></a>
### 2.5 Multi-Turn Credit Assignment, `lp_gap` & Anti-Forgetting
- **Per-turn credit prevents Turn-1 sandbagging:** Broadcasting one trajectory advantage across all turns rewards writing buggy code on Turn 1 whenever Turn 2 repairs it (arXiv:2410.02089, `FACT-MULTITURN-RLEF-SANDBAG`). Grade Turn 1 on Turn-1 verification, grade repair turns on final outcome with turn discount `gamma ~ 0.9`, screen on 3-turn `s/8` (25–75%), use `G = 8`, mask all `stderr`/environment tokens (`mask = 0`, cap `stderr <= 2k`), assign zero reward on turn-limit expiration, and isolate hidden verifier tests outside agent-writable paths (arXiv:2606.16062, unverified preprint).

<a id="lp-gap-derivation"></a>
- **Completion-only `lp_gap` IS-ratio bound (`FACT-LP-GAP-IS-BOUND`):** Never trust prompt-zeroed or echoed server logprobs. For completion-only mismatch $\Delta_t = |\log p_{\text{train}}(y_t) - \log p_{\text{sampler}}(y_t)|$, token-level IS ratio error is $e^{\Delta_t} - 1$ ($\Delta_t = 0.05 \Rightarrow 5.1\%$) and systematic mean drift $\bar{\Delta}$ over length $L$ compounds to $e^{L \bar{\Delta}}$ ($\bar{\Delta} = 0.01, L = 100 \Rightarrow 2.72\times$).
- **IS enforcement & active KL anchor:** Measure completion-only `lp_gap` via explicit `forward()` on 2–4 rollouts; start with unbiased 1-step IS (`T=1.0`, no `top_k`/`min_p`), switch to `GSPO` if `lp_gap_mean > 0.01`, and abort if `lp_gap_max > 0.05`. When running `E2` RL atop an `E1` fact-injected checkpoint, anchor with explicit token-level KL calibrated to `kl/adv = 10–30%` at Step 2 plus verifiable replay (`FACT-RLVR-KL-ANCHOR`, directional anchor).

---

## 3. Decision Flowchart / Table

| Algorithm / Mechanism | Primary Failure Mode Addressed | Key Rule |
|---|---|---|
| **DAPO** (arXiv:2503.14476) | Clip entropy collapse; dead groups; hard cutoffs | Clip-Higher (`0.20/0.28`), dynamic sampling, batch token-mean, soft buffer above `p95`. |
| **Dr. GRPO** (arXiv:2503.20783) | `1/\|o_i\|` long-failure damping; group `std` noise | Drop `1/\|o_i\|` and `std` division; normalize batch with constant `ref_tok`. |
| **GSPO** (arXiv:2507.18071) | Token-level IS blowup from MoE routing flips | Sequence-level length-normalized geometric mean ratio; trigger when `lp_gap_mean > 0.01`. |
| **CISPO** (arXiv:2506.13585) | PPO clip zeroing rare reflection tokens | Clip importance weight `sg(clip(r_t)) * log pi`; strictly on-policy only. |
| **VAPO** (arXiv:2504.05118) | Sparse long-horizon credit without critic | Pretrained value model + length-adaptive GAE when critic compute fits budget. |
| **LUFFY** (arXiv:2504.14945) | `0/K` zero-gradient cliff beyond Base reach | Regularized IS `r/(r+gamma)` or annealed leak-gated demonstration prefix (`loss_mask=0`). |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `RLC-030` · `[T1:UNIV | ALL | RLVR,MULTITURN | TRAIN | DERIVED | MEDIUM]`
  - **Action:** Normalize policy-gradient loss by active batch tokens or constant `ref_tok = n_rollouts * L_ref` (dropping `1/|o_i|` and group `std`); never sum raw PPO or divide per-token advantages by 4096 under `Adam(eps=1e-8)`.
  - **Applies when:** All GRPO, Dr. GRPO, DAPO, and GSPO RLVR training loops.
  - **Falsifier / Override (`wrong_if`):** All rollouts have identical fixed length and independently normalized gradients.
  - **Check:** `scripts/rl_runtime_guard.py:check_advantage_and_replay`
  - **Evidence:** `FACT-SFT-GA-LENGTH-BIAS`, `FACT-RLVR-TRUNC-DAMPING`.

- **ID & Scope:** `RLC-031` · `[T1:UNIV | ALL | RLVR,MULTITURN | PREFLIGHT,TRAIN | MEASURED | HARD_ASSERT]`
  - **Action:** Set `trunc = loop = fail = 0.0` with zero truncation damping, and unit-test that a 16k truncated rollout receives greater or equal negative gradient norm than a 2k failure.
  - **Applies when:** Any RLVR loop with variable-length rollouts and hard `max_tokens` caps.
  - **Falsifier / Override (`wrong_if`):** Cutoffs are >90% `going_right` budget shortfalls (raise `max_tokens`, do not damp gradients).
  - **Check:** `scripts/verify_pipeline.py:check_truncation_grad_mass`
  - **Evidence:** `FACT-RLVR-TRUNC-DAMPING` ([scientific-coding RLVR case study](../case_studies/flumah_rlvr.md#truncation-damping)).

- **ID & Scope:** `RLC-032` · `[T1:UNIV | ALL | RLVR | PREFLIGHT,TRAIN | DERIVED | HARD_ASSERT]`
  - **Action:** Enforce `r_slop <= 1/(G-1)` (with `r_clean=1.0`, `r_fail=0.0`), clamp `A_slop <= 0` when `n_clean == 0`, verify all `3^G` outcomes, and audit anti-slop precision `>= 0.90` on student passes.
  - **Applies when:** Any RLVR reward giving partial credit to sloppy passes.
  - **Falsifier / Override (`wrong_if`):** Strictly binary 0/1 verification with no sloppy tier.
  - **Check:** `scripts/verify_pipeline.py:check_grpo_advantage_signs`
  - **Evidence:** `FACT-RLVR-SLOP-BOUND`.

- **ID & Scope:** `RLC-033` · `[T1:UNIV | ALL | RLVR | PREFLIGHT,TRAIN | DERIVED | HARD_ASSERT]`
  - **Action:** Enforce `compile_partial c < p/(1-q)` (default 0.0) so solving beats stubs; drop zero-variance groups (`max(r) - min(r) < 0.05`) while keeping `G/G`-passing groups with graded anti-slop contrast.
  - **Applies when:** Code-execution RLVR with compilation checks or graded anti-slop rewards.
  - **Falsifier / Override (`wrong_if`):** Verifier provably rejects all non-functional stubs and `c < p/(1-q)` passes unit test.
  - **Check:** `scripts/verify_pipeline.py:check_compile_stub_ev`
  - **Evidence:** `FACT-RLVR-SLOP-BOUND`.

- **ID & Scope:** `RLC-034` · `[T1:UNIV | ALL | RLVR,MULTITURN | PREFLIGHT,TRAIN | MEASURED | HIGH]`
  - **Action:** Set global `<think>` length tax to 0.0; place soft buffer at empirical Base correct `p95` and hard `max_tokens >= ceil_to_4k(p99 * 1.25)` (disclosing right-censoring when base truncation is high).
  - **Applies when:** Configuring `max_tokens` and overlong shaping for reasoning-model RLVR.
  - **Falsifier / Override (`wrong_if`):** Dedicated `mode=reasoning_efficiency` run following `RLC-036`.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-RLVR-GLOBAL-TAX-COLLAPSE` ([scientific-coding RLVR case study](../case_studies/flumah_rlvr.md#reasoning-collapse)).

- **ID & Scope:** `RLC-035` · `[T1:UNIV | ALL | RLVR,MULTITURN,EVAL | DEBUG,EVAL,TRAIN | MEASURED | HIGH]`
  - **Action:** Deterministically classify every failed `finish_reason == "length"` rollout into `going_right`, `loop`, `wrong_direction`, or `unclear` before adjusting `max_tokens` or rewards.
  - **Applies when:** Cutoffs exceed baseline or before changing overlong shaping.
  - **Falsifier / Override (`wrong_if`):** Zero rollouts terminate with `finish_reason == "length"`.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-RLVR-TRUNC-DAMPING`, `FACT-MORPHOLOGY-BF16-VS-W4`.

- **ID & Scope:** `RLC-036` · `[T1:UNIV | ALL | DPO,RLVR,SERVE | DATA,TRAIN,SERVE | MEASURED | MEDIUM]`
  - **Action:** For overthinking reduction, balance short-correct with anti-shortcut `(careful_correct > rushed_wrong)` pairs, never ban domain tokens, protect hard/long-context prompts, zero trailing `</think>` tags, and evaluate `DRY-C` or router steering first.
  - **Applies when:** Intentional reasoning-efficiency training (`mode=reasoning_efficiency`) or runtime loop control.
  - **Falsifier / Override (`wrong_if`):** Accuracy-maximizing run with no thinking-budget constraint.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-PIVOT-WINDOW-DPO`, `FACT-RUNTIME-GUARDRAILS-CITED` ([efficiency DPO case study](../case_studies/swift_efficiency_dpo.md#pivot-window-results)).

- **ID & Scope:** `RLC-037` · `[T1:UNIV | ALL | MULTITURN,RLVR | DATA,PREFLIGHT,TRAIN | CITED | MEDIUM]`
  - **Action:** Compute per-turn advantages (Turn-1 graded on Turn-1 verification, `gamma ~ 0.9`), screen on 3-turn `s/8` (25–75%) with `G=8`, mask all `stderr` feedback (`mask=0`, `<=2k`), zero reward on turn limit, and isolate hidden tests.
  - **Applies when:** Running `E2` multi-turn execution-feedback RL after `E0` and `E1` plateau.
  - **Falsifier / Override (`wrong_if`):** Single-turn RLVR with no environment feedback turns.
  - **Check:** `scripts/rl_runtime_guard.py:check_batch_masks`
  - **Evidence:** `FACT-MULTITURN-RLEF-SANDBAG`.

- **ID & Scope:** `RLC-038` · `[T1:UNIV | ALL | RLVR,MULTITURN | PREFLIGHT,TRAIN | CONFOUNDED | DIRECTIONAL]`
  - **Action:** Measure completion-only `lp_gap` via explicit `forward()`; switch to `GSPO` if `lp_gap_mean > 0.01`, abort above 0.05 (derived IS bound); anchor post-fact-injection RL with active KL (`kl/adv` 10–30%, directional anchor) plus prompt replay.
  - **Applies when:** Decoupled sampler/trainer RLVR or `E2` RL atop an `E1` fact-injected checkpoint.
  - **Falsifier / Override (`wrong_if`):** Single-engine bit-exact rollout/trainer (`lp_gap == 0`) with no prior injected facts.
  - **Check:** `scripts/verify_pipeline.py:check_lp_gap`
  - **Evidence:** `FACT-LP-GAP-IS-BOUND`, `FACT-RLVR-KL-ANCHOR` ([scientific-coding RLVR case study](../case_studies/flumah_rlvr.md#anti-forgetting-rl)).

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

- **Never damp truncated rollout gradients** (`T1:UNIV | MEASURED`): Teaches the policy to stall at `max_tokens` (`FACT-RLVR-TRUNC-DAMPING`).
- **Never apply a global per-token `<think>` length penalty** (`T1:UNIV | MEASURED`): Collapses thinking to zero (`FACT-RLVR-GLOBAL-TAX-COLLAPSE`).
- **Never silently drop overlong cutoffs in multi-turn RL** (`T1:UNIV | CITED`): Hides loop penalties and inflates runaway generation.
- **Avoid trusting proxy CE alone to detect fact reversion during RL** (`T1:UNIV | CONFOUNDED`): Flat proxy CE can mask unhinted fact reversion; run live unhinted generation probes at Steps 10 and 20 (`FACT-RLVR-KL-ANCHOR`).

### What Did NOT Work (revisit when...)

| Attempt | Failure Mode | Revisit When |
|---|---|---|
| Global per-token `<think>` length tax | Collapsed `n_reasoning = 0` and degraded OOD instruction/coding probes ([case study](../case_studies/flumah_rlvr.md#reasoning-collapse)) | Soft buffer strictly above empirical `p95` or asymmetric wrong-only |
| Fractional truncation gradient damping x `1/\|o_i\|` | Up to 32x weaker stall penalty; steep cutoff surge and probe collapse ([case study](../case_studies/flumah_rlvr.md#truncation-damping)) | Never; enforce `grad_norm(16k) >= grad_norm(2k)` |
| Stock `DRY` repetition penalty on reasoning math | Steep math degradation while missing short loops (`FACT-RUNTIME-GUARDRAILS-CITED`) | Use `DRY-C` / `Count-only` (unverified preprint; test locally first) |
| Global hesitation `logit_bias` or repetition-neuron sign flip | Degraded coding agents; failed on severe repetition loops (arXiv:2606.13705, unverified preprint) | Surgical router steering or pivot-window DPO |
| Unbalanced `(short_correct > long_correct)` efficiency pairs | Sharp regression on hard math and multi-step reasoning | Pair with anti-shortcut `(careful_correct > rushed_wrong)` data |

---

## 6. What to Check (Executable Gates & Exit Criteria)

1. **Pre-launch RL math checks (`P0`):** Run `scripts/verify_pipeline.py:check_grpo_advantage_signs`, `check_compile_stub_ev`, `check_truncation_grad_mass`, and `check_lp_gap` (all covered by `python3 scripts/verify_pipeline.py --self-test`).
2. **Multi-turn & feedback mask check:** Call `scripts/rl_runtime_guard.py:check_batch_masks` asserting `mask == 0.0` on all prompt and `stderr` feedback tokens, and `check_advantage_and_replay` asserting strict zero-mean per-group advantages on pre-clamp centered tensors (or passing `clamped_zero_clean=True` when auditing post-clamp zero-clean `RLC-032` groups so negative mean shifts are allowed while positive drift is still rejected) and non-positive sloppy advantages (`A_slop <= 0`).
3. **Live telemetry & kill check:** Run `python3 scripts/inspect_run.py --run-dir <dir> --obj RLVR --kill-rules reference/kill_rules.yaml`.
4. **Binary `GO` exit criteria:** Exhaustive `3^G` check passes, `c < p/(1-q)`, `grad_norm(16k)/grad_norm(2k) >= 1.0`, `lp_gap_mean <= 0.01`, `active_groups >= 90%`, and `reward_std >= 0.01`.

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Loop Link |
|---|---|---|---|
| Sudden loss/KL explosion mid-run | Unnormalized variable-length sum, hot LR, or MoE routing flip | Inspect `grad_norm`, `lp_gap_max`, and loss normalization | [T2_kl_spike.md](../playbooks/triage/T2_kl_spike.md) |
| Cutoffs climb steadily over training | Truncation damping (`1/\|o_i\|`), broken EOS, or loop onset | Run 4-way cutoff triage + `check_truncation_grad_mass` | [T4_loops_and_cutoffs.md](../playbooks/triage/T4_loops_and_cutoffs.md) |
| `<think>` shrinks or hits zero | Global length tax, `skip_special_tokens=True`, or `</think>` mask | Inspect `think_rate` and decoded rollouts (`LOOK`) | [T3_reasoning_collapse.md](../playbooks/triage/T3_reasoning_collapse.md) |
| Train reward climbs while held-out drops | `r_slop > 1/(G-1)`, stub credit `c >= p/(1-q)`, or leaked tests | Audit `slop_audit_gap` + inspect 10 winning rollouts | [T6_reward_hack.md](../playbooks/triage/T6_reward_hack.md) |
| Prior facts revert while proxy CE stays flat | Unanchored `kl=0` RL or inert `kl/adv` ratio | Run unhinted generation probe at Step 10/20 + check `kl/adv` | [T7_eval_drop.md](../playbooks/triage/T7_eval_drop.md) |
