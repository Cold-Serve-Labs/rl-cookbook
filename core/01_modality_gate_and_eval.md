---
doc_id: core-01-modality-gate-eval
tier: T1:UNIV
arch: [ALL]
obj: [EVAL, RLVR, SFT, DISTILL, SERVE]
stage: [PREFLIGHT, DATA, EVAL]
preconditions: ["Base model accessible for diagnostic rollouts", "Target verifier or eval suite defined before Step 0"]
last_verified: 2026-12-07
---

# Core 01 — Modality Gate, Escalation Ladder & Powered Evaluation

## 1. Crux & Routing
- **Crux:** Decide whether a failure belongs in runtime tooling (`E0`), supervised/on-policy distillation (`E1`), or reinforcement learning (`E2`), and power held-out evaluations to clear MDE before touching weights.
- **Read when:** Starting any new capability improvement, selecting a distillation teacher, designing an RL task pool, or sizing held-out evaluation suites.
- **Skip when:** Your modality and powered evaluation harness are already frozen and you are debugging live training dynamics (jump to `core/02`..`core/06`).
- **Rule IDs:** `RLC-001` .. `RLC-007`

---

## 2. Mental Model & Invariants

Most wasted post-training compute fails before Step 1: training weights for problems that belong in deterministic runtimes, splitting RL's sparse ~O(1) bit/episode signal across unrelated task families, distilling a teacher whose traces overflow `max_seq_len`, or promoting noise inside underpowered evaluation splits.

### 2.1 The Method Escalation Ladder (`E0 -> E1 -> E2`)
Walk this ladder in strict order and stop at the first rung that clears your target metric:
- **`E0` — Runtime Verification & Typed Tools (Zero Weight Edits):** Attach a blind compile/test/oracle retry loop, typed domain calculator, or serving-level repetition guardrail (`DRY-C`) to the frozen base model. When >50% of base failures are 1-line syntax, compiler, or arithmetic slips and base `pass@8` is already high, `E0` often matches or exceeds single-turn RL with zero catastrophic forgetting (`FACT-MODALITY-RUNTIME-01`).
- **`E1` — Supervised / On-Policy Distillation (`SFT`, `DFT`, `OPD`, `SDFT`) or Preference (`LN-DPO`, `FTPO`):** Use dense O(N)-bit token supervision when `E0` plateaus with 25–50% real non-syntax failures, when base `Pass@1` sits below 20%, or when the goal is format, domain schema, style, or rule injection.
- **`E2` — Single-Scope RLVR / Multi-Turn RL:** Escalate to `E2` only after `E0` and `E1` plateau (or base sits in `20%–75%` on one tightly bounded capability) and only when the held-out suite clears MDE.

<a id="screening-math"></a>
### 2.2 Learnability Separation (Three Distinct Screening Quantities)
Do not conflate suite-level readiness with per-prompt filtering:
1. **Suite-level Base `Pass@1` (`<20%`, `20%–75%`, `>75%`):** Partitions `[0%, 100%]` cleanly for `E0`/`E1`/`E2` routing. Below 20%, sparse binary RL stalls on zero-variance groups (route to `E1` warmup). Between 20% and 75% on a single narrow scope, `E2` RLVR is learnable once held-out MDE is cleared. Above 75% with high `pass@8`, RL mostly sharpens `pass@k -> pass@1` (arXiv:2504.13837) — try `E0` verification once; if `E0` is already exhausted, narrow to a targeted `E1` slice rather than looping back to `E0`.
2. **Per-prompt 1-turn screening (`s/8` empirical `mean@8`):** Screen candidate prompts with 8 draws per prompt, never 4. A task with true solve probability `p = 0.8` hits 4/4 exactly `0.8^4 = 40.96%` of the time, falsely discarding learnable prompts; 8 draws cut false saturation to `0.8^8 = 16.8%` (`FACT-EVAL-SCREEN-8`). Keep the non-zero-variance 1–7/8 band (12.5%–87.5%; core high-SNR band 2–6/8 = 25%–75%).
3. **Per-prompt multi-turn screening (3-turn `s/8`):** When running multi-turn RL, screen on 3-turn solve rate (25%–75%), never 1-turn solve rate (tasks that are 2/8 in 1 turn collapse to saturated 8/8 across 3 repair turns).

<a id="mde-power"></a>
### 2.3 Evaluation Power, MDE & Non-Inferiority Math
For paired binary task differences $d_i = \hat{p}_{1,i} - \hat{p}_{0,i}$ across `n` prompts with `K` independent stochastic draws per prompt, the paired standard error under cross-task effect SD $\sigma_\Delta$ and average two-arm within-task Bernoulli variance $2\bar{p}(1-\bar{p})$ is:
$$\mathrm{SE}(n, K) = \frac{\sqrt{\sigma_\Delta^2 + 2\bar{p}(1-\bar{p})/K}}{\sqrt{n}}$$
Distinguish the **two-sided 95% CI half-width** ($1.96 \cdot \mathrm{SE}$) from the **80%-power Minimum Detectable Effect** ($(z_{0.975} + z_{0.80}) \cdot \mathrm{SE} = 2.80 \cdot \mathrm{SE}$). Under a conservative mid-band benchmark model ($\sigma_\Delta = 0.20$, $2\bar{p}(1-\bar{p}) = 0.40$):
- `n = 12, K = 1`: `SE = 19.1 pp`, 95% CI half-width 37.5 pp, 80%-power MDE 53.6 pp (1 flipped task = 8.3 pp) -> unusable for promotion; expand to `>= 60` tasks.
- `n = 30, K = 8`: `SE = 5.5 pp`, 95% CI half-width 10.7 pp, 80%-power MDE 15.3 pp -> far wider than typical 5–6 pp multi-turn RL lifts (arXiv:2410.02089).
- `n = 40, K = 4`: `SE = 5.9 pp`, 95% CI half-width 11.6 pp, 80%-power MDE 16.6 pp -> halving `K` from 8 to 4 more than offsets increasing `n` from 30 to 40.
- `n = 60, K = 8`: `SE = 3.9 pp`, 95% CI half-width 7.6 pp, 80%-power MDE 10.8 pp -> minimum viable floor for large SFT/DPO shifts.
- **`n = 120, K = 8` -> `n = 150, K = 16`:** `SE = 2.7 -> 2.1 pp`, 95% CI half-width 5.4 -> 4.1 pp, 80%-power MDE **7.7 -> 5.8 pp** -> minimum viable promotion bar for modest RL lifts (`FACT-EVAL-MDE-POWER`).

Use **paired bootstrap non-inferiority** (`K >= 16`, lower CI bound margin ~1.5 pp) for regression floors rather than hard point cutoffs at Base `mean@8` (a point cutoff fails ~50% of the time when Base is merely re-evaluated against itself). Keep checkpoint-selection splits strictly separate from final-report splits to eliminate winner's curse.

### 2.4 Pre-GPU Teacher Dominance & Target-Engine Morphology
- **Teacher dominance gate:** Before renting GPUs for distillation, run 30 hard verifiable tasks under the exact student tokenizer and target `max_seq_len`. Require `>= 20%` (6/30) net trainable teacher-only solves that finish cleanly below `max_seq_len` and beat student `pass@4`.
- **Precision morphology invariance:** Never assume loop failure modes on a 4-bit local quant match native BF16/FP8 training/serving engines. Run a 10-call morphology pilot on the target engine and precision before writing loop detectors or mining anti-loop pairs (`FACT-MORPHOLOGY-BF16-VS-W4`).

---

## 3. Decision Flowchart / Table

```mermaid
flowchart TD
    Q0["Inspect raw base failing rollouts (LOOK)"] --> Q1{">50% syntax/calc slips or Pass@1 > 75%?"}
    Q1 -->|"Yes (E0 Not Tried)"| E0["E0: Deploy compile retry, typed tool, or DRY-C"]
    Q1 -->|"No (or E0 Tried)"| Q2{"Base Pass@1 < 20% or style/domain task?"}
    Q2 -->|"Yes"| E1["E1: Run SFT/DFT/OPD/SDFT or LN-DPO"]
    Q2 -->|"No: 20-75% Band"| Q3{"Single narrow scope & held-out clears MDE?"}
    Q3 -->|"No"| FIX["Narrow scope or expand eval suite first"]
    Q3 -->|"Yes"| E2["E2: Screen s/8 pool -> launch RLVR"]
```

| Measurable Precondition | Chosen Path | Rationale |
|---|---|---|
| >50% 1-line compiler/syntax errors or `Pass@1 > 75%` (`pass@8` high) | `E0` compile-retry loop (full-file rewrite `<300` lines; targeted diffs when rewrites exceed context/latency) | Matches or exceeds single-turn RL with zero forgetting (`FACT-MODALITY-RUNTIME-01`, `FACT-MODALITY-RETRY-FMT`). |
| Multi-digit arithmetic errors on small-active models | `E0` typed domain calculator matching exact benchmark units | Eliminates decimal/inversion slips; never attach unit-mismatched tools (`FACT-MODALITY-TYPED-TOOL`). |
| Base `Pass@1 < 20%` or new schema/knowledge | `E1` SFT / `OPD` / `SDFT` warmup | Dense O(N)-bit supervision avoids zero-variance RL cliffs. |
| Single scope; `Pass@1` 20–75%; `n >= 120`, `K >= 8` | `E2` RLVR or multi-turn RL on `1–7/8` screened pool | Sufficient gradient variance and statistical power (`RLC-002`..`RLC-004`). |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `RLC-001` · `[T1:UNIV | ALL | RLVR,SFT,SERVE | PREFLIGHT,EVAL | MEASURED | HIGH]`
  - **Action:** Inspect raw failing base rollouts first; if >50% are 1-line syntax, compiler, or arithmetic slips and `pass@8` is high, deploy `E0` compile-feedback retries or typed calculators before weight training.
  - **Applies when:** Before provisioning GPU compute for any post-training job.
  - **Falsifier / Override (`wrong_if`):** Residual failures are conceptual or multi-step reasoning walls with base `pass@8` below 50%.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-MODALITY-RUNTIME-01`, `FACT-MODALITY-RETRY-FMT`, `FACT-MODALITY-TYPED-TOOL` ([scientific-coding RLVR case study](../case_studies/flumah_rlvr.md#runtime-vs-rl), [domain SFT case study](../case_studies/kessan_domain_sft.md#typed-calculators)).

- **ID & Scope:** `RLC-002` · `[T1:UNIV | ALL | RLVR,MULTITURN | PREFLIGHT,DATA | MEASURED | HIGH]`
  - **Action:** Target one tightly bounded capability per RLVR run with suite base `Pass@1` in 20–75%; route `<20%` to `E1` warmup and `>75%` with high `pass@8` to `E0` verification.
  - **Applies when:** Selecting task pools and deciding between `E0`, `E1`, and `E2`.
  - **Falsifier / Override (`wrong_if`):** Dense, non-hackable partial rewards provide smooth gradient signal below 20% `Pass@1`.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-MODALITY-RUNTIME-01`, `FACT-EVAL-MDE-POWER`.

- **ID & Scope:** `RLC-003` · `[T1:UNIV | ALL | RLVR,MULTITURN | DATA,PREFLIGHT | DERIVED | HIGH]`
  - **Action:** Screen candidate RL prompts using 8 samples per prompt (`s/8` `mean@8`), keeping the non-zero-variance 1–7/8 band (core 2–6/8) and dropping 0/8 walls and saturated 8/8 binary ceilings.
  - **Applies when:** Filtering prompt pools for GRPO or multi-turn RLVR.
  - **Falsifier / Override (`wrong_if`):** Deterministic or continuous rewards where single-sample variance is already well-measured.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-EVAL-SCREEN-8`.

- **ID & Scope:** `RLC-004` · `[T1:UNIV | ALL | EVAL,RLVR,SFT,DPO | EVAL,PREFLIGHT | DERIVED | HIGH]`
  - **Action:** Compute paired-bootstrap 95% CI half-width (`1.96*SE`) and 80%-power MDE (`2.80*SE`) before launching (`n >= 60` minimum; `n >= 120–150` at `K >= 8–16` for ~5.8–7.7 pp MDE); enforce paired non-inferiority floors and separate selection from report splits.
  - **Applies when:** Designing or interpreting any model comparison or promotion gate.
  - **Falsifier / Override (`wrong_if`):** Expected effect size exceeds 20 pp with zero inter-task variance.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-EVAL-MDE-POWER`.

- **ID & Scope:** `RLC-005` · `[T1:UNIV | ALL | DISTILL,SFT | PREFLIGHT,DATA | MEASURED | HIGH]`
  - **Action:** Evaluate 30 hard verifiable tasks under the student tokenizer and target `max_seq_len` before renting GPUs; proceed only if `>= 20%` (6/30) yield clean in-budget teacher-only solves over student `pass@4`.
  - **Applies when:** Selecting a frontier or larger sibling teacher for offline SFT or OPD.
  - **Falsifier / Override (`wrong_if`):** Student base solve rate is near 0% and teacher median length is `<50%` of `max_seq_len`.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-TEACHER-DOMINANCE` ([multilingual KL case study](../case_studies/qwen4_multilingual_kl.md#teacher-dominance-gate)).

- **ID & Scope:** `RLC-006` · `[T1:UNIV | ALL | SERVE,EVAL,DPO | PREFLIGHT,EVAL | MEASURED | MEDIUM]`
  - **Action:** Run a 10-call morphology pilot on the exact target inference engine and quantization before writing loop detectors or mining anti-loop pairs; separate BF16/FP8 rumination from 4-bit verbatim loops.
  - **Applies when:** Diagnosing or training against repetition loops or non-termination.
  - **Falsifier / Override (`wrong_if`):** Training and production serving run on the exact same engine and numeric precision.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-MORPHOLOGY-BF16-VS-W4` ([multilingual KL case study](../case_studies/qwen4_multilingual_kl.md#morphology-pilot)).

- **ID & Scope:** `RLC-007` · `[T1:UNIV | ALL | EVAL | EVAL,PREFLIGHT | MEASURED | HARD_ASSERT]`
  - **Action:** Hard-mark `stop_reason != "stop"` or empty/short outputs invalid before scoring, verify identical `grader_sha` across arms, assert zero 13-gram train-eval overlap on non-empty leak files, and publish per-slice breakdowns.
  - **Applies when:** Every automated or LLM-judged evaluation run.
  - **Falsifier / Override (`wrong_if`):** Never waive validity gating or train-eval isolation.
  - **Check:** `scripts/rl_runtime_guard.py:check_eval_harness`
  - **Evidence:** `FACT-DETECTOR-COLLAPSE`, `FACT-EVAL-MDE-POWER` ([style DPO case study](../case_studies/mimic_style_dpo.md#per-slice-eval)).

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

- **Never run broad multi-family single-turn RL on small budgets** (`T1:UNIV | MEASURED`): Mixing 10+ task families with `<1` visit per task flattens reward curves inside noise (`FACT-MODALITY-RUNTIME-01`).
- **Never attach unit-mismatched domain calculators** (`T1:UNIV | MEASURED`): Binding a hardcoded-unit tool to a benchmark in different units corrupts valid readings and drops QA accuracy sharply (`FACT-MODALITY-TYPED-TOOL`).
- **Never promote on greedy decoding when models loop or on `CI` crossing zero** (`T1:UNIV | DERIVED`): Point shifts of +1 to +4 pp whose 95% CI includes 0 are sampling noise, not gains (`RLC-004`).
- **Avoid trusting empty-string or truncated outputs in detector/LLM-judge scores** (`T1:UNIV | PILOT`): Classifiers can score empty strings as 0% AI (`FACT-DETECTOR-COLLAPSE`).

### What Did NOT Work (revisit when...)

| Attempt | Failure Mode | Revisit When |
|---|---|---|
| Broad multi-pool single-turn GRPO on small rollout budgets | Flat reward curves; held-out 95% CIs crossed zero ([case study](../case_studies/flumah_rlvr.md#runtime-vs-rl)) | Single narrow scope with large rollout budget and `n >= 120` eval |
| Single-round freeform Python calculator on high-precision filings | Low accuracy from syntax/typo failures with zero retry ([case study](../case_studies/kessan_domain_sft.md#typed-calculators)) | Multi-round (`>=3`) typed parsers with schema validation |
| `SEARCH/REPLACE` diffs on short (`<300`-line) reasoning repairs | Higher latency and token overhead verifying hunk lines ([case study](../case_studies/flumah_rlvr.md#retry-format-ab)) | Large files where full rewrites exceed latency/context limits |
| Distilling fixed-high reasoning teachers into tight SFT sequence caps | High teacher truncation rate and few net trainable solves ([case study](../case_studies/qwen4_multilingual_kl.md#teacher-dominance-gate)) | Teacher fits cleanly under `max_seq_len` with `>=20%` net solves |

---

## 6. What to Check (Executable Gates & Exit Criteria)

Run before advancing from `E0` to `E1`/`E2`:
1. **Eval harness & leak integrity:** Call `scripts/rl_runtime_guard.py:check_eval_harness` asserting `min_prompt_tokens >= min_expected_tokens`, golden parser self-tests pass, `forbid_empty_pass=True`, non-empty `leak_files` with 0 stride-1 13-gram overlap, and identical `grader_sha`.
2. **Rollout & screening audit:** Run `python3 scripts/inspect_run.py --metrics <path> --rollouts <path> -k 10` to inspect 10 raw decoded rollouts and confirm non-zero variance and validity rate `>= 0.90`.
3. **Binary `GO` exit criteria:**
   - `E0` failure taxonomy confirms `<= 50%` pure syntax/arithmetic errors OR `E0` already exhausted.
   - Candidate prompt pool screened on `s/8` (or 3-turn `s/8` for multi-turn) with `>= 80%` of retained prompts in `1–7/8`.
   - Held-out suite passes `scripts/schemas/eval_report.schema.json` validity gate with `n >= 60` (`n >= 120` for modest RL lifts) and separate selection/report splits.

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Loop Link |
|---|---|---|---|
| Flat RL reward across steps | Mixed multi-family scope or 0/8 / 8/8 dead groups | Check per-group `reward_std` and `s/8` solve counts | [T1_flat_loss_reward.md](../playbooks/triage/T1_flat_loss_reward.md) |
| Held-out score drops despite clean train | Grader SHA drift, stub prompts, or train-eval mismatch | Run `check_eval_harness` on both arms | [T7_eval_drop.md](../playbooks/triage/T7_eval_drop.md) |
| High fake pass rate on collapsed model | Missing validity gate (`""` or truncated outputs scored) | Inspect `format_valid_rate` and `empty_rate` via `inspect_run.py` | [T6_reward_hack.md](../playbooks/triage/T6_reward_hack.md) |
| Loop detector misses live engine loops | Precision morphology gap (BF16 rumination vs 4-bit copy) | Run 10-call morphology pilot on target engine | [T4_loops_and_cutoffs.md](../playbooks/triage/T4_loops_and_cutoffs.md) |
