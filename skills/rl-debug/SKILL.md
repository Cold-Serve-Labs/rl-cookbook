---
name: rl-debug
description: "Recursively debug failed, flat, diverging, looping, collapsing, or reward-hacking post-training runs from Layer 0 upward using inspect_run.py, rlc.py triage, dual-format T1-T7 state machines, one-variable PREDICT/wrong_if fixes, planted-error re-verification, and a 3-strike circuit breaker."
license: Apache-2.0
doc_id: skill-rl-debug
tier: T1:UNIV
arch: [ALL]
obj: [ALL]
stage: [DEBUG, TRAIN, EVAL]
last_verified: 2026-12-07
---

# Sub-Skill: `rl-debug` (Recursive Post-Training Triage & Root-Cause Isolation)

Debug every post-training anomaly like a state machine: rule out Layer 0 instrumentation artifacts first, isolate the earliest diverging stage, prove every fix with a planted-error check, and stop blind sweeping after 3 misses.

## Use When
- A kill rule fires (`ABORT` or `WARN`) during SFT, distillation, DPO, FTPO, RLVR, or multi-turn RL.
- Training shows flat loss/reward, KL spikes, NaN gradients, reasoning collapse, loops/cutoffs, reward hacking, or held-out eval regressions.
- Preflight `P1` or `P2` fails and you must localize the exact failing layer.

## Do NOT Use When
- You have not yet run `P0` preflight on a brand-new training setup -> start with `skills/rl-preflight/SKILL.md`.
- Training and unmerged eval are clean, and the drop appears ONLY after weight merge or GGUF quantization -> use `skills/rl-merge-quant/SKILL.md` (and `T5_quant_washout.md`).

## Inputs to Gather First (Before Forming Any Hypothesis)
1. **Run Artifacts:** `metrics.jsonl`, `rollouts.jsonl`, `guard_receipt.json`, last clean checkpoint SHA/step, and recent code/config diff.
2. **Active Scope:** Architecture (`--arch`), objective (`--obj`), and optional mode (e.g., `--mode reasoning_efficiency`).
3. **Kill Rules & Bug Ledger Check:** Confirm `build/rlc.db` is fresh (`python3 scripts/rlc.py build`).

## Step 1 — Layer 0 Artifact, Serving & Eval Check FIRST

Never modify trainer math, LR, or reward weights until Layer 0 is cleared:
- **False greens / absent metrics:** Confirm the metric producer actually executed and did not echo `logprobs == ref_logprobs` (`G4`) or compute KL over prompt 0.0 padding (`lp_gap` poisoning).
- **Serving tag stripping:** Check `skip_special_tokens=False` (`G1`); default `True` strips `</think>` and tool tags, mimicking reasoning collapse.
- **Eval harness & grader drift (`G6`):** Verify `grader_sha == baseline_grader_sha`, real `prompt_token_counts` (not 70-token stubs), non-zero `validity_gate`, and whether the delta clears MDE / 95% CI.
- **Checkpoint corruption guard (`G5`):** Ensure the abort halted BEFORE overwriting `resume.json`; roll back to the last verified clean checkpoint before re-probing.

## Step 2 — Run 4-Group Telemetry Inspection & `LOOK` Rollout Audit

Never eyeball raw logs alone; run the zero-dependency run inspector first:

```bash
python3 scripts/inspect_run.py \
  --run-dir <run_dir> \
  --arch <ARCH> \
  --obj <OBJ> \
  -k 10
```

Inspect all 4 telemetry groups separately:
1. **Outcome:** `reward_mean`, `reward_std`, `pass_rate`, `loss`.
2. **Behavior:** `entropy`, `response_len_mean`, `response_len_p95`, `trunc_rate`, `format_valid_rate`, `think_rate`, `loop_rate`.
3. **Optimizer:** `grad_norm`, `clip_frac`, `pg_loss`, `kl_loss`, `kl_div`, `lr`.
4. **Train-Infer Consistency:** `lp_gap_max`, `lp_gap_mean`, `is_ratio_max`, `is_ratio_p99`.

Read every sampled decoded `(prompt, completion, reward)` triple (`LOOK`). Never diagnose from scalar averages when you have not read 10 actual completions.

## Step 3 — Query the Exact Symptom Triage State Machine

Pull the dual-format L2 triage playbook, matching scoped kill rules, and historical bug ledger entries via `rlc.py triage`:

```bash
python3 scripts/rlc.py triage --symptom <SYMPTOM> --arch <ARCH> --obj <OBJ>
```

| Primary Symptom | Open Triage Playbook | Earliest-Stage First Probe |
|---|---|---|
| Unknown / multi-symptom / kill abort | `playbooks/triage/00_master_triage_loop.md` | L0 artifact check + 10-bug signature catalog |
| Flat loss, flat reward, frozen weights | `playbooks/triage/T1_flat_loss_reward.md` | `model.training` (G3), `G4` clones, `P2` 15-step overfit |
| KL spike, NaN loss, IS/grad blowup | `playbooks/triage/T2_kl_spike.md` | Completion-only `lp_gap`, 4-control A/A & A/C isolation |
| Reasoning collapse or missing think | `playbooks/triage/T3_reasoning_collapse.md` | `skip_special_tokens`, efficiency mode check, `G1` masks |
| Loops, rumination, `max_tokens` cutoffs | `playbooks/triage/T4_loops_and_cutoffs.md` | Target-engine morphology pilot + 4-way cutoff triage |
| Adapter vanishes after merge / quant | `playbooks/triage/T5_quant_washout.md` | `G8` export parity + `proj_kept` vs `cos_delta` |
| Train reward rises, held-out stalls | `playbooks/triage/T6_reward_hack.md` | `check_compile_stub_ev`, `3^G` slop check, top-reward `LOOK` |
| Held-out eval drop or forgetting | `playbooks/triage/T7_eval_drop.md` | `G6` MDE/grader drift, replay token-mass, `WiSE-FT` sweep |

Follow the playbook's **deterministic State-Transition Table** row by row (`L0 -> L1 -> L2 -> L3 -> L4 -> L5 -> L6`). Work through ALL pipeline stages — stopping after fixing the first symptom is a common failure mode.

## Step 4 — Mandatory One-Variable `PREDICT` / `wrong_if` Fix Protocol

Before editing ANY file, output this visible hypothesis block:

```text
HYPOTHESIS:  <exact mechanism at layer L0..L6>
PROBE:       <cheapest command/assertion that falsifies this hypothesis>
PREDICT:     <exact metric, direction, and expected magnitude after 1 fix>
WRONG_IF:    <exact observation that disproves this hypothesis and prunes this branch>
ONE_CHANGE:  <single variable/branch changed; list caller contracts preserved>
```

**Fixing, Not Rewriting:** Before editing a multi-branch helper, enumerate every caller contract so you fix the exact failing branch without collapsing sibling logic. Never change two variables in one probe run (multi-variable fixes are tagged `CONFOUNDED` and cannot prove causation).

## Step 5 — Mandatory Recursive Re-Verification + Planted-Error Check

Fixing code does NOT exit the loop. After every single fix:
1. Re-run the exact failing probe/guard (`python3 scripts/verify_pipeline.py --trace-dir <trace_dir>` + `scripts/inspect_run.py`) FIRST to confirm the user's failing check actually turned green (run `--self-test` for toolkit health).
2. Run a **planted-error check**: inject a deliberate scaled bug on the exact failure mode you fixed and verify the guard/assertion actually reads `FAIL` (prevents false greens!).
3. Run a minimal smoke/replay check (`P1` 2-step trace or targeted replay) and evaluate the symptom check.
4. **Route through the 3-strike circuit breaker `CB`:** if the original symptom is resolved and L0-L6 checks are green, exit to `DONE`; if unresolved and `< 3` misses, return to `L0` of `00_master_triage_loop.md` (max 1 cross-playbook handoff); on 3 misses, halt at `STOP3`. Log every negative result as a pruned branch.

## Step 6 — Circuit Breakers, Human Stop Gate & Invariant Ratchet

- **3-Strike Circuit Breaker:** If 3 consecutive single-variable fixes produce no movement above noise (or `|predicted - actual| > 2x` or wrong sign), **STOP tuning hyperparameters immediately**. Escalate to:
  1. `LOOK` at 20 raw decoded trajectories (successes AND failures).
  2. Line-by-line diff against a known-good reference implementation.
  3. Fresh-eyes independent audit with raw traces + code (not a prose summary).
- **Human Stop Gate:** If diagnosis reveals reward hacking (`T6`), broken evaluation metrics, precision/exactness changes, or a need for paid full-scale re-training, STOP and request explicit human approval before altering any oracle or spending compute.
- **Invariant Ratchet (Mandatory on Closure):** Every newly diagnosed bug MUST add either:
  - A step-0 guard via `scripts/verify_pipeline.py:register_guard` (or `scripts/rl_runtime_guard.py` + `reference/bugs.jsonl` + regression test), OR
  - A negative-result / `wrong_if` row in `reference/facts.jsonl` (rebuilding `build/rlc.db` via `python3 scripts/rlc.py build`).
