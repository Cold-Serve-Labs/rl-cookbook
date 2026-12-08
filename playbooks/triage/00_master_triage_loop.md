---
doc_id: triage-00-master-loop
tier: T1:UNIV
arch: [ALL]
obj: [ALL]
stage: [DEBUG, TRAIN, MERGE, EVAL]
symptoms: [anomaly, kill_abort, triage, debug, failure]
last_verified: 2026-12-07
---

# Master Triage Loop — 7-Layer Recursive Debugging, Kill Recovery & Fault Catalog

Debug every post-training anomaly upstream-to-downstream (`L0 -> L6`). Rule out instrumentation, serving, and eval artifacts before touching trainer math, verify every fix with a planted-error check, and recurse back to `L0` until all layers are green.

## 1. Visual Master Recursive Loop

```mermaid
flowchart TD
    S0["Symptom or Kill-Rule Abort"] --> L0{"L0: Artifact, Serving, or Eval Bug?"}
    L0 -->|"Yes"| FIX["Apply 1 Scoped Fix: PREDICT + wrong_if"]
    L0 -->|"No"| L1{"L1: Step-0 Invariants Pass?"}
    L1 -->|"Fail"| FIX
    L1 -->|"Pass"| L2{"L2: LOOK Rollouts and Base pass_k?"}
    L2 -->|"Base pass_k = 0%"| E1["STOP_RL: Route to E1 SFT or OPD"]
    L2 -->|"Bug or Dead Groups"| FIX
    L2 -->|"Clean"| L3{"L3: Train-Infer Consistency Clean?"}
    L3 -->|"Drift or IS Blowup"| FIX
    L3 -->|"Consistent"| L4{"L4: Optimizer and Behavior OK?"}
    L4 -->|"Diverge or Flat"| FIX
    L4 -->|"Healthy"| L5{"L5: Arch and Merge Survival OK?"}
    L5 -->|"Washout or Arch Bug"| FIX
    L5 -->|"Healthy"| L6{"L6: Held-Out CI and Audit Green?"}
    FIX --> V0{"Re-Run Failing Check + Planted-Error"}
    V0 -->|"Fail (Strike)"| CB
    V0 -->|"Pass"| CB{"Symptom Resolved? (3-Strike CB)"}
    CB -->|"Resolved"| DONE
    CB -->|"Unresolved (< 3 Misses)"| L0
    CB -->|"3 Misses"| STOP3["CIRCUIT BREAKER: LOOK + Ref Diff"]
    L6 -->|"Train Up, Held-Out Flat"| GATE_H["HUMAN GATE: Harden Verifier"]
    GATE_H --> V0
    L6 -->|"All Green"| DONE["Log Fact + Regression Guard -> DONE"]
```

## 2. Deterministic L0-L6 State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | Any anomaly or kill-rule abort | Run `python3 scripts/inspect_run.py --run-dir <dir> --arch <A> --obj <O> -k 10` | Confirm failing telemetry group or kill rule | L0 | Halt compute before overwriting `resume.json` |
| **L0** | Entry from `S0` or `CB` retry | Check `skip_special_tokens`, `lp_gap` prompt-zeroing, `G6` grader SHA & MDE, `G4` echoed logprobs | Real signal, zero parser/serving/eval artifact | L1 or FIX | Fix artifact first; never tune LR for a logging bug |
| **L1** | L0 clean | Run `verify_pipeline.py --trace-dir <dir>` (automatically writes `<dir>/guard_receipt.json` via `GuardSession`) | Exit code 0; G1-G8 `guard_receipt.json` all pass | L2 or FIX | Never run GPUs while L1 invariants are red |
| **L2** | L1 clean | Run `python3 scripts/inspect_run.py --run-dir <dir> -k 10` (`LOOK` decoded rollouts) | Tags intact, variance > 0, base `pass@k > 0%` | L3, E1, or FIX | Base `pass@k = 0%` -> `E1` (`STOP_RL`) |
| **E1** | Base `pass@k = 0%` on target tasks | Exit RLVR; route to `playbooks/method_selector.md` (`E1` SFT/OPD/SDFT warmup) | Base learns non-zero `1-7/8` band | STOP_RL (EXIT_HANDOFF) | Sparse RLVR cannot climb a 0/8 wall |
| **L3** | L2 clean | Run 4-control matrix (`Engine A/A`, alone vs batch, prefill vs decode, `Trainer A/A` & `A/C`) | `lp_gap_mean <= 0.01`, `lp_gap_max <= 0.05` | L4 or FIX | Isolate moving side before bisecting ops |
| **L4** | L3 clean | Inspect 4 telemetry groups (`Outcome`, `Behavior`, `Optimizer`, `Consistency`) + `P2` 15-step overfit | Monotonic healthy learning, bounded KL/clip/entropy | L5 or FIX | 3 misses or pred error > 2x -> `STOP3` circuit breaker |
| **L5** | L4 clean or post-export | Check architecture diffs (`DELTANET`/`LOOPED`/`MOE`) and `check_merge_survival` (`proj_kept`, `cos_delta`) | `proj_kept in [0.90, 1.10]`, `KL <= 1e-3`, arch bounds clean | L6 or FIX | Route post-merge drops to `T5_quant_washout.md` (max 1 hop) |
| **L6** | Train metrics & merge healthy | Run powered held-out eval + audit 10 high-reward trajectories manually | Held-out CI95 clears MDE, zero reward hacking | DONE or GATE_H | Train UP + Held-Out FLAT -> `GATE_H` (`T6`) |
| **FIX** | Defect isolated at L0-L5 | Apply 1 scoped fix with logged `PREDICT` & `wrong_if` | Single lever changed | V0 | Never bundle multiple edits into one probe |
| **V0** | Post-fix verification | Re-run the user's failing check/probe + 2-step `P1` trace + planted-error test | Planted error reads FAIL; user failing check PASS | CB | Failed `V0` counts as 1 strike toward `CB` |
| **CB** | 3-strike circuit breaker | Compare user trace outcome against `PREDICT` & track miss/handoff count | Symptom resolved? Or `< 3` misses? (max 1 cross-file hop) | DONE, L0, or STOP3 | 3 misses or >1 cross-file handoff -> `STOP3` |
| **GATE_H** | Reward hack or oracle defect at `L6` | Pause for human sign-off; harden verifier or reward definition per `T6_reward_hack.md` | Explicit human approval + hardened verifier | V0 | Never modify held-out oracle without human sign-off |
| **DONE** | All L0-L6 gates green | Log root cause into `facts.jsonl` + persist step-0 regression guard | `inspect_run.py` `HEALTHY` + `guard_receipt.json` green | DONE | Cleared to resume or promote run |
| **STOP3** | 3 consecutive misses or hop cap tripped | Halt knob tuning; `LOOK` 20 raw trajectories + diff against clean reference implementation | Fresh-eyes audit or human re-scope | STOP3 | Escalate before spending additional compute |

## 3. Kill-Rule Recovery & Rollback Matrix

Every kill rule must abort **before** writing checkpoints or `resume.json` (`G5`). On abort, match the trigger below:

| Kill Condition | Linked Triage Loop | Immediate Rollback Action | Precondition Before Resume |
|---|---|---|---|
| Non-finite `NaN` / `Inf` metric | `playbooks/triage/T2_kl_spike.md` | Halt pre-save; load last verified clean SHA (`G5`) | Root cause fixed + `P0` & `P1` green |
| Frozen delta (`\|\|dW\|\|/\|\|W\|\| < 1e-4`) | `playbooks/triage/T1_flat_loss_reward.md` | Halt; verify `model.train()` (`G3`) & `adv_div`/`eps` | `P2` 15-step overfit reaches 100% |
| Sustained cutoffs / loops | `playbooks/triage/T4_loops_and_cutoffs.md` | Snapshot cutoffs; run 4-way cutoff triage | `check_truncation_grad_mass` + `p95` cap set |
| Sampler-trainer `lp_gap > 0.05` | `playbooks/triage/T2_kl_spike.md` | Halt; run 4-control A/A & A/C isolation | Completion-only `lp_gap_max <= 0.05` |
| Replay drift / OOD forgetting | `playbooks/triage/T7_eval_drop.md` | Try `WiSE-FT` scale sweep before discarding | Replay token-mass & `ref_kl` verified |
| `<think>` drop > 30% (non-efficiency) | `playbooks/triage/T3_reasoning_collapse.md` | Verify `skip_special_tokens=False` & mode tag | Zero length tax + clean `G1` masks |
| Flat RL reward curve by step 20 | `playbooks/triage/T1_flat_loss_reward.md` | Inspect `active_groups` & base `s/8` band | Single narrow scope + `1-7/8` pool verified |
| Proxy vs held-out slop gap > 10 pp | `playbooks/triage/T6_reward_hack.md` | Freeze run; audit 10 top-reward completions | HUMAN GATE + hardened verifier + `3^G` check |
| `lm_head` off-target spillover | `playbooks/triage/T2_kl_spike.md` | Roll back; audit `Adam eps` & FTPO rank | `Adam eps=1e-4` on isolated `lm_head` |
| Post-merge `proj_kept` outside `[0.90, 1.10]` | `playbooks/triage/T5_quant_washout.md` | Block publish; keep unmerged adapter intact | BF16 SR or smooth-BF16 + `F16` K/V passes G8 |

## 4. Fault-Injection Metric Signature Catalog (Healthy vs 10 Canonical Bugs)

Compare your `scripts/inspect_run.py` 4-group summary against these verified bug signatures:

| Profile / Planted Bug | Outcome | Behavior | Optimizer | Consistency | First Catch Guard / Triage |
|---|---|---|---|---|---|
| **0. Healthy Baseline** | Reward/pass rises smoothly; loss falls | Entropy eases gently; length stable; tags intact | Smooth `grad_norm`; low `clip_frac`; bounded KL | `lp_gap_mean <= 0.01`; `is_ratio` near 1.0 | All `P0-P2` & `inspect_run.py` green |
| **1. Prompt-Mask Leak** | Loss artificially low early | Prompt echo / format drift | High early grad on system tokens | Clean | `G1` `check_batch_masks` / `T1` |
| **2. Trailing EOS Mismatch** | DPO margin looks fine | Non-termination or premature cutoffs | Asymmetric chosen/rejected EOS grads | Clean | `check_dpo_pair_eos_symmetry` / `T4` |
| **3. GA Microbatch-Mean Bias** | Overall loss noisy | Short rows overfit; long tasks regress | 10x-50x gradient weight on tiny rows | Clean | `check_grad_accum_length_invariance` / `T7` |
| **4. Fixed-Seed Rollout Clones** | Reward flat; `reward_std = 0` | `unique_completion_ratio` collapses | Zero effective advantage (`pg_loss = 0`) | Clean | `G4` `check_rollout_diversity` / `T1` |
| **5. Prompt-Zero `lp_gap` Poison** | Healthy or mildly noisy | Healthy | Fake KL ~0.40 and fake clip ~9% | Huge fake KL on prompt pad tokens | `check_lp_gap` completion-only / `T2` |
| **6. Truncation Grad Damping** | Peaks mid-run then crashes | `trunc_rate` climbs monotonically | Long cutoffs carry weaker negative grad | Clean | `check_truncation_grad_mass` / `T4` |
| **7. Sloppy Reward `r_slop > 1/(G-1)`** | Train reward climbs | Shortcut / stub rate rises sharply | Positive advantage on sloppy rollouts | Clean | `check_grpo_advantage_signs` / `T6` |
| **8. Unnormalized PPO Sum Shock** | Sudden step-N pass crash | `trunc_rate` and think length double | Sudden 5x+ `pg_loss` and `grad_norm` spike | IS ratios spike | `T2_kl_spike.md` + token-mean norm |
| **9. Global Length Tax Collapse** | Train reward creeps up | `think_rate` drops to 0; OOD fails | Normal loss while `<think>` deleted | Clean | `T3_reasoning_collapse.md` |
| **10. BF16 RTN Merge Washout** | Unmerged good; merged = base | Reverts to base behavior | N/A (post-training export) | `proj_kept` 0.16-0.49 | `G8` `check_merge_retention` / `T5` |

## 5. Recursive Execution Discipline
- **One-variable rule (`PREDICT` / `wrong_if`):** Change one lever per probe and log disproved hypotheses as pruned branches.
- **Planted-error & live-probe re-verification:** After every fix, re-run the **user's actual failing check/probe** (`inspect_run.py`, failing guard on `--trace-dir <dir>`, or `P1` 2-step trace) plus a planted-bug check proving the assertion fires on failure (using `verify_pipeline.py --self-test` only to confirm toolkit health), then route through `CB`.
- **3-strike circuit breaker & cross-file hop cap:** Three misses without movement above noise (including failed `V0` retries or `|pred - actual| > 2x`), or more than 1 cross-playbook handoff (e.g., `T5 <-> T7`), stops tuning -> escalate to `LOOK` + reference-impl diff + fresh audit.
- **Human stop gate & invariant ratchet:** Get explicit human sign-off before editing any oracle/reward or launching paid compute, and ratify every solved bug into a step-0 guard or `facts.jsonl` row.
