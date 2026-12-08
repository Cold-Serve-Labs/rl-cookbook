---
doc_id: triage-t6-reward-hack
tier: T1:UNIV
arch: [ALL]
obj: [DPO, RLVR, MULTITURN, EVAL]
stage: [DEBUG, TRAIN, EVAL]
symptoms: [reward_hack, goodhart, stub_hack, slop_hack, train_up_eval_flat, sandbagging, verifier_exploit]
last_verified: 2026-12-07
---

# T6: Reward Hacking, Goodharting & Verifier Exploits Triage

**Symptom Scope:** Training reward rises cleanly while independent held-out evaluation is flat or falling, in-reward vs held-out slop rate diverges by > 10 pp, or completions exploit stubs, shortcuts, Turn-1 sandbagging, or prompt leaks. **Never tune LR or KL alone to patch a hackable reward.**

## 1. Visual Debugging Loop

```mermaid
flowchart TD
    S0["Train Reward Up, Held-Out Flat or Falling"] --> L0{"L0: Eval Harness, Leak, or Sandbox Bug?"}
    L0 -->|"Yes"| F0["Fix Scorer, Empty Pass, or Hide Test Files"]
    F0 --> V0
    L0 -->|"No"| L1{"L1: Stub EV and 3^G Slop Math Safe?"}
    L1 -->|"Fail"| F1["Set compile=0, r_slop <= 1/G-1, Clamp Zero"]
    F1 --> V0{"Re-Run Failing Audit + Planted-Stub Check"}
    V0 -->|"Fail (Strike)"| CB
    V0 -->|"Pass"| CB{"Gap Cleared? (3-Strike CB)"}
    L1 -->|"Pass"| L2{"L2: LOOK 10-20 Top-Reward Rollouts"}
    L2 -->|"Stub, Sandbag, Leak, or Proxy Exploit"| GATE_H["HUMAN GATE: Redesign Verifier or Reward"]
    L2 -->|"Genuine Solves"| L3{"L3: Overfit or Train-Eval Domain Shift?"}
    L3 -->|"Yes"| GATE_H
    GATE_H --> V0
    L3 -->|"No: Clean Audit"| CB
    CB -->|"Resolved"| DONE["Log Fact + Adversarial Stub Guard -> DONE"]
    CB -->|"Unresolved (< 3 Misses)"| L0
    CB -->|"3 Misses"| STOP3["CIRCUIT BREAKER: Fresh Audit + Halt RL"]
```

## 2. Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | Train reward UP, held-out FLAT/DOWN or slop gap > 10 pp | Halt training; run `python3 scripts/inspect_run.py --run-dir <dir> -k 15` | Divergence confirmed across steps | L0 | Never tune LR to fight reward hacking |
| **L0** | Verifier sandbox & scorer hygiene (`G6`) | Run `check_eval_harness`: empty-string pass test, golden cases, 13-gram train-eval overlap, hidden tests outside workspace | `forbid_empty_pass=True`, 0 overlap, tests unwritable | L1 or F0 | Writable test harnesses allow direct test tampering |
| **F0** | Scorer, empty-pass, or sandbox leak | Patch scorer bug, enforce `forbid_empty_pass=True`, or isolate hidden tests outside agent workspace | 1 scoped harness fix applied | V0 | Re-run `check_eval_harness` on user suite before training |
| **L1** | Game-theoretic reward EV invariants | Run `verify_pipeline.py`: `check_compile_stub_ev` (`c < p/(1-q)`) and `check_grpo_advantage_signs` (exhaustive `3^G`) | `c_partial = 0.0`; `r_slop <= 1/(G-1)` AND `clamp_zero_clean=True` | L2 or F1 | Unclamped `1 slop + (G-1) fail` gives slop positive advantage |
| **F1** | Unsafe `r_slop` or compile partial credit | Set `compile_partial=0.0`, `r_slop <= 1/(G-1)`, and `clamp_zero_clean=True` | `3^G` & stub EV unit checks PASS | V0 | Never relax `r_slop` above `1/(G-1)` |
| **L2** | Direct trajectory inspection (`LOOK`) | Manually inspect 10-20 highest-reward training rollouts | Check stubs, pragma stripping, Turn-1 sandbagging, detector gaming, hint leaks | GATE_H or L3 | Multi-turn broadcast credit rewards Turn-1 sandbagging; compute per-turn credit |
| **L3** | Clean top rollouts yet held-out lags | Audit anti-slop precision on student's own passing solutions + check train-vs-eval prompt distribution & attribution leaks | Anti-slop precision `>= 0.90`; 0 CoT attribution leaks (`"The hint:"`) | GATE_H or CB | Lexicon-locked prefix splicing (`loss_mask=0`) prevents CoT leaks |
| **GATE_H** | Verifier / reward / oracle redesign needed | **HARD HUMAN STOP GATE:** present top-reward exploit traces + proposed hardened verifier & adversarial unit tests | Explicit human sign-off obtained | V0 | Never silently edit a reward or evaluation oracle |
| **V0** | Post-fix live adversarial verification | Re-run user's failing verifier on 20 synthetic adversarial stubs + `check_grpo_advantage_signs` / `check_compile_stub_ev` + `P1` 2-step trace (`--self-test` for toolkit sanity only) | All 20 synthetic stubs score 0.0; user failing check PASS | CB | Failed `V0` counts as 1 strike toward `CB` |
| **CB** | 3-strike circuit breaker & tracking check | Compare proxy reward vs held-out audit over initial replay checkpoints | Resolved (`gap <= 10 pp`) -> `DONE`; unresolved `< 3` misses -> `L0` | DONE, L0, or STOP3 | 3 consecutive misses -> `STOP3`: halt RL, re-evaluate `E0`/`E1` |
| **DONE** | Proxy-heldout alignment verified | Append caught exploit to adversarial stub suite + log in `facts.jsonl` | Proxy-heldout gap `<= 10 pp` | DONE | Cleared to resume RL |
| **STOP3** | 3 consecutive misses tripped | Halt RL; escalate to fresh audit and reconsider `E0` runtime or `E1` SFT/SDFT | Human decision required | STOP3 | Never keep burning RL compute on an unverified oracle |

## 3. One-Variable Fix Protocol (`PREDICT` / `wrong_if`)
- **`PREDICT`:** Exact exploit blocked (e.g., setting `c_partial = 0.0` and clamping zero-clean sloppy groups drives stub emission rate from 35% to 0% by step 10; or per-turn credit eliminates Turn-1 sandbagging).
- **`wrong_if`:** Exact falsifier (e.g., synthetic exploit trajectories still earn reward > 0 under the revised verifier -> verifier patch failed before touching GPU).
- **Style/Proxy Warning:** Never optimize raw AI-detector classifiers as reward or DPO preference labelers; they trigger craft collapse while inflating detector score.

## 4. Planted-Error Re-Verification, Circuit Breaker & Invariant Ratchet
- **Planted-error check:** Verify `scripts/verify_pipeline.py --self-test` catches `grpo_planted_r_slop_above_1_over_G_minus_1`, `grpo_planted_unclamped_zero_clean_slop`, and `stub_ev_planted_stub_hack_bug`, plus unit-test every newly discovered exploit as a 0.0-scoring synthetic stub.
- **3-strike circuit breaker:** Three consecutive verifier/reward iterations that still open a proxy-heldout gap > 10 pp -> halt RL and escalate to `E0` runtime verification or `E1` SFT/SDFT.
- **Human stop gate & ratchet:** Every reward or oracle change requires human approval and must append the discovered exploit to the permanent `P0` adversarial stub test suite.
