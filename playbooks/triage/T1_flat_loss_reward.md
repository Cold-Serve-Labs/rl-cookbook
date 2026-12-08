---
doc_id: triage-t1-flat-loss-reward
tier: T1:UNIV
arch: [ALL]
obj: [SFT, DISTILL, DPO, FTPO, RLVR, MULTITURN]
stage: [DEBUG, TRAIN, PREFLIGHT]
symptoms: [flat_loss, flat_reward, zero_grad, frozen_weights, stagnant_training, dead_groups]
last_verified: 2026-12-07
---

# T1: Flat Loss, Flat Reward & Frozen Weights Triage

**Symptom Scope:** Training loss or reward shows zero upward slope by step 20, `grad_norm` collapses near zero, or global adapted weight delta `||dW||_F / ||W||_F < 1e-4`. Do **not** raise LR before checking training state, rollout variance, and `P2` single-batch overfit.

## 1. Visual Debugging Loop

```mermaid
flowchart TD
    S0["Flat Loss, Flat Reward, or Frozen Delta"] --> L0{"L0: Logger, Eval Cache, or model.train Bug?"}
    L0 -->|"Yes"| F0["Restore model.train and Real Metric Producer"]
    F0 --> V0
    L0 -->|"No"| L1{"L1: G2/G3/G4 Invariants and Adam eps OK?"}
    L1 -->|"Fail"| F1["Fix Mask, Seed Clone, LoRA Attach, or eps"]
    F1 --> V0{"Re-Run Failing Probe + Planted-Error"}
    V0 -->|"Fail (Strike)"| CB
    V0 -->|"Pass"| CB{"Symptom Resolved? (3-Strike CB)"}
    L1 -->|"Pass"| L2{"L2: LOOK Rollouts and Base s/8 Band?"}
    L2 -->|"Base pass_k = 0%"| E1["STOP_RL: Route to E1 SFT or OPD (EXIT_HANDOFF)"]
    L2 -->|"Dead 0/G or G/G Groups"| F2["Apply Dynamic Sampling and 1-7/8 Filter"]
    F2 --> V0
    L2 -->|"Varying Signal"| P2{"L3-L4: P2 15-Step Single-Batch Overfit?"}
    P2 -->|"Fails Overfit"| F1
    P2 -->|"Passes Overfit: Data SNR"| F3["Fix Pair Contrast, Span Weight, or Scope"]
    F3 --> V0
    CB -->|"Resolved"| DONE["Log Fact + Guard -> Resume Run"]
    CB -->|"Unresolved (< 3 Misses)"| L0
    CB -->|"3 Misses"| STOP3["CIRCUIT BREAKER: LOOK + Ref Diff"]
```

## 2. Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | Flat curve or `\|\|dW\|\|/\|\|W\|\| < 1e-4` | Run `python3 scripts/inspect_run.py --run-dir <dir> -k 10` | Confirm flat slope across steps | L0 | Halt compute before wasting steps |
| **L0** | Telemetry or mode artifact check | Check `model.training == True` (`G3`), `optim_step` invoked, non-echoed `logprobs` (`G4`) | Real updates logged, `model.training` active | L1 or F0 | Fix stray `model.eval()` or stale cache first |
| **F0** | Logger, cache, or `model.eval()` bug | Restore `model.train()` and wire live metric producer | 1 scoped fix applied | V0 | Never tune LR for a logging or eval-mode bug |
| **L1** | Step-0 invariants & Adam scaling | Run `verify_pipeline.py --trace-dir <dir>` on user run; check `adv_div` vs `adam_eps` | `G1-G4` pass; no raw `/4096` with `eps=1e-8`; `lora_B` trainable | L2 or F1 | Raw `/4096` inflates Adam `eps` 4096x and freezes weights |
| **F1** | Mask, seed clone, LoRA, or `eps` bug | Fix failing mask, remove fixed-seed clone, attach LoRA, or rescale `adv_div`/`eps` | 1 scoped fix applied | V0 | Re-verify against user's failing guard trace |
| **L2** | Rollout variance & learnability | `LOOK` 10-20 rollouts; check `unique_completion_ratio`, `active_groups`, base `s/8` | `min_uniq >= 2`, `active_groups >= 90%`, base `pass@k > 0%` | P2, F2, or E1 | Base `pass@k = 0%` -> STOP RL, route to E1 (`SFT`/`OPD`) |
| **E1** | Base `pass@k = 0%` on target tasks | Exit RLVR; route to `playbooks/method_selector.md` (`E1a` SFT/OPD/SDFT warmup) | Base learns non-zero `1-7/8` band | STOP_RL (EXIT_HANDOFF) | Sparse RLVR cannot climb a 0/8 wall |
| **F2** | High dead-group share (`0/G` or `G/G`) | Filter prompts on 8-sample `1-7/8` band (3-turn `s/8` for multi-turn); enable Dynamic Sampling | `active_groups >= 90%`; keep `G/G` only if `max(r)-min(r) >= 0.05` | V0 | Never drop anti-slop contrast groups |
| **P2** | Pipeline vs data SNR discriminator | Run 15 optimizer steps on 1 fixed batch (`P2`) | `seen_acc == 100%` with large clean margin | F1 or F3 | Fail -> pipeline/mask/LoRA bug; Pass -> data SNR bottleneck |
| **F3** | `P2` passed yet real val stays flat | Inspect chosen-vs-rejected token diff (DPO) or task-family count (RLVR) | Single narrow scope; non-diluted span weights | V0 | In DPO, 98% identical tokens dilute pivot tokens ~100x |
| **V0** | Post-fix live verification | Re-run user's failing check (`inspect_run.py`, `--trace-dir <dir>`, `P1`/`P2` probe) + planted-error test (`--self-test` for toolkit sanity only) | Planted bug reads FAIL; user failing probe PASS | CB | Failed `V0` counts as 1 strike toward `CB` |
| **CB** | 3-strike circuit breaker & resolution check | Check if symptom cleared on live probe; else increment miss counter | Resolved -> `DONE`; unresolved `< 3` misses -> `L0` | DONE, L0, or STOP3 | 3 consecutive misses -> `STOP3` circuit breaker |
| **DONE** | Flatness resolved & verified | Log root cause into `facts.jsonl` + register step-0 regression guard | Clean `P1`/`P2` green | DONE | Resume full training run |
| **STOP3** | 3 consecutive misses tripped | Halt tuning; `LOOK` at 20 raw trajectories + diff against clean reference trainer | Human/fresh audit decides next tier | STOP3 | Escalate before spending more compute |

## 3. One-Variable Fix Protocol (`PREDICT` / `wrong_if`)
Before modifying trainer code or data filters, log:
- **`PREDICT`:** Exact metric that must move (e.g., `active_groups` rises above 90%, `P2` single-batch `seen_acc` hits 100%, or `||dW||_F / ||W||_F` clears `1e-4` by step 4).
- **`wrong_if`:** Exact failure condition that prunes this branch (e.g., `P2` still stalls at 50% accuracy after fixing mask alignment).
- **One change only:** Never simultaneously change LR, mask indexing, and dataset filtering in one probe.

## 4. Planted-Error Re-Verification, Circuit Breaker & Invariant Ratchet
- **Planted-error check:** Verify `scripts/verify_pipeline.py --self-test` catches `rtg_G3_planted_stray_eval_and_cpu_offload`, `rtg_G4_planted_fixed_seed_clones`, and `rtg_G2_planted_advantage_drift`, then add a planted test for your exact bug.
- **3-strike circuit breaker:** After 3 consecutive misses without movement above noise (or `|pred - actual| > 2x`), stop tuning knobs and inspect 20 raw trajectories + diff against a reference trainer.
- **Human stop gate & ratchet:** Request human approval before changing the reward/eval oracle or launching paid compute. Register the caught bug via `scripts/verify_pipeline.py:register_guard` or `reference/bugs.jsonl`.
