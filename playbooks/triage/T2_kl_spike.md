---
doc_id: triage-t2-kl-spike
tier: T1:UNIV
arch: [ALL]
obj: [SFT, DISTILL, DPO, FTPO, RLVR, MULTITURN]
stage: [DEBUG, TRAIN]
symptoms: [kl_spike, nan_loss, grad_explosion, is_blowup, divergence, lp_gap, spectral_spillover, offtarget_vocab_energy, lm_head_spillover]
last_verified: 2026-12-08
---

# T2: KL Spike, NaN Loss, Gradient / IS Explosion & `lm_head` Spillover Triage

**Symptom Scope:** Sudden KL surge, `NaN`/`Inf` in loss/logits/grads, `pg_loss` or `grad_norm` spike, `is_ratio_max` blowup, or `lm_head` off-target vocabulary spillover (`KILL-LMHEAD-SPILLOVER`, `offtarget_vocab_energy > 0.01`). Always check Layer 0 (`lp_gap` prompt-zero poisoning) before changing LR or clipping.

## 1. Visual Debugging Loop

```mermaid
flowchart TD
    S0["KL Spike, NaN, Grad/IS, or lm_head Spillover"] --> L0{"L0: Fake KL or Telemetry Artifact?"}
    L0 -->|"Yes: Prompt Pad or Echo"| F0["Measure Completion-Only lp_gap via Forward"]
    F0 --> V0
    L0 -->|"No: Real Divergence"| L1{"L1: Loss Norm, Mask, or lm_head eps Bug?"}
    L1 -->|"Fail"| F1["Fix Token-Mean Norm, stderr Mask, or eps=1e-4"]
    F1 --> V0{"Re-Run Failing Probe + Planted-Error"}
    V0 -->|"Fail (Strike)"| CB
    V0 -->|"Pass"| CB{"Symptom Resolved? (3-Strike CB)"}
    L1 -->|"Pass"| L2{"L2: 4-Control Train-Infer Consistency?"}
    L2 -->|"lp_gap > 0.01 or Moving Side"| F2["Isolate Side -> Bisect Op or Use GSPO"]
    F2 --> V0
    L2 -->|"Consistent"| L3{"L3: Arch LR Cap, Packing, or KL Anchor?"}
    L3 -->|"MoE, DeltaNet, or Hot LR"| F3["Rollback -> Cap LR, Freeze Gates, Unpad"]
    L3 -->|"No: All Layers Clean"| CB
    F3 --> V0
    CB -->|"Resolved"| DONE["Log Fact + Guard -> Resume Clean SHA"]
    CB -->|"Unresolved (< 3 Misses)"| L0
    CB -->|"3 Misses"| STOP3["CIRCUIT BREAKER: LOOK + Ref Diff"]
```

## 2. Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | KL spike, NaN, `grad_norm`, or `offtarget_vocab_energy > 0.01` | Halt pre-save (`G5`); run `python3 scripts/inspect_run.py --run-dir <dir>` | Isolate exact failing step & metric | L0 | Never overwrite `resume.json` on an exploding step |
| **L0** | Suspected fake KL / clip spike | Run explicit `forward()` on 2-4 datums with `scripts/verify_pipeline.py:check_lp_gap` | Completion-only `lp_gap` confirms real vs prompt-zero fake KL | L1 or F0 | Prompt 0.0 logprobs create fake KL ~0.40 & fake clip |
| **F0** | Prompt-pad or echoed logprob artifact | Switch to completion-only explicit `forward()` `lp_gap` instrumentation | Real completion-only logprobs logged | V0 | Re-check if KL spike disappears after fixing logging |
| **L1** | Loss normalization, mask, & `lm_head` `eps`/log-Z check | Inspect PPO sum vs token-mean, `stderr` mask, exact log-Z cancellation & `Adam(eps=1e-4)` on `lm_head` (`offtarget_vocab_energy <= 0.01`) | Token-mean norm; `stderr` `mask=0`; `eps=1e-4` & `offtarget_vocab_energy <= 0.01` | L2 or F1 | `KILL-LMHEAD-SPILLOVER` (`eps=1e-8` or uncancelled log-Z) leaks 47-94% off-target |
| **F1** | Loss norm, mask, or `lm_head` spillover bug | Apply 1 fix: token-mean norm, mask `stderr`, or cancel log-Z + set `Adam(eps=1e-4)` on `lm_head` | 1 scoped fix applied on clean SHA | V0 | Verify `offtarget_vocab_energy <= 0.01` before scaling |
| **L2** | Train-infer mismatch / IS blowup | Run 4-control matrix (`Engine A/A`, alone vs batch, prefill vs decode, `Trainer A/A` & `A/C`) | `lp_gap_mean <= 0.01`, `lp_gap_max <= 0.05`, bounded IS ratio | L3 or F2 | Never tweak precision before isolating the moving side |
| **F2** | `lp_gap_mean > 0.01` or MoE expert flip | Bisect earliest diverging op/temp/mask; if MoE Top-K flips persist, switch sync IS to GSPO | Completion-only `lp_gap_max <= 0.05` & finite IS ratios | V0 | Avoid CISPO on stale off-policy batches |
| **L3** | Consistent engine, check arch/LR/packing | Check arch rules: MoE `train_mlp=True` LR cap & frozen router (`G3`); DeltaNet packing & 1D params | Router frozen; DeltaNet `microbatch=1` unpadded + 0.5x LR; warmup >= 10 | F3 or CB | If all arch/LR/packing checks clean, route to `CB` |
| **F3** | Rollback & single-lever stabilization | Reload last clean checkpoint SHA (`G5`); apply 1 change (cap LR, freeze 1D gates, calibrate `kl/adv` 10%-30%) | `P1` 2-step trace finite and healthy | V0 | Never stack LR + KL + batch changes in one probe |
| **V0** | Post-fix live verification | Re-run user's failing check (`check_lp_gap`, `inspect_run.py`, `offtarget_vocab_energy`, `P1` trace) + planted-bug test (`--self-test` for toolkit sanity only) | Planted bug reads FAIL; user failing check PASS | CB | Failed `V0` counts as 1 strike toward `CB` |
| **CB** | 3-strike circuit breaker & resolution check | Check if KL/NaN/spillover cleared on live 2-step `P1`; else increment miss count | Resolved -> `DONE`; unresolved `< 3` misses -> `L0` | DONE, L0, or STOP3 | 3 consecutive misses -> `STOP3` circuit breaker |
| **DONE** | Stability & parity confirmed | Log root cause into `facts.jsonl` + register step-0 guard | Clean `P1` trace green | DONE | Resume from verified clean SHA |
| **STOP3** | 3 consecutive misses tripped | Halt LR/beta tuning; `LOOK` 20 rollouts + line-by-line diff against clean reference step | Fresh audit before relaunch | STOP3 | Human sign-off required before paid relaunch |

## 3. One-Variable Fix Protocol (`PREDICT` / `wrong_if`)
State before every rollback/retry:
- **`PREDICT`:** Exact stability signal (e.g., switching raw sum loss to batch token-mean eliminates the 5x `pg_loss` spike on long cutoffs; or unpadding DeltaNet removes cross-sample logit drift to exact 0).
- **`wrong_if`:** Exact falsifier (e.g., `grad_norm` still spikes on short non-truncated batches after normalizing loss -> prune length-shock hypothesis and check LR / router freeze next).
- **Strict rollback integrity (`G5`):** Resume only from a checkpoint with verified SHA and strictly monotonic step counter before the explosion.

## 4. Planted-Error Re-Verification, Circuit Breaker & Invariant Ratchet
- **Planted-error check:** Confirm `scripts/verify_pipeline.py --self-test` catches `lp_gap_planted_drift_bug`, `rtg_G5_planted_nan_kill_gate`, and `GA_planted_microbatch_mean_bug`; test any new op/packing guard against a planted failing batch.
- **3-strike circuit breaker:** Three consecutive divergence retries without stabilization -> stop adjusting LR/beta, run a line-by-line diff against a clean reference step, and escalate to fresh audit.
- **Human stop gate & ratchet:** Paid relaunches and precision/exactness changes require human approval. Record the root cause as a step-0 guard (`register_guard`) or `facts.jsonl` row.
