---
doc_id: triage-t7-eval-drop
tier: T1:UNIV
arch: [ALL]
obj: [SFT, DISTILL, DPO, FTPO, RLVR, MULTITURN, EVAL]
stage: [DEBUG, EVAL, TRAIN, MERGE]
symptoms: [eval_drop, forgetting, regression, ood_drop, fact_reversion, benchmark_regression]
last_verified: 2026-12-07
---

# T7: Held-Out Eval Drop & Capability Forgetting Triage

**Symptom Scope:** General capability benchmarks, OOD probes, or previously injected facts regress after post-training. Always verify MDE, validity gates, and grader parity FIRST so you never chase eval noise or a broken scorer.

## 1. Visual Debugging Loop

```mermaid
flowchart TD
    S0["Held-Out Eval Drop or Fact Reversion"] --> L0{"L0: Grader Drift, Stub Prompt, or Power?"}
    L0 -->|"Underpowered or Grader Bug"| NOISE["Fix Grader Parity or Expand n and K"]
    NOISE --> CB
    L0 -->|"Only After Merge/Quant (Max 1 Hop)"| T5["Route to T5 (If From T5 -> CB)"]
    T5 --> CB
    L0 -->|"Real Unmerged Drop"| L1{"L1: LOOK 10-20 Paired Regressions"}
    L1 -->|"Tags or Loops"| T34["EXIT_HANDOFF: Route to T3 Collapse or T4 Loops"]
    L1 -->|"Forgetting, Fact, or Style Drift"| L2{"L2: Replay Token Mass and KL Anchor OK?"}
    L2 -->|"No"| FIX["Rollback -> Fix Replay, ref_kl, KL, or LR"]
    L2 -->|"Yes"| WISE{"L3: WiSE-FT Scale Sweep Recovers Pareto?"}
    WISE -->|"Yes"| V0
    WISE -->|"No"| FIX
    FIX --> V0{"Re-Run Failing Check + Planted-Error"}
    V0 -->|"Fail (Strike)"| CB
    V0 -->|"Pass"| CB{"Non-Inferior? (3-Strike CB)"}
    CB -->|"Resolved"| DONE["Log Fact + Guard -> Ship Checkpoint"]
    CB -->|"Unresolved (< 3 Misses)"| L0
    CB -->|"3 Misses"| STOP3["CIRCUIT BREAKER: LOOK + Re-Scope"]
```

## 2. Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | Held-out score drops or facts revert | Compare paired candidate vs base on `eval_report.schema.json` slices | Drop observed on at least 1 slice | L0 | Separate checkpoint-selection split from final report split |
| **L0** | Grader parity, MDE, & merge isolation (`G6`) | Check `grader_sha == baseline_grader_sha`, `prompt_token_counts`, `validity_gate`, 95% CI vs MDE, unmerged vs merged | Real unmerged drop with 95% CI excluding 0 | NOISE, T5, or L1 | `n < 30` or CI crossing 0 is underpowered/unresolved (NOT safe); post-merge-only -> `T5` (max 1 hop) |
| **NOISE** | Grader mismatch or underpowered CI crossing 0 | Fix grader/prompt parity or expand `n`/`K` to clear MDE; re-evaluate | Powered paired CI confirms safe or real drop | CB | Never dismiss an underpowered regression CI crossing 0 as proven safe |
| **T5** | Drop appears only after merge or quantization | Check cross-file hop counter; if `hops < 1`, route to `playbooks/triage/T5_quant_washout.md` | Cross-file handoff count `<= 1` | CB | Max 1 hop between `T7` and `T5`; if already from `T5`, route to `CB`/`STOP3` |
| **L1** | Direct paired rollout inspection (`LOOK`) | Read 10-20 prompts where Base passed and Candidate failed (`inspect_run.py`) | Classify: missing tags, loops, style drift, or fact forgetting | T34 or L2 | Missing `<think>` -> `T3`; new loops/cutoffs -> `T4`; style/fact drift -> `L2` |
| **T34** | Tag collapse or loop onset explains drop | Hand off to `playbooks/triage/T3_reasoning_collapse.md` or `T4_loops_and_cutoffs.md` | Root tag/loop cause handled in target playbook | EXIT_HANDOFF | Do not tune replay/WiSE-FT for a parser or loop bug |
| **L2** | Replay token-mass & KL anchor audit | Run `verify_pipeline.py:check_replay_token_mass`; check replay CE vs `ref_kl`; check RL `kl/adv` ratio | Active replay token mass within `+/- 0.05` of target; `kl/adv` 10%-30% | WISE or FIX | Row-ratio replay can dilute to ~2.97% (~3.0%, 98/3298) token mass; zero-CE self-replay hides drift |
| **WISE** | Cheap zero-retrain Pareto rescue | Sweep post-hoc `WiSE-FT` `merge_scale` across `{0.25, 0.50, 0.75, 1.0}` on selection split (`KL ~ alpha^2`) | Selection split recovers target + OOD non-inferiority | V0 or FIX | Re-verify winner on separate untouched final held-out split through `V0`/`CB` |
| **FIX** | Rollback & single-variable anti-forgetting fix | Roll back to clean pre-drift checkpoint (`G5` SHA); apply 1 fix: token-balanced replay + forward `ref_kl`, explicit RL KL anchor + fact prompt replay, narrower LoRA targets, or lower LR | One clean lever applied | V0 | Never rely on flat proxy CE alone; run unhinted generation probes at steps 10 and 20 |
| **V0** | Post-fix live verification | Re-run user's failing check (`check_replay_token_mass`, `check_eval_harness`, `P1` 2-step trace) + planted dilution test (`--self-test` for toolkit sanity only) | Planted dilution reads FAIL; user failing check PASS | CB | Failed `V0` counts as 1 strike toward `CB` |
| **CB** | 3-strike circuit breaker & non-inferiority check | Paired bootstrap non-inferiority (`K >= 16`, margin ~1.5 pp on CI lower bound); track miss/hop count | Resolved -> `DONE`; unresolved `< 3` misses -> `L0` | DONE, L0, or STOP3 | 3 consecutive misses or >1 cross-file hop -> `STOP3` circuit breaker |
| **DONE** | Non-inferiority & target lift confirmed | Log root cause into `facts.jsonl` + persist `guard_eval_harness.json` / `guard_advantages.json` | Untouched final split passes | DONE | Cleared to ship checkpoint |
| **STOP3** | 3 consecutive misses tripped | Halt LR/replay tuning; `LOOK` 20 paired regressions + evaluate `E0` runtime or narrower LoRA scope | Human sign-off required | STOP3 | Never relax regression floors without explicit approval |

## 3. One-Variable Fix Protocol (`PREDICT` / `wrong_if`)
- **`PREDICT`:** Exact recovery expectation (e.g., scaling `merge_scale` to 0.50 cuts base KL roughly 4x and restores OOD instruction score within 1.5 pp of base; or switching zero-CE self-replay to forward `ref_kl` + 30% active replay token mass halts fact reversion at step 20).
- **`wrong_if`:** Exact falsifier (e.g., even `merge_scale = 0.25` fails OOD probes -> structural corruption or broken template/tokenizer, not mild drift -> return to `L0` and `L1`).
- **Winner's Curse Guard:** Picking the best of 4 checkpoints on the final report split inflates scores; always reserve a dedicated final split.

## 4. Planted-Error Re-Verification, Circuit Breaker & Invariant Ratchet
- **Planted-error check:** Confirm `scripts/verify_pipeline.py --self-test` catches `replay_planted_2.97pct_dilution_bug` (`98/3298 = 2.97%`, `~3.0%` token mass) and `rtg_G6_planted_stub_prompt_bug`, and verify `check_eval_harness` rejects mismatched `grader_sha`.
- **3-strike circuit breaker:** Three consecutive anti-forgetting runs that fail non-inferiority -> stop tuning LR/replay, inspect 20 paired regressions (`LOOK`), and evaluate whether `E0` runtime or a narrower LoRA target scope is required.
- **Human stop gate & ratchet:** Obtain explicit human sign-off before relaxing any regression floor or launching paid retraining; log the caught regression check into `guard_advantages.json` / `guard_eval_harness.json` or `facts.jsonl`.
