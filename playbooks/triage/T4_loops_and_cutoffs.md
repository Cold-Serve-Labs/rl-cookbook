---
doc_id: triage-t4-loops-and-cutoffs
tier: T1:UNIV
arch: [ALL]
obj: [SFT, DPO, RLVR, MULTITURN, SERVE]
stage: [DEBUG, TRAIN, SERVE, EVAL]
symptoms: [loops, cutoffs, truncation, repetition, rumination, max_tokens_stall]
last_verified: 2026-12-07
---

# T4: Loops, Rumination & `max_tokens` Cutoffs Triage

**Symptom Scope:** Elevated `trunc_rate`, rising `loop_rate`, verbatim periodic repetition, or paraphrased ruminative cycling. Every failed cutoff (`finish_reason == "length"`) MUST pass the **4-Way Failed Cutoff Triage** (`going_right`, `loop`, `wrong_direction`, `unclear`) before tuning rewards, caps, or anti-loop training.

## 1. Visual Debugging Loop

```mermaid
flowchart TD
    S0["High Truncations, Loops, or Rumination"] --> L0{"L0: Target-Engine Morphology and Sampler OK?"}
    L0 -->|"Sampler or Quant Drift"| F0["Fix Temp, DRY-C, or Reasoning Budget"]
    F0 --> V0
    L0 -->|"Real Cutoff Failures"| T4W{"L1: 4-Way Failed Cutoff Triage"}
    T4W -->|"going_right"| GR["Raise max_tokens to ceil_4k of p99 x 1.25"]
    GR --> V0
    T4W -->|"wrong_direction or unclear"| WD["EXIT_HANDOFF: Route to E1 SFT or OPD"]
    T4W -->|"loop"| L2{"L2: Trunc Grad Damping or 1/len Bias?"}
    L2 -->|"Yes"| F2["Fix Trunc Grad Mass, Dr.GRPO, or Mask"]
    F2 --> V0{"Re-Run Failing Probe + Planted-Error"}
    V0 -->|"Fail (Strike)"| CB
    V0 -->|"Pass"| CB{"Symptom Resolved? (3-Strike CB)"}
    L2 -->|"No"| L3{"L3-L5: EOS Asymmetry, Looped Core, or DPO?"}
    L3 -->|"Yes"| F3["Fix EOS Symmetry, Split DPO, or Cap Core"]
    L3 -->|"No: Clean Trainer"| CB
    F3 --> V0
    CB -->|"Resolved"| DONE["Log Fact + Guard -> DONE"]
    CB -->|"Unresolved (< 3 Misses)"| L0
    CB -->|"3 Misses"| STOP3["CIRCUIT BREAKER: LOOK + Ref Diff"]
```

## 2. Mandatory 4-Way Failed Cutoff Triage Rubric

Classify every rollout with `status == "fail"` and `finish_reason == "length"` deterministically:

| Bucket | Deterministic Signal | Root Diagnosis | Required Action |
|---|---|---|---|
| **`going_right`** | Coherent non-looping forward progress near tail | Budget-limited (`max_tokens` too low) | Set zero-tax buffer at Base correct `p95` and `max_tokens >= ceil_to_4k(p99 * 1.25)`; never tax thinking |
| **`loop`** | Tail 6-gram repeat `>= 0.25`, 8-gram `>= 4x`, paragraph `>= 3x`, `>= 10` duplicate lines, `>= 8` checklist lines, or `>= 6` circular re-checks | Stalling / repetition failure | Penalize hard (`trunc = loop = fail = 0.0`); check `L2-L5` below |
| **`wrong_direction`** | Non-looping commitment to wrong API, serial shortcut, or dead-end contradiction | Knowledge / reasoning deficit | Extra tokens will not save it; route to `E1` (SFT / OPD / SDFT) |
| **`unclear`** | Non-looping open exploration not yet committed | Ambiguous prompt or under-sampled tail | `LOOK` 10 samples; clarify prompt or inspect right-censored `p99` floor |

## 3. Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | Cutoffs or loops spike | Run `python3 scripts/inspect_run.py --run-dir <dir> -k 10` | Separate `trunc_rate` vs `loop_rate` | L0 | Never use static cutoff kills on high-baseline tasks |
| **L0** | Target-engine morphology & sampler | Run 10-call pilot on exact target precision (`BF16` vs 4-bit GGUF); check greedy vs sampled & `DRY` | Separate BF16 rumination vs 4-bit verbatim loops | T4W or F0 | Stock `llama.cpp` `DRY` hurts math; test `DRY-C` + `--reasoning-budget` |
| **F0** | Sampler or serving quant artifact | Adjust temperature, `presence_penalty=0.0`, `DRY-C`, or reasoning budget | 1 scoped serving fix applied | V0 | Re-test on target engine before changing trainer weights |
| **T4W** | Real non-sampler cutoffs | Run 4-way cutoff classifier on 20 failed `finish_reason == "length"` rollouts | Dominant bucket identified | GR, WD, or L2 | Never penalize `going_right` rollouts |
| **GR** | Majority `going_right` | Measure empirical Base correct `p50-p99` (note right-censoring when `n_pass` small) | `max_tokens >= ceil_to_4k(p99 * 1.25)` | V0 | Set DAPO soft overlong buffer start at Base `p95` |
| **WD** | Majority `wrong_direction` or `unclear` | Exit loop-penalty tuning; route to `playbooks/method_selector.md` (`E1` SFT/OPD/SDFT) or clarify prompt | Knowledge deficit addressed outside loop penalty | EXIT_HANDOFF (STOP_RL) | Extra tokens or loop penalties cannot fix knowledge walls |
| **L2** | Majority `loop` during RL | Run `verify_pipeline.py:check_truncation_grad_mass`; check `1/\|o_i\|` division & `overlong_filter` | `long_trunc_grad_norm >= short_grad_norm`; `overlong_filter=False` | L3 or F2 | 0.25x cutoff damping & `1/\|o_i\|` teach `max_tokens` stalls |
| **F2** | Truncation damping or `1/\|o_i\|` bug | Remove truncation damping, switch to Dr. GRPO constant/token-mean norm, disable `overlong_filter` | `check_truncation_grad_mass` PASS | V0 | Re-verify user's actual loss config on `P1` trace |
| **L3** | Clean RL grad mass, loops persist | Check `check_dpo_pair_eos_symmetry`, DPO mixed short/long pair dilution, looped-core `\|\|dW\|\|^2`, pass count | Symmetric zero EOS; pure anti-loop DPO stage (`T=0.80/0.50`); <= 3 sequential passes | F3 or CB | 4-bit loops can rise vs BF16 (directional); if clean, route to `CB` |
| **F3** | Fix exact L3/L5 loop driver | Apply 1 fix (symmetric EOS, decoupled anti-loop DPO, coda-only edits, or zero-training router steering / `DRY-C`) | Target loop metric drops cleanly | V0 | Never mix ~30-tok span pairs with ~3,800-tok anti-loop pairs |
| **V0** | Post-fix live verification | Re-run user's failing check (`inspect_run.py`, `check_truncation_grad_mass`, `P1` 2-step trace) + planted damping/EOS check (`--self-test` for toolkit sanity only) | Planted bugs read FAIL; user cutoffs/loops verified | CB | Failed `V0` counts as 1 strike toward `CB` |
| **CB** | 3-strike circuit breaker & resolution check | Compare live `trunc_rate`, `loop_rate`, and eval accuracy against `PREDICT` / `wrong_if` | Resolved -> `DONE`; unresolved `< 3` misses -> `L0` | DONE, L0, or STOP3 | 3 consecutive misses -> `STOP3` circuit breaker |
| **DONE** | Cutoffs & loops resolved | Log root cause into `facts.jsonl` + persist step-0 guard | `trunc_rate` & `loop_rate` healthy | DONE | Resume or promote run |
| **STOP3** | 3 consecutive misses tripped | Halt tuning; `LOOK` 20 raw cutoff tails on target engine + diff decode/loss against baseline | Fresh audit required | STOP3 | Human sign-off before paid retraining |

## 4. One-Variable Fix Protocol (`PREDICT` / `wrong_if`)
- **`PREDICT`:** Exact target shift (e.g., removing 0.25x truncation scaling restores `long_trunc / short >= 1.0` and cuts `trunc_rate` within 20 steps; or `DRY-C` eliminates verbatim loops at 0.0 pp math tax).
- **`wrong_if`:** Exact falsifier (e.g., cutoffs stay high and 4-way triage shows `going_right` -> stop hunting loop bugs and raise `max_tokens`).
- **Avoid dead ends:** Do not waste time on DeltaNet `A_log`/`dt_bias` clamping, global hesitation `logit_bias`, or stock `llama.cpp` `DRY` on math.

## 5. Planted-Error Re-Verification, Circuit Breaker & Invariant Ratchet
- **Planted-error check:** Verify `scripts/verify_pipeline.py --self-test` catches `trunc_grad_planted_0.25x_damping_bug` and `dpo_pair_eos_planted_asymmetry`.
- **3-strike circuit breaker:** After 3 misses, halt tuning, `LOOK` at 20 raw cutoff tails directly on the target engine, and diff decode/loss code against reference.
- **Human stop gate & ratchet:** Obtain human sign-off before changing reward penalties or launching paid training; add new loop/cutoff checks via `register_guard` or `facts.jsonl`.
