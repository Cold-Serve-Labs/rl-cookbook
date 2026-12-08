---
doc_id: triage-t3-reasoning-collapse
tier: T1:UNIV
arch: [ALL]
obj: [SFT, DISTILL, DPO, RLVR, MULTITURN, SERVE]
stage: [DEBUG, TRAIN, SERVE, EVAL]
symptoms: [reasoning_collapse, empty_think, think_drop, n_reasoning_zero, missing_think_tag]
last_verified: 2026-12-07
---

# T3: Reasoning Collapse (`n_reasoning = 0` / `<think>` Drop) Triage

**Symptom Scope:** Emitted `<think>` tokens drop sharply (> 30%), hit zero (`n_reasoning = 0`), or disappear from decoded completions. Run **4-way differential diagnosis** first to separate (A) serving tag stripping, (B) intentional efficiency runs, (C) length-tax / rejected-mask / empty-`<think>` SFT bugs, and (D) shared-attention / looped-core compression bleed.

## 1. Visual Debugging Loop

```mermaid
flowchart TD
    S0["Sharp Think Drop or Missing Think Tags"] --> L0{"L0: Serving Strip or Effort Endpoint Bug?"}
    L0 -->|"Yes: skip_special_tokens"| F0["Set skip_special_tokens=False and Fix Effort"]
    F0 --> V0
    L0 -->|"No"| EFF{"Branch B: Intentional Efficiency Mode?"}
    EFF -->|"Yes"| ECHK["Check Hard Accuracy and OOD Gates First"]
    ECHK -->|"Both Hold"| DONE
    ECHK -->|"Hard or OOD Drops"| L1
    EFF -->|"No"| L1{"L1: Global Tax, Tag Mask, or Empty SFT?"}
    L1 -->|"Yes"| F1["Remove Tax, Zero Closing Tags, Drop Empty Think"]
    F1 --> V0{"Re-Run Failing Probe + Planted-Error"}
    V0 -->|"Fail (Strike)"| CB
    V0 -->|"Pass"| CB{"Symptom Resolved? (3-Strike CB)"}
    L1 -->|"No"| L5{"L5: Shared-Attn or Looped-Core Bleed?"}
    L5 -->|"Yes"| F5["Move Style Edits to Coda or Cap Core Energy"]
    L5 -->|"No: Non-Looped or Clean"| CB
    F5 --> V0
    CB -->|"Resolved"| DONE["Log Fact + Guard -> DONE"]
    CB -->|"Unresolved (< 3 Misses)"| L0
    CB -->|"3 Misses"| STOP3["CIRCUIT BREAKER: LOOK + Ref Diff"]
```

## 2. Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | `think_rate` falls or `<think>` drops > 30% | Run `python3 scripts/inspect_run.py --run-dir <dir> -k 10` | Confirm real drop in decoded rollouts | L0 | Check raw token IDs before touching trainer weights |
| **L0** | Branch A — Serving / parser artifact | Check `decode_kwargs` (`G1`) & reasoning endpoint `reasoning.max_tokens` / `effort` on 5 probe calls | `skip_special_tokens=False`; raw token IDs contain `<think>` and `</think>` | EFF or F0 | Default `skip_special_tokens=True` strips `</think>` on `/v1/completions` |
| **F0** | Serving tag-strip or effort-param bug | Set `skip_special_tokens=False` and fix `reasoning.max_tokens` / `effort` config | 1 scoped serving fix applied | V0 | Re-decode raw token IDs before touching weights |
| **EFF** | Branch B — Intentional efficiency run | Check run metadata `--mode reasoning_efficiency` (OPCD / wrong-only RLOO / pivot-window DPO) | `reasoning_efficiency` mode active? | ECHK or L1 | Do NOT fire static >30% drop kill on `reasoning_efficiency` mode |
| **ECHK** | Efficiency shortcutting audit | Eval hard math/code slices + OOD instruction/long-context recall (`MRCR`/coding probes) | Hard accuracy & OOD non-inferior to base | DONE or L1 | Short-correct pairs without anti-shortcut pairs collapse hard accuracy |
| **L1** | Branch C — Objective / mask / data bug | Check reward for global per-token tax; run `G1` `check_batch_masks` on `forbidden_rejected_ids`; audit SFT `<think>` | Global length tax = 0.0; `rejected_mask = 0` on `</think>` & closing tags; 0 empty/truncated `<think>` | L5 or F1 | Penalizing `</think>` in DPO or taxing `<think>` globally causes `n_reasoning = 0` |
| **F1** | Fix exact Branch C bug (one change) | Remove global tax (use empirical `p95` DAPO buffer or wrong-only RLOO), zero closing tags, or drop empty-`<think>` SFT rows | One clean change applied to pre-collapse checkpoint | V0 | Never truncate mid-`<think>` in SFT; drop oversized rows |
| **L5** | Branch D — Architecture / shared-attn bleed | Compute fraction of `\|\|dW\|\|_F^2` inside looped core (`LOOPED`) & check terse-style SFT in shared attention | Terse output style isolated from shared attention / looped core | F5 or CB | Non-looped / clean architectures route directly to `CB` |
| **F5** | Isolate style & rebalance replay | Restrict style edits to post-loop coda or switch to pivot-window DPO + forward `ref_kl` | `think_rate` & OOD coding/physics probes recover | V0 | Never place mode prefix before `<think>` without base A/B |
| **V0** | Post-fix live verification | Re-run user's failing check (raw token IDs + `inspect_run.py --mode <mode>` + `P1` 2-step trace) + planted `</think>` leak test (`--self-test` for toolkit sanity only) | Planted leak reads FAIL; user rollouts show intact `<think>` | CB | Failed `V0` counts as 1 strike toward `CB` |
| **CB** | 3-strike circuit breaker & resolution check | Compare live `think_rate`, hard accuracy, & OOD probes against `PREDICT` / `wrong_if` | Resolved -> `DONE`; unresolved `< 3` misses -> `L0` | DONE, L0, or STOP3 | 3 consecutive misses -> `STOP3` circuit breaker |
| **DONE** | Reasoning channel & OOD verified | Log root cause into `facts.jsonl` + persist `G1` mask guard | `<think>` & OOD gates pass | DONE | Resume or promote run |
| **STOP3** | 3 consecutive misses tripped | Halt tuning; `LOOK` 20 raw token-ID sequences + diff template/loss against baseline | Fresh audit required | STOP3 | Human sign-off before paid retraining |

## 3. One-Variable Fix Protocol (`PREDICT` / `wrong_if`)
- **`PREDICT`:** Name the exact differential branch (A, B, C, or D) and predicted effect (e.g., zeroing `rejected_mask` on `</think>` + final 12 think tokens restores `think_rate > 0.95` within 10 steps without hurting accuracy).
- **`wrong_if`:** Exact falsifier (e.g., raw token IDs still lack `<think>` at step 1 after fixing `skip_special_tokens=False` -> prune Branch A and test Branch C).
- **Avoid domain-token bans:** Never include domain/math tokens in a loop-penalty list (causes steep math & long-context recall collapse).

## 4. Planted-Error Re-Verification, Circuit Breaker & Invariant Ratchet
- **Planted-error check:** Confirm `scripts/verify_pipeline.py --self-test` catches `rtg_G1_planted_rejected_think_leak`, and assert `decode_kwargs={"skip_special_tokens": True}` raises `RLGuardError`.
- **3-strike circuit breaker:** Three consecutive fixes without restoring `<think>` and OOD accuracy -> stop tuning, `LOOK` at 20 raw token-ID sequences, and diff template/loss code against baseline.
- **Human stop gate & ratchet:** Escalate to human sign-off before changing reward shaping or launching paid retraining; lock the caught failure into `G1` (`guard_masks.json`) or `facts.jsonl`.
