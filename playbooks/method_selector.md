---
doc_id: playbook-method-selector
tier: T1:UNIV
arch: [ALL]
obj: [ALL]
stage: [PREFLIGHT, DATA]
last_verified: 2026-12-07
---

# Method Selector — Escalation Ladder E0 to E2

Never jump directly to weight training or RL. Walk the `E0 -> E1 -> E2` escalation ladder strictly in order and stop at the lowest tier that clears your target metric and held-out CI.

## Visual Escalation Flowchart

```mermaid
flowchart TD
    S0["Read 10-20 Raw Base Failures"] --> E0{"E0: Syntax, Arithmetic, or Loop-Only?"}
    E0 -->|"Yes"| ACT_E0["Build Retry Loop, Typed Tool, or DRY-C"]
    ACT_E0 --> G0{"Clears Target on Held-Out?"}
    G0 -->|"Yes"| STOP_E0["DONE at E0: Zero Weight Drift"]
    G0 -->|"No (E0 Done)"| E1_TYPE{"Defect: Taste/Style or Capability?"}
    E0 -->|"No"| E1_TYPE
    E1_TYPE -->|"Style, Anti-Loop, Efficiency"| E1_DPO["E1b: LN-DPO, Span DPO, or FTPO"]
    E1_TYPE -->|"Capability or Reasoning"| BASE_ACC{"Base Pass1 and s/8 Band?"}
    BASE_ACC -->|"Below 20% or 0/8 walls"| E1_SFT["E1a: SFT, DFT, OPD, or SDFT Warmup"]
    BASE_ACC -->|"20-75% and Single Narrow Scope"| MDE_OK{"Held-Out Clears MDE?"}
    BASE_ACC -->|"Above 75%"| E0_CHK{"E0 Already Tried?"}
    E0_CHK -->|"No"| ACT_E0
    E0_CHK -->|"Yes"| STOP_HI["STOP RL: Targeted E1 Slice or Accept Base"]
    MDE_OK -->|"No: Small Suite or Budget"| E1_SFT
    MDE_OK -->|"Yes: n>=120 and Verifier"| E2_RL["E2: Single-Turn RLVR or Multi-Turn RL"]
```

## Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | New post-training request | `LOOK` at 10-20 failing base outputs + base `s/8` counts | Error breakdown computed | E0 | Never choose method before reading failures |
| **E0** | Over 50% failures are 1-line compiler, syntax, unit arithmetic, or serving loops | Run blind compile-retry, unit-matched typed calculator, or `DRY-C` | Held-out target met with 0 weight edits | ACT_E0 or E1_TYPE | Stop immediately at `STOP_E0` if E0 clears target |
| **ACT_E0** | E0 selected (max 1 pass) | Implement and evaluate runtime wrapper (`E0_tried = true`) | Held-out paired A/B clears target | G0 | Never re-enter `ACT_E0` after `G0 = No` |
| **G0** | E0 evaluation complete | Check held-out paired CI against target threshold | Target cleared with zero weight drift? | STOP_E0 or E1_TYPE | On `No`, escalate to `E1_TYPE` (do not loop back) |
| **E1_TYPE** | Real non-syntax defects remain after E0 | Classify residual failures: style/tone/pivots vs missing capability | Majority class identified | E1_DPO or BASE_ACC | Split mixed goals into separate pure stages |
| **E1_DPO** | Style, anti-loop, or think efficiency target | Run context-distilled LN-DPO, span-masked DPO, or isolated `lm_head` FTPO | Passes `P0-P2` + held-out validity & CI | `skills/rl-preflight/SKILL.md` | Never optimize raw AI detectors or mix span + long pairs |
| **BASE_ACC** | Verifiable capability / reasoning deficit | Measure base `Pass@1`, `pass@8`, and `1-7/8` prompt fraction | `< 20%` -> E1a; `20%-75%` -> MDE_OK; `> 75%` -> E0_CHK | E1_SFT, MDE_OK, or E0_CHK | Bands partition `[0%, 100%]` with zero gaps |
| **E0_CHK** | Base `Pass@1 > 75%` | Check one-shot flag `E0_tried` | `E0_tried == false` -> ACT_E0; `true` -> STOP_HI | ACT_E0 or STOP_HI | Breaks `ACT_E0 -> G0 -> BASE_ACC -> ACT_E0` cycle |
| **E1_SFT** | Base `< 20%`, small budget, or small eval `n` | If distilling: 30-task teacher dominance & length gate on student tokenizer | Net trainable teacher-only solves `>= 20%` inside `max_seq_len` | `skills/rl-preflight/SKILL.md` | Abort distillation before GPU if teacher fails dominance gate |
| **MDE_OK** | Candidate for RLVR / multi-turn RL (`E2`) | Compute held-out 80%-power MDE (`2.80*SE`), scope width, and rollout budget | Single narrow capability AND `n >= 120-150`, `K >= 8-16` | E2_RL or E1_SFT | If suite or budget misses MDE, switch to dense OPD/SDFT |
| **E2_RL** | E1 plateaued (or base in `20%-75%` single scope) & powered eval ready | Run `P0-P2` preflight (`3^G`, stub EV, trunc grad, per-turn credit) | All `P0-P2` gates green | `skills/rl-preflight/SKILL.md` | HUMAN STOP GATE before paid full-scale RL launch |

## Method Comparison Matrix (Scope & Disqualifiers)

| Method | Tier | Signal Density | Required Base Band | Min Held-Out Power | Hard Disqualifier |
|---|---|---|---|---|---|
| **Compile Retry / Typed Tool / DRY-C** | `E0` | Exact runtime oracle | High `pass@8` or syntax/math errors | Paired A/B, `n >= 60` | Hardcoded tool units mismatching eval units |
| **SFT / DFT** | `E1` | Dense per-token CE | `< 20%` or new format/knowledge | `n >= 60`, `K >= 4` | Truncating mid-`<think>` or row-ratio replay dilution |
| **OPD (On-Policy Distillation)** | `E1` | Dense reverse-KL (7-10x fewer steps) | 0%-75% (< 20% to 75% band) | `n >= 60`, `K >= 8` | Tokenizer mismatch (`MAE > 0`) or teacher cutoffs |
| **SDFT (Self-Distillation)** | `E1` | Dense signed `-reverse_kl` | `25%-50%` residual non-syntax bugs | `n >= 60`, `K >= 8` | Offline pair-SFT substituted for on-policy rollouts |
| **LN-DPO / Span DPO** | `E1` | Pairwise preference margin | Model already generates target style | `n >= 60` + OOD gates | Mixing short span pairs with 4k anti-loop pairs |
| **FTPO (`lm_head` LoRA)** | `E1` | Vocab-level logit shift | Targeted lexical / multilingual fix | `n >= 60` + spectral audit | `Adam eps=1e-8` (must use `eps=1e-4`) |
| **Single-Turn RLVR (Dr. GRPO / DAPO / GSPO)** | `E2` | Sparse `O(1)` bit/episode | `20%-75%` (`1-7/8` `mean@8`) | `n >= 120`, `K >= 8-16` | 10+ mixed task families or 0/8 hard walls |
| **Multi-Turn RL** | `E2` | Sparse + env `stderr` | 3-turn `25%-75%` solve band | `n >= 120-150`, `K >= 8-16` | Broadcast Turn-1 credit or unmasked `stderr` tokens |

## Key Operational Details
- **E0 Short-File Repair Format:** Use full-file rewrite plus repeat-error fresh-start fallback on files under 300 lines; reserve targeted diff patches for large repository files.
- **Screen With 8 Samples, Never 4:** A task with true pass probability 0.8 hits 4/4 roughly 41% of the time; always screen RL candidate pools with `s/8` (`1-7/8` band; core `2-6/8`).
- **Next Step:** Once a tier (`E1` or `E2`) is chosen, proceed directly to `skills/rl-preflight/SKILL.md` for `P0-P2` verification.
