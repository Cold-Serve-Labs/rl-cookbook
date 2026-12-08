---
name: rl-preflight
description: "Run pre-launch modality escalation (E0-E2), $0 CPU mock & step-0 math/mask invariants (P0), fail-closed G1-G9 runtime bug guards, 2-step live trace machine-checkable GO gate (P1), and 15-step single-batch overfit (P2) before launching post-training compute."
license: Apache-2.0
doc_id: skill-rl-preflight
tier: T1:UNIV
arch: [ALL]
obj: [SFT, DISTILL, DPO, FTPO, RLVR, MULTITURN]
stage: [PREFLIGHT, DATA]
last_verified: 2026-12-07
---

# Sub-Skill: `rl-preflight` (E0-E2 Modality Gate & P0-P2 Launch Audit)

Catch every masking, loss-normalization, reward-EV, device-placement, and eval-harness bug before spending GPU hours.

## Use When
- Designing a new SFT, DFT, OPD, SDFT, DPO, FTPO, RLVR, or multi-turn RL run.
- Modifying any reward function, loss mask, LoRA target list, LR, Adam `eps`, sampling parameter, or dataset split.
- Auditing a 2-step live trace or single-batch overfit before authorizing full-scale compute.

## Do NOT Use When
- A training run is already failing mid-flight with anomalies -> use `skills/rl-debug/SKILL.md`.
- Training is finished and you are merging or quantizing weights -> use `skills/rl-merge-quant/SKILL.md`.
- The job requires only prompt/runtime work with zero weight updates (stop after `E0` in `playbooks/method_selector.md`).

## Inputs to Gather First (Before Writing Configs or Code)
1. **Situation Card (`playbooks/situation_card.md`):** Architecture (`DENSE`, `MOE_SHARED`, `MOE_NOSHARED`, `DELTANET`, `LOOPED`), objective, deployment precision, VRAM/budget cap.
2. **Base Failure Sample (`LOOK`):** 10-20 decoded raw failures from the frozen base model on target tasks.
3. **Learnability & Eval Power:** Base `s/8` solve counts per prompt (`1-7/8` band for RL) and held-out `n`, `K`, and approximate MDE.
4. **Tokenizer & Special Tags:** Exact `eos_token_id`, `<think>` / `</think>`, tool tags, and chat template rendering on `dataset[0]`.
5. **Scoped Rules Lookup:**
   ```bash
   python3 scripts/rlc.py build
   python3 scripts/rlc.py search "preflight" --arch <ARCH> --obj <OBJ> --layer L1,L2 --max-bytes 4000
   ```

## Phase 1 — Modality & Escalation Gate (`E0-E2`)
Walk `playbooks/method_selector.md` in strict order before touching trainer code:
1. **`E0` Runtime/Tool Check:** Confirm failures are not fixable by a compile/test retry loop, typed domain tool (unit-matched), or zero-training `DRY-C` / reasoning budget.
2. **Narrow Single Capability:** Confirm one coherent task family; never smear sparse RL across 10+ unrelated domains.
3. **Base Accuracy Band:** For RL (`E2`), require base `Pass@1` in 20%-75% (`1-7/8` `mean@8` per prompt; core `2-6/8`). If base `Pass@1 < 20%`, route to `E1` (SFT / OPD / SDFT) first; if `> 75%`, inspect whether `E0` runtime or narrow `E1` preference polish suffices.
4. **Distillation Dominance Gate (if `DISTILL`):** Run a 30-task pre-GPU probe on the student tokenizer; require at least 20% net trainable teacher-only solves fitting under `max_seq_len`.
5. **Eval MDE & Morphology Pilot:** Confirm held-out `n >= 60` minimum (`n >= 120-150`, `K >= 8-16` for multi-turn RL). For anti-loop work, run a 10-call morphology pilot on the target precision first.

## Phase 2 — Preflight `P0`: Zero-Cost CPU Mock, Step-0 Invariants & G1-G9 Guards

Run the built-in self-test, 76-bug ledger verifier (54 guarded / 22 manual-audit & external), and trace-directory guard runner before provisioning any cloud GPU:

```bash
python3 scripts/verify_pipeline.py --self-test
python3 scripts/rl_runtime_guard.py --verify-ledger
python3 scripts/verify_pipeline.py --trace-dir <p0_trace_dir>
```

### Mandatory `P0` Mathematical Invariants (`scripts/verify_pipeline.py`)
| Objective | Required Function | What Bug It Blocks |
|---|---|---|
| SFT / Distill | `check_grad_accum_length_invariance` | Microbatch-mean GA short-row bias (10x-50x) |
| SFT / Replay | `check_replay_token_mass` | Row-ratio dilution hiding tiny active replay mass |
| DPO / Span | `check_dpo_prompt_anchored_mask`, `check_dpo_pair_eos_symmetry` | Prompt leakage, unshifted mask, asymmetric EOS |
| RLVR / GRPO | `check_grpo_advantage_signs` (exhaustive `3^G`) | Positive sloppy advantage (`r_slop > 1/(G-1)` or unclamped zero-clean) |
| RLVR / Code | `check_compile_stub_ev` | Stub-hackable partial credit (`c_partial >= p/(1-q)`) |
| RLVR / Cutoff | `check_truncation_grad_mass` | Truncation damping teaching `max_tokens` stalls |
| RLVR / Async | `check_lp_gap` | Sampler-vs-trainer logprob drift (`warn 0.01`, `abort 0.05`) |

### Integrated Fail-Closed Runtime Guards (`scripts/rl_runtime_guard.py`)
Emit structured `guard_*.json` trace payloads from your CPU mock run into `<p0_trace_dir>` (or wrap trainer code directly with `GuardSession(run_dir)`):

| Guard | Callable | Trace Payload File | Key Failure Caught |
|---|---|---|---|
| **G1** | `check_batch_masks` | `guard_masks.json` | Prompt leak, rejected `</think>` mask, `skip_special_tokens=True`, abstention NLL |
| **G2** | `check_advantage_and_replay` | `guard_advantages.json` | Non-zero group mean, sloppy adv > 0, replay mass outside band, bucket divergence |
| **G3** | `check_model_state_and_device` | (in-process model check) | Stray `model.eval()` before backward, CPU-offloaded `embed_tokens`, forbidden LoRA targets |
| **G4** | `check_rollout_diversity` | `guard_rollouts.json` | Fixed-seed clones (`min_uniq < 2`), empty answers, echoed `logprobs == ref_logprobs`, Adam `eps` freeze |
| **G5** | `check_kill_gate_and_resume` | `guard_kill_gate.json` | NaN bypassing thresholds, soft-warn kill gates, non-monotonic resume step/SHA |
| **G6** | `check_eval_harness` | `guard_eval_harness.json` | Stub prompts, broken scorer golden cases, empty leak files, 13-gram train-eval leak, grader SHA drift |
| **G7** | `check_remote_bundle_and_env` | `guard_remote_env.json` | `MAX_PODS_PER_STAGE != 1`, spend cap breach, non-root tar uid/gid, subshell `HF_HOME`, bare `pkill -f` |
| **G8** | `check_merge_retention` | `guard_merge_retention.json` | `proj_kept` outside `[0.90, 1.10]`, export parity drift, null `base_model_name_or_path` |
| **G9** | `web_guard:isolated_canvas` | (UI/visual probe check) | Truncated HTML, JS errors, blank WebGL canvas masked by DOM HUD |

**CPU Mock E2E Requirement:** Run `precache -> train(2 steps) -> overfit(3 steps) -> eval_scorer -> save -> reload` on a 2-layer CPU mock model, inspect actual `named_parameters()` (never trust `adapter_config.json`), and test isolated tarball import in a clean temporary directory.

## Phase 3 — Preflight `P1`: 2-Step Live Trace & Machine-Checkable `GO` Predicate

Execute the exact production command on the real backend for 2 steps, logging `metrics.jsonl` and `rollouts.jsonl` (4 telemetry groups and rollout records governed by `scripts/schemas/step_trace.schema.json`) alongside structured `guard_*.json` payloads (per-guard keyword arguments for `scripts/rl_runtime_guard.py`), then run:

```bash
python3 scripts/verify_pipeline.py --trace-dir <p1_run_dir>
python3 scripts/inspect_run.py --run-dir <p1_run_dir> --arch <ARCH> --obj <OBJ> --mode <MODE> -k 10 --json
```

(`verify_pipeline.py --trace-dir <p1_run_dir>` verifies the required on-disk trace guards — default `G1,G2,G4,G5,G6,G7`; pass `--required-guards` to add `G8` when merging, failing closed on any missing required guard file — and writes `<p1_run_dir>/guard_receipt.json` via `GuardSession`. `G3` is an in-process live-model check and `G9` is a visual canvas probe. `<MODE>` is `standard` or `reasoning_efficiency`, with `"default"` accepted as an alias for `"standard"`.)

### Binary Machine-Checkable `P1 GO` Predicate (Zero Autonomous Deadlock)
All conditions below MUST evaluate `true` to pass `P1`:
1. **`inspect_run.py` exit code is 0** (strictly iff `status == "HEALTHY"`, `abort_count == 0`, zero schema errors, and zero non-finite values across all 4 telemetry groups; `WARN` exits 1 by default unless `--allow-warn` is explicitly passed).
2. **`guard_receipt.json` (written by `verify_pipeline.py --trace-dir` or in-trainer `GuardSession`) has `all_passed == true` and zero missing required guards** across the required on-disk guard set (`G1,G2,G4,G5,G6,G7`, plus `G8` via `--required-guards` when loading/merging; `G3` verified in-process on the live model).
3. **Completion-only `lp_gap` is clean (RL/distill):** `lp_gap_max <= 0.05` and `lp_gap_mean <= 0.01` via explicit `forward()` on completion tokens only (not prompt-zeroed server KL); if `0.01 < lp_gap_mean <= 0.05`, switch importance ratios to sequence-level `GSPO`.
4. **Effective token mass matches intent:** SFT replay token-mass share within `+/- 0.05` of target; RL `active_groups` non-degenerate; EOS unmasked in SFT / symmetrically zeroed in DPO.
5. **Non-zero weight update confirmed:** Broadcast-safe Gram-trace Frobenius `||dW||_F / ||W||_F` (over adapted tensors) is finite and strictly greater than 0 after step 1-2.
6. **`LOOK` rollout spot-check passes:** 10 sampled decoded rollouts show intact special tags (`<think>`, `</think>`, tool tags), non-cloned outputs (`unique_completion_ratio > 0.5` for `G > 1`), and sane verifier scores.

*Optional multi-family human/independent code audit:* Before expensive full-scale cloud runs, hand raw `P1` trace JSON + trainer code to an independent reviewer alongside this binary receipt.

## Phase 4 — Preflight `P2`: 15-Step Single-Batch Overfit Discriminator

Run 15 optimizer steps on 1 fixed batch (1-2 minutes) to decouple pipeline bugs from data quality:
- **FAIL (`seen_acc < 100%` or flat/non-monotonic loss margin):** STOP immediately. You have a masking, LR, optimizer `eps`, `model.eval()`, or LoRA attachment bug. Route to `skills/rl-debug/SKILL.md` (`T1_flat_loss_reward.md`).
- **PASS (`seen_acc == 100%` with clean margin):** Pipeline and adapter capacity are proven functional. If held-out validation later stays flat, the bottleneck is data SNR / contrast — do NOT blindly sweep LR.

## Hard Stop Gates & Required Output Receipt
- **HUMAN STOP GATE:** Never launch paid full-scale cloud compute or modify the held-out oracle without explicit human sign-off.
- **Required `P0-P2` Receipt:** Report (1) Situation tags + `E0-E2` verdict, (2) `verify_pipeline.py --self-test` & `--trace-dir` status, (3) `guard_receipt.json` summary, (4) `P1` binary GO fields, and (5) `P2` step-1 -> step-15 loss/accuracy curve.
