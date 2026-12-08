---
doc_id: core-06-preflight-kill-gates
tier: T1:UNIV
arch: [ALL]
obj: [ALL]
stage: [PREFLIGHT, TRAIN, DEBUG]
preconditions: ["Training script, dataset, and evaluation harness assembled", "Target arch, obj, and mode tags declared"]
last_verified: 2026-12-07
---

# Core 06 — Preflight Gates (`P0–P2`), Scoped Kill Rules & Post-Launch Loop

## 1. Crux & Routing
- **Crux:** Catch masking, normalization, optimizer, device, and bundle defects at $0 before paid compute, enforce machine-checkable `P1` GO gates without deadlocking autonomous agents, and assert scoped kill rules before writing checkpoints.
- **Read when:** Immediately before launching any SFT, distillation, DPO, FTPO, or RLVR run longer than 2 steps, or when wiring automated monitoring and rollback.
- **Skip when:** Still deciding whether to train weights at all (`core/01_modality_gate_and_eval.md`).
- **Rule IDs:** `RLC-050` .. `RLC-055`

---

## 2. Mental Model & Invariants

Every catastrophic post-training failure is already visible at Step 0 (CPU mock), Step 1–2 (live trace), or Step 15 (single-batch overfit). Never conflate the **Method Escalation Ladder (`E0 -> E1 -> E2`)** with the **Preflight Gate Sequence (`P0 -> P1 -> P2`)**:

### 2.1 The 3-Step Preflight Sequence (`P0 -> P1 -> P2`)
1. **`P0` — $0 Local Mock-Model CPU E2E + Step-0 Invariants + Bundle Check (`RLC-050`):**
   - Run `python3 scripts/verify_pipeline.py --self-test` and `pytest tests/` proving every invariant fires on planted bugs.
   - In your trainer repo, execute the full `precache -> train(2 steps) -> overfit(3 steps) -> eval_scorer -> save -> reload` code path locally on CPU against a tiny 2-layer synthetic mock model, asserting `model.training == True` before every `backward()`, zero raw-tensor JSON serialization errors, and `embed_tokens` + trainable LoRA tensors on the expected device (`check_model_state_and_device`).
   - Extract the exact upload tarball into a clean isolated tempdir (`python3 -I`) with zero parent repo on `PYTHONPATH` (`check_remote_bundle_and_env`, asserting root-owned tarball headers, syntax parse, and clean entrypoint import).
   - Inspect actual `named_parameters()` / `adapter_model.safetensors` keys to verify exact per-family trainable counts.
2. **`P1` — 2-Step Live-Trace Smoke with Machine-Checkable `GO` Predicate (`RLC-051`):**
   - Run the exact production command on the target backend for **2 live steps**, emitting `metrics.jsonl` and `rollouts.jsonl` (governed by `scripts/schemas/step_trace.schema.json`) alongside structured `guard_*.json` payloads (holding per-guard keyword arguments for `scripts/rl_runtime_guard.py`).
   - Compute broadcast-safe exact relative weight delta strictly **over adapted tensors** via `[r, r]` Gram traces (`(alpha / r) * sqrt(tr((B^T B)(A A^T))) / ||W||_F` where `DeltaW = (alpha / r) B A`, streaming one pair at a time rather than materializing dense `[E, d, d]` matmuls, fail-closed on missing keys).
   - **Machine-checkable `P1` `GO` predicate (no autonomous-agent deadlock):** Automatically declare `P1 = GO` when ALL of the following pass with exit code 0:
     - `scripts/verify_pipeline.py --trace-dir <p1_dir>` exits 0 and writes `<p1_dir>/guard_receipt.json` via `GuardSession` verifying the required on-disk trace guards (default `G1,G2,G4,G5,G6,G7`; pass `--required-guards` to include `G8` when merging, failing closed on any missing required guard file; `G3` is an in-process live-model check and `G9` is a visual canvas probe).
     - `scripts/inspect_run.py --run-dir <p1_dir> --arch <A> --obj <O> --mode <M> --kill-rules reference/kill_rules.yaml` exits 0 strictly iff `status == "HEALTHY"` (`WARN`, `INCOMPLETE`, and `ABORT` exit 1 by default; pass `--allow-warn` only when warnings are explicitly tolerated).
     - `train_eos_unmasked == 100%` (SFT) or symmetric EOS zeroed (DPO); `skipped_val_count == 0`; effective replay token share within `[0.20, 0.40]` when replay is active.
     - Completion-only `lp_gap_max <= 0.05` and `lp_gap_mean <= 0.01` (or `GSPO` enabled if between 0.01 and 0.05); `min_group_uniq >= 2` on sampled rollouts.
     - Optional human / multi-family independent review is reserved strictly for **novel loss objectives, reward-definition changes, or high-budget full-scale launches** (Human Stop Gate), never blocking standard verified runs.
3. **`P2` — 15-Step Single-Batch Overfit Diagnostic (`RLC-052`):**
   - Immediately after `P1`, run 15 optimizer steps on 1 fixed contrast batch (1–2 minutes).
   - **If `seen_acc` fails to reach 100%** with sharp monotonic loss drop or large positive DPO margin: **STOP** — fix masking, LR, optimizer, `model.eval()`, or LoRA attachment bugs.
   - **If `P2` hits 100% cleanly while validation stays flat:** Pipeline and capacity are verified — **data SNR / pair contrast** is the sole bottleneck (`FACT-PREFLIGHT-OVERFIT`). Fix data contrast rather than sweeping LR.

### 2.2 Scoped Kill Rules & Abort-Before-`resume.json` Discipline
All kill predicates live in `reference/kill_rules.yaml` (single source of truth), evaluated by `scripts/inspect_run.py` against run telemetry while `scripts/rl_runtime_guard.py:check_kill_gate_and_resume` enforces per-step threshold checks and resume integrity in `guard_kill_gate.json`:
- **Never hardcode un-scoped run constants:** Truncation aborts are **baseline-relative** (`ratio_to_baseline_gt: 2.0`, 3-step streak) rather than raw fixed cutoff counts; thinking-length aborts carry `exclude_modes: [reasoning_efficiency]` so intentional compression runs are not falsely killed while complete thinking extinction (`think_rate < 0.50`) still aborts.
- **Assert BEFORE saving checkpoints or `resume.json` (`RLC-053`):** Every kill rule exits non-zero *before* checkpoint serialization so an exploded step can never corrupt resume state. Never downgrade a hard kill gate to a soft warning.
- **Fail-closed on `NaN`/`Inf` and missing keys (`RLC-054`):** Missing required metric keys or non-finite values immediately abort; every resume asserts `resume_step > prev_step`, exact checkpoint SHA match, and existing read-only `base_probes_path`.

### 2.3 Closed-Loop Post-Launch Lifecycle
Preflight is not the end of monitoring. Every full run executes a closed loop:
```mermaid
flowchart TD
    P0["P0: $0 CPU Mock + Invariants + Bundle"] -->|"PASS"| P1["P1: 2-Step Live Trace (Machine GO)"]
    P1 -->|"GO"| P2["P2: 15-Step Single-Batch Overfit"]
    P2 -->|"100% seen"| RUN["Full Run (Ckpt every 10-40 steps)"]
    P2 -->|"Fails"| TRI1["Halt -> T1_flat_loss_reward.md"]
    RUN --> PROBE["Step 10 & 20 Unhinted Probes + Kill Check"]
    PROBE -->|"Kill Fired"| ROLL["Abort before resume.json -> Triage Loop"]
    PROBE -->|"Healthy"| MERGE["Post-Hoc WiSE-FT Sweep + Merge Gate"]
    MERGE -->|"proj_kept in 0.90-1.10 & KL<=1e-3"| EVAL["Held-Out Powered Eval (MDE + CI95)"]
    EVAL -->|"PASS"| SHIP["Log Fact + Invariant Ratchet -> SHIP"]
```

---

## 3. Decision Flowchart / Table

| Gate / Telemetry Outcome | Diagnosis | Next Deterministic Action |
|---|---|---|
| `P0` fails on mock CPU or bundle import | Code, mask, device, or packaging bug | Fix exact failing check; re-run `verify_pipeline.py --self-test` before GPU boot. |
| `P1` fails `lp_gap`, replay mass, or EOS check | Live engine/tokenizer/weighting mismatch | Fix single layer; re-run 2-step trace until machine `GO` passes. |
| `P2` fails to overfit 1 fixed batch in 15 steps | Trainer/optimizer/mask/attachment bug | Halt launch; inspect `requires_grad`, `model.training`, LR, and loss signs (`T1`). |
| `P2` hits 100% seen but val stays flat | Data SNR or low contrast (pipeline clean) | Stop LR sweeps; upgrade data contrast (`RLC-022`, `RLC-023`, `RLC-003`). |
| Active kill rule fires mid-run | Live training anomaly | Abort before `resume.json`; open linked `playbooks/triage/T*.md` recovery loop. |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `RLC-050` · `[T1:UNIV | ALL | ALL | PREFLIGHT | MEASURED | HARD_ASSERT]`
  - **Action:** Run `scripts/verify_pipeline.py --self-test`, execute full `precache/train/overfit/eval/save/reload` on a tiny CPU mock model (`model.training == True`), and verify clean upload tarball import in an isolated tempdir before renting GPUs.
  - **Applies when:** Before launching any training job longer than 2 steps or provisioning cloud compute.
  - **Falsifier / Override (`wrong_if`):** Re-running an identical previously `P0`-verified commit with zero code, data, or config changes.
  - **Check:** `scripts/verify_pipeline.py:run_self_test`
  - **Evidence:** `FACT-OPS-POD-CAP-BUGS`, `FACT-PREFLIGHT-OVERFIT`.

- **ID & Scope:** `RLC-051` · `[T1:UNIV | ALL | ALL | PREFLIGHT | DERIVED | HARD_ASSERT]`
  - **Action:** Run exact production config for 2 live steps dumping metrics, rollouts, completion-only `lp_gap`, replay token mass, EOS unmasking, and adapted-tensor Gram-trace `rel_weight_delta`; proceed on machine-checkable `GO` predicate.
  - **Applies when:** Immediately after `P0` passes on a new run, architecture, or objective change.
  - **Falsifier / Override (`wrong_if`):** Resuming an already `P1`-verified run from an audited checkpoint with identical trainer code.
  - **Check:** `scripts/verify_pipeline.py:run_custom_guards`
  - **Evidence:** `FACT-SFT-REPLAY-DILUTION`, `FACT-OPS-POD-CAP-BUGS`.

- **ID & Scope:** `RLC-052` · `[T1:UNIV | ALL | SFT,DISTILL,DPO,RLVR | PREFLIGHT | MEASURED | HIGH]`
  - **Action:** Run 15 optimizer steps on 1 fixed contrast batch immediately after `P1`; halt and debug trainer if `seen_acc < 100%`, or fix data SNR (not LR) if `P2` passes while validation stays flat.
  - **Applies when:** Launching any new trainer pipeline, dataset, or loss objective.
  - **Falsifier / Override (`wrong_if`):** Pure zero-variance RL batch without a synthetic contrast pair constructed for `P2`.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-PREFLIGHT-OVERFIT` ([style DPO case study](../case_studies/mimic_style_dpo.md#context-distilled-pairs)).

- **ID & Scope:** `RLC-053` · `[T1:UNIV | ALL | ALL | TRAIN,PREFLIGHT | MEASURED | HARD_ASSERT]`
  - **Action:** Evaluate all in-scope kill rules from `reference/kill_rules.yaml` as hard non-zero assertions *before* writing checkpoints or `resume.json`; never downgrade kill gates to soft warnings.
  - **Applies when:** Every training step loop and checkpoint boundary.
  - **Falsifier / Override (`wrong_if`):** Interactive dry-run debugging explicitly marked non-checkpointing.
  - **Check:** `scripts/rl_runtime_guard.py:check_kill_gate_and_resume`
  - **Evidence:** `FACT-OPS-POD-CAP-BUGS`, `FACT-RLVR-TRUNC-DAMPING`.

- **ID & Scope:** `RLC-054` · `[T1:UNIV | ALL | ALL | TRAIN,DEBUG | DERIVED | HARD_ASSERT]`
  - **Action:** Fail closed on any `NaN`/`Inf` or missing required kill-gate metric key, and assert `resume_step > prev_step`, exact checkpoint SHA match, and existing read-only `base_probes_path` on every resume.
  - **Applies when:** Every automated training and checkpoint resume loop.
  - **Falsifier / Override (`wrong_if`):** Never waive `NaN`/`Inf` or checkpoint integrity checks.
  - **Check:** `scripts/rl_runtime_guard.py:check_kill_gate_and_resume`
  - **Evidence:** `FACT-OPS-POD-CAP-BUGS`.

- **ID & Scope:** `RLC-055` · `[T1:UNIV | ALL | SFT,DISTILL,DPO,RLVR | TRAIN,EVAL | MEASURED | HIGH]`
  - **Action:** Save checkpoints every 10–40 steps and run live unhinted generation probes (not just proxy CE) at Steps 10 and 20 to detect forgetting, loop onset, or flat reward before mid-run collapse.
  - **Applies when:** Any training run exceeding 20 steps.
  - **Falsifier / Override (`wrong_if`):** Ultra-short polish run `<= 10` total steps (probe at final step).
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-RLVR-KL-ANCHOR`, `FACT-RLVR-TRUNC-DAMPING`.

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

- **Never deadlock an autonomous pipeline waiting for unscripted prose approval on standard `P1` runs** (`T1:UNIV | DERIVED`): Use the machine-checkable `P1` `GO` predicate; reserve human sign-off for oracle/reward changes and paid full-scale authorization.
- **Never compute `||DeltaW||_F / ||W||_F` over full frozen MoE model weights** (`T1:UNIV | DERIVED`): Full-model denominators dilute adapted-tensor deltas 10–100x and falsely fire `KILL-DEAD-UPDATE` (`reference/glossary.md`).
- **Avoid long runs with only midpoint and final checkpoints** (`T1:UNIV | MEASURED`): Mid-run stalling or collapse wastes the entire budget if clean intermediate checkpoints were not saved (`FACT-RLVR-TRUNC-DAMPING`).
- **Never evaluate `eff_rank < 15` as a universal FTPO kill rule** (`T1:UNIV | DERIVED`): Banning fewer than 15 exact tokens mathematically caps update rank at `<= 14`; use `offtarget_vocab_energy > 0.01` (`KILL-LMHEAD-SPILLOVER`) instead.

### What Did NOT Work (revisit when...)

| Attempt | Failure Mode | Revisit When |
|---|---|---|
| Prose-only launch plans without `P0` mock CPU tests | Missed `model.eval()` bugs, missing bundle imports, and replay dilution | Always run `P0` + `P1` + `P2` |
| Soft warning-only kill checks written *after* `resume.json` | Corrupted resume state and wasted remaining GPU hours | Hard-assert kill gates before checkpoint writes |
| Hardcoded raw cutoff counts & un-scoped `<think>` drop aborts | False-fired on high-baseline tasks and efficiency runs | Scoped `ratio_to_baseline_gt` + `exclude_modes` in `kill_rules.yaml` |
| Dense `[E, d, d]` LoRA delta materialization for Frobenius checks | Multi-GiB host heap OOM on batched MoE tensors ([case study](../case_studies/flumah_rlvr.md#truncation-damping)) | Streaming `[r, r]` Gram traces (`(alpha/r)*sqrt(tr((B^T B)(A A^T)))`) |

---

## 6. What to Check (Executable Gates & Exit Criteria)

1. **`P0` command:** `python3 scripts/verify_pipeline.py --self-test && python3 scripts/rl_runtime_guard.py --verify-ledger` (must exit 0).
2. **`P1` command:** `python3 scripts/verify_pipeline.py --trace-dir <p1_dir> && python3 scripts/inspect_run.py --run-dir <p1_dir> --arch <A> --obj <O> --mode <M> --kill-rules reference/kill_rules.yaml` where `<M>` is `standard` or `reasoning_efficiency` (`"default"` is accepted as an alias for `"standard"`). `--trace-dir` automatically writes `<p1_dir>/guard_receipt.json`, and `inspect_run.py` exits 0 strictly iff `status == "HEALTHY"` (`WARN` exits 1 by default; opt in with `--allow-warn` only when warnings are explicitly accepted).
3. **`P2` exit criterion:** 15-step single-batch overfit achieves `seen_acc == 1.00` with monotonic loss drop or large positive margin (`> +0.20` DPO).
4. **Live-run invariant:** `GuardSession` writes `<run_dir>/guard_receipt.json` with `all_passed == true` and `check_count > 0` before every checkpoint write.

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Loop Link |
|---|---|---|---|
| `KILL-DEAD-UPDATE` fires past `min_steps` | Frozen `lora_B`, stray `model.eval()`, or full-model denominator | Check `check_model_state_and_device` + `P2` overfit | [T1_flat_loss_reward.md](../playbooks/triage/T1_flat_loss_reward.md) |
| `KILL-KL-EXPLOSION` or `KILL-LP-GAP-ABORT` fires | Unnormalized loss, hot LR, or sampler/trainer divergence | Run `check_lp_gap` + inspect Step-1 `metrics.jsonl` | [T2_kl_spike.md](../playbooks/triage/T2_kl_spike.md) |
| `KILL-LMHEAD-SPILLOVER` fires under FTPO | Uncancelled `log Z` or `Adam(eps=1e-8)` BF16 dust | Audit `offtarget_vocab_energy` & `Adam eps=1e-4` | [T2_kl_spike.md](../playbooks/triage/T2_kl_spike.md) |
| `KILL-THINK-LEN-COLLAPSE` fires on efficiency run | Missing `mode=reasoning_efficiency` tag in `metrics.jsonl` | Verify `mode` metadata passed to `inspect_run.py` | [T3_reasoning_collapse.md](../playbooks/triage/T3_reasoning_collapse.md) |
| `KILL-TRUNC-SURGE` fires mid-run | Truncation damping or loop onset | Run 4-way cutoff triage + `check_truncation_grad_mass` | [T4_loops_and_cutoffs.md](../playbooks/triage/T4_loops_and_cutoffs.md) |
| `KILL-FORMAT-VALID-DROP` fires | Special-token stripping or broken EOS masking | Inspect decoded rollouts (`LOOK`) + `format_valid_rate` | [T7_eval_drop.md](../playbooks/triage/T7_eval_drop.md) |
