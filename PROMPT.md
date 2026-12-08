# RL Cookbook v2 — Harness-Agnostic Task Prompt

Copy this prompt into any coding agent (Claude Code, Codex, Gemini CLI, Cursor, Pi) and fill in the bracketed target block before starting a post-training task.

---

```markdown
Follow the Cold-Serve Labs RL Cookbook v2 workflow in this repository (`SKILL.md`).
Do not guess defaults from memory. Query the local L0-L3 memory DB and pass all
executable gates before launching GPU compute or shipping weights.

## Target Specification (Fill In Before Running)
- **Task Goal & Success Metric:** <e.g., lift held-out pass@1 by >= +8 pp without OOD regression>
- **Base Model & Architecture Class:** <DENSE | MOE_SHARED | MOE_NOSHARED | DELTANET | LOOPED>
- **Candidate Objective:** <E0_RUNTIME | SFT | DISTILL | DPO | FTPO | RLVR | MULTITURN | MERGE>
- **Deployment Target & Precision Budget:** <BF16 | FP8 | GGUF Q4/Q6/Q8 | runtime --lora; VRAM cap>
- **Evaluation Suite & Sample Size (n, K):** <suite name, n tasks, K rollouts/task, grader command>
- **Training & Serving Stack:** <trainer path/framework, inference engine, hardware/budget cap>
- **Mutable Surface:** <exact training/config/merge paths you may edit>
- **Immutable Surface (NEVER EDIT):** <eval suite, verifier/grader, held-out prompts, kill thresholds>

## Mandatory Execution Order
1. **Step 0 — Build Memory DB & Verify Local Guards:**
   - Run `python3 scripts/rlc.py build`
   - Run `python3 scripts/verify_pipeline.py --self-test`
   - Run `python3 scripts/rl_runtime_guard.py --verify-ledger`
2. **Situation Card & Scoped Retrieval:**
   - Fill `playbooks/situation_card.md` and emit exact `#arch #obj #deploy` tags.
   - Query scoped rules only:
     `python3 scripts/rlc.py search "<query>" --arch <ARCH> --obj <OBJ> --layer L1,L2 --max-bytes 4000`
   - Read `00_mental_model.md` plus at most 1-2 scoped `core/` or `architectures/` files.
3. **Escalation Gate (`E0-E2`):**
   - Walk `playbooks/method_selector.md`. Read 10-20 raw failing base rollouts first.
   - If runtime retries, typed tools, or zero-training controls (`E0`) solve the task, STOP and report.
   - Confirm held-out `n` and `K` clear MDE; confirm `1-7/8` learnability band before RL (`E2`).
4. **Preflight Gate (`P0-P2`, follow `skills/rl-preflight/SKILL.md`):**
   - `P0`: Run $0 CPU mock + step-0 invariants + runtime guards (`scripts/verify_pipeline.py --trace-dir <dir>` verifies the 6 default on-disk trace guards `G1, G2, G4, G5, G6, G7` — pass `--required-guards` to include `G8` when merging, failing closed on any missing required guard file — and writes `<dir>/guard_receipt.json` via `GuardSession`; use `--trace-dir` only on trusted local directories and pass `--allow-bundle-import` explicitly if `guard_remote_env.json` uses `bundle_entrypoint`; run `G3` in-process on the live model and `G9` for WebGL visual canvas probes).
   - `P1`: Run exact 2-step live trace and verify the machine-checkable `GO` predicate via `scripts/verify_pipeline.py --trace-dir <dir>` and `scripts/inspect_run.py` (exits `0` strictly iff `status == "HEALTHY"`; `WARN` exits `1` by default).
   - `P2`: Run 15-step single-batch overfit to rule out pipeline bugs before full compute.
   - **HUMAN STOP GATE:** Pause for explicit sign-off before launching paid full-scale compute or editing any oracle/reward.
5. **Monitor & Recursive Debug (follow `skills/rl-debug/SKILL.md`):**
   - Run `python3 scripts/inspect_run.py --run-dir <dir> --arch <ARCH> --obj <OBJ> -k 10`.
   - On any kill trigger or anomaly, run `python3 scripts/rlc.py triage --symptom <S> --arch <ARCH> --obj <OBJ>`.
   - Check Layer 0 (telemetry/serving/eval artifacts) FIRST. State `PREDICT` and `wrong_if`, change ONE variable, re-verify with a planted-error check, and halt on the 3-strike circuit breaker.
6. **Merge, Quantize & Held-Out Ship Gate (follow `skills/rl-merge-quant/SKILL.md`):**
   - Route through `playbooks/deploy_and_merge_tree.md`.
   - Assert `proj_kept in [0.90, 1.10]` (`proj_kept / alpha in [0.90, 1.10]` for WiSE-FT) via `check_merge_survival` / `check_merge_retention`, export parity, and target-engine morphology check.
   - Report paired bootstrap 95% CI across every eval slice (no promotion on `n < 30` or CI crossing zero).

## Required Handback Format
Return a concise report containing these exact sections:
1. **Situation Tags & Retrieved IDs:** emitted tags + `rlc.py` node IDs consulted.
2. **Escalation (`E0-E2`) Verdict:** why this method tier was selected (with base failure breakdown).
3. **Preflight (`P0-P2`) Receipts:** exact exit codes for `verify_pipeline.py`, `guard_receipt.json`, `P1` GO metrics, and `P2` overfit margin.
4. **Run Telemetry & `LOOK` Audit:** 4 telemetry groups summary + key findings from decoded rollouts.
5. **Merge & Held-Out Results:** `proj_kept`, `cos_delta`, validity gate, per-slice `n`, `K`, score, delta, and 95% CI.
6. **Invariants Added & Open Blockers:** new regression checks added + any human stop gates awaiting approval.
```
