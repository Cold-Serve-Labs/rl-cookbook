---
name: rl-cookbook
description: "Plan, preflight-audit, monitor, recursively debug, and safely merge/quantize LLM post-training runs (SFT, distillation, DPO, FTPO, RLVR, multi-turn RL) using a local SQLite FTS5 L0-L3 memory DB and fail-closed G1-G9 runtime guards."
license: Apache-2.0
doc_id: root-skill
tier: T1:UNIV
arch: [ALL]
obj: [ALL]
stage: [PREFLIGHT, DATA, TRAIN, MERGE, SERVE, EVAL, DEBUG]
last_verified: 2026-12-07
---

# RL Cookbook — Root Agent Skill

You are operating the Cold-Serve Labs RL Cookbook v2 executable skill kit. Never rely on unverified memory for post-training defaults: query the local SQLite FTS5 L0-L3 memory database, run deterministic invariants before compute, and debug recursively from Layer 0 upward.

## Use When
- Choosing between runtime retries / typed tools (`E0`), SFT / DFT / OPD / SDFT / DPO / FTPO (`E1`), and RLVR / multi-turn RL (`E2`).
- Auditing a training pipeline, data mask, reward function, or 2-step smoke trace before spending GPU compute (`P0-P2`).
- Diagnosing a live or failed post-training run (flat loss/reward, KL spike, NaN, reasoning collapse, loops/cutoffs, reward hacking, eval drop).
- Merging LoRA adapters into BF16 / FP8 or shipping quantized GGUF weights without quantization washout.

## Do NOT Use When
- The task is pure inference-engine kernel tuning or serving throughput hill-climbing without weight adaptation (except post-merge GGUF shipping checks).
- The task is pretraining from random initialization or non-LLM classical ML (tabular GBDTs, CNN vision-only classifiers).
- Base accuracy is already high with near-perfect `pass@8` and failures are 1-line compiler/syntax errors: solve it at `E0` runtime first and stop.

## Step 0 — Build/Query L0-L3 Memory DB & Fill Situation Card

Before changing any hyperparameter, code path, or training recipe, run Step 0:

```bash
# 1. Compile the deterministic local SQLite FTS5 DB (build/rlc.db) without mutating tracked queries/
python3 scripts/rlc.py build

# 2. Verify all step-0 math invariants and G1-G9 runtime bug guards work locally
python3 scripts/verify_pipeline.py --self-test
python3 scripts/rl_runtime_guard.py --verify-ledger
```

Next, fill out `playbooks/situation_card.md` to emit your exact condition tags (`#dense|#moe_shared|#moe_noshared|#deltanet|#looped`, `#sft|#distill|#dpo|#ftpo|#rlvr|#multiturn`, `#gguf|#bf16|#runtime_lora`). Any unknown field on the card becomes your first measurement.

Retrieve only scoped active rules within a strict context budget (never load the whole repo):

```bash
# Bounded BM25 + exact SQL scope search (active-only by default; excludes retracted/superseded)
python3 scripts/rlc.py search "<topic>" --arch <ARCH> --obj <OBJ> --layer L1,L2 --max-bytes 4000

# Fetch one atomic rule/fact/kill card with wrong_if falsifier and edges
python3 scripts/rlc.py get <NODE_ID>

# Walk provenance edges down to L0 case_studies/ or ops/ source files + hashes
python3 scripts/rlc.py trace <NODE_ID>

# Retrieve dual-format L2 triage state machine + scoped kill rules + related bugs
python3 scripts/rlc.py triage --symptom <SYMPTOM> --arch <ARCH> --obj <OBJ>
```

## The Closed Execution Loop

```text
  [1. Situation Card] ---> [2. Escalation E0-E2] ---> [3. Preflight P0-P2]
       (emit tags)           (runtime/tool first)      (verify_pipeline + G1-G9)
                                                              |
                                                              v
  [6. Merge & Held-Out] <--- [5. Recursive Triage] <--- [4. Train & Inspect]
    (proj_kept + CI95)        (L0->L6 + 3-strike)        (inspect_run + LOOK)
```

1. **Situation Card (`playbooks/situation_card.md`):** Lock architecture class, objective, verifier/eval `n`, target precision, and compute cap. Load `00_mental_model.md` (L3) plus at most 1-2 scoped L2 files.
2. **Escalation Gate `E0-E2` (`playbooks/method_selector.md`):** Inspect raw base failures first. Stop at `E0` (compile retry, typed tool, or zero-training `DRY-C` / reasoning budget) whenever runtime solves the task. Escalate to `E1` (SFT/DFT/OPD/SDFT or DPO/FTPO) before `E2` (RLVR / multi-turn RL).
3. **Preflight Gate `P0-P2` (`skills/rl-preflight/SKILL.md`):**
   - `P0`: Zero-cost CPU mock + `scripts/verify_pipeline.py` math/mask invariants + `scripts/rl_runtime_guard.py` G1-G9 guards.
   - `P1`: Real 2-step live trace meeting the machine-checkable `GO` predicate (no deadlocking on prose).
   - `P2`: Mandatory 15-step single-batch overfit to separate pipeline bugs from data SNR limits.
4. **Train, Monitor 4 Groups & `LOOK` (`scripts/inspect_run.py`):**
   ```bash
   python3 scripts/inspect_run.py --run-dir <run_dir> --arch <ARCH> --obj <OBJ> -k 10
   ```
   Monitor Outcome, Behavior, Optimizer, and Train-Infer Consistency separately; inspect decoded rollouts (`LOOK`) early (Step 10-20) rather than waiting for run end.
5. **Recursive Triage on Any Anomaly (`skills/rl-debug/SKILL.md`):** On any kill-rule trigger or stall, halt cleanly before writing corrupt resume state, check Layer 0 (telemetry/serving/eval artifacts) first, run `rlc.py triage`, apply one-variable fixes with explicit `PREDICT` / `wrong_if`, re-verify with a planted-error check, and obey the 3-strike circuit breaker.
6. **Merge, Quantize & Powered Held-Out Gate (`skills/rl-merge-quant/SKILL.md`):** Gate every weight export on `proj_kept in [0.90, 1.10]` (`proj_kept / alpha in [0.90, 1.10]` for WiSE-FT), export parity, `WiSE-FT` scale sweep when needed, target-engine morphology check, and paired bootstrap 95% CI clearing suite MDE.

## Non-Negotiable Ground Rules
- **Check Layer 0 first:** Rule out `lp_gap` prompt-zero poisoning, `skip_special_tokens=True` tag stripping, broken output validity gates, and grader drift before editing trainer math.
- **Respect orthogonal scope (`tier`, `arch`, `obj/stage`, `basis`):** Never transfer a `MOE_SHARED`, `DELTANET`, `LOOPED`, or `T3:RUN` recipe onto another architecture without checking `wrong_if`.
- **Enforce MDE honesty:** Never call a shift on `n < 30` or a 95% CI crossing zero a win; separate checkpoint-selection splits from final-report splits.
- **One variable per probe:** Record `PREDICT` and `wrong_if` before each change; multi-variable patches are `CONFOUNDED` and cannot establish root cause.
- **3-strike circuit breaker:** Three consecutive runs without movement above noise (or prediction error above 2x) stops hyperparameter sweeping immediately and forces `LOOK` + reference-impl diff.
- **Human stop gate:** Modifying the evaluation oracle, reward definition, exactness contract, or launching paid full-scale compute requires explicit human sign-off.
- **Invariant ratchet:** Every newly diagnosed bug must add a guard (`register_guard` / `reference/bugs.jsonl`) or `facts.jsonl` entry so it fails at `P0` forever.
- **Keep eval harnesses immutable:** Never weaken a verifier, scorer, or kill assert to make a failing run turn green.

## Progressive Disclosure Router (Open Only What You Need)

| Need | Exact Target to Open | Layer |
|---|---|---|
| Preflight `E0-E2` + `P0-P2` + G1-G9 audit | `skills/rl-preflight/SKILL.md` | L2 Skill |
| Recursive debugging & symptom triage | `skills/rl-debug/SKILL.md` | L2 Skill |
| LoRA merge, BF16 SR, GGUF re-quant gate | `skills/rl-merge-quant/SKILL.md` | L2 Skill |
| Fill-in agent task prompt (any harness) | `PROMPT.md` | Entry |
| 5 unifying laws & epistemic scope legend | `00_mental_model.md` | L3 Core |
| Situation checklist & grepable tags | `playbooks/situation_card.md` | L2 Workflow |
| Escalation `E0-E2` method flowchart | `playbooks/method_selector.md` | L2 Workflow |
| Shipping precision & GGUF merge tree | `playbooks/deploy_and_merge_tree.md` | L2 Workflow |
| Master debug loop & 10-bug catalog | `playbooks/triage/00_master_triage_loop.md` | L2 Triage |
| Symptom loops `T1..T7` | `playbooks/triage/T1_flat_loss_reward.md` .. `T7_eval_drop.md` | L2 Triage |
| Universal post-training chapters | `core/01_modality_gate_and_eval.md` .. `core/06_preflight_and_kill_gates.md` | L2 Tier 1 |
| Architecture-specific diffs | `architectures/{dense,moe_shared_expert,moe_no_shared_expert,hybrid_linear_attn,looped_core}.md` | L2 Tier 2 |
| Atomic rules, knobs, kills, facts, bugs | `reference/{rules,hyperparams,kill_rules}.yaml`, `reference/{facts,bugs}.jsonl` | L1 Ref |
| Non-normative run dossiers & ops errata | `case_studies/*.md`, `ops/{cloud_and_shell_hygiene,framework_errata}.md` | L0 Evidence |
| Auto-generated symptom/arch/obj indices | `queries/{by-symptom,by-architecture,by-objective}.md` | L1 Index |
| Executable CLI, invariants, guards, inspect | `scripts/{rlc,verify_pipeline,rl_runtime_guard,inspect_run}.py` | Tools |
