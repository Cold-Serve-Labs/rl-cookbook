---
topic: RL Cookbook Writing Rules, Scope Spec, and v2 Architecture Contract
status: active
updated: 2026-12-07
license: CC-BY-4.0 / Apache-2.0
---

# RL Cookbook — Writing Rules, Scope Contract & v2 Architecture

This document defines the mandatory **objective**, **scope boundaries**, **repository architecture**, **chapter contract**, **recursive debugging standard**, and **CI-enforceable writing rules** for `Cold-Serve-Labs/rl-cookbook` (v2+).

No v2 chapter, skill, or script ships until it passes every rule below via `python3 scripts/rlc.py lint --strict` and `pytest tests/`.

---

## 1. Objective, Dual Audience & Non-Goals

### Objective
Build **one organized repository** that serves two audiences cleanly without compromising either:
1. **For humans (Textbook Layer):** A first-principles, Diataxis-clean post-training handbook that teaches *why* SFT, distillation, DPO, RLVR, and quantization/merging work or fail, backed by properly powered empirical case studies.
2. **For coding agents (Executable Skill & Tool Layer):** A drop-in `SKILL.md` + `PROMPT.md` + zero-dependency CLI/checker kit where **pointing an agent at the repo drives preflight gates, bug detection, and recursive debugging automatically**.

### Explicit Non-Goals
- **Not a lab diary:** Chronological run logs, project codenames (`Flumah`, `Mimic`, `Kessan`, `Swift`), VRAM notes, and corpus-cleaning stories never appear inside universal principles.
- **Not a pile of un-scoped magic numbers:** Every number carries its exact applicability boundary, provenance, sample size, and falsifier.
- **Not a single-SDK manual:** Framework- or vendor-specific fields (`TRL`, `verl`, `Tinker`, `vLLM`, `llama.cpp`) live in version-pinned `ops/` errata or `case_studies/`, never inside universal laws.

---

## 2. Repository Architecture (2 Layers x 4-Tier Quarantine)

Synthesized from established agent-skill and technical-handbook patterns (`sybil-solutions/inference-optimisation-skill`, `alesha-pro/inference-optimization-playbook`, `thinking-machines-lab/tinker-cookbook`, `NVIDIA-NeMo/labs-molt`, `mit-han-lab/KernelWiki`, `amd/skills`, structured fact ledgers, Diataxis, JAX Scaling Book, Ultra-Scale Playbook, OSTEP, and Google SRE Ch. 12):

```text
rl-cookbook/
├── README.md                          # <= 120 lines router ONLY (phase / symptom / arch / quickstart in 1-2 hops)
├── SKILL.md                           # <= 300 lines: drop-in agent entry point (Use when / Do NOT use when / Loop / Router)
├── PROMPT.md                          # Harness-agnostic fill-in task prompt (paste into any coding agent)
├── WRITING_RULES.md                   # Canonical governance spec (enforced by scripts/rlc.py lint)
│
├── skills/                            # Focused atomic sub-skills (progressive disclosure, <= 300 lines each)
│   ├── rl-preflight/SKILL.md          # Situation card -> Modality gate -> Preflight P0-P2 -> launch check
│   ├── rl-debug/SKILL.md              # Symptom -> Dual-format recursive triage loop -> re-verify
│   ├── rl-merge-quant/SKILL.md        # Arch x Precision x GGUF/VRAM merge gate & stochastic rounding
│   └── evals/evals.json               # >= 3 positive + >= 2 negative routing trigger tests per skill
│
├── 00_mental_model.md                 # The 5 unifying laws (Law 1-Law 5) + closed scope legend (1 page per law)
│
├── core/                              # TIER 1 (T1:UNIV): Universal post-training laws ONLY (ZERO model names/run logs)
│   ├── 01_modality_gate_and_eval.md   # Error taxonomy, Escalation E0-E2, MDE, s/8 screening, powered eval hygiene
│   ├── 02_sft_and_distillation.md     # CE/DFT/OPD/SDFT, 34-bin sparse KL, token-mass & replay accounting, ref_kl
│   ├── 03_preference_and_dpo.md       # LN-DPO, context-distilled pairs, prompt-anchored & span masking, FTPO/Adam eps
│   ├── 04_rlvr_and_multiturn.md       # GRPO/Dr.GRPO/DAPO/GSPO/CISPO, reward-EV bounds, length policy, multi-turn credit
│   ├── 05_merging_and_precision.md    # proj_kept vs cos_Delta, BF16 RTN vs SR, WiSE-FT, smooth re-quant
│   └── 06_preflight_and_kill_gates.md # Merged Preflight P0-P2, scoped kill predicates, post-launch closed loop
│
├── architectures/                     # TIER 2 (T2:ARCH): Diffs ONLY against core/
│   ├── dense.md
│   ├── moe_shared_expert.md           # full_attn + linear_attn + shared_expert; router freeze
│   ├── moe_no_shared_expert.md        # attn-only vs attn+MLP tradeoffs; quantization budget rules
│   ├── hybrid_linear_attn.md          # DeltaNet / Mamba-2 packing bleed, 1D decay freeze, differential LR
│   └── looped_core.md                 # Multi-pass weight-sharing energy compounding & coda-only edits
│
├── playbooks/                         # Workflows, decision trees & recursive debugging
│   ├── situation_card.md              # Emits grepable condition tags (#moe #deltanet #grpo #lora #gguf)
│   ├── method_selector.md             # Master flowchart (runtime/tool -> SFT/DFT/OPD/SDFT -> DPO/FTPO -> RLVR)
│   ├── deploy_and_merge_tree.md       # Arch x Precision x VRAM/GGUF shipping flowchart
│   └── triage/                        # Dual-format recursive debugging loops + Kill-Rule Recovery Matrix
│       ├── 00_master_triage_loop.md   # 7-layer ordered debug loop + fault-injection metric signature catalog
│       ├── T1_flat_loss_reward.md
│       ├── T2_kl_spike.md
│       ├── T3_reasoning_collapse.md
│       ├── T4_loops_and_cutoffs.md    # Rooted at 4-way failed cutoff triage
│       ├── T5_quant_washout.md
│       ├── T6_reward_hack.md
│       └── T7_eval_drop.md
│
├── case_studies/                      # TIER 3 (T3:RUN): Non-normative dated project dossiers (linked, NEVER inlined)
│   ├── flumah_rlvr.md
│   ├── mimic_style_dpo.md
│   ├── kessan_domain_sft.md
│   ├── qwen4_multilingual_kl.md
│   ├── swift_efficiency_dpo.md
│   └── hf_28repo_weight_diff_audit.md
│
├── ops/                               # TIER 4 (T4:ENV): Dated, version-pinned tool/cloud/framework errata + reverify_by
│   ├── cloud_and_shell_hygiene.md
│   └── framework_errata.md
│
├── reference/                         # Single source of truth for structured data (never duplicated in prose)
│   ├── facts.jsonl                    # Measured/derived/cited/retracted fact ledger
│   ├── bugs.jsonl                     # 76-bug runtime ledger (54 guarded / 22 manual-audit & external) verified by scripts/rl_runtime_guard.py
│   ├── rules.yaml                     # Canonical atomic rule cards (ID, scope, preconditions, falsifier, check)
│   ├── hyperparams.yaml               # Scoped knob defaults with provenance, n, K, CI
│   ├── kill_rules.yaml                # Executable abort predicates linked directly to playbooks/triage/
│   ├── glossary.md                    # Closed glossary (every model, benchmark, metric formula + denominator)
│   └── bibliography.md                # arXiv ID | title | authors | date | verified | supported rule IDs
│
├── queries/                           # Auto-generated compact indices (built by scripts/rlc.py build --write-queries)
│   ├── by-symptom.md
│   ├── by-architecture.md
│   └── by-objective.md
│
├── scripts/                           # Zero-dependency stdlib Python tools ("point an agent here and it works")
│   ├── rlc.py                         # CLI + stdlib SQLite FTS5 L0-L3 DB: build / search / get / trace / triage / lint
│   ├── rl_runtime_guard.py            # Fail-closed G1-G9 runtime bug guards + GuardSession + --verify-ledger
│   ├── verify_pipeline.py             # Executable step-0 math & masking invariants + G1-G9 integration + --self-test
│   ├── inspect_run.py                 # Reads metrics.jsonl + samples decoded rollouts (LOOK) + 4 metric groups
│   └── schemas/                       # step_trace.schema.json, kill_rules.schema.json, eval_report.schema.json
│
├── tests/                             # Real pytest suite exercising scripts/ invariants, runtime guards, schemas, and lint rules
└── assets/                            # Figures (Cryo-Monograph PNGs/SVGs)
```

### Diataxis Quarantine Rule
Never mix two Diataxis modes in the same file:
- **Explanation (why):** `00_mental_model.md`, mental-model sections of `core/` and `architectures/`.
- **How-To (do this now):** `SKILL.md`, `skills/`, `playbooks/`, `playbooks/triage/`.
- **Reference (lookup only):** `reference/*.{yaml,jsonl,md}`, `queries/*.md`, `ops/*.md`.
- **Empirical Evidence / History (non-normative):** `case_studies/*.md`, `facts.jsonl`.

### 2.1 Persistent-Memory Database Layer (L3 -> L0 Semantic Pyramid + Local SQLite FTS5)
For a coding agent, a textbook is **persistent external memory** loaded into a cold session with a finite context window. Markdown + YAML + JSONL remain the **authoritative human-readable source of truth in Git**, while `scripts/rlc.py build` compiles them in under 1 second (zero external dependencies, Python stdlib `sqlite3` FTS5) into a local, deterministic, rebuildable memory database (`build/rlc.db`):

| Memory Layer | What Lives Here in `rl-cookbook` | Context Budget / Loading Rule |
|---|---|---|
| **L3 — Core / Mental Model** | `SKILL.md` + `00_mental_model.md` (5 unifying laws, scope legend, router) | Cold-start always-load (2-3 KB / ~600 tokens). Zero run logs. |
| **L2 — Scenario Packets** | `core/*.md`, `architectures/*.md`, `playbooks/triage/*.md` | On-demand by active `(arch, obj, symptom)` from `situation_card.md` (1-2 files max). |
| **L1 — Atomic Facts, Rules & Predicates** | `reference/{facts.jsonl, bugs.jsonl, rules.yaml, hyperparams.yaml, kill_rules.yaml}` | Queried via SQLite FTS5 + exact SQL scope filters, hard `--max-bytes` cap, active-only default. |
| **L0 — Raw Evidence & Case Studies** | `case_studies/*.md`, `ops/*.md`, raw tables/logs (immutable source hash) | Drill-down ONLY via `rlc.py trace <ID>` when verifying provenance. Never auto-injected into L2/L3. |

**SQLite Schema (`build/rlc.db`, stdlib `sqlite3` + FTS5):**
- `meta(key, value)` — stores deterministic `generation_hash`, `built_at`, `schema_version`
- `nodes(node_id, layer, tier, arch, obj, stage, basis, confidence, status, wrong_if, source_path, source_line, source_hash, title, metadata_json, text)`
- `edges(src_id, rel, dst_id)` where `rel IN ('derived_from','supports','supersedes','contradicts','triggers_triage','verified_by')`
- `fts_nodes` (FTS5 BM25 virtual table over `node_id`, `title`, `text`, `wrong_if`)

**Agent Retrieval Contract (`scripts/rlc.py`, bounded & deterministic):**
- `rlc.py build [--write-queries]` — deterministic, idempotent rebuild of `build/rlc.db` from Git source files + `generation_hash` check (pass `--write-queries` to regenerate `queries/by-*.md`).
- `rlc.py search "<query>" --arch ... --obj ... --layer L1,L2 --max-bytes 4000` — BM25 + exact SQL scope filter, excludes `retracted`/`superseded` by default.
- `rlc.py get <ID>` — exact atomic L1 rule/fact card with `wrong_if`, `source_path:line`, `source_hash`, and edges.
- `rlc.py trace <ID>` — walks `edges` down to exact L0 `case_studies/` or `ops/` source path and `source_hash` (`--history` includes retracted/superseded ancestors).
- `rlc.py triage --symptom <S> --arch <A> --obj <O>` — returns the exact dual-format L2 debugging state machine + linked L1 kill rules.
- `rlc.py lint [--strict]` — enforces all 16 writing rules (`R01-R16`) + zero dangling edges + zero contradictory active L1 nodes.

---

## 3. Mandatory Chapter Anatomy (`core/` and `architectures/`)

Every chapter in `core/` and `architectures/` MUST use this exact 8-part skeleton (YAML frontmatter + 7 sections). Chapters may not invent ad-hoc shapes or skip required sections.

```markdown
---
doc_id: core-02-sft-distill
tier: T1:UNIV                    # T1:UNIV | T2:ARCH
arch: [ALL]                      # ALL | DENSE | MOE_SHARED | MOE_NOSHARED | DELTANET | LOOPED
obj: [SFT, DISTILL]
stage: [DATA, TRAIN]
preconditions: ["Base model weights accessible", "Eval suite frozen before Step 0"]
last_verified: 2026-12-07
---

## 1. Crux & Routing (<= 10 lines)
- **Crux:** One-sentence engineering question this chapter answers.
- **Read when:** Exact conditions where this chapter governs your run.
- **Skip when:** Exact conditions where you should jump to another chapter instead.
- **Rule IDs:** `RLC-020` .. `RLC-027`

## 2. Mental Model & Invariants
- Mechanism, governing math, and exact metric formulas (with explicit denominators).
- ZERO model names, ZERO project codenames, ZERO single-run step counts.
- Use the word "Proof" ONLY for analytical derivations; label empirical tables "Measured Evidence".

## 3. Decision Flowchart / Table
- Branch on measurable preconditions BEFORE giving any default knob.

## 4. What to Do (Atomic Rule Cards)
- One card per rule (<= 120 words), synced 1:1 with `reference/rules.yaml`:
  - **ID & Scope:** `RLC-021` · `[T1:UNIV | ALL | SFT | TRAIN | DERIVED | HIGH]`
  - **Action:** Direct imperative (one claim).
  - **Applies when:** Explicit preconditions.
  - **Falsifier / Override (`wrong_if`):** Exact measurement that overrides this rule.
  - **Check:** Exact runnable command or assertion in `scripts/verify_pipeline.py`.
  - **Evidence:** Fact IDs (`FACT-XXX`) and link to `case_studies/`.

## 5. What NOT to Do (Anti-Patterns & Dead Ends)
- Explicit prohibitions with the failure mode they cause (each tagged with `tier` + `basis`).
- Sub-table **"What Did NOT Work (revisit when...)"** preserving negative results without polluting live rules.

## 6. What to Check (Executable Gates & Exit Criteria)
- Exact commands (`scripts/verify_pipeline.py`, `scripts/inspect_run.py`) and binary pass/fail exit gates.
- Every gate MUST have a machine-checkable `GO` predicate (no deadlocking on vague prose).

## 7. Common Traps & Symptom Hooks
- Table: `Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Loop Link`
- Every row links directly to an anchor in `playbooks/triage/T*.md`.
```

---

## 4. Orthogonal Scope & Epistemic Tagging Taxonomy

**Retire the flat `GROUNDED` badge completely.** Every normative rule, hyperparameter default, and kill predicate MUST carry **4 orthogonal axes**:

| Axis | Allowed Values (Closed Enum) | Meaning |
|---|---|---|
| **1. `tier`** | `T1:UNIV` · `T2:ARCH` · `T3:RUN` · `T4:ENV` | `T1` = universal law; `T2` = architecture diff; `T3` = specific run recipe; `T4` = env errata (`versions:` + `reverify_by:`). |
| **2. `arch`** | `ALL` · `DENSE` · `MOE_SHARED` · `MOE_NOSHARED` · `DELTANET` · `LOOPED` | Exact architectural applicability. Never label a `MOE_SHARED` or `LOOPED` rule `ALL`. |
| **3. `obj` x `stage`** | `SFT\|DISTILL\|DPO\|FTPO\|RLVR\|MULTITURN\|MERGE\|SERVE\|EVAL\|OPS` x `PREFLIGHT\|DATA\|TRAIN\|MERGE\|SERVE\|EVAL\|DEBUG` | Prevents cross-objective contradictions (e.g., SFT LR vs. RLVR LR, efficiency runs vs. reasoning-collapse kills). |
| **4. `basis` -> `confidence`** | `DERIVED` · `MEASURED` · `CITED` · `PILOT` · `CONFOUNDED` · `RETRACTED` | Mechanically caps confidence: `HARD_ASSERT`/`HIGH` only on unconfounded `DERIVED`/`MEASURED` (`n >= MDE`); `PILOT`/`CONFOUNDED`/`T3:RUN` capped at `DIRECTIONAL`/`LOW`; `RETRACTED` blocked from live citation. |

### `facts.jsonl` Required Schema (Every Row)
```json
{
  "id": "FACT-BF16-SR-01",
  "claim": "BF16 stochastic rounding retains 99.4-100.2% proj_kept vs 16-49% under RTN on small LoRA deltas",
  "tier": "T1:UNIV",
  "arch": ["ALL"],
  "obj": ["MERGE"],
  "basis": "MEASURED",
  "n": 40,
  "K": 1,
  "ci95": null,
  "confounded": false,
  "strength": "strong",
  "source": "case_studies/qwen4_multilingual_kl.md#bf16-merge",
  "date": "2026-12-06",
  "wrong_if": "Per-element |delta| exceeds 2x BF16 ULP across >95% of adapted weights, where RTN and SR converge",
  "supersedes": null
}
```

---

## 5. Workflow & Recursive Debugging Flowchart Standard

### 5.1 Non-Colliding Stage Names
Never overload the word "Stage":
- **Method Escalation Ladder:** `E0` (Prompt/Runtime/Tool) -> `E1` (SFT/DFT/OPD/SDFT or DPO/FTPO) -> `E2` (RLVR / Multi-turn RL).
- **Preflight Gate Sequence:** `P0` ($0 CPU Mock + Step-0 Invariants) -> `P1` (2-Step Live Trace + Machine-Checkable Sanity) -> `P2` (15-Step Single-Batch Overfit).

### 5.2 Mandatory Dual Format (Human + Agent)
Every workflow and every triage loop (`playbooks/triage/T1..T7`) MUST ship **both**:
1. **Compact Visual Mermaid `flowchart TD`** (at most 15 nodes, quoted labels with no raw HTML tags) for human spatial intuition.
2. **Deterministic Markdown State-Transition Table** directly beneath it so coding agents execute transitions without misreading graph edges:
   `State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate`

### 5.3 The 7 Laws of Recursive Debugging Loops
1. **Check Telemetry / Serving / Eval Artifacts FIRST (Layer 0):** Rule out false greens, `lp_gap` prompt-logprob poisoning, `skip_special_tokens=True` stripping `</think>`, broken output-validity gates, and grader/batch drift before touching trainer code.
2. **Strict Upstream-to-Downstream Cheap-First Order:**
   `L0 Artifact/Env -> L1 Step-0 Invariants (verify_pipeline.py) -> L2 Data/Decode/Reward (LOOK 10-20 decoded rollouts + base pass@k) -> L3 Train-Infer Consistency (4-control A/A & A/C side isolation) -> L4 Optimizer & Behavior (4-group log) -> L5 Architecture / Merge / Quant (proj_kept, layer energy) -> L6 Held-Out & Anti-Hacking Audit`.
3. **Predict + Falsifier Before Every Fix (`PREDICT` / `wrong_if`):** State what metric must move, by how much, and what disproves the hypothesis. Negative results are logged as pruned branches.
4. **One-Variable Discipline:** Change one layer/variable per probe run. Multi-variable fixes are tagged `CONFOUNDED` and cannot enter `core/` as causal proof.
5. **Mandatory Recursive Re-Verification Loop:** After every fix, re-run `verify_pipeline.py` (including a planted-error check to prove the test fires on a bug) plus minimal replay/smoke step, then loop back to the Master Triage entry node until all layers are green.
6. **Hard Circuit Breakers:**
   - **3-strike stall:** 3 consecutive fixes with no movement above noise (or prediction error > 2x) -> stop tuning hyperparameters; escalate to raw trajectory inspection (`LOOK`), reference-implementation diff, or fresh-eyes audit.
   - **Human Stop Gate:** Changing the evaluation oracle, reward definition, exactness contract, or launching paid full-scale compute requires explicit human sign-off.
7. **Invariant Ratchet:** Every newly diagnosed bug MUST add either a step-0 assertion to `scripts/verify_pipeline.py` or a `facts.jsonl` / `What Did NOT Work` entry so it is caught in under 5 seconds forever.

### 5.4 Master Recursive Debugging Loop (Canonical Reference Diagram)

```mermaid
flowchart TD
    S0["Symptom or Kill-Rule Abort"] --> L0{"L0: Telemetry, Serving, or Eval Artifact?"}
    L0 -->|"Yes"| F0["Fix instrumentation, serving, or eval parser"]
    F0 --> V0
    L0 -->|"No"| L1{"L1: Step-0 Invariants (verify_pipeline.py)"}
    L1 -->|"FAIL"| F1["Fix exact failing branch (one change)"]
    F1 --> V0{"Re-Run Failing Check + Planted-Error Check"}
    V0 -->|"FAIL"| CB{"Circuit Breaker (< 3 misses)?"}
    V0 -->|"PASS"| SR{"Symptom Resolved?"}
    SR -->|"Yes"| DONE["Log fact + regression invariant -> DONE"]
    SR -->|"No"| CB
    L1 -->|"PASS"| L2{"L2: LOOK 10-20 Rollouts & Base pass@k"}
    L2 -->|"Bug or zero variance"| F2["Fix renderer, verifier, or filter"]
    F2 --> V0
    L2 -->|"Base pass@k = 0%"| ESC_E1["STOP RL: Route to E1 (SFT/OPD)"]
    L2 -->|"Clean & varying"| L3{"L3: Train-Infer Consistency (lp_gap, A/A, A/C)"}
    L3 -->|"Drift or IS blowup"| F3["Isolate moving side -> bisect op"]
    F3 --> V0
    L3 -->|"Consistent"| L4{"L4: Optimizer, Arch & Merge Dynamics"}
    L4 -->|"Diverge / collapse / washout"| F4["PREDICT + wrong_if -> 1 scoped fix"]
    F4 --> V0
    CB -->|"Unresolved (< 3)"| L0
    CB -->|"3 misses"| ESC_H["CIRCUIT BREAKER: Stop sweeping -> LOOK + Ref Diff"]
    L4 -->|"Healthy"| L6{"L6: Held-Out Powered Eval + Audit"}
    L6 -->|"Train UP, Held-Out FLAT/DOWN"| ESC_R["HUMAN GATE: Reward hack -> harden verifier"]
    ESC_R --> V0
    L6 -->|"All Gates Green"| DONE
```

---

## 6. The 16 Enforceable Writing Rules (CI Gate via `scripts/rlc.py lint`)

Every PR / build MUST pass `python3 scripts/rlc.py lint --strict` and `pytest tests/` with exit code 0:

1. **`[R01]` Single Source of Truth + Contradiction Linter:** Every rule ID, hyperparameter default, and kill predicate is defined ONCE in `reference/{rules,hyperparams,kill_rules}.yaml` and `reference/facts.jsonl`. Prose cites by ID. CI fails on duplicate IDs or conflicting active defaults/bounds sharing overlapping `(arch, obj, stage, knob)`.
2. **`[R02]` No Untagged Normative Claims:** Every rule, hyperparameter default, and kill threshold carries all 4 closed-enum axes (`tier`, `arch`, `obj/stage`, `basis -> confidence`). Flat `GROUNDED` badge is banned across normative docs and YAML. `PILOT`, `CONFOUNDED`, and `T3:RUN` are mechanically capped at `DIRECTIONAL`/`LOW`.
3. **`[R03]` Strict Tier-1 Quarantine (`core/`):** Model/project handles (`Flumah`, `Mimic`, `Kessan`, `Qwen4-35B`, `Inkling`, `Swift`, `Hemmingway`, `Ergo-1.0`, `MiniMax-M4`, `Safasfly`, `caveling`, `nerkyor`), single-run step counts, VRAM logs, and corpus-cleaning stories are banned from `core/*.md` and live only in `case_studies/` and `reference/facts.jsonl`.
4. **`[R04]` Mandatory 8-Part Chapter Contract (`core/` & `architectures/`):** Every chapter MUST include valid YAML frontmatter plus `Crux & Routing`, `Mental Model & Invariants`, `Decision`, `What to Do`, `What NOT to Do` (including `What Did NOT Work`), `What to Check`, and `Common Traps & Symptom Hooks` (with at least one `playbooks/triage/` link).
5. **`[R05]` Precondition + Falsifier (`wrong_if`) + Executable Check Required:** Every rule in `reference/rules.yaml` states `applies_when`, `wrong_if`, and a runnable `check` referencing an existing script/function in `scripts/` (or `manual-audit` with an explicit `rubric`).
6. **`[R06]` Enforce MDE Honesty Mechanically:** Every empirical claim cites `n`, `K`, and provenance. Claims with `PILOT` or `n < 30` are banned from words `"win"`, `"record"`, `"proven"`, and `"verified"`. Ban 4+ decimal significant figures on `n = 1` rows.
7. **`[R07]` Provenance & Confounder Discipline:** Every `facts.jsonl` row requires valid `basis`, `n`, `K`, boolean `confounded`, `source`, and `wrong_if`. Rejects `confounded: true` with `strength: strong` or `confidence: HIGH`.
8. **`[R08]` Zero Phantom Code & Zero Undefined SDK Field Leaks:** Every referenced script/function/test exists in `scripts/` or `tests/`. Undefined SDK field names (`fb_loss:sum`, `fb_ppo_kl_div`, `incorporate_kl_penalty`, `train_unembed=True`, `save_weights_external`) are banned in `core/`.
9. **`[R09]` Every Kill Rule Pairs With a Triage Loop & Recovery Path:** Every `kill_rules.yaml` entry links to an existing `playbooks/triage/T*.md` file and includes a recovery action. Every `playbooks/triage/T*.md` includes BOTH a Mermaid `flowchart TD` (<= 15 nodes) AND a Markdown State-Transition Table (`State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate`). Colliding `Stage 0/1/2` / `Stage A/B/C` naming is banned (use `E0-E2` and `P0-P2`).
10. **`[R10]` Closed Glossary, Verified Bibliography & Expiring Ops Errata:** Metrics/terms resolve in `reference/glossary.md`; cited arXiv IDs resolve in `reference/bibliography.md` with `verified: true|false`; every `ops/*.md` file and `T4:ENV` entry carries `versions:` and `reverify_by: YYYY-MM-DD`.
11. **`[R11]` Agent-Ready Size & Formatting Bounds:** `README.md <= 120` lines; `SKILL.md <= 300` lines; `skills/*/SKILL.md <= 300` lines; `skills/evals/evals.json` has >= 3 positive and >= 2 negative cases per skill; bullet lines <= 600 chars; table cells <= 30 words; no backtick-wrapped bare prose numbers (keep code, flags, and identifiers in backticks).
12. **`[R12]` Retraction & Public-Hygiene Lock:** Debunked facts remain in `facts.jsonl` as retracted; CI fails if any live chapter or active rule cites a retracted fact ID, or if any file contains private local paths, credential shapes, internal TODO markers, or patterns supplied via optional `--private-denylist` / `RLC_PRIVATE_DENYLIST`.
13. **`[R13]` GFM-Clean Anchors Only:** Pandoc `{#id}` heading suffixes are banned; use `<a id="..."></a>` directly above standard GFM headings or rely on standard GFM heading slugs.
14. **`[R14]` Zero Broken Links & Anchors:** Every Markdown cross-file/same-file `#anchor` link and every `reference/facts.jsonl` `source` path `#anchor` must resolve to an existing file and heading/anchor.
15. **`[R15]` Escaped Pipes in Markdown Tables:** Literal `|` inside Markdown table cells (including inside inline backticks) must be escaped as `\|` so GFM parsers do not split columns.
16. **`[R16]` Transitive Confidence Cap:** No active rule, hyperparameter default, or kill rule may claim `HIGH` or `HARD_ASSERT` confidence if its supporting `facts.jsonl` evidence consists solely of `CONFOUNDED`, `PILOT`, or `T3:RUN` rows.

---

## 7. v1 -> v2 Migration Scope (Resolved Structural Defects)

Key technical invariants preserved in v2 (`core/`, `architectures/`, `playbooks/`, `scripts/`):
1. `proj_kept` vs. `cos_Delta` and BF16 RTN vs. Stochastic Rounding (`bf16_stochastic_round_merge`) -> `core/05_merging_and_precision.md`.
2. Preflight `P0-P2` (CPU mock + 2-step trace with machine-checkable GO + 15-step single-batch overfit) -> `core/06_preflight_and_kill_gates.md`.
3. 4-Way Failed Cutoff Triage + empirical `p50-p99` length policy -> `core/04_rlvr_and_multiturn.md` & `playbooks/triage/T4_loops_and_cutoffs.md`.
4. Modality Gate (`E0-E2`), MDE + `s/8` screening, pre-GPU teacher dominance gate, validity-first per-slice eval hygiene -> `core/01_modality_gate_and_eval.md`.
5. Token-mass accounting (GA length-invariance, row-ratio vs. token-mass replay, self-replay `ref_kl`) + `dft_loss` + sparse KL -> `core/02_sft_and_distillation.md`.
6. Prompt-anchored & span-weighted LN-DPO (`build_span_dpo_weights`) + `Adam(eps=1e-4)` BF16-dust derivation -> `core/03_preference_and_dpo.md`.
7. Reward-EV bounds (`r_slop <= 1/(G-1)`, `c < p/(1-q)`) + truncation grad-mass invariant -> `core/04_rlvr_and_multiturn.md` & `scripts/verify_pipeline.py`.
8. Pluggable static/runtime training-bug guard hook (`run_custom_guards`) wired directly into `scripts/verify_pipeline.py`.
