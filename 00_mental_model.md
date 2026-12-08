---
doc_id: mental-model
tier: T1:UNIV
arch: [ALL]
obj: [ALL]
stage: [PREFLIGHT, DATA, TRAIN, MERGE, SERVE, EVAL, DEBUG]
last_verified: 2026-12-07
---

# RL Cookbook v2 — Mental Model: Five Unifying Laws & Scope Legend

Post-training failures look unrelated across SFT, distillation, DPO, RLVR, and quantization until you strip away model names and trace the underlying physics. Every universal rule in `core/` and architecture diff in `architectures/` descends from **five unifying laws (`Law 1`–`Law 5`)** governed by a strict **4-axis scope contract**.

**Namespace Legend (Zero Collisions):**
- **`Law 1`–`Law 5`:** The five unifying post-training laws below (`00_mental_model.md`).
- **`Scope Tier T1`–`T4`:** Epistemic durability tiers (`T1:UNIV`, `T2:ARCH`, `T3:RUN`, `T4:ENV`).
- **`DB Layer L0`–`L3`:** Knowledge-base retrieval layers in `scripts/rlc.py --layer` (`L0` raw case studies/ops, `L1` machine-readable SSOT YAML/JSONL, `L2` playbooks/core chapters, `L3` core mental model and root skills).
- **`Debug Layer L0`–`L6`:** Upstream-to-downstream recursive debugging layers in `playbooks/triage/00_master_triage_loop.md` (with playbooks `T1`–`T7`).

---

## 1. The Five Unifying Laws (`Law 1`–`Law 5`)

### Law 1 — Gradient-Mass & Credit Conservation
Every parameter update is governed by **active token mass, mask coordinates, and advantage sign** — never by row counts, unnormalized sums, or microbatch averages.
- Averaging microbatch means across gradient accumulation overweights short rows up to 50x (`RLC-010`).
- Mixing long domain completions with short replay rows by row count starves replay token mass (`RLC-011`).
- Unshifted DPO masks leak prompts or punish trailing EOS; uniform `1/N` pooling dilutes localized 1–5 token style tells (`RLC-021`, `RLC-023`).
- Summing variable-length RL losses shocks trust regions, whereas damping truncated rollouts (`1/|o_i|` or cutoff multipliers) teaches policies to stall at `max_tokens` (`RLC-030`, `RLC-031`).
- In group-relative RL, partial sloppy credit `r_slop > 1/(G-1)` or compile-stub credit `c >= p/(1-q)` mathematically reinforces reward hacking (`RLC-032`, `RLC-033`).

### Law 2 — Signal-to-Grid Survival
An update survives training, merging, and quantization **only when element-wise `|Delta_ij|` clears the target numeric grid** (BF16 ULP, FP8, `Q8_0`, `NVFP4`) or uses unbiased stochastic rounding / smooth-BF16 dithering.
- Standard BF16 round-to-nearest (`RTN`) has a per-element half-ULP dead zone (0.20–0.39% of `|W_ij|`), silently erasing 51–84% of small LoRA deltas unless merged with unbiased stochastic rounding (`RLC-042`).
- On-grid re-quantization snaps sub-step deltas back onto base codes across both routed MoE experts and attention-only adapters (`RLC-041`).
- Under BF16 `log_softmax`, `Adam(eps=1e-8)` amplifies `~1e-7` rounding dust across 200k vocabulary rows unless paired with `Adam(eps=1e-4)` and exact `log Z` cancellation (`RLC-024`).
- Always measure amplitude retention (`proj_kept`) separately from directional purity (`cos_delta`) strictly over adapted tensors (`RLC-040`).

### Law 3 — KL-Bounded Plasticity (RL's Razor)
Catastrophic forgetting, capability regression, and long-form repetition attractors track **KL divergence from the base policy on the target distribution** (arXiv:2509.04259, arXiv:2510.18874).
- Off-policy teacher CE forces low-probability tokens via an implicit `1/p_t` probability-space weight, overwriting native self-verification circuits; on-policy `OPD`/`SDFT` or `DFT` stay mode-seeking (`RLC-013`).
- Self-replay with near-zero base CE contributes negligible loss mass and fails to anchor weights; replace it with explicit forward `ref_kl` or active RL KL (`kl/adv` in 10–30%) (`RLC-012`, `RLC-038`).
- Post-hoc `WiSE-FT` scaling (`merge_scale` in 0.25–1.0) trades shift against forgetting because KL scales quadratically as `alpha^2` (`RLC-045`).

### Law 4 — Deployment-Matched Powered Evaluation
Evaluate at **production lengths, temperatures, and quantizations** with validity gates first and enough tasks (`n`, `K`) to clear Minimum Detectable Effect (`MDE`).
- Short prompts and high sampling temperature hide low-entropy repetition loops that erupt at 4096 tokens and `T=0.50–0.80` (`RLC-006`, `RLC-025`).
- Invalid or empty outputs can score 100% on naive detectors and proxy metrics; enforce `stop_reason == "stop"`, frozen `grader_sha`, zero 13-gram overlap, and per-slice reporting (`RLC-007`).
- Screening prompts with 4 draws mislabels a `p=0.8` task as saturated 41% of the time; use 8-sample `s/8` screening and `n >= 120–150` held-out tasks for modest RL lifts (`RLC-003`, `RLC-004`).

### Law 5 — Cheap-First Escalation & Closed-Loop Gates
Never pay weight-training or full-scale GPU costs before clearing cheaper gates in strict order:
- **Escalation Ladder (`E0 -> E1 -> E2`):** `E0` runtime retries & typed tools (zero weight edits) -> `E1` SFT / `DFT` / `OPD` / `SDFT` or `LN-DPO` / `FTPO` -> `E2` single-scope RLVR / multi-turn RL (`RLC-001`, `RLC-002`).
- **Preflight Sequence (`P0 -> P1 -> P2`):** `P0` ($0 CPU mock E2E + `scripts/verify_pipeline.py` + isolated bundle import) -> `P1` (2-step live trace + machine-checkable GO) -> `P2` (15-step single-batch overfit separating pipeline bugs from data SNR) (`RLC-050`..`RLC-052`).
- **Closed-Loop Guardrails:** Assert scoped kill predicates *before* writing checkpoints or `resume.json`, and pair every abort with a deterministic triage loop in `playbooks/triage/` (`RLC-053`, `RLC-054`).

---

## 2. Closed 4-Axis Scope & Epistemic Legend

Flat certainty badges are retired. Every rule, hyperparameter default, and kill predicate carries **four orthogonal closed-enum axes**:

| Axis | Allowed Enum Values | Governing Rule |
|---|---|---|
| **1. `tier`** | `T1:UNIV` · `T2:ARCH` · `T3:RUN` · `T4:ENV` | `T1` = universal law (`core/`); `T2` = architecture diff (`architectures/`); `T3` = non-normative run dossier (`case_studies/`); `T4` = expiring env errata (`ops/`, requires `versions` + `reverify_by`). |
| **2. `arch`** | `ALL` · `DENSE` · `MOE_SHARED` · `MOE_NOSHARED` · `DELTANET` · `LOOPED` | Exact architectural applicability. Never tag an architecture-specific constraint as `ALL`. |
| **3. `obj` x `stage`** | `ALL\|SFT\|DISTILL\|DPO\|FTPO\|RLVR\|MULTITURN\|MERGE\|SERVE\|EVAL\|OPS` x `ALL\|PREFLIGHT\|DATA\|TRAIN\|MERGE\|SERVE\|EVAL\|DEBUG` | Prevents cross-objective collisions (e.g., SFT LR vs. RLVR LR; efficiency runs vs. reasoning-collapse aborts). |
| **4. `basis` -> `confidence`** | `DERIVED` · `MEASURED` · `CITED` · `PILOT` · `CONFOUNDED` · `RETRACTED` -> `HARD_ASSERT\|HIGH\|HEURISTIC\|MEDIUM\|DIRECTIONAL\|LOW` | `HARD_ASSERT`/`HIGH` requires unconfounded `DERIVED`/`MEASURED` (`n >= MDE`). `PILOT`, `CONFOUNDED`, and `T3:RUN` are mechanically capped at `DIRECTIONAL`/`LOW`. `RETRACTED` is blocked from live citation. |

---

## 3. Navigation Map (DB Layers `L2` / `L1` / `L0`)

| Need | Where to Go |
|---|---|
| Universal laws & math (`T1:UNIV`) | `core/01_modality_gate_and_eval.md` through `core/06_preflight_and_kill_gates.md` |
| Architecture diffs only (`T2:ARCH`) | `architectures/{dense,moe_shared_expert,moe_no_shared_expert,hybrid_linear_attn,looped_core}.md` |
| Machine-readable single source of truth (`L1`) | `reference/{rules.yaml,hyperparams.yaml,kill_rules.yaml,facts.jsonl,bugs.jsonl,glossary.md,bibliography.md}` |
| Dated empirical evidence & figures (`L0`, non-normative) | `case_studies/*.md` and `ops/*.md` (drill down via `python3 scripts/rlc.py trace <ID>`) |
| Automated preflight, run inspection & linting | `scripts/verify_pipeline.py`, `scripts/inspect_run.py`, `scripts/rl_runtime_guard.py`, `scripts/rlc.py` |
