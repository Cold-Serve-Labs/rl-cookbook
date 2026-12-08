---
doc_id: arch-looped-core
tier: T2:ARCH
arch: [LOOPED]
obj: [SFT, DPO, RLVR]
stage: [PREFLIGHT, TRAIN, DEBUG]
preconditions: ["Model reuses a weight-tied core layer block across T >= 2 recurrent passes per token", "All core/ T1:UNIV laws loaded"]
last_verified: 2026-12-07
---

# Architecture Diff — Weight-Tied Looped-Core Transformers (`LOOPED`)

## 1. Crux & Routing
- **Crux:** Account for multi-pass perturbation compounding across weight-tied looped blocks (`T >= 2` passes per token) without relying on unverified magic energy caps.
- **Read when:** Post-training a looped transformer where a middle block executes multiple tied passes per token (e.g., `Inkling-2-Mini`: 24 physical layers with `L06–17` looped 3x = 48 effective passes).
- **Skip when:** Every transformer layer executes once per forward pass (`dense.md`, `moe_shared_expert.md`).
- **Rule IDs:** `RLC-068` (inherits `core/01`..`core/06`; pair with `moe_no_shared_expert.md` when routed MoE is also present)

---

## 2. Mental Model & Invariants (Diff Against `core/`)

In a weight-tied looped transformer, any perturbation `DeltaW` inside the looped core (`L_loop`) is applied `T` times per forward token pass (36/48 layer visits in a 3x-looped 24-layer model). Consequently, small spectral shifts in looped layers compound geometrically through the residual stream, amplifying both behavioral edits and low-entropy repetition attractors.

### Epistemic Clarity on Looped-Block Energy Observations (`CONFOUNDED` / `DIRECTIONAL`)
- **What was observed (`FACT-LOOPED-ENERGY-CONF`):** In two empirical runs on a 3x-looped model, heavy looped-block energy concentration co-occurred with severe verbatim loop spikes:
  1. Output-only terse compression SFT concentrated **54.3%** of squared adapter energy `||DeltaW||_F^2` inside the 3x-looped core (72.2% across pre-coda layers) and spiked `IFEval` truncations 26 -> 47 (39/47 verbatim loops) — **however, this run was confounded** with broken 1.57% zero-CE self-replay and a pre-`<think>` prompt prefix shift ([scientific-coding RLVR case study](../case_studies/flumah_rlvr.md#telegraphese-autopsy)).
  2. Prose attention-only `LN-DPO` concentrated **55–57%** of energy inside the looped core and spiked `4096t` 6-gram loops 4/32 -> 11/32 (`2000w` loops 1/8 -> 4/8).
- **Why there is NO universal `<= 55%` energy cap:** Setting a hard ceiling at 55% would be self-refuting against the 54.3% crash and unsupported without a single-variable ablation isolating looped-block energy share from replay mass and prompt drift.
- **Actionable engineering diff (`RLC-068`, `DIRECTIONAL`):**
  1. Log the fraction of squared delta energy `||DeltaW_loop||_F^2 / ||DeltaW_all||_F^2` inside looped layers at every checkpoint alongside 3-seed `4096t` loop stress (`T=0.80/0.50`).
  2. Freeze loop controllers (`controllers.*`, `attn_res`, `sconv`) — 0/9 audited community checkpoints touched them (`FACT-HF-28REPO-AUDIT`).
  3. For purely stylistic or output-formatting interventions, test restricting adaptation to **post-loop coda layers** (applied once per token) or applying a 0.5x differential LR multiplier to looped blocks.
  4. Avoid training terse output compression directly into shared looped attention weights of a general reasoning model without verified replay and OOD gates (`CONFOUNDED`).

---

## 3. Decision Flowchart / Table

| Task / Edit Type on `LOOPED` Model | Recommended Layer Scope | Monitoring Requirement |
|---|---|---|
| Pure surface formatting / output style | Prefer post-loop coda layers (1 pass/tok) or `lm_head` `FTPO` | Log looped-block energy share + 3-seed `4096t` loops at `T=0.80/0.50`. |
| Reasoning / domain knowledge / voice | Full attention + MLP (consult `moe_no_shared_expert.md` if also sparse MoE); test 0.5x looped-layer LR | Pair with explicit `ref_kl` (`RLC-012`) and early Step 10/20 OOD probes. |
| Loop controllers (`controllers.*`, `attn_res`, `sconv`) | **100% Frozen** | Assert `requires_grad == False` in `P0`. |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `RLC-068` · `[T2:ARCH | LOOPED | SFT,DPO,RLVR | TRAIN,DEBUG | CONFOUNDED | DIRECTIONAL]`
  - **Action:** Log the fraction of `||DeltaW||_F^2` inside looped blocks at every checkpoint, freeze loop controllers (`controllers.*`, `attn_res`, `sconv`), and for surface/style edits prefer post-loop coda layers or 0.5x dampened looped-layer LR rather than compressing shared looped attention.
  - **Applies when:** Post-training weight-tied looped-core transformer architectures.
  - **Falsifier / Override (`wrong_if`):** Controlled single-variable ablation shows uniform looped-layer updates produce zero `4096t` loop regression under verified `ref_kl`.
  - **Check:** `manual-audit` (rubric in `reference/rules.yaml`).
  - **Evidence:** `FACT-LOOPED-ENERGY-CONF` ([scientific-coding RLVR case study](../case_studies/flumah_rlvr.md#telegraphese-autopsy)).

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

- **Do not rely on an arbitrary `<= 55%` looped-energy threshold as a safety guarantee** (`T2:ARCH | CONFOUNDED`): Repetition collapse already occurred at 54.3% under confounded replay/prompt conditions; always test actual `4096t` `T=0.80/0.50` loop rates (`FACT-LOOPED-ENERGY-CONF`).
- **Avoid training terse output compression into shared looped attention weights** (`T2:ARCH | CONFOUNDED`): Co-occurred with severe `IFEval` (-6.1 pp), 3D visual coding, and physics OOD collapse (`FACT-LOOPED-ENERGY-CONF`; isolate to coda layers or verify OOD).
- **Avoid welding a `T=3` looped inference pass (`LoopCD`) onto a non-looped model to cure 4-bit loops** (`T2:ARCH | PILOT`): A pilot on a non-looped hybrid MoE yielded a null result (14/60 vs 14/60, 95% CI ~ +/- 17 pp, `p = 1.00`) at 2.2–2.6x inference latency.

### What Did NOT Work (revisit when...)

| Attempt | Failure Mode | Revisit When |
|---|---|---|
| Output-only terse compression SFT in shared looped attention | `IFEval` -6.1 pp, 39/47 verbatim loops, OOD 3D/physics collapse (confounded with replay) | Isolate compression to post-loop coda layers + active `ref_kl` |
| Welding `T=3` looped inference (`LoopCD`) onto non-looped hybrid MoE | Pilot null on 4-bit loops (14/60 vs 14/60, 95% CI +/-17 pp) at 2.2–2.6x latency | Use `DRY-C` or multi-temp anti-loop DPO instead |
| Stacking 4th sequential SFT/DPO pass on 3x-looped writer | Degraded blind wins (87.5% -> 65.6%) and `2000w` loops (4/8 -> 8/8) | Fold improvements into a clean `<= 3`-phase from-scratch run |

---

## 6. What to Check (Executable Gates & Exit Criteria)

1. **Controller freeze check:** Call `scripts/rl_runtime_guard.py:check_model_state_and_device(model, forbidden_substrings=("controllers", "attn_res", "sconv"))` (combine with `moe_no_shared_expert.md` router freeze if the model is also sparse MoE).
2. **Looped-energy & long-form stress gate:** Log per-layer `||DeltaW||_F^2` fraction (looped vs coda) alongside 3-seed `4096t` `loop_rate` at `T=0.80` and `T=0.50` via `scripts/inspect_run.py`.
3. **Binary `GO` exit criteria:** Loop controllers frozen, explicit `ref_kl` active (never zero-CE self-replay), and `loop_rate <= 0.10` on 3-seed `4096t` OOD stress + coding/instruction-following probes.

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Loop Link |
|---|---|---|---|
| Verbatim loops surge on OOD long-form prompts | Multi-pass looped-core compounding + weak `ref_kl` | Check looped-block `\|\|DeltaW\|\|_F^2` share + `T=0.80/0.50` loops | [T4_loops_and_cutoffs.md](../playbooks/triage/T4_loops_and_cutoffs.md) |
| Visual coding & instruction following collapse despite high in-domain math | Shared looped-attention compression + zero-CE replay | Run OOD `IFEval` + coding probes; inspect replay CE | [T7_eval_drop.md](../playbooks/triage/T7_eval_drop.md) |
| `<think>` bloats 4–5x on OOD coding prompts | Pre-`<think>` mode prompt + looped-core shift | Remove pre-`<think>` prompt prefix; inspect `response_len_mean` | [T3_reasoning_collapse.md](../playbooks/triage/T3_reasoning_collapse.md) |
