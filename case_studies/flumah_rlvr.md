---
doc_id: case-study-flumah-rlvr
tier: T3:RUN
arch: [MOE_NOSHARED, LOOPED]
obj: [RLVR, SFT, DISTILL, SERVE]
stage: [TRAIN, EVAL, DEBUG]
last_verified: 2026-12-07
---

# Case Study — Scientific-Coding RLVR, SDFT & Compile-Retry (`Flumah` on `Inkling-2-Mini`)

> **Non-normative Tier 3 (`T3:RUN`) empirical dossier.** Universal rules distilled from these runs live in `core/01`, `core/02`, `core/04`, and `architectures/{moe_no_shared_expert,looped_core}.md`.

**Model:** `Inkling-2-Mini` (26.4B total; 3.4B unique active / 5.4B looped-effective; 24 physical layers with `L06–17` looped 3x; 128 routed experts, no dense shared expert).
**Domain:** Scientific coding (Fortran, OpenMP, MPI, C++ HPC).

---

<a id="runtime-vs-rl"></a>
## 1. Broad Single-Turn GRPO vs. `E0` Compile-Retry Runtime

Across five single-turn GRPO runs spanning 398 tasks and 11 pools (320 group updates at 64 rollouts/step, <1 visit/task):
- Training pass rates stayed flat (`0.552 -> 0.549` attention-only; `0.481 -> 0.492` attention+MLP).
- Every held-out 95% bootstrap CI crossed zero (`+1.25 pp` `[-6.2, +8.8]`, `+3.75 pp`, `+4.38 pp`, `-1.88 pp`; `n=40`, `K=4`, empirical 95% CI half-width ~7.5 pp, 80%-power MDE ~11 pp).
- Greedy decoding loops rose from `13/40` on Base to `20/40` after broad RL.

**Failure taxonomy on raw Base rollouts (`n=80`):**
- 55–62% of Fortran errors were 1-line compiler diagnostics (case clashes `y` vs `Y`, `-Werror` unused variables, >132-char lines).
- 82–88% of OpenMP errors were `!$omp end` sentinel mismatches and syntax typos.
- Base already achieved 100% `pass@8` on those suites.
- **Outcome (`FACT-MODALITY-RUNTIME-01`):** A blind compile + run + anti-slop retry runtime on frozen Base lifted held-out Fortran/OpenMP pass rates by **+34.4 pp** to **90–94%** with zero weight edits and zero forgetting.

---

<a id="retry-format-ab"></a>
## 2. Turn-2 Repair Format Paired A/B (`n=640`, `K=1`)

Paired comparison on short reasoning-model code repairs (<300 lines, ~80% of emitted tokens inside `<think>`):

| Repair Format (<300 Lines) | Raw Pass | Clean Pass | Speed / Token Cost | Mechanism |
|---|---:|---:|---|---|
| **Full-File Rewrite + Fresh-Start Fallback** | 90.8% (`581/640`) | 77.8% (`498/640`) | 1.00x baseline | Repeat-error fresh-start rescued 16/54 (29.6%) stuck drafts. |
| **Diff / `SEARCH/REPLACE` Patch** | 89.7% (`574/640`) | 76.7% (`491/640`) | 0.90x speed (~11% slower; +7.8% mean / +19.4% median tok) | Extra `<think>` tokens spent verifying exact hunk line matches. |

*Statistical note (`FACT-MODALITY-RETRY-FMT`):* The ~1.1 pp pass-rate difference is within sampling noise; the speed and token reduction clearly favor full-file rewrites below 300 lines and reserve targeted diffs for 300+ line files.

---

<a id="off-policy-shock"></a>
## 3. Off-Policy Sibling-Teacher Shock & Replay Token-Mass Illusions

- **Off-policy teacher shock (`FACT-SFT-OFFPOLICY-SHOCK`, `n=40`, `K=4`):** Distilling off-policy traces from a larger sibling teacher via standard CE into `Inkling-2-Mini` regressed scientific coding by **-11.9 points** when Base already solved ~96% within `pass@8`.

<a id="replay-token-mass"></a>
### Replay Token-Mass Measurements
- **Row-ratio illusion (`FACT-SFT-REPLAY-DILUTION`):** Mixing 70% long domain rows with 30% short `IFEval` replay rows at unit token weight gave replay only **2.98%** of supervised tokens (`p_rep = T_rep / (T_dom + T_rep) = 0.0298`, reflecting a ~14x domain-to-replay token-length ratio in that smoke batch). Stratifying batches (`11` domain + `5` replay) and rescaling per-token weights at constant weight sum via `w_rep = tau / p_rep_batch`, `w_dom = (1 - tau) / (1 - p_rep_batch)` (capped `<= 10x`; e.g., `w_rep ~ 3.63` on a stratified batch with `p_rep_batch ~ 8.3%`, ~5x length ratio) restored exact 30% (`tau = 0.30`) token mass.
- **Zero-CE self-replay illusion:** Base predicted its own self-replay rows at median CE `0.00094` vs domain target CE `0.7118`. Effective loss share follows `(token_share_k * mean_CE_k) / sum_j(token_share_j * mean_CE_j)` using batch **mean** CE (higher than the right-skewed `0.00094` median; separate per-slice means were not archived), collapsing nominal `70/15/15` tokens into `89.1%` domain / `9.4%` anchor / **1.57%** replay effective loss mass.

---

<a id="sdft-vs-factsft"></a>
## 4. Comparison: On-Policy `SDFT` vs. Off-Policy `Fact-SFT` (Confounded by LR/Steps/Batch)

Injecting 13 inverted Fortran/scientific rules (`r=32`, `Adam eps=1e-8`, 4-domain `70/30` exact token-mass replay):
- **Target ablation:** `attn`-only fixed **0/6** quiz facts and regressed held-out Fortran by **-7.8 to -10.0 pp**. Unlocking `attn + MLP` jumped unhinted 100-item recall from `86` to `93/100` audited and cracked 2–3/6 real `0/8` walls unhinted.

| Metric (`n` stated per row) | On-Policy `SDFT` (`lr=5e-5`, 40 steps, `max_tok=6144`) | Off-Policy `Fact-SFT` (`lr=1e-4`, 43 steps, `bs=16`) | Epistemic Note |
|---|---:|---:|---|
| Held-out Fortran 24k loop rate (`n=40, K=4`) | **1.25%** (11x fewer loops) | 13.75% | Large observed gap, confounded by simultaneous LR/step/batch differences (`FACT-SDFT-VS-FACTSFT`, `CONFOUNDED`). |
| Held-out Fortran raw `mean@4` (`n=40, K=4`) | **78.1%** (`40/40` `pass@4`; 68.1% clean) | 70.0% (81.2% non-cut; 100% compile) | +8.1 pp (clears empirical ~7.5 pp 95% CI half-width; below 80%-power MDE; confounded). |
| `ParEval OMP` (`n=30, K=8`) | 89.6% (+3.3 pp vs base) | 88.8% (93.3% greedy) | Directional only (below 15.3 pp `n=30, K=8` 80%-power MDE). |
| Unhinted fact recall (`n=100, K=1`) | 91/100 strict (93/100 audited; 1 general regr) | 89/100 strict (93/100 audited; `mlp_fro` 5.03 vs 2.14) | Comparable recall; `SDFT` 2.3x smaller MLP norm. |
| `IFEval-541` (`n=541, K=1`) | 86.9% | 89.1% (+2.0 pp vs base) | Both preserved general instruction following. |

---

<a id="attribution-leaks"></a>
## 5. Attribution Leaks & Positive-Only Surprise SFT Autopsy

- **Context-card leaks (`FACT-SDFT-ATTR-LEAKS`):** Numbered rule headers (`1..N`), titles, and `"Do NOT mention..."` pink-elephant warnings triggered **60–66%** `<think>` attribution leaks. Stripping to plain unnumbered bullets yielded **0 leaks across >2,800 SDFT rollouts**.
- **Cold-start `0/8` wall-breaking (`n=11` Docker walls, `K=4`):**
  - Raw prompt hints broke 9/11 walls, but **38/44 (86.4%)** leaked `"The hint:"` in `<think>` (only 2/11 clean).
  - Covert mid-rollout reference steering still leaked `"Reference says:"` in **24/44 (54.5%)** (63.6% combined).
  - **Lexicon-locked prefix splicing** (`loss_mask = 0` on spliced span + 100% CoT attribution-leak gate) broke **7/11 (63.6%)** strict walls with 5/11 passing 3 blind judges at 0% FP.

<a id="positive-surprise-sft"></a>
### Positive-Only Surprise SFT Collapse
- **Experiment (`FACT-POS-SURPRISE-SFT`, `n=50`, `K=4`):** Training SFT using positive-only surprise weighting over spliced-hint traces (omitting negative gradients while spotlighting high-surprise `"Wait, ..."` pivots) collapsed held-out math by **-16.88 pp** (`p < 0.0001` across 200 rollout draws; note clustered task-level SE is wider than unclustered draw-level p-value) and nearly doubled repetition loops (`15 -> 29`).
- **Root cause:** Removing negative gradients while upweighting high-surprise backtrack tokens reinforced circular hesitation. Switching to signed on-policy `-reverse_kl` (`SDFT`) resolved the collapse.

---

## 6. Three RLVR Failure Post-Mortems & Length-Policy Table

<a id="step45-explosion"></a>
### 6.1 Confounded Step-45 MoE PPO Explosion
- **Config (`FACT-RLVR-STEP45-CONF`, `CONFOUNDED`):** `train_mlp=True` (128 routed experts, `r=32`), `lr = 4.5e-5`, unnormalized summed PPO loss (`96` rollouts/step).
- **Telemetry:** Step 44 (`lr=4.05e-5`): `full_pass = 71.9%`, `trunc = 13/96`, `med_think = 1,766`, summed PG loss `9,243`. Step 45 (`lr=4.02e-5`): `trunc = 27/96`, `med_think = 4,151`, summed PG loss spiked **5.6x to 51,840**, `full_pass` crashed `71.9% -> 38.5%` (`clean_pass 51.0% -> 25.0%`). Step 68: `full_pass = 19.8%`, `trunc = 31/96`, `med_think = 4,995`.
- **Confounder note:** Unnormalized variable-length sum (8x shock on 16k cutoffs), peak LR (`4.5e-5`), and 128 unlocked routed experts (~15x more params; also drifted OOD `ParEval OMP` -3.3 pp, 86.3% -> 82.9%) co-occurred in one run without single-variable ablation.

<a id="truncation-damping"></a>
### 6.2 The `0.25x` Truncation-Damping Stall Bug
- **Config (`FACT-RLVR-TRUNC-DAMPING`):** Lowered LR (`1.5e-5 -> 3e-6`) with `len_scale = min(1.0, 2048/n_tok)` multiplied by `trunc_scale = 0.25` -> 16k stalls received **32x weaker** negative gradient than 2k failures.
- **Telemetry:** Cutoffs/96-rollout step rose `3.50` (Steps 1–20) -> `5.22` (21–80) -> `12.40` (81–140) -> **20.05** (141–160). A 20-task hard-bug probe peaked at 83.75% (+8.75 pp, 0/20 walls) at Step 80, then **crashed -28.75 pp to 55.0%** (30 truncations across 17/20 tasks) by Step 160. `active_groups` averaged `8.31/12` (30.7% dead compute).

#### Empirical Length-Policy Measurements (`Inkling-2-Mini`, `effort=0.2, T=0.8`)

| Task Family | Base `n_pass / n_total` | `p50` | `p95` (Snapped Buffer) | `p99` | Formula Floor `ceil_to_4k(p99*1.25)` | Deployed `max_tokens` |
|---|---:|---:|---:|---:|---:|---:|
| `short_cpp_hpc` (`ParEval`, `DRB`) | 965 / 1,144 (0.0% tr) | 1,790 | 4,926 -> 4,864 | 8,102 | **12,288** | **16,384** (next pow-2 margin) |
| `standard_fortran_mpi` | 1,681 / 2,216 (3.2% tr) | 3,288 | 10,948 -> 11,008 | 16,009 | **20,480** | **20,480** |
| `blank_page_physics`* | 17 / 288 (61.5% tr) | 11,969 | 21,723 -> 21,760 | 23,901 | **32,768** | **32,768** |

*`caveat:` `blank_page_physics` quantiles come from only `n_pass = 17` right-censored passes (61.5% truncated at the 24k probe cap); treat 21,760 / 32,768 as lower-bound floors. Note that `short_cpp_hpc` formula floor is 12,288, and 16,384 was chosen as an extra power-of-two margin above the floor.*

<a id="reasoning-collapse"></a>
### 6.3 Global Length Tax Collapse & Unanchored RL Forgetting
- **Global length tax (`FACT-RLVR-GLOBAL-TAX-COLLAPSE`):** Collapsed `<think>` to `n_reasoning = 0` at Step 230. Removing global tax restored `IFEval` and visual-coding OOD probes (3D Three.js pagoda 363L, animated pelican-on-bicycle canvas 54L vs Base 293L / 43L) with 0/0 truncations/loops. External `inkling-2-mini-concise` rank-1 compression confirmed the same cliff (`alpha=0.1 -> -2.0 IFBench`; `alpha=0.5 -> -15.3 IFBench / -6.9 LCB`; `alpha=0.7 -> -33.0 IFBench / -29.1 LCB / -16.7 GPQA`).

<a id="anti-forgetting-rl"></a>
#### Anti-Forgetting After Fact Injection
- **Confounded observation (`FACT-RLVR-KL-ANCHOR`, `CONFOUNDED`):** Unanchored Dr. GRPO (`kl=0`, `lr=3e-5`) atop fact-injected `SDFT` reverted 3/8 injected facts (`91/100` strict [`93/100` audited] -> `86/100` strict [`89/100` audited]) by Step 16 while proxy CE stayed flat (`0.487 -> 0.486`). Anchoring with explicit token-level KL calibrated to `kl/adv = 10–30%` at Step 2 (not inert 1.6%; ~5–6% wall-time cost, 11.8s median/32 rollouts) plus prompt replay preserved facts.

---

<a id="telegraphese-autopsy"></a>
## 7. Confounded `Telegraphese` Output-Only SFT OOD Backfire

Training output-only terse SFT (`<think>` masked `0.0`, nominal `70/15/15` weights) atop clean attention-only `Swift` hit 88.0% on 50-Math `xhigh` (-53.6% tokens, 96.7% verbatim) yet failed all 4 OOD gates (`FACT-LOOPED-ENERGY-CONF`, `CONFOUNDED`):

| OOD Gate | Clean `Swift` Baseline | `Telegraphese` SFT (Step 30) |
|---|---|---|
| `IFEval-541` Greedy (Normal / Tele) | **90.0%** (`487/541`, 26 truncs) | **83.9%** (-6.1 pp, 47 truncs; 39/47 loops) / 85.6% |
| 3D Three.js Pagoda Scene | 322L Three.js, 3 lights | Collapsed to 106L 2D `<canvas>`, 0 lights, 4.85x `<think>` bloat (1,053t) |
| Animated Pelican-on-Bicycle Physics | PASS (310L, no-slip `omega=speed/46`) | FAIL (backwards dashes, detached legs 34px above pedals) |
| Physics Mechanisms (`n=40` probe) | Accurate | Corrupted Boris pusher (dropped E-field); false NGP momentum |

**Three confounded co-causes:** (1) 54.3% of squared delta energy hit 3x-looped `L06–17` (72.2% across `L00–17`), (2) Base self-replay CE `0.00094` shrank effective replay loss mass to 1.57%, and (3) prepending `"Mode: telegraph"` before `<think>` already degraded untouched Base-Swift on 3D/physics tasks.
