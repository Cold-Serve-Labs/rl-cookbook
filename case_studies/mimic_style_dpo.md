---
doc_id: case-study-mimic-style-dpo
tier: T3:RUN
arch: [MOE_NOSHARED, LOOPED]
obj: [DPO, FTPO, SFT, EVAL]
stage: [DATA, TRAIN, EVAL]
last_verified: 2026-12-07
---

# Case Study — Style Alignment, Span-DPO, FTPO & 4096t Anti-Loop (`Mimic` Line)

> **Non-normative Tier 3 (`T3:RUN`) empirical dossier.** Universal rules distilled from these runs live in `core/01`, `core/02`, and `core/03`. Single-run hyperparameters here are documented as historical run recipes, not universal defaults.
>
> **Methodological caveat (snapshot 2026-12-06):** Observations of third-party Hugging Face checkpoints and public preference datasets below reflect point-in-time automated measurements and small-sample probes on the specific prompts/subsets inspected; they are unverified by the respective repository authors and should not be read as intent claims.

**Base Model:** `Inkling-2-Mini` (3.4B unique active / 5.4B looped-effective; adapters `Mimic-Human`, `Mimic-Twain`, `Mimic-Wilde`, `Mimic-Soseki`), plus external `Qwen3.8-27B` audit (`Hemmingway-1` / `Hemmingway-1.5`).

---

<a id="detector-autopsy"></a>
## 1. AI-Detector RL Autopsy & Taste-Judge Pilot (`PILOT`, `n=5`)

### 1.1 `Hemmingway-1` vs. `Hemmingway-1.5` (`Qwen3.8-27B`, `n=5` Pilot)
Live HTTP-Range BF16 diffs plus 5-prompt blind evaluation judged by `Claude Opus 5.5` and `Gemini 4 Neon` (`FACT-DETECTOR-COLLAPSE`, `PILOT n=5` — directional only; note self-preference bias applies when `Claude Opus 5.5` appears as both candidate and judge):

| Checkpoint | Direct BF16 Weight Diff | Published Detector Pass | Blind Craft Result (5 Matched Prompts) |
|---|---|---:|---|
| `Hemmingway-1` | `all-linear`, `lm_head` frozen (`0.00000`), `rel_delta` 0.45–0.75% | 7% | Ranked #2 overall (#2.20–2.40 behind Opus #1.20); 0.00/1k em-dashes; Vanguard 0/5, Fakespot 1/5. |
| `Hemmingway-1.5` | `all-linear + lm_head`, `rel_delta` 1.09–1.31% (~2.5x larger) | 90% | Vanguard 5/5 (100%), Fakespot 3/5 (60%) via blunt 93w-mean prose (54–157w); ranked dead last (#5/5) on 4/4 non-memorized prompts (`craft` 1.5–1.6). |

**Two critical catches (point-in-time `n=5` probe):**
1. **Memorization overlap:** On its lone `#1` prompt (corporate email), the sampled `Hemmingway-1.5` output reproduced a lowercase historical Enron corpus passage (*"for an unprecedented five years in a row, enron has been ranked... www.fortune.com"*).
2. **Empty-string detector bug:** `Vanguard` (`ModernBERT-large`) scored `""` as `p_ai = 0.000` (100% fake human pass), producing 80.8% fake pass on an early checkpoint with 74% empty outputs.

### 1.2 Taste-Judge Calibration Pilot (`n=5`, Directional Only)
Blind cross-family scoring by `Gemini 4 Neon` across 5 prompts (`PILOT`, `n=5`):
- `Claude Opus 5.5`: mean rank 1.00 (5/5 top), human voice 3.82, craft 4.20, blind `p_ai` 65.2%, slop/buzz 2.01 / 0.00 per 1k, Fakespot 100% (5/5).
- `Frontier LLM Baseline (Model B)`: mean rank 2.60, voice 2.80, craft 3.70, `p_ai` 87.6%, slop/buzz 2.89 / 0.71, Fakespot 60% (3/5).
- `Hemmingway-1`: mean rank 2.80, voice 3.06, craft 3.12, `p_ai` 76.6%, Fakespot 20% (1/5).
- `Mimic-Twain`: mean rank 3.60, voice 2.30, craft 2.68, `p_ai` 90.2%, Fakespot 40% (2/5).

**Corpus hygiene catch (snapshot 2026-12-06):** In the sampled public HF `schneewolflabs/Alembic-DPO` snapshot, `subset == "gutenberg"` contained pre-2022 human prose while sampled rows in `shortstory` and `factual` exhibited synthetic LLM-generated `chosen` text; always inspect preference splits before ingestion.

---

<a id="think-hygiene"></a>
## 2. Offline Prose SFT & `<think>` Hygiene Failures

- **Offline prose SFT (`n=40`):** Pairing reverse-engineered prompts with fact-dense blogs hit 65.0% OOD Vanguard yet lost 37/40 (92.5%) in blind judging with 10.0% coherence (Base 95.0%) by hallucinating unmentioned names/dates. Even 100% entity-matched pre-2022 prose with `attn`-only SFT collapsed to 45.0% coherence and verbatim paragraph loops (6/40). Switching to shared-prefix, answer-only `all-linear` DPO restored 100.0% valid stops (80/80), 90.0% coherence (36/40), and 52.5% zero-prompt blind wins vs anti-slop-prompted Base.
- **Empty & foreign `<think>` (`FACT-EMPTY-THINK-COLLAPSE`, `PILOT n=20`):** Supervising empty `<think>` on 70% of a batch crashed `effort=0.2` replay thinking -41% (311.5 -> 182.5) and inflated `effort=0.0` prose thinking +171% (337 -> 912) in 2 warmup steps; fluent-English boilerplate `<think>` clashed with native telegraph thinking and spiked `ifeval_replay` CE +0.062 with 12 empty loops.

---

<a id="context-distilled-pairs"></a>
## 3. Context-Distilled Pairs, Overfit Diagnostic & Length Ratios

On `Inkling-2-Mini` (144 `attn`-only modules, `r=32`, verified exact Step-1 `ln(2)` loss):
- **`Base-vs-Base` blind pairs:** Weak contrast (`9.01` vs `10.32` tells/1k, -1.31 delta). Across a 6x LR sweep (`2e-5 -> 4e-5 -> 1.2e-4`), full-span LN-DPO stayed flat (peak `val_margin +0.0026` inside `+/-0.003` MoE jitter) while human prose NLL degraded (`+0.0010 -> +0.0071`).
- **15-step overfit (`FACT-PREFLIGHT-OVERFIT`):** Hit `seen_margin = +0.382` (100% `seen_acc`), ruling out pipeline/capacity bugs and isolating pair SNR as the bottleneck.
- **Context-distilled fix (`FACT-DPO-CONTEXT-DISTILL`, `n=100, K=2`):** Sampled `K=2` `chosen` under crisp human-voice system prompt, `rejected` unprompted from same Base, stripped system prompt at pairing time, and blind-filtered (80.0% clear context win; tells cut 3.1x: `4.08` vs `12.47`/1k; bold-bullets 0% vs 10.6%). Try #1 immediately hit `val_acc = 98.1%`, `val_margin = +0.0384` (post-Step-1 `+0.0153`, `p < 1e-4`), 73% chosen lift (`val_dc = +0.0131`), and improved human prose NLL (`-0.00033` vs Base).
- **`<think>` verbatim-copy catch:** 335/978 pairs had `|ref_r_mean| < 0.05` (down to `-0.02` over 208 tokens) because rigid word-count prompts caused full essay drafting inside `<think>`. Switching to `"2-3 paragraphs"`, neutral plan-only `shared_think` (20–55 words, 0 6-gram overlap), and `-2.0 <= ref_r_mean <= -0.15` fixed it.

<a id="length-ratio-bloat"></a>
### Anti-Bloat Length Ratio & OOD Preservation (`FACT-DPO-LENGTH-RATIO`)
- `mean_ratio = 0.998` inflated held-out median word count **+15.6% to +19.7%** past Step 12. Constraining chosen length to **0.92–0.96x** rejected held `MedW` to +2.52% (`IFEval-541` 87.6%, `n=541`).
- Adding 75 order-consistent OOD preservation pairs (custom system prompt, explicit bullets/tables, 2-turn chat) plus balanced `4 + 4` `effort=0.0`/`0.2` replay restored explicit formatting +33.3 pp (28.3% -> 61.7% / 96.7% Neon) and custom system prompts +16.7 pp (from 20.8%) while holding `IFEval-541` 87.4% and `GSM8K` 96.0%.

---

<a id="span-weighted-dpo"></a>
## 4. Surgical Span-Weighted DPO & `lm_head` FTPO

- **Uniform `1/N` Pareto wall:** Pushing `val_dr = -0.758/tok` dropped tells `9.0+ -> 1.72` (Vanguard 1.2% -> 28.8%) but crashed blind coherence to 20.0% (12.5% wins). Gentle uniform LN-DPO stalled at -16.5% tells even at ~124x pair contrast (`0.105` vs `13.02`/1k) because 1–5 token tells received <1.5% of gradient.
- **Span-weighted DPO (`FACT-DPO-SPAN-VS-MIXED`, `Mimic-Human`, `n=125` minimal-edit pairs):** `tell_w = 6.0`, `beta = 10.0`, `alpha_nll = 0.30`, `lambda_rep = 0.40`, `lr = 1.8e-5` hit `val_span_acc = 100%` (`val_sdc = +0.262`), improved human prose NLL (`2.161 -> 2.031`), and beat `Claude Opus 5.5` on structural tells (`Core/1k = 3.61` vs Opus `4.28`, Base `8.43`; antithesis `2.20` -60.5%; tricolons `5.01` -55%). Mixing ~30-token span pairs with ~3,800-token anti-loop pairs diluted anti-loop ~100x and turned anti-loop val margin negative.

<a id="ftpo-adam-eps"></a>
### `lm_head` FTPO & `Adam(eps=1e-4)` Measurements (`FACT-FTPO-ADAM-EPS`)
- External `thoughtworks/Nemotron-3.5-30B-A3B-Antislop-FTPO-V2` (`r=256`, `lm_head`-only) cut lexical clichés -43.2% (-67.8% creative) with `MMLU -0.16 pp`, `GSM8K +1.20 pp`, `IFEval -0.9 pp`, while making structural punctuation worse (`38.9x -> 52.3x`).
- On `Inkling-2-Mini` (`r=64`, `n=32` `EQ-Bench CW v3`):
  - Uncancelled `log Z` leaked **94.2%** energy onto 199,710 off-target rows (`98.3%` rank-1, `eff_rank = 3.85`), dropping `EQ-Bench CW v3` **-12.45 pts** (`61.48 -> 49.03` in the 3-way comparative batch, 31.2% loops).
  - Exact `log Z`-cancelling relative margin with `Adam(eps=1e-8)` still leaked **47.1%** across 15,794 rows from ~1e-7 BF16 `log_softmax` dust.
  - **`Adam(eps=1e-4)`** cut spillover to **0.06–0.10%** (99.94% pure on-target; ~1,570x below uncancelled `log Z` and ~470–785x below `eps=1e-8`) and recovered `EQ-Bench CW v3` to `-0.53` pts (`0/32` truncs).
  - Subword first-piece mining (`posture -> post`, `tightened -> tight`) poisoned 765/1,546 normal words; curly-to-straight apostrophe mapping without anchor created `'s'` spam (32.5% valid); pushing `val_dr = -6.53` triggered `"the the the..."` loops (safe stop window `[-3.0, -1.2]`).
  - **Small-active pleasantness ceiling (`n=96` passages):** Even driving structural tells to `0.00/1k` via verbalized-sampling Best-of-4 + deterministic span lint (7.18x tokens) gave 0/96 passages rated `>= 4/5` pleasantness due to small-model world-model slips; single-pass deterministic span-only lint cut tells -70.6% (`7.03 -> 2.07`) keeping 85.6% sentences byte-identical and matching Base pleasantness (`2.83 / 2.58`, beating 3-stage weight DPO `2.50 / 2.33`).

---

<a id="anti-loop-mining"></a>
## 5. `4096t` Anti-Loop Mining, 3-Phase Pipeline & `EQ-Bench` Batch Reconciliation

### Reconciling Base `EQ-Bench CW v3` Across Comparative Batches (`n=32`, `max_tokens=4096`)
Comparative side-by-side rubric judges anchor to the strongest story in the prompt, so the **exact same cached Base stories** received three different scores depending on their batch partners:
- **61.48 / 100** (`0/32` cutoffs, 6.2% 6-gram loops): scored in a **3-way batch** alongside two looping adapters (short-form `Mimic-Twain` SFT at 37.50 with 21/32 = 65.6% loops and 11/32 cutoffs, plus uncancelled `FTPO` at 49.03).
- **51.75 / 100**: scored in a **2-way head-to-head** against unabridged `Mimic-Twain` Phase A (which scored **58.58 / 100**, +6.83 pts, 81.2% blind wins, 0/32 cutoffs after restoring 11 *Huckleberry Finn* + 5 *Tom Sawyer* passages accidentally removed by slur filtering, up from 47.64).
- **52.37 / 100**: scored in a **2-way head-to-head** against converged 3-phase `Mimic-Twain` (**57.84 / 100**, 87.5% blind wins, Fakespot 75.0%).
*Lesson (`RLC-026`):* Compare side-by-side comparative rubric scores strictly within identical judging batches.

### 3-Phase Author Pipeline Measurements (`FACT-ANTILOOP-TEMP-MINING`)
- **Phase A (Multi-length Hybrid SFT, `r=32`, `lm_head` frozen, 30–35% replay):** On `Mimic-Soseki`, pure 1905–1916 Aozora continuations (240/240) suffered 6/20 word-salad/cutoffs at `T=1.0`; a 60/40 hybrid (100 modern Japanese context-distilled + 65 pure-PD + 87 replay; `euc_jis_2004` decoding 261/261 JIS X 0213 gaiji) achieved 20/20 valid at both `T=0.80` and `T=1.00`. Adding 24 (5%) disjoint safety refusal anchors restored modern safety probes `5/6 -> 6/6` at 0/8 benign literary refusals.
- **Phase B (Multi-temp `4096t` Anti-Loop LN-DPO):** Sampling 28 `4096t` prompts at `T=1.0, top_p=1.0` mined **0/28** loops. Re-sampling 40 prompts at **`T=0.80, top_p=0.92` + `T=0.50, top_p=0.88`** surfaced **95 loop rollouts + 14 cutoffs -> 28/40 pure pairs**. Training 20–24 steps (`beta=10`, `lr=2.8–3.0e-5`, `alpha_nll=0.05`, EOS zeroed on `r_w`, `chosen` antithesis `<= 2.5/1k`) achieved **0/24** 3-seed `4096t` cutoffs (`val_acc = 100%`, 1/24 mild loop).
- **Phase C (`50/50` Protected Gentle Register Polish):** Unprotected short-pair polish (`3` register + `1` anti-loop, `lr=2.0e-5`, 14 steps, `dr=-0.136`) re-inflated 3-seed loops **4x (1/24 -> 4/24)**. Switching to `50/50` (`2` register + `2` pure `4096t` anti-loop + `4` replay, `lr=1.0e-5`, 10 steps, `lambda_nll=0.12`, `dr=-0.014..-0.023`) delivered:
  - **`Mimic-Soseki`:** 0/24 3-seed `4096t` cutoffs, 8-prompt JP holdout 3.19 -> 3.53 (0/8 slop), 90.0% (18/20) blind wins vs Base, 80.0% (16/20, +20 pp) vs Soseki-prompted Base, 0/20 helplines, fixed replay CE `-0.0052`.
  - **`Mimic-Wilde`:** `EQ-Bench CW v3` 100% valid (0/32 cutoffs, Fakespot 81.2%), 2000w stress 0/8 cutoffs, 40-prompt holdout slop -50.8% (-78.4% stories), 95% (19/20) blind overall / 100% (20/20) voice wins vs Base, 4/4 unseen salon chat (0/6 bullets).
- **4th-pass degradation:** Stacking a 4th SFT/DPO pass onto 3-phase `Mimic-Twain` degraded `EQ-Bench` (`57.84 -> 56.26`), blind wins (`87.5% -> 65.6%`), and Fakespot (`75.0% -> 50.0%`); even a zero-SFT 4th DPO polish degraded wins (`87.5% -> 78.1%`) and 2000w loops (`4/8 -> 8/8`).

---

<a id="per-slice-eval"></a>
## 6. Per-Slice Reporting Demonstration (`Mimic-Soseki` vs. Frontier, `n=20`)

In 4-way randomized blind judging (`Claude Opus 5.5` and independent cross-family judge `Gemini 4 Neon`; note potential self-preference when `Claude Opus 5.5` judges its own outputs, mitigated here by checking agreement with `Gemini 4 Neon`), `Mimic-Soseki-LoRA` tied Frontier `Claude Opus 5.5` on aggregate mean rank (`2.05` vs `2.05`; Base `0/20` top picks). Per-slice reporting revealed the exact split (identical across both judges):

| Prompt Slice (`n=20`) | `Mimic-Soseki-LoRA` (3.4B/5.4B eff.) | Frontier `Claude Opus 5.5` (Zero System Prompt) | Mechanism |
|---|---:|---:|---|
| Fiction & Lyrical Essays (1–12) | 0/12 (`natural_jp` 3.25) | **12/12** (`natural_jp` 4.35) | Parameter scale dominates literary imagery and subtle collocations. |
| Modern Commentary & Everyday Chat (13–20) | **8/8 (100%)** (`anti_slop` 3.45, 0/20 helplines) | 0/8 (`anti_slop` 3.00) | Unprompted Frontier RLHF emitted bolded checklists, preachy phrasing, and an unprompted hotline. |
