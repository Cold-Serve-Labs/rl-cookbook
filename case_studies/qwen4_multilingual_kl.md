---
doc_id: case-study-qwen4-multilingual-kl
tier: T3:RUN
arch: [MOE_SHARED, DELTANET]
obj: [DISTILL, MERGE, SERVE, EVAL]
stage: [PREFLIGHT, TRAIN, MERGE, SERVE, EVAL]
last_verified: 2026-12-07
---

# Case Study — 34-Bin Sparse KL, BF16 Stochastic Rounding & Smooth-BF16 Splicing (`Qwen4-35B-A3B`)

> **Non-normative Tier 3 (`T3:RUN`) empirical dossier.** Universal math and rules live in `core/01`, `core/02`, `core/05`, and `architectures/{moe_shared_expert,hybrid_linear_attn}.md`.

**Model:** `Qwen4-35B-A3B` (35B backbone / 56.82B w/ PLE, 113.65 GB BF16, 1,466 HF safetensors; 3B active; 40 layers hybrid Gated DeltaNet + full attention; 256 routed experts + 1 dense shared expert).

---

<a id="teacher-dominance-gate"></a>
## 1. Pre-GPU Teacher Dominance Gate (`Ergo-1.0 -> Qwen4-35B-A3B`, `NO-GO`)

Evaluated `Ergo-1.0` as a prospective distillation teacher on **30 hard verifiable tasks** (15 SWE bug-repair + 15 Terminal/CLI recovery) at `max_tokens = 8,192` (`FACT-TEACHER-DOMINANCE`, `n=30, K=4`):

| Metric | Measured Result | Decision Implication |
|---|---|---|
| `Ergo-1.0` accuracy when finished | 15/15 (100%) | Strong teacher when unconstrained. |
| `Ergo-1.0` 8,192-token cutoffs | **15/30 (50%)** (12/15 SWE; mean 8,480 Qwen4 tok) | Mandatory fixed-high reasoning blew past SFT cap; only 1/15 SWE fit `<= 6,144` tokens. |
| Base `Qwen4-35B-A3B` (`k=4`) overlap | Solved 9/11 of `Ergo-1.0`'s trainable solves | Net trainable teacher-only solves = **2/30** (failed `>= 6/30` go-gate -> `NO-GO` before GPU spend). |

**API reasoning-effort probe (`MiniMax-M4`):** Endpoints with `reasoning.mandatory = true` and `default_effort = "max"` ignored `reasoning.max_tokens` and burned 4,096–16,384 hidden reasoning tokens (empty `content`). Setting `reasoning: {"effort": "low"}` + brief-CoT system prompt (<60–100 words, 3 bullets) + `max_tokens = 12,288` brought reasoning down to 45–138 tokens.

---

<a id="morphology-pilot"></a>
## 2. Target-Engine Precision Morphology Pilot (`BF16` vs. `W4A16-AutoRound`)

Before scaling verbatim periodic loop detectors (`U, U, U`) on native `BF16`, we ran a **298-rollout general morphology audit** (`presence_penalty = 0.0`, `T=1.0/0.7`) and a **matched 60-prompt 16k adversarial suite** (20/slice: omniscience, coding, hard math) (`FACT-MORPHOLOGY-BF16-VS-W4`):

| Engine / Precision (`pp=0.0`) | Verbatim Periodic Loops | Relaxed / Adversarial Loops | Cutoffs | Observed Failure Morphology |
|---|---:|---:|---:|---|
| Native `BF16` (298-rollout general audit) | **0/298 (0.0%)** | **0/298 (0.0%)** (`P in [4,600], <=25% edit`) | 25/298 (8.4%) | Paraphrased ruminative cycling (*"OK, final... wait, hold on, one more check..."*). |
| Native `BF16` (matched 60-prompt 16k suite) | — | 8/60 (13.3%: 6/20 omniscience, 1/20 code, 1/20 math) | 7/60 (11.7%; 5/20 math) | Lower loop incidence than 4-bit `W4A16` (directional `z ~ 1.4`, not powered to p<0.05 alone). |
| `W4A16-AutoRound` (matched 60-prompt 16k suite) | High | **14/60 (23.3%)** | High | Quantization-amplified verbatim copying. |

*Negative result:* Welding a `T=3` looped core (`LoopCD-Hidden` / `LoopCD-Logits`) onto `Qwen4-35B-A3B` yielded a null result on 4-bit loops (`14/60` vs `14/60`, `p = 1.00`) at 2.2–2.6x latency (`22.6s -> 49–58s`).

---

<a id="sparse-kl-eval"></a>
## 3. 34-Bin Sparse KL Multilingual Leakage Fix (`Qwen4-35B-A3B-Ungarbled`)

### Tokenizer & Vocabulary Reconciliation
Teacher `Qwen3.6-35B-A3B` and student `Qwen4-35B-A3B` share **248,044 / 248,044 (100.0000%) identical base BPE token IDs** and 247,587 / 247,587 identical merges, padded to a **248,320**-row embedding/unembedding matrix (276 special/padding slots). Template mismatch catch: `Qwen3.6` wraps `<think>\n{th}\n</think>\n\n` (`ignore_merges=False`, NFC) while `Qwen4` uses `<think>{th}</think>` (`ignore_merges=True`, `normalizer=None`). We encoded `ans_ids` once under `Qwen4`, stripped leading `\n`, and appended identical `ans_ids` to each model's official prompt IDs.

### Non-Expert BF16 Setup & 525-Prompt Apples-to-Apples Eval (`FACT-MULTILINGUAL-KL-EVAL`)
- **Targets:** 250 non-expert BF16 modules (40 full-attn + 90 DeltaNet + 120 shared experts = 2.810 GB BF16; 0/256 routed experts [64.43 GB] frozen; Layer-1 `ple_ngram_table` 128 shards [40.96 GB] CPU-offloaded via active-row gather at 0.422 MB H2D/seq) on 1x H200 (115.4 / 141 GB VRAM, 8.4–8.8s/step), then warm-started with orthogonal FP32 `lm_head` LoRA (`r=32`, `AdamW eps=1e-4`, `lambda_forb = 6.0`, 126-row `ref_kl` anchored strictly to unmodified Base `Qwen4`).

| Eval Slice (`M1`=cross-script, `M2`=same-script) | Base `Qwen4` | `lm_head`-Only (`LPFchan v2.0`) | 250-Mod Body (260 steps) | Joint Body + `lm_head` (+160 steps) |
|---|---:|---:|---:|---:|
| Seen 7 langs (`n=140`) OFF (`M1`/`M2`/Any) | 50.0% / 70.0% / **83.6%** | 19.3% / 74.3% / 79.3% | 27.1% / 42.1% / 55.7% | **16.4% / 36.4% / 45.0%** |
| Seen 7 langs (`n=140`) HIGH (`M1`/`M2`/Any) | 65.7% / 90.0% / **96.4%** | 37.9% / 81.4% / 86.4% | 33.6% / 55.0% / 60.7% | **22.9% / 47.9% / 55.0%** |
| Unseen Holdout `PL/KO` (`n=70`) OFF | 52.9% / 54.3% / **80.0%** | 14.3% / 55.7% / 60.0% | 30.0% / 27.1% / 44.3% | **15.7% / 17.1% / 32.9%** |
| Hungarian Orthography BPC (`Qwen3.6` 0.7480) | 0.9675 | — | 0.8375 | **0.8355** (-13.6%) |
| Controls: `ZH-CN` / `EN Math` / `EN IFEval` (`n=15`) | 100% / 100% / 80.0% | 100% / 100% / 80.0% | 100% / 100% / 93.3% | **100% / 100% / 100.0%** |

A focused `DE/FR/JA` 180-step pass (3-group differential AdamW: QSA+Shared `3.0e-5`, DeltaNet `1.5e-5`, `lm_head` `5.0e-5 / eps=1e-4`, `lambda_forb = 7.0`) drove stratified OFF cross-script leaks to **0.0% DE, 0.0% FR, 3.3% JA**, and **0.0% unseen Polish & Dutch**, with 100% retention on `ZH-CN`, `EN Math`, `EN IFEval`, `Tool-Call JSON`, and `Loanword` controls.

<a id="presence-penalty-trap"></a>
### Causal `presence_penalty = 1.5` Mixing Trap (`FACT-PRESENCE-PENALTY-MIX`, `n=60`)
Serving at official `presence_penalty = 1.5` inflated German same-script mixing **3.5x** (`20% -> 70%`, `0.88 -> 2.89` foreign words/1k) and Japanese foreign words **3.4–13.9x** (`0.56 -> 7.77`/1k). Serving multilingual prose at `presence_penalty = 0.0` eliminated the regression.

---

## 4. BF16 RTN vs. Stochastic Rounding & Lossless GGUF Splicing

<a id="bf16-merge"></a>
### 4.1 Live Measured BF16 `proj_kept` (`FACT-BF16-SR-01`, `n=40` Tensors)

![BF16 Round-to-Nearest Erasure vs Unbiased Stochastic Rounding](../assets/fig02_bf16_rtn_vs_sr.png)

| Adapter Scale on `Qwen4-35B-A3B` | Standard BF16 RTN (`proj_kept`) | Unbiased BF16 SR (`proj_kept`) |
|---|---:|---:|
| Small DPO / RL LoRA (0.1x, `rel_dw` 1.5–4e-4) | **0.1585–0.4867** (51–84% erased) | **0.9935–1.0015** (99.4–100.2% survived) |
| Full Multilingual LoRA (`lm_head`) | 0.8368 (16.3% lost; 93.4% elements zeroed) | **0.9993–1.0008** |
| Full Multilingual LoRA (`blk.19.attn_output`) | 0.8278 (17.2% lost; 71.4% elements zeroed) | **0.9993–1.0008** |

<a id="hybrid-gguf-fusion"></a>
### 4.2 Method 1 — Streaming Hybrid `F16`-Body + `F32`-`lm_head` (`FACT-GGUF-HYBRID-FUSION`)
- 1,466 HF tensors pack into 911 Shard-1 GGUF tensors (221 adapted from 251 PEFT modules because 30 `in_proj_qkv` + `in_proj_z` pairs fuse into `attn_qkv_gate`, plus 690 untouched) + Shard-2 `PLE`.
- **Fused `attn_qkv_gate` `2r` bug:** Block-diagonal LoRA packing doubles rank `r -> 2r` and silently halves `llama.cpp` runtime scale unless `alpha/r` is folded into `B` with `alpha_gguf = 2r`.
- **Precision catch on `output.weight` (`base=Q6_K`, `rel_d=0.000720`):** `F16` dropped `cos_delta` to `0.9623` (`BF16 = 0.4014`); promoting `output.weight` to **`F32`** (+0.95 GiB) hit exact **`cos_delta = 1.000000`**.
- **Verified across 6 quants** (`GSQ-RCO Q2_K_XL / IQ3_XXS / IQ3_S` + `Unsloth UD-Q4_K_XL / UD-Q6_K / Q8_0`): `min cos_delta = 0.9849–0.9860`, `mean cos_delta = 0.9976`, 690/690 untouched tensors SHA-256 bit-identical, `< 2 GiB` CPU RSS. Zero-copy in-place `output.weight` patching under `ionice -c 3` completed in ~10s vs 271s full-file copy.

<a id="smooth-bf16-requant"></a>
### 4.3 Method 2 — Smooth-BF16 Re-Quant Splicing (`<= 15 GB` Budget) (`FACT-GGUF-SMOOTH-REQUANT`)
- Method 1 added ~3.28 GiB (`Q2_K_XL`: `13.46 -> 16.74 GiB`). On-quant merge erased 98.3% of `lm_head` (`proj_kept = 0.0167`), 58–87% of sub-8-bit body tensors (`0.13–0.42` across `Q4_K`/`Q6_K`/`IQ4_XS`/`Q5_K`; synthetic `Q8 = 0.0326`, `Q4 = 0.0304`), and ~20% of `Q8_0` body tensors (`0.796` mean at `rel_d = 5e-4`).
- **Smooth-BF16 FP32 merge + fresh `libggml` re-quant:** Restored `lm_head @ Q8_0` (+0.115 GiB) to **`proj_kept = 1.0044`** and quantized body tensors (`IQ4_XS`..`Q8_0`) to **`0.964–1.020`** (synthetic `Q8 = 1.0013`, `Q4 = 0.9207`; artificial dither hurt SNR -3.1 to -3.5 dB).
- **20 Native-BF16 `attn_k/v` catch:** Writing `10 attn_k + 10 attn_v` back as `BF16` hit RTN lock (`proj_kept = 0.409–0.636` at `5e-4`); writing them as **`F16`** (+0.0000 GiB) restored **`0.960–1.000`**.
- **Compact release sizes (~2.9 GiB smaller than Method 1, preserving 73%+ MTP acceptance):** `GSQ-RCO Q2_K_XL` **13.86 GiB** (`14.88 GB <= 15 GB`), `IQ3_XXS` **14.81 GiB**, `IQ3_S` **15.77 GiB**.
