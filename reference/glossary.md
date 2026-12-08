# Closed Glossary — Metrics, Denominators, Models, Benchmarks & Terms

Every custom metric, architecture handle, benchmark, and kill-rule identifier cited in RL Cookbook v2 is defined below with its exact mathematical formula and denominator.

## 1. Metric Formulas, Denominators & Kill-Rule Identifiers

| Term / Metric | Exact Formula, Denominator & Meaning |
|---|---|
| `proj_kept` | `<Q(W + Delta) - Q(W), Delta> / \|\|Delta\|\|_F^2` computed strictly over adapted tensors. Measures signed amplitude survival (`[0.90, 1.10]` gate for unscaled merges; for scaled WiSE-FT `merge_scale = alpha < 1`, gate `proj_kept / alpha in [0.90, 1.10]`). |
| `cos_delta` | `<Q(W + Delta) - Q(W), Delta> / (\|\|Q(W + Delta) - Q(W)\|\|_F * \|\|Delta\|\|_F)` (also written `rho`). Measures directional signal-to-noise purity of the realized weight delta. |
| `rel_weight_delta` | `\|\|DeltaW\|\|_F / \|\|W\|\|_F` computed strictly over adapted tensors via Gram trace `(alpha / r) * sqrt(tr((B^T B)(A A^T))) / \|\|W\|\|_F` where `DeltaW = (alpha / r) B A` (never over full frozen MoE weights, which shifts the ratio 10-100x). |
| `kl_div` | Token-mean reverse or forward KL divergence against the frozen base/reference policy over active completion tokens only (excluding prompt and feedback tokens). |
| `lp_gap_max` | `max_t \|log p_sampler(y_t) - log p_trainer(y_t)\|` computed strictly over active completion tokens via explicit `forward()` (never prompt-zeroed or echoed). |
| `lp_gap_mean` | `mean_t \|log p_sampler(y_t) - log p_trainer(y_t)\|` over active completion tokens. Warn/switch to GSPO above 0.01; abort above 0.05. |
| `grad_norm` | Global L2 gradient norm over trainable parameters after token normalization and before clipping. |
| `trunc_rate` | Fraction of rollouts terminating with `finish_reason == "length"` (`n_truncated / n_rollouts`). Always classify failed cutoffs via 4-way triage. |
| `loop_rate` | Fraction of rollouts triggering deterministic repetition criteria (tail 6-gram repeat >= 0.25, 8-gram >= 4x, paragraph >= 3x, >= 10 duplicate tail lines, or >= 6 circular re-checks). |
| `response_len_mean` | Mean generated token length per rollout (including `<think>` plus answer tokens) across a training step or evaluation slice. |
| `think_rate` | Fraction of rollouts emitting a non-empty reasoning block (`<think>...</think>`) with intact closing delimiter. |
| `reward_std` | Standard deviation of episode rewards within GRPO groups or across a training step; near-zero values indicate dead zero-variance groups. |
| `format_valid_rate` | Fraction of outputs passing hard validity gates (`stop_reason == "stop"`, non-empty, length >= minimum floor, valid required tags/schema). |
| `slop_audit_gap` | Absolute percentage-point difference between in-reward anti-slop pass rate and independent held-out non-circular anti-slop audit rate. |
| `offtarget_vocab_energy` | Fraction of `\|\|DeltaW_lm_head\|\|_F^2` landing outside the intended target vocabulary rows (`1 - \|\|DeltaW_target\|\|_F^2 / \|\|DeltaW_all\|\|_F^2`). |
| `eff_rank` | Effective spectral rank `exp(-sum_i p_i log p_i)` where `p_i = sigma_i^2 / sum_j sigma_j^2` from singular values of `DeltaW`. |
| `MDE` | Minimum Detectable Effect at 80% power and two-sided `alpha = 0.05`: `(z_0.975 + z_0.80) * SE ≈ 2.80 * SE`, distinct from 95% CI half-width (`1.96 * SE`) and full 95% CI width (`3.92 * SE`), where `SE = sqrt(sigma_Delta^2 + 2*p*(1-p)/K) / sqrt(n)`. |
| `mean@K` | Average pass rate across `K` independent stochastic samples per prompt (`(1/n) sum_i s_i / K`), distinct from binary `pass@K` (at least 1 of `K` passes). |
| `BPC` | Bits Per Character (`-log2 p / n_chars`) measuring language-model compression/orthographic fidelity on held-out text. |
| `Core/1k` | Combined structural AI-tell incidence per 1,000 words (antithesis frames, em-dash triplets, tricolons, stock transitions). |
| `val_dr` | Mean per-token log-ratio shift on validation rejected completions `(log pi_theta(y_r) - log pi_ref(y_r)) / L_r`. |
| `val_dc` | Mean per-token log-ratio shift on validation chosen completions `(log pi_theta(y_c) - log pi_ref(y_c)) / L_c`. |
| `ref_r_mean` | Mean reference-model per-token log-probability of a rejected completion given prompt and `shared_think`. |
| `seen_acc` | In-batch accuracy measured on the fixed single-batch Preflight P2 overfit probe (must reach 100% within 15 optimizer steps to rule out pipeline bugs). |
| `kl/adv` | Ratio of KL penalty gradient/loss magnitude to policy-advantage magnitude (`\|lambda_kl * kl_term\| / \|adv_term\|`) used to calibrate active KL anchoring in RL. |
| `LOOK` | Mandatory raw decoded-rollout spot-check (`inspect_run.py -k`) inspecting both heads and tails of completions before trusting aggregate scalar metrics. |
| `G1–G9` | Executable runtime guard suite in `scripts/rl_runtime_guard.py`: `G1` masks, `G2` advantages/replay, `G3` model state/targets, `G4` rollout diversity/decoding, `G5` kill-gate & resume, `G6` eval harness, `G7` remote bundle/env, `G8` merge retention, `G9` isolated WebGL canvas check. |

## 2. Training Objectives, Architectures & System Acronyms

| Acronym / Term | Definition |
|---|---|
| `SFT` / `DFT` | Supervised Fine-Tuning / Dynamic Fine-Tuning (`sg(p_t)` token reweighting cancelling CE's `1/p_t` probability-space importance factor). |
| `OPD` / `SDFT` / `OPCD` | On-Policy Distillation (student rollouts graded by frozen teacher reverse KL) / On-Policy Self-Distillation / Difficulty-Gated On-Policy Context Distillation. |
| `DPO` / `LN-DPO` / `FTPO` / `SimPO` | Direct Preference Optimization / Length-Normalized Reference-Anchored DPO / Final-Token Preference Optimization (`lm_head`-only relative margin) / Simple Preference Optimization (reference-free length-normalized margin). |
| `RLVR` | Reinforcement Learning with Verifiable Rewards (deterministic code/math/schema execution oracles). |
| `GRPO` / `Dr. GRPO` / `DAPO` / `GSPO` / `CISPO` / `VAPO` / `RLOO` / `LUFFY` | Group-Relative Policy Optimization variants addressing length bias (`Dr. GRPO`), clip-higher/dynamic sampling (`DAPO`), sequence-level MoE IS (`GSPO`), clipped IS weight (`CISPO`), critic-based long-horizon credit (`VAPO`), REINFORCE Leave-One-Out (`RLOO`), and off-policy guided RL (`LUFFY`). |
| `E0` / `E1` / `E2` | Method Escalation Ladder: `E0` (runtime retries/typed tools, zero weight edits) -> `E1` (SFT/DFT/OPD/SDFT or DPO/FTPO) -> `E2` (RLVR / multi-turn RL). |
| `P0` / `P1` / `P2` | Preflight Gate Sequence: `P0` ($0 CPU mock E2E + step-0 invariants + isolated bundle import) -> `P1` (2-step live trace + machine-checkable GO) -> `P2` (15-step single-batch overfit). |
| `MoE` / `GDN` / `QSA` | Mixture-of-Experts / Gated DeltaNet recurrent linear attention / Quadratic Softmax (full) attention. |
| `PLE` / `MTP` | Per-Layer Embedding n-gram lookup table / Multi-Token Prediction speculative draft head. |
| `RTN` / `SR` | Round-to-Nearest-even rounding / Unbiased Stochastic Rounding (`(bits + u16_noise) & ~0xFFFF`). |
| `GSQ-RCO` / `W4A16` / `NVFP4` / `MXFP8` | Group-Sparse Quantization / 4-bit weight + 16-bit activation quantization / 4-bit floating-point microscaled format / 8-bit microscaled floating-point format. |
| `DRY` / `DRY-C` / `LoopCD` | Don't Repeat Yourself repetition penalty / Count-only repetition penalty eliminating math tax / Training-free contrastive decoding loop mitigation. |
| `WiSE-FT` / `TIES` / `DARE` | Weight-space interpolation (`W + alpha * Delta`) / Trim-Elect-Sign merging / Drop-And-Rescale adapter merging. |
| `StratEdit` / `Heretic` / `Alembic-DPO` | Curvature-guided shared-expert editing in hybrid MoEs / Low-rank directional refusal-abliteration method (`o_proj`/`down_proj`) / Refined context-distilled preference dataset pipeline. |
| `Telegraphese` | Terse compressed output style dropping normal grammatical connectors (a common collapse mode of unanchored length-compression SFT). |

## 3. Case-Study Models, Benchmarks & Evaluation Suites (Tier 3 / L0 Only)

| Handle | Description (Used Only in `case_studies/` and `facts.jsonl`, Banned in `core/`) |
|---|---|
| `Inkling-2-Mini` | 26.4B total (3.4B unique active / 5.4B looped-effective) 24-layer 3x-looped MoE without dense shared expert (128 routed experts, NVFP4 L0-19). |
| `Qwen4-35B-A3B` | 35B backbone (56.8B w/ PLE), 3B active 40-layer hybrid Gated DeltaNet + full-attention MoE (256 routed + 1 shared expert). |
| `Qwen3.8-27B` | 27B dense hybrid transformer (64 layers: 48 DeltaNet + 16 full attention, dense MLP, MTP head). |
| `MiniCPM5-15B-A2.5B` | 15B total (2.5B active) MoE with Layer-0 dense MLP, 27 shared experts, and fused `q_gate_proj` attention. |
| `Flumah` | Internal scientific-coding (Fortran / OpenMP / MPI) RLVR, SDFT, and compile-retry case-study line on `Inkling-2-Mini`. |
| `Mimic` (`Human`/`Twain`/`Wilde`/`Soseki`) | Open-weight zero-prompt prose, anti-slop, and literary-voice DPO/SFT adapters on `Inkling-2-Mini`. |
| `Kessan-15B` / `Kessan-Tax` | Open-weight Japanese financial filing (EDINET) and personal income tax compliance adapters on `MiniCPM5-15B-A2.5B`. |
| `Qwen4-35B-A3B-Ungarbled` | Open-weight multilingual cross-script & same-script leakage fix adapter via 34-bin sparse KL on `Qwen4-35B-A3B`. |
| `Swift` (Cold-Serve) | Attention-only pivot-window DPO reasoning-efficiency adapter on `Inkling-2-Mini` (distinct from external `ukisai/Swift`). |
| `Hemmingway-1` / `1.5` | External community anti-detector checkpoints on `Qwen3.8-27B` audited in `case_studies/mimic_style_dpo.md`. |
| `Ergo-1.0` / `MiniMax-M4` | External reasoning teachers evaluated in pre-GPU teacher dominance and API reasoning-effort probes. |
| `EQ-Bench CW v3` | 32-prompt creative writing benchmark evaluated at `max_tokens=4096` with comparative blind rubric judging. |
| `IFEval-541` / `IFBench` | Verifiable instruction-following evaluation suites (541 prompts for IFEval). |
| `ParEval` / `DRB` / `LCB` | Parallel scientific coding (OpenMP/MPI) / DataRaceBench / LiveCodeBench verifiable coding benchmarks. |
| `JFinQA` / `MRCR` | Japanese financial QA benchmark / Multi-Round Coreference Resolution long-context recall benchmark (up to 1M tokens). |
| `NIAH` / `AIME` / `GPQA` / `GSM8K` / `MMLU` | Needle-In-A-Haystack long-context retrieval probe / American Invitational Mathematics Examination / Graduate-Level Google-Proof Q&A / Grade School Math 8K / Massive Multitask Language Understanding. |
| `Qwen3.6` / `Nemotron` | Prior Qwen reference checkpoint line / NVIDIA Nemotron open-weight model family cited in external FTPO comparisons. |
| `Claude Opus 5.5` / `Gemini 4 Neon` | Frontier external LLM judge models referenced in blind cross-family prose evaluations in `case_studies/mimic_style_dpo.md` (note: whenever a model family appears as both candidate and judge, self-preference bias applies). |
| Third-party HF repo handles (`Safasfly`, `nerkyor`, `caveling`, `LPFchan`, `RheinIndustries`, `DavidAU`, `Jackrong`, `soyaakinohara`) | Public Hugging Face namespaces sampled in the dated 2026-12-06 HTTP-Range weight-diff snapshot (`case_studies/hf_28repo_weight_diff_audit.md`). All observations are point-in-time automated tensor-norm measurements, unverified by repo authors. |
| `Vanguard` / `Fakespot` | Automated AI-text detectors (`ModernBERT-large` based) audited for empty-string and craft-collapse failure modes. |
| `effort` (`0.0`/`0.2`/`xhigh`) | Model reasoning-budget preset controlling `<think>` verbosity (off / low / maximum) on reasoning checkpoints. |
