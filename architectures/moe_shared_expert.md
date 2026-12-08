---
doc_id: arch-moe-shared
tier: T2:ARCH
arch: [MOE_SHARED]
obj: [SFT, DISTILL, DPO, RLVR, MERGE]
stage: [PREFLIGHT, TRAIN, MERGE]
preconditions: ["Sparse MoE architecture exposes a dense shared expert alongside routed experts", "All core/ T1:UNIV laws loaded"]
last_verified: 2026-12-07
---

# Architecture Diff — Sparse MoE With Shared Expert (`MOE_SHARED`)

## 1. Crux & Routing
- **Crux:** Capture dense MLP capacity on 100% of tokens with zero cold-expert noise and full GGUF quantization survival by freezing routers and routed experts while training `full_attn + linear_attn + mlp.shared_expert`.
- **Read when:** Post-training a sparse MoE that has a dedicated dense shared expert (e.g., `Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `DeepSeekMoE`).
- **Skip when:** The MoE has NO dense shared expert (`architectures/moe_no_shared_expert.md`) or is dense (`architectures/dense.md`).
- **Rule IDs:** `RLC-061`, `RLC-062`, `RLC-065` (inherits `core/01`..`core/06`; pair with `hybrid_linear_attn.md` if DeltaNet is present)

---

## 2. Mental Model & Invariants (Diff Against `core/`)

Sparse MoEs with 64–256 routed experts plus a dense shared expert resolve the *LoRA Without Regret* vs. quantization-washout tension cleanly:
1. **Why freeze routers and routed experts (`RLC-061`):**
   - On every token, unselected experts receive exact zero gradient; small router boundary flips break first-order PPO trust regions and cause sampler-vs-trainer routing mismatches (`GSPO`, arXiv:2507.18071).
   - Unfreezing router gates on small SFT/RL datasets risks expert routing collapse; keeping `router`/`mlp.gate` frozen preserves pretrained routing balance without auxiliary-loss gradient interference (`router_aux_loss_coef = 0.0`, consistent with auxiliary-loss-free load-balancing analysis in arXiv:2408.15664 — note that setting `aux_loss = 0` without freezing routers removes balancing).
   - Adapting cold routed experts injects gradient noise (`MoE-Sieve`, arXiv:2603.24044 unverified preprint; `ESFT`, arXiv:2407.01906) and dilutes updates 128–256x into `rel_dw ~ 2e-4`, causing 99.0–99.8% `Q8_0` projection washout and near-zero directional cosine (`cos_delta = 0.0015` `NVFP4`, `0.014–0.106` `Q8_0`; `FACT-QUANT-WASHOUT-UNIV`).
   - Across 8/8 audited shared-expert MoE community SFT/LoRA repos, **0/8** trained routed experts (`FACT-HF-28REPO-AUDIT`, directional industry-practice evidence).
2. **Why keep `mlp.shared_expert` active:** The shared expert runs on 100% of tokens, stays compact enough to stay native `BF16` or promote to `F16` in GGUF (`~0.126 GiB` in `Q8_0`), and carries high overthinking-control curvature (`StratEdit`, arXiv:2612.04220 — unverified preprint).
3. **Fused projections & lookup-only embedding tables (`RLC-062`):**
   - **Interleaved fused attention-gate projections** (e.g., `MiniCPM5` `q_gate_proj`): freeze them when targeting 1-to-1 GGUF LoRA conversion, or verify explicit de-interleaving in your converter (`FACT-DOMAIN-SFT-CLEANROOM`).
   - **Block-diagonal fused QKV+gate projections** (e.g., `Qwen4` `attn_qkv_gate` packing `in_proj_qkv` + `in_proj_z`): block-diagonal LoRA packing doubles matrix rank `r -> 2r`, silently **halving** `llama.cpp` runtime scale `alpha / B.ne[0]` unless you fold `alpha / r` into `B` and set `alpha_gguf = 2r`.
   - **Large lookup-only Per-Layer Embedding (`PLE`) tables:** Offload `ple_ngram_table` shards to CPU via custom active-row gather (`< 1 MB` H2D/seq) rather than `accelerate.dispatch_model` (`PeftModel.from_pretrained` triggers re-dispatch that silently pulls `embed_tokens` onto CPU and crashes `F.embedding`; see `ops/framework_errata.md`).

---

## 3. Decision Flowchart / Table

| Module Family | `MOE_SHARED` Default | Rationale |
|---|---|---|
| Full Attention (`q/k/v/o_proj`) | **Train** (`HP-LR-MOE-SHARED-SFT`: `3.0e-5`; `HP-LR-MOE-SHARED-RLVR`: `1.5e-5`) | Freeze fused interleaved `q_gate_proj` if 1-to-1 GGUF LoRA required. |
| Linear Attention (if hybrid) | **Train** at 0.5x LR (`RLC-067`) | Freeze 1D `A_log`/`dt_bias`/`conv1d`; see `hybrid_linear_attn.md`. |
| Dense `mlp.shared_expert` (+ L0 dense MLP) | **Train** (`3.0e-5`) | 100% token coverage, dense MLP capacity, lossless GGUF fusion. |
| Routed Experts (`experts.*`) & Routers (`mlp.gate`) | **100% Freeze** (`aux_loss = 0`) | Avoids cold-expert noise, routing flips, and `Q8_0`/`NVFP4` washout. |
| `ple.*`, `norms`, `embed`, `visual`, `mtp` | **100% Freeze** | Offload `ple.*` via active-row gather; keep `embed_tokens` on CUDA. |

---

## 4. What to Do (Atomic Rule Cards)

- **ID & Scope:** `RLC-061` · `[T2:ARCH | MOE_SHARED | SFT,DISTILL,DPO,RLVR | TRAIN | MEASURED | HIGH]`
  - **Action:** Freeze router gates (`router_aux_loss_coef = 0.0`) and all routed experts; adapt `full_attn + linear_attn + mlp.shared_expert` for dense MLP capacity with zero cold-expert noise and full GGUF fusion survival.
  - **Applies when:** Post-training sparse MoE architectures exposing a dense shared expert.
  - **Falsifier / Override (`wrong_if`):** Pretraining-scale multi-million-token adaptation where routed specialization is required and verified unwashed.
  - **Check:** `scripts/rl_runtime_guard.py:check_model_state_and_device`
  - **Evidence:** `FACT-HF-28REPO-AUDIT`, `FACT-MULTILINGUAL-KL-EVAL`, `FACT-DOMAIN-SFT-CLEANROOM` ([multilingual KL case study](../case_studies/qwen4_multilingual_kl.md), [domain SFT case study](../case_studies/kessan_domain_sft.md)).

- **ID & Scope:** `RLC-062` · `[T2:ARCH | MOE_SHARED | SFT,DISTILL,MERGE | PREFLIGHT,TRAIN,MERGE | MEASURED | HIGH]`
  - **Action:** Freeze interleaved fused projections breaking GGUF LoRA maps, fold `2r` scale on block-diagonal fused QKV+gate tensors, and offload lookup-only `PLE` tables via active-row CPU gather while keeping `embed_tokens` on CUDA.
  - **Applies when:** Training or exporting hybrid MoEs with fused projections or large lookup-only embedding tables.
  - **Falsifier / Override (`wrong_if`):** Architecture uses standard unfused linear projections and fits wholly in GPU VRAM.
  - **Check:** `scripts/rl_runtime_guard.py:check_model_state_and_device`
  - **Evidence:** `FACT-DOMAIN-SFT-CLEANROOM`, `FACT-GGUF-HYBRID-FUSION`.

---

## 5. What NOT to Do (Anti-Patterns & Dead Ends)

- **Never unfreeze MoE routers on small SFT/RL runs or mix `router_aux_loss_coef > 0` with frozen routers** (`T2:ARCH | CITED`): Freezing routers preserves pretrained balance without auxiliary-loss interference (arXiv:2408.15664).
- **Never call `PeftModel.from_pretrained` on a model with CPU-offloaded `PLE` `hf_device_map`** (`T2:ARCH | MEASURED`): Silently re-dispatches `embed_tokens` onto CPU (`ops/framework_errata.md`); attach via `get_peft_model` and copy weights in-place.
- **Never skip checking for zero-gradient `lora_B` tensors on exotic attention projections** (`T2:ARCH | MEASURED`): Public repos saved 10 layers of identically 0.00000 `index_qk_proj` LoRA tensors (`FACT-HF-28REPO-AUDIT`).

### What Did NOT Work (revisit when...)

| Attempt | Failure Mode | Revisit When |
|---|---|---|
| Adapting `q_gate_proj` (interleaved Q+gate) for GGUF LoRA | Broke 1-to-1 GGUF LoRA key conversion | Upstream converter explicitly de-interleaves Q and gate |
| Block-diagonal `attn_qkv_gate` LoRA without `2r` scale fold | Runtime LoRA scale silently halved (`alpha / 2r`) | Fold `alpha/r` into `B` and set `alpha_gguf = 2r` |
| Writing native-BF16 `attn_k/v` back as BF16 during re-quant | BF16 RTN lock (`proj_kept` 0.41–0.64) | Promote native-BF16 `attn_k/v` to `F16` (+0 bytes/param) |

---

## 6. What to Check (Executable Gates & Exit Criteria)

1. **Target & device guard:** Call `scripts/rl_runtime_guard.py:check_model_state_and_device(model, expected_device="cuda", train_attn=True, train_mlp=True, forbidden_substrings=("mlp.gate", "experts", "q_gate_proj"))` (matching dot-delimited router segment `mlp.gate`, never dense `mlp.gate_proj` on L0 dense MLP).
2. **GGUF merge survival check:** Run `scripts/verify_pipeline.py:check_merge_survival` on both Hybrid `F16`-body + `F32`-`lm_head` (`min cos_delta >= 0.98`, untouched tensors SHA-256 identical) and Smooth-BF16 re-quant (`proj_kept in [0.90, 1.10]`, native-BF16 `attn_k/v` stored as `F16`).
3. **Binary `GO` exit criteria:** Zero trainable routed experts, zero trainable router params, `embed_tokens.weight.device.type == "cuda"`, and 100% of targeted modules show non-zero `lora_B` gradient at Step 2.

---

## 7. Common Traps & Symptom Hooks

| Trap / Symptom | Root Mechanism | Cheapest Discriminating Probe | Triage Loop Link |
|---|---|---|---|
| `F.embedding` CPU/CUDA device crash on warm-start | `PeftModel.from_pretrained` re-dispatched `embed_tokens` to CPU | Run `check_model_state_and_device(expected_device="cuda")` | [T1_flat_loss_reward.md](../playbooks/triage/T1_flat_loss_reward.md) |
| GGUF LoRA gives half expected behavior on QKV+gate | Unfolded `2r` block-diagonal rank halving `llama.cpp` scale | Compare HF vs GGUF logits (`check_merge_retention`) | [T5_quant_washout.md](../playbooks/triage/T5_quant_washout.md) |
| Compact GGUF splice loses 40–60% on attention K/V | Native-BF16 `attn_k/v` saved back as BF16 (RTN lock) | Check per-tensor `proj_kept` on `attn_k`/`attn_v` | [T5_quant_washout.md](../playbooks/triage/T5_quant_washout.md) |
| KL spikes on MoE RL | Unfrozen routers or sampler-trainer routing flip | Check `lp_gap_mean`; freeze `mlp.gate`; switch to `GSPO` | [T2_kl_spike.md](../playbooks/triage/T2_kl_spike.md) |
