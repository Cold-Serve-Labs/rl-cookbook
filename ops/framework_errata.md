---
doc_id: ops-framework-errata
tier: T4:ENV
arch: [ALL, DELTANET, MOE_SHARED, MOE_NOSHARED]
obj: [OPS, SFT, DPO, RLVR, SERVE, MERGE]
stage: [PREFLIGHT, TRAIN, SERVE, MERGE]
versions: "transformers >= 5.25/5.26, torch==2.6.0+cu124, accelerate >= 1.16, PEFT 2026, vLLM >= 0.18, verl 2026, llama.cpp >= b12973, Tinker SDK 2026"
reverify_by: 2027-03-01
last_verified: 2026-12-07
---

# Ops Errata (`T4:ENV`) — Framework, Kernel & Serving SDK Gotchas

> **Version-pinned Tier 4 (`T4:ENV`) errata (`reverify_by: 2027-03-01`).** Keep framework-specific field names and workarounds quarantined here rather than inside `core/` universal laws.

---

## 1. PyTorch, `transformers` & `PEFT` Errata

1. **`transformers 5.26+` Hub Kernels Crash:** `transformers 5.26.0` defaults `use_kernels=True` when unset, raising publisher-trust errors if `kernels` is installed and `Kernels are not available` if absent.
   - **Fix:** Pass `use_kernels=False` to `AutoModelForCausalLM.from_pretrained(...)` **and** export `USE_HUB_KERNELS=0`.
2. **CUDA Wheel Drift on `pip install`:** Installing `transformers >= 5.25` or `accelerate >= 1.16` on a CUDA 12.4 container silently upgrades `torch` to a `cu132` wheel, crashing with `driver too old (12040)`.
   - **Fix:** Pin `pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0+cu124` *before* installing `transformers`, `peft`, or `accelerate`.
3. **`PeftModel.from_pretrained` CPU Re-Dispatch Crash:** Calling `PeftModel.from_pretrained(model, ckpt)` on a model carrying `hf_device_map` (e.g., CPU-offloaded `PLE` shards) invokes `accelerate.dispatch_model`, silently moving `embed_tokens` onto CPU and crashing `F.embedding`.
   - **Fix:** Attach LoRA via `get_peft_model(...)`, copy warm-start `.lora_{A,B}` weights in-place, and guard with `scripts/rl_runtime_guard.py:check_model_state_and_device(expected_device="cuda")`.
4. **PEFT `modules_to_save` Tied-Embedding Untying:** Passing `modules_to_save=["embed_tokens", "lm_head"]` unties tied embeddings into two full-precision copies. Use `trainable_token_indices` when adding tokens, or isolated `lm_head` LoRA with `Adam(eps=1e-4)` (`RLC-017`, `RLC-024`).

---

<a id="deltanet-packing"></a>
## 2. Gated DeltaNet / Mamba-2 Sequence-Packing Bugs

Confirmed upstream bugs affecting `Qwen3.5` / `Qwen3.8` / `Qwen4` hybrid architectures (`FACT-DELTANET-PACKING-BLEED`, `RLC-066`):
1. **Silent PyTorch fallback bleed (`huggingface/transformers#49472`, `verl#8629`):** When `flash-linear-attention` (`fla`) or `causal-conv1d` falls back to eager PyTorch, `cu_seqlens` / `seq_idx` is silently ignored, leaking recurrent state `S_t` across packed samples with zero warnings.
2. **Multi-row packed crash (`huggingface/transformers#50185`):** `fla` chunkwise DeltaNet kernels require `batch_size == 1` with `cu_seqlens`, crashing standard 2D packed batches (`ValueError: batch size is expected to be 1`).
3. **3D RoPE misdetection (`huggingface/transformers#44910`):** `[3, B, L]` multimodal `position_ids` triggers CUDA illegal memory access under packed-sequence detection.
- **Workaround:** Default to `microbatch = 1` unpadded + token-normalized gradient accumulation unless a Step-0 unit test proves Sample B logits are bit-identical with and without a prepended Sample A on your installed kernel stack.

---

## 3. Serving & Inference Engine Errata (`vLLM`, `llama.cpp`)

1. **`vLLM` `/v1/completions` Special-Token Stripping:** Default `"skip_special_tokens": True` strips `</think>` and XML tool tags (`<function>`, `</function>`), merging thinking prose directly into answers. Always set `"skip_special_tokens": False` (`check_batch_masks`).
2. **`vLLM 0.18+` Custom `LogitsProcessor` Pickling:** Batch `LogitsProcessor` classes must subclass `vllm.v1.worker.gpu.sample.logits_processor.LogitsProcessor` at module top level so EngineCore subprocess pickling succeeds.
3. **`llama.cpp` Runtime Flags & MoE `--lora`:**
   - Mainline `llama.cpp b12973+` natively supports 3D MoE `--lora` via `build_lora_mm_id` (requires exact `general.architecture` match).
   - For fused block-diagonal `attn_qkv_gate` (`qwen4exp`), fold `alpha / r` into `B` and set `alpha_gguf = 2r` so runtime scaling (`alpha / B.ne[0]`) is not silently halved.
   - Verify engine support before trusting CLI flags: `--control-vector` was a silent no-op on `Inkling-2-Mini` (`0` calls to `build_cvec`), and `--cfg-negative-prompt` was removed upstream (`llama.cpp#10774`).

---

## 4. Hosted LoRA RL API Errata (e.g., Tinker SDK)

1. **Misleading `adapter_config.json`:** Hosted LoRA APIs can write `"target_modules": "all-linear"` even when `train_mlp=False`. Always inspect actual `adapter_model.safetensors` keys and tensor norms and rewrite `target_modules` accurately before publishing (`RLC-046`).
2. **Fixed-Seed Duplicate Rollouts:** Calling `sample(num_samples=K, seed=S)` returns `K` byte-identical clones (`unique = 1/K`). Omit `seed` or issue `K` calls with `num_samples=1` and distinct seeds `S + k`, guarded by `check_rollout_diversity(min_uniq=2)`.
3. **Telemetry Traps (Prompt-Zeroed KL & Echoed Logprobs):** Passing `logprobs = [0.0]*n_p` on prompt tokens poisons server-reported PPO KL/clip metrics (`0.40` fake KL, `9.4%` fake clip), and reading echoed `loss_fn_outputs["logprobs"]` hides true drift behind fake `lp_gap = 0`. Measure completion-only `lp_gap` via explicit `forward()` (`check_lp_gap`).
4. **RPC Retries & Release Exports:** Never wrap `sample` / `forward_backward` / `optim_step` in custom client-side retry/timeout loops (risks duplicate `optim_step` updates and queue drops — rely on SDK internal retries). Never ship solely from `sampler_weights/`; always persist full release state/weights via the SDK's full-state export API before teardown.
