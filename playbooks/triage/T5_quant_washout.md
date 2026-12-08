---
doc_id: triage-t5-quant-washout
tier: T1:UNIV
arch: [ALL]
obj: [MERGE, SERVE]
stage: [DEBUG, MERGE, SERVE]
symptoms: [quant_washout, merge_erasure, proj_kept_drop, bf16_rtn, post_merge_drop, gguf_loss]
last_verified: 2026-12-07
---

# T5: Quantization & BF16 Merge Washout Triage

**Symptom Scope:** Unmerged adapter passes held-out evaluation cleanly, but the merged BF16 / FP8 checkpoint or quantized GGUF (`Q2-Q8`, `IQ*`, `NVFP4`) reverts toward base behavior or loses gain. Measure `|delta| / grid_step` and separate `proj_kept` from `cos_delta` before re-training.

## 1. Visual Debugging Loop

```mermaid
flowchart TD
    S0["Eval Drops Only After Merge or Quant"] --> L0{"L0: Export Parity and Safetensors Keys OK?"}
    L0 -->|"No: Null Config or Key Bug"| F0["Fix adapter_config, Scaling, or Export Bug"]
    F0 --> V0
    L0 -->|"Yes"| L1{"L1: proj_kept in 0.90-1.10 and KL <= 1e-3?"}
    L1 -->|"Pass (Max 1 Hop)"| T7["Not Washout: Route to T7 (If From T7 -> CB)"]
    T7 --> CB
    L1 -->|"Fail: Washout or KL > 1e-3"| L2{"L2: Which Precision Grid Locked Deltas?"}
    L2 -->|"BF16 Target"| F_SR["Replace RTN with BF16 Stochastic Rounding"]
    L2 -->|"Pre-Quantized GGUF or NVFP4"| F_GGUF["Method 1 F16+F32, Method 2 Smooth-BF16, or --lora"]
    L2 -->|"Only Native-BF16 attn_k/v"| F_KV["Store Native-BF16 attn_k/v as F16"]
    F_SR --> V0{"Re-Run Failing Merge Check + Planted-Error"}
    F_GGUF --> V0
    F_KV --> V0
    V0 -->|"Fail (Strike)"| CB
    V0 -->|"Pass"| CB{"Parity Restored? (3-Strike CB)"}
    CB -->|"Resolved"| DONE["Log Fact + G8 Guard -> Ship Artifact"]
    CB -->|"Unresolved (< 3 Misses)"| L0
    CB -->|"3 Misses"| STOP3["CIRCUIT BREAKER: --lora or Escalate Scope"]
```

## 2. Deterministic State-Transition Table

| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |
|---|---|---|---|---|---|
| **S0** | Post-merge or post-quant eval drop | Compare unmerged adapter eval vs merged/quantized eval on same grader | Unmerged clean; merged drops | L0 | Block publish immediately; preserve unmerged adapter |
| **L0** | Export & metadata parity check (`G8`) | Run `check_merge_retention`: inspect `adapter_model.safetensors` norms, tensor count, `base_model_name_or_path`, FP32 parity | Non-zero `lora_B`, exact tensor count, FP32 `max_abs_diff <= 1e-4` | L1 or F0 | Never trust `adapter_config.json` `target_modules` alone |
| **F0** | Export config, rank-doubling, or key bug | Fix `adapter_config.json`, fold fused-projection scale, or repair export path | 1 scoped export fix applied | V0 | Re-verify export parity before merging |
| **L1** | Amplitude vs direction survival check | Run `check_merge_survival` (`mode="hybrid_exact"` for F16+F32, `"stochastic_round"` for BF16 SR, `"smooth_requant"` for Method 2) + 16-row logits KL | `proj_kept in [0.90, 1.10]` (`proj_kept / alpha` for WiSE-FT), `KL <= 1e-3` | L2 or T7 | `hybrid_exact` enforces `min_cos_delta=0.985`; SR/Method 2 default `min_cos_delta=0.05` + KL gate |
| **T7** | `proj_kept` & KL both pass (not washout) | Check cross-file hop counter; if `hops < 1`, route to `playbooks/triage/T7_eval_drop.md` (or `T4` for 4-bit loops) | Cross-file handoff count `<= 1` | CB | Max 1 hop between `T5` and `T7`; on second hop stop at `CB`/`STOP3` |
| **L2** | Identify exact grid-lock failure | Bucket failing tensors by dtype (`BF16`, `Q2-Q8`/`IQ*`, native-BF16 `attn_k/v`) and `\|delta\| / grid_step` | Dominant failing tensor class identified | F_SR, F_GGUF, or F_KV | Never re-train to overcome a merge precision bug |
| **F_SR** | BF16 RTN half-ULP erasure | Replace RTN with `bf16_stochastic_round_merge` (distinct deterministic seed per tensor); stack unmerged PEFT between stages | Per-tensor `proj_kept` in `[0.90, 1.10]` | V0 | BF16 RTN erases 51%-84% of small deltas (`1.5-4e-4` rel norm) |
| **F_GGUF** | On-grid GGUF / NVFP4 washout | Use Method 1 (`F16`-body + `F32`-`lm_head`), Method 2 (Smooth-BF16 FP32 merge + fresh re-quant with `Q8_0` `lm_head`), or runtime `--lora` | `proj_kept in [0.90, 1.10]` within VRAM ceiling | V0 | Never use `Q8_0` `lm_head` on-quant (Method 1 requires `F32` head); never add external dither |
| **F_KV** | Native-BF16 `attn_k` / `attn_v` grid-lock | Inspect GGUF tensor dtypes; cast adapted native-BF16 `attn_k/v` tensors to `F16` (+0 bytes) | `attn_k/v` `proj_kept in [0.96, 1.10]` | V0 | Writing native-BF16 K/V back as BF16 leaves `proj_kept` at 0.41-0.64 |
| **V0** | Post-fix live survival & parity check | Re-run user's failing merge check (`check_merge_survival`, `verify_pipeline.py --trace-dir <dir>`, 16-row logits KL) + planted RTN test (`--self-test` for toolkit sanity only) | Planted RTN bug reads FAIL; user merge export PASS | CB | Failed `V0` counts as 1 strike toward `CB` |
| **CB** | 3-strike circuit breaker & parity check | Run 10-call target-engine morphology pilot + held-out powered eval; track miss/hop count | Resolved -> `DONE`; unresolved `< 3` misses -> `L0` | DONE, L0, or STOP3 | 3 misses or `> 1` cross-file hop -> `STOP3`: ship `--lora` or escalate |
| **DONE** | Merge survival & parity verified | Log root cause into `facts.jsonl` + persist `guard_merge_retention.json` | `proj_kept in [0.90, 1.10]` & held-out parity green | DONE | Cleared to ship merged artifact |
| **STOP3** | 3 consecutive misses or hop cap tripped | Ship unmerged runtime `--lora` if serving stack supports it; else escalate to human to relax VRAM or re-target LoRA | Human decision on deployment target | STOP3 | Do not re-enter `deploy_and_merge_tree.md` without changing constraints |

## 3. One-Variable Fix Protocol (`PREDICT` / `wrong_if`)
- **`PREDICT`:** Exact per-tensor survival jump (e.g., switching BF16 merge from RTN to `bf16_stochastic_round_merge` lifts `proj_kept` from ~0.30 to ~1.00; or writing native-BF16 `attn_k/v` as `F16` lifts K/V `proj_kept` above 0.96 at 0 extra bytes).
- **`wrong_if`:** Exact falsifier (e.g., `proj_kept >= 0.96` and 16-row BF16 logits KL `<= 1e-3`, yet quantized 4-bit eval still drops -> washout is disproved; investigate 4-bit loop morphology in `T4` or eval drift in `T7`).

## 4. Planted-Error Re-Verification, Circuit Breaker & Invariant Ratchet
- **Planted-error check:** Verify `scripts/verify_pipeline.py --self-test` catches `merge_planted_bf16_rtn_washout_bug` and `rtg_G8_planted_rtn_erasure_bug`.
- **3-strike circuit breaker:** If 3 merge/re-quant iterations still fail `proj_kept in [0.90, 1.10]` or held-out parity under the VRAM ceiling (or after 1 cross-playbook handoff with `T7`), halt merged export and ship unmerged runtime `--lora` if supported — otherwise escalate to human sign-off to relax VRAM or re-target LoRA modules.
- **Human stop gate & ratchet:** Changing quantization precision contract or VRAM ceiling requires human sign-off; persist `guard_merge_retention.json` in every release trace dir.
