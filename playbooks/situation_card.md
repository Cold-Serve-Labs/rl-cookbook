---
doc_id: playbook-situation-card
tier: T1:UNIV
arch: [ALL]
obj: [ALL]
stage: [PREFLIGHT, DATA, TRAIN, MERGE, SERVE, EVAL, DEBUG]
last_verified: 2026-12-07
---

# Situation Card — Condition Tagging & Scoped Retrieval

Fill this card **before** touching any hyperparameter, script, or GPU pod. Every unknown field on the card is your **first measurement to take**, never a guess.

## 1. Fill-In Situation Card

```yaml
situation_card:
  # 1. Model & Architecture (pick primary + any structural modifiers)
  base_model: "<org/model-name>"
  arch_tag: "#dense | #moe_shared | #moe_noshared | #deltanet | #looped"
  rlc_arch: "DENSE | MOE_SHARED | MOE_NOSHARED | DELTANET | LOOPED"
  native_bf16_tensors: "<unknown -> inspect checkpoint dtypes first>"

  # 2. Objective & Escalation Tier
  escalation_tier: "E0_RUNTIME | E1_SFT_DISTILL_DPO | E2_RLVR_MULTITURN"
  obj_tag: "#sft | #distill | #dpo | #ftpo | #rlvr | #multiturn"
  rlc_obj: "SFT | DISTILL | DPO | FTPO | RLVR | MULTITURN"
  mode: "standard | reasoning_efficiency"  # "default" is accepted as an alias for "standard"

  # 3. Base Signal & Evaluation Power (measure BEFORE training)
  base_pass1: "<unknown -> measure on frozen base>"
  base_s_of_8_band: "<fraction of prompts in 1-7/8 solve band>"
  heldout_n: "<integer >= 60; >= 120-150 for multi-turn RL>"
  heldout_K: "<integer >= 8-16>"
  approx_mde_pp: "<80%-power MDE = 2.80*SE; 95% CI half-width = 1.96*SE>"
  base_failure_taxonomy: "<syntax/compiler % | arithmetic % | reasoning % | loops %>"

  # 4. Deployment & Precision Constraints
  deploy_tag: "#gguf | #bf16 | #runtime_lora"
  target_precision: "BF16 | FP8 | Q8_0 | Q6_K | Q4_K | IQ4_XS | IQ3_S | NVFP4"
  max_model_gib: "<hard VRAM/RAM ceiling>"
  serving_engine: "llama.cpp | vLLM | SGLang | PyTorch"

  # 5. Compute & Safety Guardrails
  max_pods_per_stage: 1
  cumulative_spend_cap_usd: "<hard cap>"
  mutable_paths: "<exact training/config paths>"
  immutable_paths: "<eval suite, verifier, held-out prompts, kill rules>"
```

**Emitted Tag Line (paste into run notes & handback):**
`TAGS: <#arch_tag> <#obj_tag> <#deploy_tag> [optional: #reasoning_efficiency #long_context #quant_serving]`

## 2. Architecture Tag -> `rlc.py` & Architecture Diff Mapping

| Condition Tag | `--arch` Flag | Open Architecture Diff (Max 1-2 Files) | Mandatory Structural Watch-Out |
|---|---|---|---|
| `#dense` | `DENSE` | `architectures/dense.md` | Standard all-linear LoRA; watch `Adam eps` on `lm_head` |
| `#moe_shared` | `MOE_SHARED` | `architectures/moe_shared_expert.md` | Target `full_attn + linear_attn + shared_expert`; freeze router + routed experts |
| `#moe_noshared` | `MOE_NOSHARED` | `architectures/moe_no_shared_expert.md` | `attn`-only for standalone GGUF; `attn+MLP` needs runtime `--lora` |
| `#deltanet` | `DELTANET` | `architectures/hybrid_linear_attn.md` | `microbatch=1` unpadded unless packing tested; freeze `A_log`/`dt_bias`/`conv1d`; 0.5x LR |
| `#looped` | `LOOPED` | `architectures/looped_core.md` | Track looped-core `\|\|dW\|\|^2` fraction; isolate stylistic edits to post-loop coda |

## 3. Objective & Deployment Tag -> `rlc.py` & Textbook Mapping

| Condition Tag | `--obj` Flag | Primary Core Chapter | First Playbook / Skill |
|---|---|---|---|
| `#sft` | `SFT` | `core/02_sft_and_distillation.md` | `skills/rl-preflight/SKILL.md` |
| `#distill` | `DISTILL` | `core/02_sft_and_distillation.md` | `playbooks/method_selector.md` (30-task teacher gate) |
| `#dpo` | `DPO` | `core/03_preference_and_dpo.md` | `skills/rl-preflight/SKILL.md` (span mask + EOS check) |
| `#ftpo` | `FTPO` | `core/03_preference_and_dpo.md` | `skills/rl-preflight/SKILL.md` (`Adam eps=1e-4` check) |
| `#rlvr` | `RLVR` | `core/04_rlvr_and_multiturn.md` | `skills/rl-preflight/SKILL.md` (3^G + stub EV + trunc) |
| `#multiturn` | `MULTITURN` | `core/04_rlvr_and_multiturn.md` | `playbooks/method_selector.md` (per-turn credit + `stderr` mask) |
| `#gguf` | `MERGE` | `core/05_merging_and_precision.md` | `playbooks/deploy_and_merge_tree.md` + `skills/rl-merge-quant/SKILL.md` |
| `#bf16` | `MERGE` | `core/05_merging_and_precision.md` | `skills/rl-merge-quant/SKILL.md` (BF16 SR + `proj_kept`) |
| `#runtime_lora` | `SERVE` | `core/05_merging_and_precision.md` | `playbooks/deploy_and_merge_tree.md` (parity + morphology) |

## 4. Direct `rlc.py` Scoped Queries From Your Tags

Run these exact bounded queries right after filling the card (replaces scanning whole directories):

```bash
# 1. Ensure local SQLite FTS5 DB is fresh
python3 scripts/rlc.py build

# 2. Retrieve scoped L1/L2 rules & hyperparams for your (arch, obj)
python3 scripts/rlc.py search "lr target mask replay" --arch <RLC_ARCH> --obj <RLC_OBJ> --layer L1,L2 --max-bytes 4000

# 3. Retrieve active kill predicates for your scope
python3 scripts/rlc.py search "kill abort" --arch <RLC_ARCH> --obj <RLC_OBJ> --layer L1 --max-bytes 4000

# 4. Inspect pre-built compact indices if exploring
# queries/by-architecture.md · queries/by-objective.md · queries/by-symptom.md
```

## 5. Unknown-Field Resolution Protocol
- **Base `Pass@1` or `s/8` unknown:** Run 8-sample screening on frozen base first (never 4 samples; a true `p = 0.8` prompt hits 4/4 roughly 41% of the time).
- **Failure taxonomy unknown:** `LOOK` at 10-20 raw failing base outputs before choosing between `E0` runtime, `E1` SFT/DPO, and `E2` RL.
- **Target precision morphology unknown:** Run a 10-call pilot directly on the deployment engine/quant before designing anti-loop detectors.
- **Held-out MDE unknown:** Measure base variance across `n` tasks with `K >= 8`; if MDE exceeds your expected lift, expand the suite or switch from sparse RL to dense OPD/SDFT.
