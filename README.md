![Cold-Serve Labs RL Cookbook](assets/rl_cookbook_hf_banner.png)

# Cold-Serve Labs RL Cookbook (v2)

Both a first-principles post-training textbook (SFT, distillation, DPO, RLVR, quantization/merging) and a drop-in executable agent-skill kit backed by a local SQLite FTS5 L0-L3 memory database and a 76-bug runtime ledger (54 guarded / 22 manual-audit or external).

## Quickstart

### For AI Coding Agents (Point Here and Run)
1. Load [`SKILL.md`](SKILL.md) (or paste [`PROMPT.md`](PROMPT.md) into any harness: Claude Code, Codex, Gemini CLI, Cursor, Pi).
2. Build the local L0-L3 SQLite FTS5 memory index and verify all executable guards before touching trainer code:
   ```bash
   python3 scripts/rlc.py build
   python3 scripts/verify_pipeline.py --self-test
   python3 scripts/rl_runtime_guard.py --verify-ledger
   ```
3. Fill [`playbooks/situation_card.md`](playbooks/situation_card.md), then retrieve only scoped rules for your `(arch, obj, stage)`:
   ```bash
   python3 scripts/rlc.py search "lora target" --arch MOE_SHARED --obj RLVR --layer L1,L2 --max-bytes 4000
   ```

### For Humans (1-2 Hop Router)

#### Route by Task Phase
| You Are About To... | Open First (How-To) | Deep Law (Textbook) | Executable Gate |
|---|---|---|---|
| Decide tool vs SFT vs DPO vs RL | [method_selector.md](playbooks/method_selector.md) | [01_modality_gate_and_eval.md](core/01_modality_gate_and_eval.md) | `scripts/rl_runtime_guard.py` G6 |
| Design SFT / DFT / OPD / SDFT | [situation_card.md](playbooks/situation_card.md) | [02_sft_and_distillation.md](core/02_sft_and_distillation.md) | `scripts/verify_pipeline.py` GA + replay |
| Design LN-DPO / span DPO / FTPO | [method_selector.md](playbooks/method_selector.md) | [03_preference_and_dpo.md](core/03_preference_and_dpo.md) | `scripts/verify_pipeline.py` DPO mask |
| Design GRPO / DAPO / GSPO / multi-turn | [rl-preflight/SKILL.md](skills/rl-preflight/SKILL.md) | [04_rlvr_and_multiturn.md](core/04_rlvr_and_multiturn.md) | `scripts/verify_pipeline.py` 3^G + EV |
| Audit pre-launch (`P0-P2`) | [rl-preflight/SKILL.md](skills/rl-preflight/SKILL.md) | [06_preflight_and_kill_gates.md](core/06_preflight_and_kill_gates.md) | `scripts/verify_pipeline.py --trace-dir` |
| Merge LoRA or ship BF16 / GGUF | [deploy_and_merge_tree.md](playbooks/deploy_and_merge_tree.md) | [05_merging_and_precision.md](core/05_merging_and_precision.md) | `scripts/verify_pipeline.py` `proj_kept` |

#### Route by Failure Symptom (`scripts/rlc.py triage --symptom <S>`)
| Observed Symptom | Jump Directly To | First Automated Command |
|---|---|---|
| Any anomaly / kill-rule abort | [00_master_triage_loop.md](playbooks/triage/00_master_triage_loop.md) | `python3 scripts/inspect_run.py --run-dir <dir>` |
| Flat loss, flat reward, or frozen weights | [T1_flat_loss_reward.md](playbooks/triage/T1_flat_loss_reward.md) | `python3 scripts/rlc.py triage --symptom flat_reward` |
| KL spike, NaN loss, or IS blowup | [T2_kl_spike.md](playbooks/triage/T2_kl_spike.md) | `python3 scripts/rlc.py triage --symptom kl_spike` |
| Reasoning collapse or missing think tags | [T3_reasoning_collapse.md](playbooks/triage/T3_reasoning_collapse.md) | `python3 scripts/rlc.py triage --symptom reasoning_collapse` |
| Loops, rumination, or `max_tokens` cutoffs | [T4_loops_and_cutoffs.md](playbooks/triage/T4_loops_and_cutoffs.md) | `python3 scripts/rlc.py triage --symptom loops` |
| Adapter vanishes after BF16 / GGUF merge | [T5_quant_washout.md](playbooks/triage/T5_quant_washout.md) | `python3 scripts/rlc.py triage --symptom quant_washout` |
| Train reward rises while held-out stalls | [T6_reward_hack.md](playbooks/triage/T6_reward_hack.md) | `python3 scripts/rlc.py triage --symptom reward_hack` |
| Held-out eval drop or capability forgetting | [T7_eval_drop.md](playbooks/triage/T7_eval_drop.md) | `python3 scripts/rlc.py triage --symptom eval_drop` |

#### Route by Model Architecture (Diffs Against `core/`)
| Architecture Class | Scope Tag | Open Architecture Diff |
|---|---|---|
| Standard dense transformer | `DENSE` | [architectures/dense.md](architectures/dense.md) |
| MoE with always-on shared expert | `MOE_SHARED` | [architectures/moe_shared_expert.md](architectures/moe_shared_expert.md) |
| Sparse MoE without shared expert | `MOE_NOSHARED` | [architectures/moe_no_shared_expert.md](architectures/moe_no_shared_expert.md) |
| Hybrid linear attention (DeltaNet / Mamba-2) | `DELTANET` | [architectures/hybrid_linear_attn.md](architectures/hybrid_linear_attn.md) |
| Weight-tied looped-core transformer | `LOOPED` | [architectures/looped_core.md](architectures/looped_core.md) |

## Repository Map (4-Tier Quarantine)
- **L3 Core Mental Model:** [`00_mental_model.md`](00_mental_model.md) (5 unifying laws Law 1-Law 5 & scope legend) + [`SKILL.md`](SKILL.md).
- **L2 Executable Playbooks & Skills:** `skills/{rl-preflight,rl-debug,rl-merge-quant}/SKILL.md` + `playbooks/` + `playbooks/triage/T1..T7`.
- **Tier 1 (`core/`) & Tier 2 (`architectures/`):** Universal laws isolated from architecture diffs (zero lab run logs in `core/`).
- **L1 Reference Ledger (`reference/`):** Single source of truth (`rules.yaml`, `hyperparams.yaml`, `kill_rules.yaml`, `facts.jsonl`, `bugs.jsonl`, `glossary.md`, `bibliography.md`).
- **L0 Evidence & Ops (`case_studies/`, `ops/`):** Non-normative dated project dossiers and version-pinned framework errata with expiry dates.
- **Zero-Dependency CLI & Guards (`scripts/`):** `rlc.py` (FTS5 DB + 16-rule CI linter), `verify_pipeline.py`, `rl_runtime_guard.py`, `inspect_run.py`.

## Key Empirical Figures
| Figure | Summary |
|---|---|
| ![Universal Quantization Washout](assets/fig01_moe_quant_washout.png) | **Figure 1 ([`core/05`](core/05_merging_and_precision.md)):** Universal `Delta / grid_step` quantization washout (`Q8_0`/`NVFP4` amplitude & directional loss) and Hybrid `F16`-body + `F32`-`lm_head` recovery. |
| ![BF16 RTN vs Stochastic Rounding](assets/fig02_bf16_rtn_vs_sr.png) | **Figure 2 ([`core/05`](core/05_merging_and_precision.md)):** BF16 Round-to-Nearest erasure vs unbiased Stochastic Rounding (`0.994-1.002` `proj_kept`) and smooth-BF16 GGUF splicing. |
| ![28-Repo HF Weight-Diff Map](assets/fig03_28repo_hf_weight_diff_map.png) | **Figure 3 ([`case_studies/hf_28repo_weight_diff_audit.md`](case_studies/hf_28repo_weight_diff_audit.md)):** HTTP-Range safetensors audit across 28 public Hugging Face checkpoints showing trained vs frozen module families. |

## Scope & Validation
- **What this is:** An evidence-tagged post-training engineering handbook, scoped decision registry, and fail-closed verification toolkit.
- **What this is not:** A single-SDK tutorial, a chronological lab diary, or un-scoped magic hyperparameters.
- **Requirements & Validation:** Python `>= 3.10` (zero external dependencies for `scripts/`). Verify locally: `python3 scripts/rlc.py build && python3 scripts/rlc.py lint --strict && python3 -m pytest -q tests/` (`--verify-ledger` audits `bugs.jsonl` schema and `check_fn`/`test_id` registration; `--self-test` and `pytest` execute the planted-bug replays).
- **Security Boundary (`--trace-dir`):** Run `verify_pipeline.py --trace-dir <dir>` only on trusted local trace directories; dynamic `bundle_entrypoint` import from `guard_remote_env.json` is blocked by default and requires explicit `--allow-bundle-import`.
- **Governance & License:** Rules enforced per [`WRITING_RULES.md`](WRITING_RULES.md). Code, skills & embedded code snippets: Apache-2.0 ([`LICENSE-APACHE`](LICENSE-APACHE)); prose & figures: CC-BY-4.0 ([`LICENSE`](LICENSE)).
