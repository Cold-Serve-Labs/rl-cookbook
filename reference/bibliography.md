# Bibliography — Primary Papers & Technical References

Every `arXiv:XXXX.XXXXX` cited across `core/`, `architectures/`, `playbooks/`, `case_studies/`, `ops/`, and `reference/` is listed below. Column `Verified` uses strict `true|false` status:
- **`true` (Section 1, 36 papers):** Citation ID, title, and authors cross-checked against primary arXiv/conference records.
- **`false` (Section 2, 14 preprints):** Retained from working notes pending external metadata verification; **not valid as sole normative evidence** and caveated inline where cited.

## 1. Verified Primary Papers (`Verified: true`)

| arXiv ID | Title | Authors | Date | Verified | Rule IDs |
|---|---|---|---|---|---|
| arXiv:2109.01903 | Robust Fine-Tuning of Zero-Shot Models (WiSE-FT) | Wortsman et al. | 2021-09 | true | RLC-045 |
| arXiv:2212.04089 | Editing Models with Task Arithmetic | Ilharco et al. | 2022-12 | true | RLC-045 |
| arXiv:2306.01708 | TIES-Merging: Resolving Interference When Merging Models | Yadav et al. | 2023-06 | true | RLC-013 |
| arXiv:2306.13649 | On-Policy Distillation of Language Models (GKD) | Agarwal et al. | 2023-06 | true | RLC-013 |
| arXiv:2311.03099 | Language Models are Super Mario: Absorbing Abilities from Homologous Models (DARE) | Yu et al. | 2023-11 | true | RLC-013 |
| arXiv:2401.05605 | Scaling Laws for Forgetting When Fine-Tuning Large Language Models | Kalajdzievski | 2024-01 | true | RLC-012 |
| arXiv:2405.09673 | LoRA Learns Less and Forgets Less | Biderman et al. | 2024-05 | true | RLC-060 |
| arXiv:2407.01906 | Let the Expert Stick to His Last: Expert-Specialized Fine-Tuning (ESFT) | Wang et al. | 2024-07 | true | RLC-061 |
| arXiv:2408.15664 | Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts (bias-based balancing without auxiliary loss interference) | Wang et al. (DeepSeek) | 2024-08 | true | RLC-061 |
| arXiv:2409.12917 | Training Language Models to Self-Correct via Reinforcement Learning (SCoRe) | Kumar et al. (Google DeepMind) | 2024-09 | true | RLC-001, RLC-037 |
| arXiv:2410.02089 | RLEF: Grounding Code LLMs in Execution Feedback with Reinforcement Learning | Gehring et al. | 2024-10 | true | RLC-001, RLC-037 |
| arXiv:2410.06040 | QERA: An Analytical Framework for Quantization Error Reconstruction | Zhang et al. | 2024-10 | true | RLC-041 |
| arXiv:2412.06464 | Gated Delta Networks: Improving Mamba2 with Delta Rule | Yang et al. | 2024-12 | true | RLC-066, RLC-067 |
| arXiv:2412.21187 | Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs | Chen et al. | 2024-12 | true | RLC-036 |
| arXiv:2501.12948 | DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning | DeepSeek-AI | 2025-01 | true | RLC-030 |
| arXiv:2501.17161 | SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training | Chu et al. | 2025-01 | true | RLC-013 |
| arXiv:2501.19393 | s1: Simple Test-Time Scaling (s1K) | Muennighoff et al. | 2025-01 | true | RLC-015 |
| arXiv:2502.03373 | Demystifying Long Chain-of-Thought Reasoning in LLMs | Yeo et al. | 2025-02 | true | RLC-034 |
| arXiv:2502.03387 | LIMO: Less is More for Reasoning | Ye et al. | 2025-02 | true | RLC-015 |
| arXiv:2502.06042 | Scaling Laws for Forgetting during Finetuning with Pretraining Data Injection | Béthune et al. | 2025-02 | true | RLC-012 |
| arXiv:2502.07374 | Long CoT Structure, Not Content (Sky-T1) | Li et al. | 2025-02 | true | RLC-015 |
| arXiv:2502.12143 | Small Models Struggle to Learn from Strong Reasoners (Mix Distillation) | Li et al. | 2025-02 | true | RLC-013 |
| arXiv:2503.01307 | Cognitive Behaviors that Enable Self-Improving Reasoners | Gandhi et al. | 2025-03 | true | RLC-015 |
| arXiv:2503.14476 | DAPO: An Open-Source LLM Reinforcement Learning System at Scale | Yu et al. (ByteDance Seed) | 2025-03 | true | RLC-030, RLC-034 |
| arXiv:2503.16385 | Deconstructing Long Chain-of-Thought (DLCoT) | Luo et al. | 2025-03 | true | RLC-013 |
| arXiv:2503.20783 | Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO) | Liu et al. (Sea AI Lab) | 2025-03 | true | RLC-030, RLC-031 |
| arXiv:2504.05118 | VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Models | Yue et al. (ByteDance Seed) | 2025-04 | true | RLC-030 |
| arXiv:2504.13837 | Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? | Yue et al. | 2025-04 | true | RLC-002 |
| arXiv:2504.14945 | Learning to Reason under Off-Policy Guidance (LUFFY) | Yan et al. | 2025-04 | true | RLC-030 |
| arXiv:2506.13585 | MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention (CISPO) | MiniMax | 2025-06 | true | RLC-030 |
| arXiv:2507.18071 | Group Sequence Policy Optimization (GSPO) | Zheng et al. (Qwen Team) | 2025-07 | true | RLC-038, RLC-064 |
| arXiv:2508.05629 | On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification (DFT) | Wu et al. | 2025-08 | true | RLC-013 |
| arXiv:2509.04259 | RL's Razor: Why Online Reinforcement Learning Forgets Less | Shenfeld et al. | 2025-09 | true | RLC-012, RLC-013 |
| arXiv:2509.08814 | Merge-of-Thought: Multi-Teacher Reasoning Consolidation | Shen et al. | 2025-09 | true | RLC-013 |
| arXiv:2510.15061 | Final-Token Preference Optimization (FTPO / Antislop) | Paech et al. | 2025-10 | true | RLC-024 |
| arXiv:2510.18874 | Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting | Chen et al. | 2025-10 | true | RLC-013 |

## 2. Unverified / Pending-Verification Preprints (`Verified: false` — Caveated Only)

> **Epistemic Caveat:** The 14 entries below carry `Verified: false` (including placeholder author labels where public metadata has not yet been independently cross-checked). Treat all claims citing these IDs as directional literature pointers until verified against primary arXiv records.

| arXiv ID | Title | Authors | Date | Verified | Rule IDs |
|---|---|---|---|---|---|
| arXiv:2512.12895 | Backtrack-Site Overthinking Dynamics in Reasoning LLMs | Pipis et al. | 2025-12 | false | RLC-036 |
| arXiv:2601.19897 | Self-Distillation Enables Continual Learning (SDFT) | Shenfeld et al. | 2026-01 | false | RLC-013, RLC-016 |
| arXiv:2602.12275 | Difficulty-Gated On-Policy Context Distillation (OPCD) | OPCD Authors | 2026-02 | false | RLC-036 |
| arXiv:2603.24044 | MoE-Sieve: Hot-Expert Selective Fine-Tuning for Sparse MoEs | MoE-Sieve Authors | 2026-03 | false | RLC-061 |
| arXiv:2604.13016 | Rethinking On-Policy Distillation: Phenomenology, Mechanism, and Recipe | Li et al. | 2026-04 | false | RLC-013 |
| arXiv:2606.00206 | Unified Backtrack-Site Dynamics of Overthinking and Loops | Meta FAIR | 2026-06 | false | RLC-036 |
| arXiv:2606.13705 | Limits of Repetition-Neuron Sign Inversion in Large Models | Repetition-Neuron Authors | 2026-06 | false | RLC-036 |
| arXiv:2606.16062 | EvilGenie: Verifier Test-Isolation and Reward-Hacking Benchmarks | EvilGenie Authors | 2026-06 | false | RLC-037 |
| arXiv:2609.04098 | Sensitivity Analysis of Gated DeltaNet Continuous-Time Parameters | GDN Sensitivity Authors | 2026-09 | false | RLC-067 |
| arXiv:2609.04526 | Scale-QLoRA: On-Grid Quantization Dead Zones in Adapter Merging | Li et al. | 2026-09 | false | RLC-041 |
| arXiv:2610.24715 | Count-Only / DRY-C Repetition Control Without Math Degradation | DRY-C Authors | 2026-10 | false | RLC-036 |
| arXiv:2611.05919 | Routes of Reasoning: Surgical Expert Router Steering | Routes of Reasoning Authors | 2026-11 | false | RLC-036 |
| arXiv:2611.27148 | Structure Over Scale: Rethinking Adaptation for RLVR (LoRA Rank Collapse) | Kazakov & Javat | 2026-11 | false | RLC-060 |
| arXiv:2612.04220 | StratEdit: Curvature Analysis of Shared Experts in Hybrid Reasoning MoEs | StratEdit Authors | 2026-12 | false | RLC-061 |

## 3. Official Engineering Guides & Technical Essays (Non-arXiv)

- **Thinking Machines Lab — *LoRA Without Regret*** (John Schulman et al., Sept 2025): `https://thinkingmachines.ai/blog/lora/` (Supports `RLC-060`, `RLC-061`)
- **Thinking Machines Lab — *On-Policy Distillation*** (Kevin Lu et al., Oct 2025): `https://thinkingmachines.ai/blog/on-policy-distillation/` (Supports `RLC-013`)
- **Hugging Face Engineering — *Fixing Gradient Accumulation*** (Oct 2024): `https://huggingface.co/blog/gradient_accumulation` (Supports `RLC-010`)
- **Hugging Face PEFT LoRA Developer Guide** (`trainable_token_indices`, `ensure_weight_tying`): `https://huggingface.co/docs/peft/main/en/developer_guides/lora` (Supports `RLC-017`)
- **Google AI Gemma Tuning Documentation**: `https://ai.google.dev/gemma/docs` (Supports `RLC-061`)
