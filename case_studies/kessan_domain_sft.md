---
doc_id: case-study-kessan-domain-sft
tier: T3:RUN
arch: [MOE_SHARED]
obj: [SFT, SERVE, EVAL]
stage: [DATA, TRAIN, SERVE, EVAL]
last_verified: 2026-12-07
---

# Case Study — Clean-Room Domain SFT & Typed Calculators (`Kessan-15B` & `Kessan-Tax`)

> **Non-normative Tier 3 (`T3:RUN`) empirical dossier.** Universal SFT/eval rules live in `core/01` and `core/02`; shared-expert MoE targeting diffs live in `architectures/moe_shared_expert.md`.

**Base Model:** `MiniCPM5-15B-A2.5B` (15B total; 2.5B active MoE with Layer-0 dense MLP, 27 shared experts, and fused interleaved `q_gate_proj` attention; tokenizer `vocab = 130,560`).
**Domains:** Japanese EDINET annual financial filings (`Kessan-15B`) and Japanese personal income tax compliance & multi-receipt ledgers (`Kessan-Tax`).

---

<a id="typed-calculators"></a>
## 1. Typed Domain Calculators vs. Mental Math & Freeform Python (`n=37`)

Weight-training a 2.5B-active MoE on multi-digit financial arithmetic hit a hard capacity ceiling (`FACT-MODALITY-TYPED-TOOL`):
- **Standalone mental math:** Plateaued at **40–46% strict accuracy** (`0/5` on 5-year DCF with assumptions; `3/12` on all-5 valuation multiples) due to decimal shifts and inverted divisions.
- **Freeform Python tool (`run_python_math`, `max_rounds=1`):** Scored only **12/37 (32.4%)** because 11-digit zero typos and syntax errors cut off Turn-2 recovery.
- **Typed domain MCP calculators (`calc_edinet_metrics`, `calc_dcf_5y`, `max_rounds=3`):** Accepting raw comma-formatted filing strings directly lifted the identical 37-item hard-quant suite to **27/37 (73.0%) strict / 29/37 (78.4%) numeric**, with **0 tool errors across 34/37 zero-shot calls** (`5Y DCF: 0/5 -> 5/5`, `EN NCAV: 4/5 -> 5/5`, `all-5 multiples: 3/12 -> 9/12` strict / `10/12` numeric).
- **Unit-mismatch trap (`n=20` vs `n=50`):** Attaching a hardcoded `億円` (100M JPY) filing calculator to `百万円` (1M JPY) `JFinQA` reading questions triggered unwanted unit conversions, dropping accuracy to **12/20 (60.0%)** vs **44/50 (88.0%)** standalone (and 34/40 = 85.0% on the paired `JFinQA` split). Tools must be routed strictly by domain unit profile.

---

<a id="domain-sft-pitfalls"></a>
## 2. Non-Expert Targeting & Four Audited Domain-SFT Pitfalls

### Training Footprint & Exact Target Selection
- **Target set (`168` unsplit non-expert modules, 8.63M params = 0.0575% of total):** `k_proj`, `v_proj`, `o_proj` attention + Layer-0 dense MLP + all 27 shared experts.
- **Frozen:** All routed MoE experts, `lm_head`, and **`q_gate_proj`** (`MiniCPM5MoeAttention` fuses interleaved Q+gate; adapting `q_gate_proj` breaks 1-to-1 GGUF LoRA conversion).
- **Hardware & artifact:** 1x A100-SXM4-80GB in BF16 (`r=16, alpha=32, lr=6.5e-5, grad_accum=8`, 37.3–43.8 GB peak VRAM), exporting cleanly to a **16.48 MB** runtime GGUF LoRA.

### Four Pitfalls Caught by Audits

| Pitfall | Measured Defect | Verified Clean-Room Fix |
|---|---|---|
| **Boilerplate template SFT** | 1 fixed fraud string (60 rows) and 2 fixed earnings tails (120 rows) caused 10/10 regurgitation and erased detection of real one-off `特別利益` items. | Generate varied filing-grounded rationales; audit `<think>` and `<answer>` for digit/inequality slips (`上回る`/`下回る`). |
| **Mid-JSON string slicing** | Raw EDINET slicing (`summary[:1600]`, `pl[:900]`, `bs[:1000]`) severed net-income and cash-flow fields mid-JSON. | Extract clean deterministic multi-year structured tables before prompting. |
| **Hidden sequence-length drops** | At `max_len = 4608`, the real `MiniCPM5` tokenizer silently skipped **19/316 train** and **2/42 val** multi-turn receipt chains (max length 6,499 tokens). | Audit tokenized lengths under the exact target tokenizer and raise `--max-len 7168` (0 skipped). |
| **Special-token tool stripping & language drag** | Token IDs 18–21 (`<function`, `</function>`, `<param`, `</param>`) are flagged `special: true`, so `skip_special_tokens=True` stripped XML tool tags; Japanese `<tool_response>` JSON dragged English turns back into Japanese (20.0–53.3% accuracy). | Decode with `skip_special_tokens=False` (and parse both raw/stripped XML in wrappers); add `language="en"` to all 7 MCP tools (lifting English slice to 86.7–100.0%). |

---

<a id="clean-room-results"></a>
## 3. Clean-Room Measured Progression (`FACT-DOMAIN-SFT-CLEANROOM`)

### `Kessan-15B` (Financial QA & Tooling)
- **Full 50-question Japanese Financial QA suite (`n=50, K=1`):** **44/50 (88.0%)** standalone, 0/50 Chinese character leaks.
- **Paired `JFinQA` A/B split (`n=40, K=1`):**
  - Base: `31/40` (77.5% overall; 67.9% numeric; 794.1 avg tokens; 2/40 CN leaks).
  - Clean-room Pass-2 SFT: **34/40 (85.0%, +7.5 pp; 78.6% numeric, +10.7 pp; 172.3 avg tokens = 4.6x leaner; 0/40 CN leaks)**.
- **Tool smoke (`n=6`):** 6/6 pass, latency `24.8s -> 9.5s` (2.6x faster).

### `Kessan-Tax` (100-Item Tax Compliance & Multi-Receipt Ledgers)
- **BF16 progression (`n=100, K=1` frozen scorer):** `64/100 -> 83/100` (87 audited) -> `90/100` (91 audited) -> **94/100 (94.0%)** policy-aligned:
  - English foreign-resident slice: `20.0% -> 53.3% -> 86.7% -> 100.0%` after `language="en"` tool responses.
  - *Furusato-nozei* / side-income slice: 100.0%; withholding-tax calculation slice: 96.0%; 0/100 true PII leaks.
  - Multi-receipt ledger suite (`n=12`): **12/12 exact** in BF16 (including a 42-receipt multi-turn chain).
- **Deployed quantized package (`Q4_K_M` + 16.48 MB GGUF LoRA + tax calculators):** **93/100 frozen / 95/100 (95.0%) audited** on the 100-item suite, and **11/12 (91.7%)** on the multi-receipt ledger suite.
