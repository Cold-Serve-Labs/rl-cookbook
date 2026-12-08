"""End-to-end tests for scripts/rlc.py (SQLite FTS5 L0-L3 DB, CLI queries, and CI lint rules R01..R16).

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import rlc  # noqa: E402


def _run_rlc(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "rlc.py"), "--root", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _make_valid_repo(root: Path) -> Path:
    """Create a complete, realistic, strictly valid mini RL Cookbook v2 repository in `root`."""
    for rel in (
        "core",
        "architectures",
        "playbooks/triage",
        "case_studies",
        "ops",
        "reference",
        "skills/rl-preflight",
        "skills/evals",
        "scripts",
        "tests",
    ):
        (root / rel).mkdir(parents=True, exist_ok=True)

    # Link/copy real executable scripts + guard test file so R08 and --verify-ledger verify live code
    for sname in ("verify_pipeline.py", "rl_runtime_guard.py", "inspect_run.py", "rlc.py"):
        (root / "scripts" / sname).write_text((SCRIPTS_DIR / sname).read_text(encoding="utf-8"), encoding="utf-8")
    (root / "tests" / "test_rl_runtime_guard.py").write_text(
        (REPO_ROOT / "tests" / "test_rl_runtime_guard.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    (root / "README.md").write_text(
        "# RL Cookbook v2 Mini Fixture\n\n"
        "- Start with `SKILL.md` for agents or `00_mental_model.md` for humans.\n"
        "- Run `python3 scripts/verify_pipeline.py --self-test` before launch.\n",
        encoding="utf-8",
    )

    (root / "SKILL.md").write_text(
        "---\n"
        "doc_id: root-skill\n"
        "tier: T1:UNIV\n"
        "arch: [ALL]\n"
        "obj: [ALL]\n"
        "stage: [PREFLIGHT, TRAIN, DEBUG]\n"
        "---\n\n"
        "# RL Cookbook Agent Entry Point\n\n"
        "- Use when planning, auditing, or debugging post-training runs.\n"
        "- Run `scripts/rlc.py search` before editing trainer code.\n",
        encoding="utf-8",
    )

    (root / "00_mental_model.md").write_text(
        "---\n"
        "doc_id: mental-model\n"
        "tier: T1:UNIV\n"
        "arch: [ALL]\n"
        "obj: [ALL]\n"
        "stage: [PREFLIGHT, TRAIN]\n"
        "---\n\n"
        "# Five Unifying Post-Training Laws\n\n"
        "- Law L1: Measure signal-to-quantization-grid ratio before merging adapters.\n",
        encoding="utf-8",
    )

    (root / "skills" / "rl-preflight" / "SKILL.md").write_text(
        "---\n"
        "doc_id: skill-rl-preflight\n"
        "tier: T1:UNIV\n"
        "arch: [ALL]\n"
        "obj: [ALL]\n"
        "stage: [PREFLIGHT]\n"
        "---\n\n"
        "# Preflight Gate P0-P2\n\n"
        "- Execute P0 invariants via `scripts/verify_pipeline.py` before paid compute.\n",
        encoding="utf-8",
    )

    (root / "skills" / "evals" / "evals.json").write_text(
        json.dumps(
            {
                "evals": [
                    {"skill": "rl-preflight", "prompt": "Check P0 invariants before GRPO launch", "should_trigger": True},
                    {"skill": "rl-preflight", "prompt": "Audit 2-step smoke trace for DPO", "should_trigger": True},
                    {"skill": "rl-preflight", "prompt": "Verify LoRA merge retention gate", "should_trigger": True},
                    {"skill": "rl-preflight", "prompt": "Write a CSS grid layout", "should_trigger": False},
                    {"skill": "rl-preflight", "prompt": "Summarize quarterly sales CSV", "should_trigger": False},
                ]
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    (root / "core" / "05_merging_and_precision.md").write_text(
        "---\n"
        "doc_id: core-05-merging-precision\n"
        "tier: T1:UNIV\n"
        "arch: [ALL]\n"
        "obj: [MERGE]\n"
        "stage: [MERGE]\n"
        "preconditions: [\"Base weights and adapter deltas accessible\"]\n"
        "last_verified: 2026-12-07\n"
        "---\n\n"
        "## 1. Crux & Routing\n"
        "- **Crux:** Preserve small adapter deltas across BF16 merges and re-quantization.\n"
        "- **Read when:** Merging LoRA adapters into BF16 or low-bit weights.\n"
        "- **Skip when:** Serving unmerged FP16 adapters directly.\n"
        "- **Rule IDs:** `RLC-050`, `RLC-051`.\n\n"
        "## 2. Mental Model & Invariants\n"
        "- Round-to-nearest BF16 erases sub-ULP deltas; stochastic rounding stays unbiased (arXiv:2501.01234).\n"
        "- Measure `proj_kept` separately from `cos_delta` over adapted tensors.\n\n"
        "## 3. Decision Flowchart / Table\n"
        "| Delta Ratio | Precision | Action |\n"
        "|---|---|---|\n"
        "| Small delta | BF16 | Use stochastic rounding merge |\n\n"
        "## 4. What to Do\n"
        "- Apply `RLC-050` stochastic rounding merge and verify survival with `scripts/verify_pipeline.py`.\n"
        "- Apply `RLC-051` manual audit of adapter config metadata.\n\n"
        "## 5. What NOT to Do\n"
        "- Do not merge small-magnitude adapters with round-to-nearest BF16 without retention checks.\n\n"
        "### What Did NOT Work (revisit when...)\n"
        "| Attempt | Failure Mode | Revisit When |\n"
        "|---|---|---|\n"
        "| Direct RTN merge | Erased majority of small deltas | Delta exceeds two ULP across adapted weights |\n\n"
        "## 6. What to Check\n"
        "- Run `python3 scripts/verify_pipeline.py --self-test` and verify `proj_kept` exceeds threshold.\n\n"
        "## 7. Common Traps & Symptom Hooks\n"
        "| Trap / Symptom | Root Mechanism | Cheapest Probe | Triage Loop Link |\n"
        "|---|---|---|---|\n"
        "| Adapter vanishes after merge | BF16 RTN grid lock | Measure `proj_kept` | [T5](../playbooks/triage/T5_quant_washout.md) |\n",
        encoding="utf-8",
    )

    (root / "architectures" / "moe_shared_expert.md").write_text(
        "---\n"
        "doc_id: arch-moe-shared\n"
        "tier: T2:ARCH\n"
        "arch: [MOE_SHARED]\n"
        "obj: [SFT, RLVR]\n"
        "stage: [TRAIN]\n"
        "preconditions: [\"Model exposes separate shared expert and router weights\"]\n"
        "last_verified: 2026-12-07\n"
        "---\n\n"
        "## 1. Crux & Routing\n"
        "- **Crux:** Keep MoE router stable while adapting attention and shared experts.\n\n"
        "## 2. Mental Model & Invariants\n"
        "- Unfrozen routers destabilize expert routing entropy under sparse updates.\n\n"
        "## 3. Decision Flowchart / Table\n"
        "| Component | Trainable | Note |\n"
        "|---|---|---|\n"
        "| Router gate | No | Freeze to preserve routing balance |\n\n"
        "## 4. What to Do\n"
        "- Follow `RLC-050` when merging MoE adapters into BF16.\n\n"
        "## 5. What NOT to Do\n"
        "- Do not unfreeze router gates during low-sample RLVR.\n\n"
        "### What Did NOT Work (revisit when...)\n"
        "| Attempt | Outcome | Revisit When |\n"
        "|---|---|---|\n"
        "| High LR on routed experts | Routing collapse | Large balanced RL batch available |\n\n"
        "## 6. What to Check\n"
        "- Assert router tensors have `requires_grad=False` via `scripts/rl_runtime_guard.py`.\n\n"
        "## 7. Common Traps & Symptom Hooks\n"
        "| Trap | Mechanism | Probe | Triage |\n"
        "|---|---|---|---|\n"
        "| Merge washout | Sparse expert delta below ULP | Check `proj_kept` | [T5](../playbooks/triage/T5_quant_washout.md) |\n",
        encoding="utf-8",
    )

    (root / "playbooks" / "triage" / "T5_quant_washout.md").write_text(
        "---\n"
        "doc_id: triage-t5-quant-washout\n"
        "tier: T1:UNIV\n"
        "arch: [ALL]\n"
        "obj: [MERGE]\n"
        "stage: [DEBUG, MERGE]\n"
        "symptoms: [washout, merge_erasure, proj_kept_drop]\n"
        "---\n\n"
        "# T5: Quantization & Merge Washout Triage\n\n"
        '<a id="washout"></a>\n\n'
        "```mermaid\n"
        "flowchart TD\n"
        '    S0["Eval drops after merge"] --> L0{"L0: Export parity ok?"}\n'
        '    L0 -->|"No"| F0["Fix adapter scale or export bug"]\n'
        '    L0 -->|"Yes"| L1{"L1: proj_kept >= 0.90?"}\n'
        '    L1 -->|"No"| F1["Switch merge to BF16 stochastic rounding"]\n'
        '    L1 -->|"Yes"| DONE["Escalate to L6 held-out eval audit"]\n'
        "```\n\n"
        "| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |\n"
        "|---|---|---|---|---|---|\n"
        "| S0 | Post-merge eval drop | Run `scripts/verify_pipeline.py` | Exit code zero | L0 | Halt publish |\n"
        "| L0 | Export mismatch | Compare FP32 vs exported logits | `max_abs_diff` below tol | L1 | Fix export |\n"
        "| L1 | Grid-lock erasure | Compute `proj_kept` | Above retention floor | DONE | Re-merge with SR |\n",
        encoding="utf-8",
    )

    (root / "case_studies" / "bf16_merge_study.md").write_text(
        "---\n"
        "doc_id: case-study-bf16-merge\n"
        "tier: T3:RUN\n"
        "arch: [MOE_SHARED]\n"
        "obj: [MERGE]\n"
        "stage: [MERGE]\n"
        "---\n\n"
        "# BF16 Stochastic Rounding Merge Case Study\n\n"
        "Measured across forty tensors: stochastic rounding preserved full projection retention.\n",
        encoding="utf-8",
    )

    (root / "ops" / "framework_errata.md").write_text(
        "---\n"
        "doc_id: ops-framework-errata\n"
        "tier: T4:ENV\n"
        "arch: [ALL]\n"
        "obj: [SERVE, OPS]\n"
        "stage: [SERVE]\n"
        "versions: \"vLLM >= 0.8, transformers >= 4.48\"\n"
        "reverify_by: 2027-06-01\n"
        "---\n\n"
        "# Serving & Framework Errata\n\n"
        "- Always set `skip_special_tokens=False` on completion endpoints when reasoning tags are parsed.\n",
        encoding="utf-8",
    )

    facts_rows = [
        {
            "id": "FACT-OLD-RETRACTED-01",
            "claim": "Standard RTN BF16 merge always preserves small LoRA deltas",
            "tier": "T1:UNIV",
            "arch": ["ALL"],
            "obj": ["MERGE"],
            "basis": "RETRACTED",
            "n": 1,
            "K": 1,
            "ci95": None,
            "confounded": False,
            "strength": "retracted",
            "source": "case_studies/bf16_merge_study.md",
            "date": "2026-12-01",
            "wrong_if": "Superseded by stochastic rounding measurement",
            "supersedes": None,
        },
        {
            "id": "FACT-BF16-SR-01",
            "claim": "BF16 stochastic rounding retains near-unity proj_kept vs RTN washout on small LoRA deltas",
            "tier": "T1:UNIV",
            "arch": ["ALL"],
            "obj": ["MERGE"],
            "basis": "MEASURED",
            "n": 40,
            "K": 1,
            "ci95": [0.99, 1.01],
            "confounded": False,
            "strength": "strong",
            "source": "case_studies/bf16_merge_study.md",
            "date": "2026-12-06",
            "wrong_if": "Per-element delta exceeds 2x BF16 ULP across >95% of adapted weights",
            "supersedes": "FACT-OLD-RETRACTED-01",
        },
        {
            "id": "FACT-PILOT-01",
            "claim": "Directional signal suggests conservative LR stabilizes sparse MoE updates",
            "tier": "T2:ARCH",
            "arch": ["MOE_SHARED"],
            "obj": ["RLVR"],
            "basis": "PILOT",
            "n": 12,
            "K": 1,
            "ci95": None,
            "confounded": False,
            "strength": "directional",
            "source": "case_studies/bf16_merge_study.md",
            "date": "2026-12-06",
            "wrong_if": "Larger powered sweep shows higher LR without KL spike",
            "supersedes": None,
        },
    ]
    (root / "reference" / "facts.jsonl").write_text(
        "\n".join(json.dumps(r) for r in facts_rows) + "\n",
        encoding="utf-8",
    )

    # Include real scrubbed bugs.jsonl entries in fixture
    src_bugs = (REPO_ROOT / "reference" / "bugs.jsonl").read_text(encoding="utf-8").splitlines()[:5]
    (root / "reference" / "bugs.jsonl").write_text("\n".join(src_bugs) + "\n", encoding="utf-8")

    (root / "reference" / "rules.yaml").write_text(
        "- id: RLC-050\n"
        "  title: Use stochastic rounding for small-delta BF16 merges\n"
        "  status: active\n"
        "  tier: T1:UNIV\n"
        "  arch: [ALL]\n"
        "  obj: [MERGE]\n"
        "  stage: [MERGE]\n"
        "  basis: MEASURED\n"
        "  confidence: HIGH\n"
        "  action: Merge small-magnitude LoRA deltas into BF16 using unbiased stochastic rounding.\n"
        "  applies_when: Merging LoRA weights whose per-element delta is comparable to BF16 ULP.\n"
        "  wrong_if: Delta magnitude exceeds 2x BF16 ULP across >95% of adapted entries.\n"
        "  check: scripts/verify_pipeline.py:check_merge_survival\n"
        "  evidence: [FACT-BF16-SR-01]\n\n"
        "- id: RLC-051\n"
        "  title: Audit adapter config metadata before release\n"
        "  status: active\n"
        "  tier: T1:UNIV\n"
        "  arch: [ALL]\n"
        "  obj: [MERGE]\n"
        "  stage: [MERGE]\n"
        "  basis: DERIVED\n"
        "  confidence: HIGH\n"
        "  action: Confirm adapter_config.json specifies a non-empty base_model_name_or_path.\n"
        "  applies_when: Exporting standalone LoRA adapter repositories.\n"
        "  wrong_if: Exporting a fully merged standalone checkpoint with no adapter config.\n"
        "  check: manual-audit\n"
        "  rubric: Inspect adapter_config.json and confirm base_model_name_or_path resolves cleanly.\n"
        "  evidence: [FACT-BF16-SR-01]\n",
        encoding="utf-8",
    )

    (root / "reference" / "hyperparams.yaml").write_text(
        "- id: HP-LR-MOE-RLVR\n"
        "  knob: lr\n"
        "  default: 1.0e-5\n"
        "  min: 5.0e-6\n"
        "  max: 1.5e-5\n"
        "  status: active\n"
        "  tier: T2:ARCH\n"
        "  arch: [MOE_SHARED]\n"
        "  obj: [RLVR]\n"
        "  stage: [TRAIN]\n"
        "  basis: PILOT\n"
        "  confidence: DIRECTIONAL\n"
        "  wrong_if: Powered LR sweep shows stability above 1.5e-5.\n"
        "  evidence: [FACT-PILOT-01]\n\n"
        "- id: HP-LR-DENSE-SFT\n"
        "  knob: lr\n"
        "  default: 5.0e-5\n"
        "  min: 2.0e-5\n"
        "  max: 1.0e-4\n"
        "  status: active\n"
        "  tier: T2:ARCH\n"
        "  arch: [DENSE]\n"
        "  obj: [SFT]\n"
        "  stage: [TRAIN]\n"
        "  basis: MEASURED\n"
        "  confidence: MEDIUM\n"
        "  wrong_if: High-rank SFT on small corpus overfits below 2e-5.\n"
        "  evidence: [FACT-BF16-SR-01]\n",
        encoding="utf-8",
    )

    (root / "reference" / "kill_rules.yaml").write_text(
        "- id: KILL-MERGE-WASHOUT\n"
        "  title: Quantization or BF16 merge washout\n"
        "  status: active\n"
        "  tier: T1:UNIV\n"
        "  arch: [ALL]\n"
        "  obj: [MERGE]\n"
        "  stage: [MERGE]\n"
        "  basis: MEASURED\n"
        "  confidence: HIGH\n"
        "  metric: proj_kept\n"
        "  op: lt\n"
        "  threshold: 0.90\n"
        "  severity: ABORT\n"
        "  applies_when: Merging adapter weights into BF16 or quantized tensors.\n"
        "  wrong_if: Intentional shrinkage sweep testing alpha < 0.9.\n"
        "  triage: playbooks/triage/T5_quant_washout.md#washout\n"
        "  recovery: Reject merged artifact and re-run merge with stochastic rounding.\n"
        "  evidence: [FACT-BF16-SR-01]\n",
        encoding="utf-8",
    )

    (root / "reference" / "glossary.md").write_text(
        "# Closed Glossary\n\n"
        "| Term | Definition & Denominator |\n"
        "|---|---|\n"
        "| `proj_kept` | Projection retention `<delta_after, delta_orig> / \\|\\|delta_orig\\|\\|^2` over adapted tensors. |\n"
        "| `cos_delta` | Cosine similarity between realized and intended weight deltas. |\n"
        "| `kl_div` | Token-mean KL divergence against frozen reference policy. |\n",
        encoding="utf-8",
    )

    (root / "reference" / "bibliography.md").write_text(
        "# Verified Bibliography\n\n"
        "| arXiv ID | Title | Authors | Date | Verified | Rule IDs |\n"
        "|---|---|---|---|---|---|\n"
        "| arXiv:2501.01234 | Stochastic Rounding for Low-Precision Adapter Merging | Example Authors | 2025-01-10 | true | RLC-050 |\n",
        encoding="utf-8",
    )

    return root


# ---------------------------------------------------------------------------
# Pure-Python YAML Parser Unit Tests
# ---------------------------------------------------------------------------
def test_pure_python_yaml_parser_handles_edge_cases() -> None:
    sample = """
    # top comment
    tier: T1:UNIV
    lr: 1.5e-5
    count: 42
    enabled: true
    empty_val: null
    tags: [ALL, "MOE_SHARED", 'DELTANET']
    link: playbooks/triage/T5_quant_washout.md#washout
    nested:
      - id: ITEM-1
        notes: |
          Line one
          Line two
        bounds: {min: 1e-6, max: 5.0e-5}
    """
    parsed = rlc.parse_yaml(sample)
    assert parsed["tier"] == "T1:UNIV"
    assert parsed["lr"] == pytest.approx(1.5e-5)
    assert parsed["count"] == 42
    assert parsed["enabled"] is True
    assert parsed["empty_val"] is None
    assert parsed["tags"] == ["ALL", "MOE_SHARED", "DELTANET"]
    assert parsed["link"] == "playbooks/triage/T5_quant_washout.md#washout"
    assert parsed["nested"][0]["id"] == "ITEM-1"
    assert parsed["nested"][0]["notes"] == "Line one\nLine two"
    assert parsed["nested"][0]["bounds"]["min"] == pytest.approx(1e-6)


# ---------------------------------------------------------------------------
# Valid Fixture: Full Build -> Search -> Get -> Trace -> Triage -> Lint
# ---------------------------------------------------------------------------
def test_valid_fixture_full_db_lifecycle_and_strict_lint(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "repo")

    # 1. Default build compiles build/rlc.db ONLY (does NOT dirty/create queries/)
    p_build = _run_rlc(repo, "build", "--json")
    assert p_build.returncode == 0, p_build.stderr + p_build.stdout
    bdata = json.loads(p_build.stdout)
    assert bdata["ok"] is True
    assert bdata["node_count"] >= 10
    assert (repo / "build" / "rlc.db").is_file()
    assert bdata["queries_written"] == []
    assert not (repo / "queries").exists()

    # 1b. Explicit --write-queries generates queries/by-*.md cleanly (with OPS populated and core/ ranked first)
    p_build_q = _run_rlc(repo, "build", "--write-queries", "--json")
    assert p_build_q.returncode == 0, p_build_q.stderr + p_build_q.stdout
    bqdata = json.loads(p_build_q.stdout)
    assert len(bqdata["queries_written"]) == 3
    for qf in ("by-symptom.md", "by-architecture.md", "by-objective.md"):
        assert (repo / "queries" / qf).is_file()
    by_obj_txt = (repo / "queries" / "by-objective.md").read_text(encoding="utf-8")
    assert "| `OPS` | ops/framework_errata.md |" in by_obj_txt

    # Verify SQLite schema tables exist
    conn = sqlite3.connect(str(repo / "build" / "rlc.db"))
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    assert {"meta", "nodes", "edges", "fts_nodes"} <= tables

    # 2. Search active-only default hides retracted fact; --history includes it
    p_search = _run_rlc(repo, "search", "stochastic rounding", "--arch", "MOE_SHARED", "--obj", "MERGE", "--layer", "L1,L2", "--json")
    assert p_search.returncode == 0, p_search.stderr
    sdata = json.loads(p_search.stdout)
    hit_ids = [r["node_id"] for r in sdata["results"]]
    assert "RLC-050" in hit_ids or "FACT-BF16-SR-01" in hit_ids
    assert "FACT-OLD-RETRACTED-01" not in hit_ids

    p_search_retracted = _run_rlc(repo, "search", "Standard RTN BF16 merge always preserves", "--json")
    assert p_search_retracted.returncode == 0
    assert "FACT-OLD-RETRACTED-01" not in [r["node_id"] for r in json.loads(p_search_retracted.stdout)["results"]]

    p_search_hist = _run_rlc(repo, "search", "Standard RTN BF16 merge always preserves", "--history", "--json")
    assert p_search_hist.returncode == 0
    assert "FACT-OLD-RETRACTED-01" in [r["node_id"] for r in json.loads(p_search_hist.stdout)["results"]]

    # Scope exclusion check: DENSE search must NOT return MOE_SHARED-only hyperparam
    p_dense = _run_rlc(repo, "search", "lr", "--arch", "DENSE", "--layer", "L1", "--json")
    dense_ids = [r["node_id"] for r in json.loads(p_dense.stdout)["results"]]
    assert "HP-LR-DENSE-SFT" in dense_ids
    assert "HP-LR-MOE-RLVR" not in dense_ids

    # Hard --max-bytes cap check (text mode)
    p_cap = _run_rlc(repo, "search", "merge", "--max-bytes", "350")
    assert p_cap.returncode == 0
    assert len(p_cap.stdout.encode("utf-8")) <= 360

    # 3. Get exact node
    p_get = _run_rlc(repo, "get", "RLC-050", "--json")
    assert p_get.returncode == 0, p_get.stderr
    gdata = json.loads(p_get.stdout)
    assert gdata["node_id"] == "RLC-050"
    assert gdata["wrong_if"]
    assert gdata["source_hash"]

    # 4. Trace L1 rule -> L1 fact -> L0 case study (+ --history to retracted ancestor)
    p_trace = _run_rlc(repo, "trace", "RLC-050", "--json")
    assert p_trace.returncode == 0, p_trace.stderr
    tdata = json.loads(p_trace.stdout)
    traced_ids = [n["node_id"] for n in tdata["nodes"]]
    assert "RLC-050" in traced_ids
    assert "FACT-BF16-SR-01" in traced_ids
    assert "case-study-bf16-merge" in traced_ids
    assert "FACT-OLD-RETRACTED-01" not in traced_ids
    assert len(tdata["l0_sources"]) >= 1

    p_trace_h = _run_rlc(repo, "trace", "RLC-050", "--history", "--json")
    assert p_trace_h.returncode == 0
    assert "FACT-OLD-RETRACTED-01" in [n["node_id"] for n in json.loads(p_trace_h.stdout)["nodes"]]

    # 5. Triage symptom -> dual-format L2 loop + scoped kill rule
    p_triage = _run_rlc(repo, "triage", "--symptom", "washout", "--arch", "MOE_SHARED", "--obj", "MERGE", "--json")
    assert p_triage.returncode == 0, p_triage.stderr
    trdata = json.loads(p_triage.stdout)
    assert any(pb["node_id"] == "triage-t5-quant-washout" for pb in trdata["playbooks"])
    assert any(kr["node_id"] == "KILL-MERGE-WASHOUT" for kr in trdata["kill_rules"])

    # 6. Lint --strict passes cleanly (rc=0) AFTER build (including generated queries/*.md)
    p_lint = _run_rlc(repo, "lint", "--strict", "--json")
    assert p_lint.returncode == 0, p_lint.stdout + p_lint.stderr
    ldata = json.loads(p_lint.stdout)
    assert ldata["ok"] is True
    assert ldata["violations"] == []

    # 7. Stale DB refusal: mutate a source file and confirm search refuses until rebuild
    (repo / "SKILL.md").write_text((repo / "SKILL.md").read_text(encoding="utf-8") + "\n- Updated.\n", encoding="utf-8")
    p_stale = _run_rlc(repo, "search", "merge")
    assert p_stale.returncode == 2
    assert "Stale" in p_stale.stderr


# ---------------------------------------------------------------------------
# Planted Negative Fixtures — Writing Rules R01..R16
# ---------------------------------------------------------------------------
def _assert_lint_fails_rule(repo: Path, expected_rule: str) -> None:
    proc = _run_rlc(repo, "lint", "--strict", "--json")
    assert proc.returncode == 1, f"Expected {expected_rule} failure, got rc={proc.returncode}: {proc.stdout}"
    data = json.loads(proc.stdout)
    assert data["ok"] is False
    rules_hit = {v["rule"] for v in data["violations"]}
    assert expected_rule in rules_hit, f"Expected {expected_rule} in {rules_hit}; violations={data['violations']}"


def test_lint_catches_r01_contradictory_hyperparams(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "r01")
    hp = repo / "reference" / "hyperparams.yaml"
    hp.write_text(
        hp.read_text(encoding="utf-8")
        + "\n- id: HP-LR-CONFLICT\n"
        "  knob: lr\n"
        "  default: 9.0e-5\n"
        "  min: 5.0e-5\n"
        "  max: 1.0e-4\n"
        "  status: active\n"
        "  tier: T2:ARCH\n"
        "  arch: [MOE_SHARED]\n"
        "  obj: [RLVR]\n"
        "  stage: [TRAIN]\n"
        "  basis: PILOT\n"
        "  confidence: DIRECTIONAL\n"
        "  wrong_if: Never.\n"
        "  evidence: [FACT-PILOT-01]\n",
        encoding="utf-8",
    )
    _assert_lint_fails_rule(repo, "R01")


def test_lint_catches_r02_grounded_badge_and_uncapped_pilot(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "r02")
    rules = repo / "reference" / "rules.yaml"
    rules.write_text(
        rules.read_text(encoding="utf-8").replace("basis: MEASURED\n  confidence: HIGH", "basis: PILOT\n  confidence: HIGH"),
        encoding="utf-8",
    )
    _assert_lint_fails_rule(repo, "R02")

    repo2 = _make_valid_repo(tmp_path / "r02b")
    c = repo2 / "core" / "05_merging_and_precision.md"
    c.write_text(c.read_text(encoding="utf-8") + "\n- Status: GROUNDED.\n", encoding="utf-8")
    _assert_lint_fails_rule(repo2, "R02")


def test_lint_catches_r03_tier1_quarantine_leak(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "r03")
    c = repo / "core" / "05_merging_and_precision.md"
    c.write_text(c.read_text(encoding="utf-8") + "\n- Observed on Flumah during Step-45 collapse.\n", encoding="utf-8")
    _assert_lint_fails_rule(repo, "R03")


def test_lint_catches_r04_missing_chapter_section(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "r04")
    c = repo / "core" / "05_merging_and_precision.md"
    c.write_text(c.read_text(encoding="utf-8").replace("### What Did NOT Work (revisit when...)", "### Notes"), encoding="utf-8")
    _assert_lint_fails_rule(repo, "R04")


def test_lint_catches_r05_missing_wrong_if_and_manual_rubric(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "r05")
    rules = repo / "reference" / "rules.yaml"
    rules.write_text(
        rules.read_text(encoding="utf-8").replace(
            "  wrong_if: Delta magnitude exceeds 2x BF16 ULP across >95% of adapted entries.\n",
            "",
        ),
        encoding="utf-8",
    )
    _assert_lint_fails_rule(repo, "R05")


def test_lint_catches_r06_mde_pilot_win_and_4dec_theater(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "r06")
    facts = repo / "reference" / "facts.jsonl"
    bad_fact = {
        "id": "FACT-BAD-PILOT",
        "claim": "Proven record win of 0.12345 on n=1 run",
        "tier": "T3:RUN",
        "arch": ["DENSE"],
        "obj": ["RLVR"],
        "basis": "PILOT",
        "n": 1,
        "K": 1,
        "ci95": None,
        "confounded": False,
        "strength": "directional",
        "source": "case_studies/bf16_merge_study.md",
        "date": "2026-12-06",
        "wrong_if": "Fails on powered evaluation",
        "supersedes": None,
    }
    facts.write_text(facts.read_text(encoding="utf-8") + json.dumps(bad_fact) + "\n", encoding="utf-8")
    _assert_lint_fails_rule(repo, "R06")


def test_lint_catches_r07_confounded_strong_fact(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "r07")
    facts = repo / "reference" / "facts.jsonl"
    bad_fact = {
        "id": "FACT-BAD-CONF",
        "claim": "Changed LR and batch size simultaneously and observed improvement",
        "tier": "T3:RUN",
        "arch": ["DENSE"],
        "obj": ["SFT"],
        "basis": "MEASURED",
        "n": 50,
        "K": 1,
        "ci95": None,
        "confounded": True,
        "strength": "strong",
        "source": "case_studies/bf16_merge_study.md",
        "date": "2026-12-06",
        "wrong_if": "Single-variable ablation reverses effect",
        "supersedes": None,
    }
    facts.write_text(facts.read_text(encoding="utf-8") + json.dumps(bad_fact) + "\n", encoding="utf-8")
    _assert_lint_fails_rule(repo, "R07")


def test_lint_catches_r08_phantom_check_sdk_leak_and_unmapped_bug(tmp_path: Path) -> None:
    # 1. Phantom symbol in rules.yaml
    repo = _make_valid_repo(tmp_path / "r08a")
    rules = repo / "reference" / "rules.yaml"
    rules.write_text(
        rules.read_text(encoding="utf-8").replace(
            "scripts/verify_pipeline.py:check_merge_survival",
            "scripts/verify_pipeline.py:check_nonexistent_magic_fn",
        ),
        encoding="utf-8",
    )
    _assert_lint_fails_rule(repo, "R08")

    # 2. Undefined SDK field in core/
    repo2 = _make_valid_repo(tmp_path / "r08b")
    c = repo2 / "core" / "05_merging_and_precision.md"
    c.write_text(c.read_text(encoding="utf-8") + "\n- Monitor `fb_loss:sum` directly.\n", encoding="utf-8")
    _assert_lint_fails_rule(repo2, "R08")

    # 3. Unmapped checkable bug in reference/bugs.jsonl
    repo3 = _make_valid_repo(tmp_path / "r08c")
    bugs = repo3 / "reference" / "bugs.jsonl"
    bad_bug = {
        "id": "RLB-999",
        "date": "2026-12-07",
        "project": "demo",
        "bug_class": "Mask/Token-Alignment",
        "one_liner": True,
        "slipped_reviewer": "yes",
        "symptom": "Prose-only bug with fake guard.",
        "check_fn": "check_prose_only_missing",
        "test_id": "test_g1_clean_masks_pass_and_write_receipt",
        "cookbook_ref": "core/05_merging_and_precision.md",
    }
    bugs.write_text(bugs.read_text(encoding="utf-8") + json.dumps(bad_bug) + "\n", encoding="utf-8")
    _assert_lint_fails_rule(repo3, "R08")


def test_lint_catches_r09_missing_triage_table_and_colliding_stage_name(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "r09a")
    tp = repo / "playbooks" / "triage" / "T5_quant_washout.md"
    # Remove State-Transition Table
    tp.write_text(tp.read_text(encoding="utf-8").split("| State |")[0], encoding="utf-8")
    _assert_lint_fails_rule(repo, "R09")

    repo2 = _make_valid_repo(tmp_path / "r09b")
    c = repo2 / "core" / "05_merging_and_precision.md"
    c.write_text(c.read_text(encoding="utf-8") + "\n- Proceed to Stage 1 after merge.\n", encoding="utf-8")
    _assert_lint_fails_rule(repo2, "R09")


def test_lint_catches_r10_missing_bibliography_and_ops_reverify_by(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "r10a")
    c = repo / "core" / "05_merging_and_precision.md"
    c.write_text(c.read_text(encoding="utf-8") + "\n- See arXiv:2609.99999 for details.\n", encoding="utf-8")
    _assert_lint_fails_rule(repo, "R10")

    repo2 = _make_valid_repo(tmp_path / "r10b")
    ops = repo2 / "ops" / "framework_errata.md"
    ops.write_text(ops.read_text(encoding="utf-8").replace("reverify_by: 2027-06-01\n", ""), encoding="utf-8")
    _assert_lint_fails_rule(repo2, "R10")


def test_lint_catches_r11_size_bounds_evals_and_backtick_numbers(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "r11a")
    c = repo / "core" / "05_merging_and_precision.md"
    c.write_text(c.read_text(encoding="utf-8") + "\n- Retention stayed above `95%` in tests.\n", encoding="utf-8")
    _assert_lint_fails_rule(repo, "R11")

    repo2 = _make_valid_repo(tmp_path / "r11b")
    sk = repo2 / "SKILL.md"
    sk.write_text(sk.read_text(encoding="utf-8") + ("\n- Padding line" * 305) + "\n", encoding="utf-8")
    _assert_lint_fails_rule(repo2, "R11")

    repo3 = _make_valid_repo(tmp_path / "r11c")
    ev = repo3 / "skills" / "evals" / "evals.json"
    ev.write_text(
        json.dumps({"evals": [{"skill": "rl-preflight", "prompt": "Only one", "should_trigger": True}]}),
        encoding="utf-8",
    )
    _assert_lint_fails_rule(repo3, "R11")


def test_lint_catches_r12_retracted_citation_and_private_leak(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "r12a")
    c = repo / "core" / "05_merging_and_precision.md"
    c.write_text(c.read_text(encoding="utf-8") + "\n- Still citing FACT-OLD-RETRACTED-01.\n", encoding="utf-8")
    _assert_lint_fails_rule(repo, "R12")

    repo2 = _make_valid_repo(tmp_path / "r12b")
    c2 = repo2 / "core" / "05_merging_and_precision.md"
    planted_path = "/" + "home/" + "alice/secret"
    planted_todo = "TODO(" + "internal): remove"
    c2.write_text(c2.read_text(encoding="utf-8") + f"\n- Ref {planted_path} {planted_todo}\n", encoding="utf-8")
    _assert_lint_fails_rule(repo2, "R12")

    # Optional untracked private denylist via CLI --private-denylist
    repo3 = _make_valid_repo(tmp_path / "r12c")
    c3 = repo3 / "core" / "05_merging_and_precision.md"
    c3.write_text(c3.read_text(encoding="utf-8") + "\n- Marker SYNTH_PRIVATE_TOKEN_XYZ.\n", encoding="utf-8")
    denylist = tmp_path / "local_denylist.txt"
    denylist.write_text("synth_tok::SYNTH_PRIVATE_TOKEN_[A-Z]+\n", encoding="utf-8")
    p_deny = _run_rlc(repo3, "lint", "--strict", "--private-denylist", str(denylist), "--json")
    assert p_deny.returncode == 1
    ddata = json.loads(p_deny.stdout)
    assert any(v["rule"] == "R12" and "synth_tok" in v["message"] for v in ddata["violations"])


def test_triage_snake_case_offtarget_related_bugs_and_max_bytes(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "triage_repo")
    # Add T2 playbook and a bug mentioning lm_head spillover + kl
    (repo / "playbooks" / "triage" / "T2_kl_spike.md").write_text(
        "---\n"
        "doc_id: triage-t2-kl-spike\n"
        "tier: T1:UNIV\n"
        "arch: [ALL]\n"
        "obj: [RLVR, FTPO]\n"
        "stage: [DEBUG, TRAIN]\n"
        "symptoms: [kl_spike, spectral_spillover]\n"
        "---\n\n"
        "# T2: KL Spike & lm_head Spillover\n\n"
        "```mermaid\n"
        "flowchart TD\n"
        '    S0["KL or spillover spike"] --> DONE["Resolved"]\n'
        "```\n\n"
        "| State | Trigger | Minimal Probe | Threshold | Next State | Stop/Escalate |\n"
        "|---|---|---|---|---|---|\n"
        "| S0 | KL spike | Inspect logs | Below cap | DONE | Halt |\n\n"
        + ("Extra diagnostic guidance line for output capping test.\n" * 60),
        encoding="utf-8",
    )
    bugs_p = repo / "reference" / "bugs.jsonl"
    lmhead_bug = {
        "id": "RLB-901",
        "date": "2026-12-06",
        "project": "demo",
        "bug_class": "Loss/Advantage/Weighting",
        "one_liner": True,
        "slipped_reviewer": "yes",
        "symptom": "lm_head FTPO leaked off-target spillover and KL spike under Adam eps=1e-8.",
        "check_fn": "check_merge_retention",
        "test_id": "test_g8_bf16_rtn_gridlock_erasure_fails",
        "cookbook_ref": "core/05_merging_and_precision.md",
    }
    bugs_p.write_text(bugs_p.read_text(encoding="utf-8") + json.dumps(lmhead_bug) + "\n", encoding="utf-8")

    assert _run_rlc(repo, "build").returncode == 0

    # 1. offtarget_vocab_energy maps to T2_kl_spike.md and finds related bugs
    p_off = _run_rlc(repo, "triage", "--symptom", "offtarget_vocab_energy", "--json")
    assert p_off.returncode == 0, p_off.stderr
    odata = json.loads(p_off.stdout)
    assert any(pb["source_path"] == "playbooks/triage/T2_kl_spike.md" for pb in odata["playbooks"])
    assert any(b["node_id"] == "RLB-901" for b in odata["related_bugs"])

    # 2. snake_case kl_spike prints primary playbook BEFORE related_bugs (no mid-table truncation)
    p_full = _run_rlc(repo, "triage", "--symptom", "kl_spike")
    assert p_full.returncode == 0, p_full.stderr
    assert "T2_kl_spike.md" in p_full.stdout
    assert "DONE" in p_full.stdout
    assert "BUG RLB-901" in p_full.stdout
    assert p_full.stdout.index("T2_kl_spike.md") < p_full.stdout.index("BUG RLB-901")

    # 3. Tight --max-bytes caps BOTH text and --json output strictly
    p_txt = _run_rlc(repo, "triage", "--symptom", "kl_spike", "--max-bytes", "600")
    assert p_txt.returncode == 0, p_txt.stderr
    assert "T2_kl_spike.md" in p_txt.stdout
    assert len(p_txt.stdout.encode("utf-8")) <= 600
    assert "[truncated to --max-bytes 600]" in p_txt.stdout

    p_json_cap = _run_rlc(repo, "triage", "--symptom", "kl_spike", "--json", "--max-bytes", "600")
    assert p_json_cap.returncode == 0, p_json_cap.stderr
    assert len(p_json_cap.stdout.encode("utf-8")) <= 600
    jdata = json.loads(p_json_cap.stdout)
    assert jdata.get("truncated") is True


def test_trace_history_deduplicates_supersedes_edges(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "trace_dedup")
    assert _run_rlc(repo, "build").returncode == 0

    p_tr = _run_rlc(repo, "trace", "FACT-BF16-SR-01", "--history", "--json")
    assert p_tr.returncode == 0, p_tr.stderr
    tdata = json.loads(p_tr.stdout)
    edge_tuples = [(e["src_id"], e["rel"], e["dst_id"]) for e in tdata["edges"]]
    assert len(edge_tuples) == len(set(edge_tuples)), f"Duplicate edges found: {edge_tuples}"
    assert ("FACT-BF16-SR-01", "supersedes", "FACT-OLD-RETRACTED-01") in edge_tuples


def test_comma_separated_arch_obj_filters_and_invalid_enum_rejection(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "multi_scope")
    # Add a DELTANET-specific hyperparam
    hp = repo / "reference" / "hyperparams.yaml"
    hp.write_text(
        hp.read_text(encoding="utf-8")
        + "\n- id: HP-DELTANET-PACK\n"
        "  knob: sequence_packing\n"
        "  default: 0\n"
        "  min: 0\n"
        "  max: 0\n"
        "  status: active\n"
        "  tier: T2:ARCH\n"
        "  arch: [DELTANET]\n"
        "  obj: [SFT]\n"
        "  stage: [TRAIN]\n"
        "  basis: MEASURED\n"
        "  confidence: MEDIUM\n"
        "  wrong_if: Kernel proves zero cross-sample bleed.\n"
        "  evidence: [FACT-BF16-SR-01]\n",
        encoding="utf-8",
    )
    assert _run_rlc(repo, "build").returncode == 0

    # Comma-separated --arch MOE_SHARED,DELTANET returns BOTH MOE_SHARED and DELTANET entries (not DENSE-only)
    p_list = _run_rlc(repo, "list", "--arch", "MOE_SHARED,DELTANET", "--obj", "SFT,RLVR", "--layer", "L1", "--json")
    assert p_list.returncode == 0, p_list.stderr
    ids = {r["node_id"] for r in json.loads(p_list.stdout)["results"]}
    assert "HP-LR-MOE-RLVR" in ids
    assert "HP-DELTANET-PACK" in ids
    assert "HP-LR-DENSE-SFT" not in ids

    # Search with comma-separated --arch also works
    p_search = _run_rlc(repo, "search", "sequence_packing", "--arch", "MOE_SHARED,DELTANET", "--json")
    assert p_search.returncode == 0
    assert any(r["node_id"] == "HP-DELTANET-PACK" for r in json.loads(p_search.stdout)["results"])

    # Invalid enum typo MUST fail cleanly (exit 2)
    p_bad = _run_rlc(repo, "search", "lr", "--arch", "MOE_TYPO")
    assert p_bad.returncode == 2
    assert "Invalid --arch" in p_bad.stderr


def test_queries_by_objective_ranks_core_first_without_4doc_truncation(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "query_rank")
    # Create 5 architecture files (alphabetically BEFORE core/) all tagged obj: [SFT]
    for i in range(5):
        (repo / "architectures" / f"arch_extra_{i}.md").write_text(
            "---\n"
            f"doc_id: arch-extra-{i}\n"
            "tier: T2:ARCH\n"
            "arch: [DENSE]\n"
            "obj: [SFT]\n"
            "stage: [TRAIN]\n"
            'preconditions: ["Example"]\n'
            "last_verified: 2026-12-07\n"
            "---\n\n"
            "# Extra Arch\n",
            encoding="utf-8",
        )
    (repo / "core" / "02_sft_example.md").write_text(
        "---\n"
        "doc_id: core-02-sft-example\n"
        "tier: T1:UNIV\n"
        "arch: [ALL]\n"
        "obj: [SFT]\n"
        "stage: [TRAIN]\n"
        'preconditions: ["Example"]\n'
        "last_verified: 2026-12-07\n"
        "---\n\n"
        "# Core 02 SFT\n",
        encoding="utf-8",
    )
    p = _run_rlc(repo, "build", "--write-queries", "--json")
    assert p.returncode == 0, p.stderr
    txt = (repo / "queries" / "by-objective.md").read_text(encoding="utf-8")
    sft_line = next(ln for ln in txt.splitlines() if ln.startswith("| `SFT` |"))
    # core/02_sft_example.md MUST be ranked BEFORE architectures/ and all 6+ docs present (not truncated at 4)
    assert "core/02_sft_example.md" in sft_line
    assert sft_line.index("core/02_sft_example.md") < sft_line.index("architectures/arch_extra_0.md")
    assert "architectures/arch_extra_4.md" in sft_line


def test_lint_catches_frontmatter_enum_and_forward_contradicts(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "fm_enum")
    ops = repo / "ops" / "framework_errata.md"
    ops.write_text(ops.read_text(encoding="utf-8").replace("obj: [SERVE, OPS]", "obj: [OPS, TRAIN]"), encoding="utf-8")
    _assert_lint_fails_rule(repo, "R02")

    repo2 = _make_valid_repo(tmp_path / "fwd_contra")
    rules = repo2 / "reference" / "rules.yaml"
    rules.write_text(
        rules.read_text(encoding="utf-8").replace(
            "  evidence: [FACT-BF16-SR-01]\n\n- id: RLC-051",
            "  contradicts: [RLC-051]\n  evidence: [FACT-BF16-SR-01]\n\n- id: RLC-051",
        ),
        encoding="utf-8",
    )
    _assert_lint_fails_rule(repo2, "R01")


def test_lint_catches_r13_pandoc_heading_r14_broken_anchors_r15_table_pipes_and_r16_confidence(
    tmp_path: Path,
) -> None:
    # R13: raw Pandoc {#id} heading
    r13 = _make_valid_repo(tmp_path / "r13")
    cs = r13 / "case_studies" / "bf16_merge_study.md"
    cs.write_text(cs.read_text(encoding="utf-8") + "\n## 2. Sub-section {#bad-pandoc}\n", encoding="utf-8")
    _assert_lint_fails_rule(r13, "R13")

    # R14a: broken cross-file #anchor in markdown link
    r14a = _make_valid_repo(tmp_path / "r14a")
    c = r14a / "core" / "05_merging_and_precision.md"
    c.write_text(
        c.read_text(encoding="utf-8") + "\n- See [study](../case_studies/bf16_merge_study.md#missing-anchor).\n",
        encoding="utf-8",
    )
    _assert_lint_fails_rule(r14a, "R14")

    # R14b: broken source #anchor in facts.jsonl
    r14b = _make_valid_repo(tmp_path / "r14b")
    fp = r14b / "reference" / "facts.jsonl"
    fp.write_text(
        fp.read_text(encoding="utf-8").replace(
            '"case_studies/bf16_merge_study.md"',
            '"case_studies/bf16_merge_study.md#nonexistent-fact-anchor"',
            1,
        ),
        encoding="utf-8",
    )
    _assert_lint_fails_rule(r14b, "R14")

    # R15: unescaped '|' inside Markdown table code span
    r15 = _make_valid_repo(tmp_path / "r15")
    c15 = r15 / "core" / "05_merging_and_precision.md"
    c15.write_text(
        c15.read_text(encoding="utf-8").replace(
            "| Small delta | BF16 | Use stochastic rounding merge |",
            "| Small `|delta|/step` | BF16 | Use stochastic rounding merge |",
        ),
        encoding="utf-8",
    )
    _assert_lint_fails_rule(r15, "R15")

    # R16a: T3:RUN fact with strength='strong'
    r16a = _make_valid_repo(tmp_path / "r16a")
    fp16a = r16a / "reference" / "facts.jsonl"
    bad_t3 = {
        "id": "FACT-T3-STRONG",
        "claim": "Single run achieved high pass rate on one evaluation slice",
        "tier": "T3:RUN",
        "arch": ["DENSE"],
        "obj": ["SFT"],
        "basis": "MEASURED",
        "n": 100,
        "K": 1,
        "ci95": None,
        "confounded": False,
        "strength": "strong",
        "source": "case_studies/bf16_merge_study.md",
        "date": "2026-12-06",
        "wrong_if": "Fails on second seed",
        "supersedes": None,
    }
    fp16a.write_text(fp16a.read_text(encoding="utf-8") + json.dumps(bad_t3) + "\n", encoding="utf-8")
    _assert_lint_fails_rule(r16a, "R16")

    # R16b: HIGH rule backed ONLY by CONFOUNDED fact
    r16b = _make_valid_repo(tmp_path / "r16b")
    fp16b = r16b / "reference" / "facts.jsonl"
    conf_fact = {
        "id": "FACT-ONLY-CONF",
        "claim": "Multi-variable run changed LR and experts together",
        "tier": "T2:ARCH",
        "arch": ["MOE_SHARED"],
        "obj": ["RLVR"],
        "basis": "CONFOUNDED",
        "n": 64,
        "K": 1,
        "ci95": None,
        "confounded": True,
        "strength": "weak",
        "source": "case_studies/bf16_merge_study.md",
        "date": "2026-12-06",
        "wrong_if": "Single-variable ablation reverses result",
        "supersedes": None,
    }
    fp16b.write_text(fp16b.read_text(encoding="utf-8") + json.dumps(conf_fact) + "\n", encoding="utf-8")
    rules16b = r16b / "reference" / "rules.yaml"
    rules16b.write_text(
        rules16b.read_text(encoding="utf-8").replace(
            "  evidence: [FACT-BF16-SR-01]\n\n- id: RLC-051",
            "  evidence: [FACT-ONLY-CONF]\n\n- id: RLC-051",
        ),
        encoding="utf-8",
    )
    _assert_lint_fails_rule(r16b, "R16")


def test_count_mermaid_nodes_ignores_quoted_parentheses() -> None:
    block = (
        "flowchart TD\n"
        '    S0["Start"] --> V0{"Check (Fast)"}\n'
        '    V0 -->|"Fail (Strike)"| CB{"Resolved? (3-Strike CB)"}\n'
        '    CB -->|"Unresolved (< 3 Misses)"| S0\n'
        '    CB -->|"Resolved"| DONE["Done"]\n'
    )
    assert rlc._count_mermaid_nodes(block) == 4


def test_rlc_lint_strict_passes_on_real_repo() -> None:
    """Confirm the repository passes `scripts/rlc.py lint --strict` with zero violations."""
    proc = _run_rlc(REPO_ROOT, "lint", "--strict", "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["violations"] == []


def test_rlc_invalid_layer_kill_rules_schema_flat_reward_and_clean_errors(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "cli_hardening")
    assert _run_rlc(repo, "build").returncode == 0

    # 1. Invalid --layer fails closed (exit 2) on both search and list
    p_s = _run_rlc(repo, "search", "merge", "--layer", "L99")
    assert p_s.returncode == 2
    assert "Unknown layer" in p_s.stderr
    p_l = _run_rlc(repo, "list", "--layer", "L99")
    assert p_l.returncode == 2
    assert "Unknown layer" in p_l.stderr

    # 2. Corrupt SQLite DB yields clean error without traceback
    (repo / "build" / "rlc.db").write_bytes(b"not a valid sqlite database")
    p_corrupt = _run_rlc(repo, "search", "merge")
    assert p_corrupt.returncode == 2
    assert "Traceback" not in p_corrupt.stderr
    assert "[rlc] ERROR:" in p_corrupt.stderr

    # 3. lint catches kill_rules.yaml schema violation (unknown op) and broken image link (R14)
    kr = repo / "reference" / "kill_rules.yaml"
    kr.write_text(kr.read_text(encoding="utf-8").replace("op: lt", "op: bogus_op"), encoding="utf-8")
    _assert_lint_fails_rule(repo, "R01")

    repo_img = _make_valid_repo(tmp_path / "broken_img")
    c = repo_img / "core" / "05_merging_and_precision.md"
    c.write_text(c.read_text(encoding="utf-8") + "\n![Missing diagram](../assets/does_not_exist.png)\n", encoding="utf-8")
    _assert_lint_fails_rule(repo_img, "R14")

    # 4. flat_reward alias routes cleanly to T1_flat_loss_reward.md on a clean copy (no prebuilt REPO_ROOT/build/rlc.db)
    flat_repo = tmp_path / "clean_repo_triage"
    shutil.copytree(
        REPO_ROOT,
        flat_repo,
        ignore=shutil.ignore_patterns("build", ".git", "__pycache__", "*.pyc"),
    )
    assert not (flat_repo / "build").exists()
    p_build = _run_rlc(flat_repo, "build")
    assert p_build.returncode == 0, p_build.stderr
    p_flat = _run_rlc(flat_repo, "triage", "--symptom", "flat_reward", "--json")
    assert p_flat.returncode == 0, p_flat.stderr
    fdata = json.loads(p_flat.stdout)
    assert any(pb["source_path"] == "playbooks/triage/T1_flat_loss_reward.md" for pb in fdata["playbooks"])


def test_rlc_rule_card_ssot_parity_max_bytes_json_t3_cap_and_mental_model_arxiv(tmp_path: Path) -> None:
    # 1. R01 prose rule-card parity catches confidence and check contradictions + non-checker transforms
    repo = _make_valid_repo(tmp_path / "card_parity")
    ch = repo / "core" / "05_merging_and_precision.md"
    orig_ch = ch.read_text(encoding="utf-8")

    # Synced card passes lint --strict
    synced_card = (
        "\n- **ID & Scope:** `RLC-050` · `[T1:UNIV | ALL | MERGE | MERGE | MEASURED | HIGH]`\n"
        "  - **Action:** Use BF16 stochastic rounding.\n"
        "  - **Check:** `scripts/verify_pipeline.py:check_merge_survival`\n"
    )
    ch.write_text(orig_ch + synced_card, encoding="utf-8")
    p_ok = _run_rlc(repo, "lint", "--strict", "--json")
    assert p_ok.returncode == 0, p_ok.stdout + p_ok.stderr

    # Mismatched confidence fails R01
    ch.write_text(orig_ch + synced_card.replace("HIGH", "HARD_ASSERT"), encoding="utf-8")
    _assert_lint_fails_rule(repo, "R01")

    # Mismatched check fails R01
    ch.write_text(
        orig_ch + synced_card.replace("scripts/verify_pipeline.py:check_merge_survival", "manual-audit"),
        encoding="utf-8",
    )
    _assert_lint_fails_rule(repo, "R01")

    # Non-checker transform function in rules.yaml fails R05
    repo_xf = _make_valid_repo(tmp_path / "non_checker_transform")
    ry = repo_xf / "reference" / "rules.yaml"
    ry.write_text(
        ry.read_text(encoding="utf-8").replace(
            "scripts/verify_pipeline.py:check_merge_survival",
            "scripts/verify_pipeline.py:bf16_stochastic_round_merge",
        ),
        encoding="utf-8",
    )
    _assert_lint_fails_rule(repo_xf, "R05")

    # 2. search --json and list --json strictly enforce --max-bytes
    repo_mb = _make_valid_repo(tmp_path / "max_bytes_json")
    assert _run_rlc(repo_mb, "build").returncode == 0
    for cmd_args in (
        ("search", "--json", "--max-bytes", "400", "merge"),
        ("list", "--json", "--max-bytes", "400"),
    ):
        proc = _run_rlc(repo_mb, *cmd_args)
        assert proc.returncode == 0, proc.stderr
        raw_bytes = proc.stdout.encode("utf-8")
        assert len(raw_bytes) <= 400, f"{cmd_args} exceeded 400 B: {len(raw_bytes)} B"
        parsed = json.loads(proc.stdout)
        assert isinstance(parsed, dict)
        assert parsed["truncated"] is True
        assert parsed["count"] == len(parsed["results"])

    # 3. SQLite caps T3:RUN confidence at DIRECTIONAL for both facts.jsonl (strength=medium) and bugs.jsonl
    facts_p = repo_mb / "reference" / "facts.jsonl"
    t3_fact = {
        "id": "FACT-T3-MED-TEST",
        "tier": "T3:RUN",
        "arch": ["DENSE"],
        "obj": ["SFT"],
        "stage": ["TRAIN"],
        "basis": "MEASURED",
        "strength": "medium",
        "n": 40,
        "K": 1,
        "confounded": False,
        "claim": "Single-run dense SFT observation.",
        "source": "case_studies/sample_case.md",
        "wrong_if": "Different architecture or scale.",
    }
    facts_p.write_text(facts_p.read_text(encoding="utf-8") + json.dumps(t3_fact) + "\n", encoding="utf-8")
    assert _run_rlc(repo_mb, "build").returncode == 0
    conn = sqlite3.connect(repo_mb / "build" / "rlc.db")
    try:
        t3_confs = conn.execute(
            "SELECT node_id, confidence FROM nodes WHERE tier = 'T3:RUN'"
        ).fetchall()
    finally:
        conn.close()
    assert t3_confs, "expected T3:RUN nodes in DB"
    for nid, conf in t3_confs:
        assert conf in ("DIRECTIONAL", "LOW"), f"T3:RUN node {nid} had uncapped confidence {conf!r}"

    # 4. 00_mental_model.md is included in arXiv bibliography scan (R10)
    repo_mm = _make_valid_repo(tmp_path / "mm_arxiv")
    mm = repo_mm / "00_mental_model.md"
    mm.write_text(mm.read_text(encoding="utf-8") + "\nSee arXiv:9999.12345 for details.\n", encoding="utf-8")
    _assert_lint_fails_rule(repo_mm, "R10")


def test_r4_max_bytes_minimum_and_tight_json_caps(tmp_path: Path) -> None:
    repo = _make_valid_repo(tmp_path / "r4_max_bytes")
    assert _run_rlc(repo, "build").returncode == 0

    # 1. Values below 64 bytes MUST fail cleanly with exit code 2
    for bad_cmd in (
        ("search", "--json", "--max-bytes", "1", "merge"),
        ("list", "--json", "--max-bytes", "63"),
        ("triage", "--symptom", "washout", "--json", "--max-bytes", "1"),
    ):
        proc = _run_rlc(repo, *bad_cmd)
        assert proc.returncode == 2, f"{bad_cmd}: rc={proc.returncode} err={proc.stderr}"
        assert "--max-bytes must be >= 64" in proc.stderr

    # 2. Boundary budgets (64 B and 120 B) MUST emit valid JSON strictly <= max_bytes
    for cap in (64, 120):
        for cmd_args in (
            ("triage", "--symptom", "washout", "--json", "--max-bytes", str(cap)),
            ("search", "--json", "--max-bytes", str(cap), "merge"),
            ("list", "--json", "--max-bytes", str(cap)),
        ):
            proc = _run_rlc(repo, *cmd_args)
            assert proc.returncode == 0, f"{cmd_args}: {proc.stderr}"
            raw = proc.stdout.encode("utf-8")
            assert len(raw) <= cap, f"{cmd_args} exceeded {cap} B: got {len(raw)} B ({proc.stdout!r})"
            parsed = json.loads(proc.stdout)
            assert isinstance(parsed, dict)
            assert parsed.get("truncated") is True
