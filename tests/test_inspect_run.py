"""Tests for scripts/inspect_run.py (4 telemetry groups, LOOK sampler, scoped kill rules).

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import inspect_run as ir  # noqa: E402


SAMPLE_KILL_RULES_YAML = """
- id: KILL-KL-EXPLOSION
  title: KL divergence explosion
  status: active
  tier: T1:UNIV
  arch: [ALL]
  obj: [RLVR, DPO]
  stage: [TRAIN]
  basis: MEASURED
  confidence: HIGH
  metric: kl_div
  op: gt
  threshold: 0.25
  severity: ABORT
  min_steps: 2
  streak: 2
  applies_when: Online policy optimization steps
  wrong_if: Intentional high-beta anchor warmup
  triage: playbooks/triage/T2_kl_spike.md#kl-explosion
  recovery: Halt before saving resume.json, halve LR, verify reference logprobs.

- id: KILL-LP-GAP-DRIFT
  title: Train-infer logprob mismatch
  status: active
  tier: T1:UNIV
  arch: [ALL]
  obj: [RLVR]
  stage: [TRAIN]
  basis: DERIVED
  confidence: HARD_ASSERT
  metric: lp_gap_max
  op: gt
  threshold: 0.05
  severity: ABORT
  applies_when: Decoupled sampler and trainer engines
  wrong_if: Single-engine on-policy execution
  triage: playbooks/triage/T2_kl_spike.md#train-infer-gap
  recovery: Run 4-control A/A and A/C isolation before resuming.

- id: KILL-THINK-COLLAPSE
  title: Reasoning length collapse (>30% drop)
  status: active
  tier: T1:UNIV
  arch: [ALL]
  obj: [RLVR, DPO]
  stage: [TRAIN]
  basis: MEASURED
  confidence: HIGH
  metric: response_len_mean
  op: delta_pct_drop_gt
  threshold: 0.30
  severity: ABORT
  exclude_modes: [reasoning_efficiency]
  applies_when: Standard accuracy-preserving post-training
  wrong_if: Run intentionally compresses overthinking (mode=reasoning_efficiency)
  triage: playbooks/triage/T3_reasoning_collapse.md#think-drop
  recovery: Restore last pre-drop checkpoint and check rejected_mask on </think>.

- id: KILL-GRAD-SPIKE-WARN
  title: Gradient norm warning
  status: active
  tier: T1:UNIV
  arch: [ALL]
  obj: [ALL]
  stage: [TRAIN]
  basis: MEASURED
  confidence: MEDIUM
  metric: grad_norm
  op: ratio_to_baseline_gt
  threshold: 5.0
  severity: WARN
  applies_when: Steady-state training
  wrong_if: Expected step-0 warmup transient
  triage: playbooks/triage/T2_kl_spike.md#grad-spike
  recovery: Inspect batch token lengths and clip threshold.
"""


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_healthy_run_passes_all_4_groups_and_samples_look(tmp_path: Path) -> None:
    kr = tmp_path / "kill_rules.yaml"
    kr.write_text(SAMPLE_KILL_RULES_YAML, encoding="utf-8")

    metrics = _write_jsonl(
        tmp_path / "metrics.jsonl",
        [
            {
                "step": 0,
                "arch": "MOE_SHARED",
                "obj": "RLVR",
                "reward_mean": 0.42,
                "reward_std": 0.31,
                "pass_rate": 0.42,
                "loss": 0.51,
                "entropy": 0.62,
                "response_len_mean": 900.0,
                "trunc_rate": 0.04,
                "format_valid_rate": 0.99,
                "think_rate": 0.98,
                "grad_norm": 0.85,
                "clip_frac": 0.02,
                "kl_div": 0.01,
                "lr": 1.0e-5,
                "lp_gap_max": 0.004,
                "is_ratio_max": 1.08,
            },
            {
                "step": 5,
                "arch": "MOE_SHARED",
                "obj": "RLVR",
                "reward_mean": 0.56,
                "reward_std": 0.29,
                "pass_rate": 0.56,
                "loss": 0.41,
                "entropy": 0.57,
                "response_len_mean": 870.0,
                "trunc_rate": 0.03,
                "format_valid_rate": 1.00,
                "think_rate": 0.99,
                "grad_norm": 0.92,
                "clip_frac": 0.03,
                "kl_div": 0.04,
                "lr": 1.0e-5,
                "lp_gap_max": 0.006,
                "is_ratio_max": 1.12,
            },
        ],
    )
    rollouts = _write_jsonl(
        tmp_path / "rollouts.jsonl",
        [
            {
                "step": 5,
                "task_id": f"task_{i}",
                "group_id": f"g_{i // 2}",
                "prompt": f"Solve problem #{i}",
                "completion": f"<think>Stepwise derivation {i}</think>Final answer: {i * 2}",
                "reward": 1.0 if i % 2 == 0 else 0.0,
                "stop_reason": "stop",
                "n_tokens": 120 + i * 5,
                "format_valid": True,
            }
            for i in range(10)
        ],
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "inspect_run.py"),
            "--metrics",
            str(metrics),
            "--rollouts",
            str(rollouts),
            "--kill-rules",
            str(kr),
            "--look",
            "3",
            "--seed",
            "7",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    data = json.loads(proc.stdout)
    assert data["status"] == "HEALTHY"
    assert data["healthy"] is True
    assert set(data["telemetry_groups"].keys()) == {
        "Outcome",
        "Behavior",
        "Optimizer",
        "Train-Infer Consistency",
    }
    assert data["abort_count"] == 0
    assert len(data["look_samples"]) == 3
    assert data["rollout_stats"]["total_rollouts"] == 10
    assert data["rollout_stats"]["empty_rate"] == 0.0

    # Also verify human-readable text output prints all 4 group headers and LOOK section
    proc_txt = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "inspect_run.py"),
            "--run-dir",
            str(tmp_path),
            "--kill-rules",
            str(kr),
            "--look",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_txt.returncode == 0
    for header in ("=== Outcome ===", "=== Behavior ===", "=== Optimizer ===", "=== Train-Infer Consistency ===", "=== LOOK Rollouts"):
        assert header in proc_txt.stdout


def test_exploding_and_collapsing_run_aborts_with_triage_links(tmp_path: Path) -> None:
    kr = tmp_path / "kill_rules.yaml"
    kr.write_text(SAMPLE_KILL_RULES_YAML, encoding="utf-8")

    metrics = _write_jsonl(
        tmp_path / "metrics.jsonl",
        [
            {
                "step": 0,
                "arch": "MOE_SHARED",
                "obj": "RLVR",
                "reward_mean": 0.45,
                "response_len_mean": 1000.0,
                "grad_norm": 1.0,
                "kl_div": 0.02,
                "lp_gap_max": 0.005,
            },
            {
                "step": 1,
                "arch": "MOE_SHARED",
                "obj": "RLVR",
                "reward_mean": 0.30,
                "response_len_mean": 550.0,
                "grad_norm": 6.5,
                "kl_div": 0.35,
                "lp_gap_max": 0.09,
            },
            {
                "step": 2,
                "arch": "MOE_SHARED",
                "obj": "RLVR",
                "reward_mean": 0.10,
                "response_len_mean": 480.0,
                "grad_norm": 8.2,
                "kl_div": 0.52,
                "lp_gap_max": 0.14,
            },
        ],
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "inspect_run.py"),
            "--metrics",
            str(metrics),
            "--kill-rules",
            str(kr),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    data = json.loads(proc.stdout)
    assert data["status"] == "ABORT"
    assert data["healthy"] is False
    fired_ids = {t["id"] for t in data["triggered_rules"]}
    assert "KILL-KL-EXPLOSION" in fired_ids
    assert "KILL-LP-GAP-DRIFT" in fired_ids
    assert "KILL-THINK-COLLAPSE" in fired_ids
    assert "KILL-GRAD-SPIKE-WARN" in fired_ids
    triage_links = {t["triage"] for t in data["triggered_rules"]}
    assert "playbooks/triage/T2_kl_spike.md#kl-explosion" in triage_links
    assert "playbooks/triage/T3_reasoning_collapse.md#think-drop" in triage_links


def test_mode_scoping_disables_think_shrink_kill_in_efficiency_mode(tmp_path: Path) -> None:
    kr = tmp_path / "kill_rules.yaml"
    kr.write_text(SAMPLE_KILL_RULES_YAML, encoding="utf-8")

    metrics = _write_jsonl(
        tmp_path / "metrics.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "DPO", "loss": 0.6, "response_len_mean": 1000.0, "kl_div": 0.01},
            {"step": 5, "arch": "DENSE", "obj": "DPO", "loss": 0.4, "response_len_mean": 600.0, "kl_div": 0.02},
        ],
    )

    # Standard DPO mode MUST abort on 40% drop
    r_std = ir.inspect_run(metrics, kill_rules_path=kr, mode="standard", allow_missing_rollouts=True)
    assert r_std["healthy"] is False
    assert any(t["id"] == "KILL-THINK-COLLAPSE" for t in r_std["triggered_rules"])

    # reasoning_efficiency mode MUST NOT abort on intentional 40% compression
    r_eff = ir.inspect_run(metrics, kill_rules_path=kr, mode="reasoning_efficiency", allow_missing_rollouts=True)
    assert r_eff["healthy"] is True
    assert not any(t["id"] == "KILL-THINK-COLLAPSE" for t in r_eff["triggered_rules"])


def test_nan_metric_fails_closed_as_abort(tmp_path: Path) -> None:
    kr = tmp_path / "kill_rules.yaml"
    kr.write_text(SAMPLE_KILL_RULES_YAML, encoding="utf-8")

    # Write raw JSONL containing string "NaN" (valid JSON) and verify fail-closed ABORT
    metrics = _write_jsonl(
        tmp_path / "metrics.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "RLVR", "kl_div": 0.01, "loss": 0.5},
            {"step": 1, "arch": "DENSE", "obj": "RLVR", "kl_div": "NaN", "loss": 0.5},
        ],
    )
    r = ir.inspect_run(metrics, kill_rules_path=kr)
    assert r["healthy"] is False
    assert r["status"] == "ABORT"
    assert any("NaN" in t["reason"] for t in r["triggered_rules"])


def test_non_numeric_metadata_ignored_while_known_metric_nan_aborts(tmp_path: Path) -> None:
    kr = tmp_path / "kill_rules.yaml"
    kr.write_text(SAMPLE_KILL_RULES_YAML, encoding="utf-8")

    metrics = _write_jsonl(
        tmp_path / "metrics.jsonl",
        [
            {
                "step": 0,
                "arch": "DENSE",
                "obj": "RLVR",
                "run_id": "exp-2026-12-08",
                "phase": "p1_smoke",
                "git_sha": "deadbeef1234",
                "notes": "baseline step",
                "loss": 0.5,
                "kl_div": 0.01,
                "lp_gap_max": 0.002,
                "response_len_mean": 500.0,
                "grad_norm": 1.0,
            },
            {
                "step": 2,
                "arch": "DENSE",
                "obj": "RLVR",
                "run_id": "exp-2026-12-08",
                "phase": "p1_smoke",
                "git_sha": "deadbeef1234",
                "notes": "clean step",
                "loss": 0.4,
                "kl_div": 0.02,
                "lp_gap_max": 0.003,
                "response_len_mean": 490.0,
                "grad_norm": 1.1,
            },
        ],
    )
    r = ir.inspect_run(metrics, kill_rules_path=kr, allow_missing_rollouts=True)
    assert r["status"] == "HEALTHY"
    assert r["anomalies"] == []

    # Invalid non-numeric string inside a KNOWN numeric key MUST still abort
    metrics_bad = _write_jsonl(
        tmp_path / "metrics_bad.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.01, "proj_kept": "not_a_num"},
        ],
    )
    r_bad = ir.inspect_run(metrics_bad, kill_rules_path=kr, allow_missing_rollouts=True)
    assert r_bad["status"] == "ABORT"
    assert any(t["metric"] == "proj_kept" for t in r_bad["triggered_rules"])


def test_mode_validation_rejects_unknown_and_efficiency_typo(tmp_path: Path) -> None:
    kr = tmp_path / "kill_rules.yaml"
    kr.write_text(SAMPLE_KILL_RULES_YAML, encoding="utf-8")
    metrics = _write_jsonl(tmp_path / "metrics.jsonl", [{"step": 0, "loss": 0.5, "kl_div": 0.01}])

    p_typo = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "inspect_run.py"), "--metrics", str(metrics), "--kill-rules", str(kr), "--mode", "efficiency"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_typo.returncode == 1
    assert "reasoning_efficiency" in p_typo.stderr

    p_bad = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "inspect_run.py"), "--metrics", str(metrics), "--kill-rules", str(kr), "--mode", "bogus_mode"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bad.returncode == 1
    assert "Unknown mode" in p_bad.stderr


def test_incomplete_on_missing_rollouts_or_empty_metrics_and_reports_not_evaluated(tmp_path: Path) -> None:
    kr = tmp_path / "kill_rules.yaml"
    kr.write_text(SAMPLE_KILL_RULES_YAML, encoding="utf-8")

    # 1. Metrics-only single stub row {"step": 1} MUST NOT return HEALTHY
    stub_metrics = _write_jsonl(tmp_path / "stub.jsonl", [{"step": 1}])
    p_stub = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "inspect_run.py"), "--metrics", str(stub_metrics), "--kill-rules", str(kr), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_stub.returncode == 1
    sdata = json.loads(p_stub.stdout)
    assert sdata["status"] == "INCOMPLETE"
    assert sdata["healthy"] is False
    assert len(sdata["rules_not_evaluated"]) > 0
    assert len(sdata["incomplete_reasons"]) > 0

    # 2. Full metrics WITHOUT rollouts.jsonl returns INCOMPLETE (exit 1) unless waived
    full_metrics = _write_jsonl(
        tmp_path / "full.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.01, "lp_gap_max": 0.002, "response_len_mean": 500.0, "grad_norm": 1.0},
            {"step": 2, "arch": "DENSE", "obj": "RLVR", "loss": 0.4, "kl_div": 0.02, "lp_gap_max": 0.003, "response_len_mean": 490.0, "grad_norm": 1.1},
        ],
    )
    p_no_roll = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "inspect_run.py"), "--metrics", str(full_metrics), "--kill-rules", str(kr), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_no_roll.returncode == 1
    nrdata = json.loads(p_no_roll.stdout)
    assert nrdata["status"] == "INCOMPLETE"
    assert any("rollouts.jsonl" in r for r in nrdata["incomplete_reasons"])


def test_baseline_zero_floor_min_steps_step_number_midrun_streak_and_merge_stage(tmp_path: Path) -> None:
    real_kr = REPO_ROOT / "reference" / "kill_rules.yaml"

    # 1. Baseline 0.0 trunc_rate surging to 0.15 MUST fire KILL-TRUNC-SURGE via abs_floor
    m_trunc = _write_jsonl(
        tmp_path / "trunc.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.01, "trunc_rate": 0.0},
            {"step": 2, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.01, "trunc_rate": 0.12},
            {"step": 3, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.01, "trunc_rate": 0.14},
            {"step": 4, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.01, "trunc_rate": 0.18},
        ],
    )
    r_trunc = ir.inspect_run(m_trunc, kill_rules_path=real_kr, allow_missing_rollouts=True)
    assert any(t["id"] == "KILL-TRUNC-SURGE" for t in r_trunc["triggered_rules"])

    # 2. Sparse logging at steps [0, 16] (2 rows) MUST fire KILL-DEAD-UPDATE (step >= 16, not len >= 16)
    m_dead = _write_jsonl(
        tmp_path / "dead.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "SFT", "loss": 0.5, "grad_norm": 1.0, "rel_weight_delta": 0.0},
            {"step": 16, "arch": "DENSE", "obj": "SFT", "loss": 0.5, "grad_norm": 1.0, "rel_weight_delta": 1e-6},
        ],
    )
    r_dead = ir.inspect_run(m_dead, kill_rules_path=real_kr, allow_missing_rollouts=True)
    assert any(t["id"] == "KILL-DEAD-UPDATE" and t["step"] == 16 for t in r_dead["triggered_rules"])

    # 3. Mid-run KL explosion masked by a later dip MUST still fire KILL-KL-EXPLOSION
    m_mid = _write_jsonl(
        tmp_path / "mid.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.01},
            {"step": 1, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.40},
            {"step": 2, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.55},
            {"step": 3, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.03},
        ],
    )
    r_mid = ir.inspect_run(m_mid, kill_rules_path=real_kr, allow_missing_rollouts=True)
    assert any(t["id"] == "KILL-KL-EXPLOSION" and t["step"] == 2 for t in r_mid["triggered_rules"])

    # 4. --obj MERGE automatically infers stage=MERGE and evaluates KILL-MERGE-WASHOUT without needing rollouts
    m_merge_bad = _write_jsonl(tmp_path / "merge_bad.jsonl", [{"step": 0, "proj_kept": 0.25}])
    r_mb = ir.inspect_run(m_merge_bad, kill_rules_path=real_kr, obj="MERGE")
    assert r_mb["scope"]["stage"] == "MERGE"
    assert r_mb["status"] == "ABORT"
    assert any(t["id"] == "KILL-MERGE-WASHOUT" for t in r_mb["triggered_rules"])

    m_merge_ok = _write_jsonl(tmp_path / "merge_ok.jsonl", [{"step": 0, "proj_kept": 0.99}])
    r_mo = ir.inspect_run(m_merge_ok, kill_rules_path=real_kr, obj="MERGE")
    assert r_mo["scope"]["stage"] == "MERGE"
    assert r_mo["status"] == "HEALTHY"
    assert r_mo["healthy"] is True


def test_per_group_diversity_and_tail_look_view(tmp_path: Path) -> None:
    kr = tmp_path / "kill_rules.yaml"
    kr.write_text(SAMPLE_KILL_RULES_YAML, encoding="utf-8")

    metrics = _write_jsonl(
        tmp_path / "metrics.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.01, "lp_gap_max": 0.002, "response_len_mean": 500.0, "grad_norm": 1.0},
            {"step": 2, "arch": "DENSE", "obj": "RLVR", "loss": 0.4, "kl_div": 0.02, "lp_gap_max": 0.002, "response_len_mean": 490.0, "grad_norm": 1.0},
        ],
    )
    # 2 prompt groups, each with 4 identical clones (global unique ratio = 2/8 = 0.25, min_group_unique_count = 1)
    long_tail = "LOOP_TAIL_MARKER_999"
    rollouts = _write_jsonl(
        tmp_path / "rollouts.jsonl",
        [
            {
                "step": 2,
                "task_id": f"t_{g}",
                "group_id": f"grp_{g}",
                "prompt": f"Prompt {g}",
                "completion": ("A" * 600) + f"_{g}_" + long_tail,
                "reward": 0.0,
                "stop_reason": "length",
                "n_tokens": 512,
                "format_valid": True,
            }
            for g in range(2)
            for _ in range(4)
        ],
    )

    stats, _ = ir.sample_look_rollouts(ir._load_jsonl(rollouts), k=2, seed=1)
    assert stats["diversity_grouping"] == "per_group"
    assert stats["group_count"] == 2
    assert stats["min_group_unique_count"] == 1
    assert stats["unique_completion_ratio"] == 0.25

    p_tail = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "inspect_run.py"),
            "--metrics",
            str(metrics),
            "--rollouts",
            str(rollouts),
            "--kill-rules",
            str(kr),
            "--look",
            "1",
            "--max-chars",
            "80",
            "--tail",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_tail.returncode == 0
    assert "tail:" in p_tail.stdout
    assert long_tail in p_tail.stdout


def test_schema_errors_fail_closed_and_print_in_report(tmp_path: Path) -> None:
    kr = tmp_path / "kill_rules.yaml"
    kr.write_text(SAMPLE_KILL_RULES_YAML, encoding="utf-8")
    metrics = _write_jsonl(
        tmp_path / "bad_schema_metrics.jsonl",
        [
            {"step": -5, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "pass_rate": 2.5, "kl_div": 0.01, "lp_gap_max": 0.002, "response_len_mean": 500.0, "grad_norm": 1.0},
            {"step": 2, "arch": "DENSE", "obj": "RLVR", "loss": 0.4, "pass_rate": 0.5, "kl_div": 0.02, "lp_gap_max": 0.003, "response_len_mean": 490.0, "grad_norm": 1.0},
        ],
    )
    rollouts = _write_jsonl(
        tmp_path / "bad_schema_rollouts.jsonl",
        [{"step": 2, "completion": "missing prompt and reward", "stop_reason": "INVALID_ENUM"}],
    )
    p = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "inspect_run.py"), "--metrics", str(metrics), "--rollouts", str(rollouts), "--kill-rules", str(kr), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 1
    data = json.loads(p.stdout)
    assert data["status"] == "INCOMPLETE"
    assert data["healthy"] is False
    assert len(data["schema_errors"]) >= 2

    p_txt = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "inspect_run.py"), "--metrics", str(metrics), "--rollouts", str(rollouts), "--kill-rules", str(kr)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_txt.returncode == 1
    assert "=== Schema Errors" in p_txt.stdout


def test_missing_files_zero_rules_missing_abort_metric_and_unknown_op_fail_closed(tmp_path: Path) -> None:
    metrics = _write_jsonl(
        tmp_path / "metrics.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.01, "grad_norm": 1.0},
            {"step": 1, "arch": "DENSE", "obj": "RLVR", "loss": 0.4, "kl_div": 0.02, "grad_norm": 1.0},
        ],
    )
    # Missing explicit --kill-rules must fail closed (FileNotFoundError -> exit 1)
    p_mkr = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "inspect_run.py"), "--metrics", str(metrics), "--kill-rules", str(tmp_path / "nope.yaml"), "--allow-missing-rollouts"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_mkr.returncode == 1
    assert "not found" in p_mkr.stderr

    # Missing explicit --rollouts must fail closed
    kr = tmp_path / "kill_rules.yaml"
    kr.write_text(SAMPLE_KILL_RULES_YAML, encoding="utf-8")
    p_mrl = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "inspect_run.py"), "--metrics", str(metrics), "--rollouts", str(tmp_path / "nope_rollouts.jsonl"), "--kill-rules", str(kr)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_mrl.returncode == 1
    assert "not found" in p_mrl.stderr

    # Zero kill rules loaded -> INCOMPLETE, exit 1
    empty_kr = tmp_path / "empty_kr.yaml"
    empty_kr.write_text("# empty\n", encoding="utf-8")
    r_empty = ir.inspect_run(metrics, kill_rules_path=empty_kr, allow_missing_rollouts=True)
    assert r_empty["status"] == "INCOMPLETE"
    assert r_empty["healthy"] is False

    # Missing required in-scope ABORT metric (lp_gap_max & response_len_mean missing while kl_div present) -> INCOMPLETE
    r_miss = ir.inspect_run(metrics, kill_rules_path=kr, allow_missing_rollouts=True)
    assert r_miss["status"] == "INCOMPLETE"
    assert r_miss["healthy"] is False
    assert any("missing required metrics" in reason for reason in r_miss["incomplete_reasons"])

    # Unknown/typoed op in kill_rules.yaml -> ValueError (CLI exit 1), never evaluated pass
    bad_op_kr = tmp_path / "bad_op.yaml"
    bad_op_kr.write_text(SAMPLE_KILL_RULES_YAML.replace("op: gt", "op: gttt", 1), encoding="utf-8")
    p_op = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "inspect_run.py"), "--metrics", str(metrics), "--kill-rules", str(bad_op_kr), "--allow-missing-rollouts"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_op.returncode == 1
    assert "Unknown kill rule op" in p_op.stderr


def test_zero_indexed_two_step_p1_trace_triggers_min_steps_2_abort_rules(tmp_path: Path) -> None:
    real_kr = REPO_ROOT / "reference" / "kill_rules.yaml"
    metrics = _write_jsonl(
        tmp_path / "p1_2step.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 10.0, "loop_rate": 0.90, "think_rate": 0.0, "format_valid_rate": 0.0, "lp_gap_max": 0.002, "trunc_rate": 0.01, "response_len_mean": 500.0, "reward_std": 0.3},
            {"step": 1, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 10.0, "loop_rate": 0.90, "think_rate": 0.0, "format_valid_rate": 0.0, "lp_gap_max": 0.002, "trunc_rate": 0.01, "response_len_mean": 500.0, "reward_std": 0.3},
        ],
    )
    r = ir.inspect_run(metrics, kill_rules_path=real_kr, allow_missing_rollouts=True)
    assert r["status"] == "ABORT"
    assert r["healthy"] is False
    fired = {t["id"] for t in r["triggered_rules"]}
    assert {"KILL-KL-EXPLOSION", "KILL-LOOP-RATE-HIGH", "KILL-THINK-RATE-EXTINCTION", "KILL-FORMAT-VALID-DROP"} <= fired


def test_mode_default_alias_strict_step_parser_warn_exit_code_and_merge_overshoot(tmp_path: Path) -> None:
    kr = tmp_path / "kill_rules.yaml"
    kr.write_text(SAMPLE_KILL_RULES_YAML, encoding="utf-8")
    real_kr = REPO_ROOT / "reference" / "kill_rules.yaml"

    # 1. --mode default normalizes to 'standard'
    clean_m = _write_jsonl(
        tmp_path / "clean.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.01, "lp_gap_max": 0.002, "response_len_mean": 500.0, "grad_norm": 1.0},
            {"step": 1, "arch": "DENSE", "obj": "RLVR", "loss": 0.4, "kl_div": 0.02, "lp_gap_max": 0.003, "response_len_mean": 495.0, "grad_norm": 1.1},
        ],
    )
    r_def = ir.inspect_run(clean_m, kill_rules_path=kr, mode="default", allow_missing_rollouts=True)
    assert r_def["status"] == "HEALTHY"
    assert r_def["scope"]["mode"] == "standard"

    # 2. {"step": null} raises clean ValueError (CLI exit 1, no traceback)
    null_step = _write_jsonl(tmp_path / "null_step.jsonl", [{"step": None, "loss": 0.5}])
    p_null = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "inspect_run.py"), "--metrics", str(null_step), "--kill-rules", str(kr), "--allow-missing-rollouts"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_null.returncode == 1
    assert "Traceback" not in p_null.stderr
    assert "Invalid 'step'" in p_null.stderr

    # 3. WARN status exits 1 by default and 0 only with --allow-warn
    warn_m = _write_jsonl(
        tmp_path / "warn_only.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.01, "lp_gap_max": 0.002, "response_len_mean": 500.0, "grad_norm": 25.0},
            {"step": 1, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "kl_div": 0.01, "lp_gap_max": 0.002, "response_len_mean": 500.0, "grad_norm": 1.0},
            {"step": 2, "arch": "DENSE", "obj": "RLVR", "loss": 0.4, "kl_div": 0.01, "lp_gap_max": 0.002, "response_len_mean": 500.0, "grad_norm": 1.1},
            {"step": 3, "arch": "DENSE", "obj": "RLVR", "loss": 0.4, "kl_div": 0.01, "lp_gap_max": 0.002, "response_len_mean": 500.0, "grad_norm": 0.9},
            {"step": 4, "arch": "DENSE", "obj": "RLVR", "loss": 0.4, "kl_div": 0.01, "lp_gap_max": 0.002, "response_len_mean": 500.0, "grad_norm": 7.0},
            {"step": 5, "arch": "DENSE", "obj": "RLVR", "loss": 0.4, "kl_div": 0.01, "lp_gap_max": 0.002, "response_len_mean": 500.0, "grad_norm": 8.0},
        ],
    )
    p_warn_strict = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "inspect_run.py"), "--metrics", str(warn_m), "--kill-rules", str(kr), "--allow-missing-rollouts", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_warn_strict.returncode == 1
    wdata = json.loads(p_warn_strict.stdout)
    assert wdata["status"] == "WARN"
    assert wdata["healthy"] is False
    # Also confirms post-warmup median baseline caught the spike despite step-0 warmup transient 25.0
    assert any(t["id"] == "KILL-GRAD-SPIKE-WARN" for t in wdata["triggered_rules"])

    p_warn_allow = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "inspect_run.py"), "--metrics", str(warn_m), "--kill-rules", str(kr), "--allow-missing-rollouts", "--allow-warn", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_warn_allow.returncode == 0
    assert json.loads(p_warn_allow.stdout)["healthy"] is True

    # 4. KILL-MERGE-OVERSHOOT catches proj_kept > 1.10
    m_over = _write_jsonl(tmp_path / "merge_over.jsonl", [{"step": 0, "proj_kept": 2.5}])
    r_over = ir.inspect_run(m_over, kill_rules_path=real_kr, obj="MERGE")
    assert r_over["status"] == "ABORT"
    assert any(t["id"] == "KILL-MERGE-OVERSHOOT" for t in r_over["triggered_rules"])


def test_r3_audit_offline_sft_empty_rollouts_zero_baseline_and_abs_floor_zero(tmp_path: Path) -> None:
    real_kr = REPO_ROOT / "reference" / "kill_rules.yaml"

    # 1. P1-1: Clean offline SFT TRAIN trace (loss, grad_norm, kl_div) exits 0 (HEALTHY)
    sft_m = _write_jsonl(
        tmp_path / "sft_train.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "SFT", "loss": 1.20, "grad_norm": 1.0, "kl_div": 0.01},
            {"step": 1, "arch": "DENSE", "obj": "SFT", "loss": 1.05, "grad_norm": 1.1, "kl_div": 0.01},
            {"step": 2, "arch": "DENSE", "obj": "SFT", "loss": 0.92, "grad_norm": 0.9, "kl_div": 0.02},
            {"step": 3, "arch": "DENSE", "obj": "SFT", "loss": 0.85, "grad_norm": 1.0, "kl_div": 0.02},
        ],
    )
    p_sft = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "inspect_run.py"),
            "--metrics",
            str(sft_m),
            "--kill-rules",
            str(real_kr),
            "--allow-missing-rollouts",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_sft.returncode == 0, p_sft.stdout + p_sft.stderr
    sft_data = json.loads(p_sft.stdout)
    assert sft_data["status"] == "HEALTHY"
    assert sft_data["healthy"] is True

    # Online RLVR TRAIN trace missing loop_rate MUST still fail closed (INCOMPLETE, rc=1)
    rlvr_m = _write_jsonl(
        tmp_path / "rlvr_missing_loop.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "grad_norm": 1.0, "kl_div": 0.01},
            {"step": 1, "arch": "DENSE", "obj": "RLVR", "loss": 0.4, "grad_norm": 1.0, "kl_div": 0.01},
            {"step": 2, "arch": "DENSE", "obj": "RLVR", "loss": 0.3, "grad_norm": 1.0, "kl_div": 0.02},
        ],
    )
    p_rlvr = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "inspect_run.py"),
            "--metrics",
            str(rlvr_m),
            "--kill-rules",
            str(real_kr),
            "--allow-missing-rollouts",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_rlvr.returncode == 1
    rlvr_data = json.loads(p_rlvr.stdout)
    assert rlvr_data["status"] == "INCOMPLETE"
    assert any("KILL-LOOP-RATE-HIGH" in r for r in rlvr_data["incomplete_reasons"])

    # 2. P1-2: Empty rollouts.jsonl in text mode MUST NOT crash with KeyError
    empty_roll = tmp_path / "empty_rollouts.jsonl"
    empty_roll.write_text("", encoding="utf-8")
    p_txt = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "inspect_run.py"),
            "--metrics",
            str(sft_m),
            "--rollouts",
            str(empty_roll),
            "--kill-rules",
            str(real_kr),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_txt.returncode == 1
    assert "Traceback" not in p_txt.stderr
    assert "KeyError" not in p_txt.stderr
    assert "LOOK Rollouts (n=0" in p_txt.stdout

    # 3. P1-3a: delta_pct_drop_gt with baseline <= 0 fails closed (invalid_baseline -> INCOMPLETE)
    zero_base_m = _write_jsonl(
        tmp_path / "zero_baseline.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "SFT", "loss": 0.5, "grad_norm": 1.0, "response_len_mean": 0.0},
            {"step": 1, "arch": "DENSE", "obj": "SFT", "loss": 0.4, "grad_norm": 1.0, "response_len_mean": 0.0},
            {"step": 2, "arch": "DENSE", "obj": "SFT", "loss": 0.3, "grad_norm": 1.0, "response_len_mean": 0.0},
        ],
    )
    r_zb = ir.inspect_run(zero_base_m, kill_rules_path=real_kr, allow_missing_rollouts=True)
    assert r_zb["status"] == "INCOMPLETE"
    assert "KILL-THINK-LEN-COLLAPSE" not in r_zb["rules_evaluated"]
    assert any("invalid_baseline" in item["reason"] for item in r_zb["rules_not_evaluated"])

    # 4. P1-3b: explicit abs_floor: 0.0 is respected (not silently replaced by DEFAULT_RATIO_ABS_FLOOR=0.02)
    kr_zero_floor = tmp_path / "kr_zero_floor.yaml"
    kr_zero_floor.write_text(
        """- id: KILL-RATIO-ZERO-FLOOR
  title: Ratio surge with explicit abs_floor 0.0
  status: active
  tier: T1:UNIV
  arch: [ALL]
  obj: [ALL]
  stage: [TRAIN]
  basis: MEASURED
  confidence: HIGH
  metric: trunc_rate
  op: ratio_to_baseline_gt
  threshold: 2.0
  severity: ABORT
  min_steps: 2
  streak: 1
  baseline_warmup_steps: 0
  abs_floor: 0.0
  applies_when: Test explicit zero floor.
  wrong_if: Never.
  triage: playbooks/triage/T4_loops_and_cutoffs.md
  recovery: Halt.
""",
        encoding="utf-8",
    )
    small_ratio_m = _write_jsonl(
        tmp_path / "small_ratio.jsonl",
        [
            {"step": 0, "arch": "DENSE", "obj": "RLVR", "loss": 0.5, "grad_norm": 1.0, "trunc_rate": 0.005},
            {"step": 1, "arch": "DENSE", "obj": "RLVR", "loss": 0.4, "grad_norm": 1.0, "trunc_rate": 0.015},
        ],
    )
    r_zf = ir.inspect_run(small_ratio_m, kill_rules_path=kr_zero_floor, allow_missing_rollouts=True)
    assert r_zf["status"] == "ABORT"
    assert any(t["id"] == "KILL-RATIO-ZERO-FLOOR" for t in r_zf["triggered_rules"])


def test_r4_enum_validation_zero_in_scope_2step_sft_preflight_and_offline_distill(tmp_path: Path) -> None:
    real_kr = REPO_ROOT / "reference" / "kill_rules.yaml"

    exploding = _write_jsonl(
        tmp_path / "exploding_2step.jsonl",
        [
            {"step": 0, "loss": 5.0, "grad_norm": 9999.0, "kl_div": 99.0},
            {"step": 1, "loss": 9.0, "grad_norm": 9999.0, "kl_div": 99.0},
        ],
    )

    # 1. P0-1a: Unknown --stage / --obj / --arch rejected with exit code 2 (and ScopeEnumError / ValueError)
    for bad_flag, bad_val in (("--stage", "TRAINING"), ("--obj", "GRPO"), ("--arch", "BOGUS")):
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "inspect_run.py"),
                "--metrics",
                str(exploding),
                "--kill-rules",
                str(real_kr),
                "--allow-missing-rollouts",
                bad_flag,
                bad_val,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, f"{bad_flag}={bad_val}: {proc.stdout} {proc.stderr}"
        assert "Unknown" in proc.stderr

    # 2. P0-1b: Valid enums yielding in_scope_count == 0 MUST fail closed as INCOMPLETE (never HEALTHY)
    merge_clean = _write_jsonl(tmp_path / "merge_only.jsonl", [{"step": 0, "proj_kept": 0.99}])
    r_zero_scope = ir.inspect_run(
        merge_clean,
        kill_rules_path=real_kr,
        arch="DENSE",
        obj="SFT",
        stage="MERGE",
        allow_missing_rollouts=True,
    )
    assert r_zero_scope["kill_rules_in_scope"] == 0
    assert r_zero_scope["status"] == "INCOMPLETE"
    assert r_zero_scope["healthy"] is False

    # 3. P0-1c: Exploding 2-step trace under --stage PREFLIGHT --obj SFT and TRAIN --obj SFT -> ABORT (rc=1)
    for stage_name in ("PREFLIGHT", "TRAIN"):
        p_exp = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "inspect_run.py"),
                "--metrics",
                str(exploding),
                "--kill-rules",
                str(real_kr),
                "--arch",
                "DENSE",
                "--obj",
                "SFT",
                "--stage",
                stage_name,
                "--allow-missing-rollouts",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_exp.returncode == 1, p_exp.stdout + p_exp.stderr
        edata = json.loads(p_exp.stdout)
        assert edata["status"] == "ABORT"
        assert any(t["id"] == "KILL-GRAD-NORM-EXPLOSION" for t in edata["triggered_rules"])

    # 4. P0-1d: Clean 2-step SFT trace (step 0, 1) passes HEALTHY (rc=0) on both TRAIN and PREFLIGHT
    clean_sft_2 = _write_jsonl(
        tmp_path / "clean_sft_2step.jsonl",
        [
            {"step": 0, "loss": 1.25, "grad_norm": 1.1},
            {"step": 1, "loss": 1.10, "grad_norm": 1.0},
        ],
    )
    for stage_name in ("TRAIN", "PREFLIGHT"):
        p_sft = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "inspect_run.py"),
                "--metrics",
                str(clean_sft_2),
                "--kill-rules",
                str(real_kr),
                "--arch",
                "DENSE",
                "--obj",
                "SFT",
                "--stage",
                stage_name,
                "--allow-missing-rollouts",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_sft.returncode == 0, p_sft.stdout + p_sft.stderr
        sdata = json.loads(p_sft.stdout)
        assert sdata["status"] == "HEALTHY"
        assert sdata["kill_rules_evaluated"] >= 1

    # 5. P1-1: Clean 4-step offline DISTILL trace passes HEALTHY (rc=0) without lp_gap_max,
    #    while logging lp_gap_max > 0.05 STILL triggers KILL-LP-GAP-ABORT (ABORT, rc=1).
    clean_distill = _write_jsonl(
        tmp_path / "clean_distill.jsonl",
        [
            {"step": i, "loss": 1.0 - 0.1 * i, "grad_norm": 1.0, "kl_div": 0.02}
            for i in range(4)
        ],
    )
    p_dist = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "inspect_run.py"),
            "--metrics",
            str(clean_distill),
            "--kill-rules",
            str(real_kr),
            "--arch",
            "DENSE",
            "--obj",
            "DISTILL",
            "--stage",
            "TRAIN",
            "--allow-missing-rollouts",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_dist.returncode == 0, p_dist.stdout + p_dist.stderr
    assert json.loads(p_dist.stdout)["status"] == "HEALTHY"

    bad_distill = _write_jsonl(
        tmp_path / "bad_distill_lpgap.jsonl",
        [
            {"step": 0, "loss": 1.0, "grad_norm": 1.0, "kl_div": 0.02, "lp_gap_max": 0.12},
            {"step": 1, "loss": 0.9, "grad_norm": 1.0, "kl_div": 0.02, "lp_gap_max": 0.14},
        ],
    )
    r_bd = ir.inspect_run(
        bad_distill,
        kill_rules_path=real_kr,
        arch="DENSE",
        obj="DISTILL",
        stage="TRAIN",
        allow_missing_rollouts=True,
    )
    assert r_bd["status"] == "ABORT"
    assert any(t["id"] == "KILL-LP-GAP-ABORT" for t in r_bd["triggered_rules"])


def test_missing_step_trace_schema_fails_closed(tmp_path: Path, monkeypatch) -> None:
    real_kr = REPO_ROOT / "reference" / "kill_rules.yaml"
    clean_sft = _write_jsonl(
        tmp_path / "clean_sft.jsonl",
        [
            {"step": 0, "loss": 1.2, "grad_norm": 1.0},
            {"step": 1, "loss": 1.1, "grad_norm": 0.9},
        ],
    )
    missing_schema = tmp_path / "does_not_exist_step_trace.schema.json"
    monkeypatch.setattr(ir._vp, "DEFAULT_STEP_TRACE_SCHEMA_PATH", missing_schema)
    raised = False
    try:
        ir.inspect_run(
            clean_sft,
            kill_rules_path=real_kr,
            arch="DENSE",
            obj="SFT",
            stage="TRAIN",
            allow_missing_rollouts=True,
        )
    except FileNotFoundError as exc:
        raised = "step trace schema file not found" in str(exc)
    assert raised, "inspect_run must fail closed with FileNotFoundError when step_trace.schema.json is missing"
