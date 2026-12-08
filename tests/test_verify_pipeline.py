"""Unit and CLI tests for scripts/verify_pipeline.py (step-0 math invariants + integrated G1-G9 guards).

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_pipeline as vp  # noqa: E402


def test_grad_accum_length_invariance_pass_and_fail() -> None:
    mbs = [(2.0, 10), (0.5, 500)]
    exact, naive, total = vp.compute_token_normalized_ga_loss(mbs, mode="mean")
    assert total == 510
    assert math.isclose(exact, (20.0 + 250.0) / 510.0)
    assert math.isclose(naive, 1.25)

    r_ok = vp.check_grad_accum_length_invariance(mbs, reported_loss=exact)
    assert r_ok.passed is True
    assert r_ok.status == "PASS"

    r_bad = vp.check_grad_accum_length_invariance(mbs, reported_loss=naive)
    assert r_bad.passed is False
    assert r_bad.status == "FAIL"
    assert "length-bias" in r_bad.message

    r_sum = vp.check_grad_accum_length_invariance([(20.0, 10), (250.0, 500)], reported_loss=exact, mode="sum")
    assert r_sum.passed is True

    # Fail closed when neither reported_loss nor reducer is supplied
    r_missing = vp.check_grad_accum_length_invariance(mbs)
    assert r_missing.passed is False
    assert r_missing.status == "FAIL"


def test_replay_token_mass_catches_row_ratio_dilution() -> None:
    task = [[1.0] * 400 for _ in range(8)]
    replay_good = [[1.0] * 400 for _ in range(2)]
    replay_diluted = [[1.0] * 49 for _ in range(2)]

    r_ok = vp.check_replay_token_mass(task, replay_good, target_share=0.20, tol=0.05)
    assert r_ok.passed is True

    r_bad = vp.check_replay_token_mass(task, replay_diluted, target_share=0.20, tol=0.05)
    assert r_bad.passed is False
    assert r_bad.metrics["row_share"] == pytest.approx(0.20)
    assert r_bad.metrics["actual_share"] < 0.04

    r_neg = vp.check_replay_token_mass([-1.0, 2.0], [1.0], target_share=0.33)
    assert r_neg.passed is False


def test_dpo_prompt_anchored_mask_and_eos_symmetry() -> None:
    full_ids = [10, 99, 12, 200, 201, 30, 40, 41, 31, 98, 99]
    prompt_len = 3
    eos_ids = {98, 99}
    zero_spans = [(3, 5)]
    mask = vp.build_span_dpo_weights(
        full_ids=full_ids,
        prompt_len=prompt_len,
        tell_spans=[(6, 8)],
        eos_ids=eos_ids,
        zero_spans=zero_spans,
    )
    targets = full_ids[1:]
    assert len(mask) == len(targets)
    assert mask[5] == 6.0  # shifted index 6-1=5

    r_ok = vp.check_dpo_prompt_anchored_mask(prompt_len, len(full_ids), mask, targets, eos_ids=eos_ids, zero_spans=zero_spans)
    assert r_ok.passed is True

    # Plant prompt leak
    bad_prompt = list(mask)
    bad_prompt[1] = 1.0
    assert vp.check_dpo_prompt_anchored_mask(prompt_len, len(full_ids), bad_prompt, targets, eos_ids=eos_ids).passed is False

    # Plant zero-span (<think>) leak
    bad_zero = list(mask)
    bad_zero[2] = 1.0
    assert vp.check_dpo_prompt_anchored_mask(prompt_len, len(full_ids), bad_zero, targets, eos_ids=eos_ids, zero_spans=zero_spans).passed is False

    # Plant trailing EOS off-by-one leak
    bad_eos = list(mask)
    bad_eos[-1] = 1.0
    assert vp.check_dpo_prompt_anchored_mask(prompt_len, len(full_ids), bad_eos, targets, eos_ids=eos_ids).passed is False
    assert vp.check_dpo_pair_eos_symmetry(mask, targets, mask, targets, eos_ids).passed is True
    assert vp.check_dpo_pair_eos_symmetry(mask, targets, bad_eos, targets, eos_ids).passed is False


def test_grpo_exhaustive_3g_advantage_signs() -> None:
    r_ok = vp.check_grpo_advantage_signs(group_size=8, r_clean=1.0, r_slop=0.10, r_fail=0.0, clamp_zero_clean=True)
    assert r_ok.passed is True
    assert r_ok.metrics["total_outcomes"] == 3**8

    r_high = vp.check_grpo_advantage_signs(group_size=8, r_clean=1.0, r_slop=0.25, r_fail=0.0, clamp_zero_clean=True)
    assert r_high.passed is False
    assert r_high.metrics["mixed_violation_patterns"] > 0

    r_unclamped = vp.check_grpo_advantage_signs(group_size=8, r_clean=1.0, r_slop=0.10, r_fail=0.0, clamp_zero_clean=False)
    assert r_unclamped.passed is False
    assert r_unclamped.metrics["zero_clean_violation_patterns"] > 0


def test_compile_stub_ev_and_truncation_grad_mass() -> None:
    assert vp.check_compile_stub_ev(c_partial=0.10, p_genuine=0.20, q_compile_only=0.20).passed is True
    assert vp.check_compile_stub_ev(c_partial=0.30, p_genuine=0.20, q_compile_only=0.20).passed is False

    assert vp.check_truncation_grad_mass(short_grad_norm=1.0, long_trunc_grad_norm=1.1).passed is True
    assert vp.check_truncation_grad_mass(short_grad_norm=1.0, long_trunc_grad_norm=0.25).passed is False
    assert vp.check_truncation_grad_mass(short_grad_norm=float("nan"), long_trunc_grad_norm=1.0).passed is False


def test_bf16_sr_vs_rtn_merge_survival() -> None:
    rng = random.Random(123)
    n_elem = 15_000
    w_bf16 = vp.bf16_rtn([rng.gauss(0.0, 0.05) for _ in range(n_elem)])
    w_norm = math.sqrt(sum(x * x for x in w_bf16))
    raw_d = [rng.gauss(0.0, 1.0) for _ in range(n_elem)]
    d_norm = math.sqrt(sum(x * x for x in raw_d))
    delta = [x * (2e-4 * w_norm / d_norm) for x in raw_d]

    w_sr = vp.bf16_stochastic_round_merge(w_bf16, delta, seed=5)
    delta_sr = [a - b for a, b in zip(w_sr, w_bf16)]
    r_sr = vp.check_merge_survival(delta, delta_sr, min_proj_kept=0.80, max_proj_kept=1.20, min_cos_delta=0.05)
    assert r_sr.passed is True

    w_rtn = vp.bf16_rtn([a + b for a, b in zip(w_bf16, delta)])
    delta_rtn = [a - b for a, b in zip(w_rtn, w_bf16)]
    r_rtn = vp.check_merge_survival(delta, delta_rtn, min_proj_kept=0.80, max_proj_kept=1.20, min_cos_delta=0.05)
    assert r_rtn.passed is False
    assert r_rtn.metrics["proj_kept"] < 0.50


def test_lp_gap_pass_warn_and_abort() -> None:
    s = [-1.0, -0.5, -2.0]
    assert vp.check_lp_gap(s, [-1.002, -0.501, -2.003]).status == "PASS"
    # Single token at 0.02 below abort_thresh=0.05 with mean_gap=0.008 <= 0.01 must NOT warn (RLC-038 warns on mean)
    r_single = vp.check_lp_gap(s, [-1.02, -0.501, -2.003], warn_thresh=0.01, abort_thresh=0.05)
    assert r_single.status == "PASS" and r_single.passed is True
    # mean_gap = 0.0167 > 0.01 while max_gap = 0.02 <= 0.05 => WARN
    r_warn = vp.check_lp_gap(s, [-1.02, -0.515, -2.015], warn_thresh=0.01, abort_thresh=0.05)
    assert r_warn.status == "WARN" and r_warn.passed is True
    # max_gap = 0.08 > 0.05 => FAIL
    r_fail = vp.check_lp_gap(s, [-1.08, -0.501, -2.003], warn_thresh=0.01, abort_thresh=0.05)
    assert r_fail.status == "FAIL" and r_fail.passed is False


def test_merge_survival_defaults_and_wiseft_scale() -> None:
    # Default bounds are proj_kept in [0.90, 1.10], cos_delta >= 0.985
    assert vp.check_merge_survival([1.0, -2.0, 0.5], [0.98, -1.96, 0.49]).passed is True
    # proj_kept = 0.85 fails default [0.90, 1.10]
    assert vp.check_merge_survival([1.0, -2.0, 0.5], [0.85, -1.70, 0.425]).passed is False
    # cos_delta = 0.50 fails default min_cos_delta=0.985 even if proj_kept == 1.0
    assert vp.check_merge_survival([1.0, 0.0], [1.0, 1.5]).passed is False
    # WiSE-FT merge_scale=0.5 normalizes proj_kept / 0.5 -> 1.00 (PASS)
    r_wise = vp.check_merge_survival([1.0, -2.0, 0.5], [0.50, -1.00, 0.25], merge_scale=0.5)
    assert r_wise.passed is True
    assert r_wise.metrics["effective_proj_kept"] == pytest.approx(1.0)
    # WiSE-FT washout (0.20 / 0.50 = 0.40 < 0.90) -> FAIL
    assert vp.check_merge_survival([1.0, -2.0, 0.5], [0.20, -0.40, 0.10], merge_scale=0.5).passed is False


def test_kl_divergence_1d_and_2d() -> None:
    # 1D sampled-token Schulman k3 estimator
    r_ok = vp.check_kl_divergence([-1.0, -0.5, -2.0], [-1.005, -0.505, -2.005], max_kl=1e-3)
    assert r_ok.passed is True
    assert r_ok.metrics["mode"] == "schulman_k3"
    assert r_ok.metrics["kl_divergence"] >= 0.0

    r_bad = vp.check_kl_divergence([-1.0, -0.5, -2.0], [-1.25, -0.75, -2.30], max_kl=1e-3)
    assert r_bad.passed is False
    assert r_bad.metrics["kl_divergence"] > 1e-3

    # 2D exact categorical distributions
    p2 = [[-0.693147, -0.693147], [-0.223144, -1.609438]]
    q2_close = [[-0.70, -0.686], [-0.23, -1.58]]
    q2_far = [[-2.0, -0.145], [-1.609438, -0.223144]]
    r2_ok = vp.check_kl_divergence(p2, q2_close, max_kl=1e-3)
    assert r2_ok.passed is True
    assert r2_ok.metrics["mode"] == "exact_categorical"
    r2_bad = vp.check_kl_divergence(p2, q2_far, max_kl=1e-3)
    assert r2_bad.passed is False

    # Fail-closed on NaN and empty
    assert vp.check_kl_divergence([-1.0, float("nan")], [-1.0, -1.0]).passed is False
    assert vp.check_kl_divergence([], []).passed is False


def test_step_trace_schema_disjoint_oneof_and_new_metrics() -> None:
    # Valid step_metrics with all 4 newly added kill-rule metrics matches ONLY step_metrics
    ok_m, kind_m, errs_m = vp.validate_step_trace_record(
        {
            "step": 16,
            "arch": "MOE_SHARED",
            "obj": "MERGE",
            "stage": "MERGE",
            "mode": "standard",
            "rel_weight_delta": 0.004,
            "proj_kept": 0.99,
            "slop_audit_gap": 0.02,
            "offtarget_vocab_energy": 0.001,
            "run_id": "extra-metadata-allowed",
        }
    )
    assert ok_m is True and kind_m == "step_metrics" and errs_m == []

    # Valid rollout_record MUST match ONLY rollout_record (fixing broken oneOf overlap)
    ok_r, kind_r, errs_r = vp.validate_step_trace_record(
        {
            "step": 1,
            "task_id": "t1",
            "group_id": "g0",
            "prompt": "Solve 2+2",
            "completion": "4",
            "reward": 1.0,
            "stop_reason": "stop",
        }
    )
    assert ok_r is True and kind_r == "rollout_record" and errs_r == []

    # Invalid partial rollout (has completion, missing prompt/reward) rejected by both branches
    ok_bad, _, _ = vp.validate_step_trace_record({"step": 1, "completion": "partial"})
    assert ok_bad is False

    # Numeric bound violation (pass_rate > 1, rel_weight_delta < 0) rejected
    assert vp.validate_step_trace_record({"step": 0, "pass_rate": 1.5})[0] is False
    assert vp.validate_step_trace_record({"step": 0, "rel_weight_delta": -0.01})[0] is False
    assert vp.check_step_trace_schema([{"step": 0, "kl_div": 0.01}], expected_kind="step_metrics").passed is True


def test_integrated_trace_dir_runtime_guards(tmp_path: Path) -> None:
    (tmp_path / "guard_masks.json").write_text(
        json.dumps(
            {
                "input_ids": [1, 2, 10, 200, 30, 99],
                "prompt_len": 2,
                "chosen_mask": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
                "rejected_mask": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                "forbidden_rejected_ids": [200],
                "eos_ids": [99],
                "require_eos_unmasked": True,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "guard_advantages.json").write_text(
        json.dumps({"advantages": [[0.5, -0.5]], "replay_token_mass": 0.30}),
        encoding="utf-8",
    )
    results = vp.run_custom_guards(tmp_path, discover_plugin=False, allow_partial_guards=True)
    assert len(results) == 2
    assert all(r.passed for r in results)

    # Plant a failing advantage drift trace payload
    (tmp_path / "guard_advantages.json").write_text(
        json.dumps({"advantages": [[1.0, 1.0, -0.5]]}),
        encoding="utf-8",
    )
    bad_results = vp.run_custom_guards(tmp_path, discover_plugin=False, allow_partial_guards=True)
    assert any((r.name == "check_advantage_and_replay" and not r.passed) for r in bad_results)


def test_trace_dir_cli_fail_closed_empty_and_json_list_thresholds(tmp_path: Path) -> None:
    # 1. Empty trace dir MUST fail closed (exit 1) unless --allow-empty is passed
    empty_dir = tmp_path / "empty_trace"
    empty_dir.mkdir()
    p_empty = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "verify_pipeline.py"), "--trace-dir", str(empty_dir), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_empty.returncode == 1
    assert json.loads(p_empty.stdout)["passed"] is False

    p_allow = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "verify_pipeline.py"),
            "--trace-dir",
            str(empty_dir),
            "--allow-empty",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_allow.returncode == 0
    assert json.loads(p_allow.stdout)["passed"] is True

    # 2. G5 JSON list thresholds work cleanly (no TypeError crash) under --allow-partial-guards
    good_dir = tmp_path / "good_g5"
    good_dir.mkdir()
    (good_dir / "guard_kill_gate.json").write_text(
        json.dumps({"metrics": {"kl_div": 0.05}, "thresholds": {"kl_div": ["<=", 0.25]}}),
        encoding="utf-8",
    )
    p_g5 = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "verify_pipeline.py"),
            "--trace-dir",
            str(good_dir),
            "--allow-partial-guards",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_g5.returncode == 0, p_g5.stderr + p_g5.stdout
    assert json.loads(p_g5.stdout)["passed"] is True

    # 3. Empty {} payload and invalid kwargs return structured CheckResult(FAIL), no unhandled traceback
    bad_dir = tmp_path / "bad_payloads"
    bad_dir.mkdir()
    (bad_dir / "guard_masks.json").write_text("{}", encoding="utf-8")
    (bad_dir / "guard_advantages.json").write_text(json.dumps({"unknown_kwarg_xyz": 1}), encoding="utf-8")
    p_bad = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "verify_pipeline.py"),
            "--trace-dir",
            str(bad_dir),
            "--allow-partial-guards",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bad.returncode == 1
    assert "Traceback" not in p_bad.stderr
    bdata = json.loads(p_bad.stdout)
    assert bdata["passed"] is False
    assert len(bdata["results"]) == 2
    assert all(r["passed"] is False for r in bdata["results"])


def test_cli_self_test_and_verify_ledger_pass() -> None:
    p_self = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "verify_pipeline.py"), "--self-test", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_self.returncode == 0, p_self.stderr + p_self.stdout
    data = json.loads(p_self.stdout)
    assert data["passed"] is True
    assert len(data["records"]) >= 38
    assert all(rec["ok"] for rec in data["records"])

    p_ledger = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "verify_pipeline.py"),
            "--verify-ledger",
            str(REPO_ROOT / "reference" / "bugs.jsonl"),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ledger.returncode == 0, p_ledger.stderr + p_ledger.stdout
    ldata = json.loads(p_ledger.stdout)
    assert ldata["ok"] is True
    stats = ldata["stats"]
    assert stats["total"] >= 76
    assert stats["checkable"] + stats["uncheckable"] == stats["total"]
    assert stats["checkable"] > 0
    for expected_guard in (
        "check_batch_masks",
        "check_advantage_and_replay",
        "check_model_state_and_device",
        "check_rollout_diversity",
        "check_kill_gate_and_resume",
        "check_eval_harness",
        "check_remote_bundle_and_env",
        "check_merge_retention",
    ):
        assert stats["by_guard"].get(expected_guard, 0) >= 1


def test_check_merge_survival_modes_and_unknown_mode() -> None:
    rng = random.Random(77)
    n_elem = 20_000
    w_bf16 = vp.bf16_rtn([rng.gauss(0.0, 0.05) for _ in range(n_elem)])
    w_norm = math.sqrt(sum(x * x for x in w_bf16))
    raw_d = [rng.gauss(0.0, 1.0) for _ in range(n_elem)]
    d_norm = math.sqrt(sum(x * x for x in raw_d))
    delta = [x * (2e-4 * w_norm / d_norm) for x in raw_d]

    w_sr = vp.bf16_stochastic_round_merge(w_bf16, delta, seed=9)
    delta_sr = [a - b for a, b in zip(w_sr, w_bf16)]

    # Default mode="hybrid_exact" uses min_cos_delta=0.985 -> rejects SR's low directional cosine
    r_hyb = vp.check_merge_survival(delta, delta_sr)
    assert r_hyb.passed is False
    assert r_hyb.metrics["mode"] == "hybrid_exact"
    assert r_hyb.metrics["min_cos_delta"] == pytest.approx(0.985)

    # mode="stochastic_round" uses min_cos_delta=0.05 -> BF16 SR passes with default bounds!
    r_sr = vp.check_merge_survival(delta, delta_sr, mode="stochastic_round")
    assert r_sr.passed is True
    assert r_sr.metrics["mode"] == "stochastic_round"
    assert r_sr.metrics["min_cos_delta"] == pytest.approx(0.05)

    # mode="smooth_requant" uses min_cos_delta=0.05
    r_sm = vp.check_merge_survival(delta, delta_sr, mode="smooth_requant")
    assert r_sm.passed is True
    assert r_sm.metrics["min_cos_delta"] == pytest.approx(0.05)

    # Explicit min_cos_delta overrides mode default
    r_ovr = vp.check_merge_survival(delta, delta_sr, mode="stochastic_round", min_cos_delta=0.99)
    assert r_ovr.passed is False

    # Unknown mode raises ValueError
    with pytest.raises(ValueError, match="Unknown check_merge_survival mode"):
        vp.check_merge_survival([1.0, 2.0], [1.0, 2.0], mode="invalid_mode")


def test_trace_dir_emits_guard_receipt_on_pass_fail_and_no_receipt_flag(tmp_path: Path) -> None:
    # 1. Partial trace dir MUST FAIL closed by default (missing G1,G2,G4,G6,G7)
    partial_dir = tmp_path / "trace_partial_default_fail"
    partial_dir.mkdir()
    (partial_dir / "guard_kill_gate.json").write_text(
        json.dumps({"metrics": {"kl_div": 0.05}, "thresholds": {"kl_div": ["<=", 0.25]}}),
        encoding="utf-8",
    )
    p_part = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "verify_pipeline.py"), "--trace-dir", str(partial_dir), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_part.returncode == 1
    pdata = json.loads(p_part.stdout)
    assert pdata["passed"] is False
    receipt_part = json.loads((partial_dir / "guard_receipt.json").read_text(encoding="utf-8"))
    assert receipt_part["all_passed"] is False
    assert receipt_part["check_count"] == 6

    # 2. Complete G1,G2,G4,G5,G6,G7 trace dir PASSES by default and writes green receipt
    full_dir = tmp_path / "trace_full_pass"
    full_dir.mkdir()
    (full_dir / "guard_masks.json").write_text(
        json.dumps(
            {
                "input_ids": [1, 2, 10, 200, 30, 99],
                "prompt_len": 2,
                "chosen_mask": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
                "rejected_mask": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                "forbidden_rejected_ids": [200],
                "eos_ids": [99],
                "require_eos_unmasked": True,
            }
        ),
        encoding="utf-8",
    )
    (full_dir / "guard_advantages.json").write_text(
        json.dumps({"advantages": [[0.5, -0.5]], "replay_token_mass": 0.30}),
        encoding="utf-8",
    )
    (full_dir / "guard_rollouts.json").write_text(
        json.dumps({"group_outputs": [["clean solution A", "clean solution B"]]}),
        encoding="utf-8",
    )
    (full_dir / "guard_kill_gate.json").write_text(
        json.dumps({"metrics": {"kl_div": 0.05}, "thresholds": {"kl_div": ["<=", 0.25]}}),
        encoding="utf-8",
    )
    (full_dir / "guard_eval_harness.json").write_text(
        json.dumps({"prompt_token_counts": [256, 512], "min_expected_tokens": 128}),
        encoding="utf-8",
    )
    (full_dir / "guard_remote_env.json").write_text(
        json.dumps({"cumulative_spend_usd": 1.5, "spend_cap_usd": 10.0}),
        encoding="utf-8",
    )
    p_full = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "verify_pipeline.py"), "--trace-dir", str(full_dir), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_full.returncode == 0, p_full.stderr + p_full.stdout
    receipt_full = json.loads((full_dir / "guard_receipt.json").read_text(encoding="utf-8"))
    assert receipt_full["all_passed"] is True
    assert receipt_full["check_count"] == 6

    # Requiring G8 explicitly fails when guard_merge_retention.json is absent
    p_need_g8 = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "verify_pipeline.py"),
            "--trace-dir",
            str(full_dir),
            "--required-guards",
            "G1,G2,G4,G5,G6,G7,G8",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_need_g8.returncode == 1
    assert json.loads(p_need_g8.stdout)["passed"] is False

    # Invalid --required-guards (e.g. in-process G3) fails cleanly with exit 2
    p_bad_req = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "verify_pipeline.py"),
            "--trace-dir",
            str(full_dir),
            "--required-guards",
            "G1,G3",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bad_req.returncode == 2
    assert "Traceback" not in p_bad_req.stderr

    # 3. Isolated single-guard pass with --allow-partial-guards emits guard_receipt.json with all_passed=True
    pass_dir = tmp_path / "trace_pass"
    pass_dir.mkdir()
    (pass_dir / "guard_kill_gate.json").write_text(
        json.dumps({"metrics": {"kl_div": 0.05}, "thresholds": {"kl_div": ["<=", 0.25]}}),
        encoding="utf-8",
    )
    p_ok = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "verify_pipeline.py"),
            "--trace-dir",
            str(pass_dir),
            "--allow-partial-guards",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ok.returncode == 0, p_ok.stderr + p_ok.stdout
    receipt_ok = json.loads((pass_dir / "guard_receipt.json").read_text(encoding="utf-8"))
    assert receipt_ok["all_passed"] is True
    assert receipt_ok["check_count"] == 1

    # 4. Failing trace dir (including missing adapter_config file) emits guard_receipt.json with all_passed=False & no traceback
    fail_dir = tmp_path / "trace_fail"
    fail_dir.mkdir()
    (fail_dir / "guard_merge_retention.json").write_text(
        json.dumps({"adapter_config": str(tmp_path / "nonexistent_adapter.json")}),
        encoding="utf-8",
    )
    p_fail = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "verify_pipeline.py"),
            "--trace-dir",
            str(fail_dir),
            "--allow-partial-guards",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_fail.returncode == 1
    assert "Traceback" not in p_fail.stderr
    receipt_fail = json.loads((fail_dir / "guard_receipt.json").read_text(encoding="utf-8"))
    assert receipt_fail["all_passed"] is False
    assert receipt_fail["check_count"] == 1

    # 5. --no-receipt suppresses guard_receipt.json creation
    norec_dir = tmp_path / "trace_noreceipt"
    norec_dir.mkdir()
    (norec_dir / "guard_kill_gate.json").write_text(
        json.dumps({"metrics": {"kl_div": 0.05}, "thresholds": {"kl_div": ["<=", 0.25]}}),
        encoding="utf-8",
    )
    p_nr = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "verify_pipeline.py"),
            "--trace-dir",
            str(norec_dir),
            "--allow-partial-guards",
            "--no-receipt",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_nr.returncode == 0
    assert not (norec_dir / "guard_receipt.json").exists()


def test_dpo_eos_symmetry_signed_cancellation_and_schema_validators() -> None:
    # Signed cancellation [1.0, -1.0] must FAIL, not sum to 0.0
    r_cancel = vp.check_dpo_pair_eos_symmetry([0.0, 1.0, -1.0], [10, 99, 99], [0.0, 0.0, 0.0], [10, 99, 99], {99})
    assert r_cancel.passed is False
    assert r_cancel.metrics["chosen_trailing_eos_weight"] == pytest.approx(2.0)

    # Empty eos_ids must FAIL
    assert vp.check_dpo_pair_eos_symmetry([0.0, 1.0], [10, 99], [0.0, 1.0], [10, 99], set()).passed is False

    # Mismatched lengths must FAIL
    assert vp.check_dpo_pair_eos_symmetry([0.0], [10, 99], [0.0, 0.0], [10, 99], {99}).passed is False

    # step_trace.schema.json accepts optional active_groups and mode="default"
    ok_ag, kind_ag, errs_ag = vp.validate_step_trace_record(
        {"step": 0, "mode": "default", "active_groups": 8, "kl_div": 0.02},
        expected_kind="step_metrics",
    )
    assert ok_ag is True and kind_ag == "step_metrics" and errs_ag == []

    # eval_report.schema.json validator passes valid report and rejects invalid report
    valid_eval = {
        "eval_id": "eval-001",
        "model_id": "candidate-v1",
        "suite": "heldout-coding",
        "timestamp": "2026-12-08T00:00:00Z",
        "validity_gate": {"passed": True, "valid_rate": 0.99, "empty_rate": 0.0, "trunc_rate": 0.01},
        "slices": [{"name": "core", "metric": "pass@1", "n": 120, "K": 8, "score": 0.72, "is_pilot": False}],
    }
    assert vp.check_eval_report_schema(valid_eval).passed is True
    bad_eval = dict(valid_eval, slices=[])
    assert vp.check_eval_report_schema(bad_eval).passed is False


def test_grpo_advantage_non_finite_and_numpy_list_replay_weights() -> None:
    # P0-3 #7: +inf / nan rewards must FAIL closed instead of passing via NaN comparisons
    r_inf = vp.check_grpo_advantage_signs(group_size=8, r_clean=float("inf"), r_slop=0.5, r_fail=0.0)
    assert r_inf.passed is False
    r_nan = vp.check_grpo_advantage_signs(group_size=8, r_clean=1.0, r_slop=float("nan"), r_fail=0.0)
    assert r_nan.passed is False

    # P2: _flatten_weights / check_replay_token_mass handles list of NumPy arrays cleanly
    np = pytest.importorskip("numpy")
    task_np = [np.ones(400, dtype=np.float32) for _ in range(8)]
    replay_np = [np.ones(400, dtype=np.float32) for _ in range(2)]
    r_np = vp.check_replay_token_mass(task_np, replay_np, target_share=0.20, tol=0.05)
    assert r_np.passed is True
    assert r_np.metrics["actual_share"] == pytest.approx(0.20)


def test_r4_nan_mask_allow_empty_decoupled_merge_g8_and_bundle_import_opt_in(tmp_path: Path) -> None:
    import io
    import tarfile

    # 1. P0-3: NaN / Inf / bool mask entries MUST fail closed in check_kl_divergence (1D & 2D) and check_lp_gap
    for bad_mask in ([1.0, float("nan")], [1.0, float("inf")], [1.0, True]):
        assert vp.check_kl_divergence([0.0, 0.0], [0.0, 0.0], mask=bad_mask).passed is False
        assert vp.check_kl_divergence([[-0.5, -0.5], [-0.5, -0.5]], [[-0.5, -0.5], [-0.5, -0.5]], mask=bad_mask).passed is False
        assert vp.check_lp_gap([0.0, 0.0], [0.0, 0.0], mask=bad_mask).passed is False

    # 2. P1-7: --allow-empty MUST NOT silently bypass missing required guards on a partial trace dir
    partial_dir = tmp_path / "partial_with_allow_empty"
    partial_dir.mkdir()
    (partial_dir / "guard_kill_gate.json").write_text(
        json.dumps({"metrics": {"kl_div": 0.05}, "thresholds": {"kl_div": ["<=", 0.25]}}),
        encoding="utf-8",
    )
    p_part_ae = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "verify_pipeline.py"),
            "--trace-dir",
            str(partial_dir),
            "--allow-empty",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_part_ae.returncode == 1
    assert json.loads(p_part_ae.stdout)["passed"] is False

    # 3. P0-2: Merge-only trace dir passes with --required-guards G8
    merge_dir = tmp_path / "merge_trace"
    merge_dir.mkdir()
    (merge_dir / "guard_merge_retention.json").write_text(
        json.dumps({"proj_kept": 0.99, "min_retention": 0.90}),
        encoding="utf-8",
    )
    p_merge = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "verify_pipeline.py"),
            "--trace-dir",
            str(merge_dir),
            "--required-guards",
            "G8",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_merge.returncode == 0, p_merge.stdout + p_merge.stderr
    assert json.loads(p_merge.stdout)["passed"] is True

    # 4. P1-5: guard_remote_env.json bundle_entrypoint is blocked in --trace-dir unless --allow-bundle-import is passed
    tar_path = tmp_path / "bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        data = b"VALUE = 1\n"
        info = tarfile.TarInfo(name="entry.py")
        info.size = len(data)
        info.uid = 0
        info.gid = 0
        tf.addfile(info, io.BytesIO(data))
    g7_dir = tmp_path / "g7_bundle_trace"
    g7_dir.mkdir()
    (g7_dir / "guard_remote_env.json").write_text(
        json.dumps({"tar_path": str(tar_path), "bundle_entrypoint": "entry.py"}),
        encoding="utf-8",
    )
    p_blocked = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "verify_pipeline.py"),
            "--trace-dir",
            str(g7_dir),
            "--required-guards",
            "G7",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_blocked.returncode == 1
    assert "--allow-bundle-import" in p_blocked.stdout

    p_allowed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "verify_pipeline.py"),
            "--trace-dir",
            str(g7_dir),
            "--required-guards",
            "G7",
            "--allow-bundle-import",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_allowed.returncode == 0, p_allowed.stdout + p_allowed.stderr
    assert json.loads(p_allowed.stdout)["passed"] is True
