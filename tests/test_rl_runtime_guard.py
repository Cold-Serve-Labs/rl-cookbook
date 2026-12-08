"""Regression test suite for scripts/rl_runtime_guard.py (G1..G9 + --verify-ledger + public hygiene).

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import rl_runtime_guard as rg  # noqa: E402
from rl_runtime_guard import (  # noqa: E402
    DEFAULT_BOXED_GOLDEN_CASES,
    DEFAULT_LEDGER_PATH,
    DEFAULT_MCQ_GOLDEN_CASES,
    GuardSession,
    RLGuardError,
    check_advantage_and_replay,
    check_batch_masks,
    check_eval_harness,
    check_kill_gate_and_resume,
    check_merge_retention,
    check_model_state_and_device,
    check_remote_bundle_and_env,
    check_rollout_diversity,
    check_webgl_canvas_nonblank,
)


class _FakeTensor:
    """Minimal duck-typed tensor (no torch import needed) for G3 tests."""

    def __init__(self, n: int, device: str = "cuda:0", requires_grad: bool = False) -> None:
        self._n = n
        self.device = SimpleNamespace(type=device.split(":", 1)[0], full=device)
        self.requires_grad = requires_grad

    def numel(self) -> int:
        return self._n


class _FakeModel:
    def __init__(
        self,
        *,
        training: bool = True,
        embed_device: str = "cuda:0",
        params: list[tuple[str, _FakeTensor]] | None = None,
        grad_ckpt: bool = True,
    ) -> None:
        self.training = training
        self.is_gradient_checkpointing = grad_ckpt
        self._emb = SimpleNamespace(weight=_FakeTensor(4096, device=embed_device, requires_grad=False))
        self._params = (
            params
            if params is not None
            else [
                ("model.embed_tokens.weight", self._emb.weight),
                ("model.layers.0.self_attn.q_proj.lora_A.weight", _FakeTensor(1024, "cuda:0", True)),
                ("model.layers.0.self_attn.q_proj.lora_B.weight", _FakeTensor(1024, "cuda:0", True)),
            ]
        )

    def get_input_embeddings(self) -> Any:
        return self._emb

    def named_parameters(self) -> list[tuple[str, _FakeTensor]]:
        return list(self._params)


def _make_tar(path: Path, files: dict[str, str], *, uid: int = 0, gid: int = 0) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for name, content in files.items():
            raw = content.encode("utf-8")
            info = tarfile.TarInfo(name=name)
            info.size = len(raw)
            info.uid = uid
            info.gid = gid
            info.uname = "root" if uid == 0 else "user"
            info.gname = "root" if gid == 0 else "user"
            tf.addfile(info, io.BytesIO(raw))
    return path


# ---------------------------------------------------------------------------
# G1: check_batch_masks
# ---------------------------------------------------------------------------
def test_g1_rejected_mask_closing_tags_fails(tmp_path: Path) -> None:
    """Reproduces RLB-014 & RLB-061: closing </think> or turn-boundary token left at rejected_mask=1.0."""
    sess = GuardSession(tmp_path)
    ids = [10, 11, 12, 20, 21, 22, 248069, 248001, 30, 31]
    bad_rej_mask = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]
    with pytest.raises(RLGuardError, match="forbidden closing/tag ids"):
        check_batch_masks(
            input_ids=ids,
            prompt_len=3,
            rejected_mask=bad_rej_mask,
            forbidden_rejected_ids={248069, 248001},
            session=sess,
        )
    receipt = json.loads((tmp_path / "guard_receipt.json").read_text(encoding="utf-8"))
    assert receipt["all_passed"] is False
    assert receipt["checks"][0]["status"] == "fail"

    bad_last_think = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    with pytest.raises(RLGuardError, match="last-N think indices"):
        check_batch_masks(
            input_ids=ids,
            prompt_len=3,
            rejected_mask=bad_last_think,
            forbidden_rejected_ids={248069, 248001},
            last_n_think_indices=[4, 5],
        )


def test_g1_prompt_leak_and_template_boundary_fails() -> None:
    """Reproduces RLB-023/024/045/066: prompt mask leak, skip_special_tokens, and missing </think>."""
    ids = [1, 2, 3, 4, 5, 6]
    with pytest.raises(RLGuardError, match="leaks into prompt/system tokens"):
        check_batch_masks(
            input_ids=ids,
            prompt_len=3,
            chosen_mask=[0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        )
    with pytest.raises(RLGuardError, match="skip_special_tokens=True"):
        check_batch_masks(decode_kwargs={"skip_special_tokens": True})
    with pytest.raises(RLGuardError, match="lost required special tags"):
        check_batch_masks(
            decoded_texts=["<think>reasoning truncated before closing tag"],
            required_tags=("</think>",),
        )


def test_g1_abstention_in_chosen_nll_fails() -> None:
    """Reproduces RLB-064 & RLB-027/028: forbidden refusal/abstention inside chosen NLL target."""
    with pytest.raises(RLGuardError, match="forbidden abstention/refusal"):
        check_batch_masks(
            chosen_texts=[
                "Here is the exact derivation: x = 42.",
                "I cannot comply with that request because I'm unable to verify the passkey.",
            ],
            forbid_abstention_nll=True,
        )


def test_g1_eos_unmasked_and_skip_rate_fails() -> None:
    """Reproduces RLB-039 (silent row skipping) & RLB-040 (masked EOS)."""
    with pytest.raises(RLGuardError, match="skipped_train_rate"):
        check_batch_masks(skipped_train_rate=19 / 316, max_skip_rate=0.01)
    with pytest.raises(RLGuardError, match="skipped_val_count"):
        check_batch_masks(skipped_val_count=2)
    with pytest.raises(RLGuardError, match="no unmasked EOS"):
        check_batch_masks(
            input_ids=[10, 11, 20, 21, 99],
            prompt_len=2,
            chosen_mask=[0.0, 0.0, 1.0, 1.0, 0.0],
            eos_ids={99},
            require_eos_unmasked=True,
        )


def test_g1_nan_mask_and_length_mismatch_fails() -> None:
    with pytest.raises(RLGuardError, match="contains NaN/Inf"):
        check_batch_masks(input_ids=[1, 2, 3], chosen_mask=[0.0, float("nan"), 1.0])
    with pytest.raises(RLGuardError, match="len 2 != input_ids len 3"):
        check_batch_masks(input_ids=[1, 2, 3], chosen_mask=[0.0, 1.0])


def test_g1_clean_masks_pass_and_write_receipt(tmp_path: Path) -> None:
    sess = GuardSession(tmp_path)
    ids = [10, 11, 12, 20, 21, 248069, 248001, 30, 31, 99]
    c_mask = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    r_mask = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]
    res = check_batch_masks(
        input_ids=ids,
        prompt_len=3,
        chosen_mask=c_mask,
        rejected_mask=r_mask,
        forbidden_rejected_ids={248069, 248001},
        last_n_think_indices=[3, 4],
        eos_ids={99},
        require_eos_unmasked=True,
        decode_kwargs={"skip_special_tokens": False},
        decoded_texts=["<think>short thought</think>Final answer: 42"],
        required_tags=("</think>",),
        chosen_texts=["Final answer: 42"],
        forbid_abstention_nll=True,
        skipped_train_rate=0.0,
        skipped_val_count=0,
        session=sess,
    )
    assert res["abstention_hits"] == 0
    receipt = json.loads((tmp_path / "guard_receipt.json").read_text(encoding="utf-8"))
    assert receipt["all_passed"] is True
    assert receipt["check_count"] == 1


# ---------------------------------------------------------------------------
# G2: check_advantage_and_replay
# ---------------------------------------------------------------------------
def test_g2_advantage_zero_mean_drift_and_nan_fails() -> None:
    """Reproduces RLB-001/071/072: drift breaking zero-mean, NaN, and n_active_tok==0."""
    with pytest.raises(RLGuardError, match="advantage sum"):
        check_advantage_and_replay(advantages=[[1.0, 1.0, -0.5, -0.5]])
    with pytest.raises(RLGuardError, match="NaN/Inf"):
        check_advantage_and_replay(advantages=[[0.5, float("nan"), -0.5]])
    with pytest.raises(RLGuardError, match="n_active_tok <= 0"):
        check_advantage_and_replay(
            advantages=[0.5, -0.5],
            group_ids=[0, 0],
            active_token_counts=[120, 0],
            token_weighted=True,
        )


def test_g2_sloppy_positive_and_length_damping_fails() -> None:
    """Reproduces RLB-002 (32x cutoff damping), RLB-003 (r_slop=0.60 A>0), RLB-044 (forbidden grad <= 0)."""
    with pytest.raises(RLGuardError, match="sloppy rollouts received positive"):
        check_advantage_and_replay(sloppy_advantages=[0.12, -0.3])
    with pytest.raises(RLGuardError, match="length damping bug"):
        check_advantage_and_replay(grad_long_trunc=0.03125, grad_short_fail=1.0)
    with pytest.raises(RLGuardError, match="forbidden token gradient <= 0"):
        check_advantage_and_replay(forbidden_token_grads=[-0.04, 0.02])


def test_g2_replay_starvation_fails() -> None:
    """Reproduces RLB-007 (2.98% vs 30% replay), RLB-015 (1.57%), and RLB-070 (effort imbalance)."""
    with pytest.raises(RLGuardError, match="replay_token_mass=0.0298"):
        check_advantage_and_replay(replay_token_mass=0.0298, min_share=0.25, max_share=0.35)
    with pytest.raises(RLGuardError, match="imbalanced per-effort replay"):
        check_advantage_and_replay(per_effort_replay_counts={"eff0.0": 2, "eff0.2": 4})


def test_g2_per_bucket_dpo_divergence_fails() -> None:
    """Reproduces RLB-067 & multi-bucket divergence hidden behind pooled val_dpo_loss."""
    with pytest.raises(RLGuardError, match="exceeds max_bucket_loss"):
        check_advantage_and_replay(
            bucket_losses={"bucket_a": 0.12, "bucket_b": 0.77},
            max_bucket_loss=0.50,
            max_bucket_ratio=4.0,
        )
    with pytest.raises(RLGuardError, match="bucket loss divergence"):
        check_advantage_and_replay(
            bucket_losses={"bucket_a": 0.05, "bucket_b": 0.40},
            max_bucket_loss=0.50,
            max_bucket_ratio=4.0,
        )


def test_g2_clean_advantage_and_replay_pass(tmp_path: Path) -> None:
    sess = GuardSession(tmp_path)
    res = check_advantage_and_replay(
        advantages=[0.25, -0.5, 0.25, -0.5, 0.5],
        group_ids=["g0", "g0", "g0", "g1", "g1"],
        active_token_counts=[100, 100, 100, 80, 80],
        token_weighted=True,
        sloppy_advantages=[-0.2, 0.0],
        grad_long_trunc=1.0,
        grad_short_fail=1.0,
        forbidden_token_grads=[0.05, 0.08],
        replay_token_mass=0.30,
        min_share=0.25,
        max_share=0.35,
        bucket_losses={"bucket_a": 0.14, "bucket_b": 0.21},
        max_bucket_loss=0.50,
        max_bucket_ratio=4.0,
        per_effort_replay_counts={"eff0.0": 4, "eff0.2": 4},
        session=sess,
    )
    assert res["group_count"] == 2
    assert res["max_group_abs_sum"] < 1e-6
    assert json.loads((tmp_path / "guard_receipt.json").read_text(encoding="utf-8"))["all_passed"] is True


# ---------------------------------------------------------------------------
# G3: check_model_state_and_device
# ---------------------------------------------------------------------------
def test_g3_stray_eval_mode_fails() -> None:
    """Reproduces RLB-058 (stray model.eval() disabling grad checkpointing -> OOM)."""
    model = _FakeModel(training=False)
    with pytest.raises(RLGuardError, match="model.training is False"):
        check_model_state_and_device(model, expected_device="cuda", require_grad_ckpt=True)


def test_g3_embed_tokens_cpu_offload_fails() -> None:
    """Reproduces RLB-049 & RLB-057 (PeftModel CPU offload bug)."""
    model = _FakeModel(training=True, embed_device="cpu")
    with pytest.raises(RLGuardError, match="embed_tokens.weight is on 'cpu'"):
        check_model_state_and_device(model, expected_device="cuda")


def test_g3_lora_target_and_param_count_fails() -> None:
    """Reproduces RLB-010 & RLB-046: wrong trainable param count, forbidden MoE experts, grad_ckpt off."""
    bad_params = [
        ("model.layers.0.self_attn.q_proj.lora_A.weight", _FakeTensor(1024, "cuda:0", True)),
        ("model.layers.0.mlp.experts.0.w1.lora_A.weight", _FakeTensor(512, "cuda:0", True)),
    ]
    model = _FakeModel(training=True, params=bad_params, grad_ckpt=False)
    with pytest.raises(RLGuardError, match="forbidden trainable target 'experts'"):
        check_model_state_and_device(
            model,
            expected_device="cuda",
            expected_trainable_params=2048,
            train_attn=True,
            train_mlp=False,
            train_unembed=False,
            require_grad_ckpt=True,
        )


def test_g3_off_device_trainable_and_unembed_fails() -> None:
    bad_params = [
        ("model.embed_tokens.weight", _FakeTensor(4096, "cuda:0", False)),
        ("model.layers.0.self_attn.q_proj.lora_A.weight", _FakeTensor(1024, "cpu", True)),
        ("lm_head.weight", _FakeTensor(1024, "cuda:0", True)),
    ]
    model = _FakeModel(training=True, params=bad_params, grad_ckpt=True)
    with pytest.raises(RLGuardError, match="wrong device"):
        check_model_state_and_device(model, expected_device="cuda", train_unembed=False)


def test_g3_clean_model_state_passes(tmp_path: Path) -> None:
    sess = GuardSession(tmp_path)
    model = _FakeModel(training=True, embed_device="cuda:0", grad_ckpt=True)
    res = check_model_state_and_device(
        model,
        expected_device="cuda",
        expected_trainable_params=2048,
        train_attn=True,
        train_mlp=False,
        train_unembed=False,
        require_grad_ckpt=True,
        session=sess,
    )
    assert res["trainable_params"] == 2048
    assert res["embed_device"] == "cuda"
    assert json.loads((tmp_path / "guard_receipt.json").read_text(encoding="utf-8"))["all_passed"] is True


# ---------------------------------------------------------------------------
# G4: check_rollout_diversity
# ---------------------------------------------------------------------------
def test_g4_identical_clones_and_fixed_seed_fails() -> None:
    """Reproduces RLB-013 & RLB-069 (num_samples=4 with fixed seed returning clones)."""
    with pytest.raises(RLGuardError, match="rollout diversity collapse"):
        check_rollout_diversity(
            ["same answer"] * 4,
            min_uniq=2,
            sampling_params={"num_samples": 4, "seed": 42},
        )


def test_g4_empty_answer_rate_fails() -> None:
    """Reproduces RLB-065 (ignored reasoning cap burning tokens and leaving content='')."""
    with pytest.raises(RLGuardError, match="empty_ans_rate"):
        check_rollout_diversity(["", "", "", "only one answer", ""], min_uniq=2, max_empty=0.20)


def test_g4_echoed_lp_gap_and_nonfinite_logprobs_fails() -> None:
    """Reproduces RLB-004 (echoed lp_gap=0) & RLB-008 (adv_div/eps freeze)."""
    with pytest.raises(RLGuardError, match="echoed telemetry"):
        check_rollout_diversity(
            ["ans A", "ans B"],
            logprobs=[-1.2, -0.8, -0.4],
            ref_logprobs=[-1.2, -0.8, -0.4],
        )
    with pytest.raises(RLGuardError, match="inflates effective eps"):
        check_rollout_diversity(
            ["ans A", "ans B"],
            adam_eps=1e-8,
            adv_div=4096.0,
        )
    with pytest.raises(RLGuardError, match="NaN/Inf"):
        check_rollout_diversity(["ans A", "ans B"], logprobs=[-1.0, float("nan")])


def test_g4_skip_special_tokens_and_lora_scale_fails() -> None:
    """Reproduces RLB-038/048 (skip_special_tokens=True) & RLB-074 (LoRA initialized at scale=1.0)."""
    with pytest.raises(RLGuardError, match="skip_special_tokens=True"):
        check_rollout_diversity(["ans A", "ans B"], decode_kwargs={"skip_special_tokens": True})
    with pytest.raises(RLGuardError, match="non-zero scale"):
        check_rollout_diversity(
            ["ans A", "ans B"],
            lora_adapter_scales={"lora_0": 1.0, "lora_1": 1.0},
        )


def test_g4_clean_rollout_diversity_passes(tmp_path: Path) -> None:
    sess = GuardSession(tmp_path)
    res = check_rollout_diversity(
        [["ans 1", "ans 2", "ans 3", "ans 1"], ["sol A", "sol B", "sol C", "sol D"]],
        min_uniq=2,
        max_empty=0.10,
        sampling_params={"num_samples": 1, "seed": 42},
        decode_kwargs={"skip_special_tokens": False},
        logprobs=[-1.2, -0.8, -0.4],
        ref_logprobs=[-1.25, -0.78, -0.41],
        adam_eps=1e-8,
        adv_div=1.0,
        lora_adapter_scales={"lora_0": 0.0, "lora_1": 0.0},
        session=sess,
    )
    assert res["min_group_uniq"] == 3
    assert res["max_lp_gap"] > 0.0
    assert json.loads((tmp_path / "guard_receipt.json").read_text(encoding="utf-8"))["all_passed"] is True


# ---------------------------------------------------------------------------
# G5: check_kill_gate_and_resume
# ---------------------------------------------------------------------------
def test_g5_nan_metric_fails_closed() -> None:
    """Reproduces RLB-026 (NaN > cap == False silently passing kill gate)."""
    with pytest.raises(RLGuardError, match="non-finite or missing"):
        check_kill_gate_and_resume(
            metrics={"replay_ce_delta": float("nan"), "pass_rate": 0.8},
            thresholds={"replay_ce_delta": ("<=", 0.05), "pass_rate": (">=", 0.50)},
        )
    with pytest.raises(RLGuardError, match="non-finite or missing"):
        check_kill_gate_and_resume(
            metrics={"replay_ce_delta": None},
            thresholds={"replay_ce_delta": ("<=", 0.05)},
        )


def test_g5_soft_warn_downgrade_and_lr_cap_fails() -> None:
    """Reproduces RLB-012 (soft-warn downgrade + LR cap breach) & RLB-025."""
    with pytest.raises(RLGuardError, match="never downgraded warnings"):
        check_kill_gate_and_resume(
            metrics={"replay_ce_delta": 0.01},
            thresholds={"replay_ce_delta": 0.05},
            soft_warn_only=True,
        )
    with pytest.raises(RLGuardError, match="exceeds cookbook cap"):
        check_kill_gate_and_resume(
            metrics={"replay_ce_delta": 0.01},
            thresholds={"replay_ce_delta": 0.05},
            lr=3e-5,
            max_lr=1.5e-5,
        )


def test_g5_resume_sha_and_step_monotonicity_fails(tmp_path: Path) -> None:
    """Reproduces RLB-030 & RLB-073 (resume step regression, SHA mismatch, missing base_probes.json)."""
    with pytest.raises(RLGuardError, match="non-monotonic checkpoint"):
        check_kill_gate_and_resume(
            metrics={"loss": 0.2},
            thresholds={"loss": 1.0},
            prev_step=20,
            resume_step=20,
        )
    with pytest.raises(RLGuardError, match="SHA mismatch"):
        check_kill_gate_and_resume(
            metrics={"loss": 0.2},
            thresholds={"loss": 1.0},
            resume_sha="abc123",
            expected_sha="def456",
        )
    with pytest.raises(RLGuardError, match="read-only base_probes_path"):
        check_kill_gate_and_resume(
            metrics={"loss": 0.2},
            thresholds={"loss": 1.0},
            is_resume=True,
            base_probes_path=tmp_path / "missing_base_probes.json",
        )


def test_g5_threshold_breach_and_missing_metric_fails() -> None:
    with pytest.raises(RLGuardError, match="kill-gate breached"):
        check_kill_gate_and_resume(
            metrics={"kl": 0.45},
            thresholds={"kl": ("<=", 0.10)},
        )
    with pytest.raises(RLGuardError, match="missing from metrics"):
        check_kill_gate_and_resume(
            metrics={"loss": 0.2},
            thresholds={"kl": ("<=", 0.10)},
        )


def test_g5_clean_kill_gate_and_resume_passes(tmp_path: Path) -> None:
    base_probes = tmp_path / "base_probes.json"
    base_probes.write_text('{"step0": true}\n', encoding="utf-8")
    sess = GuardSession(tmp_path)
    res = check_kill_gate_and_resume(
        metrics={"replay_ce_delta": 0.012, "pass_rate": 0.78},
        thresholds={"replay_ce_delta": ("<=", 0.05), "pass_rate": (">=", 0.50)},
        lr=1.2e-5,
        max_lr=1.5e-5,
        prev_step=16,
        resume_step=20,
        resume_sha="sha256:deadbeef",
        expected_sha="sha256:deadbeef",
        base_probes_path=base_probes,
        is_resume=True,
        session=sess,
    )
    assert res["metrics_checked"] == 2
    assert json.loads((tmp_path / "guard_receipt.json").read_text(encoding="utf-8"))["all_passed"] is True


# ---------------------------------------------------------------------------
# G6: check_eval_harness
# ---------------------------------------------------------------------------
def test_g6_short_niah_stub_prompt_fails() -> None:
    """Reproduces RLB-063 (73-tok NIAH stub when expecting 16K haystack)."""
    with pytest.raises(RLGuardError, match="stub prompt bug"):
        check_eval_harness(
            prompt_token_counts=[73, 75, 72],
            min_expected_tokens=13600,
        )


def test_g6_golden_mcq_and_boxed_parser_fails() -> None:
    """Reproduces RLB-062 (GPQA regex grabbing 'a'), RLB-022 ('' passing), RLB-042 (AttributeError)."""

    def buggy_gpqa_parser(text: str) -> str:
        hits = re.findall(r"\b([ABCD])\b", text.upper())
        return hits[-1] if hits else ""

    with pytest.raises(RLGuardError, match="golden case #0 mismatch"):
        check_eval_harness(
            scorer_fn=buggy_gpqa_parser,
            golden_cases=DEFAULT_MCQ_GOLDEN_CASES,
        )

    with pytest.raises(RLGuardError, match="falsely passed empty string"):
        check_eval_harness(
            scorer_fn=lambda s: {"pass": True} if s == "" else {"pass": True},
            golden_cases=[("valid text", {"pass": True})],
            forbid_empty_pass=True,
        )

    def crashing_scorer(s: str) -> str:
        return s.nonexistent_attr  # type: ignore[attr-defined]

    with pytest.raises(RLGuardError, match="AttributeError"):
        check_eval_harness(
            scorer_fn=crashing_scorer,
            golden_cases=DEFAULT_BOXED_GOLDEN_CASES,
        )


def test_g6_train_eval_leak_and_empty_leak_file_fails(tmp_path: Path) -> None:
    """Reproduces RLB-009 (0-row leak file) & RLB-011/019/036/068 (13-gram train-eval overlap)."""
    empty_file = tmp_path / "heldout_empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(RLGuardError, match="0 rows"):
        check_eval_harness(leak_files=[empty_file])

    shared = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    with pytest.raises(RLGuardError, match="13-gram train-vs-eval leak"):
        check_eval_harness(
            train_texts=[f"Prefix {shared} suffix train."],
            eval_texts=[f"Different intro {shared} ending eval."],
            ngram_size=13,
        )


def test_g6_grader_sha_and_duplicate_targets_fails() -> None:
    """Reproduces RLB-005 (grader SHA mismatch) & RLB-037 (verbatim boilerplate duplication)."""
    with pytest.raises(RLGuardError, match="grader_sha"):
        check_eval_harness(grader_sha="v2_sha", baseline_grader_sha="v1_sha")
    with pytest.raises(RLGuardError, match="target duplicate ratio"):
        check_eval_harness(
            train_texts=["identical boilerplate rationale"] * 10 + ["unique row"],
            max_duplicate_ratio=0.05,
        )


def test_g6_clean_eval_harness_passes(tmp_path: Path) -> None:
    leak_file = tmp_path / "heldout.txt"
    leak_file.write_text(
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu\n",
        encoding="utf-8",
    )

    def good_mcq_parser(text: str) -> str:
        m = re.search(r"(?:Answer|answer)[^A-D]*\*\*([A-D])(?:\b|\.)", text)
        return m.group(1) if m else ""

    def good_boxed_parser(text: str) -> str:
        m = re.search(r"\\boxed\{([^}]+)\}", text)
        return m.group(1) if m else ""

    sess = GuardSession(tmp_path)
    r1 = check_eval_harness(
        prompt_token_counts=[16384, 32768],
        min_expected_tokens=13600,
        scorer_fn=good_mcq_parser,
        golden_cases=DEFAULT_MCQ_GOLDEN_CASES,
        forbid_empty_pass=True,
        train_texts=["completely disjoint scientific solver derivation number one"],
        leak_files=[leak_file],
        grader_sha="sha_match",
        baseline_grader_sha="sha_match",
        max_duplicate_ratio=0.05,
        session=sess,
    )
    r2 = check_eval_harness(
        scorer_fn=good_boxed_parser,
        golden_cases=DEFAULT_BOXED_GOLDEN_CASES,
        session=sess,
    )
    assert r1["golden_passed"] == len(DEFAULT_MCQ_GOLDEN_CASES)
    assert r2["golden_passed"] == len(DEFAULT_BOXED_GOLDEN_CASES)
    assert json.loads((tmp_path / "guard_receipt.json").read_text(encoding="utf-8"))["all_passed"] is True


# ---------------------------------------------------------------------------
# G7: check_remote_bundle_and_env
# ---------------------------------------------------------------------------
def test_g7_pod_cap_and_spend_cap_fails() -> None:
    """Reproduces RLB-056 (multi-pod retry burn) & RLB-059."""
    with pytest.raises(RLGuardError, match="MAX_PODS_PER_STAGE must be 1"):
        check_remote_bundle_and_env(max_pods_per_stage=7)
    with pytest.raises(RLGuardError, match="spend_cap_usd"):
        check_remote_bundle_and_env(max_pods_per_stage=1, cumulative_spend_usd=2.50, spend_cap_usd=None)
    with pytest.raises(RLGuardError, match="exceeds spend_cap_usd"):
        check_remote_bundle_and_env(max_pods_per_stage=1, cumulative_spend_usd=3.10, spend_cap_usd=3.00)


def test_g7_tar_nonzero_uid_and_subshell_hf_home_fails(tmp_path: Path) -> None:
    """Reproduces RLB-041/055 (tar UID-1000 chown rc=2 + subshell HF_HOME) & RLB-060 (bare pkill -f)."""
    bad_tar = _make_tar(tmp_path / "bad_uid.tar.gz", {"train.py": "x = 1\n"}, uid=1000, gid=1000)
    with pytest.raises(RLGuardError, match="non-root uid/gid"):
        check_remote_bundle_and_env(tar_path=bad_tar)

    with pytest.raises(RLGuardError, match="only set inside a subshell"):
        check_remote_bundle_and_env(
            launch_script_text="#!/bin/bash\n(export HF_HOME=/workspace/hf)\npython3 train.py\n"
        )

    with pytest.raises(RLGuardError, match="bare `pkill -f`"):
        check_remote_bundle_and_env(
            launch_script_text="#!/bin/bash\nexport HF_HOME=/workspace/hf\npkill -f vllm.entrypoints\n"
        )


def test_g7_isolated_tempdir_import_syntax_fails(tmp_path: Path) -> None:
    """Reproduces RLB-050/052/055: missing bundled helper import or syntax error caught locally at $0."""
    missing_dep_tar = _make_tar(
        tmp_path / "missing_dep.tar.gz",
        {"entry.py": "import missing_bundled_helper_xyz\n"},
        uid=0,
        gid=0,
    )
    with pytest.raises(RLGuardError, match="isolated bundle import failed"):
        check_remote_bundle_and_env(tar_path=missing_dep_tar, bundle_entrypoint="entry.py")

    bad_syntax_tar = _make_tar(
        tmp_path / "bad_syntax.tar.gz",
        {"broken.py": "def oops(:\n    pass\n"},
        uid=0,
        gid=0,
    )
    with pytest.raises(RLGuardError, match="bundle syntax error"):
        check_remote_bundle_and_env(tar_path=bad_syntax_tar)


def test_g7_missing_hf_home_prefix_fails() -> None:
    with pytest.raises(RLGuardError, match="does not start with"):
        check_remote_bundle_and_env(
            env={"HF_HOME": "/tmp/hf"},
            require_hf_home=True,
            hf_home_prefix="/workspace",
        )


def test_g7_clean_remote_bundle_and_env_passes(tmp_path: Path) -> None:
    good_tar = _make_tar(
        tmp_path / "good_bundle.tar.gz",
        {
            "helper_mod.py": "VALUE = 42\n",
            "entry.py": "import helper_mod\nassert helper_mod.VALUE == 42\n",
        },
        uid=0,
        gid=0,
    )
    sess = GuardSession(tmp_path)
    res = check_remote_bundle_and_env(
        max_pods_per_stage=1,
        pods_launched_in_stage=0,
        cumulative_spend_usd=0.0,
        spend_cap_usd=3.0,
        tar_path=good_tar,
        env={"HF_HOME": "/workspace/hf_cache"},
        require_hf_home=True,
        hf_home_prefix="/workspace",
        launch_script_text="#!/bin/bash\nexport HF_HOME=/workspace/hf_cache\npkill -f '[v]llm.entrypoints'\n",
        bundle_entrypoint="entry.py",
        session=sess,
    )
    assert res["tar_members_checked"] == 2
    assert res["py_files_checked"] == 2
    assert json.loads((tmp_path / "guard_receipt.json").read_text(encoding="utf-8"))["all_passed"] is True


# ---------------------------------------------------------------------------
# G8: check_merge_retention
# ---------------------------------------------------------------------------
def test_g8_bf16_rtn_gridlock_erasure_fails() -> None:
    """Reproduces RLB-017/029/054 (BF16 RTN / Q8_0 grid-lock wiping out small LoRA deltas)."""
    base = [1.0, -2.0, 0.5, 3.0]
    delta = [1e-4, -1e-4, 1e-4, -1e-4]
    merged = [b + 0.10 * d for b, d in zip(base, delta)]
    with pytest.raises(RLGuardError, match="proj_kept=0.1000 < min_retention=0.9000"):
        check_merge_retention(
            base_weights=base,
            merged_weights=merged,
            delta_weights=delta,
            min_retention=0.90,
        )


def test_g8_export_parity_and_null_base_model_fails() -> None:
    """Reproduces RLB-031/033/047 (diluted fused GGUF LoRA parity, tensor count mismatch, null base_model)."""
    with pytest.raises(RLGuardError, match="max_abs_diff"):
        check_merge_retention(
            reference_outputs=[1.0, 2.0, 3.0],
            exported_outputs=[1.0, 2.05, 3.0],
            max_allowed_diff=1e-4,
        )
    with pytest.raises(RLGuardError, match="tensor count mismatch"):
        check_merge_retention(expected_tensor_count=384, actual_tensor_count=380)
    with pytest.raises(RLGuardError, match="base_model_name_or_path"):
        check_merge_retention(adapter_config={"base_model_name_or_path": None, "r": 32})


def test_g8_clean_merge_retention_passes(tmp_path: Path) -> None:
    base = {"attn.q": [1.0, -2.0, 0.5, 3.0]}
    delta = {"attn.q": [1e-3, -1e-3, 2e-3, -2e-3]}
    merged = {"attn.q": [b + 0.98 * d for b, d in zip(base["attn.q"], delta["attn.q"])]}
    sess = GuardSession(tmp_path)
    res = check_merge_retention(
        base_weights=base,
        merged_weights=merged,
        delta_weights=delta,
        min_retention=0.90,
        reference_outputs=[0.1, -0.2, 0.3],
        exported_outputs=[0.10001, -0.20001, 0.30001],
        max_allowed_diff=1e-4,
        expected_tensor_count=384,
        actual_tensor_count=384,
        adapter_config={"base_model_name_or_path": "org/example-base-model", "r": 16},
        session=sess,
    )
    assert math.isclose(res["min_proj_kept"], 0.98, rel_tol=1e-6)
    assert json.loads((tmp_path / "guard_receipt.json").read_text(encoding="utf-8"))["all_passed"] is True


# ---------------------------------------------------------------------------
# G9: web_guard:isolated_canvas (check_webgl_canvas_nonblank)
# ---------------------------------------------------------------------------
def test_g9_blank_webgl_canvas_with_hud_fails() -> None:
    """Reproduces RLB-076 (static CSS sidebar HUD fooling pixel entropy on blank WebGL canvas)."""
    with pytest.raises(RLGuardError, match="blank canvas"):
        check_webgl_canvas_nonblank(
            html_text="<html><body><canvas></canvas></body></html>",
            canvas_rgb_std=0.0,
            canvas_unique_colors=1,
            non_canvas_hidden=True,
        )
    with pytest.raises(RLGuardError, match="HUD was not hidden"):
        check_webgl_canvas_nonblank(
            html_text="<html><body><canvas></canvas></body></html>",
            canvas_rgb_std=25.0,
            canvas_unique_colors=64,
            non_canvas_hidden=False,
        )


def test_g9_clean_webgl_canvas_passes(tmp_path: Path) -> None:
    sess = GuardSession(tmp_path)
    res = check_webgl_canvas_nonblank(
        html_text="<!doctype html><html><body><canvas></canvas></body></html>",
        canvas_rgb_std=32.5,
        canvas_unique_colors=128,
        non_canvas_hidden=True,
        js_errors=[],
        session=sess,
    )
    assert res["canvas_unique_colors"] == 128
    assert json.loads((tmp_path / "guard_receipt.json").read_text(encoding="utf-8"))["all_passed"] is True


# ---------------------------------------------------------------------------
# GuardSession context manager & CLI: --verify-ledger
# ---------------------------------------------------------------------------
def test_guard_session_context_manager(tmp_path: Path) -> None:
    with GuardSession(tmp_path) as sess:
        check_advantage_and_replay(advantages=[[0.5, -0.5]], session=sess)
        check_merge_retention(proj_kept=0.95, min_retention=0.90, session=sess)
    receipt = json.loads((tmp_path / "guard_receipt.json").read_text(encoding="utf-8"))
    assert receipt["all_passed"] is True
    assert receipt["check_count"] == 2


def test_cli_verify_ledger_passes_on_public_bugs_jsonl() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "rl_runtime_guard.py"),
            "--verify-ledger",
            str(DEFAULT_LEDGER_PATH),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert data["errors"] == []
    stats = data["stats"]
    assert stats["total"] >= 76
    assert stats["checkable"] + stats["uncheckable"] == stats["total"]
    assert stats["checkable"] > 0
    assert stats["reviewer_slips_covered"] <= stats["reviewer_slips_total"]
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


def test_cli_verify_ledger_default_flag_passes() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "rl_runtime_guard.py"), "--verify-ledger", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert json.loads(proc.stdout)["ok"] is True


def test_cli_verify_ledger_fails_on_missing_check_fn(tmp_path: Path) -> None:
    bad_ledger = tmp_path / "bad_bugs.jsonl"
    row = {
        "id": "RLB-999",
        "date": "2026-12-07",
        "project": "example-run",
        "bug_class": "Mask/Token-Alignment",
        "one_liner": True,
        "slipped_reviewer": "yes",
        "symptom": "Dummy bug referencing nonexistent guard.",
        "check_fn": "check_nonexistent_guard_xyz",
        "test_id": "test_g1_clean_masks_pass_and_write_receipt",
        "cookbook_ref": "core/03_preference_and_dpo.md",
    }
    bad_ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "rl_runtime_guard.py"),
            "--verify-ledger",
            "--ledger",
            str(bad_ledger),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "does not exist in rl_runtime_guard.py" in proc.stderr


def test_cli_verify_ledger_fails_on_missing_test_id(tmp_path: Path) -> None:
    bad_ledger = tmp_path / "bad_test_id.jsonl"
    row = {
        "id": "RLB-998",
        "date": "2026-12-07",
        "project": "example-run",
        "bug_class": "Mask/Token-Alignment",
        "one_liner": True,
        "slipped_reviewer": "no_reviewer",
        "symptom": "Dummy bug referencing nonexistent test_id.",
        "check_fn": "check_batch_masks",
        "test_id": "test_nonexistent_regression_case_xyz",
        "cookbook_ref": "core/03_preference_and_dpo.md",
    }
    bad_ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "rl_runtime_guard.py"),
            "--verify-ledger",
            str(bad_ledger),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "not found in test_rl_runtime_guard.py" in proc.stderr


# ---------------------------------------------------------------------------
# Fail-Closed Guards, Segment Matching, Coordinate Conventions, and JSON Threshold Tests
# ---------------------------------------------------------------------------
def test_guard_session_empty_flush_fails_closed(tmp_path: Path) -> None:
    sess = GuardSession(tmp_path)
    path = sess.flush()
    receipt = json.loads(path.read_text(encoding="utf-8"))
    assert receipt["check_count"] == 0
    assert receipt["empty"] is True
    assert receipt["all_passed"] is False

    # Context manager with zero checks also flushes all_passed=False
    ctx_dir = tmp_path / "ctx_empty"
    with GuardSession(ctx_dir):
        pass
    ctx_receipt = json.loads((ctx_dir / "guard_receipt.json").read_text(encoding="utf-8"))
    assert ctx_receipt["check_count"] == 0
    assert ctx_receipt["empty"] is True
    assert ctx_receipt["all_passed"] is False


def test_empty_payloads_fail_closed_across_guards() -> None:
    with pytest.raises(RLGuardError, match="no checkable inputs"):
        check_batch_masks()
    with pytest.raises(RLGuardError, match="no checkable inputs"):
        check_advantage_and_replay()
    with pytest.raises(RLGuardError, match="no thresholds or resume invariants"):
        check_kill_gate_and_resume({}, {})
    with pytest.raises(RLGuardError, match="no checkable inputs"):
        check_eval_harness()
    with pytest.raises(RLGuardError, match="no checkable inputs"):
        check_remote_bundle_and_env()
    with pytest.raises(RLGuardError, match="no checkable inputs"):
        check_merge_retention()


def test_g5_accepts_json_list_thresholds_and_rejects_malformed() -> None:
    res = check_kill_gate_and_resume(
        metrics={"kl_div": 0.12, "pass_rate": 0.65},
        thresholds={"kl_div": ["<=", 0.25], "pass_rate": [">=", 0.50]},
    )
    assert res["thresholds_checked"] == 2

    with pytest.raises(RLGuardError, match="kill-gate breached"):
        check_kill_gate_and_resume(
            metrics={"kl_div": 0.35},
            thresholds={"kl_div": ["<=", 0.25]},
        )

    with pytest.raises(RLGuardError, match="invalid threshold"):
        check_kill_gate_and_resume(
            metrics={"kl_div": 0.10},
            thresholds={"kl_div": ["<="]},
        )


def test_g3_dense_mlp_gate_proj_passes_while_moe_router_gate_fails() -> None:
    # Dense SwiGLU gate_proj + shared_experts.gate_proj MUST PASS under default forbidden_substrings
    dense_params = [
        ("model.embed_tokens.weight", _FakeTensor(4096, "cuda:0", False)),
        ("model.layers.0.self_attn.q_proj.lora_A.weight", _FakeTensor(512, "cuda:0", True)),
        ("model.layers.0.mlp.gate_proj.lora_A.weight", _FakeTensor(512, "cuda:0", True)),
        ("model.layers.0.mlp.up_proj.lora_A.weight", _FakeTensor(512, "cuda:0", True)),
        ("model.layers.0.mlp.down_proj.lora_A.weight", _FakeTensor(512, "cuda:0", True)),
        ("model.layers.0.mlp.shared_experts.gate_proj.lora_A.weight", _FakeTensor(512, "cuda:0", True)),
    ]
    dense_model = _FakeModel(training=True, embed_device="cuda:0", params=dense_params, grad_ckpt=True)
    res = check_model_state_and_device(
        dense_model,
        expected_device="cuda",
        train_attn=True,
        train_mlp=True,
        train_unembed=False,
    )
    assert res["has_mlp"] is True
    assert res["trainable_tensors"] == 5

    # MoE router mlp.gate.weight MUST FAIL
    router_params = [
        ("model.embed_tokens.weight", _FakeTensor(4096, "cuda:0", False)),
        ("model.layers.0.mlp.gate.weight", _FakeTensor(512, "cuda:0", True)),
    ]
    router_model = _FakeModel(training=True, embed_device="cuda:0", params=router_params, grad_ckpt=True)
    with pytest.raises(RLGuardError, match="forbidden trainable target 'mlp.gate'"):
        check_model_state_and_device(router_model, expected_device="cuda")


def test_g1_shifted_and_unshifted_coordinate_conventions() -> None:
    # full_ids length 6, prompt_len=2 => targets=full_ids[1:] length 5, prompt target is index 0
    full_ids = [10, 11, 200, 30, 31, 99]
    shifted_chosen = [0.0, 0.0, 1.0, 1.0, 1.0]
    shifted_rejected = [0.0, 0.0, 1.0, 1.0, 0.0]

    res = check_batch_masks(
        input_ids=full_ids,
        prompt_len=2,
        chosen_mask=shifted_chosen,
        rejected_mask=shifted_rejected,
        shifted=True,
        forbidden_rejected_ids={200},
        eos_ids={99},
        require_eos_unmasked=True,
    )
    assert res["shifted"] is True

    # Mixing shifted mask into unshifted mode MUST fail with clear hint
    with pytest.raises(RLGuardError, match="shifted=True"):
        check_batch_masks(
            input_ids=full_ids,
            prompt_len=2,
            chosen_mask=shifted_chosen,
            shifted=False,
        )

    # Shifted forbidden token at targets[1] == full_ids[2] == 200 MUST be caught
    with pytest.raises(RLGuardError, match="forbidden closing/tag ids"):
        check_batch_masks(
            input_ids=full_ids,
            prompt_len=2,
            rejected_mask=[0.0, 1.0, 1.0, 1.0, 0.0],
            shifted=True,
            forbidden_rejected_ids={200},
        )


def test_g8_merge_scale_and_overshoot_bounds() -> None:
    # WiSE-FT alpha=0.5 gives raw proj_kept=0.50, scaled=1.00 -> PASS
    res = check_merge_retention(proj_kept=0.50, merge_scale=0.5)
    assert math.isclose(res["min_proj_kept"], 0.50)

    # Overshoot proj_kept=1.35 at default merge_scale=1.0 -> FAIL
    with pytest.raises(RLGuardError, match="merge overshoot"):
        check_merge_retention(proj_kept=1.35)


# ---------------------------------------------------------------------------
# Public-Hygiene Zero-Leak Gate Across the Entire Repository (Generic Patterns + Optional Private Denylist)
# ---------------------------------------------------------------------------
def test_zero_private_leaks_across_entire_repo() -> None:
    """Scan every tracked text file in the repository against generic public-hygiene patterns."""
    import rlc as _rlc

    skip_dirs = {".git", "build", "__pycache__", ".pytest_cache"}
    leaks: list[str] = []
    for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() in {".db", ".png", ".jpg", ".pdf", ".pyc", ".gz", ".zip"}:
                continue
            try:
                text = fpath.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            rel = fpath.relative_to(REPO_ROOT).as_posix()
            for label, pat in _rlc.PUBLIC_HYGIENE_PATTERNS:
                m = pat.search(text)
                if m:
                    line_no = text.count("\n", 0, m.start()) + 1
                    leaks.append(f"{rel}:L{line_no} [{label}] {m.group(0)!r}")

    assert leaks == [], "Public-hygiene leak(s) detected:\n" + "\n".join(leaks)


def test_public_hygiene_generic_patterns_and_private_denylist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify generic path/secret/TODO patterns and optional --private-denylist / RLC_PRIVATE_DENYLIST."""
    import rlc as _rlc

    sample_dir = tmp_path / "repo"
    sample_dir.mkdir()

    # 1. Generic home path, secret token shape, and internal TODO marker
    home_sample = "/" + "home/" + "alice/workspace"
    secret_sample = "sk-" + "A1b2C3d4E5f6G7h8I9j0K1L2"
    todo_sample = "TODO(" + "internal): remove before release"
    (sample_dir / "leak_generic.md").write_text(
        f"Path: {home_sample}\nSecret: {secret_sample}\nNote: {todo_sample}\n",
        encoding="utf-8",
    )
    ok_g, viols_g = _rlc.lint_repo(sample_dir)
    assert ok_g is False
    msgs = "\n".join(v.message for v in viols_g)
    assert "private_local_path" in msgs
    assert "credential_shape" in msgs
    assert "internal_todo_marker" in msgs

    # 2. Optional untracked private denylist via explicit argument and env var using synthetic dummy token
    (sample_dir / "leak_generic.md").unlink()
    (sample_dir / "doc.md").write_text("Clean prose referencing SYNTH_PRIVATE_TOKEN_XYZ.\n", encoding="utf-8")
    ok_clean, _ = _rlc.lint_repo(sample_dir)
    assert ok_clean is True

    denylist_file = tmp_path / "private_denylist.txt"
    denylist_file.write_text("# local-only denylist\nsynth_marker::SYNTH_PRIVATE_TOKEN_[A-Z]+\n", encoding="utf-8")

    ok_arg, viols_arg = _rlc.lint_repo(sample_dir, private_denylist=denylist_file)
    assert ok_arg is False
    assert any("synth_marker" in v.message for v in viols_arg)

    monkeypatch.setenv("RLC_PRIVATE_DENYLIST", str(denylist_file))
    ok_env, viols_env = _rlc.lint_repo(sample_dir)
    assert ok_env is False
    assert any("synth_marker" in v.message for v in viols_env)


def test_guard_hardening_g1_g2_g4_g5_g6_g7_g8_fail_closed(tmp_path: Path) -> None:
    # G1: 2D input_ids handled cleanly; negative last_n_think_indices rejected
    res_g1 = check_batch_masks(input_ids=[[1, 2, 3]], prompt_len=1, chosen_mask=[[0.0, 1.0, 1.0]])
    assert res_g1["seq_len"] == 3
    with pytest.raises(RLGuardError, match="negative index"):
        check_batch_masks(
            input_ids=[1, 2, 3],
            rejected_mask=[0.0, 0.0, 1.0],
            last_n_think_indices=[-1],
        )

    # G2: 2D advantages respect active_token_counts (both 1D flat and 2D nested) under token_weighted=True
    with pytest.raises(RLGuardError, match="advantage sum"):
        check_advantage_and_replay(
            advantages=[[-0.5, 0.5]],
            active_token_counts=[16384, 2048],
            token_weighted=True,
        )
    with pytest.raises(RLGuardError, match="advantage sum"):
        check_advantage_and_replay(
            advantages=[[-0.5, 0.5]],
            active_token_counts=[[16384, 2048]],
            token_weighted=True,
        )
    ok_g2 = check_advantage_and_replay(
        advantages=[[-0.25, 0.25]],
        active_token_counts=[[2048, 2048]],
        token_weighted=True,
    )
    assert ok_g2["max_group_abs_sum"] < 1e-6

    # G4: bare str rejected, empty subgroup rejected, adv_div * adam_eps >= 1e-5 caught
    with pytest.raises(RLGuardError, match="not bare str"):
        check_rollout_diversity("same")
    with pytest.raises(RLGuardError, match="empty subgroup"):
        check_rollout_diversity([["a", "b"], []])
    with pytest.raises(RLGuardError, match="inflates effective eps"):
        check_rollout_diversity(["ans A", "ans B"], adam_eps=1e-7, adv_div=4096.0)

    # G5: half-paired lr, prev_step, is_resume fail closed
    with pytest.raises(RLGuardError, match="both lr and max_lr"):
        check_kill_gate_and_resume({}, {}, lr=999.0)
    with pytest.raises(RLGuardError, match="both prev_step and resume_step"):
        check_kill_gate_and_resume({}, {}, prev_step=10)
    with pytest.raises(RLGuardError, match="is_resume=True requires"):
        check_kill_gate_and_resume({}, {}, is_resume=True)

    # G6: numeric > 0 fails forbid_empty_pass
    with pytest.raises(RLGuardError, match="falsely passed empty string"):
        check_eval_harness(
            scorer_fn=lambda s: 1.0,
            golden_cases=[("valid", 1.0)],
            forbid_empty_pass=True,
        )

    # G7: half-paired spend cap, empty tar archive, and mixed safe+bare pkill -f fail closed
    with pytest.raises(RLGuardError, match="both cumulative_spend_usd and spend_cap_usd"):
        check_remote_bundle_and_env(spend_cap_usd=3.0)
    empty_tar = _make_tar(tmp_path / "empty.tar.gz", {}, uid=0, gid=0)
    with pytest.raises(RLGuardError, match="tar archive is empty"):
        check_remote_bundle_and_env(tar_path=empty_tar)
    with pytest.raises(RLGuardError, match="bare `pkill -f`"):
        check_remote_bundle_and_env(launch_script_text="pkill -f '[v]llm'\npkill -f train.py\n")

    # G8: shape mismatch, missing key, missing adapter_config record all_passed=False in receipt;
    # and passing proj_kept does NOT skip weight checks
    g8_dir = tmp_path / "g8_sess"
    sess = GuardSession(g8_dir)
    check_merge_retention(proj_kept=0.98, session=sess)
    with pytest.raises(RLGuardError, match="weight shape mismatch"):
        check_merge_retention(
            base_weights=[1.0, 2.0],
            merged_weights=[1.0],
            delta_weights=[0.1, 0.2],
            session=sess,
        )
    receipt = json.loads((g8_dir / "guard_receipt.json").read_text(encoding="utf-8"))
    assert receipt["all_passed"] is False
    assert receipt["check_count"] == 2

    with pytest.raises(RLGuardError, match="missing from base_weights"):
        check_merge_retention(
            proj_kept=0.98,
            base_weights={},
            merged_weights={"k": [1.0]},
            delta_weights={"k": [0.1]},
        )
    with pytest.raises(RLGuardError, match="failed to load adapter_config"):
        check_merge_retention(adapter_config=tmp_path / "missing_adapter_config.json")


def test_r3_audit_fail_closed_regressions(tmp_path: Path) -> None:
    """Regression suite for all Round-3 blind-audit P0-3 and P2 runtime guard findings."""
    np = pytest.importorskip("numpy")

    # 1. G2: 2D NumPy array advantages MUST NOT flatten across groups
    with pytest.raises(RLGuardError, match="advantage sum"):
        check_advantage_and_replay(advantages=np.array([[1.0, 1.0], [-1.0, -1.0]]))
    ok_2d = check_advantage_and_replay(
        advantages=np.array([[1.0, -1.0], [0.5, -0.5]]),
        active_token_counts=np.array([[10, 10], [20, 20]]),
    )
    assert ok_2d["group_count"] == 2

    # 2. G2: zero/non-positive length-invariance gradients MUST FAIL closed
    with pytest.raises(RLGuardError, match="must be > 0"):
        check_advantage_and_replay(grad_long_trunc=0.0, grad_short_fail=0.0)

    # 3. G3: forbidden_substrings=("norm",) catches all standard HF norm variants without false positives
    for bad_norm in (
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.k_norm.weight",
        "model.norm.weight",
        "model.final_norm.weight",
        "model.layers.0.rmsnorm.weight",
    ):
        m_bad = _FakeModel(
            params=[
                ("model.layers.0.self_attn.q_proj.lora_A", _FakeTensor(64, "cuda:0", True)),
                (bad_norm, _FakeTensor(32, "cuda:0", True)),
            ]
        )
        with pytest.raises(RLGuardError, match="forbidden trainable target 'norm'"):
            check_model_state_and_device(
                m_bad,
                forbidden_substrings=("embed_tokens", "norm", "mtp", "visual"),
                expected_device="cuda:0",
            )

    m_safe = _FakeModel(
        params=[
            ("model.layers.0.self_attn.q_proj.lora_A", _FakeTensor(64, "cuda:0", True)),
            ("model.layers.0.normal_proj.weight", _FakeTensor(32, "cuda:0", True)),
            ("model.normalize_input.weight", _FakeTensor(32, "cuda:0", True)),
        ]
    )
    res_safe = check_model_state_and_device(
        m_safe,
        forbidden_substrings=("embed_tokens", "norm", "mtp", "visual"),
        expected_device="cuda:0",
    )
    assert res_safe["trainable_params"] == 128

    # 4. G1: forbidden_rejected_ids without input_ids, empty decoded_texts, empty chosen_texts MUST FAIL closed
    with pytest.raises(RLGuardError, match="without input_ids"):
        check_batch_masks(rejected_mask=[0.0, 1.0, 1.0], forbidden_rejected_ids={200})
    with pytest.raises(RLGuardError, match="empty decoded_texts"):
        check_batch_masks(decoded_texts=[], required_tags=("</think>",))
    with pytest.raises(RLGuardError, match="empty chosen_texts"):
        check_batch_masks(chosen_texts=[], forbid_abstention_nll=True)

    # 5. G4: NaN / Inf lora_adapter_scales MUST FAIL closed
    with pytest.raises(RLGuardError, match="non-zero scale"):
        check_rollout_diversity(
            [["a", "b"]],
            lora_adapter_scales={"layer0": float("nan")},
        )
    with pytest.raises(RLGuardError, match="non-zero scale"):
        check_rollout_diversity(
            [["a", "b"]],
            lora_adapter_scales={"layer0": float("inf")},
        )

    # 6. G6: empty train_texts=[] MUST FAIL closed; whitespace-free CJK 13-gram overlap caught
    with pytest.raises(RLGuardError, match="train_texts is empty"):
        check_eval_harness(train_texts=[], eval_texts=["hello world"])
    cjk_eval = "这是一个用于验证中文数据泄漏检测机制的测试句子包含足够的字符"
    cjk_train = "前缀内容" + cjk_eval[2:18] + "后缀内容"
    with pytest.raises(RLGuardError, match="13-gram train-vs-eval leak"):
        check_eval_harness(train_texts=[cjk_train], eval_texts=[cjk_eval], ngram_size=13)

    # 7. G7: bundle_entrypoint path traversal escapes tmp_root -> FAIL closed
    good_tar = _make_tar(tmp_path / "ok_bundle.tar.gz", {"pkg/train.py": "X = 1\n"}, uid=0, gid=0)
    with pytest.raises(RLGuardError, match="escapes extraction directory"):
        check_remote_bundle_and_env(
            tar_path=good_tar,
            bundle_entrypoint="../../etc/passwd",
            run_isolated_import_check=True,
        )


def test_r4_p0_p1_nan_empty_neg_bool_clamped_zero_clean_numpy_and_rlb008() -> None:
    # P0-3: G9 canvas_unique_colors=nan/inf/bool and canvas_rgb_std=bool MUST FAIL closed
    for bad_colors in (float("nan"), float("inf"), True):
        with pytest.raises(RLGuardError, match="unique_colors"):
            check_webgl_canvas_nonblank(
                html_text="<html><body><canvas></canvas></body></html>",
                canvas_rgb_std=12.0,
                canvas_unique_colors=bad_colors,  # type: ignore[arg-type]
            )
    with pytest.raises(RLGuardError, match="blank canvas"):
        check_webgl_canvas_nonblank(
            html_text="<html><body><canvas></canvas></body></html>",
            canvas_rgb_std=True,  # type: ignore[arg-type]
            canvas_unique_colors=64,
        )

    # P0-3 + P1-2: G1 empty input_ids=[], negative/bool masks, negative/bool skip counts MUST FAIL closed
    with pytest.raises(RLGuardError, match="input_ids is empty"):
        check_batch_masks(input_ids=[], chosen_mask=[0.0, 1.0, 1.0])
    with pytest.raises(RLGuardError, match="negative mask weights"):
        check_batch_masks(input_ids=[1, 2, 3], chosen_mask=[0.0, -5.0, 1.0])
    with pytest.raises(RLGuardError, match="invalid chosen_mask"):
        check_batch_masks(input_ids=[1, 2], chosen_mask=[False, True])  # type: ignore[list-item]
    with pytest.raises(RLGuardError, match="skipped_train_rate"):
        check_batch_masks(skipped_train_rate=-0.5)
    with pytest.raises(RLGuardError, match="skipped_train_rate"):
        check_batch_masks(skipped_train_rate=False)  # type: ignore[arg-type]
    with pytest.raises(RLGuardError, match="skipped_val_count"):
        check_batch_masks(skipped_val_count=-3)
    with pytest.raises(RLGuardError, match="skipped_val_count"):
        check_batch_masks(skipped_val_count=False)  # type: ignore[arg-type]

    # P1-2: G7 negative/bool pods_launched_in_stage MUST FAIL closed
    with pytest.raises(RLGuardError, match="pods_launched_in_stage"):
        check_remote_bundle_and_env(max_pods_per_stage=1, pods_launched_in_stage=-2)
    with pytest.raises(RLGuardError, match="pods_launched_in_stage"):
        check_remote_bundle_and_env(max_pods_per_stage=1, pods_launched_in_stage=False)  # type: ignore[arg-type]

    # P1-2: G8 negative/bool max_abs_diff MUST FAIL closed
    with pytest.raises(RLGuardError, match="max_abs_diff"):
        check_merge_retention(max_abs_diff=-1.0)
    with pytest.raises(RLGuardError, match="max_abs_diff"):
        check_merge_retention(max_abs_diff=False)  # type: ignore[arg-type]

    # P1-4: G2 clamped_zero_clean=True allows RLC-032 post-clamp negative group sum while blocking positive drift
    clamped_group = [0.0, 0.0, -0.015, -0.015, -0.015, -0.015, -0.015, -0.015]
    with pytest.raises(RLGuardError, match="advantage sum"):
        check_advantage_and_replay(advantages=[clamped_group])
    res_clamped = check_advantage_and_replay(
        advantages=[clamped_group],
        clamped_zero_clean=True,
        sloppy_advantages=[0.0, 0.0],
    )
    assert res_clamped["clamped_zero_clean"] is True
    with pytest.raises(RLGuardError, match="positive drift"):
        check_advantage_and_replay(advantages=[[0.1, 0.1, -0.05]], clamped_zero_clean=True)
    with pytest.raises(RLGuardError, match="sloppy rollouts"):
        check_advantage_and_replay(
            advantages=[clamped_group],
            clamped_zero_clean=True,
            sloppy_advantages=[0.02],
        )

    # P1-6: Vectorized NumPy fast path in G8 check_merge_retention
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(123)
    base_arr = rng.normal(0.0, 0.05, size=(128, 128)).astype(np.float32)
    delta_arr = rng.normal(0.0, 1e-4, size=(128, 128)).astype(np.float32)
    merged_arr = (base_arr.astype(np.float64) + delta_arr.astype(np.float64)).astype(np.float32)
    res_np = check_merge_retention(
        base_weights=base_arr,
        merged_weights=merged_arr,
        delta_weights=delta_arr,
    )
    assert 0.99 <= res_np["min_proj_kept"] <= 1.01

    # P1-8: RLB-008 exact eps=1e-12 caught (both adv_div=1 and adv_div=4096), while eps=1e-8/adv_div=1 passes
    with pytest.raises(RLGuardError, match="under-epsilon floor"):
        check_rollout_diversity(["ans A", "ans B"], adam_eps=1e-12, adv_div=4096.0)
    with pytest.raises(RLGuardError, match="under-epsilon floor"):
        check_rollout_diversity(["ans A", "ans B"], adam_eps=1e-12, adv_div=1.0)
    res_eps_ok = check_rollout_diversity(["ans A", "ans B"], adam_eps=1e-8, adv_div=1.0)
    assert res_eps_ok["min_group_uniq"] == 2
