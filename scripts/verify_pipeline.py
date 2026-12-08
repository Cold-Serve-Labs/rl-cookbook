#!/usr/bin/env python3
"""Step-0 mathematical, masking, and G1-G9 runtime invariant verifier for Cold-Serve Labs RL Cookbook v2.

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).

Zero external dependencies (Python stdlib only); integrates `scripts/rl_runtime_guard.py`
(G1-G9 fail-closed runtime bug guards + `--verify-ledger`), automatically accelerates
vector operations with NumPy or PyTorch when installed, and gracefully reports if
PyTorch is absent during `--self-test`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import re
import struct
import sys
import tarfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import rl_runtime_guard as _rtg  # noqa: E402
from rl_runtime_guard import (  # noqa: E402
    DEFAULT_BOXED_GOLDEN_CASES,
    DEFAULT_LEDGER_PATH,
    DEFAULT_MCQ_GOLDEN_CASES,
    DEFAULT_TESTS_PATH,
    GUARD_REGISTRY,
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
    verify_ledger,
)


@dataclass
class CheckResult:
    """Structured binary pass/fail result returned by every invariant and guard."""

    name: str
    passed: bool
    status: str  # "PASS" | "WARN" | "FAIL"
    message: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 1. Gradient Accumulation Length-Invariance (Token-Mass Normalization)
# ---------------------------------------------------------------------------


def compute_token_normalized_ga_loss(
    microbatch_losses_and_lengths: Sequence[tuple[float, int] | dict[str, Any]],
    mode: str = "mean",
) -> tuple[float, float, int]:
    """Compute exact token-normalized GA loss and naive microbatch-mean loss.

    Args:
        microbatch_losses_and_lengths: Sequence of `(loss_i, active_tokens_i)` or
            dicts `{"loss": float, "n_tokens": int}`.
        mode: `"mean"` when `loss_i` is per-microbatch mean over its active tokens;
            `"sum"` when `loss_i` is the sum of token losses in microbatch `i`.

    Returns:
        `(exact_token_mean, naive_microbatch_mean, total_tokens)`.
    """
    if not microbatch_losses_and_lengths:
        raise ValueError("microbatch_losses_and_lengths must be non-empty")

    total_loss_sum = 0.0
    total_tokens = 0
    means: list[float] = []

    for item in microbatch_losses_and_lengths:
        if isinstance(item, dict):
            loss_val = float(item["loss"])
            n_tok = int(item["n_tokens"])
        else:
            loss_val = float(item[0])
            n_tok = int(item[1])
        if not math.isfinite(loss_val):
            raise ValueError(f"Non-finite microbatch loss: {loss_val}")
        if n_tok < 0:
            raise ValueError(f"Negative active token count: {n_tok}")
        if n_tok == 0:
            continue
        if mode == "mean":
            total_loss_sum += loss_val * n_tok
            means.append(loss_val)
        elif mode == "sum":
            total_loss_sum += loss_val
            means.append(loss_val / n_tok)
        else:
            raise ValueError(f"Unsupported mode: {mode!r} (expected 'mean' or 'sum')")
        total_tokens += n_tok

    if total_tokens <= 0:
        raise ValueError("Total active token count across microbatches is zero")

    exact = total_loss_sum / total_tokens
    naive = sum(means) / len(means)
    return exact, naive, total_tokens


def check_grad_accum_length_invariance(
    microbatch_losses_and_lengths: Sequence[tuple[float, int] | dict[str, Any]],
    reported_loss: float | None = None,
    reducer: Callable[[Sequence[Any]], float] | None = None,
    mode: str = "mean",
    tol: float = 1e-6,
) -> CheckResult:
    """Prove token-normalized GA matches full-batch token mean.

    Catches the 10-50x short-row over-weighting bug produced by averaging
    per-microbatch means (`sum(L_i) / M`) instead of dividing total loss sum by
    total active tokens (`sum(L_i * n_i) / sum(n_i)`).
    """
    try:
        exact, naive, total_tokens = compute_token_normalized_ga_loss(
            microbatch_losses_and_lengths, mode=mode
        )
    except ValueError as exc:
        return CheckResult(
            name="check_grad_accum_length_invariance",
            passed=False,
            status="FAIL",
            message=f"Invalid microbatch input: {exc}",
        )

    lengths = [
        int(x["n_tokens"] if isinstance(x, dict) else x[1])
        for x in microbatch_losses_and_lengths
        if int(x["n_tokens"] if isinstance(x, dict) else x[1]) > 0
    ]
    min_len = min(lengths)
    max_len = max(lengths)
    length_ratio = max_len / min_len if min_len > 0 else float("inf")

    if reducer is not None:
        actual = float(reducer(microbatch_losses_and_lengths))
    elif reported_loss is not None:
        actual = float(reported_loss)
    else:
        return CheckResult(
            name="check_grad_accum_length_invariance",
            passed=False,
            status="FAIL",
            message="Missing reported_loss or reducer: refusing vacuous GA invariance pass",
            metrics={"exact_token_mean": exact, "total_tokens": total_tokens},
        )

    if not math.isfinite(actual):
        return CheckResult(
            name="check_grad_accum_length_invariance",
            passed=False,
            status="FAIL",
            message=f"Reported GA loss is non-finite: {actual}",
            metrics={"exact_token_mean": exact, "actual_loss": actual},
        )

    abs_err = abs(actual - exact)
    bound = tol * max(1.0, abs(exact))
    passed = abs_err <= bound
    msg = (
        f"Token-normalized GA matches full-batch token mean ({actual:.6f} vs {exact:.6f})"
        if passed
        else (
            f"GA length-bias detected: reported={actual:.6f} != exact_token_mean={exact:.6f} "
            f"(naive_microbatch_mean={naive:.6f}, max/min token ratio={length_ratio:.1f}x)"
        )
    )
    return CheckResult(
        name="check_grad_accum_length_invariance",
        passed=passed,
        status="PASS" if passed else "FAIL",
        message=msg,
        metrics={
            "exact_token_mean": exact,
            "actual_loss": actual,
            "naive_microbatch_mean": naive,
            "abs_err": abs_err,
            "total_tokens": total_tokens,
            "max_min_length_ratio": length_ratio,
        },
    )


# ---------------------------------------------------------------------------
# 2. Replay Token-Mass Share Accounting
# ---------------------------------------------------------------------------


def _flatten_weights(weights: Sequence[Any]) -> tuple[float, int, bool]:
    """Return `(total_mass, n_rows, has_negative)` for flat or per-example weight lists."""
    total = 0.0
    has_neg = False
    seq_weights: Any = (
        weights.tolist()
        if hasattr(weights, "tolist") and not isinstance(weights, (str, bytes))
        else weights
    )
    first = seq_weights[0] if len(seq_weights) > 0 else None
    is_nested = first is not None and (
        isinstance(first, (list, tuple))
        or (hasattr(first, "tolist") and not isinstance(first, (str, bytes)))
    )
    if is_nested:
        for seq in seq_weights:
            row = seq.tolist() if hasattr(seq, "tolist") and not isinstance(seq, (str, bytes)) else seq
            for w in row:
                fw = float(w)
                if not math.isfinite(fw):
                    raise ValueError(f"Non-finite weight: {fw}")
                if fw < 0.0:
                    has_neg = True
                total += fw
        return total, len(seq_weights), has_neg
    for w in seq_weights:
        fw = float(w)
        if not math.isfinite(fw):
            raise ValueError(f"Non-finite weight: {fw}")
        if fw < 0.0:
            has_neg = True
        total += fw
    return total, len(seq_weights), has_neg


def check_replay_token_mass(
    task_weights: Sequence[Any],
    replay_weights: Sequence[Any],
    target_share: float,
    tol: float = 0.05,
) -> CheckResult:
    """Verify replay gradient share by active token mass, not example row ratio.

    Catches row-ratio dilution where short replay rows make up e.g. 20% of examples
    but only 2.97% of active completion token mass.
    """
    if not (0.0 <= target_share <= 1.0):
        return CheckResult(
            name="check_replay_token_mass",
            passed=False,
            status="FAIL",
            message=f"target_share must be in [0, 1], got {target_share}",
        )
    try:
        task_mass, task_rows, task_neg = _flatten_weights(task_weights)
        replay_mass, replay_rows, replay_neg = _flatten_weights(replay_weights)
    except ValueError as exc:
        return CheckResult(
            name="check_replay_token_mass",
            passed=False,
            status="FAIL",
            message=str(exc),
        )

    if task_neg or replay_neg:
        return CheckResult(
            name="check_replay_token_mass",
            passed=False,
            status="FAIL",
            message="Negative token weights detected in task_weights or replay_weights",
        )

    total_mass = task_mass + replay_mass
    if total_mass <= 0.0:
        return CheckResult(
            name="check_replay_token_mass",
            passed=False,
            status="FAIL",
            message="Total active token mass is zero",
        )

    actual_share = replay_mass / total_mass
    total_rows = task_rows + replay_rows
    row_share = (replay_rows / total_rows) if total_rows > 0 else 0.0
    err = abs(actual_share - target_share)
    passed = err <= tol
    msg = (
        f"Replay token-mass share {actual_share:.4f} within +/-{tol:.4f} of target {target_share:.4f}"
        if passed
        else (
            f"Replay token-mass dilution/mismatch: actual_token_share={actual_share:.4f} "
            f"(row_share={row_share:.4f}) vs target={target_share:.4f} +/- {tol:.4f}"
        )
    )
    return CheckResult(
        name="check_replay_token_mass",
        passed=passed,
        status="PASS" if passed else "FAIL",
        message=msg,
        metrics={
            "task_mass": task_mass,
            "replay_mass": replay_mass,
            "actual_share": actual_share,
            "row_share": row_share,
            "target_share": target_share,
            "abs_err": err,
        },
    )


# ---------------------------------------------------------------------------
# 3. Prompt-Anchored & Span-Weighted DPO Masking
# ---------------------------------------------------------------------------


def build_span_dpo_weights(
    full_ids: Sequence[int],
    prompt_len: int,
    tell_spans: Sequence[tuple[int, int]],
    eos_ids: set[int] | frozenset[int],
    zero_spans: Sequence[tuple[int, int]] = (),
    base_w: float = 1.0,
    tell_w: float = 6.0,
) -> list[float]:
    """Return per-target DPO weights aligned to shifted targets `full_ids[1:]`.

    All `(start, end)` spans in `tell_spans` and `zero_spans` (e.g., `<think>` or
    shared prefix) are half-open indices into `full_ids` and are shifted by `-1`
    to align with `targets[pos] == full_ids[pos + 1]`.
    """
    if len(full_ids) < 2:
        return []
    targets = full_ids[1:]
    total_len = len(targets)
    w = [0.0] * total_len
    comp_start = max(0, prompt_len - 1)
    for pos in range(comp_start, total_len):
        w[pos] = float(base_w)
    for s, e in tell_spans:
        for pos in range(max(comp_start, s - 1), min(total_len, e - 1)):
            w[pos] = float(tell_w)
    for s, e in zero_spans:
        for pos in range(max(comp_start, s - 1), min(total_len, e - 1)):
            w[pos] = 0.0
    for pos in range(total_len - 1, comp_start - 1, -1):
        if targets[pos] in eos_ids:
            w[pos] = 0.0
        else:
            break
    return w


def check_dpo_prompt_anchored_mask(
    prompt_len: int,
    full_len: int,
    mask: Sequence[float],
    targets: Sequence[int] | None = None,
    eos_ids: set[int] | frozenset[int] | None = None,
    zero_spans: Sequence[tuple[int, int]] = (),
    allow_empty_completion: bool = False,
) -> CheckResult:
    """Verify shifted next-token DPO mask has zero prompt leak and zero trailing EOS.

    Catches:
    - Unshifted mask length (`len(mask) != full_len - 1`)
    - Prompt token leakage (`mask[pos] != 0` for `pos < prompt_len - 1`)
    - Off-by-one trailing EOS leakage (`targets[pos] in eos_ids` left non-zero)
    - Leaked `zero_spans` (e.g. `<think>` tokens with non-zero weight)
    - All-zero completion mask when `allow_empty_completion=False`
    """
    expected_len = full_len - 1
    errors: list[str] = []

    if full_len < 2 or prompt_len < 1 or prompt_len >= full_len:
        errors.append(f"Invalid lengths: prompt_len={prompt_len}, full_len={full_len}")
    if len(mask) != expected_len:
        errors.append(
            f"Mask length mismatch: got {len(mask)}, expected full_len-1={expected_len} "
            "(shifted next-token coordinates)"
        )
    if targets is not None and len(targets) != expected_len:
        errors.append(f"Targets length mismatch: got {len(targets)}, expected {expected_len}")

    if errors:
        return CheckResult(
            name="check_dpo_prompt_anchored_mask",
            passed=False,
            status="FAIL",
            message="; ".join(errors),
            metrics={"prompt_len": prompt_len, "full_len": full_len, "mask_len": len(mask)},
        )

    comp_start = max(0, prompt_len - 1)
    for pos, val in enumerate(mask):
        fv = float(val)
        if not math.isfinite(fv) or fv < 0.0:
            errors.append(f"Invalid weight mask[{pos}]={val}")
            break

    leaked_prompt_pos = [pos for pos in range(comp_start) if float(mask[pos]) != 0.0]
    if leaked_prompt_pos:
        errors.append(f"Prompt leakage at shifted target positions {leaked_prompt_pos[:5]}")

    leaked_zero_pos: list[int] = []
    for s, e in zero_spans:
        for pos in range(max(comp_start, s - 1), min(expected_len, e - 1)):
            if float(mask[pos]) != 0.0:
                leaked_zero_pos.append(pos)
    if leaked_zero_pos:
        errors.append(f"Zero-span leakage at shifted positions {leaked_zero_pos[:5]}")

    leaked_eos_pos: list[int] = []
    if eos_ids and targets is not None:
        for pos in range(expected_len - 1, comp_start - 1, -1):
            if targets[pos] in eos_ids:
                if float(mask[pos]) != 0.0:
                    leaked_eos_pos.append(pos)
            else:
                break
    if leaked_eos_pos:
        errors.append(
            f"Trailing EOS not zeroed at shifted target positions {leaked_eos_pos} "
            "(check off-by-one indexing on targets = full_ids[1:])"
        )

    active_comp_mass = sum(float(mask[pos]) for pos in range(comp_start, expected_len))
    if not allow_empty_completion and active_comp_mass <= 0.0:
        errors.append("Active completion weight mass is zero")

    passed = not errors
    return CheckResult(
        name="check_dpo_prompt_anchored_mask",
        passed=passed,
        status="PASS" if passed else "FAIL",
        message="Prompt-anchored shifted DPO mask verified" if passed else "; ".join(errors),
        metrics={
            "comp_start": comp_start,
            "active_comp_mass": active_comp_mass,
            "leaked_prompt_count": len(leaked_prompt_pos),
            "leaked_eos_count": len(leaked_eos_pos),
            "leaked_zero_span_count": len(leaked_zero_pos),
        },
    )


def check_dpo_pair_eos_symmetry(
    chosen_mask: Sequence[float],
    chosen_targets: Sequence[int],
    rejected_mask: Sequence[float],
    rejected_targets: Sequence[int],
    eos_ids: set[int] | frozenset[int],
) -> CheckResult:
    """Catch asymmetric trailing EOS masking between chosen and rejected completions."""
    if not eos_ids:
        return CheckResult(
            name="check_dpo_pair_eos_symmetry",
            passed=False,
            status="FAIL",
            message="eos_ids must be non-empty",
        )
    if len(chosen_mask) != len(chosen_targets):
        return CheckResult(
            name="check_dpo_pair_eos_symmetry",
            passed=False,
            status="FAIL",
            message=f"chosen_mask len ({len(chosen_mask)}) != chosen_targets len ({len(chosen_targets)})",
        )
    if len(rejected_mask) != len(rejected_targets):
        return CheckResult(
            name="check_dpo_pair_eos_symmetry",
            passed=False,
            status="FAIL",
            message=f"rejected_mask len ({len(rejected_mask)}) != rejected_targets len ({len(rejected_targets)})",
        )

    def _trailing_eos_weight(mask: Sequence[float], targets: Sequence[int]) -> tuple[float, bool]:
        total = 0.0
        for pos in range(len(targets) - 1, -1, -1):
            if targets[pos] in eos_ids:
                val = float(mask[pos])
                if not math.isfinite(val):
                    return val, True
                total += abs(val)
            else:
                break
        return total, False

    cw, c_bad = _trailing_eos_weight(chosen_mask, chosen_targets)
    rw, r_bad = _trailing_eos_weight(rejected_mask, rejected_targets)
    if c_bad or r_bad:
        return CheckResult(
            name="check_dpo_pair_eos_symmetry",
            passed=False,
            status="FAIL",
            message=f"Non-finite trailing EOS weight: chosen={cw}, rejected={rw}",
            metrics={"chosen_trailing_eos_weight": cw, "rejected_trailing_eos_weight": rw},
        )
    passed = cw == 0.0 and rw == 0.0
    msg = (
        "Chosen and rejected trailing EOS weights are both symmetrically zeroed"
        if passed
        else f"Asymmetric or non-zero trailing EOS weights: chosen={cw}, rejected={rw}"
    )
    return CheckResult(
        name="check_dpo_pair_eos_symmetry",
        passed=passed,
        status="PASS" if passed else "FAIL",
        message=msg,
        metrics={"chosen_trailing_eos_weight": cw, "rejected_trailing_eos_weight": rw},
    )


# ---------------------------------------------------------------------------
# 4. GRPO Exhaustive 3^G Advantage-Sign Verifier
# ---------------------------------------------------------------------------


def check_grpo_advantage_signs(
    group_size: int,
    r_clean: float,
    r_slop: float,
    r_fail: float,
    clamp_zero_clean: bool = False,
    tol: float = 1e-12,
) -> CheckResult:
    """Exhaustive 3^G outcome-table verifier for GRPO advantage signs.

    Proves across all `3^G` ordered `(clean, slop, fail)` outcomes that:
    1. Whenever `n_clean >= 1` and `n_slop >= 1`, `A_slop <= 0` (exact bound:
       `r_slop <= (r_clean + (G - 2) * r_fail) / (G - 1)`, i.e. `1 / (G - 1)`
       when `r_clean=1, r_fail=0`).
    2. Whenever `n_clean == 0` and `n_slop >= 1`, `A_slop <= 0` (requires either
       `r_slop <= r_fail` or `clamp_zero_clean=True`).
    3. Whenever `n_clean >= 1`, `A_clean >= 0`.
    """
    if group_size < 2:
        return CheckResult(
            name="check_grpo_advantage_signs",
            passed=False,
            status="FAIL",
            message=f"group_size must be >= 2, got {group_size}",
        )
    if not (
        math.isfinite(r_clean)
        and math.isfinite(r_slop)
        and math.isfinite(r_fail)
        and math.isfinite(tol)
        and tol >= 0.0
    ):
        return CheckResult(
            name="check_grpo_advantage_signs",
            passed=False,
            status="FAIL",
            message=(
                f"Non-finite reward or tolerance: r_clean={r_clean}, r_slop={r_slop}, "
                f"r_fail={r_fail}, tol={tol}"
            ),
        )
    if not (r_clean > r_fail and r_clean > r_slop):
        return CheckResult(
            name="check_grpo_advantage_signs",
            passed=False,
            status="FAIL",
            message=(
                f"Reward ordering invalid: require r_clean > max(r_slop, r_fail), "
                f"got clean={r_clean}, slop={r_slop}, fail={r_fail}"
            ),
        )

    total_ordered_outcomes = 3**group_size
    mixed_violations: list[dict[str, Any]] = []
    zero_clean_violations: list[dict[str, Any]] = []
    clean_sign_violations: list[dict[str, Any]] = []
    violating_ordered_count = 0

    fact = [math.factorial(k) for k in range(group_size + 1)]
    checked_ordered = 0

    for n_clean in range(group_size + 1):
        for n_slop in range(group_size - n_clean + 1):
            n_fail = group_size - n_clean - n_slop
            mult = fact[group_size] // (fact[n_clean] * fact[n_slop] * fact[n_fail])
            checked_ordered += mult

            mean_r = (n_clean * r_clean + n_slop * r_slop + n_fail * r_fail) / group_size
            a_clean = r_clean - mean_r
            a_slop = r_slop - mean_r
            if not (math.isfinite(mean_r) and math.isfinite(a_clean) and math.isfinite(a_slop)):
                return CheckResult(
                    name="check_grpo_advantage_signs",
                    passed=False,
                    status="FAIL",
                    message=(
                        f"Non-finite computed advantage at (n_clean={n_clean}, n_slop={n_slop}, "
                        f"n_fail={n_fail}): mean_r={mean_r}, a_clean={a_clean}, a_slop={a_slop}"
                    ),
                )

            if clamp_zero_clean and n_clean == 0:
                a_slop = min(0.0, a_slop)

            has_violation = False
            if n_clean >= 1 and a_clean < -tol:
                clean_sign_violations.append(
                    {"n_clean": n_clean, "n_slop": n_slop, "n_fail": n_fail, "a_clean": a_clean}
                )
                has_violation = True
            if n_clean >= 1 and n_slop >= 1 and a_slop > tol:
                mixed_violations.append(
                    {"n_clean": n_clean, "n_slop": n_slop, "n_fail": n_fail, "a_slop": a_slop}
                )
                has_violation = True
            if n_clean == 0 and n_slop >= 1 and a_slop > tol:
                zero_clean_violations.append(
                    {"n_clean": n_clean, "n_slop": n_slop, "n_fail": n_fail, "a_slop": a_slop}
                )
                has_violation = True
            if has_violation:
                violating_ordered_count += mult

    assert checked_ordered == total_ordered_outcomes
    max_allowed_r_slop = (r_clean + (group_size - 2) * r_fail) / (group_size - 1)
    passed = not (mixed_violations or zero_clean_violations or clean_sign_violations)
    parts: list[str] = []
    if mixed_violations:
        worst = max(mixed_violations, key=lambda d: d["a_slop"])
        parts.append(
            f"{len(mixed_violations)} mixed-group patterns give A_slop > 0 "
            f"(worst {worst}; require r_slop <= {max_allowed_r_slop:.6f})"
        )
    if zero_clean_violations:
        worst = max(zero_clean_violations, key=lambda d: d["a_slop"])
        parts.append(
            f"{len(zero_clean_violations)} zero-clean sloppy patterns give A_slop > 0 "
            f"(worst {worst}; set clamp_zero_clean=True or r_slop <= r_fail)"
        )
    if clean_sign_violations:
        parts.append(f"{len(clean_sign_violations)} patterns give A_clean < 0")

    msg = (
        f"All {total_ordered_outcomes} (3^{group_size}) GRPO outcomes satisfy A_slop <= 0 "
        f"and A_clean >= 0 (max safe r_slop={max_allowed_r_slop:.6f})"
        if passed
        else "; ".join(parts)
    )
    return CheckResult(
        name="check_grpo_advantage_signs",
        passed=passed,
        status="PASS" if passed else "FAIL",
        message=msg,
        metrics={
            "group_size": group_size,
            "total_outcomes": total_ordered_outcomes,
            "violating_ordered_outcomes": violating_ordered_count,
            "mixed_violation_patterns": len(mixed_violations),
            "zero_clean_violation_patterns": len(zero_clean_violations),
            "max_allowed_r_slop": max_allowed_r_slop,
            "clamp_zero_clean": clamp_zero_clean,
        },
    )


# ---------------------------------------------------------------------------
# 5. Compile-Only Stub EV Bound
# ---------------------------------------------------------------------------


def check_compile_stub_ev(
    c_partial: float,
    p_genuine: float,
    q_compile_only: float,
) -> CheckResult:
    """Prove genuine solving strictly dominates compile-only stub hacking.

    Genuine EV = `p_genuine * 1.0 + q_compile_only * c_partial`.
    Stub EV    = `c_partial`.
    Requires `c_partial < p_genuine / (1 - q_compile_only)`.
    """
    if not (0.0 <= p_genuine <= 1.0 and 0.0 <= q_compile_only < 1.0 and p_genuine + q_compile_only <= 1.0 + 1e-12):
        return CheckResult(
            name="check_compile_stub_ev",
            passed=False,
            status="FAIL",
            message=(
                f"Invalid probabilities: require p>=0, 0<=q<1, p+q<=1; "
                f"got p={p_genuine}, q={q_compile_only}"
            ),
        )
    if c_partial < 0.0:
        return CheckResult(
            name="check_compile_stub_ev",
            passed=False,
            status="FAIL",
            message=f"c_partial must be >= 0, got {c_partial}",
        )

    max_safe_c = p_genuine / (1.0 - q_compile_only)
    ev_genuine = p_genuine + q_compile_only * c_partial
    ev_stub = c_partial
    passed = c_partial < max_safe_c
    msg = (
        f"Genuine solving dominates stubs: c_partial={c_partial:.4f} < {max_safe_c:.4f} "
        f"(EV_genuine={ev_genuine:.4f} > EV_stub={ev_stub:.4f})"
        if passed
        else (
            f"Stub-hacking risk: c_partial={c_partial:.4f} >= p/(1-q)={max_safe_c:.4f} "
            f"(EV_stub={ev_stub:.4f} >= EV_genuine={ev_genuine:.4f})"
        )
    )
    return CheckResult(
        name="check_compile_stub_ev",
        passed=passed,
        status="PASS" if passed else "FAIL",
        message=msg,
        metrics={
            "c_partial": c_partial,
            "p_genuine": p_genuine,
            "q_compile_only": q_compile_only,
            "max_safe_c": max_safe_c,
            "ev_genuine": ev_genuine,
            "ev_stub": ev_stub,
        },
    )


# ---------------------------------------------------------------------------
# 6. Truncation Gradient-Mass Invariant
# ---------------------------------------------------------------------------


def check_truncation_grad_mass(
    short_grad_norm: float,
    long_trunc_grad_norm: float,
    min_ratio: float = 1.0,
) -> CheckResult:
    """Catch truncation-damping / `1/|o_i|` stall bugs (`long_trunc >= short`)."""
    if not (math.isfinite(short_grad_norm) and math.isfinite(long_trunc_grad_norm)):
        return CheckResult(
            name="check_truncation_grad_mass",
            passed=False,
            status="FAIL",
            message=f"Non-finite grad norms: short={short_grad_norm}, long_trunc={long_trunc_grad_norm}",
        )
    if short_grad_norm <= 0.0 or long_trunc_grad_norm <= 0.0:
        return CheckResult(
            name="check_truncation_grad_mass",
            passed=False,
            status="FAIL",
            message=(
                f"Zero or negative grad norm detected: short={short_grad_norm}, "
                f"long_trunc={long_trunc_grad_norm}"
            ),
        )

    ratio = long_trunc_grad_norm / short_grad_norm
    passed = ratio >= min_ratio
    msg = (
        f"Truncation gradient mass preserved: long_trunc/short = {ratio:.4f}x (>= {min_ratio:.2f}x)"
        if passed
        else (
            f"Truncation-damping stall bug: long_trunc_grad_norm ({long_trunc_grad_norm:.6f}) "
            f"is {ratio:.4f}x of short_grad_norm ({short_grad_norm:.6f}); require >= {min_ratio:.2f}x"
        )
    )
    return CheckResult(
        name="check_truncation_grad_mass",
        passed=passed,
        status="PASS" if passed else "FAIL",
        message=msg,
        metrics={
            "short_grad_norm": short_grad_norm,
            "long_trunc_grad_norm": long_trunc_grad_norm,
            "ratio": ratio,
            "min_ratio": min_ratio,
        },
    )


# ---------------------------------------------------------------------------
# 7. Merge Survival (proj_kept vs cos_delta) + BF16 Stochastic Rounding
# ---------------------------------------------------------------------------


def _to_float_list(vec: Any) -> list[float]:
    if hasattr(vec, "detach") and hasattr(vec, "cpu"):  # PyTorch tensor
        return [float(x) for x in vec.detach().float().reshape(-1).cpu().tolist()]
    if hasattr(vec, "ravel") and hasattr(vec, "tolist"):  # NumPy ndarray
        return [float(x) for x in vec.ravel().tolist()]
    return [float(x) for x in vec]


def bf16_rtn(values: Any) -> Any:
    """IEEE-754 round-to-nearest-even FP32 -> BF16 -> FP32 (pure Python, NumPy, or PyTorch)."""
    try:
        import torch  # type: ignore

        if isinstance(values, torch.Tensor):
            return values.float().to(torch.bfloat16).float()
    except ImportError:
        pass

    try:
        import numpy as np  # type: ignore

        if isinstance(values, np.ndarray):
            x = values.astype(np.float32, copy=False)
            u = x.view(np.uint32)
            lsb = (u >> np.uint32(16)) & np.uint32(1)
            bias = np.uint32(0x7FFF) + lsb
            rounded = np.where(np.isfinite(x), (u + bias) & np.uint32(0xFFFF0000), u)
            return rounded.view(np.float32)
    except ImportError:
        pass

    out: list[float] = []
    for v in values:
        fv = float(v)
        if not math.isfinite(fv):
            out.append(fv)
            continue
        u = struct.unpack("<I", struct.pack("<f", fv))[0]
        lsb = (u >> 16) & 1
        rounded = ((u + 0x7FFF + lsb) & 0xFFFF0000) & 0xFFFFFFFF
        out.append(struct.unpack("<f", struct.pack("<I", rounded))[0])
    return out


def bf16_stochastic_round_merge(w_base: Any, delta: Any, seed: int = 0) -> Any:
    """Unbiased FP32 -> BF16 stochastic-rounding merge (`(bits + noise) & ~0xFFFF`).

    Supports PyTorch tensors (returns `torch.bfloat16`), NumPy arrays (returns
    BF16-quantized `np.float32`), and pure-Python sequences (returns `list[float]`
    of exact BF16 values). Preserves NaN, +Inf, and -Inf payloads.
    """
    try:
        import torch  # type: ignore

        if isinstance(w_base, torch.Tensor) or isinstance(delta, torch.Tensor):
            w_t = w_base if isinstance(w_base, torch.Tensor) else torch.as_tensor(w_base)
            d_t = delta if isinstance(delta, torch.Tensor) else torch.as_tensor(delta, device=w_t.device)
            with torch.no_grad():
                x = w_t.float() + d_t.float()
                bits = x.view(torch.int32)
                gen = torch.Generator(device=x.device).manual_seed(seed)
                noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, device=x.device, generator=gen)
                finite = torch.isfinite(x)
                rounded_bits = torch.where(finite, (bits + noise) & ~0xFFFF, bits)
                return rounded_bits.view(torch.float32).to(torch.bfloat16)
    except ImportError:
        pass

    try:
        import numpy as np  # type: ignore

        if isinstance(w_base, np.ndarray) or isinstance(delta, np.ndarray):
            x = np.asarray(w_base, dtype=np.float32) + np.asarray(delta, dtype=np.float32)
            u = x.view(np.uint32)
            rng = np.random.default_rng(seed)
            noise = rng.integers(0, 1 << 16, size=u.shape, dtype=np.uint32)
            rounded = np.where(np.isfinite(x), (u + noise) & np.uint32(0xFFFF0000), u)
            return rounded.view(np.float32)
    except ImportError:
        pass

    w_list = list(w_base)
    d_list = list(delta)
    if len(w_list) != len(d_list):
        raise ValueError(f"Length mismatch: len(w_base)={len(w_list)} != len(delta)={len(d_list)}")
    rng_py = random.Random(seed)
    out: list[float] = []
    for wi, di in zip(w_list, d_list):
        x = float(wi) + float(di)
        if not math.isfinite(x):
            out.append(x)
            continue
        u = struct.unpack("<I", struct.pack("<f", x))[0]
        noise_i = rng_py.getrandbits(16)
        rounded_u = ((u + noise_i) & 0xFFFF0000) & 0xFFFFFFFF
        out.append(struct.unpack("<f", struct.pack("<I", rounded_u))[0])
    return out


MERGE_SURVIVAL_MODE_MIN_COS: dict[str, float] = {
    "hybrid_exact": 0.985,
    "stochastic_round": 0.05,
    "smooth_requant": 0.05,
}


def check_merge_survival(
    delta_orig: Any,
    delta_after: Any,
    min_proj_kept: float = 0.90,
    max_proj_kept: float = 1.10,
    min_cos_delta: float | None = None,
    merge_scale: float = 1.0,
    mode: str = "hybrid_exact",
) -> CheckResult:
    """Measure amplitude survival (`proj_kept`) and directional purity (`cos_delta`) separately.

    - `proj_kept = <delta_after, delta_orig> / ||delta_orig||^2`
    - `effective_proj_kept = proj_kept / merge_scale` (for WiSE-FT shrinkage `alpha = merge_scale < 1.0`)
    - `cos_delta = <delta_after, delta_orig> / (||delta_after|| * ||delta_orig||)`
    - `mode`: sets default `min_cos_delta` when `min_cos_delta is None`:
      `"hybrid_exact"` -> `0.985`, `"stochastic_round"` -> `0.05`, `"smooth_requant"` -> `0.05`.
    """
    if mode not in MERGE_SURVIVAL_MODE_MIN_COS:
        raise ValueError(
            f"Unknown check_merge_survival mode {mode!r}; "
            f"expected one of {', '.join(sorted(MERGE_SURVIVAL_MODE_MIN_COS))}"
        )
    eff_min_cos = MERGE_SURVIVAL_MODE_MIN_COS[mode] if min_cos_delta is None else float(min_cos_delta)
    if not math.isfinite(merge_scale) or merge_scale <= 0.0:
        return CheckResult(
            name="check_merge_survival",
            passed=False,
            status="FAIL",
            message=f"merge_scale must be finite and > 0, got {merge_scale!r}",
        )
    try:
        import numpy as np  # type: ignore

        if isinstance(delta_orig, np.ndarray) and isinstance(delta_after, np.ndarray):
            a = delta_orig.astype(np.float64).ravel()
            b = delta_after.astype(np.float64).ravel()
            if a.shape != b.shape or a.size == 0:
                return CheckResult(
                    name="check_merge_survival",
                    passed=False,
                    status="FAIL",
                    message=f"Shape mismatch or empty delta: {a.shape} vs {b.shape}",
                )
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                return CheckResult(
                    name="check_merge_survival",
                    passed=False,
                    status="FAIL",
                    message="Non-finite values in delta_orig or delta_after",
                )
            dot = float(np.dot(b, a))
            norm_a2 = float(np.dot(a, a))
            norm_b2 = float(np.dot(b, b))
        else:
            raise TypeError("fallback")
    except (ImportError, TypeError):
        a_list = _to_float_list(delta_orig)
        b_list = _to_float_list(delta_after)
        if len(a_list) != len(b_list) or not a_list:
            return CheckResult(
                name="check_merge_survival",
                passed=False,
                status="FAIL",
                message=f"Length mismatch or empty delta: {len(a_list)} vs {len(b_list)}",
            )
        if not (all(math.isfinite(x) for x in a_list) and all(math.isfinite(x) for x in b_list)):
            return CheckResult(
                name="check_merge_survival",
                passed=False,
                status="FAIL",
                message="Non-finite values in delta_orig or delta_after",
            )
        dot = sum(x * y for x, y in zip(b_list, a_list))
        norm_a2 = sum(x * x for x in a_list)
        norm_b2 = sum(y * y for y in b_list)

    if norm_a2 <= 0.0:
        return CheckResult(
            name="check_merge_survival",
            passed=False,
            status="FAIL",
            message="delta_orig has zero norm",
        )

    proj_kept = dot / norm_a2
    effective_proj_kept = proj_kept / merge_scale
    norm_a = math.sqrt(norm_a2)
    norm_b = math.sqrt(norm_b2)
    cos_delta = (dot / (norm_a * norm_b)) if norm_b > 0.0 else 0.0
    norm_ratio = norm_b / norm_a

    errors: list[str] = []
    if not (min_proj_kept <= effective_proj_kept <= max_proj_kept):
        scale_note = (
            f" (effective={effective_proj_kept:.4f} at merge_scale={merge_scale:.4g})"
            if merge_scale != 1.0
            else ""
        )
        errors.append(
            f"proj_kept={proj_kept:.4f}{scale_note} outside [{min_proj_kept:.2f}, {max_proj_kept:.2f}] "
            "(quantization washout or overshoot)"
        )
    if cos_delta < eff_min_cos:
        errors.append(f"cos_delta={cos_delta:.4f} < min_cos_delta={eff_min_cos:.3f} (mode={mode}, directional corruption)")

    passed = not errors
    msg = (
        f"Merge survival OK (mode={mode}): proj_kept={proj_kept:.4f}, effective_proj_kept={effective_proj_kept:.4f}, "
        f"cos_delta={cos_delta:.4f}, norm_ratio={norm_ratio:.4f}"
        if passed
        else "; ".join(errors)
    )
    return CheckResult(
        name="check_merge_survival",
        passed=passed,
        status="PASS" if passed else "FAIL",
        message=msg,
        metrics={
            "mode": mode,
            "min_cos_delta": eff_min_cos,
            "proj_kept": proj_kept,
            "effective_proj_kept": effective_proj_kept,
            "merge_scale": merge_scale,
            "cos_delta": cos_delta,
            "norm_ratio": norm_ratio,
        },
    )


def _log_softmax_row(row: Sequence[float]) -> list[float]:
    m = max(row)
    lse = m + math.log(sum(math.exp(x - m) for x in row))
    return [x - lse for x in row]


def _extract_nested_logprobs(obj: Any) -> tuple[int, Any]:
    """Return `(ndim, python_list)` for 1D or 2D sequences, NumPy arrays, or PyTorch tensors."""
    raw = obj
    if hasattr(raw, "detach") and hasattr(raw, "cpu"):
        raw = raw.detach().float().cpu().tolist()
    elif hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)):
        raise ValueError("logprobs must be a 1D or 2D sequence/array")
    if not raw:
        return 1, []
    if isinstance(raw[0], (list, tuple)):
        return 2, [[float(v) for v in row] for row in raw]
    return 1, [float(v) for v in raw]


def _parse_mask_weight(val: Any, idx: int, fn_name: str) -> tuple[float | None, CheckResult | None]:
    """Validate a mask entry strictly, failing closed on bool, NaN, Inf, or non-numeric values."""
    if isinstance(val, bool):
        return None, CheckResult(
            name=fn_name,
            passed=False,
            status="FAIL",
            message=f"Invalid bool mask entry at index {idx}: {val!r}",
        )
    try:
        mv = float(val)
    except (TypeError, ValueError):
        return None, CheckResult(
            name=fn_name,
            passed=False,
            status="FAIL",
            message=f"Non-numeric mask entry at index {idx}: {val!r}",
        )
    if not math.isfinite(mv):
        return None, CheckResult(
            name=fn_name,
            passed=False,
            status="FAIL",
            message=f"Non-finite mask entry at index {idx}: {val!r}",
        )
    return mv, None


def check_kl_divergence(
    base_logprobs: Any,
    merged_logprobs: Any,
    max_kl: float = 1e-3,
    *,
    mask: Sequence[float] | None = None,
    distribution: bool | None = None,
) -> CheckResult:
    """Pure-stdlib / NumPy KL divergence gate (`D_KL(base || merged) <= max_kl`).

    Supports two input shapes:
    - **2D `(T, V)`** (or 1D with `distribution=True`): exact forward categorical KL
      averaged over positions `t`, with log-softmax normalization per row:
      `KL_t = sum_v exp(log_p_{t,v}) * (log_p_{t,v} - log_q_{t,v}) >= 0`.
    - **1D `(T,)`** (default `distribution=False/None`): Schulman's unbiased non-negative
      `k3` estimator over sampled-token logprobs from the base distribution:
      `KL = mean_t(exp(log_q_t - log_p_t) - 1 - (log_q_t - log_p_t)) >= 0`.
    """
    if not math.isfinite(max_kl) or max_kl < 0.0:
        return CheckResult(
            name="check_kl_divergence",
            passed=False,
            status="FAIL",
            message=f"max_kl must be finite and >= 0, got {max_kl!r}",
        )

    try:
        nd_b, b_data = _extract_nested_logprobs(base_logprobs)
        nd_m, m_data = _extract_nested_logprobs(merged_logprobs)
    except (TypeError, ValueError) as exc:
        return CheckResult(
            name="check_kl_divergence",
            passed=False,
            status="FAIL",
            message=f"Invalid logprob input: {exc}",
        )

    if nd_b != nd_m:
        return CheckResult(
            name="check_kl_divergence",
            passed=False,
            status="FAIL",
            message=f"Logprob dimensionality mismatch: base is {nd_b}D vs merged is {nd_m}D",
        )

    if nd_b == 2 or distribution is True:
        rows_b = [b_data] if nd_b == 1 else b_data
        rows_m = [m_data] if nd_m == 1 else m_data
        if len(rows_b) != len(rows_m) or not rows_b:
            return CheckResult(
                name="check_kl_divergence",
                passed=False,
                status="FAIL",
                message=f"Distribution count mismatch or empty: {len(rows_b)} vs {len(rows_m)}",
            )
        if mask is not None and len(mask) != len(rows_b):
            return CheckResult(
                name="check_kl_divergence",
                passed=False,
                status="FAIL",
                message=f"Mask length mismatch: {len(mask)} vs {len(rows_b)}",
            )
        pos_kls: list[float] = []
        for idx, (rb, rm) in enumerate(zip(rows_b, rows_m)):
            if mask is not None:
                mv, merr = _parse_mask_weight(mask[idx], idx, "check_kl_divergence")
                if merr is not None:
                    return merr
                assert mv is not None
                if mv <= 0.0:
                    continue
            if len(rb) != len(rm) or not rb:
                return CheckResult(
                    name="check_kl_divergence",
                    passed=False,
                    status="FAIL",
                    message=f"Row {idx} vocab length mismatch or empty: {len(rb)} vs {len(rm)}",
                )
            if not (all(math.isfinite(x) for x in rb) and all(math.isfinite(y) for y in rm)):
                return CheckResult(
                    name="check_kl_divergence",
                    passed=False,
                    status="FAIL",
                    message=f"Non-finite logprobs at position {idx}",
                )
            lp = _log_softmax_row(rb)
            lq = _log_softmax_row(rm)
            kl_i = max(0.0, sum(math.exp(p) * (p - q) for p, q in zip(lp, lq)))
            pos_kls.append(kl_i)
        if not pos_kls:
            return CheckResult(
                name="check_kl_divergence",
                passed=False,
                status="FAIL",
                message="No active positions after applying mask",
            )
        mean_kl = sum(pos_kls) / len(pos_kls)
        max_pos_kl = max(pos_kls)
        mode_used = "exact_categorical"
        n_pos = len(pos_kls)
    else:
        if len(b_data) != len(m_data) or not b_data:
            return CheckResult(
                name="check_kl_divergence",
                passed=False,
                status="FAIL",
                message=f"Logprob length mismatch or empty: {len(b_data)} vs {len(m_data)}",
            )
        if mask is not None and len(mask) != len(b_data):
            return CheckResult(
                name="check_kl_divergence",
                passed=False,
                status="FAIL",
                message=f"Mask length mismatch: {len(mask)} vs {len(b_data)}",
            )
        pos_kls = []
        for idx, (bp, mp) in enumerate(zip(b_data, m_data)):
            if mask is not None:
                mv, merr = _parse_mask_weight(mask[idx], idx, "check_kl_divergence")
                if merr is not None:
                    return merr
                assert mv is not None
                if mv <= 0.0:
                    continue
            if not (math.isfinite(bp) and math.isfinite(mp)):
                return CheckResult(
                    name="check_kl_divergence",
                    passed=False,
                    status="FAIL",
                    message=f"Non-finite logprob at index {idx}: base={bp}, merged={mp}",
                )
            delta = mp - bp
            # Clamp extreme exponent overflow safely to +inf (fail-closed)
            if delta > 700.0:
                kl_i = float("inf")
            else:
                kl_i = max(0.0, math.expm1(delta) - delta)
            pos_kls.append(kl_i)
        if not pos_kls:
            return CheckResult(
                name="check_kl_divergence",
                passed=False,
                status="FAIL",
                message="No active tokens after applying mask",
            )
        mean_kl = sum(pos_kls) / len(pos_kls)
        max_pos_kl = max(pos_kls)
        mode_used = "schulman_k3"
        n_pos = len(pos_kls)

    if not math.isfinite(mean_kl):
        return CheckResult(
            name="check_kl_divergence",
            passed=False,
            status="FAIL",
            message=f"KL divergence overflowed to non-finite value ({mean_kl})",
            metrics={"kl_divergence": mean_kl, "max_kl": max_kl, "mode": mode_used, "n_positions": n_pos},
        )

    passed = mean_kl <= max_kl
    msg = (
        f"KL divergence OK ({mode_used}): mean_kl={mean_kl:.6g} <= max_kl={max_kl:.6g} "
        f"(max_pos_kl={max_pos_kl:.6g} over {n_pos} positions)"
        if passed
        else (
            f"KL divergence breach ({mode_used}): mean_kl={mean_kl:.6g} > max_kl={max_kl:.6g} "
            f"(max_pos_kl={max_pos_kl:.6g} over {n_pos} positions)"
        )
    )
    return CheckResult(
        name="check_kl_divergence",
        passed=passed,
        status="PASS" if passed else "FAIL",
        message=msg,
        metrics={
            "kl_divergence": mean_kl,
            "max_pos_kl": max_pos_kl,
            "max_kl": max_kl,
            "mode": mode_used,
            "n_positions": n_pos,
        },
    )


# ---------------------------------------------------------------------------
# 8. Train-Infer Completion-Only Logprob Gap (lp_gap)
# ---------------------------------------------------------------------------


def check_lp_gap(
    sampler_logps: Sequence[float],
    trainer_logps: Sequence[float],
    warn_thresh: float = 0.01,
    abort_thresh: float = 0.05,
    mask: Sequence[float] | None = None,
) -> CheckResult:
    """Check completion-only `max(|delta|)` and `mean(|delta|)` between sampler & trainer logps."""
    if len(sampler_logps) != len(trainer_logps) or not sampler_logps:
        return CheckResult(
            name="check_lp_gap",
            passed=False,
            status="FAIL",
            message=f"Logprob length mismatch or empty: {len(sampler_logps)} vs {len(trainer_logps)}",
        )
    if mask is not None and len(mask) != len(sampler_logps):
        return CheckResult(
            name="check_lp_gap",
            passed=False,
            status="FAIL",
            message=f"Mask length mismatch: {len(mask)} vs {len(sampler_logps)}",
        )

    diffs: list[tuple[int, float]] = []
    for idx, (s_lp, t_lp) in enumerate(zip(sampler_logps, trainer_logps)):
        if mask is not None:
            mv, merr = _parse_mask_weight(mask[idx], idx, "check_lp_gap")
            if merr is not None:
                return merr
            assert mv is not None
            if mv <= 0.0:
                continue
        fs, ft = float(s_lp), float(t_lp)
        if not (math.isfinite(fs) and math.isfinite(ft)):
            return CheckResult(
                name="check_lp_gap",
                passed=False,
                status="FAIL",
                message=f"Non-finite logprob at completion index {idx}: sampler={s_lp}, trainer={t_lp}",
                metrics={"worst_idx": idx},
            )
        diffs.append((idx, abs(fs - ft)))

    if not diffs:
        return CheckResult(
            name="check_lp_gap",
            passed=False,
            status="FAIL",
            message="No active completion tokens after applying mask",
        )

    worst_idx, max_gap = max(diffs, key=lambda pair: pair[1])
    mean_gap = sum(d for _, d in diffs) / len(diffs)

    if max_gap > abort_thresh:
        status = "FAIL"
        passed = False
        msg = (
            f"ABORT lp_gap: max(|delta|)={max_gap:.5f} > abort_thresh={abort_thresh:.4f} "
            f"at index {worst_idx} (mean={mean_gap:.5f})"
        )
    elif mean_gap > warn_thresh:
        status = "WARN"
        passed = True
        msg = (
            f"WARN lp_gap: mean(|delta|)={mean_gap:.5f} > warn_thresh={warn_thresh:.4f} "
            f"(max={max_gap:.5f} at index {worst_idx})"
        )
    else:
        status = "PASS"
        passed = True
        msg = f"lp_gap clean: max(|delta|)={max_gap:.5f}, mean(|delta|)={mean_gap:.5f} over {len(diffs)} tokens"

    return CheckResult(
        name="check_lp_gap",
        passed=passed,
        status=status,
        message=msg,
        metrics={
            "max_abs_delta": max_gap,
            "mean_abs_delta": mean_gap,
            "n_tokens": len(diffs),
            "worst_idx": worst_idx,
            "warn_thresh": warn_thresh,
            "abort_thresh": abort_thresh,
        },
    )


# ---------------------------------------------------------------------------
# 8b. Lightweight Stdlib JSON Schema Validator for step_trace.schema.json
# ---------------------------------------------------------------------------

DEFAULT_STEP_TRACE_SCHEMA_PATH = _SCRIPTS_DIR / "schemas" / "step_trace.schema.json"
DEFAULT_KILL_RULES_SCHEMA_PATH = _SCRIPTS_DIR / "schemas" / "kill_rules.schema.json"
DEFAULT_EVAL_REPORT_SCHEMA_PATH = _SCRIPTS_DIR / "schemas" / "eval_report.schema.json"


def _validate_json_node(
    instance: Any,
    schema: Mapping[str, Any],
    root_schema: Mapping[str, Any],
    path: str = "$",
) -> list[str]:
    """Recursive stdlib JSON Schema validator covering type, required, properties, items, bounds, enum, pattern."""
    if "$ref" in schema:
        schema = _resolve_schema_ref(root_schema, str(schema["$ref"]))
    errs: list[str] = []

    t_spec = schema.get("type")
    if t_spec is not None:
        allowed_types = [t_spec] if isinstance(t_spec, str) else list(t_spec)
        if not any(_matches_json_type(instance, t) for t in allowed_types):
            return [f"{path}: value {instance!r} does not match type(s) {allowed_types}"]

    if "enum" in schema and instance is not None:
        if instance not in schema["enum"]:
            errs.append(f"{path}: value {instance!r} not in enum {schema['enum']}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            errs.append(f"{path}: string len {len(instance)} < minLength {schema['minLength']}")
        if "pattern" in schema and re.search(str(schema["pattern"]), instance) is None:
            errs.append(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool) and math.isfinite(float(instance)):
        if "minimum" in schema and float(instance) < float(schema["minimum"]):
            errs.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and float(instance) > float(schema["maximum"]):
            errs.append(f"{path}: {instance} > maximum {schema['maximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            errs.append(f"{path}: array len {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            errs.append(f"{path}: array len {len(instance)} > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for i, elem in enumerate(instance):
                errs.extend(_validate_json_node(elem, item_schema, root_schema, f"{path}[{i}]"))

    if isinstance(instance, Mapping):
        for req_key in schema.get("required") or ():
            if req_key not in instance:
                errs.append(f"{path}: missing required key {req_key!r}")
        not_clause = schema.get("not")
        if isinstance(not_clause, Mapping):
            not_req = not_clause.get("required") or ()
            if not_req and all(k in instance for k in not_req):
                errs.append(f"{path}: forbidden key combination present: {list(not_req)}")
        props = schema.get("properties") or {}
        if isinstance(props, Mapping):
            for key, prop_schema in props.items():
                if key in instance and isinstance(prop_schema, Mapping):
                    errs.extend(_validate_json_node(instance[key], prop_schema, root_schema, f"{path}.{key}"))
    return errs


def validate_kill_rules_schema(
    rules: Any,
    *,
    schema: Mapping[str, Any] | None = None,
    schema_path: str | Path = DEFAULT_KILL_RULES_SCHEMA_PATH,
) -> tuple[bool, list[str]]:
    """Validate parsed `reference/kill_rules.yaml` records against `scripts/schemas/kill_rules.schema.json`."""
    loaded_schema = (
        dict(schema)
        if schema is not None
        else json.loads(Path(schema_path).read_text(encoding="utf-8"))
    )
    errs = _validate_json_node(rules, loaded_schema, loaded_schema, path="kill_rules")
    return len(errs) == 0, errs


def validate_eval_report_schema(
    report: Any,
    *,
    schema: Mapping[str, Any] | None = None,
    schema_path: str | Path = DEFAULT_EVAL_REPORT_SCHEMA_PATH,
) -> tuple[bool, list[str]]:
    """Validate an evaluation report dict against `scripts/schemas/eval_report.schema.json`."""
    loaded_schema = (
        dict(schema)
        if schema is not None
        else json.loads(Path(schema_path).read_text(encoding="utf-8"))
    )
    errs = _validate_json_node(report, loaded_schema, loaded_schema, path="eval_report")
    return len(errs) == 0, errs


def check_eval_report_schema(
    report: Mapping[str, Any],
    *,
    schema_path: str | Path = DEFAULT_EVAL_REPORT_SCHEMA_PATH,
) -> CheckResult:
    """Return CheckResult validating an eval report against `eval_report.schema.json`."""
    ok, errs = validate_eval_report_schema(report, schema_path=schema_path)
    return CheckResult(
        name="check_eval_report_schema",
        passed=ok,
        status="PASS" if ok else "FAIL",
        message=(
            "Validated eval report against eval_report.schema.json"
            if ok
            else f"{len(errs)} eval_report schema error(s): {errs[:3]}"
        ),
        metrics={"error_count": len(errs)},
    )


def _resolve_schema_ref(root_schema: Mapping[str, Any], ref: str) -> Mapping[str, Any]:
    if not ref.startswith("#/"):
        raise ValueError(f"Unsupported external JSON schema $ref: {ref!r}")
    node: Any = root_schema
    for part in ref[2:].split("/"):
        if not isinstance(node, Mapping) or part not in node:
            raise ValueError(f"Unresolvable JSON schema $ref: {ref!r}")
        node = node[part]
    if not isinstance(node, Mapping):
        raise ValueError(f"Schema target for {ref!r} is not an object")
    return node


def _matches_json_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, Mapping)
    return False


def _validate_object_branch(
    record: Any,
    branch_schema: Mapping[str, Any],
    root_schema: Mapping[str, Any],
) -> list[str]:
    if "$ref" in branch_schema:
        branch_schema = _resolve_schema_ref(root_schema, str(branch_schema["$ref"]))
    errs: list[str] = []
    if branch_schema.get("type") == "object" and not isinstance(record, Mapping):
        return [f"expected object, got {type(record).__name__}"]
    if not isinstance(record, Mapping):
        return errs

    for req_key in branch_schema.get("required") or ():
        if req_key not in record:
            errs.append(f"missing required key {req_key!r}")

    not_clause = branch_schema.get("not")
    if isinstance(not_clause, Mapping):
        not_req = not_clause.get("required") or ()
        if not_req and all(k in record for k in not_req):
            errs.append(f"forbidden key combination present: {list(not_req)}")

    props = branch_schema.get("properties") or {}
    if isinstance(props, Mapping):
        for key, prop_schema in props.items():
            if key not in record or not isinstance(prop_schema, Mapping):
                continue
            val = record[key]
            t_spec = prop_schema.get("type")
            if t_spec is not None:
                allowed_types = [t_spec] if isinstance(t_spec, str) else list(t_spec)
                if not any(_matches_json_type(val, t) for t in allowed_types):
                    errs.append(f"field {key!r}={val!r} does not match types {allowed_types}")
                    continue
            if "enum" in prop_schema and val is not None:
                if val not in prop_schema["enum"]:
                    errs.append(f"field {key!r}={val!r} not in enum {prop_schema['enum']}")
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                if "minimum" in prop_schema and float(val) < float(prop_schema["minimum"]):
                    errs.append(f"field {key!r}={val} < minimum {prop_schema['minimum']}")
                if "maximum" in prop_schema and float(val) > float(prop_schema["maximum"]):
                    errs.append(f"field {key!r}={val} > maximum {prop_schema['maximum']}")
    return errs


def validate_step_trace_record(
    record: Any,
    *,
    expected_kind: str | None = None,
    schema: Mapping[str, Any] | None = None,
    schema_path: str | Path = DEFAULT_STEP_TRACE_SCHEMA_PATH,
) -> tuple[bool, str | None, list[str]]:
    """Validate one JSON record against `scripts/schemas/step_trace.schema.json` using stdlib only.

    Enforces top-level `oneOf` disjointness (must match exactly 1 branch), required keys,
    `not` clauses, field types, enums, and numeric bounds.
    Returns `(is_valid, matched_branch_name, errors)`.
    """
    loaded_schema = (
        dict(schema)
        if schema is not None
        else json.loads(Path(schema_path).read_text(encoding="utf-8"))
    )
    branches = loaded_schema.get("oneOf") or []
    matched: list[str] = []
    branch_errors: dict[str, list[str]] = {}
    for idx, br in enumerate(branches):
        ref = str(br.get("$ref", f"branch_{idx}"))
        bname = ref.rsplit("/", 1)[-1]
        errs = _validate_object_branch(record, br, loaded_schema)
        if not errs:
            matched.append(bname)
        else:
            branch_errors[bname] = errs

    if len(matched) == 1:
        kind = matched[0]
        if expected_kind is not None and kind != expected_kind:
            return False, kind, [f"matched {kind!r}, expected {expected_kind!r}"]
        return True, kind, []
    if len(matched) > 1:
        return False, None, [f"oneOf violation: record matched multiple branches {matched}"]
    if expected_kind is not None and expected_kind in branch_errors:
        return False, None, branch_errors[expected_kind]
    summary = [f"{b}: {'; '.join(es)}" for b, es in branch_errors.items()]
    return False, None, summary


def check_step_trace_schema(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_kind: str | None = None,
    schema_path: str | Path = DEFAULT_STEP_TRACE_SCHEMA_PATH,
) -> CheckResult:
    """Validate a sequence of metrics or rollout trace records against `step_trace.schema.json`."""
    if not records:
        return CheckResult(
            name="check_step_trace_schema",
            passed=False,
            status="FAIL",
            message="No records provided for step_trace schema validation",
        )
    loaded_schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    failures: list[str] = []
    kinds_seen: dict[str, int] = {}
    for idx, rec in enumerate(records):
        ok, kind, errs = validate_step_trace_record(
            rec, expected_kind=expected_kind, schema=loaded_schema
        )
        if ok and kind is not None:
            kinds_seen[kind] = kinds_seen.get(kind, 0) + 1
        else:
            failures.append(f"row[{idx}]: {'; '.join(errs)}")
    passed = not failures
    return CheckResult(
        name="check_step_trace_schema",
        passed=passed,
        status="PASS" if passed else "FAIL",
        message=(
            f"Validated {len(records)} record(s) against step_trace.schema.json ({kinds_seen})"
            if passed
            else f"{len(failures)} schema error(s): {failures[:3]}"
        ),
        metrics={"records_checked": len(records), "kinds_seen": kinds_seen, "error_count": len(failures)},
    )


# ---------------------------------------------------------------------------
# 9. Integrated G1-G9 Runtime Bug Guards + Pluggable Custom Guard Hook
# ---------------------------------------------------------------------------

GuardFn = Callable[[Path], CheckResult | Sequence[CheckResult]]
_CUSTOM_GUARD_REGISTRY: dict[str, GuardFn] = {}

_TRACE_GUARD_SPECS: tuple[tuple[str, str, str], ...] = (
    ("G1", "guard_masks.json", "check_batch_masks"),
    ("G2", "guard_advantages.json", "check_advantage_and_replay"),
    ("G4", "guard_rollouts.json", "check_rollout_diversity"),
    ("G5", "guard_kill_gate.json", "check_kill_gate_and_resume"),
    ("G6", "guard_eval_harness.json", "check_eval_harness"),
    ("G7", "guard_remote_env.json", "check_remote_bundle_and_env"),
    ("G8", "guard_merge_retention.json", "check_merge_retention"),
)
_TRACE_JSON_GUARD_MAP: tuple[tuple[str, str], ...] = tuple(
    (fname, gname) for _, fname, gname in _TRACE_GUARD_SPECS
)
DEFAULT_REQUIRED_TRACE_GUARDS: tuple[str, ...] = ("G1", "G2", "G4", "G5", "G6", "G7")
VALID_TRACE_GUARD_IDS: frozenset[str] = frozenset(gid for gid, _, _ in _TRACE_GUARD_SPECS)


def _parse_required_guards(spec: str | Sequence[str] | None) -> list[str]:
    """Parse and validate comma-separated or sequence required on-disk trace guard IDs."""
    if spec is None:
        return list(DEFAULT_REQUIRED_TRACE_GUARDS)
    if isinstance(spec, str):
        raw_items = [tok.strip().upper() for tok in spec.split(",") if tok.strip()]
    else:
        raw_items = [str(tok).strip().upper() for tok in spec if str(tok).strip()]
    invalid = [gid for gid in raw_items if gid not in VALID_TRACE_GUARD_IDS]
    if invalid:
        raise ValueError(
            f"Unknown or non-trace guard ID(s) in --required-guards: {invalid}; "
            f"allowed on-disk trace guards are {sorted(VALID_TRACE_GUARD_IDS)} "
            "(G3 is in-process, G9 is visual)"
        )
    # Deduplicate while preserving order
    seen: set[str] = set()
    ordered: list[str] = []
    for gid in raw_items:
        if gid not in seen:
            seen.add(gid)
            ordered.append(gid)
    return ordered


def run_runtime_guard_check(
    guard_name: str,
    *,
    session: GuardSession | None = None,
    **kwargs: Any,
) -> CheckResult:
    """Invoke a named G1-G9 runtime guard and wrap its pass/fail outcome as `CheckResult`."""
    if guard_name not in GUARD_REGISTRY:
        return CheckResult(
            name=guard_name,
            passed=False,
            status="FAIL",
            message=f"Unknown runtime guard {guard_name!r}; expected one of {sorted(GUARD_REGISTRY)}",
        )
    fn = GUARD_REGISTRY[guard_name]
    call_kwargs = dict(kwargs)
    if session is not None and "session" not in call_kwargs:
        call_kwargs["session"] = session
    try:
        details = fn(**call_kwargs)
    except RLGuardError as exc:
        return CheckResult(
            name=guard_name,
            passed=False,
            status="FAIL",
            message=str(exc),
        )
    except (TypeError, ValueError, KeyError, OSError, tarfile.TarError) as exc:
        msg = f"Invalid guard payload ({type(exc).__name__}): {exc}"
        if session is not None:
            session.record("GUARD", guard_name, passed=False, error=msg)
        return CheckResult(
            name=guard_name,
            passed=False,
            status="FAIL",
            message=msg,
        )
    return CheckResult(
        name=guard_name,
        passed=True,
        status="PASS",
        message=f"Runtime guard {guard_name} passed",
        metrics=details if isinstance(details, dict) else {},
    )


def run_trace_runtime_guards(
    trace_dir: str | Path,
    *,
    session: GuardSession | None = None,
    required_guards: str | Sequence[str] | None = None,
    allow_partial_guards: bool = False,
    allow_bundle_import: bool = False,
) -> list[CheckResult]:
    """Run G1-G8 on-disk runtime guards on `guard_*.json` trace payloads (fail-closed on missing required guards).

    Trust boundary: `trace_dir` must be a trusted local directory. Dynamic Python module import
    via `guard_remote_env.json`'s `bundle_entrypoint` is blocked unless `allow_bundle_import=True`.
    """
    tpath = Path(trace_dir)
    req_set = set() if allow_partial_guards else set(_parse_required_guards(required_guards))
    results: list[CheckResult] = []
    for gid, filename, guard_name in _TRACE_GUARD_SPECS:
        fpath = tpath / filename
        if not fpath.is_file():
            if gid in req_set:
                msg = f"missing required guard payload ({gid}): {filename}"
                if session is not None:
                    session.record(gid, guard_name, passed=False, error=msg)
                results.append(
                    CheckResult(
                        name=guard_name,
                        passed=False,
                        status="FAIL",
                        message=msg,
                        metrics={"guard_id": gid, "expected_file": filename},
                    )
                )
            continue
        try:
            payload = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception as exc:
            msg = f"Failed to parse {filename}: {exc}"
            if session is not None:
                session.record("TRACE", guard_name, passed=False, error=msg)
            results.append(
                CheckResult(
                    name=guard_name,
                    passed=False,
                    status="FAIL",
                    message=msg,
                )
            )
            continue
        if not isinstance(payload, Mapping):
            msg = f"{filename} must contain a JSON object of guard kwargs"
            if session is not None:
                session.record("TRACE", guard_name, passed=False, error=msg)
            results.append(
                CheckResult(
                    name=guard_name,
                    passed=False,
                    status="FAIL",
                    message=msg,
                )
            )
            continue
        if (
            gid == "G7"
            and payload.get("bundle_entrypoint") is not None
            and payload.get("run_isolated_import_check", True)
            and not allow_bundle_import
        ):
            msg = (
                "guard_remote_env.json requests dynamic bundle_entrypoint import; "
                "pass --allow-bundle-import only for trusted local trace directories"
            )
            if session is not None:
                session.record(gid, guard_name, passed=False, error=msg)
            results.append(
                CheckResult(
                    name=guard_name,
                    passed=False,
                    status="FAIL",
                    message=msg,
                )
            )
            continue
        results.append(run_runtime_guard_check(guard_name, session=session, **dict(payload)))
    return results


def register_guard(name: str, fn: GuardFn) -> None:
    """Register a custom static or runtime guard for `run_custom_guards(trace_dir)`."""
    _CUSTOM_GUARD_REGISTRY[name] = fn


def unregister_guard(name: str) -> None:
    """Remove a registered custom guard (useful in unit tests)."""
    _CUSTOM_GUARD_REGISTRY.pop(name, None)


def list_registered_guards() -> list[str]:
    """Return sorted names of currently registered custom guards."""
    return sorted(_CUSTOM_GUARD_REGISTRY)


def _discover_local_custom_guards(module_path: Path) -> dict[str, GuardFn]:
    """Optionally load `GUARDS` dict from a sibling `custom_guards.py` plugin if present."""
    if not module_path.is_file():
        return {}
    spec = importlib.util.spec_from_file_location("rlc_custom_guards", module_path)
    if spec is None or spec.loader is None:
        return {}
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    discovered = getattr(mod, "GUARDS", {})
    if isinstance(discovered, dict):
        return {str(k): v for k, v in discovered.items() if callable(v)}
    return {}


def run_custom_guards(
    trace_dir: str | Path,
    guards: Sequence[GuardFn] | dict[str, GuardFn] | None = None,
    discover_plugin: bool = True,
    include_runtime_trace_guards: bool = True,
    session: GuardSession | None = None,
    required_guards: str | Sequence[str] | None = None,
    allow_partial_guards: bool = False,
    allow_bundle_import: bool = False,
) -> list[CheckResult]:
    """Execute integrated G1-G8 trace guards plus registered/plugin guards against `trace_dir`."""
    tpath = Path(trace_dir)
    if not tpath.exists():
        return [
            CheckResult(
                name="custom_guards",
                passed=False,
                status="FAIL",
                message=f"trace_dir does not exist: {tpath}",
            )
        ]

    results: list[CheckResult] = []
    if include_runtime_trace_guards:
        results.extend(
            run_trace_runtime_guards(
                tpath,
                session=session,
                required_guards=required_guards,
                allow_partial_guards=allow_partial_guards,
                allow_bundle_import=allow_bundle_import,
            )
        )

    active: dict[str, GuardFn] = {}
    if discover_plugin:
        active.update(_discover_local_custom_guards(Path(__file__).resolve().parent / "custom_guards.py"))
    active.update(_CUSTOM_GUARD_REGISTRY)
    if isinstance(guards, dict):
        active.update(guards)
    elif guards is not None:
        for idx, fn in enumerate(guards):
            active[getattr(fn, "__name__", f"guard_{idx}")] = fn

    for gname, fn in active.items():
        try:
            res = fn(tpath)
            if isinstance(res, CheckResult):
                results.append(res)
                if session is not None:
                    session.record("CUSTOM", res.name, passed=res.passed, details=res.metrics, error=None if res.passed else res.message)
            else:
                for item in res:
                    results.append(item)
                    if session is not None:
                        session.record("CUSTOM", item.name, passed=item.passed, details=item.metrics, error=None if item.passed else item.message)
        except Exception as exc:  # pragma: no cover - defensive guard wrapper
            msg = f"Guard raised exception: {exc}"
            if session is not None:
                session.record("CUSTOM", gname, passed=False, error=msg)
            results.append(
                CheckResult(
                    name=gname,
                    passed=False,
                    status="FAIL",
                    message=msg,
                )
            )
    return results


# ---------------------------------------------------------------------------
# 10. Planted-Error Self-Test Suite (Proves Every Check Catches Real Bugs)
# ---------------------------------------------------------------------------


def run_self_test(verbose: bool = True) -> tuple[bool, list[dict[str, Any]]]:
    """Run every invariant on BOTH passing inputs AND planted bugs.

    Returns `(all_ok, records)`. Fails if ANY passing input fails OR ANY planted
    bug produces a false green!
    """
    records: list[dict[str, Any]] = []

    def _record(case: str, expect_pass: bool, res: CheckResult) -> None:
        ok = (res.passed is True) if expect_pass else (res.passed is False)
        records.append(
            {
                "case": case,
                "expect_pass": expect_pass,
                "actual_pass": res.passed,
                "ok": ok,
                "status": res.status,
                "message": res.message,
            }
        )

    # 1. Grad accum length invariance
    mbs = [(2.0, 10), (0.5, 500)]
    exact_ga = (2.0 * 10 + 0.5 * 500) / 510.0
    naive_ga = (2.0 + 0.5) / 2.0  # planted 10-50x short-row bug
    _record("GA_valid_token_mean", True, check_grad_accum_length_invariance(mbs, reported_loss=exact_ga))
    _record("GA_planted_microbatch_mean_bug", False, check_grad_accum_length_invariance(mbs, reported_loss=naive_ga))
    _record("GA_missing_reported_loss_fails_closed", False, check_grad_accum_length_invariance(mbs))

    # 2. Replay token mass
    task_toks = [[1.0] * 400 for _ in range(8)]
    replay_good = [[1.0] * 400 for _ in range(2)]  # 20% rows AND 20% token mass
    replay_diluted = [[1.0] * 49 for _ in range(2)]  # 20% rows but ~2.97% token mass
    _record("replay_valid_token_mass", True, check_replay_token_mass(task_toks, replay_good, target_share=0.20, tol=0.05))
    _record("replay_planted_2.97pct_dilution_bug", False, check_replay_token_mass(task_toks, replay_diluted, target_share=0.20, tol=0.05))

    # 3. Prompt-anchored shifted DPO mask + build_span_dpo_weights
    full_ids = [10, 99, 12, 200, 201, 30, 40, 41, 31, 98, 99]
    prompt_len = 3
    eos_ids = {98, 99}
    zero_spans = [(3, 5)]
    good_mask = build_span_dpo_weights(
        full_ids=full_ids,
        prompt_len=prompt_len,
        tell_spans=[(6, 8)],
        eos_ids=eos_ids,
        zero_spans=zero_spans,
    )
    targets = full_ids[1:]
    _record(
        "dpo_mask_valid",
        True,
        check_dpo_prompt_anchored_mask(prompt_len, len(full_ids), good_mask, targets, eos_ids=eos_ids, zero_spans=zero_spans),
    )
    # Plant prompt leak
    prompt_leak = list(good_mask)
    prompt_leak[0] = 1.0
    _record(
        "dpo_mask_planted_prompt_leak",
        False,
        check_dpo_prompt_anchored_mask(prompt_len, len(full_ids), prompt_leak, targets, eos_ids=eos_ids, zero_spans=zero_spans),
    )
    # Plant off-by-one trailing EOS leak
    eos_leak = list(good_mask)
    eos_leak[-1] = 1.0
    _record(
        "dpo_mask_planted_eos_off_by_one",
        False,
        check_dpo_prompt_anchored_mask(prompt_len, len(full_ids), eos_leak, targets, eos_ids=eos_ids, zero_spans=zero_spans),
    )
    # Plant asymmetric pair EOS
    _record(
        "dpo_pair_eos_planted_asymmetry",
        False,
        check_dpo_pair_eos_symmetry(good_mask, targets, eos_leak, targets, eos_ids),
    )

    # 4. GRPO exhaustive 3^G advantage signs
    _record(
        "grpo_valid_clamped_safe_slop",
        True,
        check_grpo_advantage_signs(group_size=8, r_clean=1.0, r_slop=0.10, r_fail=0.0, clamp_zero_clean=True),
    )
    _record(
        "grpo_planted_r_slop_above_1_over_G_minus_1",
        False,
        check_grpo_advantage_signs(group_size=8, r_clean=1.0, r_slop=0.25, r_fail=0.0, clamp_zero_clean=True),
    )
    _record(
        "grpo_planted_unclamped_zero_clean_slop",
        False,
        check_grpo_advantage_signs(group_size=8, r_clean=1.0, r_slop=0.10, r_fail=0.0, clamp_zero_clean=False),
    )

    # 5. Compile stub EV bound
    _record("stub_ev_valid", True, check_compile_stub_ev(c_partial=0.10, p_genuine=0.20, q_compile_only=0.20))
    _record("stub_ev_planted_stub_hack_bug", False, check_compile_stub_ev(c_partial=0.30, p_genuine=0.20, q_compile_only=0.20))

    # 6. Truncation grad mass
    _record("trunc_grad_valid", True, check_truncation_grad_mass(short_grad_norm=1.0, long_trunc_grad_norm=1.2))
    _record("trunc_grad_planted_0.25x_damping_bug", False, check_truncation_grad_mass(short_grad_norm=1.0, long_trunc_grad_norm=0.25))

    # 7. Merge survival + BF16 SR vs RTN (pure Python + fast vector)
    rng = random.Random(42)
    n_elem = 20_000
    w_raw = [rng.gauss(0.0, 0.05) for _ in range(n_elem)]
    w_bf16 = bf16_rtn(w_raw)
    w_norm = math.sqrt(sum(x * x for x in w_bf16))
    raw_d = [rng.gauss(0.0, 1.0) for _ in range(n_elem)]
    d_norm = math.sqrt(sum(x * x for x in raw_d))
    scale = 2e-4 * w_norm / d_norm
    delta = [x * scale for x in raw_d]

    w_sr = bf16_stochastic_round_merge(w_bf16, delta, seed=7)
    delta_sr = [a - b for a, b in zip(w_sr, w_bf16)]
    w_rtn = bf16_rtn([a + b for a, b in zip(w_bf16, delta)])
    delta_rtn = [a - b for a, b in zip(w_rtn, w_bf16)]

    _record("merge_bf16_sr_valid", True, check_merge_survival(delta, delta_sr, mode="stochastic_round"))
    _record("merge_planted_bf16_rtn_washout_bug", False, check_merge_survival(delta, delta_rtn, mode="stochastic_round"))
    # Default mode="hybrid_exact" bounds [0.90, 1.10], cos_delta >= 0.985 + WiSE-FT merge_scale
    _record("merge_hybrid_default_bounds_valid", True, check_merge_survival([1.0, -2.0, 0.5], [0.99, -1.98, 0.495], mode="hybrid_exact"))
    _record("merge_wiseft_scale_valid", True, check_merge_survival([1.0, -2.0, 0.5], [0.50, -1.00, 0.25], merge_scale=0.5, mode="hybrid_exact"))
    _record("merge_wiseft_scale_washout_bug", False, check_merge_survival([1.0, -2.0, 0.5], [0.20, -0.40, 0.10], merge_scale=0.5, mode="hybrid_exact"))
    # KL divergence gate (1D k3 and 2D categorical)
    _record("kl_div_valid_1d", True, check_kl_divergence([-1.0, -0.5, -2.0], [-1.005, -0.505, -2.005], max_kl=1e-3))
    _record("kl_div_planted_drift_1d", False, check_kl_divergence([-1.0, -0.5, -2.0], [-1.25, -0.75, -2.30], max_kl=1e-3))
    _record(
        "kl_div_valid_2d",
        True,
        check_kl_divergence([[-0.7, -0.7], [-0.2, -1.7]], [[-0.71, -0.69], [-0.21, -1.68]], max_kl=1e-3),
    )

    # Also verify NaN / Inf preservation in BF16 SR
    special = bf16_stochastic_round_merge([float("nan"), float("inf"), float("-inf"), 1.0], [0.0, 0.0, 0.0, 0.0], seed=0)
    special_ok = math.isnan(special[0]) and math.isinf(special[1]) and special[1] > 0 and math.isinf(special[2]) and special[2] < 0 and special[3] == 1.0
    _record(
        "merge_bf16_sr_special_values",
        True,
        CheckResult("bf16_sr_special_values", special_ok, "PASS" if special_ok else "FAIL", f"special={special}"),
    )

    # 8. lp_gap
    s_lp = [-1.0, -0.5, -2.0, -0.8]
    t_lp_clean = [-1.001, -0.502, -2.001, -0.799]
    t_lp_bug = [-1.001, -0.502, -2.120, -0.799]
    _record("lp_gap_valid", True, check_lp_gap(s_lp, t_lp_clean))
    _record("lp_gap_planted_drift_bug", False, check_lp_gap(s_lp, t_lp_bug))

    # 8b. step_trace.schema.json validation (both disjoint oneOf branches)
    if DEFAULT_STEP_TRACE_SCHEMA_PATH.is_file():
        _record(
            "step_trace_schema_metrics_valid",
            True,
            check_step_trace_schema([{"step": 0, "kl_div": 0.01, "proj_kept": 0.99, "rel_weight_delta": 0.002}], expected_kind="step_metrics"),
        )
        _record(
            "step_trace_schema_rollout_valid",
            True,
            check_step_trace_schema([{"step": 0, "prompt": "p", "completion": "c", "reward": 1.0}], expected_kind="rollout_record"),
        )

    # 9. Integrated G1-G9 runtime guards (passing + planted bugs)
    _record(
        "rtg_G1_batch_masks_valid",
        True,
        run_runtime_guard_check(
            "check_batch_masks",
            input_ids=[1, 2, 10, 200, 30, 99],
            prompt_len=2,
            chosen_mask=[0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            rejected_mask=[0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            forbidden_rejected_ids={200},
            eos_ids={99},
            require_eos_unmasked=True,
            decode_kwargs={"skip_special_tokens": False},
        ),
    )
    _record(
        "rtg_G1_planted_rejected_think_leak",
        False,
        run_runtime_guard_check(
            "check_batch_masks",
            input_ids=[1, 2, 10, 200, 30, 99],
            prompt_len=2,
            rejected_mask=[0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            forbidden_rejected_ids={200},
        ),
    )
    _record(
        "rtg_G2_advantage_replay_valid",
        True,
        run_runtime_guard_check(
            "check_advantage_and_replay",
            advantages=[[0.5, -0.5]],
            replay_token_mass=0.30,
            min_share=0.20,
            max_share=0.40,
        ),
    )
    _record(
        "rtg_G2_planted_advantage_drift",
        False,
        run_runtime_guard_check(
            "check_advantage_and_replay",
            advantages=[[1.0, 1.0, -0.5, -0.5]],
        ),
    )

    class _DummyTensor:
        def __init__(self, n: int, dev: str, req_grad: bool) -> None:
            self._n = n
            self.device = SimpleNamespace(type=dev)
            self.requires_grad = req_grad

        def numel(self) -> int:
            return self._n

    class _DummyModel:
        def __init__(self, training: bool, embed_dev: str) -> None:
            self.training = training
            self.is_gradient_checkpointing = True
            self._emb = SimpleNamespace(weight=_DummyTensor(1024, embed_dev, False))
            self._params = [
                ("model.embed_tokens.weight", self._emb.weight),
                ("model.layers.0.self_attn.q_proj.lora_A.weight", _DummyTensor(512, "cuda", True)),
            ]

        def get_input_embeddings(self) -> Any:
            return self._emb

        def named_parameters(self) -> list[tuple[str, Any]]:
            return list(self._params)

    _record(
        "rtg_G3_model_state_valid",
        True,
        run_runtime_guard_check(
            "check_model_state_and_device",
            model=_DummyModel(training=True, embed_dev="cuda"),
            expected_device="cuda",
            require_grad_ckpt=True,
        ),
    )
    _record(
        "rtg_G3_planted_stray_eval_and_cpu_offload",
        False,
        run_runtime_guard_check(
            "check_model_state_and_device",
            model=_DummyModel(training=False, embed_dev="cpu"),
            expected_device="cuda",
            require_grad_ckpt=True,
        ),
    )
    _record(
        "rtg_G4_rollout_diversity_valid",
        True,
        run_runtime_guard_check(
            "check_rollout_diversity",
            group_outputs=[["ans A", "ans B", "ans C"]],
            min_uniq=2,
            logprobs=[-1.0, -0.5],
            ref_logprobs=[-1.05, -0.52],
        ),
    )
    _record(
        "rtg_G4_planted_fixed_seed_clones",
        False,
        run_runtime_guard_check(
            "check_rollout_diversity",
            group_outputs=[["same"] * 4],
            min_uniq=2,
            sampling_params={"num_samples": 4, "seed": 7},
        ),
    )
    _record(
        "rtg_G5_kill_gate_valid",
        True,
        run_runtime_guard_check(
            "check_kill_gate_and_resume",
            metrics={"kl": 0.02, "pass_rate": 0.75},
            thresholds={"kl": ("<=", 0.10), "pass_rate": (">=", 0.50)},
        ),
    )
    _record(
        "rtg_G5_planted_nan_kill_gate",
        False,
        run_runtime_guard_check(
            "check_kill_gate_and_resume",
            metrics={"kl": float("nan")},
            thresholds={"kl": ("<=", 0.10)},
        ),
    )
    _record(
        "rtg_G6_eval_harness_valid",
        True,
        run_runtime_guard_check(
            "check_eval_harness",
            prompt_token_counts=[16384, 32768],
            min_expected_tokens=13600,
            train_texts=["alpha beta gamma delta"],
            eval_texts=["one two three four"],
        ),
    )
    _record(
        "rtg_G6_planted_stub_prompt_bug",
        False,
        run_runtime_guard_check(
            "check_eval_harness",
            prompt_token_counts=[73, 75],
            min_expected_tokens=13600,
        ),
    )
    _record(
        "rtg_G7_remote_env_valid",
        True,
        run_runtime_guard_check(
            "check_remote_bundle_and_env",
            max_pods_per_stage=1,
            cumulative_spend_usd=0.0,
            spend_cap_usd=3.0,
            env={"HF_HOME": "/workspace/hf"},
            require_hf_home=True,
            hf_home_prefix="/workspace",
            launch_script_text="#!/bin/bash\nexport HF_HOME=/workspace/hf\npkill -f '[v]llm'\n",
        ),
    )
    _record(
        "rtg_G7_planted_pod_cap_and_pkill_bug",
        False,
        run_runtime_guard_check(
            "check_remote_bundle_and_env",
            max_pods_per_stage=7,
            launch_script_text="#!/bin/bash\npkill -f vllm\n",
        ),
    )
    _record(
        "rtg_G8_merge_retention_valid",
        True,
        run_runtime_guard_check(
            "check_merge_retention",
            proj_kept=0.98,
            min_retention=0.90,
            adapter_config={"base_model_name_or_path": "org/example-base-model"},
        ),
    )
    _record(
        "rtg_G8_planted_rtn_erasure_bug",
        False,
        run_runtime_guard_check(
            "check_merge_retention",
            proj_kept=0.16,
            min_retention=0.90,
        ),
    )
    _record(
        "rtg_G9_canvas_valid",
        True,
        run_runtime_guard_check(
            "web_guard:isolated_canvas",
            html_text="<!doctype html><html><body><canvas></canvas></body></html>",
            canvas_rgb_std=24.0,
            canvas_unique_colors=64,
            non_canvas_hidden=True,
        ),
    )
    _record(
        "rtg_G9_planted_blank_canvas_bug",
        False,
        run_runtime_guard_check(
            "web_guard:isolated_canvas",
            html_text="<html><body><canvas></canvas></body></html>",
            canvas_rgb_std=0.0,
            canvas_unique_colors=1,
            non_canvas_hidden=True,
        ),
    )

    # Optional PyTorch verification (graceful notice if absent)
    torch_note = ""
    try:
        import torch  # type: ignore

        wt = torch.randn(10_000, dtype=torch.bfloat16) * 0.05
        dt = torch.randn(10_000, dtype=torch.float32)
        dt = dt * (2e-4 * wt.float().norm() / dt.norm())
        merged = bf16_stochastic_round_merge(wt, dt, seed=3)
        res_t = check_merge_survival(dt, merged.float() - wt.float(), min_proj_kept=0.75, max_proj_kept=1.25, min_cos_delta=0.02)
        _record("merge_bf16_sr_torch", True, res_t)
        torch_note = f"PyTorch {torch.__version__} verified"
    except ImportError:
        torch_note = "PyTorch not installed; optional torch path skipped cleanly (stdlib + NumPy paths active)"

    all_ok = all(r["ok"] for r in records)
    if verbose:
        for r in records:
            tag = "OK" if r["ok"] else "FALSE_RESULT"
            expect = "PASS" if r["expect_pass"] else "FAIL(planted-bug)"
            print(f"[{tag}] {r['case']} (expect={expect}, got={r['status']}): {r['message']}")
        print(f"[INFO] {torch_note}")
        print(f"Self-test summary: {sum(1 for r in records if r['ok'])}/{len(records)} checks verified.")
    return all_ok, records


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL Cookbook v2 Step-0 & G1-G9 runtime invariant verifier.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in passing + planted-bug self-test suite.")
    parser.add_argument(
        "--trace-dir",
        type=Path,
        help=(
            "Run integrated + custom guards against a trusted local trace directory "
            "(dynamic bundle_entrypoint import in guard_remote_env.json requires --allow-bundle-import)."
        ),
    )
    parser.add_argument(
        "--required-guards",
        type=str,
        default=None,
        help=(
            "Comma-separated required on-disk trace guard IDs for --trace-dir "
            "(default: G1,G2,G4,G5,G6,G7; G8 auto-runs when guard_merge_retention.json is present "
            "or explicitly listed; G3 is in-process, G9 is visual)."
        ),
    )
    parser.add_argument(
        "--allow-partial-guards",
        action="store_true",
        help="Opt-in for isolated single-guard debugging: skip absent guard_*.json files instead of failing closed.",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help=(
            "Allow --trace-dir to exit 0 ONLY when zero guard_*.json files and zero custom guards exist "
            "(never bypasses missing required guards when partial guard files are present)."
        ),
    )
    parser.add_argument(
        "--allow-bundle-import",
        action="store_true",
        help=(
            "Opt-in to execute dynamic bundle_entrypoint imports referenced by guard_remote_env.json "
            "(trusted local bundles only)."
        ),
    )
    parser.add_argument(
        "--no-receipt",
        action="store_true",
        help="Skip writing <trace-dir>/guard_receipt.json during --trace-dir execution.",
    )
    parser.add_argument(
        "--verify-ledger",
        nargs="?",
        const="__DEFAULT__",
        default=None,
        metavar="LEDGER_PATH",
        help=(
            "Validate reference/bugs.jsonl schema and verify check_fn callable + test_id symbol registration "
            "(run --self-test and pytest to execute planted-bug replays)."
        ),
    )
    parser.add_argument("--tests", type=Path, default=DEFAULT_TESTS_PATH, help="Path to test_rl_runtime_guard.py.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    if args.verify_ledger is not None:
        ledger_path = DEFAULT_LEDGER_PATH if args.verify_ledger == "__DEFAULT__" else Path(args.verify_ledger)
        ok, stats, errors = verify_ledger(ledger_path, args.tests)
        if args.json:
            print(json.dumps({"ok": ok, "stats": stats, "errors": errors}, indent=2))
        else:
            status = "PASS" if ok else "FAIL"
            print(
                f"[verify_pipeline --verify-ledger] {status} (symbol/test registration audit) | "
                f"checkable={stats.get('checkable', 0)}/{stats.get('total', 0)} "
                f"({stats.get('checkable_pct', 0.0)}%) | "
                f"reviewer_slips_covered={stats.get('reviewer_slips_covered', 0)}/"
                f"{stats.get('reviewer_slips_total', 0)} ({stats.get('reviewer_slips_pct', 0.0)}%)"
            )
            if errors:
                for err in errors:
                    print(f"  * {err}", file=sys.stderr)
        return 0 if ok else 1

    if args.self_test:
        ok, records = run_self_test(verbose=not args.json)
        if args.json:
            print(json.dumps({"passed": ok, "records": records}, indent=2))
        return 0 if ok else 1

    if args.trace_dir is not None:
        allow_partial = bool(args.allow_partial_guards)
        if not allow_partial:
            try:
                _parse_required_guards(args.required_guards)
            except ValueError as exc:
                print(f"[verify_pipeline] ERROR: {exc}", file=sys.stderr)
                return 2
        has_any_guard_file = args.trace_dir.is_dir() and any(
            (args.trace_dir / filename).is_file() for _, filename, _ in _TRACE_GUARD_SPECS
        )
        has_custom_guards = bool(_CUSTOM_GUARD_REGISTRY) or bool(
            _discover_local_custom_guards(Path(__file__).resolve().parent / "custom_guards.py")
        )
        is_truly_empty = args.trace_dir.is_dir() and not has_any_guard_file and not has_custom_guards
        session = (
            GuardSession(args.trace_dir)
            if (not args.no_receipt and args.trace_dir.is_dir())
            else None
        )
        try:
            if args.allow_empty and args.required_guards is None and is_truly_empty:
                results = []
            else:
                results = run_custom_guards(
                    args.trace_dir,
                    session=session,
                    required_guards=args.required_guards,
                    allow_partial_guards=allow_partial,
                    allow_bundle_import=bool(args.allow_bundle_import),
                )
        finally:
            if session is not None:
                session.flush()
        if not results:
            if args.allow_empty:
                all_ok = True
            else:
                all_ok = False
                results = [
                    CheckResult(
                        name="trace_dir",
                        passed=False,
                        status="FAIL",
                        message=(
                            f"No guard_*.json trace payloads or custom guards evaluated in {args.trace_dir} "
                            "(fail-closed; pass --allow-empty to override)"
                        ),
                    )
                ]
        else:
            all_ok = all(r.passed for r in results)
        if args.json:
            print(json.dumps({"passed": all_ok, "results": [r.to_dict() for r in results]}, indent=2))
        else:
            if not results:
                print(f"[INFO] No custom or runtime trace guards found for {args.trace_dir} (--allow-empty)")
            for r in results:
                print(f"[{r.status}] {r.name}: {r.message}")
        return 0 if all_ok else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
