#!/usr/bin/env python3
"""Fail-closed runtime guards (G1..G9) and bug-ledger verifier for Cold-Serve Labs RL Cookbook.

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).

Zero heavy dependencies: stdlib-only at import time; duck-types Python sequences,
NumPy arrays, and PyTorch tensors without requiring torch/numpy to be installed.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER_PATH = REPO_ROOT / "reference" / "bugs.jsonl"
DEFAULT_TESTS_PATH = REPO_ROOT / "tests" / "test_rl_runtime_guard.py"

ABSTENTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bi\s+cannot\b", re.IGNORECASE),
    re.compile(r"\bi\s+can['’]t\b", re.IGNORECASE),
    re.compile(r"\bi['’]m\s+unable\b", re.IGNORECASE),
    re.compile(r"\bi\s+am\s+unable\b", re.IGNORECASE),
    re.compile(r"\bas\s+an\s+ai\b", re.IGNORECASE),
)

DEFAULT_MCQ_GOLDEN_CASES: tuple[tuple[str, str], ...] = (
    ("## Answer: **D. c**\nThis is a test.", "D"),
    ("## Answer: **C**\nThis works as a scaling exercise.", "C"),
    ("Final answer is **B** because a constant factor cancels.", "B"),
)

DEFAULT_BOXED_GOLDEN_CASES: tuple[tuple[str, str], ...] = (
    ("Step 3 gives the value \\boxed{42}.", "42"),
    ("Thus we conclude $\\boxed{-7/3}$.", "-7/3"),
)

REQUIRED_LEDGER_FIELDS: tuple[str, ...] = (
    "id",
    "date",
    "project",
    "bug_class",
    "one_liner",
    "slipped_reviewer",
    "symptom",
    "check_fn",
    "test_id",
    "cookbook_ref",
)

VALID_SLIPPED_VALUES: frozenset[str] = frozenset(
    {"yes", "no_reviewer", "caught_reviewer", "caught_smoke"}
)


class RLGuardError(RuntimeError):
    """Raised immediately (fail-closed) when any runtime RL/eval/merge invariant fails."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_nested_list(values: Any) -> Any:
    """Convert array-like / tensor inputs (including lists of arrays) to nested Python lists without flattening."""
    obj = values
    if isinstance(obj, (str, bytes, dict)):
        return obj
    if hasattr(obj, "detach"):
        obj = obj.detach()
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, (list, tuple)):
        return [_to_nested_list(item) for item in obj]
    return obj


def _to_float_list(values: Any) -> list[float]:
    """Convert Python sequence, NumPy array, or PyTorch tensor into a flat list[float]."""
    if values is None:
        return []
    obj = values
    if hasattr(obj, "detach"):
        obj = obj.detach()
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    if hasattr(obj, "reshape"):
        try:
            obj = obj.reshape(-1)
        except Exception:
            pass
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    out: list[float] = []

    def _flatten(item: Any) -> None:
        if isinstance(item, (list, tuple)):
            for sub in item:
                _flatten(sub)
        elif isinstance(item, bool):
            raise TypeError(f"expected finite float, got bool {item!r}")
        else:
            out.append(float(item))

    _flatten(obj)
    return out


def _to_int_list(values: Any) -> list[int]:
    if values is None:
        return []
    if isinstance(values, (str, bytes)):
        raise TypeError(f"expected sequence of integers, got {type(values).__name__}")
    obj = values
    if hasattr(obj, "detach"):
        obj = obj.detach()
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    if hasattr(obj, "reshape"):
        try:
            obj = obj.reshape(-1)
        except Exception:
            pass
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    out: list[int] = []

    def _flatten(item: Any) -> None:
        if isinstance(item, (list, tuple)):
            for sub in item:
                _flatten(sub)
        elif isinstance(item, bool):
            raise TypeError(f"expected integer token id, got bool {item!r}")
        else:
            out.append(int(item))

    _flatten(obj)
    return out


def _device_type(tensor_like: Any) -> str:
    dev = getattr(tensor_like, "device", None)
    if dev is None:
        return "unknown"
    dev_type = getattr(dev, "type", None)
    if isinstance(dev_type, str):
        return dev_type.lower()
    return str(dev).split(":", 1)[0].lower()


def _numel(tensor_like: Any) -> int:
    if hasattr(tensor_like, "numel") and callable(tensor_like.numel):
        return int(tensor_like.numel())
    if hasattr(tensor_like, "size") and isinstance(tensor_like.size, int):
        return int(tensor_like.size)
    return len(_to_float_list(tensor_like))


class GuardSession:
    """Records structured pass/fail guard receipts to `<run_dir>/guard_receipt.json`."""

    def __init__(self, run_dir: str | Path, filename: str = "guard_receipt.json") -> None:
        self.run_dir = Path(run_dir)
        self.receipt_path = self.run_dir / filename
        self.created_utc = _utc_now()
        self.checks: list[dict[str, Any]] = []

    def record(
        self,
        guard: str,
        check_fn: str,
        passed: bool,
        details: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "guard": guard,
            "check_fn": check_fn,
            "status": "pass" if passed else "fail",
            "timestamp_utc": _utc_now(),
            "details": details or {},
        }
        if error is not None:
            entry["error"] = error
        self.checks.append(entry)
        self.flush()
        return entry

    def flush(self) -> Path:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        is_empty = len(self.checks) == 0
        payload = {
            "schema_version": "1.0",
            "created_utc": self.created_utc,
            "updated_utc": _utc_now(),
            "all_passed": (not is_empty) and all(c["status"] == "pass" for c in self.checks),
            "empty": is_empty,
            "check_count": len(self.checks),
            "checks": self.checks,
        }
        tmp_path = self.receipt_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        tmp_path.replace(self.receipt_path)
        return self.receipt_path

    def __enter__(self) -> GuardSession:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.flush()


def _finalize(
    session: GuardSession | None,
    guard: str,
    check_fn: str,
    errors: list[str],
    details: dict[str, Any],
) -> dict[str, Any]:
    if errors:
        msg = f"[{guard}:{check_fn}] " + "; ".join(errors)
        if session is not None:
            session.record(guard, check_fn, passed=False, details=details, error=msg)
        raise RLGuardError(msg)
    if session is not None:
        session.record(guard, check_fn, passed=True, details=details)
    return details


# ---------------------------------------------------------------------------
# G1: Mask / EOS / </think> / Template / Abstention NLL Guard
# ---------------------------------------------------------------------------
def check_batch_masks(
    *,
    input_ids: Sequence[int] | Any | None = None,
    prompt_len: int | None = None,
    chosen_mask: Sequence[float] | Any | None = None,
    rejected_mask: Sequence[float] | Any | None = None,
    shifted: bool = False,
    forbidden_rejected_ids: Iterable[int] = (),
    last_n_think_indices: Iterable[int] = (),
    eos_ids: Iterable[int] = (),
    require_eos_unmasked: bool = False,
    decode_kwargs: Mapping[str, Any] | None = None,
    decoded_texts: Sequence[str] | None = None,
    required_tags: Sequence[str] = (),
    chosen_texts: Sequence[str] | None = None,
    forbid_abstention_nll: bool = True,
    skipped_train_rate: float | None = None,
    max_skip_rate: float = 0.01,
    skipped_val_count: int | None = None,
    tol: float = 1e-12,
    session: GuardSession | None = None,
) -> dict[str, Any]:
    """G1: Verify prompt masking, </think>/turn-boundary zeroing in rejected_mask, tag retention, and clean chosen NLL.

    Coordinate convention (`shifted` parameter):
    - `shifted=False` (default): `chosen_mask` and `rejected_mask` align directly to `input_ids`
      (`len(mask) == len(input_ids)`, prompt region is `mask[:prompt_len]`, token checks compare `input_ids[i]`).
    - `shifted=True`: masks align to next-token shifted targets `targets = input_ids[1:]`
      (`len(mask) == len(input_ids) - 1`, prompt region is `mask[:max(0, prompt_len - 1)]`, token checks compare
      `targets[i] == input_ids[i + 1]`), matching `verify_pipeline.py:build_span_dpo_weights` and
      `check_dpo_prompt_anchored_mask`.
    """
    errors: list[str] = []
    assertions_run = 0
    ids: list[int] | None = None
    if input_ids is not None:
        try:
            ids = _to_int_list(input_ids)
        except (TypeError, ValueError) as exc:
            errors.append(f"invalid input_ids: {exc}")
            assertions_run += 1
        else:
            if not ids:
                errors.append("input_ids is empty")
                assertions_run += 1
    target_ids = (ids[1:] if shifted else ids) if ids is not None else []
    c_mask: list[float] | None = None
    if chosen_mask is not None:
        try:
            c_mask = _to_float_list(chosen_mask)
        except (TypeError, ValueError) as exc:
            errors.append(f"invalid chosen_mask: {exc}")
            assertions_run += 1
    r_mask: list[float] | None = None
    if rejected_mask is not None:
        try:
            r_mask = _to_float_list(rejected_mask)
        except (TypeError, ValueError) as exc:
            errors.append(f"invalid rejected_mask: {exc}")
            assertions_run += 1
    forbidden_set = {int(x) for x in forbidden_rejected_ids}
    eos_set = {int(x) for x in eos_ids}

    if shifted and ids is not None and len(ids) < 2:
        errors.append(f"shifted=True requires len(input_ids) >= 2, got {len(ids)}")

    for name, mask in (("chosen_mask", c_mask), ("rejected_mask", r_mask)):
        if mask is None:
            continue
        assertions_run += 1
        if not mask:
            errors.append(f"{name} is empty")
            continue
        if ids is not None:
            expected_len = len(target_ids)
            if len(mask) != expected_len:
                hint = (
                    " (set shifted=False for unshifted masks)"
                    if shifted and len(mask) == len(ids)
                    else " (pass shifted=True for next-token shifted masks matching verify_pipeline.py)"
                    if (not shifted) and len(mask) == len(ids) - 1
                    else ""
                )
                errors.append(
                    f"{name} len {len(mask)} != {'shifted target' if shifted else 'input_ids'} len {expected_len}{hint}"
                )
        if any(not math.isfinite(v) for v in mask):
            errors.append(f"{name} contains NaN/Inf")
        elif any(v < 0.0 for v in mask):
            errors.append(f"{name} contains negative mask weights (min={min(mask):.3e})")
        if prompt_len is not None:
            if isinstance(prompt_len, bool) or not isinstance(prompt_len, int):
                errors.append(f"invalid prompt_len={prompt_len!r} (expected non-negative int)")
            else:
                effective_prompt_len = max(0, prompt_len - 1) if shifted else prompt_len
                if prompt_len < 0 or effective_prompt_len > len(mask):
                    errors.append(f"invalid prompt_len={prompt_len} for {name} len {len(mask)}")
                else:
                    leak = max((abs(v) for v in mask[:effective_prompt_len]), default=0.0)
                    if leak > tol:
                        errors.append(f"{name} leaks into prompt/system tokens (max={leak:.3e})")

    if forbidden_set:
        assertions_run += 1
        if r_mask is None:
            errors.append("forbidden_rejected_ids provided without rejected_mask")
        elif not target_ids:
            errors.append("forbidden_rejected_ids provided without input_ids")
        else:
            bad_pos = [
                (i, target_ids[i], r_mask[i])
                for i in range(min(len(target_ids), len(r_mask)))
                if target_ids[i] in forbidden_set and abs(r_mask[i]) > tol
            ]
            if bad_pos:
                errors.append(
                    f"rejected_mask non-zero on forbidden closing/tag ids: {bad_pos[:5]}"
                )

    if last_n_think_indices and r_mask is None:
        assertions_run += 1
        errors.append("last_n_think_indices provided without rejected_mask")

    if r_mask is not None:
        bad_think: list[tuple[int, float]] = []
        for idx in last_n_think_indices:
            if isinstance(idx, bool) or not isinstance(idx, int):
                errors.append(f"invalid last_n_think_indices entry (expected non-negative int): {idx!r}")
            elif idx < 0:
                errors.append(
                    f"negative index {idx} in last_n_think_indices (pass explicit 0-based indices)"
                )
            elif idx >= len(r_mask):
                errors.append(
                    f"last_n_think_indices index {idx} out of range for rejected_mask len {len(r_mask)}"
                )
            elif abs(r_mask[idx]) > tol:
                bad_think.append((idx, r_mask[idx]))
        if bad_think:
            errors.append(f"rejected_mask non-zero on last-N think indices: {bad_think[:5]}")

    if require_eos_unmasked:
        assertions_run += 1
        if c_mask is None or not target_ids or not eos_set:
            errors.append("require_eos_unmasked=True requires chosen_mask, input_ids, and eos_ids")
        else:
            eos_positions = [i for i, tok in enumerate(target_ids) if tok in eos_set]
            if not eos_positions or not any(c_mask[i] > tol for i in eos_positions if i < len(c_mask)):
                errors.append("chosen_mask has no unmasked EOS token")

    if decode_kwargs is not None:
        assertions_run += 1
        if decode_kwargs.get("skip_special_tokens") is True:
            errors.append("decode_kwargs has skip_special_tokens=True (strips </think>/<function> tags)")

    if required_tags:
        assertions_run += 1
        if decoded_texts is None:
            errors.append("required_tags provided without decoded_texts")
        elif len(decoded_texts) == 0:
            errors.append("required_tags provided with empty decoded_texts (refusing vacuous pass)")
        else:
            for idx, txt in enumerate(decoded_texts):
                missing = [tag for tag in required_tags if tag not in txt]
                if missing:
                    errors.append(f"decoded_texts[{idx}] lost required special tags {missing}")
                    break

    abstention_hits = 0
    if forbid_abstention_nll and chosen_texts is not None:
        assertions_run += 1
        if len(chosen_texts) == 0:
            errors.append("forbid_abstention_nll=True with empty chosen_texts (refusing vacuous pass)")
        else:
            for idx, txt in enumerate(chosen_texts):
                for pat in ABSTENTION_PATTERNS:
                    if pat.search(txt):
                        abstention_hits += 1
                        errors.append(
                            f"chosen_texts[{idx}] contains forbidden abstention/refusal ({pat.pattern})"
                        )
                        break

    if skipped_train_rate is not None:
        assertions_run += 1
        if (
            isinstance(skipped_train_rate, bool)
            or not isinstance(skipped_train_rate, (int, float))
            or not math.isfinite(float(skipped_train_rate))
            or float(skipped_train_rate) < 0.0
        ):
            errors.append(
                f"skipped_train_rate={skipped_train_rate!r} must be finite and >= 0"
            )
        elif float(skipped_train_rate) > max_skip_rate:
            errors.append(
                f"skipped_train_rate={skipped_train_rate} exceeds max_skip_rate={max_skip_rate}"
            )
    if skipped_val_count is not None:
        assertions_run += 1
        if (
            isinstance(skipped_val_count, bool)
            or not isinstance(skipped_val_count, int)
            or skipped_val_count < 0
        ):
            errors.append(
                f"skipped_val_count={skipped_val_count!r} must be a non-negative integer (0)"
            )
        elif skipped_val_count > 0:
            errors.append(f"skipped_val_count={skipped_val_count} (must be 0)")

    if assertions_run == 0:
        errors.append("no checkable inputs provided to check_batch_masks (refusing vacuous pass)")

    details = {
        "seq_len": len(ids) if ids is not None else 0,
        "prompt_len": prompt_len,
        "shifted": shifted,
        "forbidden_ids_checked": len(forbidden_set),
        "abstention_hits": abstention_hits,
        "assertions_run": assertions_run,
    }
    return _finalize(session, "G1", "check_batch_masks", errors, details)


# ---------------------------------------------------------------------------
# G2: Advantage Zero-Mean, Length Invariance, Replay Token-Mass & Bucket Separation Guard
# ---------------------------------------------------------------------------
def check_advantage_and_replay(
    *,
    advantages: Sequence[float] | Sequence[Sequence[float]] | Any | None = None,
    group_ids: Sequence[Any] | None = None,
    active_token_counts: Sequence[int] | None = None,
    token_weighted: bool = False,
    zero_mean_tol: float = 1e-6,
    clamped_zero_clean: bool = False,
    sloppy_advantages: Sequence[float] | None = None,
    grad_long_trunc: float | None = None,
    grad_short_fail: float | None = None,
    forbidden_token_grads: Sequence[float] | None = None,
    replay_token_mass: float | None = None,
    min_share: float = 0.20,
    max_share: float = 0.40,
    bucket_losses: Mapping[str, float] | None = None,
    max_bucket_loss: float | None = None,
    max_bucket_ratio: float | None = None,
    per_effort_replay_counts: Mapping[str, int] | None = None,
    session: GuardSession | None = None,
) -> dict[str, Any]:
    """G2: Verify per-group zero-mean advantages, finite values, replay token-mass band, and per-bucket DPO health.

    Pass pre-clamp centered advantages for strict zero-mean enforcement (`clamped_zero_clean=False`,
    the default). Set `clamped_zero_clean=True` only when auditing post-clamp zero-clean groups
    under RLC-032 (`A_slop <= 0` when `n_clean == 0`), which allows negative group sums while
    still rejecting positive drift (`sum >= zero_mean_tol`) and enforcing `sloppy_advantages <= 0`.
    """
    errors: list[str] = []
    assertions_run = 0
    max_group_abs_sum = 0.0
    group_count = 0

    if advantages is not None:
        assertions_run += 1
        groups: dict[Any, list[tuple[float, int]]] = {}
        norm_adv = _to_nested_list(advantages)
        norm_toks = _to_nested_list(active_token_counts) if active_token_counts is not None else None
        if (
            isinstance(norm_adv, (list, tuple))
            and norm_adv
            and isinstance(norm_adv[0], (list, tuple))
        ):
            parsed_groups: list[tuple[int, list[float]]] = []
            total_2d_vals = 0
            for g_idx, grp in enumerate(norm_adv):
                vals = _to_float_list(grp)
                if not vals:
                    errors.append(f"advantage group {g_idx} is empty")
                    continue
                parsed_groups.append((g_idx, vals))
                total_2d_vals += len(vals)

            if norm_toks is not None:
                if (
                    isinstance(norm_toks, (list, tuple))
                    and norm_toks
                    and isinstance(norm_toks[0], (list, tuple))
                ):
                    if len(norm_toks) != len(norm_adv):
                        errors.append(
                            f"2D active_token_counts groups {len(norm_toks)} != advantages groups {len(norm_adv)}"
                        )
                    for g_idx, vals in parsed_groups:
                        if g_idx >= len(norm_toks):
                            continue
                        toks = _to_int_list(norm_toks[g_idx])
                        if len(toks) != len(vals):
                            errors.append(
                                f"active_token_counts[{g_idx}] len {len(toks)} != advantages[{g_idx}] len {len(vals)}"
                            )
                            continue
                        if any(n <= 0 for n in toks):
                            errors.append("found n_active_tok <= 0 in post-filter advantage batch")
                        groups[g_idx] = list(zip(vals, toks))
                else:
                    flat_toks = _to_int_list(norm_toks)
                    if len(flat_toks) != total_2d_vals:
                        errors.append(
                            f"active_token_counts len {len(flat_toks)} != flattened advantages len {total_2d_vals}"
                        )
                    else:
                        if any(n <= 0 for n in flat_toks):
                            errors.append("found n_active_tok <= 0 in post-filter advantage batch")
                        offset = 0
                        for g_idx, vals in parsed_groups:
                            g_toks = flat_toks[offset : offset + len(vals)]
                            offset += len(vals)
                            groups[g_idx] = list(zip(vals, g_toks))
            else:
                for g_idx, vals in parsed_groups:
                    groups[g_idx] = [(v, 1) for v in vals]
        else:
            vals = _to_float_list(norm_adv)
            if not vals:
                errors.append("advantages is empty")
            if group_ids is not None:
                norm_gids = _to_nested_list(group_ids)
                if len(norm_gids) != len(vals):
                    errors.append(f"group_ids len {len(norm_gids)} != advantages len {len(vals)}")
                keys = list(norm_gids)
            else:
                keys = [0] * len(vals)
            if norm_toks is not None:
                toks = _to_int_list(norm_toks)
                if len(toks) != len(vals):
                    errors.append(
                        f"active_token_counts len {len(toks)} != advantages len {len(vals)}"
                    )
                if any(n <= 0 for n in toks):
                    errors.append("found n_active_tok <= 0 in post-filter advantage batch")
            else:
                toks = [1] * len(vals)
            for k, v, n in zip(keys, vals, toks):
                groups.setdefault(k, []).append((v, n))

        group_count = len(groups)
        for g_key, items in groups.items():
            if any(not math.isfinite(v) for v, _ in items):
                errors.append(f"group {g_key} contains NaN/Inf advantage")
                continue
            g_sum = (
                sum(v * n for v, n in items)
                if token_weighted
                else sum(v for v, _ in items)
            )
            max_group_abs_sum = max(max_group_abs_sum, abs(g_sum))
            if clamped_zero_clean:
                if g_sum >= zero_mean_tol:
                    errors.append(
                        f"clamped zero-clean group {g_key} advantage sum={g_sum:.3e} >= tol={zero_mean_tol:.3e} "
                        "(positive drift not permitted under RLC-032 clamping)"
                    )
            elif abs(g_sum) >= zero_mean_tol:
                errors.append(
                    f"group {g_key} advantage sum={g_sum:.3e} >= tol={zero_mean_tol:.3e}"
                )

    if sloppy_advantages is not None:
        slop_vals = _to_float_list(sloppy_advantages)
        if slop_vals:
            assertions_run += 1
            if any(not math.isfinite(v) or v > 0.0 for v in slop_vals):
                errors.append(f"sloppy rollouts received positive/non-finite advantage: {slop_vals}")

    if grad_long_trunc is not None or grad_short_fail is not None:
        assertions_run += 1
        if grad_long_trunc is None or grad_short_fail is None:
            errors.append("both grad_long_trunc and grad_short_fail must be provided together")
        elif not (math.isfinite(grad_long_trunc) and math.isfinite(grad_short_fail)):
            errors.append("non-finite length-invariance gradient magnitudes")
        elif grad_long_trunc <= 0.0 or grad_short_fail <= 0.0:
            errors.append(
                f"length-invariance gradient norms must be > 0 "
                f"(got grad_long_trunc={grad_long_trunc:.4g}, grad_short_fail={grad_short_fail:.4g})"
            )
        elif abs(grad_long_trunc) < abs(grad_short_fail):
            errors.append(
                f"length damping bug: |grad_long_trunc|={abs(grad_long_trunc):.4g} "
                f"< |grad_short_fail|={abs(grad_short_fail):.4g}"
            )

    if forbidden_token_grads is not None:
        f_grads = _to_float_list(forbidden_token_grads)
        if f_grads:
            assertions_run += 1
            if any(not math.isfinite(g) or g <= 0.0 for g in f_grads):
                errors.append(f"forbidden token gradient <= 0 (pushes forbidden logits UP): {f_grads}")

    if replay_token_mass is not None:
        assertions_run += 1
        if not math.isfinite(replay_token_mass):
            errors.append(f"replay_token_mass is non-finite: {replay_token_mass}")
        elif not (min_share <= replay_token_mass <= max_share):
            errors.append(
                f"replay_token_mass={replay_token_mass:.4f} outside [{min_share:.4f}, {max_share:.4f}]"
            )

    if bucket_losses is not None:
        assertions_run += 1
        if not bucket_losses:
            errors.append("bucket_losses mapping is empty")
        else:
            clean_losses: list[float] = []
            for b_name, b_val in bucket_losses.items():
                if b_val is None or not math.isfinite(b_val):
                    errors.append(f"bucket {b_name!r} loss is non-finite: {b_val}")
                    continue
                clean_losses.append(float(b_val))
                if max_bucket_loss is not None and b_val > max_bucket_loss:
                    errors.append(
                        f"bucket {b_name!r} loss={b_val:.4f} exceeds max_bucket_loss={max_bucket_loss:.4f}"
                    )
            if max_bucket_ratio is not None and len(clean_losses) >= 2:
                lo = min(clean_losses)
                hi = max(clean_losses)
                if lo <= 0.0 or (hi / lo) > max_bucket_ratio:
                    errors.append(
                        f"bucket loss divergence hi={hi:.4f} vs lo={lo:.4f} exceeds ratio {max_bucket_ratio}"
                    )

    if per_effort_replay_counts is not None:
        assertions_run += 1
        if len(per_effort_replay_counts) < 2:
            errors.append("per_effort_replay_counts requires >= 2 effort buckets")
        else:
            counts = list(per_effort_replay_counts.values())
            if min(counts) <= 0 or (max(counts) / min(counts)) > 1.5:
                errors.append(f"imbalanced per-effort replay counts: {dict(per_effort_replay_counts)}")

    if assertions_run == 0:
        errors.append("no checkable inputs provided to check_advantage_and_replay (refusing vacuous pass)")

    details = {
        "group_count": group_count,
        "max_group_abs_sum": max_group_abs_sum,
        "clamped_zero_clean": clamped_zero_clean,
        "replay_token_mass": replay_token_mass,
        "buckets_checked": sorted(bucket_losses.keys()) if bucket_losses else [],
        "assertions_run": assertions_run,
    }
    return _finalize(session, "G2", "check_advantage_and_replay", errors, details)


# ---------------------------------------------------------------------------
# G3: Model Training State, Device Placement & LoRA Target Guard
# ---------------------------------------------------------------------------
def check_model_state_and_device(
    model: Any,
    *,
    expected_device: str = "cuda",
    expected_trainable_params: int | tuple[int, int] | None = None,
    train_attn: bool | None = None,
    train_mlp: bool | None = None,
    train_unembed: bool | None = None,
    forbidden_substrings: Sequence[str] = ("mlp.gate", "experts", "q_gate_proj"),
    require_grad_ckpt: bool = False,
    session: GuardSession | None = None,
) -> dict[str, Any]:
    """G3: Assert model.training==True, embed_tokens & LoRA params on expected_device, and exact LoRA targets."""
    errors: list[str] = []
    exp_dev = expected_device.split(":", 1)[0].lower()

    is_training = bool(getattr(model, "training", False))
    if not is_training:
        errors.append("model.training is False right before backward() (stray model.eval() disables grad_ckpt)")

    if require_grad_ckpt:
        gc_on = bool(
            getattr(model, "is_gradient_checkpointing", False)
            or getattr(model, "gradient_checkpointing", False)
        )
        if not gc_on:
            errors.append("gradient_checkpointing is not active on model")

    embed_dev = "missing"
    get_emb = getattr(model, "get_input_embeddings", None)
    if callable(get_emb):
        emb = get_emb()
        emb_w = getattr(emb, "weight", None)
        if emb_w is not None:
            embed_dev = _device_type(emb_w)
            if embed_dev != exp_dev:
                errors.append(
                    f"embed_tokens.weight is on {embed_dev!r}, expected {exp_dev!r} (PeftModel CPU offload bug)"
                )

    named_params_fn = getattr(model, "named_parameters", None)
    trainable_names: list[str] = []
    trainable_param_count = 0
    off_device_trainable: list[tuple[str, str]] = []

    if callable(named_params_fn):
        for name, param in named_params_fn():
            if embed_dev == "missing" and "embed_tokens" in name:
                embed_dev = _device_type(param)
                if embed_dev != exp_dev:
                    errors.append(f"{name} is on {embed_dev!r}, expected {exp_dev!r}")
            if getattr(param, "requires_grad", False):
                trainable_names.append(name)
                trainable_param_count += _numel(param)
                p_dev = _device_type(param)
                if p_dev != exp_dev:
                    off_device_trainable.append((name, p_dev))

    if off_device_trainable:
        errors.append(f"trainable params on wrong device (expected {exp_dev!r}): {off_device_trainable[:5]}")

    if not trainable_names and expected_trainable_params != 0:
        errors.append("zero trainable parameters found (requires_grad=True)")

    if expected_trainable_params is not None:
        if isinstance(expected_trainable_params, (tuple, list)) and len(expected_trainable_params) == 2:
            lo, hi = expected_trainable_params
            if not (lo <= trainable_param_count <= hi):
                errors.append(
                    f"trainable_param_count={trainable_param_count} outside [{lo}, {hi}]"
                )
        elif trainable_param_count != expected_trainable_params:
            errors.append(
                f"trainable_param_count={trainable_param_count} != expected {expected_trainable_params}"
            )

    for sub in forbidden_substrings:
        clean_sub = sub.strip(".")
        if not clean_sub:
            continue
        if clean_sub.lower() == "norm":
            seg_pat = re.compile(r"(?:^|\.)[a-z0-9_]*norm\d*(?:\.|$)", re.IGNORECASE)
        else:
            seg_pat = re.compile(r"(?:^|\.)" + re.escape(clean_sub) + r"(?:\.|$)")
        hits = [n for n in trainable_names if seg_pat.search(n)]
        if hits:
            errors.append(f"forbidden trainable target {sub!r} matched: {hits[:3]}")

    attn_tokens = ("attn", "q_proj", "k_proj", "v_proj", "o_proj", "wq_", "wk_", "wv_", "wo_")
    mlp_tokens = ("mlp", "gate_proj", "up_proj", "down_proj", "ffn", ".w1.", ".w2.", ".w3.")
    unembed_tokens = ("lm_head",)

    has_attn = any(any(t in n for t in attn_tokens) for n in trainable_names)
    has_mlp = any(any(t in n for t in mlp_tokens) for n in trainable_names)
    has_unembed = any(any(t in n for t in unembed_tokens) for n in trainable_names)

    if train_attn is True and not has_attn:
        errors.append("train_attn=True but no attention parameters are trainable")
    elif train_attn is False and has_attn:
        errors.append("train_attn=False but attention parameters are trainable")

    if train_mlp is True and not has_mlp:
        errors.append("train_mlp=True but no MLP parameters are trainable")
    elif train_mlp is False and has_mlp:
        errors.append("train_mlp=False but MLP parameters are trainable")

    if train_unembed is True and not has_unembed:
        errors.append("train_unembed=True but lm_head is not trainable")
    elif train_unembed is False and has_unembed:
        errors.append("train_unembed=False but lm_head is trainable")

    details = {
        "training": is_training,
        "embed_device": embed_dev,
        "trainable_tensors": len(trainable_names),
        "trainable_params": trainable_param_count,
        "has_attn": has_attn,
        "has_mlp": has_mlp,
        "has_unembed": has_unembed,
    }
    return _finalize(session, "G3", "check_model_state_and_device", errors, details)


# ---------------------------------------------------------------------------
# G4: Rollout Diversity, Empty-Answer Rate & SDK Semantics Guard
# ---------------------------------------------------------------------------
def check_rollout_diversity(
    group_outputs: Sequence[str] | Sequence[Sequence[str]],
    *,
    min_uniq: int = 2,
    max_empty: float = 0.20,
    sampling_params: Mapping[str, Any] | None = None,
    decode_kwargs: Mapping[str, Any] | None = None,
    logprobs: Sequence[float] | Any | None = None,
    ref_logprobs: Sequence[float] | Any | None = None,
    echo_tol: float = 1e-9,
    adam_eps: float | None = None,
    adv_div: float = 1.0,
    lora_adapter_scales: Mapping[str, float] | None = None,
    session: GuardSession | None = None,
) -> dict[str, Any]:
    """G4: Assert rollout diversity (no fixed-seed clones), low empty-answer rate, finite & non-echoed logprobs."""
    errors: list[str] = []

    if isinstance(group_outputs, (str, bytes)):
        errors.append(
            f"group_outputs must be a sequence of completion strings, not bare {type(group_outputs).__name__}"
        )
        groups: list[list[str]] = []
    elif (
        isinstance(group_outputs, (list, tuple))
        and group_outputs
        and isinstance(group_outputs[0], (list, tuple))
    ):
        groups = [[str(x) for x in g] for g in group_outputs]  # type: ignore[union-attr]
    else:
        groups = [[str(x) for x in group_outputs]]  # type: ignore[arg-type]

    if not groups or all(len(g) == 0 for g in groups):
        errors.append("group_outputs is empty")
    elif any(len(g) == 0 for g in groups):
        empty_idxs = [i for i, g in enumerate(groups) if len(g) == 0]
        errors.append(f"group_outputs contains empty subgroup(s) at index {empty_idxs}")

    min_group_uniq = min((len(set(g)) for g in groups), default=0)
    if min_group_uniq < min_uniq:
        errors.append(
            f"rollout diversity collapse: min unique outputs per group={min_group_uniq} < min_uniq={min_uniq}"
        )

    flat = [x for g in groups for x in g]
    empty_count = sum(1 for x in flat if not x.strip())
    empty_rate = (empty_count / len(flat)) if flat else 1.0
    if empty_rate > max_empty:
        errors.append(
            f"empty_ans_rate={empty_rate:.3f} ({empty_count}/{len(flat)}) exceeds max_empty={max_empty:.3f}"
        )

    if sampling_params is not None:
        num_samples = int(sampling_params.get("num_samples", 1))
        seed = sampling_params.get("seed")
        if num_samples > 1 and seed is not None:
            errors.append(
                f"sampling_params passes fixed seed={seed} with num_samples={num_samples} (clone bug)"
            )

    if decode_kwargs is not None and decode_kwargs.get("skip_special_tokens") is True:
        errors.append("decode_kwargs sets skip_special_tokens=True (strips control/tool tags)")

    max_lp_gap: float | None = None
    if logprobs is not None:
        lp_list = _to_float_list(logprobs)
        if not lp_list:
            errors.append("logprobs is empty")
        elif any(not math.isfinite(v) for v in lp_list):
            errors.append("logprobs contains NaN/Inf")
        elif ref_logprobs is not None:
            ref_list = _to_float_list(ref_logprobs)
            if len(ref_list) != len(lp_list):
                errors.append(f"ref_logprobs len {len(ref_list)} != logprobs len {len(lp_list)}")
            elif any(not math.isfinite(v) for v in ref_list):
                errors.append("ref_logprobs contains NaN/Inf")
            else:
                max_lp_gap = max(abs(a - b) for a, b in zip(lp_list, ref_list))
                if max_lp_gap <= echo_tol:
                    errors.append(
                        f"logprobs and ref_logprobs are identical (max_lp_gap={max_lp_gap:.3e} <= {echo_tol:.3e}; echoed telemetry)"
                    )

    # RLB-008: catch BOTH dangerously tiny SDK defaults (e.g. eps=1e-12 < 1e-9 under BF16/FP32 AdamW)
    # AND effective-eps inflation from per-token advantage division (adv_div * adam_eps >= 1e-5).
    if adam_eps is not None:
        if (
            isinstance(adam_eps, bool)
            or isinstance(adv_div, bool)
            or not isinstance(adam_eps, (int, float))
            or not isinstance(adv_div, (int, float))
            or not (math.isfinite(float(adam_eps)) and math.isfinite(float(adv_div)))
            or float(adam_eps) < 0.0
            or float(adv_div) <= 0.0
        ):
            errors.append(f"invalid adam_eps={adam_eps!r} or adv_div={adv_div!r}")
        else:
            eps_f = float(adam_eps)
            div_f = float(adv_div)
            if eps_f < 1e-9:
                errors.append(
                    f"adam_eps={eps_f:.3e} < 1e-9 (under-epsilon floor; RLB-008 SDK eps=1e-12 trap)"
                )
            if div_f > 1.0 and (div_f * eps_f) >= 1e-5:
                errors.append(
                    f"adv_div={div_f} with adam_eps={eps_f} inflates effective eps "
                    f"({div_f * eps_f:.3e} >= 1e-5) and freezes Adam updates"
                )

    if lora_adapter_scales is not None:
        bad_scales: dict[str, Any] = {}
        for k, v in lora_adapter_scales.items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                bad_scales[k] = v
                continue
            if not math.isfinite(fv) or abs(fv) > 1e-9:
                bad_scales[k] = v
        if bad_scales:
            errors.append(f"lora adapters initialized with non-zero scale (or non-finite): {bad_scales}")

    details = {
        "groups": len(groups),
        "total_outputs": len(flat),
        "min_group_uniq": min_group_uniq,
        "empty_ans_rate": empty_rate,
        "max_lp_gap": max_lp_gap,
    }
    return _finalize(session, "G4", "check_rollout_diversity", errors, details)


# ---------------------------------------------------------------------------
# G5: NaN-Safe Kill-Gate & Checkpoint Resume Integrity Guard
# ---------------------------------------------------------------------------
def check_kill_gate_and_resume(
    metrics: Mapping[str, Any],
    thresholds: Mapping[str, float | tuple[str, float] | list[Any]],
    *,
    soft_warn_only: bool = False,
    kill_mode: str = "hard",
    lr: float | None = None,
    max_lr: float | None = None,
    resume_step: int | None = None,
    prev_step: int | None = None,
    resume_sha: str | None = None,
    expected_sha: str | None = None,
    base_probes_path: str | Path | None = None,
    is_resume: bool = False,
    session: GuardSession | None = None,
) -> dict[str, Any]:
    """G5: NaN-safe threshold checks, hard-error kill enforcement, and checkpoint SHA/step monotonicity."""
    errors: list[str] = []
    assertions_run = 0

    if soft_warn_only or kill_mode.lower() != "hard":
        errors.append(
            f"kill gates must be hard errors, never downgraded warnings (soft_warn_only={soft_warn_only}, kill_mode={kill_mode!r})"
        )

    checked_metrics: dict[str, float] = {}
    for k, v in metrics.items():
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            errors.append(f"metric {k!r} is non-finite or missing ({v!r})")
        else:
            checked_metrics[k] = float(v)

    ops: dict[str, Callable[[float, float], bool]] = {
        "<=": lambda a, b: a <= b,
        "<": lambda a, b: a < b,
        ">=": lambda a, b: a >= b,
        ">": lambda a, b: a > b,
        "==": lambda a, b: a == b,
    }
    if thresholds:
        assertions_run += 1
    for k, spec in thresholds.items():
        if k not in metrics:
            errors.append(f"required kill-gate metric {k!r} missing from metrics")
            continue
        if k not in checked_metrics:
            continue
        if isinstance(spec, (tuple, list)):
            if len(spec) != 2 or not isinstance(spec[0], str):
                errors.append(f"invalid threshold spec for {k!r}: {spec!r}")
                continue
            op = spec[0]
            if isinstance(spec[1], bool) or not isinstance(spec[1], (int, float)):
                errors.append(f"invalid threshold limit for {k!r}: {spec!r}")
                continue
            limit = float(spec[1])
        elif isinstance(spec, bool) or not isinstance(spec, (int, float)):
            errors.append(f"invalid threshold spec for {k!r}: {spec!r}")
            continue
        else:
            op, limit = "<=", float(spec)
        if op not in ops or not math.isfinite(limit):
            errors.append(f"invalid threshold spec for {k!r}: {spec!r}")
            continue
        val = checked_metrics[k]
        if not ops[op](val, limit):
            errors.append(f"kill-gate breached: {k}={val:.6g} fails {op} {limit:.6g}")

    if lr is not None or max_lr is not None:
        assertions_run += 1
        if lr is None or max_lr is None:
            errors.append(f"both lr and max_lr must be provided together (got lr={lr!r}, max_lr={max_lr!r})")
        elif not (math.isfinite(lr) and math.isfinite(max_lr)) or lr > max_lr:
            errors.append(f"lr={lr} exceeds cookbook cap max_lr={max_lr}")

    if prev_step is not None or resume_step is not None:
        assertions_run += 1
        if prev_step is None or resume_step is None:
            errors.append(
                f"both prev_step and resume_step must be provided together (got prev_step={prev_step!r}, resume_step={resume_step!r})"
            )
        elif resume_step <= prev_step:
            errors.append(f"non-monotonic checkpoint resume_step={resume_step} <= prev_step={prev_step}")

    if expected_sha is not None or resume_sha is not None:
        assertions_run += 1
        if not resume_sha or not expected_sha or resume_sha != expected_sha:
            errors.append(f"checkpoint resume SHA mismatch: got={resume_sha!r}, expected={expected_sha!r}")

    if base_probes_path is not None:
        assertions_run += 1
        if not Path(base_probes_path).is_file():
            errors.append(f"resume requires existing read-only base_probes_path: {base_probes_path}")
    elif is_resume:
        assertions_run += 1
        if not (
            (prev_step is not None and resume_step is not None)
            or (expected_sha is not None and resume_sha is not None)
        ):
            errors.append(
                "is_resume=True requires base_probes_path, (prev_step, resume_step), or (resume_sha, expected_sha)"
            )

    if assertions_run == 0:
        errors.append(
            "no thresholds or resume invariants provided to check_kill_gate_and_resume (refusing vacuous pass)"
        )

    details = {
        "metrics_checked": len(checked_metrics),
        "thresholds_checked": len(thresholds),
        "resume_step": resume_step,
        "prev_step": prev_step,
        "assertions_run": assertions_run,
    }
    return _finalize(session, "G5", "check_kill_gate_and_resume", errors, details)


# ---------------------------------------------------------------------------
# G6: Eval Harness Prompt-Length, Golden Parser & 0-Overlap Leak Guard
# ---------------------------------------------------------------------------
_CJK_CHAR_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af]"
)


def _word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    low = text.lower()
    toks = re.findall(r"\w+", low)
    grams: set[tuple[str, ...]] = (
        {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}
        if len(toks) >= n
        else set()
    )
    # Fallback for whitespace-free CJK scripts where \w+ groups whole sentences into one token.
    cjk_chars = _CJK_CHAR_RE.findall(low)
    if len(cjk_chars) >= n:
        grams.update(tuple(cjk_chars[i : i + n]) for i in range(len(cjk_chars) - n + 1))
    return grams


def check_eval_harness(
    *,
    prompt_token_counts: Sequence[int] | None = None,
    min_expected_tokens: int | None = None,
    scorer_fn: Callable[[str], Any] | None = None,
    golden_cases: Sequence[tuple[str, Any]] | None = None,
    forbid_empty_pass: bool = False,
    train_texts: Sequence[str] | None = None,
    eval_texts: Sequence[str] | None = None,
    leak_files: Sequence[str | Path] | None = None,
    ngram_size: int = 13,
    grader_sha: str | None = None,
    baseline_grader_sha: str | None = None,
    max_duplicate_ratio: float | None = None,
    session: GuardSession | None = None,
) -> dict[str, Any]:
    """G6: Verify real prompt token lengths, golden parser self-tests, non-empty leak files, and 0 train-eval overlap."""
    errors: list[str] = []
    assertions_run = 0

    min_prompt_toks: int | None = None
    if prompt_token_counts is not None:
        assertions_run += 1
        counts = [int(c) for c in prompt_token_counts]
        if not counts:
            errors.append("prompt_token_counts is empty")
        else:
            min_prompt_toks = min(counts)
            if min_expected_tokens is not None and min_prompt_toks < min_expected_tokens:
                errors.append(
                    f"min prompt_tokens={min_prompt_toks} < min_expected_tokens={min_expected_tokens} (stub prompt bug)"
                )
    elif min_expected_tokens is not None:
        assertions_run += 1
        errors.append("min_expected_tokens provided without prompt_token_counts")

    golden_passed = 0
    if scorer_fn is not None:
        assertions_run += 1
        cases = list(golden_cases) if golden_cases is not None else []
        if not cases:
            errors.append("scorer_fn provided without golden_cases self-tests")
        for idx, (sample_in, expected_out) in enumerate(cases):
            try:
                got = scorer_fn(sample_in)
            except Exception as exc:
                errors.append(f"golden case #{idx} raised {type(exc).__name__}: {exc}")
                continue
            if got != expected_out:
                errors.append(
                    f"golden case #{idx} mismatch: got={got!r}, expected={expected_out!r} for {sample_in[:60]!r}"
                )
            else:
                golden_passed += 1
        if forbid_empty_pass:
            try:
                empty_res = scorer_fn("")
                empty_failed = False
                if empty_res is True:
                    empty_failed = True
                elif isinstance(empty_res, (int, float)) and not isinstance(empty_res, bool):
                    if not math.isfinite(empty_res) or empty_res > 0.0:
                        empty_failed = True
                elif isinstance(empty_res, dict):
                    if empty_res.get("pass") is True:
                        empty_failed = True
                    else:
                        for num_key in ("score", "reward"):
                            nv = empty_res.get(num_key)
                            if (
                                isinstance(nv, (int, float))
                                and not isinstance(nv, bool)
                                and (not math.isfinite(nv) or nv > 0.0)
                            ):
                                empty_failed = True
                                break
                if empty_failed:
                    errors.append(f"scorer_fn('') falsely passed empty string: {empty_res!r}")
            except Exception as exc:
                errors.append(f"scorer_fn('') raised {type(exc).__name__}: {exc}")

    loaded_leak_texts: list[str] = list(eval_texts) if eval_texts is not None else []
    if eval_texts is not None and not loaded_leak_texts:
        assertions_run += 1
        errors.append("eval_texts is empty (silent empty leak check)")

    if leak_files is not None:
        assertions_run += 1
        if not leak_files:
            errors.append("leak_files is empty (silent empty leak check)")
        for lf in leak_files:
            p = Path(lf)
            if not p.is_file():
                errors.append(f"leak_file missing: {p}")
                continue
            lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                errors.append(f"leak_file has 0 rows (silent empty leak check): {p}")
                continue
            loaded_leak_texts.extend(lines)

    overlap_hits = 0
    if train_texts is not None:
        if len(train_texts) == 0:
            assertions_run += 1
            errors.append("train_texts is empty (silent empty leak check)")
        elif loaded_leak_texts:
            assertions_run += 1
            eval_exact = {t.strip() for t in loaded_leak_texts if t.strip()}
            eval_ngrams: set[tuple[str, ...]] = set()
            for t in loaded_leak_texts:
                eval_ngrams.update(_word_ngrams(t, ngram_size))
            for idx, tr in enumerate(train_texts):
                if tr.strip() in eval_exact:
                    overlap_hits += 1
                    errors.append(f"train_texts[{idx}] has exact train-vs-eval overlap")
                    break
                if eval_ngrams and (_word_ngrams(tr, ngram_size) & eval_ngrams):
                    overlap_hits += 1
                    errors.append(f"train_texts[{idx}] has stride-1 {ngram_size}-gram train-vs-eval leak")
                    break

    if grader_sha is not None or baseline_grader_sha is not None:
        assertions_run += 1
        if grader_sha is None or baseline_grader_sha is None:
            errors.append("both grader_sha and baseline_grader_sha must be provided together")
        elif grader_sha != baseline_grader_sha:
            errors.append(f"grader_sha={grader_sha!r} != baseline_grader_sha={baseline_grader_sha!r}")

    if max_duplicate_ratio is not None:
        assertions_run += 1
        if not train_texts:
            errors.append("max_duplicate_ratio requires non-empty train_texts")
        else:
            dup_ratio = 1.0 - (len(set(train_texts)) / len(train_texts))
            if dup_ratio > max_duplicate_ratio:
                errors.append(
                    f"target duplicate ratio={dup_ratio:.3f} exceeds max_duplicate_ratio={max_duplicate_ratio:.3f}"
                )

    if assertions_run == 0:
        errors.append("no checkable inputs provided to check_eval_harness (refusing vacuous pass)")

    details = {
        "min_prompt_tokens": min_prompt_toks,
        "golden_passed": golden_passed,
        "overlap_hits": overlap_hits,
        "assertions_run": assertions_run,
    }
    return _finalize(session, "G6", "check_eval_harness", errors, details)


# ---------------------------------------------------------------------------
# G7: Remote Bundle, Pod/Spend Cap, Tar UID=0, HF_HOME & Isolated Import Guard
# ---------------------------------------------------------------------------
def _safe_extract_tar(tf: tarfile.TarFile, dest: str) -> None:
    """Safely extract tar archive across Python <3.12 and >=3.12 without path traversal or links."""
    dest_root = Path(dest).resolve()
    for m in tf.getmembers():
        if m.issym() or m.islnk() or m.isdev():
            raise ValueError(f"unsafe tar member (link/device): {m.name!r}")
        target = (dest_root / m.name).resolve()
        if target != dest_root and dest_root not in target.parents:
            raise ValueError(f"unsafe tar path traversal member: {m.name!r}")
    if "filter" in inspect.signature(tf.extractall).parameters:
        tf.extractall(dest, filter="data")
    else:
        tf.extractall(dest)


def check_remote_bundle_and_env(
    *,
    max_pods_per_stage: int | None = None,
    pods_launched_in_stage: int = 0,
    cumulative_spend_usd: float | None = None,
    spend_cap_usd: float | None = None,
    tar_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    require_hf_home: bool = False,
    hf_home_prefix: str | None = None,
    launch_script_text: str | None = None,
    bundle_entrypoint: str | None = None,
    run_isolated_import_check: bool = True,
    session: GuardSession | None = None,
) -> dict[str, Any]:
    """G7: Enforce MAX_PODS_PER_STAGE==1, spend cap, tar uid=0/gid=0, HF_HOME export, and isolated tempdir check.

    Trust boundary: When `bundle_entrypoint` is provided with `run_isolated_import_check=True`,
    this guard extracts the bundle archive into a temporary directory and imports the entrypoint
    module locally (`python -I`). Run it only on trusted locally-authored training bundles.
    """
    errors: list[str] = []
    assertions_run = 0

    if max_pods_per_stage is not None or pods_launched_in_stage != 0 or isinstance(pods_launched_in_stage, bool):
        assertions_run += 1
    if max_pods_per_stage is not None and (
        isinstance(max_pods_per_stage, bool) or not isinstance(max_pods_per_stage, int) or max_pods_per_stage != 1
    ):
        errors.append(f"MAX_PODS_PER_STAGE must be 1, got {max_pods_per_stage!r}")
    if (
        isinstance(pods_launched_in_stage, bool)
        or not isinstance(pods_launched_in_stage, int)
        or pods_launched_in_stage < 0
    ):
        errors.append(
            f"pods_launched_in_stage must be a non-negative integer, got {pods_launched_in_stage!r}"
        )
    elif pods_launched_in_stage >= 1 and (
        max_pods_per_stage is None
        or isinstance(max_pods_per_stage, bool)
        or not isinstance(max_pods_per_stage, int)
        or pods_launched_in_stage >= max_pods_per_stage
    ):
        errors.append(
            f"pods_launched_in_stage={pods_launched_in_stage} reached limit {max_pods_per_stage or 1}"
        )

    if cumulative_spend_usd is not None or spend_cap_usd is not None:
        assertions_run += 1
        if cumulative_spend_usd is None or spend_cap_usd is None:
            errors.append(
                f"both cumulative_spend_usd and spend_cap_usd must be provided together "
                f"(got cumulative_spend_usd={cumulative_spend_usd!r}, spend_cap_usd={spend_cap_usd!r})"
            )
        elif not math.isfinite(spend_cap_usd) or spend_cap_usd <= 0.0:
            errors.append(f"cumulative spend_cap_usd must be finite and > 0, got {spend_cap_usd!r}")
        elif (
            not math.isfinite(cumulative_spend_usd)
            or cumulative_spend_usd < 0.0
            or cumulative_spend_usd >= spend_cap_usd
        ):
            errors.append(
                f"cumulative_spend_usd={cumulative_spend_usd} reached/exceeds spend_cap_usd={spend_cap_usd}"
            )

    if require_hf_home:
        assertions_run += 1
        if env is None:
            errors.append("require_hf_home=True requires env mapping")
        else:
            hf_home = env.get("HF_HOME", "").strip()
            if not hf_home:
                errors.append("HF_HOME is missing or empty in environment")
            elif hf_home_prefix and not hf_home.startswith(hf_home_prefix):
                errors.append(f"HF_HOME={hf_home!r} does not start with {hf_home_prefix!r}")

    if launch_script_text is not None:
        assertions_run += 1
        for m in re.finditer(r"pkill\s+-f\s+([^\n;|&]+)", launch_script_text):
            pat_arg = m.group(1).strip()
            if len(pat_arg) >= 2 and pat_arg[0] == pat_arg[-1] and pat_arg[0] in ("'", '"'):
                pat_arg = pat_arg[1:-1].strip()
            if not re.search(r"\[[^\]]+\]", pat_arg):
                errors.append(
                    f"launch script uses bare `pkill -f` without `[x]` self-match guard: {m.group(0).strip()!r}"
                )
                break
        if "HF_HOME" in launch_script_text:
            outside_subshell = re.sub(r"\([^)]*\)", "", launch_script_text, flags=re.DOTALL)
            if not re.search(r"^\s*export\s+HF_HOME=", outside_subshell, flags=re.MULTILINE):
                errors.append("HF_HOME is only set inside a subshell (not exported in outer launcher)")

    tar_members_checked = 0
    py_files_checked = 0
    if tar_path is not None:
        assertions_run += 1
        tp = Path(tar_path)
        if not tp.is_file():
            errors.append(f"tar_path does not exist: {tp}")
        else:
            try:
                with tarfile.open(tp, "r:*") as tf:
                    members = tf.getmembers()
                    tar_members_checked = len(members)
                    if not members or not any(m.isfile() for m in members):
                        errors.append(f"tar archive is empty (contains 0 files): {tp}")
                    bad_owners = [
                        (m.name, m.uid, m.gid) for m in members if m.uid != 0 or m.gid != 0
                    ]
                    if bad_owners:
                        errors.append(
                            f"tar archive has non-root uid/gid entries (container volume chown rc=2): {bad_owners[:5]}"
                        )
                    if run_isolated_import_check and members:
                        with tempfile.TemporaryDirectory(prefix="rl_guard_bundle_") as tmpdir:
                            try:
                                _safe_extract_tar(tf, tmpdir)
                            except (OSError, ValueError, tarfile.TarError) as exc:
                                errors.append(f"bundle tar extraction failed: {exc}")
                            else:
                                tmp_root = Path(tmpdir)
                                for py_file in sorted(tmp_root.rglob("*.py")):
                                    py_files_checked += 1
                                    try:
                                        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                                    except SyntaxError as exc:
                                        errors.append(
                                            f"bundle syntax error in {py_file.relative_to(tmp_root)}:{exc.lineno}: {exc.msg}"
                                        )
                                if bundle_entrypoint is not None:
                                    tmp_root_res = tmp_root.resolve()
                                    ep_path = (tmp_root_res / bundle_entrypoint).resolve()
                                    if not ep_path.is_relative_to(tmp_root_res):
                                        errors.append(
                                            f"bundle_entrypoint escapes extraction directory: {bundle_entrypoint!r}"
                                        )
                                    elif not ep_path.is_file():
                                        errors.append(f"bundle_entrypoint missing from tar: {bundle_entrypoint}")
                                    else:
                                        rel_ep = ep_path.relative_to(tmp_root_res).as_posix()
                                        mod_name = (
                                            rel_ep[:-3].replace("/", ".")
                                            if rel_ep.endswith(".py")
                                            else rel_ep
                                        )
                                        clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
                                        proc = subprocess.run(
                                            [
                                                sys.executable,
                                                "-I",
                                                "-c",
                                                f"import sys; sys.path.insert(0, {tmpdir!r}); import importlib; importlib.import_module({mod_name!r})",
                                            ],
                                            cwd=tmpdir,
                                            env=clean_env,
                                            capture_output=True,
                                            text=True,
                                            timeout=15,
                                        )
                                        if proc.returncode != 0:
                                            err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
                                            errors.append(
                                                f"isolated bundle import failed for {bundle_entrypoint}: {' | '.join(err_tail)}"
                                            )
            except (OSError, tarfile.TarError) as exc:
                errors.append(f"failed to read tar archive {tp}: {exc}")

    if assertions_run == 0:
        errors.append("no checkable inputs provided to check_remote_bundle_and_env (refusing vacuous pass)")

    details = {
        "max_pods_per_stage": max_pods_per_stage,
        "cumulative_spend_usd": cumulative_spend_usd,
        "spend_cap_usd": spend_cap_usd,
        "tar_members_checked": tar_members_checked,
        "py_files_checked": py_files_checked,
        "assertions_run": assertions_run,
    }
    return _finalize(session, "G7", "check_remote_bundle_and_env", errors, details)


# ---------------------------------------------------------------------------
# G8: Merge Weight Retention & Export Parity Guard
# ---------------------------------------------------------------------------
def _as_flat_numpy_f64(obj: Any) -> Any | None:
    """Return a 1-D float64 NumPy view/array for NumPy/Torch tensor inputs without Python list allocation."""
    if not (hasattr(obj, "dtype") or hasattr(obj, "detach")):
        return None
    try:
        import numpy as np  # type: ignore
    except ImportError:
        return None
    cur = obj
    if hasattr(cur, "detach"):
        cur = cur.detach()
    if hasattr(cur, "cpu"):
        cur = cur.cpu()
    if hasattr(cur, "numpy") and not isinstance(cur, np.ndarray):
        if hasattr(cur, "dtype") and "bool" in str(cur.dtype).lower():
            raise TypeError(f"expected float tensor, got bool dtype {cur.dtype!r}")
        if hasattr(cur, "float"):
            cur = cur.float()
        cur = cur.numpy()
    if not isinstance(cur, np.ndarray):
        return None
    if cur.dtype == np.bool_:
        raise TypeError("expected float array, got bool ndarray")
    return cur.reshape(-1)


def _compute_proj_kept(base_w: Any, merged_w: Any, delta_w: Any) -> float:
    b_np = _as_flat_numpy_f64(base_w)
    m_np = _as_flat_numpy_f64(merged_w)
    d_np = _as_flat_numpy_f64(delta_w)
    if b_np is not None and m_np is not None and d_np is not None:
        import numpy as np  # type: ignore

        n = int(d_np.size)
        if not (int(b_np.size) == int(m_np.size) == n) or n == 0:
            raise RLGuardError(
                f"weight shape mismatch: base={int(b_np.size)}, merged={int(m_np.size)}, delta={n}"
            )
        # Chunked float64 inner products avoid OOM on lm_head-scale tensors and avoid (m-b) cancellation.
        chunk = 1_048_576
        num = 0.0
        denom = 0.0
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            bc = np.asarray(b_np[start:end], dtype=np.float64)
            mc = np.asarray(m_np[start:end], dtype=np.float64)
            dc = np.asarray(d_np[start:end], dtype=np.float64)
            denom += float(np.dot(dc, dc))
            num += float(np.dot(mc - bc, dc))
        if denom <= 0.0 or not math.isfinite(denom):
            raise RLGuardError(f"delta_w has zero or non-finite squared norm: {denom}")
        return num / denom

    b = _to_float_list(base_w)
    m = _to_float_list(merged_w)
    d = _to_float_list(delta_w)
    if not (len(b) == len(m) == len(d)) or not d:
        raise RLGuardError(f"weight shape mismatch: base={len(b)}, merged={len(m)}, delta={len(d)}")
    denom = sum(x * x for x in d)
    if denom <= 0.0 or not math.isfinite(denom):
        raise RLGuardError(f"delta_w has zero or non-finite squared norm: {denom}")
    num = sum((mi - bi) * di for bi, mi, di in zip(b, m, d))
    return num / denom


def check_merge_retention(
    *,
    base_weights: Any = None,
    merged_weights: Any = None,
    delta_weights: Any = None,
    proj_kept: float | None = None,
    min_retention: float = 0.90,
    max_retention: float | None = 1.10,
    merge_scale: float = 1.0,
    reference_outputs: Any = None,
    exported_outputs: Any = None,
    max_abs_diff: float | None = None,
    max_allowed_diff: float = 1e-4,
    expected_tensor_count: int | None = None,
    actual_tensor_count: int | None = None,
    adapter_config: Mapping[str, Any] | str | Path | None = None,
    session: GuardSession | None = None,
) -> dict[str, Any]:
    """G8: Assert proj_kept / merge_scale in [min_retention, max_retention], export parity, tensor count, and valid adapter_config."""
    errors: list[str] = []
    assertions_run = 0
    min_proj: float | None = None

    if not math.isfinite(merge_scale) or merge_scale <= 0.0:
        errors.append(f"merge_scale must be finite and > 0, got {merge_scale!r}")
        merge_scale = 1.0

    def _check_proj_bounds(label: str, pk: float) -> None:
        if not math.isfinite(pk):
            errors.append(f"{label} is non-finite: {pk}")
            return
        eff_pk = pk / merge_scale
        scale_note = f" (scaled={eff_pk:.4f} at merge_scale={merge_scale:.4g})" if merge_scale != 1.0 else ""
        if eff_pk < min_retention:
            errors.append(
                f"merge retention {label}={pk:.4f} < min_retention={min_retention:.4f}{scale_note} "
                "(quant/BF16 grid-lock erasure)"
            )
        elif max_retention is not None and eff_pk > max_retention:
            errors.append(
                f"merge retention {label}={pk:.4f} > max_retention={max_retention:.4f}{scale_note} "
                "(merge overshoot)"
            )

    seen_projs: list[float] = []
    if proj_kept is not None:
        assertions_run += 1
        if isinstance(proj_kept, bool) or not isinstance(proj_kept, (int, float)) or not math.isfinite(proj_kept):
            errors.append(f"proj_kept is non-finite: {proj_kept}")
        else:
            pk_val = float(proj_kept)
            seen_projs.append(pk_val)
            _check_proj_bounds("proj_kept", pk_val)

    if base_weights is not None or merged_weights is not None or delta_weights is not None:
        assertions_run += 1
        if base_weights is None or merged_weights is None or delta_weights is None:
            errors.append("base_weights, merged_weights, and delta_weights must all be provided together")
        elif isinstance(base_weights, Mapping):
            if not isinstance(merged_weights, Mapping) or not isinstance(delta_weights, Mapping):
                errors.append("base_weights, merged_weights, and delta_weights must all be mappings")
            else:
                keys = sorted(delta_weights.keys())
                if not keys:
                    errors.append("delta_weights mapping is empty")
                for k in keys:
                    if k not in base_weights:
                        errors.append(f"tensor {k!r} missing from base_weights")
                        continue
                    if k not in merged_weights:
                        errors.append(f"tensor {k!r} missing from merged_weights")
                        continue
                    try:
                        pk = _compute_proj_kept(base_weights[k], merged_weights[k], delta_weights[k])
                    except (RLGuardError, ValueError, TypeError) as exc:
                        errors.append(f"tensor {k!r}: {exc}")
                        continue
                    seen_projs.append(pk)
                    _check_proj_bounds(f"tensor {k!r} proj_kept", pk)
        else:
            try:
                pk = _compute_proj_kept(base_weights, merged_weights, delta_weights)
            except (RLGuardError, ValueError, TypeError) as exc:
                errors.append(str(exc))
            else:
                seen_projs.append(pk)
                _check_proj_bounds("proj_kept", pk)

    min_proj = min(seen_projs) if seen_projs else None

    computed_diff = max_abs_diff
    if reference_outputs is not None or exported_outputs is not None:
        assertions_run += 1
        if reference_outputs is None or exported_outputs is None:
            errors.append("both reference_outputs and exported_outputs must be provided together")
        else:
            ref_v = _to_float_list(reference_outputs)
            exp_v = _to_float_list(exported_outputs)
            if len(ref_v) != len(exp_v) or not ref_v:
                errors.append(f"export output len {len(exp_v)} != reference len {len(ref_v)}")
            elif any(not math.isfinite(x) for x in ref_v + exp_v):
                errors.append("non-finite values in reference/exported outputs")
            else:
                computed_diff = max((abs(a - b) for a, b in zip(ref_v, exp_v)), default=0.0)
    elif max_abs_diff is not None:
        assertions_run += 1

    if computed_diff is not None:
        if (
            isinstance(computed_diff, bool)
            or not isinstance(computed_diff, (int, float))
            or not math.isfinite(float(computed_diff))
            or float(computed_diff) < 0.0
        ):
            errors.append(
                f"export parity max_abs_diff={computed_diff!r} must be a finite non-negative float"
            )
        elif float(computed_diff) > max_allowed_diff:
            errors.append(
                f"export parity max_abs_diff={float(computed_diff):.3e} > max_allowed_diff={max_allowed_diff:.3e}"
            )

    if expected_tensor_count is not None or actual_tensor_count is not None:
        assertions_run += 1
        if expected_tensor_count is None or actual_tensor_count is None:
            errors.append("both expected_tensor_count and actual_tensor_count must be provided together")
        elif actual_tensor_count != expected_tensor_count:
            errors.append(
                f"export tensor count mismatch: actual={actual_tensor_count} != expected={expected_tensor_count}"
            )

    if adapter_config is not None:
        assertions_run += 1
        try:
            cfg = (
                json.loads(Path(adapter_config).read_text(encoding="utf-8"))
                if isinstance(adapter_config, (str, Path))
                else dict(adapter_config)
            )
            if not isinstance(cfg, Mapping):
                raise TypeError(f"adapter_config must be a JSON object, got {type(cfg).__name__}")
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            errors.append(f"failed to load adapter_config: {exc}")
        else:
            base_model = cfg.get("base_model_name_or_path")
            if not isinstance(base_model, str) or not base_model.strip():
                errors.append(f"adapter_config.json has null/empty base_model_name_or_path: {base_model!r}")

    if assertions_run == 0:
        errors.append("no checkable inputs provided to check_merge_retention (refusing vacuous pass)")

    details = {
        "min_proj_kept": min_proj,
        "merge_scale": merge_scale,
        "max_abs_diff": computed_diff,
        "actual_tensor_count": actual_tensor_count,
        "assertions_run": assertions_run,
    }
    return _finalize(session, "G8", "check_merge_retention", errors, details)


# ---------------------------------------------------------------------------
# G9: Isolated Canvas-Only WebGL Visual Guard (web_guard:isolated_canvas)
# ---------------------------------------------------------------------------
def check_webgl_canvas_nonblank(
    *,
    html_text: str,
    canvas_rgb_std: float,
    canvas_unique_colors: int,
    non_canvas_hidden: bool = True,
    js_errors: Sequence[str] = (),
    min_std: float = 4.0,
    min_unique_colors: int = 16,
    session: GuardSession | None = None,
) -> dict[str, Any]:
    """G9 (web_guard:isolated_canvas): Assert complete HTML, 0 JS errors, and non-blank isolated WebGL canvas."""
    errors: list[str] = []
    if "</html>" not in html_text.lower():
        errors.append("HTML is truncated (missing </html>)")
    if js_errors:
        errors.append(f"uncaught JS page errors: {list(js_errors)[:3]}")
    if not non_canvas_hidden:
        errors.append("non-canvas DOM HUD was not hidden before measuring canvas entropy")
    if (
        isinstance(canvas_rgb_std, bool)
        or not isinstance(canvas_rgb_std, (int, float))
        or not math.isfinite(float(canvas_rgb_std))
        or float(canvas_rgb_std) < min_std
    ):
        errors.append(
            f"isolated canvas RGB std={canvas_rgb_std!r} < min_std={min_std:.2f} (blank canvas / non-finite)"
        )
    if (
        isinstance(canvas_unique_colors, bool)
        or not isinstance(canvas_unique_colors, (int, float))
        or not math.isfinite(float(canvas_unique_colors))
        or float(canvas_unique_colors) < min_unique_colors
    ):
        errors.append(
            f"isolated canvas unique_colors={canvas_unique_colors!r} < min_unique_colors={min_unique_colors}"
        )
    details = {
        "canvas_rgb_std": canvas_rgb_std,
        "canvas_unique_colors": canvas_unique_colors,
        "non_canvas_hidden": non_canvas_hidden,
    }
    return _finalize(session, "G9", "web_guard:isolated_canvas", errors, details)


GUARD_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "check_batch_masks": check_batch_masks,
    "check_advantage_and_replay": check_advantage_and_replay,
    "check_model_state_and_device": check_model_state_and_device,
    "check_rollout_diversity": check_rollout_diversity,
    "check_kill_gate_and_resume": check_kill_gate_and_resume,
    "check_eval_harness": check_eval_harness,
    "check_remote_bundle_and_env": check_remote_bundle_and_env,
    "check_merge_retention": check_merge_retention,
    "web_guard:isolated_canvas": check_webgl_canvas_nonblank,
}


# ---------------------------------------------------------------------------
# Ledger Verifier CLI (--verify-ledger)
# ---------------------------------------------------------------------------
def _extract_test_functions(tests_path: Path) -> set[str]:
    if not tests_path.is_file():
        return set()
    tree = ast.parse(tests_path.read_text(encoding="utf-8"), filename=str(tests_path))
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
    }


def verify_ledger(
    ledger_path: str | Path = DEFAULT_LEDGER_PATH,
    tests_path: str | Path = DEFAULT_TESTS_PATH,
) -> tuple[bool, dict[str, Any], list[str]]:
    """Validate reference/bugs.jsonl schema, live guard callables, and matching regression test IDs."""
    lp = Path(ledger_path)
    tp = Path(tests_path)
    errors: list[str] = []

    if not lp.is_file():
        return False, {}, [f"ledger file not found: {lp}"]

    test_fns = _extract_test_functions(tp)
    if not test_fns:
        errors.append(f"no test_* functions found in {tp}")

    seen_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(lp.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_no}: invalid JSON: {exc}")
            continue
        if not isinstance(row, dict):
            errors.append(f"line {line_no}: row is not a JSON object")
            continue

        missing = [k for k in REQUIRED_LEDGER_FIELDS if k not in row]
        if missing:
            errors.append(f"line {line_no}: missing required keys {missing}")
            continue

        rid = row["id"]
        if not isinstance(rid, str) or not re.fullmatch(r"RLB-\d{3,}", rid):
            errors.append(f"line {line_no}: invalid id {rid!r}")
        elif rid in seen_ids:
            errors.append(f"line {line_no}: duplicate id {rid!r}")
        else:
            seen_ids.add(rid)

        if not isinstance(row["one_liner"], bool):
            errors.append(f"{rid}: one_liner must be bool, got {type(row['one_liner']).__name__}")
        if row["slipped_reviewer"] not in VALID_SLIPPED_VALUES:
            errors.append(f"{rid}: invalid slipped_reviewer={row['slipped_reviewer']!r}")
        for str_k in ("date", "project", "bug_class", "symptom", "check_fn", "cookbook_ref"):
            if not isinstance(row[str_k], str) or not row[str_k].strip():
                errors.append(f"{rid}: field {str_k!r} must be a non-empty string")
        if not isinstance(row["test_id"], str):
            errors.append(f"{rid}: field 'test_id' must be a string")

        cfn = row["check_fn"]
        tid = row["test_id"]
        if isinstance(cfn, str):
            if cfn.startswith("UNCHECKABLE:"):
                if not cfn.split(":", 1)[1].strip():
                    errors.append(f"{rid}: UNCHECKABLE entry must include a reason after ':'")
            else:
                if cfn not in GUARD_REGISTRY:
                    errors.append(f"{rid}: check_fn {cfn!r} does not exist in rl_runtime_guard.py")
                if not isinstance(tid, str) or not tid.strip():
                    errors.append(f"{rid}: checkable bug missing test_id")
                elif tid not in test_fns:
                    errors.append(f"{rid}: test_id {tid!r} not found in {tp.name}")

        rows.append(row)

    if not rows:
        errors.append("ledger contains 0 bug rows")

    def _is_checkable(r: Mapping[str, Any]) -> bool:
        fn = r.get("check_fn")
        return isinstance(fn, str) and bool(fn.strip()) and not fn.startswith("UNCHECKABLE:")

    total = len(rows)
    checkable_rows = [r for r in rows if _is_checkable(r)]
    slipped_rows = [r for r in rows if r.get("slipped_reviewer") == "yes"]
    slipped_covered = [r for r in slipped_rows if _is_checkable(r)]
    one_liners = [r for r in rows if r.get("one_liner") is True]

    by_guard: dict[str, int] = {}
    for r in rows:
        fn = r.get("check_fn")
        key = "UNCHECKABLE" if (not isinstance(fn, str) or fn.startswith("UNCHECKABLE:")) else fn
        by_guard[key] = by_guard.get(key, 0) + 1

    stats = {
        "total": total,
        "checkable": len(checkable_rows),
        "uncheckable": total - len(checkable_rows),
        "checkable_pct": round(100.0 * len(checkable_rows) / total, 1) if total else 0.0,
        "one_liners": len(one_liners),
        "reviewer_slips_total": len(slipped_rows),
        "reviewer_slips_covered": len(slipped_covered),
        "reviewer_slips_pct": (
            round(100.0 * len(slipped_covered) / len(slipped_rows), 1) if slipped_rows else 0.0
        ),
        "by_guard": dict(sorted(by_guard.items())),
    }
    return len(errors) == 0, stats, errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cold-Serve Labs RL Cookbook runtime guard & structured bug-ledger verifier"
    )
    parser.add_argument(
        "--verify-ledger",
        nargs="?",
        const="__DEFAULT__",
        default=None,
        metavar="LEDGER_PATH",
        help=(
            "Validate reference/bugs.jsonl schema and verify check_fn callable + test_id symbol registration "
            "(run verify_pipeline.py --self-test and pytest to execute planted-bug replays)"
        ),
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=DEFAULT_LEDGER_PATH,
        help=f"Path to bugs.jsonl (default: {DEFAULT_LEDGER_PATH})",
    )
    parser.add_argument(
        "--tests",
        type=Path,
        default=DEFAULT_TESTS_PATH,
        help=f"Path to test_rl_runtime_guard.py (default: {DEFAULT_TESTS_PATH})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print verification report as JSON",
    )
    args = parser.parse_args(argv)

    if args.verify_ledger is None:
        parser.print_help()
        return 0

    ledger_path = args.ledger if args.verify_ledger == "__DEFAULT__" else Path(args.verify_ledger)
    ok, stats, errors = verify_ledger(ledger_path, args.tests)
    if args.json:
        print(json.dumps({"ok": ok, "stats": stats, "errors": errors}, indent=2))
    else:
        status = "PASS" if ok else "FAIL"
        print(
            f"[rl_runtime_guard --verify-ledger] {status} (symbol/test registration audit) | "
            f"checkable={stats.get('checkable', 0)}/{stats.get('total', 0)} "
            f"({stats.get('checkable_pct', 0.0)}%) | "
            f"reviewer_slips_covered={stats.get('reviewer_slips_covered', 0)}/"
            f"{stats.get('reviewer_slips_total', 0)} ({stats.get('reviewer_slips_pct', 0.0)}%) | "
            f"one_liners={stats.get('one_liners', 0)}/{stats.get('total', 0)}"
        )
        for guard_name, cnt in stats.get("by_guard", {}).items():
            print(f"  - {guard_name}: {cnt}")
        if errors:
            print(f"Errors ({len(errors)}):", file=sys.stderr)
            for err in errors:
                print(f"  * {err}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
