#!/usr/bin/env python3
"""Zero-dependency run telemetry inspector, LOOK rollout sampler, and scoped kill-rule evaluator.

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).

Reads `metrics.jsonl` + optional `rollouts.jsonl`, summarizes all 4 telemetry groups
(Outcome, Behavior, Optimizer, Train-Infer Consistency), samples `k` random decoded
`(prompt, completion, reward)` triples (`LOOK`), and evaluates scoped predicates from
`reference/kill_rules.yaml` with exact `playbooks/triage/T*.md` recovery links.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import rlc  # noqa: E402
import verify_pipeline as _vp  # noqa: E402

REPO_ROOT = _SCRIPTS_DIR.parent
DEFAULT_KILL_RULES_PATH = REPO_ROOT / "reference" / "kill_rules.yaml"

ALLOWED_MODES: frozenset[str] = frozenset(
    {"standard", "reasoning_efficiency", "tool_use", "thinking_off"}
)

ALLOWED_OPS: frozenset[str] = frozenset(
    {
        "gt",
        "gte",
        "lt",
        "lte",
        "eq",
        "ne",
        "delta_pct_drop_gt",
        "ratio_to_baseline_gt",
        "streak_gt",
        "streak_lt",
    }
)

DEFAULT_RATIO_ABS_FLOOR = 0.02

TELEMETRY_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Outcome", ("reward_mean", "reward_std", "pass_rate", "loss", "slop_audit_gap")),
    (
        "Behavior",
        (
            "entropy",
            "response_len_mean",
            "response_len_p95",
            "trunc_rate",
            "format_valid_rate",
            "think_rate",
            "loop_rate",
        ),
    ),
    (
        "Optimizer",
        (
            "grad_norm",
            "clip_frac",
            "pg_loss",
            "kl_loss",
            "kl_div",
            "lr",
            "rel_weight_delta",
            "offtarget_vocab_energy",
        ),
    ),
    (
        "Train-Infer Consistency",
        ("lp_gap_max", "lp_gap_mean", "is_ratio_max", "is_ratio_p99", "proj_kept"),
    ),
)

ALL_TRACKED_METRICS: frozenset[str] = frozenset(
    m for _, fields in TELEMETRY_GROUPS for m in fields
)

# Rollout-generation metrics that are not emitted during offline SFT/DPO/FTPO/DISTILL TRAIN
# loops; rules on these metrics still evaluate if logged (and remain required on EVAL or online RL).
OFFLINE_TRAIN_OBJECTIVES: frozenset[str] = frozenset({"SFT", "DPO", "FTPO", "DISTILL"})
ROLLOUT_ONLY_METRICS: frozenset[str] = frozenset(
    {"loop_rate", "response_len_mean", "think_rate", "format_valid_rate", "trunc_rate"}
)


class ScopeEnumError(ValueError):
    """Raised when --arch, --obj, or --stage contains an unknown canonical enum token."""


def _validate_scope_enum(value: str | None, valid: frozenset[str], field: str) -> str:
    """Validate comma-separated scope enum tokens against canonical `rlc.VALID_*` sets."""
    if value is None:
        return "ALL"
    tokens = [tok.strip().upper() for tok in str(value).split(",") if tok.strip()]
    if not tokens:
        raise ScopeEnumError(
            f"Empty {field!r} scope; allowed values: {', '.join(sorted(valid))}"
        )
    invalid = [tok for tok in tokens if tok not in valid]
    if invalid:
        raise ScopeEnumError(
            f"Unknown {field} enum value(s) {invalid!r}; allowed values: {', '.join(sorted(valid))}"
        )
    return ",".join(tokens)


def _validate_mode(mode: str | None) -> str | None:
    if mode is None:
        return None
    norm = str(mode).strip().lower()
    if not norm:
        return None
    if norm == "default":
        return "standard"
    if norm == "efficiency":
        raise ValueError(
            "Invalid mode 'efficiency' (use canonical 'reasoning_efficiency'); "
            f"allowed modes: {', '.join(sorted(ALLOWED_MODES))}"
        )
    if norm not in ALLOWED_MODES:
        raise ValueError(
            f"Unknown mode {mode!r}; allowed modes: {', '.join(sorted(ALLOWED_MODES))}"
        )
    return norm


def _parse_step(value: Any, *, field: str = "step") -> int:
    """Strictly parse a step integer, rejecting None, bool, float, and non-numeric strings."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"Invalid {field!r}: expected integer, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        raise ValueError(f"Invalid {field!r}: expected integer (not float), got {value!r}")
    if isinstance(value, str):
        s = value.strip()
        if s and (s.isdigit() or (len(s) > 1 and s[0] in "+-" and s[1:].isdigit())):
            return int(s)
    raise ValueError(f"Invalid {field!r}: expected integer, got {value!r}")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object")
        rows.append(obj)
    return rows


def _parse_numeric(value: Any) -> tuple[float | None, bool]:
    """Return `(float_val, is_non_finite_error)` where None means absent/null."""
    if value is None:
        return None, False
    if isinstance(value, bool):
        return None, True
    if isinstance(value, (int, float)):
        fv = float(value)
        if not math.isfinite(fv):
            return fv, True
        return fv, False
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
            return float(low), True
        try:
            fv = float(low)
            return fv, not math.isfinite(fv)
        except ValueError:
            return None, True
    return None, True


def summarize_telemetry(
    records: Sequence[Mapping[str, Any]],
    *,
    extra_numeric_keys: Iterable[str] = (),
) -> tuple[dict[str, dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    """Compute per-group statistics across all 4 telemetry groups and list non-finite anomalies.

    Only known numeric telemetry keys (`ALL_TRACKED_METRICS` plus `extra_numeric_keys` from
    loaded kill rules) are parsed as numbers; arbitrary non-numeric metadata keys (e.g.,
    `run_id`, `phase`, `git_sha`, `notes`) are ignored rather than triggering false aborts.
    """
    sorted_recs = sorted(records, key=lambda r: _parse_step(r.get("step")))
    groups_summary: dict[str, dict[str, dict[str, Any]]] = {}
    anomalies: list[dict[str, Any]] = []
    known_numeric_keys = ALL_TRACKED_METRICS | {str(k).strip() for k in extra_numeric_keys if str(k).strip()}

    for rec in sorted_recs:
        step = _parse_step(rec.get("step"))
        for k, v in rec.items():
            if k not in known_numeric_keys:
                continue
            _, bad = _parse_numeric(v)
            if bad:
                anomalies.append(
                    {
                        "step": step,
                        "metric": k,
                        "value": str(v),
                        "message": f"Non-finite or invalid numeric value for {k!r} at step {step}: {v!r}",
                    }
                )

    for group_name, metric_names in TELEMETRY_GROUPS:
        g_out: dict[str, dict[str, Any]] = {}
        for m in metric_names:
            series: list[tuple[int, float]] = []
            non_finite_cnt = 0
            for rec in sorted_recs:
                if m not in rec or rec[m] is None:
                    continue
                fv, bad = _parse_numeric(rec[m])
                if bad:
                    non_finite_cnt += 1
                elif fv is not None:
                    series.append((_parse_step(rec.get("step")), fv))
            if not series and non_finite_cnt == 0:
                continue
            vals = [v for _, v in series]
            first_v = vals[0] if vals else None
            last_v = vals[-1] if vals else None
            delta = (last_v - first_v) if (first_v is not None and last_v is not None) else None
            delta_pct = (
                (delta / abs(first_v))
                if (delta is not None and first_v is not None and abs(first_v) > 1e-12)
                else None
            )
            g_out[m] = {
                "count": len(vals),
                "first": first_v,
                "last": last_v,
                "min": min(vals) if vals else None,
                "max": max(vals) if vals else None,
                "mean": (sum(vals) / len(vals)) if vals else None,
                "delta": delta,
                "delta_pct": delta_pct,
                "non_finite_count": non_finite_cnt,
            }
        groups_summary[group_name] = g_out

    return groups_summary, anomalies


def _rule_in_scope(
    rule: Mapping[str, Any],
    *,
    arch: str,
    obj: str,
    stage: str,
    mode: str | None,
) -> bool:
    if str(rule.get("status", "active")).lower() != "active":
        return False
    r_arch = {x.upper() for x in rlc._normalize_scope_list(rule.get("arch"), "ALL")}
    r_obj = {x.upper() for x in rlc._normalize_scope_list(rule.get("obj"), "ALL")}
    r_stage = {x.upper() for x in rlc._normalize_scope_list(rule.get("stage"), "ALL")}

    q_arch = set(rlc._normalize_scope_list(arch, "ALL"))
    q_obj = set(rlc._normalize_scope_list(obj, "ALL"))
    q_stage = set(rlc._normalize_scope_list(stage, "ALL"))

    if "ALL" not in q_arch and "ALL" not in r_arch and not (q_arch & r_arch):
        return False
    if "ALL" not in q_obj and "ALL" not in r_obj and not (q_obj & r_obj):
        return False
    if "ALL" not in q_stage and "ALL" not in r_stage and not (q_stage & r_stage):
        return False
    excl = [str(m).strip().lower() for m in (rule.get("exclude_modes") or [])]
    if mode and mode.strip().lower() in excl:
        return False
    return True


def _compare(op: str, val: float, thresh: float) -> bool:
    if op == "gt":
        return val > thresh
    if op == "gte":
        return val >= thresh
    if op == "lt":
        return val < thresh
    if op == "lte":
        return val <= thresh
    if op == "eq":
        return val == thresh
    if op == "ne":
        return val != thresh
    raise ValueError(f"Unsupported scalar comparator: {op!r}")


def _find_breach_window(
    series: Sequence[tuple[int, float]],
    *,
    streak: int,
    min_steps: int = 1,
    min_step_number: int = 0,
    min_start_idx: int = 0,
    predicate: Callable[[float], bool],
) -> list[tuple[int, float]] | None:
    """Scan contiguous windows of length `streak` starting at >= `min_start_idx`, ending with
    observed point count >= `min_steps` and step number >= `min_step_number`.
    """
    if len(series) < streak or len(series) < min_steps:
        return None
    first_start = max(0, min_start_idx)
    for start in range(first_start, len(series) - streak + 1):
        if start + streak < min_steps:
            continue
        window = list(series[start : start + streak])
        if window[-1][0] < min_step_number:
            continue
        if all(predicate(v) for _, v in window):
            return window
    return None


def evaluate_kill_rules_detailed(
    records: Sequence[Mapping[str, Any]],
    kill_rules: Sequence[Mapping[str, Any]],
    *,
    arch: str = "ALL",
    obj: str = "ALL",
    stage: str = "TRAIN",
    mode: str | None = None,
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]], int]:
    """Evaluate all in-scope kill rules (NaN-safe, full-history streak scan, observed-count `min_steps`
    plus absolute `min_step_number`).

    Returns `(triggered, evaluated_rule_ids, rules_not_evaluated, in_scope_count)`.
    """
    norm_arch = _validate_scope_enum(arch, rlc.VALID_ARCHS, "arch")
    norm_obj = _validate_scope_enum(obj, rlc.VALID_OBJS, "obj")
    norm_stage = _validate_scope_enum(stage, rlc.VALID_STAGES, "stage")
    norm_mode = _validate_mode(mode)
    sorted_recs = sorted(records, key=lambda r: _parse_step(r.get("step")))
    max_step_all = max((_parse_step(r.get("step")) for r in sorted_recs), default=0)
    triggered: list[dict[str, Any]] = []
    evaluated_ids: list[str] = []
    not_evaluated: list[dict[str, Any]] = []
    in_scope_count = 0

    for rule in kill_rules:
        if not _rule_in_scope(rule, arch=norm_arch, obj=norm_obj, stage=norm_stage, mode=norm_mode):
            continue
        rid = str(rule.get("id", "KILL"))
        metric = str(rule.get("metric") or "").strip()
        op = str(rule.get("op") or "").strip()
        if not metric or not op or rule.get("threshold") is None:
            raise ValueError(
                f"Malformed kill rule {rid!r}: missing required metric, op, or threshold"
            )
        if op not in ALLOWED_OPS:
            raise ValueError(
                f"Unknown kill rule op {op!r} in rule {rid!r}; "
                f"allowed ops: {', '.join(sorted(ALLOWED_OPS))}"
            )
        in_scope_count += 1
        threshold = float(rule["threshold"])
        min_steps = max(
            1,
            _parse_step(
                rule.get("min_steps") if rule.get("min_steps") is not None else 1,
                field="min_steps",
            ),
        )
        min_step_number = max(
            0,
            _parse_step(
                rule.get("min_step_number") if rule.get("min_step_number") is not None else 0,
                field="min_step_number",
            ),
        )
        streak = max(
            1,
            _parse_step(
                rule.get("streak") if rule.get("streak") is not None else 1,
                field="streak",
            ),
        )
        severity = str(rule.get("severity") or "ABORT").upper()
        optional_metric = bool(rule.get("optional_metric", False)) or (
            norm_obj in OFFLINE_TRAIN_OBJECTIVES
            and norm_stage in ("TRAIN", "PREFLIGHT")
            and (bool(rule.get("offline_train_optional", False)) or metric in ROLLOUT_ONLY_METRICS)
        )

        series: list[tuple[int, float]] = []
        non_finite_hit: tuple[int, Any] | None = None
        for rec in sorted_recs:
            if metric not in rec or rec[metric] is None:
                continue
            step = _parse_step(rec.get("step"))
            fv, bad = _parse_numeric(rec[metric])
            if bad:
                non_finite_hit = (step, rec[metric])
                break
            if fv is not None:
                series.append((step, fv))

        if non_finite_hit is not None:
            evaluated_ids.append(rid)
            triggered.append(
                {
                    "id": rid,
                    "title": str(rule.get("title") or f"Non-finite {metric}"),
                    "severity": "ABORT",
                    "metric": metric,
                    "op": op,
                    "threshold": threshold,
                    "observed": str(non_finite_hit[1]),
                    "step": non_finite_hit[0],
                    "triage": str(rule.get("triage") or ""),
                    "recovery": str(rule.get("recovery") or ""),
                    "wrong_if": str(rule.get("wrong_if") or ""),
                    "reason": f"Fail-closed NaN/Inf on {metric} at step {non_finite_hit[0]}",
                }
            )
            continue

        if min_step_number > 0 and max_step_all < min_step_number:
            not_evaluated.append(
                {
                    "id": rid,
                    "metric": metric,
                    "severity": severity,
                    "optional_metric": optional_metric,
                    "reason": f"max_step={max_step_all} < min_step_number={min_step_number}",
                }
            )
            continue

        if not series:
            not_evaluated.append(
                {
                    "id": rid,
                    "metric": metric,
                    "severity": severity,
                    "optional_metric": optional_metric,
                    "reason": "metric_missing",
                }
            )
            continue

        max_step = series[-1][0]
        if min_step_number > 0 and max_step < min_step_number:
            not_evaluated.append(
                {
                    "id": rid,
                    "metric": metric,
                    "severity": severity,
                    "optional_metric": optional_metric,
                    "reason": f"max_step={max_step} < min_step_number={min_step_number}",
                }
            )
            continue

        if len(series) < min_steps:
            not_evaluated.append(
                {
                    "id": rid,
                    "metric": metric,
                    "severity": severity,
                    "optional_metric": optional_metric,
                    "reason": f"logged_points={len(series)} < min_steps={min_steps}",
                }
            )
            continue

        if len(series) < streak:
            not_evaluated.append(
                {
                    "id": rid,
                    "metric": metric,
                    "severity": severity,
                    "optional_metric": optional_metric,
                    "reason": f"logged_points={len(series)} < streak={streak}",
                }
            )
            continue

        if op == "delta_pct_drop_gt" and series[0][1] <= 0.0:
            not_evaluated.append(
                {
                    "id": rid,
                    "metric": metric,
                    "severity": severity,
                    "optional_metric": optional_metric,
                    "reason": f"invalid_baseline (baseline={series[0][1]:.6g} <= 0)",
                }
            )
            continue

        ratio_baseline: float | None = None
        ratio_eff_baseline: float | None = None
        ratio_min_start_idx = 0
        if op == "ratio_to_baseline_gt":
            raw_warmup = rule.get("baseline_warmup_steps")
            warmup_skip = 1 if raw_warmup is None else max(0, int(raw_warmup))
            raw_bwin = rule.get("baseline_window")
            bwin = 3 if raw_bwin is None else max(1, int(raw_bwin))
            min_bwin = min(2, bwin)
            if warmup_skip > 0 and len(series) >= warmup_skip + min_bwin + streak:
                win_len = min(bwin, max(min_bwin, len(series) - warmup_skip - streak))
                baseline_vals = [v for _, v in series[warmup_skip : warmup_skip + win_len]]
                ratio_baseline = float(statistics.median(baseline_vals))
                ratio_min_start_idx = warmup_skip
            else:
                ratio_baseline = series[0][1]
                ratio_min_start_idx = 0
            raw_abs_floor = rule.get("abs_floor")
            abs_floor = DEFAULT_RATIO_ABS_FLOOR if raw_abs_floor is None else float(raw_abs_floor)
            ratio_eff_baseline = max(ratio_baseline, abs_floor)
            if ratio_eff_baseline <= 0.0:
                not_evaluated.append(
                    {
                        "id": rid,
                        "metric": metric,
                        "severity": severity,
                        "optional_metric": optional_metric,
                        "reason": f"invalid_baseline (eff_baseline={ratio_eff_baseline:.6g} <= 0)",
                    }
                )
                continue

        evaluated_ids.append(rid)
        fired = False
        observed_val: float = series[-1][1]
        fired_step: int = series[-1][0]
        reason = ""

        if op in ("gt", "gte", "lt", "lte", "eq", "ne"):
            win = _find_breach_window(
                series,
                streak=streak,
                min_steps=min_steps,
                min_step_number=min_step_number,
                predicate=lambda v, _op=op, _th=threshold: _compare(_op, v, _th),
            )
            if win is not None:
                fired = True
                fired_step, observed_val = win[-1]
                reason = (
                    f"{metric}={observed_val:.6g} breached {op} {threshold:.6g}"
                    + (f" for {streak} consecutive steps (ending step {fired_step})" if streak > 1 else "")
                )
        elif op == "streak_gt":
            win = _find_breach_window(
                series,
                streak=streak,
                min_steps=min_steps,
                min_step_number=min_step_number,
                predicate=lambda v, _th=threshold: v > _th,
            )
            if win is not None:
                fired = True
                fired_step, observed_val = win[-1]
                reason = (
                    f"{metric} > {threshold:.6g} for {streak} consecutive steps "
                    f"(step {fired_step}, value={observed_val:.6g})"
                )
        elif op == "streak_lt":
            win = _find_breach_window(
                series,
                streak=streak,
                min_steps=min_steps,
                min_step_number=min_step_number,
                predicate=lambda v, _th=threshold: v < _th,
            )
            if win is not None:
                fired = True
                fired_step, observed_val = win[-1]
                reason = (
                    f"{metric} < {threshold:.6g} for {streak} consecutive steps "
                    f"(step {fired_step}, value={observed_val:.6g})"
                )
        elif op == "delta_pct_drop_gt":
            baseline = series[0][1]
            win = _find_breach_window(
                series,
                streak=streak,
                min_steps=min_steps,
                min_step_number=min_step_number,
                predicate=lambda v, _b=baseline, _th=threshold: ((_b - v) / abs(_b)) > _th,
            )
            if win is not None:
                fired_step, val_at_fire = win[-1]
                drop = (baseline - val_at_fire) / abs(baseline)
                fired = True
                observed_val = drop
                reason = (
                    f"{metric} dropped {drop * 100:.1f}% from baseline {baseline:.4g} "
                    f"to {val_at_fire:.4g} at step {fired_step} (> {threshold * 100:.1f}% limit)"
                )
        elif op == "ratio_to_baseline_gt":
            assert ratio_baseline is not None and ratio_eff_baseline is not None
            baseline = ratio_baseline
            eff_baseline = ratio_eff_baseline
            min_start_idx = ratio_min_start_idx
            win = _find_breach_window(
                series,
                streak=streak,
                min_steps=min_steps,
                min_step_number=min_step_number,
                min_start_idx=min_start_idx,
                predicate=lambda v, _b=eff_baseline, _th=threshold: (v / _b) > _th,
            )
            if win is not None:
                fired_step, val_at_fire = win[-1]
                ratio = val_at_fire / eff_baseline
                fired = True
                observed_val = ratio
                floor_note = (
                    f" (baseline={baseline:.4g} floored to {eff_baseline:.4g})"
                    if baseline < eff_baseline
                    else ""
                )
                reason = (
                    f"{metric} ratio {ratio:.3f}x baseline {eff_baseline:.4g}{floor_note} "
                    f"(step {fired_step}, value={val_at_fire:.4g} > {threshold:.3f}x)"
                )
        else:
            raise ValueError(f"Unsupported kill rule op {op!r} in rule {rid!r}")

        if fired:
            triggered.append(
                {
                    "id": rid,
                    "title": str(rule.get("title") or f"{metric} {op} {threshold}"),
                    "severity": severity,
                    "metric": metric,
                    "op": op,
                    "threshold": threshold,
                    "observed": observed_val,
                    "step": fired_step,
                    "triage": str(rule.get("triage") or ""),
                    "recovery": str(rule.get("recovery") or ""),
                    "wrong_if": str(rule.get("wrong_if") or ""),
                    "reason": reason,
                }
            )

    return triggered, evaluated_ids, not_evaluated, in_scope_count


def evaluate_kill_rules(
    records: Sequence[Mapping[str, Any]],
    kill_rules: Sequence[Mapping[str, Any]],
    *,
    arch: str = "ALL",
    obj: str = "ALL",
    stage: str = "TRAIN",
    mode: str | None = None,
) -> list[dict[str, Any]]:
    """Evaluate all in-scope kill rules (NaN-safe, fail-closed) against ordered step records."""
    triggered, _, _, _ = evaluate_kill_rules_detailed(
        records, kill_rules, arch=arch, obj=obj, stage=stage, mode=mode
    )
    return triggered


def sample_look_rollouts(
    rollouts: Sequence[Mapping[str, Any]],
    *,
    k: int = 5,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Summarize rollout population (with per-group diversity) and sample `k` decoded triples."""
    total = len(rollouts)
    if total == 0:
        return {"total_rollouts": 0}, []

    empty_cnt = sum(1 for r in rollouts if not str(r.get("completion", "")).strip())
    trunc_cnt = sum(1 for r in rollouts if str(r.get("stop_reason", "")).lower() == "length")
    invalid_cnt = sum(1 for r in rollouts if r.get("format_valid") is False)
    completions = [str(r.get("completion", "")) for r in rollouts]
    global_uniq_ratio = len(set(completions)) / total

    # Group rollouts by (step, group_id / prompt_id / prompt) to detect per-group clone collapse;
    # fall back to step-level grouping when every prompt group has size 1.
    groups: dict[tuple[Any, ...], list[str]] = {}
    for r in rollouts:
        step = _parse_step(r.get("step", 0))
        if r.get("group_id") is not None:
            gkey: tuple[Any, ...] = (step, "group_id", str(r["group_id"]))
        elif r.get("prompt_id") is not None:
            gkey = (step, "prompt_id", str(r["prompt_id"]))
        elif r.get("prompt") is not None:
            gkey = (step, "prompt", str(r["prompt"]))
        else:
            gkey = (step, "step", "")
        groups.setdefault(gkey, []).append(str(r.get("completion", "")))

    if all(len(g) <= 1 for g in groups.values()):
        step_groups: dict[tuple[Any, ...], list[str]] = {}
        for r in rollouts:
            step_groups.setdefault((_parse_step(r.get("step", 0)),), []).append(str(r.get("completion", "")))
        groups = step_groups
        diversity_grouping = "per_step"
    else:
        diversity_grouping = "per_group"

    group_ratios = [len(set(g)) / len(g) for g in groups.values() if g]
    per_group_uniq_ratio = (sum(group_ratios) / len(group_ratios)) if group_ratios else global_uniq_ratio
    min_group_uniq = min((len(set(g)) for g in groups.values() if g), default=0)

    rewards = [
        float(r["reward"])
        for r in rollouts
        if isinstance(r.get("reward"), (int, float))
        and not isinstance(r.get("reward"), bool)
        and math.isfinite(float(r["reward"]))
    ]

    stats = {
        "total_rollouts": total,
        "empty_rate": empty_cnt / total,
        "trunc_rate": trunc_cnt / total,
        "format_invalid_rate": invalid_cnt / total,
        "unique_completion_ratio": per_group_uniq_ratio,
        "global_unique_completion_ratio": global_uniq_ratio,
        "group_count": len(groups),
        "min_group_unique_count": min_group_uniq,
        "diversity_grouping": diversity_grouping,
        "reward_min": min(rewards) if rewards else None,
        "reward_mean": (sum(rewards) / len(rewards)) if rewards else None,
        "reward_max": max(rewards) if rewards else None,
    }

    rng = random.Random(seed)
    sample_n = max(0, min(k, total))
    indices = sorted(rng.sample(range(total), sample_n)) if sample_n > 0 else []
    samples = [
        {
            "step": _parse_step(rollouts[i].get("step", 0)),
            "task_id": rollouts[i].get("task_id"),
            "group_id": rollouts[i].get("group_id"),
            "reward": rollouts[i].get("reward"),
            "stop_reason": rollouts[i].get("stop_reason"),
            "n_tokens": rollouts[i].get("n_tokens"),
            "prompt": str(rollouts[i].get("prompt", "")),
            "completion": str(rollouts[i].get("completion", "")),
        }
        for i in indices
    ]
    return stats, samples


def _infer_stage(
    explicit_stage: str | None,
    records: Sequence[Mapping[str, Any]],
    inferred_obj: str,
) -> str:
    if explicit_stage is not None and explicit_stage.strip():
        return explicit_stage.strip().upper()
    rec_stage = next((str(r["stage"]).strip().upper() for r in records if r.get("stage")), None)
    if rec_stage:
        return rec_stage
    obj_tokens = set(rlc._normalize_scope_list(inferred_obj, "ALL"))
    if obj_tokens == {"MERGE"}:
        return "MERGE"
    if obj_tokens == {"EVAL"}:
        return "EVAL"
    if obj_tokens == {"SERVE"}:
        return "SERVE"
    return "TRAIN"


def inspect_run(
    metrics_path: str | Path,
    *,
    rollouts_path: str | Path | None = None,
    kill_rules_path: str | Path | None = None,
    arch: str | None = None,
    obj: str | None = None,
    stage: str | None = None,
    mode: str | None = None,
    look_k: int = 5,
    seed: int = 42,
    allow_missing_rollouts: bool = False,
    allow_warn: bool = False,
) -> dict[str, Any]:
    """Run full 4-group telemetry summary, LOOK rollout sampling, and scoped kill-rule evaluation."""
    mp = Path(metrics_path)
    records = _load_jsonl(mp)
    if not records:
        raise ValueError(f"metrics file is empty: {mp}")

    # Infer and validate arch/obj/stage/mode against closed canonical enums
    raw_arch = arch if arch is not None else next((str(r["arch"]) for r in records if r.get("arch")), "ALL")
    raw_obj = obj if obj is not None else next((str(r["obj"]) for r in records if r.get("obj")), "ALL")
    inferred_arch = _validate_scope_enum(raw_arch, rlc.VALID_ARCHS, "arch")
    inferred_obj = _validate_scope_enum(raw_obj, rlc.VALID_OBJS, "obj")
    raw_mode = mode if mode is not None else next((str(r["mode"]) for r in records if r.get("mode")), None)
    inferred_mode = _validate_mode(raw_mode)
    inferred_stage = _validate_scope_enum(
        _infer_stage(stage, records, inferred_obj), rlc.VALID_STAGES, "stage"
    )

    rules: list[dict[str, Any]] = []
    if kill_rules_path is not None:
        kp = Path(kill_rules_path)
        if not kp.is_file():
            raise FileNotFoundError(f"kill rules file not found: {kp}")
        rules, _ = rlc.load_yaml_records(kp, "kill_rules")

    rule_metrics = {str(r["metric"]).strip() for r in rules if r.get("metric")}
    groups_summary, anomalies = summarize_telemetry(records, extra_numeric_keys=rule_metrics)

    # Validate records against scripts/schemas/step_trace.schema.json (stdlib validator; fail closed if missing)
    schema_errors: list[str] = []
    if not _vp.DEFAULT_STEP_TRACE_SCHEMA_PATH.is_file():
        raise FileNotFoundError(
            f"step trace schema file not found: {_vp.DEFAULT_STEP_TRACE_SCHEMA_PATH}"
        )
    loaded_schema = json.loads(_vp.DEFAULT_STEP_TRACE_SCHEMA_PATH.read_text(encoding="utf-8"))
    for idx, rec in enumerate(records):
        ok_rec, _, errs = _vp.validate_step_trace_record(
            rec, expected_kind="step_metrics", schema=loaded_schema
        )
        if not ok_rec:
            schema_errors.append(f"metrics[{idx}]: {'; '.join(errs)}")

    triggered, evaluated_ids, rules_not_evaluated, in_scope_count = evaluate_kill_rules_detailed(
        records,
        rules,
        arch=inferred_arch,
        obj=inferred_obj,
        stage=inferred_stage,
        mode=inferred_mode,
    )

    # Also fail-closed if ANY non-finite anomaly occurred in tracked metrics not covered by an active kill rule
    covered_nan_metrics = {t["metric"] for t in triggered if "NaN/Inf" in t.get("reason", "")}
    for anom in anomalies:
        if anom["metric"] not in covered_nan_metrics:
            triggered.append(
                {
                    "id": "KILL-NONFINITE-TELEMETRY",
                    "title": f"Non-finite telemetry in {anom['metric']}",
                    "severity": "ABORT",
                    "metric": anom["metric"],
                    "op": "finite",
                    "threshold": None,
                    "observed": anom["value"],
                    "step": anom["step"],
                    "triage": "playbooks/triage/T2_kl_spike.md",
                    "recovery": "Halt immediately before checkpoint save; inspect step-0 invariants and LR/grad clip.",
                    "wrong_if": "Never ignore NaN/Inf telemetry.",
                    "reason": anom["message"],
                }
            )

    rollout_stats: dict[str, Any] = {}
    look_samples: list[dict[str, Any]] = []
    if rollouts_path is not None:
        rp = Path(rollouts_path)
        if not rp.is_file():
            raise FileNotFoundError(f"rollouts file not found: {rp}")
        rollout_rows = _load_jsonl(rp)
        if loaded_schema is not None:
            for idx, rrow in enumerate(rollout_rows):
                ok_row, _, errs = _vp.validate_step_trace_record(
                    rrow, expected_kind="rollout_record", schema=loaded_schema
                )
                if not ok_row:
                    schema_errors.append(f"rollouts[{idx}]: {'; '.join(errs)}")
        rollout_stats, look_samples = sample_look_rollouts(rollout_rows, k=look_k, seed=seed)

    # Completeness checks (refuse silent HEALTHY when required P1 telemetry, schema, kill rules, or rollouts fail)
    incomplete_reasons: list[str] = []
    if len(rules) == 0:
        incomplete_reasons.append(
            "no kill rules loaded (kill_rules_loaded == 0); provide --kill-rules with active rules"
        )
    elif in_scope_count == 0:
        incomplete_reasons.append(
            f"zero kill rules matched scope (arch={inferred_arch}, obj={inferred_obj}, "
            f"stage={inferred_stage}, mode={inferred_mode or 'standard'})"
        )
    elif len(evaluated_ids) == 0:
        incomplete_reasons.append(
            f"zero of {in_scope_count} in-scope kill rules were evaluated (missing telemetry metrics or insufficient steps)"
        )
    missing_req_aborts = [
        item
        for item in rules_not_evaluated
        if item.get("severity") == "ABORT"
        and item.get("reason") == "metric_missing"
        and not item.get("optional_metric", False)
    ]
    if missing_req_aborts:
        ids_str = ", ".join(f"{x['id']}({x['metric']})" for x in missing_req_aborts)
        incomplete_reasons.append(
            f"missing required metrics for {len(missing_req_aborts)} in-scope ABORT kill rule(s): {ids_str}"
        )
    invalid_baselines = [
        item
        for item in rules_not_evaluated
        if str(item.get("reason", "")).startswith("invalid_baseline")
    ]
    if invalid_baselines:
        ids_str = ", ".join(f"{x['id']}({x['metric']}: {x['reason']})" for x in invalid_baselines)
        incomplete_reasons.append(
            f"invalid baseline <= 0 for {len(invalid_baselines)} in-scope kill rule(s): {ids_str}"
        )
    if schema_errors:
        incomplete_reasons.append(
            f"{len(schema_errors)} step_trace schema validation error(s) (see schema_errors)"
        )
    if inferred_stage == "MERGE":
        if "proj_kept" not in groups_summary.get("Train-Infer Consistency", {}):
            incomplete_reasons.append("missing required MERGE metric 'proj_kept'")
    elif inferred_stage in ("TRAIN", "PREFLIGHT"):
        if not groups_summary.get("Outcome"):
            incomplete_reasons.append(
                "missing required Outcome telemetry (e.g. loss, reward_mean, pass_rate)"
            )
        if not groups_summary.get("Optimizer"):
            incomplete_reasons.append(
                "missing required Optimizer telemetry (e.g. grad_norm, kl_div, lr)"
            )
    rollouts_required = (
        (not allow_missing_rollouts)
        and (look_k > 0)
        and (inferred_stage not in ("MERGE",))
    )
    if rollouts_required and rollout_stats.get("total_rollouts", 0) == 0:
        incomplete_reasons.append(
            "rollouts.jsonl is missing or empty (LOOK audit not performed; pass --allow-missing-rollouts or --look 0 to waive)"
        )

    aborts = [t for t in triggered if t["severity"] == "ABORT"]
    warns = [t for t in triggered if t["severity"] != "ABORT"]
    steps = sorted(_parse_step(r.get("step")) for r in records)

    if aborts:
        status = "ABORT"
        healthy = False
    elif incomplete_reasons or schema_errors:
        status = "INCOMPLETE"
        healthy = False
    elif warns:
        status = "WARN"
        healthy = bool(allow_warn)
    else:
        status = "HEALTHY"
        healthy = True

    return {
        "status": status,
        "healthy": healthy,
        "complete": len(incomplete_reasons) == 0 and len(schema_errors) == 0,
        "incomplete_reasons": incomplete_reasons,
        "steps_count": len(records),
        "step_range": [steps[0], steps[-1]],
        "scope": {"arch": inferred_arch, "obj": inferred_obj, "stage": inferred_stage, "mode": inferred_mode},
        "telemetry_groups": groups_summary,
        "anomalies": anomalies,
        "schema_errors": schema_errors,
        "kill_rules_loaded": len(rules),
        "kill_rules_in_scope": in_scope_count,
        "kill_rules_evaluated": len(evaluated_ids),
        "rules_evaluated": evaluated_ids,
        "rules_not_evaluated": rules_not_evaluated,
        "triggered_rules": triggered,
        "abort_count": len(aborts),
        "warn_count": len(warns),
        "rollout_stats": rollout_stats,
        "look_samples": look_samples,
    }


def _fmt_num(val: float | None) -> str:
    if val is None:
        return "-"
    if abs(val) >= 1000 or (0 < abs(val) < 1e-3):
        return f"{val:.3e}"
    return f"{val:.4f}"


def _print_report(report: dict[str, Any], max_chars: int = 400, show_tail: bool = False) -> None:
    sc = report["scope"]
    print(
        f"[inspect_run] status={report['status']} | steps={report['steps_count']} "
        f"({report['step_range'][0]}..{report['step_range'][1]}) | "
        f"arch={sc['arch']} obj={sc['obj']} stage={sc['stage']} mode={sc['mode'] or 'standard'}"
    )
    print("")
    for group_name, metrics in report["telemetry_groups"].items():
        print(f"=== {group_name} ===")
        if not metrics:
            print("  (no metrics logged)")
            continue
        for m, st in metrics.items():
            dp = f" ({st['delta_pct'] * 100:+.1f}%)" if st["delta_pct"] is not None else ""
            nf = f" NON_FINITE={st['non_finite_count']}" if st["non_finite_count"] else ""
            print(
                f"  {m:22s} first={_fmt_num(st['first']):>10s}  last={_fmt_num(st['last']):>10s}  "
                f"min={_fmt_num(st['min']):>10s}  max={_fmt_num(st['max']):>10s}{dp}{nf}"
            )

    print("")
    print(
        f"=== Kill Rules ({report['kill_rules_evaluated']}/{report['kill_rules_in_scope']} evaluated, "
        f"{report['kill_rules_loaded']} loaded | ABORT={report['abort_count']} WARN={report['warn_count']}) ==="
    )
    if not report["triggered_rules"]:
        if report["kill_rules_evaluated"] > 0:
            print("  All evaluated kill rules clean.")
        else:
            print("  No kill rules evaluated (INCOMPLETE).")
    else:
        for tr in report["triggered_rules"]:
            print(f"  [{tr['severity']}] {tr['id']} @ step {tr['step']}: {tr['reason']}")
            if tr["triage"]:
                print(f"    triage:   {tr['triage']}")
            if tr["recovery"]:
                print(f"    recovery: {tr['recovery']}")

    if report.get("rules_not_evaluated"):
        print("")
        print(f"=== Rules Not Evaluated ({len(report['rules_not_evaluated'])}) ===")
        for item in report["rules_not_evaluated"]:
            print(f"  - {item['id']} ({item['severity']}, metric={item['metric']}): {item['reason']}")

    if report.get("schema_errors"):
        print("")
        print(f"=== Schema Errors ({len(report['schema_errors'])}) ===")
        for err in report["schema_errors"]:
            print(f"  ! {err}")

    if report.get("incomplete_reasons"):
        print("")
        print(f"=== Incomplete Gate Reasons ({len(report['incomplete_reasons'])}) ===")
        for reason in report["incomplete_reasons"]:
            print(f"  * {reason}")

    rs = report.get("rollout_stats") or {}
    if rs.get("total_rollouts", 0) > 0:
        print("")
        print(
            f"=== LOOK Rollouts (n={rs['total_rollouts']}, empty={rs['empty_rate']*100:.1f}%, "
            f"trunc={rs['trunc_rate']*100:.1f}%, unique_{rs.get('diversity_grouping', 'per_group')}="
            f"{rs['unique_completion_ratio']*100:.1f}%, min_grp_uniq={rs.get('min_group_unique_count', '-')}) ==="
        )
        for idx, s in enumerate(report["look_samples"], start=1):
            p_flat = s["prompt"].replace("\n", "\\n")
            c_flat = s["completion"].replace("\n", "\\n")
            p_snip = p_flat[:max_chars]
            c_head = c_flat[:max_chars]
            print(
                f"  [{idx}] step={s['step']} task={s['task_id']} group={s['group_id']} "
                f"reward={s['reward']} stop={s['stop_reason']} tok={s['n_tokens']}"
            )
            print(f"      prompt:     {p_snip}")
            print(f"      completion: {c_head}")
            if show_tail:
                c_tail = c_flat[-max_chars:]
                print(f"      tail:       {c_tail}")
    elif rs:
        print("")
        print("=== LOOK Rollouts (n=0; empty rollouts.jsonl) ===")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect RL/SFT/DPO run telemetry (4 groups), LOOK rollouts, and scoped kill rules."
    )
    parser.add_argument("--run-dir", type=Path, default=None, help="Directory containing metrics.jsonl and optional rollouts.jsonl.")
    parser.add_argument("--metrics", type=Path, default=None, help="Path to metrics.jsonl.")
    parser.add_argument("--rollouts", type=Path, default=None, help="Optional path to rollouts.jsonl.")
    parser.add_argument(
        "--kill-rules",
        type=Path,
        default=None,
        help="Path to kill_rules.yaml (default: reference/kill_rules.yaml if present).",
    )
    parser.add_argument("--arch", type=str, default=None)
    parser.add_argument("--obj", type=str, default=None)
    parser.add_argument("--stage", type=str, default=None, help="Lifecycle stage (auto-inferred from metrics/obj if omitted).")
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        help=f"Training mode ({', '.join(sorted(ALLOWED_MODES))}).",
    )
    parser.add_argument("-k", "--look", type=int, default=5, help="Number of random decoded rollouts to sample.")
    parser.add_argument("--tail", action="store_true", help="Print completion tails as well as heads in LOOK view.")
    parser.add_argument(
        "--allow-missing-rollouts",
        action="store_true",
        help="Allow missing rollouts.jsonl without marking the run INCOMPLETE.",
    )
    parser.add_argument(
        "--allow-warn",
        action="store_true",
        help="Treat status=WARN as healthy (exit 0); default is strict binary GO (exit 0 iff HEALTHY).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-chars", type=int, default=400)
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report.")
    args = parser.parse_args(argv)

    metrics_path = args.metrics
    rollouts_path = args.rollouts
    if args.run_dir is not None:
        if metrics_path is None:
            metrics_path = args.run_dir / "metrics.jsonl"
        if rollouts_path is None and (args.run_dir / "rollouts.jsonl").is_file():
            rollouts_path = args.run_dir / "rollouts.jsonl"

    if metrics_path is None:
        parser.error("Provide --metrics PATH or --run-dir DIR")

    kr_path = args.kill_rules
    if kr_path is None and DEFAULT_KILL_RULES_PATH.is_file():
        kr_path = DEFAULT_KILL_RULES_PATH

    try:
        report = inspect_run(
            metrics_path,
            rollouts_path=rollouts_path,
            kill_rules_path=kr_path,
            arch=args.arch,
            obj=args.obj,
            stage=args.stage,
            mode=args.mode,
            look_k=args.look,
            seed=args.seed,
            allow_missing_rollouts=args.allow_missing_rollouts,
            allow_warn=args.allow_warn,
        )
    except ScopeEnumError as exc:
        print(f"[inspect_run] ERROR: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, rlc.YAMLParseError) as exc:
        print(f"[inspect_run] ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report, max_chars=args.max_chars, show_tail=args.tail)
    return 0 if report["healthy"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
