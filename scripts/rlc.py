#!/usr/bin/env python3
"""Stdlib-only CLI, SQLite FTS5 L0-L3 persistent-memory DB, and CI linter for RL Cookbook v2.

Copyright (c) 2026 Cold-Serve Labs
Licensed under the Apache License, Version 2.0 (Apache-2.0).

Zero external dependencies: uses only Python stdlib (`sqlite3` + FTS5, `json`, `ast`, `re`, `hashlib`)
plus a self-contained YAML subset parser.

Subcommands:
  build   Compile L3/L2/L1/L0 files into `build/rlc.db` (pass `--write-queries` to regenerate `queries/by-*.md`)
  search  BM25 + exact SQL scope search with hard `--max-bytes` cap and active-only default
  list    List nodes filtered by comma-separated `--arch`, `--obj`, `--stage`, `--layer`
  get     Fetch an exact node card with `wrong_if`, provenance, and graph edges
  trace   Walk provenance edges down to L0 source files & hashes (`--history` includes retracted)
  triage  Return dual-format L2 triage playbooks + scoped L1 kill rules + related bugs (`--max-bytes` bounded)
  lint    Mechanically enforce Writing Rules (R01..R16) + bug-ledger & public-hygiene checks
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
import re
import sqlite3
import sys
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import rl_runtime_guard as _rtg  # noqa: E402

SCHEMA_VERSION = "2.0"
DEFAULT_REPO_ROOT = _SCRIPTS_DIR.parent
MIN_MAX_BYTES = 64


def _validate_max_bytes(max_bytes: int) -> int:
    if isinstance(max_bytes, bool) or int(max_bytes) < MIN_MAX_BYTES:
        raise ValueError(f"--max-bytes must be >= {MIN_MAX_BYTES} (got {max_bytes})")
    return int(max_bytes)

VALID_LAYERS: frozenset[str] = frozenset({"L0", "L1", "L2", "L3"})
VALID_TIERS: frozenset[str] = frozenset({"T1:UNIV", "T2:ARCH", "T3:RUN", "T4:ENV"})
VALID_ARCHS: frozenset[str] = frozenset(
    {"ALL", "DENSE", "MOE_SHARED", "MOE_NOSHARED", "DELTANET", "LOOPED"}
)
VALID_OBJS: frozenset[str] = frozenset(
    {"ALL", "SFT", "DISTILL", "DPO", "FTPO", "RLVR", "MULTITURN", "MERGE", "SERVE", "EVAL", "OPS"}
)
VALID_STAGES: frozenset[str] = frozenset(
    {"ALL", "PREFLIGHT", "DATA", "TRAIN", "MERGE", "SERVE", "EVAL", "DEBUG"}
)
VALID_BASES: frozenset[str] = frozenset(
    {"DERIVED", "MEASURED", "CITED", "PILOT", "CONFOUNDED", "RETRACTED"}
)
VALID_CONFIDENCES: frozenset[str] = frozenset(
    {"HARD_ASSERT", "HIGH", "HEURISTIC", "MEDIUM", "DIRECTIONAL", "LOW"}
)
VALID_EDGE_RELS: frozenset[str] = frozenset(
    {"derived_from", "supports", "supersedes", "contradicts", "triggers_triage", "verified_by"}
)

REQUIRED_FACT_FIELDS: tuple[str, ...] = (
    "id",
    "claim",
    "tier",
    "arch",
    "obj",
    "basis",
    "n",
    "K",
    "ci95",
    "confounded",
    "strength",
    "source",
    "date",
    "wrong_if",
    "supersedes",
)

TIER1_BANNED_HANDLES_RE = re.compile(
    r"\b(?:Flumah|Mimic|Kessan|Qwen4-35B|Qwen3\.8|Inkling|Swift|Hemmingway|"
    r"Ergo-1\.0|MiniMax-M4|Safasfly|caveling|nerkyor)\b",
    re.IGNORECASE,
)
TIER1_RUN_LOG_RE = re.compile(
    r"(?:\bStep-\d+\s+(?:collapse|crash|spike|kill|checkpoint|drop)\b|"
    r"\b\d+(?:\.\d+)?\s*GiB\s+VRAM\b|\brun_v\d+\b)",
    re.IGNORECASE,
)
BANNED_SDK_FIELDS: tuple[str, ...] = (
    "fb_loss:sum",
    "fb_ppo_kl_div",
    "incorporate_kl_penalty",
    "train_unembed=True",
    "save_weights_external",
)
MDE_BANNED_WORDS_RE = re.compile(r"\b(?:win|wins|won|record|proven|verified)\b", re.IGNORECASE)
FOUR_DEC_THEATER_RE = re.compile(r"\b\d+\.\d{4,}\b")
COLLIDING_STAGE_RE = re.compile(r"\bStage\s+[012ABC]\b")
BACKTICK_PROSE_NUM_RE = re.compile(
    r"`([-+]?\d[\d,]*(?:\.\d+)?(?:/\d[\d,]*)?(?:\s*(?:%|pp|x|ms|s|k|M|B|GiB|GB|MB|KB|tok/s|tokens?))?)`"
)
ARXIV_ID_RE = re.compile(r"\barXiv:(\d{4}\.\d{4,5})\b", re.IGNORECASE)
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Generic public-hygiene patterns only (zero personal/internal identifiers in tracked code).
# Optional local/CI private denylists can be loaded via `--private-denylist <path>` or `RLC_PRIVATE_DENYLIST`.
PUBLIC_HYGIENE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_local_path",
        re.compile(
            r"(?:/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|"
            r"/mnt/ssd(?=[/\s'\"]|$)|C:\\Users\\[A-Za-z0-9._-]+\\)"
        ),
    ),
    (
        "credential_shape",
        re.compile(
            r"(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|"
            r"AIza[A-Za-z0-9_-]{30,}|"
            r"(?:OPENAI|ANTHROPIC|HF|GITHUB|WANDB|TINKER|API)_API_KEY\s*=\s*['\"]?[A-Za-z0-9_.-]{12,}|"
            r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)"
        ),
    ),
    (
        "internal_todo_marker",
        re.compile(r"\bTODO\(internal\)", re.IGNORECASE),
    ),
)

PANDOC_HEADING_ID_RE = re.compile(r"^#{1,6}\s+.+\{#[A-Za-z0-9_.-]+\}\s*$")
HTML_ANCHOR_ID_RE = re.compile(
    r"""<(?:a|span|div|h[1-6])\b[^>]*\b(?:id|name)\s*=\s*["']([^"']+)["']""",
    re.IGNORECASE,
)
MD_LINK_RE = re.compile(r"""(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)""")
MD_ANY_LINK_RE = re.compile(r"""!?\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)""")
INLINE_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
UNESCAPED_PIPE_RE = re.compile(r"(?:^|[^\\])(?:\\\\)*\|")

TRIAGE_SYMPTOM_ALIASES: dict[str, tuple[str, tuple[str, ...]]] = {
    "offtarget_vocab_energy": (
        "playbooks/triage/T2_kl_spike.md",
        ("lm_head", "spillover", "off-target", "ftpo", "eps"),
    ),
    "lm_head": (
        "playbooks/triage/T2_kl_spike.md",
        ("lm_head", "spillover", "off-target", "ftpo", "eps"),
    ),
    "lmhead": (
        "playbooks/triage/T2_kl_spike.md",
        ("lm_head", "spillover", "off-target", "ftpo", "eps"),
    ),
    "spectral_spillover": (
        "playbooks/triage/T2_kl_spike.md",
        ("lm_head", "spillover", "off-target", "ftpo", "eps"),
    ),
    "spillover": (
        "playbooks/triage/T2_kl_spike.md",
        ("lm_head", "spillover", "off-target", "ftpo", "eps"),
    ),
    "kl_spike": (
        "playbooks/triage/T2_kl_spike.md",
        ("kl", "lp_gap", "logprob", "gradient", "collapse"),
    ),
    "kl_div": (
        "playbooks/triage/T2_kl_spike.md",
        ("kl", "lp_gap", "logprob", "gradient"),
    ),
    "lp_gap": (
        "playbooks/triage/T2_kl_spike.md",
        ("lp_gap", "logprob", "kl"),
    ),
    "lp_gap_max": (
        "playbooks/triage/T2_kl_spike.md",
        ("lp_gap", "logprob", "kl"),
    ),
    "lp_gap_mean": (
        "playbooks/triage/T2_kl_spike.md",
        ("lp_gap", "logprob", "kl"),
    ),
    "grad_norm": (
        "playbooks/triage/T2_kl_spike.md",
        ("gradient", "grad", "norm", "kl"),
    ),
    "reasoning_collapse": (
        "playbooks/triage/T3_reasoning_collapse.md",
        ("think", "reasoning", "collapse", "skip_special_tokens"),
    ),
    "think_rate": (
        "playbooks/triage/T3_reasoning_collapse.md",
        ("think", "skip_special_tokens", "collapse"),
    ),
    "response_len_mean": (
        "playbooks/triage/T3_reasoning_collapse.md",
        ("think", "length", "collapse"),
    ),
    "loops": (
        "playbooks/triage/T4_loops_and_cutoffs.md",
        ("loop", "trunc", "cutoff", "damping"),
    ),
    "cutoffs": (
        "playbooks/triage/T4_loops_and_cutoffs.md",
        ("loop", "trunc", "cutoff", "damping"),
    ),
    "loop_rate": (
        "playbooks/triage/T4_loops_and_cutoffs.md",
        ("loop", "trunc", "cutoff", "eos"),
    ),
    "trunc_rate": (
        "playbooks/triage/T4_loops_and_cutoffs.md",
        ("trunc", "cutoff", "damping", "loop"),
    ),
    "quant_washout": (
        "playbooks/triage/T5_quant_washout.md",
        ("quant", "merge", "bf16", "q8_0", "washout", "erasure", "lora"),
    ),
    "washout": (
        "playbooks/triage/T5_quant_washout.md",
        ("quant", "merge", "bf16", "q8_0", "washout", "erasure"),
    ),
    "proj_kept": (
        "playbooks/triage/T5_quant_washout.md",
        ("proj_kept", "quant", "merge", "bf16", "erasure"),
    ),
    "flat_loss": (
        "playbooks/triage/T1_flat_loss_reward.md",
        ("advantage", "zero-mean", "seed", "clone", "flat"),
    ),
    "flat_reward": (
        "playbooks/triage/T1_flat_loss_reward.md",
        ("advantage", "zero-mean", "seed", "clone", "flat", "reward"),
    ),
    "reward_std": (
        "playbooks/triage/T1_flat_loss_reward.md",
        ("advantage", "seed", "clone", "diversity"),
    ),
    "rel_weight_delta": (
        "playbooks/triage/T1_flat_loss_reward.md",
        ("eps", "training", "requires_grad", "lora"),
    ),
    "reward_hack": (
        "playbooks/triage/T6_reward_hack.md",
        ("slop", "hack", "stub", "detector"),
    ),
    "slop_audit_gap": (
        "playbooks/triage/T6_reward_hack.md",
        ("slop", "hack", "stub", "detector"),
    ),
    "eval_drop": (
        "playbooks/triage/T7_eval_drop.md",
        ("eval", "parser", "leak", "grader", "format"),
    ),
    "format_valid_rate": (
        "playbooks/triage/T7_eval_drop.md",
        ("format", "parser", "skip_special_tokens", "eval"),
    ),
}


def load_private_denylist(
    denylist_path: str | Path | None = None,
) -> list[tuple[str, re.Pattern[str]]]:
    """Load optional local/CI private denylist regexes from an untracked file or `RLC_PRIVATE_DENYLIST`."""
    raw_path = denylist_path if denylist_path is not None else os.environ.get("RLC_PRIVATE_DENYLIST")
    if not raw_path:
        return []
    p = Path(raw_path)
    if not p.is_file():
        raise FileNotFoundError(f"private denylist file not found: {p}")
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "::" in line:
            label, expr = line.split("::", 1)
            label = label.strip() or f"private_denylist_L{line_no}"
            expr = expr.strip()
        else:
            label = f"private_denylist_L{line_no}"
            expr = line
        if not expr:
            continue
        try:
            patterns.append((label, re.compile(expr, re.IGNORECASE)))
        except re.error as exc:
            raise ValueError(f"Invalid regex in private denylist {p}:{line_no}: {exc}") from exc
    return patterns

SKIP_WALK_DIRS: frozenset[str] = frozenset(
    {".git", "build", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules"}
)


# ---------------------------------------------------------------------------
# Pure-Python Stdlib YAML Subset Parser (Zero External Dependencies)
# ---------------------------------------------------------------------------
class YAMLParseError(ValueError):
    """Raised when YAML frontmatter or reference YAML cannot be parsed."""


def _strip_yaml_comment(line: str) -> str:
    """Strip inline `# ...` comment when preceded by whitespace and outside quotes."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _find_yaml_colon(text: str) -> int:
    """Return index of key-value separator `:` outside quotes/brackets where followed by space or EOL."""
    in_single = False
    in_double = False
    escaped = False
    depth_sq = 0
    depth_cu = 0
    n = len(text)
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == "[":
                depth_sq += 1
            elif ch == "]":
                depth_sq = max(0, depth_sq - 1)
            elif ch == "{":
                depth_cu += 1
            elif ch == "}":
                depth_cu = max(0, depth_cu - 1)
            elif ch == ":" and depth_sq == 0 and depth_cu == 0:
                if idx + 1 == n or text[idx + 1].isspace():
                    return idx
    return -1


def _split_flow_items(inner: str) -> list[str]:
    items: list[str] = []
    cur: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    depth_sq = 0
    depth_cu = 0
    for ch in inner:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if in_double and ch == "\\":
            cur.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            cur.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            cur.append(ch)
        elif not in_single and not in_double:
            if ch == "[":
                depth_sq += 1
                cur.append(ch)
            elif ch == "]":
                depth_sq = max(0, depth_sq - 1)
                cur.append(ch)
            elif ch == "{":
                depth_cu += 1
                cur.append(ch)
            elif ch == "}":
                depth_cu = max(0, depth_cu - 1)
                cur.append(ch)
            elif ch == "," and depth_sq == 0 and depth_cu == 0:
                items.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        items.append(tail)
    return items


def _parse_yaml_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return None
    if s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False

    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return s[1:-1]
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")

    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item) for item in _split_flow_items(inner)]

    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for item in _split_flow_items(inner):
            cidx = _find_yaml_colon(item)
            if cidx == -1:
                raise YAMLParseError(f"Invalid flow mapping entry: {item!r}")
            k = _parse_yaml_scalar(item[:cidx])
            v = _parse_yaml_scalar(item[cidx + 1 :])
            out[str(k)] = v
        return out

    if re.fullmatch(r"-?(?:0|[1-9][0-9]*)", s):
        return int(s)
    if re.fullmatch(r"-?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?", s) and (
        "." in s or "e" in s or "E" in s
    ):
        return float(s)

    return s


def parse_yaml(text: str) -> Any:
    """Parse a clean YAML subset (mappings, sequences, flow containers, block scalars, scalars)."""
    raw_lines = text.splitlines()
    entries: list[tuple[int, int, str, str]] = []  # (line_no, indent, stripped_no_comment, raw_line)
    for idx, raw in enumerate(raw_lines, start=1):
        stripped_raw = raw.strip()
        if not stripped_raw or stripped_raw.startswith("#"):
            continue
        if stripped_raw in ("---", "..."):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if "\t" in raw[:indent]:
            raise YAMLParseError(f"Tab indentation not supported at line {idx}")
        cleaned = _strip_yaml_comment(raw[indent:])
        if not cleaned:
            continue
        entries.append((idx, indent, cleaned, raw))

    if not entries:
        return None

    pos = 0
    total = len(entries)

    def _consume_block_scalar(parent_indent: int, indicator: str, start_line_no: int) -> str:
        nonlocal pos
        fold = indicator.startswith(">")
        chomp = indicator[1:] if len(indicator) > 1 else ""
        block_lines: list[str] = []
        # Read raw lines directly from raw_lines after start_line_no
        line_idx = start_line_no  # 1-based line_no -> next 0-based index is start_line_no
        block_indent: int | None = None
        last_consumed_line = start_line_no
        while line_idx < len(raw_lines):
            rline = raw_lines[line_idx]
            if not rline.strip():
                block_lines.append("")
                line_idx += 1
                last_consumed_line = line_idx
                continue
            ind = len(rline) - len(rline.lstrip(" "))
            if ind <= parent_indent:
                break
            if block_indent is None:
                block_indent = ind
            block_lines.append(rline[min(ind, block_indent) :])
            line_idx += 1
            last_consumed_line = line_idx
        while pos < total and entries[pos][0] <= last_consumed_line:
            pos += 1
        while block_lines and block_lines[-1] == "" and chomp != "+":
            block_lines.pop()
        if fold:
            joined = " ".join(ln.strip() for ln in block_lines if ln.strip())
        else:
            joined = "\n".join(block_lines)
        return joined

    def _parse_block(expected_indent: int) -> Any:
        nonlocal pos
        if pos >= total:
            return None
        _, indent, content, _ = entries[pos]
        if content == "-" or content.startswith("- "):
            return _parse_sequence(indent)
        return _parse_mapping(indent)

    def _parse_sequence(seq_indent: int) -> list[Any]:
        nonlocal pos
        out: list[Any] = []
        while pos < total:
            line_no, indent, content, _ = entries[pos]
            if indent < seq_indent:
                break
            if indent > seq_indent:
                raise YAMLParseError(f"Unexpected indentation at line {line_no}")
            if not (content == "-" or content.startswith("- ")):
                break
            after = content[1:].lstrip(" ")
            pos += 1
            if not after:
                if pos < total and entries[pos][1] > seq_indent:
                    out.append(_parse_block(entries[pos][1]))
                else:
                    out.append(None)
                continue
            cidx = _find_yaml_colon(after)
            if cidx != -1:
                # Inline mapping starting on the `- ` line
                item_indent = seq_indent + (len(content) - len(after))
                k = str(_parse_yaml_scalar(after[:cidx]))
                v_raw = after[cidx + 1 :].strip()
                item: dict[str, Any] = {}
                if v_raw in ("|", "|-", "|+", ">", ">-", ">+"):
                    item[k] = _consume_block_scalar(seq_indent, v_raw, line_no)
                elif v_raw:
                    item[k] = _parse_yaml_scalar(v_raw)
                elif pos < total and entries[pos][1] > item_indent:
                    item[k] = _parse_block(entries[pos][1])
                elif pos < total and entries[pos][1] == item_indent and (
                    entries[pos][2] == "-" or entries[pos][2].startswith("- ")
                ):
                    item[k] = _parse_sequence(entries[pos][1])
                else:
                    item[k] = None
                if pos < total and entries[pos][1] >= item_indent:
                    extra = _parse_mapping(entries[pos][1])
                    item.update(extra)
                out.append(item)
            elif after in ("|", "|-", "|+", ">", ">-", ">+"):
                out.append(_consume_block_scalar(seq_indent, after, line_no))
            else:
                out.append(_parse_yaml_scalar(after))
        return out

    def _parse_mapping(map_indent: int) -> dict[str, Any]:
        nonlocal pos
        out: dict[str, Any] = {}
        while pos < total:
            line_no, indent, content, _ = entries[pos]
            if indent < map_indent:
                break
            if indent > map_indent:
                raise YAMLParseError(f"Unexpected indentation at line {line_no}")
            if content == "-" or content.startswith("- "):
                break
            cidx = _find_yaml_colon(content)
            if cidx == -1:
                raise YAMLParseError(f"Expected 'key: value' at line {line_no}: {content!r}")
            key = str(_parse_yaml_scalar(content[:cidx]))
            val_raw = content[cidx + 1 :].strip()
            pos += 1
            if val_raw in ("|", "|-", "|+", ">", ">-", ">+"):
                out[key] = _consume_block_scalar(map_indent, val_raw, line_no)
            elif val_raw:
                out[key] = _parse_yaml_scalar(val_raw)
            elif pos < total and entries[pos][1] > map_indent:
                out[key] = _parse_block(entries[pos][1])
            elif pos < total and entries[pos][1] == map_indent and (
                entries[pos][2] == "-" or entries[pos][2].startswith("- ")
            ):
                out[key] = _parse_sequence(entries[pos][1])
            else:
                out[key] = None
        return out

    return _parse_block(entries[0][1])


def load_yaml_file(path: Path) -> Any:
    """Read and parse a YAML file (returns None if empty)."""
    return parse_yaml(path.read_text(encoding="utf-8"))


def load_yaml_records(path: Path, wrapper_key: str) -> tuple[list[dict[str, Any]], list[int]]:
    """Load list-of-dicts YAML file and approximate 1-based start line numbers per item."""
    raw = path.read_text(encoding="utf-8")
    data = parse_yaml(raw)
    if data is None:
        return [], []
    if isinstance(data, dict) and wrapper_key in data and isinstance(data[wrapper_key], list):
        items = data[wrapper_key]
    elif isinstance(data, list):
        items = data
    else:
        raise YAMLParseError(f"{path.name}: expected list or mapping with {wrapper_key!r}")

    item_lines: list[int] = []
    for idx, line in enumerate(raw.splitlines(), start=1):
        if re.match(r"^\s*-\s+id\s*:", line) or re.match(r"^-\s+", line):
            item_lines.append(idx)
    while len(item_lines) < len(items):
        item_lines.append(1)
    return [dict(x) for x in items if isinstance(x, dict)], item_lines[: len(items)]


def extract_frontmatter(text: str) -> tuple[dict[str, Any] | None, str, int]:
    """Extract leading YAML frontmatter from Markdown, returning (meta, body, body_start_line)."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text, 1
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return None, text, 1
    fm_text = "\n".join(lines[1:end_idx])
    meta = parse_yaml(fm_text)
    if not isinstance(meta, dict):
        meta = None
    body = "\n".join(lines[end_idx + 1 :])
    return meta, body, end_idx + 2


# ---------------------------------------------------------------------------
# Helpers: Hashing, Normalization, Source Discovery
# ---------------------------------------------------------------------------
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _normalize_scope_list(value: Any, default: str = "ALL") -> list[str]:
    if value is None:
        return [default]
    if isinstance(value, str):
        parts = [p.strip().upper() for p in re.split(r"[,|]", value) if p.strip()]
        return sorted(set(parts)) if parts else [default]
    if isinstance(value, (list, tuple, set)):
        parts = [str(p).strip().upper() for p in value if str(p).strip()]
        return sorted(set(parts)) if parts else [default]
    return [str(value).strip().upper() or default]


def _encode_scope(values: Sequence[str]) -> str:
    clean = sorted({str(v).strip().upper() for v in values if str(v).strip()})
    if not clean:
        clean = ["ALL"]
    return "|" + "|".join(clean) + "|"


def _decode_scope(encoded: str) -> list[str]:
    return [tok for tok in encoded.split("|") if tok]


def _scopes_overlap(a: Sequence[str], b: Sequence[str]) -> bool:
    sa = {x.upper() for x in a}
    sb = {x.upper() for x in b}
    if "ALL" in sa or "ALL" in sb:
        return True
    return bool(sa & sb)


def _slug_from_relpath(rel_path: str) -> str:
    stem = rel_path[:-3] if rel_path.endswith(".md") else rel_path
    return re.sub(r"[^a-zA-Z0-9]+", "-", stem).strip("-").lower()


def _first_heading(body: str, fallback: str) -> str:
    for line in body.splitlines():
        m = re.match(r"^#{1,3}\s+(.+?)\s*$", line)
        if m:
            return m.group(1).strip()
    return fallback


def _discover_indexed_files(root: Path) -> list[tuple[str, str, Path]]:
    """Return deterministic sorted list of `(layer, rel_path, abs_path)` for DB compilation."""
    found: list[tuple[str, str, Path]] = []

    for name in ("SKILL.md", "00_mental_model.md"):
        p = root / name
        if p.is_file():
            found.append(("L3", name, p))

    for sub in ("core", "architectures"):
        d = root / sub
        if d.is_dir():
            for p in sorted(d.glob("*.md")):
                found.append(("L2", p.relative_to(root).as_posix(), p))

    playbooks_dir = root / "playbooks"
    if playbooks_dir.is_dir():
        for p in sorted(playbooks_dir.rglob("*.md")):
            found.append(("L2", p.relative_to(root).as_posix(), p))

    skills_dir = root / "skills"
    if skills_dir.is_dir():
        for p in sorted(skills_dir.glob("*/SKILL.md")):
            found.append(("L2", p.relative_to(root).as_posix(), p))

    for ref_name in (
        "reference/facts.jsonl",
        "reference/bugs.jsonl",
        "reference/rules.yaml",
        "reference/hyperparams.yaml",
        "reference/kill_rules.yaml",
        "reference/glossary.md",
        "reference/bibliography.md",
    ):
        p = root / ref_name
        if p.is_file():
            found.append(("L1", ref_name, p))

    for sub in ("case_studies", "ops"):
        d = root / sub
        if d.is_dir():
            for p in sorted(d.glob("*.md")):
                found.append(("L0", p.relative_to(root).as_posix(), p))

    found.sort(key=lambda item: (item[1], item[0]))
    return found


def compute_generation_hash(root: Path) -> str:
    """Compute a deterministic SHA-256 hash over all indexed source files."""
    h = hashlib.sha256()
    h.update(f"schema:{SCHEMA_VERSION}\n".encode("utf-8"))
    for layer, rel_path, abs_path in _discover_indexed_files(root):
        h.update(f"{layer}:{rel_path}:{_sha256_file(abs_path)}\n".encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Build: Compile SQLite FTS5 DB (`build/rlc.db`) + Auto-Generate `queries/*.md`
# ---------------------------------------------------------------------------
def build_database(root: Path, *, write_queries: bool = False) -> dict[str, Any]:
    """Compile L3/L2/L1/L0 corpus into `build/rlc.db` (and optionally regenerate `queries/by-*.md`)."""
    indexed = _discover_indexed_files(root)
    gen_hash = compute_generation_hash(root)
    db_path = root / "build" / "rlc.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = db_path.with_suffix(".db.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    nodes: dict[str, dict[str, Any]] = {}
    path_to_node: dict[str, str] = {}
    edges: set[tuple[str, str, str]] = set()
    superseded_targets: set[str] = set()

    # Pass 1: Markdown documents (L3, L2, L1 reference docs, L0)
    md_docs: list[tuple[str, str, Path, dict[str, Any], str, str]] = []
    for layer, rel_path, abs_path in indexed:
        if not rel_path.endswith(".md"):
            continue
        raw = abs_path.read_text(encoding="utf-8")
        fhash = _sha256_bytes(raw.encode("utf-8"))
        fm, body, _ = extract_frontmatter(raw)
        fm = fm or {}
        node_id = str(fm.get("doc_id") or _slug_from_relpath(rel_path))
        default_tier = (
            "T1:UNIV"
            if rel_path.startswith(("core/", "reference/")) or layer == "L3"
            else "T2:ARCH"
            if rel_path.startswith("architectures/")
            else "T4:ENV"
            if rel_path.startswith("ops/")
            else "T3:RUN"
        )
        tier = str(fm.get("tier") or default_tier)
        arch = _normalize_scope_list(fm.get("arch"), "ALL")
        obj = _normalize_scope_list(fm.get("obj"), "ALL")
        stage = _normalize_scope_list(fm.get("stage"), "ALL")
        title = str(fm.get("title") or _first_heading(body, node_id))
        symptoms = fm.get("symptoms") or fm.get("symptom") or []
        if isinstance(symptoms, str):
            symptoms = [symptoms]
        meta = {
            "arch": arch,
            "obj": obj,
            "stage": stage,
            "symptoms": symptoms,
            "preconditions": fm.get("preconditions", []),
            "versions": fm.get("versions"),
            "reverify_by": fm.get("reverify_by"),
            "last_verified": fm.get("last_verified"),
        }
        nodes[node_id] = {
            "node_id": node_id,
            "layer": layer,
            "tier": tier,
            "arch": _encode_scope(arch),
            "obj": _encode_scope(obj),
            "stage": _encode_scope(stage),
            "basis": str(fm.get("basis") or ("DERIVED" if layer in ("L3", "L2") else "MEASURED")),
            "confidence": str(
                fm.get("confidence")
                or ("DIRECTIONAL" if tier == "T3:RUN" else ("HIGH" if layer in ("L3", "L2") else "MEDIUM"))
            ),
            "status": str(fm.get("status") or "active").lower(),
            "wrong_if": str(fm.get("wrong_if") or ""),
            "source_path": rel_path,
            "source_line": 1,
            "source_hash": fhash,
            "title": title,
            "metadata_json": json.dumps(meta, sort_keys=True),
            "text": raw,
        }
        path_to_node[rel_path] = node_id
        md_docs.append((layer, rel_path, abs_path, fm, body, node_id))

    def _resolve_target(ref: str) -> str:
        clean = ref.split("#", 1)[0].strip()
        if clean in path_to_node:
            return path_to_node[clean]
        return ref.strip()

    # Pass 2: L1 structured records (facts, bugs, rules, hyperparams, kill_rules)
    facts_path = root / "reference" / "facts.jsonl"
    if facts_path.is_file():
        fhash = _sha256_file(facts_path)
        for line_no, raw in enumerate(facts_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            fid = str(row["id"])
            basis = str(row.get("basis", "MEASURED")).upper()
            strength = str(row.get("strength", "medium")).lower()
            status = "retracted" if basis == "RETRACTED" or strength == "retracted" else "active"
            tier = str(row.get("tier", "T3:RUN"))
            if basis in ("PILOT", "CONFOUNDED") or row.get("confounded"):
                conf = "LOW"
            elif tier == "T3:RUN":
                conf = "LOW" if strength == "weak" else "DIRECTIONAL"
            elif strength == "strong" and basis in ("DERIVED", "MEASURED"):
                conf = "HIGH"
            elif strength in ("directional", "weak"):
                conf = "DIRECTIONAL"
            else:
                conf = "MEDIUM"
            arch = _normalize_scope_list(row.get("arch"), "ALL")
            obj = _normalize_scope_list(row.get("obj"), "ALL")
            stage = _normalize_scope_list(row.get("stage"), "ALL")
            text = (
                f"{fid}: {row.get('claim', '')} | basis={basis} n={row.get('n')} K={row.get('K')} "
                f"source={row.get('source', '')} wrong_if={row.get('wrong_if', '')}"
            )
            nodes[fid] = {
                "node_id": fid,
                "layer": "L1",
                "tier": tier,
                "arch": _encode_scope(arch),
                "obj": _encode_scope(obj),
                "stage": _encode_scope(stage),
                "basis": basis,
                "confidence": conf,
                "status": status,
                "wrong_if": str(row.get("wrong_if", "")),
                "source_path": "reference/facts.jsonl",
                "source_line": line_no,
                "source_hash": fhash,
                "title": str(row.get("claim", fid))[:140],
                "metadata_json": json.dumps(row, sort_keys=True),
                "text": text,
            }
            src_ref = str(row.get("source") or "").strip()
            if src_ref:
                dst = _resolve_target(src_ref)
                edges.add((fid, "derived_from", dst))
                if dst in nodes:
                    edges.add((dst, "supports", fid))
            sup = row.get("supersedes")
            if isinstance(sup, str) and sup.strip():
                edges.add((fid, "supersedes", sup.strip()))
                superseded_targets.add(sup.strip())
            elif isinstance(sup, list):
                for s in sup:
                    if str(s).strip():
                        edges.add((fid, "supersedes", str(s).strip()))
                        superseded_targets.add(str(s).strip())

    bugs_path = root / "reference" / "bugs.jsonl"
    if bugs_path.is_file():
        fhash = _sha256_file(bugs_path)
        for line_no, raw in enumerate(bugs_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            bid = str(row["id"])
            cfn = str(row.get("check_fn", ""))
            cref = str(row.get("cookbook_ref", ""))
            text = (
                f"{bid} [{row.get('bug_class', '')}] ({row.get('project', '')}): "
                f"{row.get('symptom', '')} | check={cfn} test={row.get('test_id', '')} ref={cref}"
            )
            nodes[bid] = {
                "node_id": bid,
                "layer": "L1",
                "tier": "T3:RUN",
                "arch": _encode_scope(["ALL"]),
                "obj": _encode_scope(["ALL"]),
                "stage": _encode_scope(["DEBUG", "PREFLIGHT"]),
                "basis": "MEASURED",
                "confidence": "DIRECTIONAL",
                "status": "active",
                "wrong_if": f"Guarded by {cfn}" if not cfn.startswith("UNCHECKABLE:") else cfn,
                "source_path": "reference/bugs.jsonl",
                "source_line": line_no,
                "source_hash": fhash,
                "title": f"{row.get('bug_class', 'Bug')}: {str(row.get('symptom', bid))[:100]}",
                "metadata_json": json.dumps(row, sort_keys=True),
                "text": text,
            }
            if cref:
                edges.add((bid, "derived_from", _resolve_target(cref)))
            if cfn and not cfn.startswith("UNCHECKABLE:"):
                edges.add((bid, "verified_by", f"scripts/rl_runtime_guard.py:{cfn}"))

    rules_path = root / "reference" / "rules.yaml"
    if rules_path.is_file():
        fhash = _sha256_file(rules_path)
        rules, rlines = load_yaml_records(rules_path, "rules")
        for row, line_no in zip(rules, rlines):
            rid = str(row.get("id", f"RULE-{line_no}"))
            arch = _normalize_scope_list(row.get("arch"), "ALL")
            obj = _normalize_scope_list(row.get("obj"), "ALL")
            stage = _normalize_scope_list(row.get("stage"), "ALL")
            basis = str(row.get("basis", "DERIVED")).upper()
            status = str(row.get("status", "retracted" if basis == "RETRACTED" else "active")).lower()
            text = (
                f"{rid}: {row.get('title', '')} | {row.get('action', '')} | "
                f"applies_when={row.get('applies_when', '')} | wrong_if={row.get('wrong_if', '')} | "
                f"check={row.get('check', '')}"
            )
            nodes[rid] = {
                "node_id": rid,
                "layer": "L1",
                "tier": str(row.get("tier", "T1:UNIV")),
                "arch": _encode_scope(arch),
                "obj": _encode_scope(obj),
                "stage": _encode_scope(stage),
                "basis": basis,
                "confidence": str(row.get("confidence", "MEDIUM")).upper(),
                "status": status,
                "wrong_if": str(row.get("wrong_if", "")),
                "source_path": "reference/rules.yaml",
                "source_line": line_no,
                "source_hash": fhash,
                "title": str(row.get("title") or row.get("action") or rid)[:140],
                "metadata_json": json.dumps(row, sort_keys=True),
                "text": text,
            }
            for ev in row.get("evidence") or []:
                edges.add((rid, "derived_from", _resolve_target(str(ev))))
            if row.get("check"):
                edges.add((rid, "verified_by", str(row["check"])))
            if row.get("supersedes"):
                sup_id = str(row["supersedes"]).strip()
                edges.add((rid, "supersedes", sup_id))
                superseded_targets.add(sup_id)
            for c_id in row.get("contradicts") or []:
                edges.add((rid, "contradicts", str(c_id).strip()))

    hp_path = root / "reference" / "hyperparams.yaml"
    if hp_path.is_file():
        fhash = _sha256_file(hp_path)
        hps, hlines = load_yaml_records(hp_path, "hyperparams")
        for row, line_no in zip(hps, hlines):
            hid = str(row.get("id", f"HP-{line_no}"))
            arch = _normalize_scope_list(row.get("arch"), "ALL")
            obj = _normalize_scope_list(row.get("obj"), "ALL")
            stage = _normalize_scope_list(row.get("stage"), "ALL")
            basis = str(row.get("basis", "MEASURED")).upper()
            status = str(row.get("status", "retracted" if basis == "RETRACTED" else "active")).lower()
            text = (
                f"{hid} knob={row.get('knob', '')} default={row.get('default')} "
                f"range=[{row.get('min')}, {row.get('max')}] | {row.get('notes', '')} | "
                f"wrong_if={row.get('wrong_if', '')}"
            )
            nodes[hid] = {
                "node_id": hid,
                "layer": "L1",
                "tier": str(row.get("tier", "T2:ARCH")),
                "arch": _encode_scope(arch),
                "obj": _encode_scope(obj),
                "stage": _encode_scope(stage),
                "basis": basis,
                "confidence": str(row.get("confidence", "MEDIUM")).upper(),
                "status": status,
                "wrong_if": str(row.get("wrong_if", "")),
                "source_path": "reference/hyperparams.yaml",
                "source_line": line_no,
                "source_hash": fhash,
                "title": f"{row.get('knob', hid)} = {row.get('default')}",
                "metadata_json": json.dumps(row, sort_keys=True),
                "text": text,
            }
            for ev in row.get("evidence") or []:
                edges.add((hid, "derived_from", _resolve_target(str(ev))))
            if row.get("supersedes"):
                sup_id = str(row["supersedes"]).strip()
                edges.add((hid, "supersedes", sup_id))
                superseded_targets.add(sup_id)

    kr_path = root / "reference" / "kill_rules.yaml"
    if kr_path.is_file():
        fhash = _sha256_file(kr_path)
        krs, klines = load_yaml_records(kr_path, "kill_rules")
        for row, line_no in zip(krs, klines):
            kid = str(row.get("id", f"KILL-{line_no}"))
            arch = _normalize_scope_list(row.get("arch"), "ALL")
            obj = _normalize_scope_list(row.get("obj"), "ALL")
            stage = _normalize_scope_list(row.get("stage"), "ALL")
            basis = str(row.get("basis", "MEASURED")).upper()
            status = str(row.get("status", "retracted" if basis == "RETRACTED" else "active")).lower()
            triage_ref = str(row.get("triage", ""))
            text = (
                f"{kid} [{row.get('severity', 'ABORT')}] {row.get('metric', '')} {row.get('op', '')} "
                f"{row.get('threshold')} | {row.get('title', '')} | triage={triage_ref} | "
                f"recovery={row.get('recovery', '')} | wrong_if={row.get('wrong_if', '')}"
            )
            nodes[kid] = {
                "node_id": kid,
                "layer": "L1",
                "tier": str(row.get("tier", "T1:UNIV")),
                "arch": _encode_scope(arch),
                "obj": _encode_scope(obj),
                "stage": _encode_scope(stage),
                "basis": basis,
                "confidence": str(row.get("confidence", "HIGH")).upper(),
                "status": status,
                "wrong_if": str(row.get("wrong_if", "")),
                "source_path": "reference/kill_rules.yaml",
                "source_line": line_no,
                "source_hash": fhash,
                "title": str(row.get("title") or f"{row.get('metric')} {row.get('op')} {row.get('threshold')}"),
                "metadata_json": json.dumps(row, sort_keys=True),
                "text": text,
            }
            if triage_ref:
                edges.add((kid, "triggers_triage", _resolve_target(triage_ref)))
            for ev in row.get("evidence") or []:
                edges.add((kid, "derived_from", _resolve_target(str(ev))))

    # Pass 3: Cross-link L2 chapters to cited rules & triage playbooks
    for layer, rel_path, _, _, body, doc_id in md_docs:
        if layer != "L2":
            continue
        for rid in set(re.findall(r"\bRLC-\d+\b", body)):
            if rid in nodes:
                edges.add((doc_id, "supports", rid))
        for tref in set(re.findall(r"playbooks/triage/(?:T[0-9A-Za-z_-]+|00_master_triage_loop)\.md", body)):
            if tref in path_to_node:
                edges.add((doc_id, "triggers_triage", path_to_node[tref]))

    # Mark superseded nodes (without overriding explicit retracted status)
    for target_id in superseded_targets:
        if target_id in nodes and nodes[target_id]["status"] == "active":
            nodes[target_id]["status"] = "superseded"

    # Write SQLite DB atomically
    conn = sqlite3.connect(str(tmp_db))
    try:
        conn.executescript(
            """
            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE nodes (
                node_id TEXT PRIMARY KEY,
                layer TEXT NOT NULL,
                tier TEXT NOT NULL,
                arch TEXT NOT NULL,
                obj TEXT NOT NULL,
                stage TEXT NOT NULL,
                basis TEXT NOT NULL,
                confidence TEXT NOT NULL,
                status TEXT NOT NULL,
                wrong_if TEXT NOT NULL,
                source_path TEXT NOT NULL,
                source_line INTEGER NOT NULL,
                source_hash TEXT NOT NULL,
                title TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                text TEXT NOT NULL
            );
            CREATE TABLE edges (
                src_id TEXT NOT NULL,
                rel TEXT NOT NULL,
                dst_id TEXT NOT NULL,
                PRIMARY KEY (src_id, rel, dst_id)
            );
            CREATE VIRTUAL TABLE fts_nodes USING fts5(
                node_id,
                title,
                text,
                wrong_if,
                tokenize='unicode61'
            );
            CREATE INDEX idx_nodes_layer_status ON nodes(layer, status);
            CREATE INDEX idx_edges_src ON edges(src_id);
            CREATE INDEX idx_edges_dst ON edges(dst_id);
            """
        )

        for nid in sorted(nodes):
            n = nodes[nid]
            conn.execute(
                """
                INSERT INTO nodes (
                    node_id, layer, tier, arch, obj, stage, basis, confidence, status,
                    wrong_if, source_path, source_line, source_hash, title, metadata_json, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    n["node_id"],
                    n["layer"],
                    n["tier"],
                    n["arch"],
                    n["obj"],
                    n["stage"],
                    n["basis"],
                    n["confidence"],
                    n["status"],
                    n["wrong_if"],
                    n["source_path"],
                    n["source_line"],
                    n["source_hash"],
                    n["title"],
                    n["metadata_json"],
                    n["text"],
                ),
            )
            conn.execute(
                "INSERT INTO fts_nodes (node_id, title, text, wrong_if) VALUES (?, ?, ?, ?)",
                (n["node_id"], n["title"], n["text"], n["wrong_if"]),
            )

        for src_id, rel, dst_id in sorted(edges):
            conn.execute(
                "INSERT OR IGNORE INTO edges (src_id, rel, dst_id) VALUES (?, ?, ?)",
                (src_id, rel, dst_id),
            )

        built_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        meta_rows = [
            ("schema_version", SCHEMA_VERSION),
            ("generation_hash", gen_hash),
            ("built_at", built_at),
            ("node_count", str(len(nodes))),
            ("edge_count", str(len(edges))),
        ]
        conn.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", meta_rows)
        conn.commit()
    finally:
        conn.close()

    os.replace(tmp_db, db_path)
    generated_queries = _generate_query_indices(root, nodes, edges) if write_queries else []

    return {
        "ok": True,
        "db_path": str(db_path),
        "generation_hash": gen_hash,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "queries_written": generated_queries,
    }


def _doc_sort_key(rel_path: str) -> tuple[int, str]:
    if rel_path.startswith("core/"):
        return (0, rel_path)
    if rel_path.startswith("architectures/"):
        return (1, rel_path)
    if rel_path.startswith("playbooks/"):
        return (2, rel_path)
    if rel_path.startswith("skills/"):
        return (3, rel_path)
    if rel_path.startswith("ops/"):
        return (4, rel_path)
    return (5, rel_path)


def _short_cell(text: str, max_words: int = 18) -> str:
    clean = re.sub(r"\s+", " ", text.replace("|", "/")).strip()
    words = clean.split()
    if len(words) > max_words:
        return " ".join(words[:max_words]) + "..."
    return clean


def _generate_query_indices(
    root: Path,
    nodes: Mapping[str, Mapping[str, Any]],
    edges: set[tuple[str, str, str]],
) -> list[str]:
    """Generate compact `queries/by-symptom.md`, `by-architecture.md`, and `by-objective.md`."""
    qdir = root / "queries"
    qdir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    active_nodes = [n for n in nodes.values() if n["status"] == "active"]

    # 1. by-symptom.md
    triage_nodes = sorted(
        [n for n in active_nodes if n["source_path"].startswith("playbooks/triage/")],
        key=lambda x: x["source_path"],
    )
    kill_nodes = sorted(
        [n for n in active_nodes if n["source_path"] == "reference/kill_rules.yaml"],
        key=lambda x: x["node_id"],
    )
    bug_classes: dict[str, list[str]] = {}
    for n in active_nodes:
        if n["source_path"] == "reference/bugs.jsonl":
            meta = json.loads(n["metadata_json"])
            bc = str(meta.get("bug_class", "Other"))
            bug_classes.setdefault(bc, []).append(n["node_id"])

    sym_lines = [
        "# Query Index — By Symptom",
        "",
        "Auto-generated by `scripts/rlc.py build --write-queries`. Do not edit by hand.",
        "",
        "## Triage Loops",
        "",
        "| Triage Doc | Symptoms / Focus | Path |",
        "|---|---|---|",
    ]
    for tn in triage_nodes:
        meta = json.loads(tn["metadata_json"])
        syms = ", ".join(str(s) for s in (meta.get("symptoms") or [])) or _short_cell(tn["title"], 12)
        sym_lines.append(f"| `{tn['node_id']}` | {_short_cell(syms, 16)} | `{tn['source_path']}` |")
    if not triage_nodes:
        sym_lines.append("| (none) | No triage playbooks indexed yet | - |")

    sym_lines += [
        "",
        "## Active Kill Rules",
        "",
        "| Kill ID | Scope | Predicate | Triage Link |",
        "|---|---|---|---|",
    ]
    for kn in kill_nodes:
        meta = json.loads(kn["metadata_json"])
        scope = ",".join(_decode_scope(kn["arch"])) + " / " + ",".join(_decode_scope(kn["obj"]))
        pred = f"{meta.get('metric')} {meta.get('op')} {meta.get('threshold')}"
        sym_lines.append(
            f"| `{kn['node_id']}` | {_short_cell(scope, 10)} | `{pred}` | `{meta.get('triage', '-')}` |"
        )
    if not kill_nodes:
        sym_lines.append("| (none) | - | - | - |")

    if bug_classes:
        sym_lines += [
            "",
            "## Runtime Bug Classes (`reference/bugs.jsonl`)",
            "",
            "| Bug Class | Count | Sample IDs |",
            "|---|---|---|",
        ]
        for bc in sorted(bug_classes):
            ids = sorted(bug_classes[bc])
            sample = ", ".join(ids[:4])
            sym_lines.append(f"| {_short_cell(bc, 8)} | {len(ids)} | {sample} |")

    sym_path = qdir / "by-symptom.md"
    sym_path.write_text("\n".join(sym_lines) + "\n", encoding="utf-8")
    written.append(sym_path.relative_to(root).as_posix())

    # 2. by-architecture.md
    arch_lines = [
        "# Query Index — By Architecture",
        "",
        "Auto-generated by `scripts/rlc.py build --write-queries`. Do not edit by hand.",
        "",
        "| Architecture | Chapters & Guides | Active Rules / Knobs / Kills |",
        "|---|---|---|",
    ]
    for arch in ("ALL", "DENSE", "MOE_SHARED", "MOE_NOSHARED", "DELTANET", "LOOPED"):
        docs = sorted(
            (
                n["source_path"]
                for n in active_nodes
                if (n["layer"] == "L2" or n["source_path"].startswith("ops/"))
                and arch in _decode_scope(n["arch"])
            ),
            key=_doc_sort_key,
        )
        l1_ids = sorted(
            n["node_id"]
            for n in active_nodes
            if n["layer"] == "L1"
            and n["source_path"] != "reference/bugs.jsonl"
            and not n["source_path"].endswith(".md")
            and arch in _decode_scope(n["arch"])
        )
        doc_cell = ", ".join(docs) if docs else "-"
        id_cell = ", ".join(l1_ids[:6]) + (f" (+{len(l1_ids) - 6})" if len(l1_ids) > 6 else "") if l1_ids else "-"
        arch_lines.append(f"| `{arch}` | {_short_cell(doc_cell, 28)} | {_short_cell(id_cell, 16)} |")

    arch_path = qdir / "by-architecture.md"
    arch_path.write_text("\n".join(arch_lines) + "\n", encoding="utf-8")
    written.append(arch_path.relative_to(root).as_posix())

    # 3. by-objective.md
    obj_lines = [
        "# Query Index — By Objective",
        "",
        "Auto-generated by `scripts/rlc.py build --write-queries`. Do not edit by hand.",
        "",
        "| Objective | Chapters & Guides | Active Rules / Knobs / Kills |",
        "|---|---|---|",
    ]
    for obj in ("ALL", "SFT", "DISTILL", "DPO", "FTPO", "RLVR", "MULTITURN", "MERGE", "SERVE", "EVAL", "OPS"):
        docs = sorted(
            (
                n["source_path"]
                for n in active_nodes
                if (n["layer"] == "L2" or n["source_path"].startswith("ops/"))
                and obj in _decode_scope(n["obj"])
            ),
            key=_doc_sort_key,
        )
        l1_ids = sorted(
            n["node_id"]
            for n in active_nodes
            if n["layer"] == "L1"
            and n["source_path"] != "reference/bugs.jsonl"
            and not n["source_path"].endswith(".md")
            and obj in _decode_scope(n["obj"])
        )
        doc_cell = ", ".join(docs) if docs else "-"
        id_cell = ", ".join(l1_ids[:6]) + (f" (+{len(l1_ids) - 6})" if len(l1_ids) > 6 else "") if l1_ids else "-"
        obj_lines.append(f"| `{obj}` | {_short_cell(doc_cell, 28)} | {_short_cell(id_cell, 16)} |")

    obj_path = qdir / "by-objective.md"
    obj_path.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
    written.append(obj_path.relative_to(root).as_posix())

    return written


# ---------------------------------------------------------------------------
# DB Open & Freshness Check
# ---------------------------------------------------------------------------
class StaleDBError(RuntimeError):
    """Raised when `build/rlc.db` is missing or stale relative to Git sources."""


def _open_db(root: Path, allow_stale: bool = False) -> sqlite3.Connection:
    db_path = root / "build" / "rlc.db"
    if not db_path.is_file():
        raise StaleDBError(f"Database not found at {db_path}; run `python3 scripts/rlc.py build` first.")
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    if not allow_stale:
        row = conn.execute("SELECT value FROM meta WHERE key = 'generation_hash'").fetchone()
        expected = compute_generation_hash(root)
        if row is None or row["value"] != expected:
            conn.close()
            raise StaleDBError(
                "Stale or mismatched build/rlc.db (generation_hash differs from disk sources); "
                "run `python3 scripts/rlc.py build` to rebuild."
            )
    return conn


def _row_to_node_dict(row: sqlite3.Row, include_text: bool = True) -> dict[str, Any]:
    out = {
        "node_id": row["node_id"],
        "layer": row["layer"],
        "tier": row["tier"],
        "arch": _decode_scope(row["arch"]),
        "obj": _decode_scope(row["obj"]),
        "stage": _decode_scope(row["stage"]),
        "basis": row["basis"],
        "confidence": row["confidence"],
        "status": row["status"],
        "wrong_if": row["wrong_if"],
        "source_path": row["source_path"],
        "source_line": row["source_line"],
        "source_hash": row["source_hash"],
        "title": row["title"],
        "metadata": json.loads(row["metadata_json"]),
    }
    if include_text:
        out["text"] = row["text"]
    return out


# ---------------------------------------------------------------------------
# Query Subcommands: search, get, trace, triage
# ---------------------------------------------------------------------------
def _build_fts_queries(raw_query: str) -> list[str]:
    tokens = [t for t in re.findall(r"[A-Za-z0-9_]+", raw_query) if t]
    if not tokens:
        return []
    quoted = [f'"{t}"' for t in tokens]
    if len(quoted) == 1:
        return [quoted[0]]
    return [" AND ".join(quoted), " OR ".join(quoted)]


def _parse_scope_filter(
    raw: str | None,
    valid_set: frozenset[str],
    flag_name: str,
) -> list[str]:
    """Parse and validate comma-separated `--arch`, `--obj`, or `--stage` CLI filters."""
    if raw is None or not str(raw).strip():
        return []
    tokens = [tok.strip().upper() for tok in str(raw).split(",") if tok.strip()]
    bad = [tok for tok in tokens if tok not in valid_set]
    if bad:
        raise ValueError(
            f"Invalid --{flag_name} value(s): {bad}; allowed={sorted(valid_set)}"
        )
    return list(dict.fromkeys(tokens))


def _append_scope_where(
    where_parts: list[str],
    params: list[Any],
    col: str,
    tokens: Sequence[str],
) -> None:
    if not tokens:
        return
    clauses: list[str] = []
    for tok in tokens:
        clauses.append(f"{col} LIKE ?")
        params.append(f"%|{tok}|%")
    if "ALL" not in tokens:
        clauses.append(f"{col} LIKE '%|ALL|%'")
    where_parts.append("(" + " OR ".join(clauses) + ")")


def search_db(
    root: Path,
    query: str,
    *,
    arch: str | None = None,
    obj: str | None = None,
    stage: str | None = None,
    layers: Sequence[str] | None = None,
    max_bytes: int = 4000,
    include_history: bool = False,
    allow_stale: bool = False,
) -> dict[str, Any]:
    """Run FTS5 BM25 search with exact SQL scope filters (comma-separated allowed) and hard output byte cap."""
    max_bytes = _validate_max_bytes(max_bytes)
    arch_tokens = _parse_scope_filter(arch, VALID_ARCHS, "arch")
    obj_tokens = _parse_scope_filter(obj, VALID_OBJS, "obj")
    stage_tokens = _parse_scope_filter(stage, VALID_STAGES, "stage")

    conn = _open_db(root, allow_stale=allow_stale)
    try:
        where_parts: list[str] = []
        params: list[Any] = []

        if not include_history:
            where_parts.append("n.status = 'active'")
        _append_scope_where(where_parts, params, "n.arch", arch_tokens)
        _append_scope_where(where_parts, params, "n.obj", obj_tokens)
        _append_scope_where(where_parts, params, "n.stage", stage_tokens)
        if layers:
            norm_layers = [l.strip().upper() for l in layers if l.strip()]
            invalid_layers = [l for l in norm_layers if l not in VALID_LAYERS]
            if invalid_layers:
                raise ValueError(
                    f"Unknown layer filter(s) {invalid_layers}; allowed: {', '.join(sorted(VALID_LAYERS))}"
                )
            if norm_layers:
                placeholders = ",".join("?" for _ in norm_layers)
                where_parts.append(f"n.layer IN ({placeholders})")
                params.extend(norm_layers)

        where_sql = (" AND " + " AND ".join(where_parts)) if where_parts else ""
        rows: list[sqlite3.Row] = []

        for fts_q in _build_fts_queries(query):
            sql = (
                "SELECT n.*, bm25(fts_nodes) AS rank "
                "FROM fts_nodes JOIN nodes n ON fts_nodes.node_id = n.node_id "
                f"WHERE fts_nodes MATCH ? {where_sql} "
                "ORDER BY rank ASC, n.layer ASC, n.node_id ASC LIMIT 50"
            )
            rows = conn.execute(sql, [fts_q, *params]).fetchall()
            if rows:
                break

        if not rows and query.strip():
            like = f"%{query.strip()}%"
            sql = (
                "SELECT n.*, 0.0 AS rank FROM nodes n "
                f"WHERE (n.node_id LIKE ? OR n.title LIKE ? OR n.text LIKE ? OR n.wrong_if LIKE ?) {where_sql} "
                "ORDER BY n.layer ASC, n.node_id ASC LIMIT 50"
            )
            rows = conn.execute(sql, [like, like, like, like, *params]).fetchall()

        results: list[dict[str, Any]] = []
        truncated = False
        overhead = len(json.dumps({"query": query, "truncated": True, "count": 999, "results": []}).encode("utf-8"))
        used_bytes = overhead

        for r in rows:
            snippet_src = re.sub(r"\s+", " ", r["text"]).strip()
            snippet = snippet_src[:260] + ("..." if len(snippet_src) > 260 else "")
            item = {
                "node_id": r["node_id"],
                "layer": r["layer"],
                "tier": r["tier"],
                "arch": _decode_scope(r["arch"]),
                "obj": _decode_scope(r["obj"]),
                "stage": _decode_scope(r["stage"]),
                "basis": r["basis"],
                "confidence": r["confidence"],
                "status": r["status"],
                "title": r["title"],
                "wrong_if": r["wrong_if"],
                "source_path": f"{r['source_path']}:{r['source_line']}",
                "source_hash": r["source_hash"][:16],
                "snippet": snippet,
            }
            item_size = len(json.dumps(item).encode("utf-8")) + 4
            if results and used_bytes + item_size > max_bytes:
                truncated = True
                break
            if not results and used_bytes + item_size > max_bytes:
                # Trim snippet so at least 1 hit fits inside tight max_bytes
                room = max(40, max_bytes - used_bytes - 180)
                item["snippet"] = snippet[:room]
                item["wrong_if"] = item["wrong_if"][: max(20, room // 2)]
                results.append(item)
                truncated = len(rows) > 1
                break
            results.append(item)
            used_bytes += item_size

        return {
            "query": query,
            "count": len(results),
            "total_matches": len(rows),
            "truncated": truncated,
            "max_bytes": max_bytes,
            "results": results,
        }
    finally:
        conn.close()


def list_nodes(
    root: Path,
    *,
    arch: str | None = None,
    obj: str | None = None,
    stage: str | None = None,
    layers: Sequence[str] | None = None,
    max_bytes: int = 8000,
    include_history: bool = False,
    allow_stale: bool = False,
) -> dict[str, Any]:
    """List DB nodes filtered by comma-separated scope enums (`--arch`, `--obj`, `--stage`, `--layer`)."""
    max_bytes = _validate_max_bytes(max_bytes)
    arch_tokens = _parse_scope_filter(arch, VALID_ARCHS, "arch")
    obj_tokens = _parse_scope_filter(obj, VALID_OBJS, "obj")
    stage_tokens = _parse_scope_filter(stage, VALID_STAGES, "stage")

    conn = _open_db(root, allow_stale=allow_stale)
    try:
        where_parts: list[str] = []
        params: list[Any] = []
        if not include_history:
            where_parts.append("n.status = 'active'")
        _append_scope_where(where_parts, params, "n.arch", arch_tokens)
        _append_scope_where(where_parts, params, "n.obj", obj_tokens)
        _append_scope_where(where_parts, params, "n.stage", stage_tokens)
        if layers:
            norm_layers = [l.strip().upper() for l in layers if l.strip()]
            invalid_layers = [l for l in norm_layers if l not in VALID_LAYERS]
            if invalid_layers:
                raise ValueError(
                    f"Unknown layer filter(s) {invalid_layers}; allowed: {', '.join(sorted(VALID_LAYERS))}"
                )
            if norm_layers:
                placeholders = ",".join("?" for _ in norm_layers)
                where_parts.append(f"n.layer IN ({placeholders})")
                params.extend(norm_layers)

        where_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
        rows = conn.execute(
            f"SELECT n.* FROM nodes n {where_sql} ORDER BY n.layer ASC, n.node_id ASC",
            params,
        ).fetchall()

        results: list[dict[str, Any]] = []
        truncated = False
        used_bytes = 128
        for r in rows:
            item = {
                "node_id": r["node_id"],
                "layer": r["layer"],
                "tier": r["tier"],
                "arch": _decode_scope(r["arch"]),
                "obj": _decode_scope(r["obj"]),
                "stage": _decode_scope(r["stage"]),
                "basis": r["basis"],
                "confidence": r["confidence"],
                "status": r["status"],
                "title": r["title"],
                "source_path": f"{r['source_path']}:{r['source_line']}",
            }
            item_size = len(json.dumps(item).encode("utf-8")) + 4
            if results and used_bytes + item_size > max_bytes:
                truncated = True
                break
            results.append(item)
            used_bytes += item_size

        return {
            "count": len(results),
            "total_matches": len(rows),
            "truncated": truncated,
            "max_bytes": max_bytes,
            "results": results,
        }
    finally:
        conn.close()


def get_node(root: Path, node_id: str, *, allow_stale: bool = False) -> dict[str, Any] | None:
    conn = _open_db(root, allow_stale=allow_stale)
    try:
        row = conn.execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
        if row is None:
            row = conn.execute("SELECT * FROM nodes WHERE lower(node_id) = lower(?)", (node_id,)).fetchone()
        if row is None:
            return None
        nid = row["node_id"]
        out_edges = [
            {"rel": e["rel"], "dst_id": e["dst_id"]}
            for e in conn.execute("SELECT rel, dst_id FROM edges WHERE src_id = ? ORDER BY rel, dst_id", (nid,))
        ]
        in_edges = [
            {"src_id": e["src_id"], "rel": e["rel"]}
            for e in conn.execute("SELECT src_id, rel FROM edges WHERE dst_id = ? ORDER BY rel, src_id", (nid,))
        ]
        node = _row_to_node_dict(row, include_text=True)
        node["outgoing_edges"] = out_edges
        node["incoming_edges"] = in_edges
        return node
    finally:
        conn.close()


def trace_node(
    root: Path,
    node_id: str,
    *,
    include_history: bool = False,
    allow_stale: bool = False,
) -> dict[str, Any] | None:
    """Walk provenance edges from `node_id` down to L0 source files and hashes."""
    conn = _open_db(root, allow_stale=allow_stale)
    try:
        start = conn.execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
        if start is None:
            start = conn.execute("SELECT * FROM nodes WHERE lower(node_id) = lower(?)", (node_id,)).fetchone()
        if start is None:
            return None

        start_id = start["node_id"]
        visited: set[str] = {start_id}
        queue: deque[str] = deque([start_id])
        chain_nodes: list[dict[str, Any]] = []
        traversed_edges: list[dict[str, str]] = []
        seen_edges: set[tuple[str, str, str]] = set()
        external_targets: list[dict[str, str]] = []

        def _add_edge(src_id: str, rel: str, dst_id: str) -> None:
            key = (src_id, rel, dst_id)
            if key not in seen_edges:
                seen_edges.add(key)
                traversed_edges.append({"src_id": src_id, "rel": rel, "dst_id": dst_id})

        follow_rels = {"derived_from", "triggers_triage", "verified_by"}
        if include_history:
            follow_rels.add("supersedes")

        while queue:
            cur_id = queue.popleft()
            cur_row = conn.execute("SELECT * FROM nodes WHERE node_id = ?", (cur_id,)).fetchone()
            if cur_row is None:
                continue
            if cur_id != start_id and not include_history and cur_row["status"] != "active":
                continue
            chain_nodes.append(
                {
                    "node_id": cur_row["node_id"],
                    "layer": cur_row["layer"],
                    "tier": cur_row["tier"],
                    "status": cur_row["status"],
                    "basis": cur_row["basis"],
                    "title": cur_row["title"],
                    "source_path": cur_row["source_path"],
                    "source_line": cur_row["source_line"],
                    "source_hash": cur_row["source_hash"],
                }
            )
            e_rows = conn.execute(
                "SELECT src_id, rel, dst_id FROM edges WHERE src_id = ? ORDER BY rel, dst_id",
                (cur_id,),
            ).fetchall()
            for e in e_rows:
                rel = e["rel"]
                dst = e["dst_id"]
                if rel not in follow_rels:
                    continue
                _add_edge(cur_id, rel, dst)
                dst_row = conn.execute("SELECT status FROM nodes WHERE node_id = ?", (dst,)).fetchone()
                if dst_row is None:
                    external_targets.append({"from": cur_id, "rel": rel, "target": dst})
                    continue
                if not include_history and dst_row["status"] != "active":
                    continue
                if dst not in visited:
                    visited.add(dst)
                    queue.append(dst)

            if include_history:
                # Also show newer nodes that superseded this node
                rev_rows = conn.execute(
                    "SELECT src_id, rel, dst_id FROM edges WHERE dst_id = ? AND rel = 'supersedes'",
                    (cur_id,),
                ).fetchall()
                for e in rev_rows:
                    src = e["src_id"]
                    _add_edge(src, "supersedes", cur_id)
                    if src not in visited:
                        visited.add(src)
                        queue.append(src)

        l0_sources = [n for n in chain_nodes if n["layer"] == "L0"]
        return {
            "root_node": start_id,
            "include_history": include_history,
            "nodes": chain_nodes,
            "edges": traversed_edges,
            "external_targets": external_targets,
            "l0_sources": l0_sources,
        }
    finally:
        conn.close()


def _token_in_text(tok: str, text_low: str) -> bool:
    if len(tok) <= 2:
        return bool(re.search(rf"\b{re.escape(tok)}\b", text_low))
    return tok in text_low


def triage_symptom(
    root: Path,
    symptom: str,
    *,
    arch: str | None = None,
    obj: str | None = None,
    max_bytes: int = 16000,
    allow_stale: bool = False,
) -> dict[str, Any]:
    """Return matching dual-format L2 triage playbooks + scoped L1 kill rules + matching bug patterns."""
    max_bytes = _validate_max_bytes(max_bytes)
    arch_tokens = _parse_scope_filter(arch, VALID_ARCHS, "arch")
    obj_tokens = _parse_scope_filter(obj, VALID_OBJS, "obj")

    conn = _open_db(root, allow_stale=allow_stale)
    try:
        sym_low = symptom.strip().lower()
        sym_norm = re.sub(r"[^a-z0-9]+", "_", sym_low).strip("_")
        sym_tokens = {tok for tok in re.findall(r"[a-z0-9]+", sym_low) if len(tok) >= 2}

        # Check explicit alias map (e.g. offtarget_vocab_energy / lm_head -> T2_kl_spike.md)
        alias_paths: set[str] = set()
        alias_bug_tokens: set[str] = set()
        for key in ({sym_low, sym_norm} | sym_tokens):
            if key in TRIAGE_SYMPTOM_ALIASES:
                target_pb, extra_kw = TRIAGE_SYMPTOM_ALIASES[key]
                alias_paths.add(target_pb)
                alias_bug_tokens.update(extra_kw)

        triage_rows = conn.execute(
            "SELECT * FROM nodes WHERE layer = 'L2' AND status = 'active' AND source_path LIKE 'playbooks/triage/%' ORDER BY source_path"
        ).fetchall()

        scored_playbooks: list[tuple[int, sqlite3.Row]] = []
        for r in triage_rows:
            score = 0
            meta = json.loads(r["metadata_json"])
            syms = [str(s).lower() for s in (meta.get("symptoms") or [])]
            sym_meta_tokens: set[str] = set()
            for s in syms:
                sym_meta_tokens.update(tok for tok in re.findall(r"[a-z0-9]+", s) if len(tok) >= 2)

            if r["source_path"] in alias_paths:
                score += 12
            if sym_low in r["node_id"].lower() or sym_low in r["source_path"].lower():
                score += 10
            if any(sym_low in s or s in sym_low or sym_norm == re.sub(r"[^a-z0-9]+", "_", s).strip("_") for s in syms):
                score += 8
            if sym_tokens and (sym_tokens & sym_meta_tokens):
                score += 3 * len(sym_tokens & sym_meta_tokens)
            if sym_low in r["title"].lower() or (sym_tokens and all(_token_in_text(t, r["title"].lower()) for t in sym_tokens)):
                score += 6
            text_low = r["text"].lower()
            overlap = sum(1 for tok in sym_tokens if _token_in_text(tok, text_low))
            score += overlap
            if score > 0:
                scored_playbooks.append((score, r))

        scored_playbooks.sort(key=lambda pair: (-pair[0], pair[1]["source_path"]))
        if scored_playbooks and scored_playbooks[0][0] >= 8:
            scored_playbooks = [pair for pair in scored_playbooks if pair[0] >= 4]

        matched_playbooks = [_row_to_node_dict(r, include_text=True) for _, r in scored_playbooks]
        matched_pb_ids = {pb["node_id"] for pb in matched_playbooks}

        # Filter active kill rules by comma-separated (arch, obj) and linkage/symptom match
        where_parts = ["status = 'active'", "source_path = 'reference/kill_rules.yaml'"]
        params: list[Any] = []
        _append_scope_where(where_parts, params, "arch", arch_tokens)
        _append_scope_where(where_parts, params, "obj", obj_tokens)
        kr_rows = conn.execute(
            f"SELECT * FROM nodes WHERE {' AND '.join(where_parts)} ORDER BY node_id",
            params,
        ).fetchall()

        matched_kills: list[dict[str, Any]] = []
        for kr in kr_rows:
            dsts = {
                e["dst_id"]
                for e in conn.execute(
                    "SELECT dst_id FROM edges WHERE src_id = ? AND rel = 'triggers_triage'",
                    (kr["node_id"],),
                )
            }
            text_low = kr["text"].lower()
            if (
                (dsts & matched_pb_ids)
                or sym_low in text_low
                or sym_norm in text_low
                or any(_token_in_text(t, text_low) for t in sym_tokens)
            ):
                matched_kills.append(_row_to_node_dict(kr, include_text=False))

        # Matching bug ledger entries (tokenized on _ / - + symptom aliases, direct tokens weighted 2x)
        bug_rows = conn.execute(
            "SELECT * FROM nodes WHERE status = 'active' AND source_path = 'reference/bugs.jsonl' ORDER BY node_id"
        ).fetchall()
        extra_alias_tokens = alias_bug_tokens - sym_tokens
        scored_bugs: list[tuple[int, sqlite3.Row]] = []
        for br in bug_rows:
            bl = br["text"].lower()
            bscore = 0
            if sym_low in bl or (sym_norm and sym_norm in bl):
                bscore += 6
            bscore += 2 * sum(1 for t in sym_tokens if _token_in_text(t, bl))
            bscore += sum(1 for t in extra_alias_tokens if _token_in_text(t, bl))
            if bscore > 0:
                scored_bugs.append((bscore, br))
        scored_bugs.sort(key=lambda pair: (-pair[0], pair[1]["node_id"]))
        matched_bugs = [_row_to_node_dict(br, include_text=False) for _, br in scored_bugs[:10]]

        return {
            "symptom": symptom,
            "arch": ",".join(arch_tokens) if arch_tokens else "ALL",
            "obj": ",".join(obj_tokens) if obj_tokens else "ALL",
            "max_bytes": max_bytes,
            "playbooks": matched_playbooks,
            "kill_rules": matched_kills,
            "related_bugs": matched_bugs,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Linter: Mechanical Enforcement of ALL 16 Writing Rules (R01..R16)
# ---------------------------------------------------------------------------
@dataclass
class LintViolation:
    rule: str
    path: str
    location: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _strip_fenced_code(text: str) -> list[tuple[int, str]]:
    """Return `(1-based line_no, line)` for all lines outside fenced code blocks."""
    out: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for idx, line in enumerate(text.splitlines(), start=1):
        m = re.match(r"^\s*(`{3,}|~{3,})", line)
        if m:
            marker = m.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                continue
            if marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                continue
        if not in_fence:
            out.append((idx, line))
    return out


def _extract_mermaid_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    lines = text.splitlines()
    in_m = False
    buf: list[str] = []
    for line in lines:
        if not in_m and re.match(r"^\s*```mermaid\s*$", line, re.IGNORECASE):
            in_m = True
            buf = []
            continue
        if in_m:
            if re.match(r"^\s*```\s*$", line):
                blocks.append("\n".join(buf))
                in_m = False
            else:
                buf.append(line)
    return blocks


def _count_mermaid_nodes(block: str) -> int:
    node_ids: set[str] = set()
    for line in block.splitlines():
        s = line.strip()
        if not s or s.startswith("%%") or s.startswith("flowchart") or s.startswith("graph") or s.startswith("subgraph") or s == "end":
            continue
        # Strip quoted node/edge labels so words before '(' inside quotes are never mistaken for node IDs
        s_clean = re.sub(r'"[^"]*"', '""', s)
        for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9_-]*)\s*(?:\[|\{|\(|-->|---)", s_clean):
            nid = m.group(1)
            if nid.lower() not in ("flowchart", "graph", "td", "lr", "rl", "bt", "subgraph", "end", "style", "class"):
                node_ids.add(nid)
        for m in re.finditer(r"(?:-->|---)(?:\|[^|]*\|)?\s*([A-Za-z][A-Za-z0-9_-]*)", s_clean):
            node_ids.add(m.group(1))
    return len(node_ids)


def _ast_symbols_in_file(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    syms: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            syms.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    syms.add(tgt.id)
    return syms


def _check_closed_axes(
    row: Mapping[str, Any],
    rel_path: str,
    rid: str,
    violations: list[LintViolation],
) -> None:
    tier = row.get("tier")
    if tier not in VALID_TIERS:
        violations.append(LintViolation("R02", rel_path, rid, f"invalid or missing tier={tier!r}"))
    for field_name, valid_set in (("arch", VALID_ARCHS), ("obj", VALID_OBJS), ("stage", VALID_STAGES)):
        raw_v = row.get(field_name)
        if raw_v is None or (isinstance(raw_v, list) and not raw_v):
            violations.append(LintViolation("R02", rel_path, rid, f"missing closed-enum field {field_name!r}"))
            continue
        vals = _normalize_scope_list(raw_v)
        bad = [v for v in vals if v not in valid_set]
        if bad:
            violations.append(
                LintViolation("R02", rel_path, rid, f"invalid {field_name} values {bad}; allowed={sorted(valid_set)}")
            )
    basis = str(row.get("basis") or "").upper()
    conf = str(row.get("confidence") or "").upper()
    if basis not in VALID_BASES:
        violations.append(LintViolation("R02", rel_path, rid, f"invalid or missing basis={row.get('basis')!r}"))
    if conf not in VALID_CONFIDENCES:
        violations.append(LintViolation("R02", rel_path, rid, f"invalid or missing confidence={row.get('confidence')!r}"))
    if basis in ("PILOT", "CONFOUNDED") or tier == "T3:RUN":
        if conf not in ("DIRECTIONAL", "LOW"):
            violations.append(
                LintViolation(
                    "R02",
                    rel_path,
                    rid,
                    f"basis={basis}/tier={tier} must cap confidence at DIRECTIONAL/LOW, got {conf}",
                )
            )
    if conf in ("HARD_ASSERT", "HIGH"):
        if basis not in ("DERIVED", "MEASURED") or row.get("confounded") is True:
            violations.append(
                LintViolation(
                    "R02",
                    rel_path,
                    rid,
                    f"confidence={conf} requires unconfounded DERIVED/MEASURED basis, got basis={basis} confounded={row.get('confounded')}",
                )
            )


def _gfm_slug(heading_text: str) -> str:
    """Compute GitHub Flavored Markdown heading anchor slug (excluding Pandoc {#id})."""
    # Strip inline HTML tags, convert markdown links [label](url) -> label, strip backticks/emphasis
    s = re.sub(r"<[^>]+>", "", heading_text)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = s.replace("`", "").replace("*", "")
    s = s.strip().lower()
    # Keep unicode word chars (alnum + _), whitespace, and hyphens; drop other punctuation
    s = re.sub(r"[^\w\s-]", "", s)
    return s.replace(" ", "-")


def _extract_md_anchors(md_path: Path, cache: dict[Path, set[str]]) -> set[str]:
    """Return all valid GitHub Flavored Markdown `#anchor` targets (explicit HTML IDs + GFM heading slugs)."""
    resolved = md_path.resolve()
    if resolved in cache:
        return cache[resolved]
    anchors: set[str] = set()
    if not resolved.is_file():
        cache[resolved] = anchors
        return anchors
    raw = resolved.read_text(encoding="utf-8")
    _, body, _ = extract_frontmatter(raw)
    slug_counts: dict[str, int] = {}
    for _, line in _strip_fenced_code(body):
        for m_id in HTML_ANCHOR_ID_RE.finditer(line):
            anchors.add(m_id.group(1).strip().lower())
        m_h = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
        if m_h:
            heading = re.sub(r"\s+#+\s*$", "", m_h.group(1)).strip()
            slug = _gfm_slug(heading)
            if slug:
                cnt = slug_counts.get(slug, 0)
                anchors.add(slug if cnt == 0 else f"{slug}-{cnt}")
                slug_counts[slug] = cnt + 1
    cache[resolved] = anchors
    return anchors


def _is_weak_evidence_fact(fact: Mapping[str, Any]) -> bool:
    basis = str(fact.get("basis") or "").upper()
    tier = str(fact.get("tier") or "")
    return (
        basis in ("CONFOUNDED", "PILOT", "RETRACTED")
        or fact.get("confounded") is True
        or tier == "T3:RUN"
    )


def _check_transitive_confidence(
    row: Mapping[str, Any],
    rel_path: str,
    rid: str,
    facts_by_id: Mapping[str, Mapping[str, Any]],
    violations: list[LintViolation],
) -> None:
    """[R16] Reject HIGH/HARD_ASSERT claims backed ONLY by CONFOUNDED/PILOT/T3:RUN facts."""
    conf = str(row.get("confidence") or "").upper()
    if conf not in ("HIGH", "HARD_ASSERT"):
        return
    ev_ids = [str(e).strip() for e in (row.get("evidence") or []) if str(e).strip()]
    cited_facts = [facts_by_id[e] for e in ev_ids if e in facts_by_id]
    if not cited_facts:
        return
    if all(_is_weak_evidence_fact(f) for f in cited_facts):
        weak_desc = [
            f"{f.get('id')}({f.get('tier')}/{f.get('basis')}{'/confounded' if f.get('confounded') else ''})"
            for f in cited_facts
        ]
        violations.append(
            LintViolation(
                "R16",
                rel_path,
                rid,
                f"confidence={conf} is backed ONLY by CONFOUNDED/PILOT/T3:RUN facts: {weak_desc}",
            )
        )


def _check_markdown_frontmatter_enums(
    fm: Mapping[str, Any],
    rel_path: str,
    violations: list[LintViolation],
) -> None:
    if fm.get("tier") is not None and str(fm.get("tier")) not in VALID_TIERS:
        violations.append(
            LintViolation(
                "R02",
                rel_path,
                "frontmatter:tier",
                f"invalid frontmatter tier={fm.get('tier')!r}; allowed={sorted(VALID_TIERS)}",
            )
        )
    for field_name, valid_set in (("arch", VALID_ARCHS), ("obj", VALID_OBJS), ("stage", VALID_STAGES)):
        raw_v = fm.get(field_name)
        if raw_v is None:
            continue
        vals = _normalize_scope_list(raw_v)
        bad = [v for v in vals if v not in valid_set]
        if bad:
            violations.append(
                LintViolation(
                    "R02",
                    rel_path,
                    f"frontmatter:{field_name}",
                    f"invalid frontmatter {field_name} values {bad}; allowed={sorted(valid_set)}",
                )
            )
    if fm.get("basis") is not None and str(fm.get("basis")).upper() not in VALID_BASES:
        violations.append(
            LintViolation(
                "R02",
                rel_path,
                "frontmatter:basis",
                f"invalid frontmatter basis={fm.get('basis')!r}; allowed={sorted(VALID_BASES)}",
            )
        )
    if fm.get("confidence") is not None and str(fm.get("confidence")).upper() not in VALID_CONFIDENCES:
        violations.append(
            LintViolation(
                "R02",
                rel_path,
                "frontmatter:confidence",
                f"invalid frontmatter confidence={fm.get('confidence')!r}; allowed={sorted(VALID_CONFIDENCES)}",
            )
        )


def lint_repo(
    root: Path,
    *,
    strict: bool = False,
    private_denylist: str | Path | None = None,
) -> tuple[bool, list[LintViolation]]:
    """Enforce Writing Rules (R01..R16) + bugs.jsonl verification + public hygiene."""
    violations: list[LintViolation] = []
    anchor_cache: dict[Path, set[str]] = {}

    def add(rule: str, rel_path: str, loc: str, msg: str) -> None:
        violations.append(LintViolation(rule=rule, path=rel_path, location=loc, message=msg))

    extra_hygiene_patterns: list[tuple[str, re.Pattern[str]]] = []
    try:
        extra_hygiene_patterns = load_private_denylist(private_denylist)
    except (FileNotFoundError, ValueError, OSError) as exc:
        add("R12", "private-denylist", "config", str(exc))

    # Load structured reference files
    facts: list[tuple[int, dict[str, Any]]] = []
    facts_by_id: dict[str, dict[str, Any]] = {}
    retracted_fact_ids: set[str] = set()
    all_seen_ids: dict[str, str] = {}

    def _register_id(rid: str, where: str) -> None:
        if rid in all_seen_ids:
            add("R01", where, rid, f"duplicate ID {rid!r} (already defined in {all_seen_ids[rid]})")
        else:
            all_seen_ids[rid] = where

    facts_path = root / "reference" / "facts.jsonl"
    if facts_path.is_file():
        for line_no, raw in enumerate(facts_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                add("R07", "reference/facts.jsonl", f"L{line_no}", f"invalid JSON: {exc}")
                continue
            if not isinstance(row, dict):
                add("R07", "reference/facts.jsonl", f"L{line_no}", "fact row must be a JSON object")
                continue
            fid = str(row.get("id") or f"L{line_no}")
            _register_id(fid, "reference/facts.jsonl")
            facts.append((line_no, row))
            facts_by_id[fid] = row

            # R07 required schema & provenance
            missing = [k for k in REQUIRED_FACT_FIELDS if k not in row]
            if missing:
                add("R07", "reference/facts.jsonl", fid, f"missing required fact fields: {missing}")
            basis = str(row.get("basis") or "").upper()
            if basis not in VALID_BASES:
                add("R07", "reference/facts.jsonl", fid, f"invalid basis={row.get('basis')!r}")
            tier = str(row.get("tier") or "")
            if tier not in VALID_TIERS:
                add("R02", "reference/facts.jsonl", fid, f"invalid tier={tier!r}")
            if not isinstance(row.get("confounded"), bool):
                add("R07", "reference/facts.jsonl", fid, "field 'confounded' must be boolean")
            src_val = row.get("source")
            if not isinstance(src_val, str) or not src_val.strip():
                add("R07", "reference/facts.jsonl", fid, "field 'source' must be a non-empty string")
            else:
                src_str = src_val.strip()
                if not re.match(r"^(?:https?|mailto|file)://", src_str, re.IGNORECASE):
                    file_part, _, anchor_part = src_str.partition("#")
                    src_target = (root / file_part).resolve()
                    if not src_target.is_file():
                        add("R14", "reference/facts.jsonl", fid, f"source file not found: {file_part!r}")
                    elif anchor_part:
                        valid_anchors = _extract_md_anchors(src_target, anchor_cache)
                        if anchor_part.lower() not in valid_anchors:
                            add(
                                "R14",
                                "reference/facts.jsonl",
                                fid,
                                f"broken source anchor '#{anchor_part}' in {file_part}",
                            )
            if not isinstance(row.get("wrong_if"), str) or not row["wrong_if"].strip():
                add("R07", "reference/facts.jsonl", fid, "field 'wrong_if' must be a non-empty string")

            strength = str(row.get("strength") or "").lower()
            fact_conf = str(row.get("confidence") or "").upper()
            confounded = row.get("confounded") is True
            if confounded and strength == "strong":
                add("R07", "reference/facts.jsonl", fid, "confounded:true cannot carry strength='strong'")
            if basis == "CONFOUNDED" and row.get("confounded") is False:
                add("R07", "reference/facts.jsonl", fid, "basis='CONFOUNDED' requires confounded:true")
            # R16: T3:RUN facts cannot carry strength='strong' or HIGH/HARD_ASSERT confidence
            if tier == "T3:RUN" and (strength == "strong" or fact_conf in ("HIGH", "HARD_ASSERT")):
                add(
                    "R16",
                    "reference/facts.jsonl",
                    fid,
                    f"T3:RUN fact cannot carry strength={strength!r}/confidence={fact_conf or 'HIGH'} (cap at medium/directional/weak)",
                )

            if basis == "RETRACTED" or strength == "retracted":
                retracted_fact_ids.add(fid)

            # R06 MDE honesty
            claim = str(row.get("claim") or "")
            n_val = row.get("n")
            k_val = row.get("K")
            if basis in ("MEASURED", "PILOT"):
                if not isinstance(n_val, int) or n_val < 1 or not isinstance(k_val, int) or k_val < 1:
                    add("R06", "reference/facts.jsonl", fid, f"basis={basis} requires integer n>=1 and K>=1")
            if basis == "PILOT" or (basis in ("MEASURED", "CONFOUNDED") and isinstance(n_val, int) and n_val < 30):
                if MDE_BANNED_WORDS_RE.search(claim):
                    add(
                        "R06",
                        "reference/facts.jsonl",
                        fid,
                        f"PILOT/n<30 claim uses banned certainty wording: {claim!r}",
                    )
                if basis == "PILOT" and strength == "strong":
                    add("R06", "reference/facts.jsonl", fid, "PILOT fact cannot have strength='strong'")
            if basis in ("MEASURED", "PILOT", "CONFOUNDED") and n_val == 1:
                if FOUR_DEC_THEATER_RE.search(claim):
                    add("R06", "reference/facts.jsonl", fid, f"4+ decimal precision theater on n=1 row: {claim!r}")

            if re.search(r"\bGROUNDED\b", raw):
                add("R02", "reference/facts.jsonl", fid, "flat GROUNDED badge is banned")
    elif strict:
        add("R01", "reference/facts.jsonl", "file", "missing reference/facts.jsonl in strict mode")

    rules: list[dict[str, Any]] = []
    rules_by_id: dict[str, dict[str, Any]] = {}
    rules_path = root / "reference" / "rules.yaml"
    if rules_path.is_file():
        raw_rules_text = rules_path.read_text(encoding="utf-8")
        if re.search(r"\bGROUNDED\b", raw_rules_text):
            add("R02", "reference/rules.yaml", "file", "flat GROUNDED badge is banned")
        try:
            rules, _ = load_yaml_records(rules_path, "rules")
        except YAMLParseError as exc:
            add("R01", "reference/rules.yaml", "parse", str(exc))
        for row in rules:
            rid = str(row.get("id") or "")
            if not rid:
                add("R01", "reference/rules.yaml", "entry", "rule missing 'id'")
                continue
            _register_id(rid, "reference/rules.yaml")
            rules_by_id[rid] = row
            status = str(row.get("status", "active")).lower()
            _check_closed_axes(row, "reference/rules.yaml", rid, violations)

            if row.get("confounded") is True and str(row.get("confidence", "")).upper() in ("HIGH", "HARD_ASSERT"):
                add("R07", "reference/rules.yaml", rid, "confounded:true cannot carry HIGH/HARD_ASSERT confidence")

            if status == "active":
                # R05 precondition + falsifier + check
                if not str(row.get("applies_when") or "").strip():
                    add("R05", "reference/rules.yaml", rid, "missing required 'applies_when' precondition")
                if not str(row.get("wrong_if") or "").strip():
                    add("R05", "reference/rules.yaml", rid, "missing required 'wrong_if' falsifier")
                chk = str(row.get("check") or "").strip()
                if not chk:
                    add("R05", "reference/rules.yaml", rid, "missing required 'check' executable gate")
                elif chk.startswith("manual-audit"):
                    if not str(row.get("rubric") or "").strip():
                        add("R05", "reference/rules.yaml", rid, "check='manual-audit' requires an explicit 'rubric'")
                else:
                    _lint_check_reference(root, "reference/rules.yaml", rid, chk, violations)

                # R06 MDE wording on pilot rules
                if str(row.get("basis", "")).upper() == "PILOT" or (
                    isinstance(row.get("n"), int) and row["n"] < 30
                ):
                    txt = f"{row.get('title', '')} {row.get('action', '')}"
                    if MDE_BANNED_WORDS_RE.search(txt):
                        add("R06", "reference/rules.yaml", rid, "PILOT/n<30 rule uses banned certainty wording")

                # R10 T4:ENV expiry
                if row.get("tier") == "T4:ENV":
                    if not str(row.get("versions") or "").strip():
                        add("R10", "reference/rules.yaml", rid, "T4:ENV rule requires 'versions'")
                    rev = str(row.get("reverify_by") or "").strip()
                    if not ISO_DATE_RE.fullmatch(rev):
                        add("R10", "reference/rules.yaml", rid, f"T4:ENV rule requires reverify_by YYYY-MM-DD, got {rev!r}")

                # R01 dangling evidence, R12 retracted citation, & R16 transitive confidence
                for ev in row.get("evidence") or []:
                    ev_s = str(ev).strip()
                    if ev_s in retracted_fact_ids:
                        add("R12", "reference/rules.yaml", rid, f"active rule cites RETRACTED fact {ev_s}")
                    elif ev_s.startswith("FACT-") and facts_path.is_file() and ev_s not in facts_by_id:
                        add("R01", "reference/rules.yaml", rid, f"dangling evidence reference {ev_s!r}")
                _check_transitive_confidence(row, "reference/rules.yaml", rid, facts_by_id, violations)

        # Second pass: active-to-active contradicts edge (catches both forward and backward refs)
        for row in rules:
            rid = str(row.get("id") or "")
            if not rid or str(row.get("status", "active")).lower() != "active":
                continue
            for cid in row.get("contradicts") or []:
                c_key = str(cid).strip()
                if c_key in rules_by_id and str(rules_by_id[c_key].get("status", "active")).lower() == "active":
                    add("R01", "reference/rules.yaml", rid, f"active rule contradicts active rule {c_key}")
    elif strict:
        add("R01", "reference/rules.yaml", "file", "missing reference/rules.yaml in strict mode")

    # Hyperparams
    hps: list[dict[str, Any]] = []
    hp_path = root / "reference" / "hyperparams.yaml"
    if hp_path.is_file():
        if re.search(r"\bGROUNDED\b", hp_path.read_text(encoding="utf-8")):
            add("R02", "reference/hyperparams.yaml", "file", "flat GROUNDED badge is banned")
        try:
            hps, _ = load_yaml_records(hp_path, "hyperparams")
        except YAMLParseError as exc:
            add("R01", "reference/hyperparams.yaml", "parse", str(exc))
        active_hps: list[dict[str, Any]] = []
        for row in hps:
            hid = str(row.get("id") or "")
            if not hid:
                add("R01", "reference/hyperparams.yaml", "entry", "hyperparam missing 'id'")
                continue
            _register_id(hid, "reference/hyperparams.yaml")
            _check_closed_axes(row, "reference/hyperparams.yaml", hid, violations)
            if row.get("confounded") is True and str(row.get("confidence", "")).upper() in ("HIGH", "HARD_ASSERT"):
                add("R07", "reference/hyperparams.yaml", hid, "confounded:true cannot carry HIGH/HARD_ASSERT")
            status = str(row.get("status", "active")).lower()
            if status == "active":
                active_hps.append(row)
                if row.get("tier") == "T4:ENV":
                    if not str(row.get("versions") or "").strip():
                        add("R10", "reference/hyperparams.yaml", hid, "T4:ENV entry requires 'versions'")
                    if not ISO_DATE_RE.fullmatch(str(row.get("reverify_by") or "").strip()):
                        add("R10", "reference/hyperparams.yaml", hid, "T4:ENV entry requires reverify_by YYYY-MM-DD")
                for ev in row.get("evidence") or []:
                    ev_s = str(ev).strip()
                    if ev_s in retracted_fact_ids:
                        add("R12", "reference/hyperparams.yaml", hid, f"active hyperparam cites RETRACTED fact {ev_s}")
                    elif ev_s.startswith("FACT-") and facts_path.is_file() and ev_s not in facts_by_id:
                        add("R01", "reference/hyperparams.yaml", hid, f"dangling evidence reference {ev_s!r}")
                _check_transitive_confidence(row, "reference/hyperparams.yaml", hid, facts_by_id, violations)

        # R01 Contradiction check across overlapping (arch, obj, stage, knob)
        for i in range(len(active_hps)):
            for j in range(i + 1, len(active_hps)):
                a, b = active_hps[i], active_hps[j]
                knob_a = str(a.get("knob") or "").strip().lower()
                knob_b = str(b.get("knob") or "").strip().lower()
                if not knob_a or knob_a != knob_b:
                    continue
                if (
                    _scopes_overlap(_normalize_scope_list(a.get("arch")), _normalize_scope_list(b.get("arch")))
                    and _scopes_overlap(_normalize_scope_list(a.get("obj")), _normalize_scope_list(b.get("obj")))
                    and _scopes_overlap(_normalize_scope_list(a.get("stage")), _normalize_scope_list(b.get("stage")))
                ):
                    if a.get("default") != b.get("default") or a.get("min") != b.get("min") or a.get("max") != b.get("max"):
                        add(
                            "R01",
                            "reference/hyperparams.yaml",
                            f"{a.get('id')}/{b.get('id')}",
                            f"contradictory active defaults/bounds for knob={knob_a!r} on overlapping scope",
                        )

    # Kill rules
    kill_rules: list[dict[str, Any]] = []
    kr_path = root / "reference" / "kill_rules.yaml"
    if kr_path.is_file():
        if re.search(r"\bGROUNDED\b", kr_path.read_text(encoding="utf-8")):
            add("R02", "reference/kill_rules.yaml", "file", "flat GROUNDED badge is banned")
        try:
            kill_rules, _ = load_yaml_records(kr_path, "kill_rules")
        except YAMLParseError as exc:
            add("R01", "reference/kill_rules.yaml", "parse", str(exc))
        else:
            kr_schema_path = root / "scripts" / "schemas" / "kill_rules.schema.json"
            if not kr_schema_path.is_file():
                kr_schema_path = _SCRIPTS_DIR / "schemas" / "kill_rules.schema.json"
            if kr_schema_path.is_file():
                import verify_pipeline as _vp  # local import avoids import-time coupling

                ok_krs, kr_errs = _vp.validate_kill_rules_schema(kill_rules, schema_path=kr_schema_path)
                if not ok_krs:
                    for err in kr_errs:
                        add("R01", "reference/kill_rules.yaml", "schema", err)
        active_krs: list[dict[str, Any]] = []
        for row in kill_rules:
            kid = str(row.get("id") or "")
            if not kid:
                add("R01", "reference/kill_rules.yaml", "entry", "kill rule missing 'id'")
                continue
            _register_id(kid, "reference/kill_rules.yaml")
            _check_closed_axes(row, "reference/kill_rules.yaml", kid, violations)
            status = str(row.get("status", "active")).lower()
            if status == "active":
                active_krs.append(row)
                if not str(row.get("applies_when") or "").strip():
                    add("R05", "reference/kill_rules.yaml", kid, "missing 'applies_when'")
                if not str(row.get("wrong_if") or "").strip():
                    add("R05", "reference/kill_rules.yaml", kid, "missing 'wrong_if'")
                triage_ref = str(row.get("triage") or "").strip()
                if not re.match(r"^playbooks/triage/T[0-9A-Za-z_-]+\.md(?:#.+)?$", triage_ref):
                    add("R09", "reference/kill_rules.yaml", kid, f"invalid triage link {triage_ref!r}")
                else:
                    t_file, _, t_anchor = triage_ref.partition("#")
                    tpath = (root / t_file).resolve()
                    if not tpath.is_file():
                        add("R09", "reference/kill_rules.yaml", kid, f"linked triage playbook not found: {triage_ref}")
                    elif t_anchor:
                        valid_t_anchors = _extract_md_anchors(tpath, anchor_cache)
                        if t_anchor.lower() not in valid_t_anchors:
                            add(
                                "R14",
                                "reference/kill_rules.yaml",
                                kid,
                                f"broken triage anchor '#{t_anchor}' in {t_file}",
                            )
                if not str(row.get("recovery") or "").strip():
                    add("R09", "reference/kill_rules.yaml", kid, "kill rule missing recovery path")
                if row.get("tier") == "T4:ENV":
                    if not str(row.get("versions") or "").strip():
                        add("R10", "reference/kill_rules.yaml", kid, "T4:ENV kill rule requires 'versions'")
                    if not ISO_DATE_RE.fullmatch(str(row.get("reverify_by") or "").strip()):
                        add("R10", "reference/kill_rules.yaml", kid, "T4:ENV kill rule requires reverify_by YYYY-MM-DD")
                for ev in row.get("evidence") or []:
                    ev_s = str(ev).strip()
                    if ev_s in retracted_fact_ids:
                        add("R12", "reference/kill_rules.yaml", kid, f"active kill rule cites RETRACTED fact {ev_s}")
                    elif ev_s.startswith("FACT-") and facts_path.is_file() and ev_s not in facts_by_id:
                        add("R01", "reference/kill_rules.yaml", kid, f"dangling evidence reference {ev_s!r}")
                _check_transitive_confidence(row, "reference/kill_rules.yaml", kid, facts_by_id, violations)

        # R01 Contradictory active kill predicates on overlapping scope
        for i in range(len(active_krs)):
            for j in range(i + 1, len(active_krs)):
                a, b = active_krs[i], active_krs[j]
                if a.get("metric") != b.get("metric") or a.get("op") != b.get("op"):
                    continue
                if (
                    _scopes_overlap(_normalize_scope_list(a.get("arch")), _normalize_scope_list(b.get("arch")))
                    and _scopes_overlap(_normalize_scope_list(a.get("obj")), _normalize_scope_list(b.get("obj")))
                    and _scopes_overlap(_normalize_scope_list(a.get("stage")), _normalize_scope_list(b.get("stage")))
                ):
                    if a.get("threshold") != b.get("threshold") and a.get("severity") == b.get("severity"):
                        add(
                            "R01",
                            "reference/kill_rules.yaml",
                            f"{a.get('id')}/{b.get('id')}",
                            f"contradictory active kill thresholds for {a.get('metric')} {a.get('op')}",
                        )

    # R08: Verify reference/bugs.jsonl against rl_runtime_guard.py --verify-ledger
    bugs_path = root / "reference" / "bugs.jsonl"
    if bugs_path.is_file():
        tests_path = root / "tests" / "test_rl_runtime_guard.py"
        ok_ledger, _, ledger_errs = _rtg.verify_ledger(bugs_path, tests_path)
        for lerr in ledger_errs:
            add("R08", "reference/bugs.jsonl", "verify-ledger", lerr)
        for line_no, raw in enumerate(bugs_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                brow = json.loads(raw)
                if isinstance(brow, dict) and brow.get("id"):
                    _register_id(str(brow["id"]), "reference/bugs.jsonl")
            except json.JSONDecodeError:
                pass

    # R03, R04, R08, R09, R11, R12 across Markdown chapters & playbooks
    core_dir = root / "core"
    arch_dir = root / "architectures"
    chapter_files: list[tuple[str, Path]] = []
    if core_dir.is_dir():
        chapter_files.extend(("core", p) for p in sorted(core_dir.glob("*.md")))
    if arch_dir.is_dir():
        chapter_files.extend(("architectures", p) for p in sorted(arch_dir.glob("*.md")))

    for kind, cpath in chapter_files:
        rel = cpath.relative_to(root).as_posix()
        raw = cpath.read_text(encoding="utf-8")
        fm, body, _ = extract_frontmatter(raw)

        # R04: Mandatory 8-part chapter contract
        if fm is None:
            add("R04", rel, "frontmatter", "missing valid YAML frontmatter")
        else:
            req_fm = ("doc_id", "tier", "arch", "obj", "stage", "preconditions", "last_verified")
            miss_fm = [k for k in req_fm if k not in fm or fm[k] in (None, "", [])]
            if miss_fm:
                add("R04", rel, "frontmatter", f"frontmatter missing required keys: {miss_fm}")
            exp_tier = "T1:UNIV" if kind == "core" else "T2:ARCH"
            if fm.get("tier") != exp_tier:
                add("R04", rel, "frontmatter", f"{kind}/ chapter must have tier={exp_tier}, got {fm.get('tier')!r}")

        headings = [m.group(1).strip().lower() for m in re.finditer(r"^##\s+(.+)$", body, re.MULTILINE)]
        required_sections = (
            ("crux", "Crux & Routing"),
            ("mental model", "Mental Model & Invariants"),
            ("decision", "Decision Flowchart / Table"),
            ("what to do", "What to Do"),
            ("what not to do", "What NOT to Do"),
            ("what to check", "What to Check"),
            ("common traps", "Common Traps & Symptom Hooks"),
        )
        for needle, label in required_sections:
            if not any(needle in h for h in headings):
                add("R04", rel, "sections", f"missing required section heading: {label}")
        if not re.search(r"what did not work", body, re.IGNORECASE):
            add("R04", rel, "sections", "missing required 'What Did NOT Work (revisit when...)' sub-table/section")
        if not re.search(r"playbooks/triage/T[0-9A-Za-z_-]+\.md", body):
            add("R04", rel, "sections", "Common Traps must link to at least one playbooks/triage/T*.md loop")

        # R03: Strict Tier-1 Quarantine (core/ ONLY)
        if kind == "core":
            m_handle = TIER1_BANNED_HANDLES_RE.search(body)
            if m_handle:
                add("R03", rel, "quarantine", f"Tier-1 core/ bans project/model handle {m_handle.group(0)!r}")
            m_log = TIER1_RUN_LOG_RE.search(body)
            if m_log:
                add("R03", rel, "quarantine", f"Tier-1 core/ bans single-run step/VRAM log {m_log.group(0)!r}")
            for sdk_field in BANNED_SDK_FIELDS:
                if sdk_field in body:
                    add("R08", rel, "sdk-leak", f"undefined SDK field {sdk_field!r} banned in core/")

        # Check cited RLC-XXX IDs resolve in rules.yaml (R01)
        if rules_path.is_file():
            for rid in sorted(set(re.findall(r"\bRLC-\d+\b", body))):
                if rid not in rules_by_id:
                    add("R01", rel, rid, f"cited rule ID {rid} not defined in reference/rules.yaml")

            # R01: 1:1 SSOT parity between prose Atomic Rule Cards and reference/rules.yaml
            for card in _parse_prose_rule_cards(body):
                crid = card["id"]
                yrow = rules_by_id.get(crid)
                if yrow is None:
                    add("R01", rel, crid, f"prose rule card {crid} not defined in reference/rules.yaml")
                    continue
                badge_parts = card.get("badge_parts")
                if badge_parts is not None:
                    if len(badge_parts) != 6:
                        add(
                            "R01",
                            rel,
                            crid,
                            f"prose rule card badge must have 6 pipe-separated fields, got {len(badge_parts)}: {badge_parts!r}",
                        )
                    else:
                        c_tier, c_arch, c_obj, c_stage, c_basis, c_conf = badge_parts
                        y_tier = str(yrow.get("tier") or "").strip()
                        if c_tier != y_tier:
                            add("R01", rel, crid, f"prose rule card tier {c_tier!r} != rules.yaml {y_tier!r}")
                        c_arch_set = {x.strip().upper() for x in c_arch.split(",") if x.strip()}
                        y_arch_set = set(_normalize_scope_list(yrow.get("arch"), "ALL"))
                        if c_arch_set != y_arch_set:
                            add("R01", rel, crid, f"prose rule card arch {sorted(c_arch_set)} != rules.yaml {sorted(y_arch_set)}")
                        c_obj_set = {x.strip().upper() for x in c_obj.split(",") if x.strip()}
                        y_obj_set = set(_normalize_scope_list(yrow.get("obj"), "ALL"))
                        if c_obj_set != y_obj_set:
                            add("R01", rel, crid, f"prose rule card obj {sorted(c_obj_set)} != rules.yaml {sorted(y_obj_set)}")
                        c_stage_set = {x.strip().upper() for x in c_stage.split(",") if x.strip()}
                        y_stage_set = set(_normalize_scope_list(yrow.get("stage"), "ALL"))
                        if c_stage_set != y_stage_set:
                            add("R01", rel, crid, f"prose rule card stage {sorted(c_stage_set)} != rules.yaml {sorted(y_stage_set)}")
                        y_basis = str(yrow.get("basis") or "").strip().upper()
                        if c_basis.upper() != y_basis:
                            add("R01", rel, crid, f"prose rule card basis {c_basis!r} != rules.yaml {y_basis!r}")
                        y_conf = str(yrow.get("confidence") or "").strip().upper()
                        if c_conf.upper() != y_conf:
                            add("R01", rel, crid, f"prose rule card confidence {c_conf!r} != rules.yaml {y_conf!r}")
                elif card.get("confidence") is not None:
                    y_conf = str(yrow.get("confidence") or "").strip().upper()
                    if str(card["confidence"]).upper() != y_conf:
                        add("R01", rel, crid, f"prose rule card confidence {card['confidence']!r} != rules.yaml {y_conf!r}")

                c_check = card.get("check")
                y_check = str(yrow.get("check") or "").strip()
                if not c_check:
                    add("R01", rel, crid, f"prose rule card missing Check line (rules.yaml expects {y_check!r})")
                elif c_check != y_check:
                    add(
                        "R01",
                        rel,
                        crid,
                        f"prose rule card check {c_check!r} != reference/rules.yaml check {y_check!r}",
                    )
                elif not c_check.startswith("manual-audit"):
                    _lint_check_reference(root, rel, crid, c_check, violations)

    # R09: Dual-format check on playbooks/triage/T*.md
    triage_dir = root / "playbooks" / "triage"
    if triage_dir.is_dir():
        for tpath in sorted(triage_dir.glob("T*.md")):
            rel = tpath.relative_to(root).as_posix()
            raw = tpath.read_text(encoding="utf-8")
            m_blocks = _extract_mermaid_blocks(raw)
            if not m_blocks:
                add("R09", rel, "mermaid", "triage playbook must include a Mermaid `flowchart TD` diagram")
            else:
                has_flow = False
                for blk in m_blocks:
                    if re.search(r"^\s*flowchart\s+(?:TD|LR)\b", blk, re.MULTILINE):
                        has_flow = True
                    ncount = _count_mermaid_nodes(blk)
                    if ncount > 15:
                        add("R09", rel, "mermaid", f"Mermaid flowchart has {ncount} nodes (max 15)")
                    if re.search(r"</?(?:br|b|i|span|div|code)\b[^>]*>", blk, re.IGNORECASE):
                        add("R09", rel, "mermaid", "raw HTML tags banned inside Mermaid diagram labels")
                if not has_flow:
                    add("R09", rel, "mermaid", "Mermaid block must use `flowchart TD` or `flowchart LR`")

            # Must also contain State-Transition Table
            table_header_ok = False
            for _, line in _strip_fenced_code(raw):
                if "|" in line:
                    low = line.lower()
                    if (
                        "state" in low
                        and "trigger" in low
                        and "probe" in low
                        and "threshold" in low
                        and "next" in low
                        and ("stop" in low or "escalate" in low)
                    ):
                        table_header_ok = True
                        break
            if not table_header_ok:
                add(
                    "R09",
                    rel,
                    "state-table",
                    "triage playbook missing deterministic State-Transition Table (State | Trigger | Probe | Threshold | Next State | Stop/Escalate)",
                )

    # R10: Ops frontmatter (versions + reverify_by)
    ops_dir = root / "ops"
    if ops_dir.is_dir():
        for opath in sorted(ops_dir.glob("*.md")):
            rel = opath.relative_to(root).as_posix()
            fm, _, _ = extract_frontmatter(opath.read_text(encoding="utf-8"))
            if not fm:
                add("R10", rel, "frontmatter", "ops/*.md requires YAML frontmatter with versions and reverify_by")
                continue
            if not str(fm.get("versions") or "").strip():
                add("R10", rel, "frontmatter", "ops/*.md missing 'versions' pin")
            rev = str(fm.get("reverify_by") or "").strip()
            if not ISO_DATE_RE.fullmatch(rev):
                add("R10", rel, "frontmatter", f"ops/*.md missing valid reverify_by YYYY-MM-DD (got {rev!r})")

    # R10: Glossary & Bibliography checks
    glossary_path = root / "reference" / "glossary.md"
    if glossary_path.is_file():
        glossary_text = glossary_path.read_text(encoding="utf-8").lower()
        for row in kill_rules:
            metric = str(row.get("metric") or "").strip()
            if metric and metric.lower() not in glossary_text:
                add("R10", "reference/glossary.md", str(row.get("id")), f"kill-rule metric {metric!r} missing from glossary.md")
    elif strict and (kill_rules or chapter_files):
        add("R10", "reference/glossary.md", "file", "missing reference/glossary.md in strict mode")

    # Collect all cited arXiv IDs across docs & reference data
    cited_arxiv: dict[str, set[str]] = {}
    arxiv_scan_paths: list[Path] = []
    mm_path = root / "00_mental_model.md"
    if mm_path.is_file():
        arxiv_scan_paths.append(mm_path)
    for sub in ("core", "architectures", "playbooks", "case_studies", "ops"):
        d = root / sub
        if d.is_dir():
            arxiv_scan_paths.extend(sorted(d.rglob("*.md")))
    for rname in ("facts.jsonl", "rules.yaml", "hyperparams.yaml", "kill_rules.yaml"):
        p = root / "reference" / rname
        if p.is_file():
            arxiv_scan_paths.append(p)
    for sp in arxiv_scan_paths:
        rel = sp.relative_to(root).as_posix()
        for aid in set(ARXIV_ID_RE.findall(sp.read_text(encoding="utf-8"))):
            cited_arxiv.setdefault(aid, set()).add(rel)

    bib_path = root / "reference" / "bibliography.md"
    if bib_path.is_file():
        bib_raw = bib_path.read_text(encoding="utf-8")
        bib_ids = set(ARXIV_ID_RE.findall(bib_raw))
        # Validate every Markdown table data row in bibliography.md has verified: true|false
        in_table = False
        for idx, line in enumerate(bib_raw.splitlines(), start=1):
            s = line.strip()
            if s.startswith("|") and s.endswith("|"):
                cells = [c.strip() for c in s.strip("|").split("|")]
                if all(set(c) <= {"-", ":", " "} for c in cells):
                    in_table = True
                    continue
                if in_table:
                    if len(cells) < 5:
                        add("R10", "reference/bibliography.md", f"L{idx}", "bibliography row needs >=5 columns (arXiv ID | title | authors | date | verified)")
                    else:
                        if not cells[1] or not cells[2] or not cells[3]:
                            add("R10", "reference/bibliography.md", f"L{idx}", "bibliography row missing title, authors, or date")
                        if cells[4].lower() not in ("true", "false"):
                            add("R10", "reference/bibliography.md", f"L{idx}", f"bibliography verified column must be true|false, got {cells[4]!r}")
            else:
                in_table = False
        for aid, where_set in sorted(cited_arxiv.items()):
            if aid not in bib_ids:
                add("R10", "reference/bibliography.md", f"arXiv:{aid}", f"cited in {sorted(where_set)} but missing from bibliography.md")
    elif cited_arxiv:
        add("R10", "reference/bibliography.md", "file", f"cited arXiv IDs {sorted(cited_arxiv)} but bibliography.md is missing")

    # R11: Agent-ready size & formatting bounds + R02 GROUNDED + R08 script refs + R09 stage names + R12 retracted cites
    normative_md: list[Path] = []
    for top in ("README.md", "SKILL.md", "00_mental_model.md"):
        p = root / top
        if p.is_file():
            normative_md.append(p)
    for sub in ("core", "architectures", "playbooks", "skills", "queries"):
        d = root / sub
        if d.is_dir():
            normative_md.extend(sorted(d.rglob("*.md")))

    readme_p = root / "README.md"
    if readme_p.is_file():
        rc = len(readme_p.read_text(encoding="utf-8").splitlines())
        if rc > 120:
            add("R11", "README.md", f"{rc}L", f"README.md exceeds 120-line router budget ({rc} lines)")
    elif strict:
        add("R11", "README.md", "file", "missing README.md in strict mode")

    skill_p = root / "SKILL.md"
    if skill_p.is_file():
        sc = len(skill_p.read_text(encoding="utf-8").splitlines())
        if sc > 300:
            add("R11", "SKILL.md", f"{sc}L", f"SKILL.md exceeds 300-line budget ({sc} lines)")
    elif strict:
        add("R11", "SKILL.md", "file", "missing SKILL.md in strict mode")

    subskill_names: list[str] = []
    if (root / "skills").is_dir():
        for sk in sorted((root / "skills").glob("*/SKILL.md")):
            subskill_names.append(sk.parent.name)
            lc = len(sk.read_text(encoding="utf-8").splitlines())
            if lc > 300:
                add("R11", sk.relative_to(root).as_posix(), f"{lc}L", f"sub-skill exceeds 300-line budget ({lc} lines)")

    evals_p = root / "skills" / "evals" / "evals.json"
    if evals_p.is_file():
        try:
            ev_data = json.loads(evals_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            add("R11", "skills/evals/evals.json", "parse", f"invalid JSON: {exc}")
            ev_data = None
        if ev_data is not None:
            by_skill: dict[str, tuple[int, int]] = {}
            cases = ev_data.get("evals", ev_data) if isinstance(ev_data, dict) else ev_data
            if isinstance(cases, list):
                for c in cases:
                    if not isinstance(c, dict):
                        continue
                    sname = str(c.get("skill") or "default")
                    pos_c, neg_c = by_skill.get(sname, (0, 0))
                    if c.get("should_trigger") is True:
                        pos_c += 1
                    elif c.get("should_trigger") is False:
                        neg_c += 1
                    by_skill[sname] = (pos_c, neg_c)
            elif isinstance(ev_data, dict):
                for sname, entry in ev_data.items():
                    if isinstance(entry, dict):
                        pos_c = len(entry.get("positive", []))
                        neg_c = len(entry.get("negative", []))
                        by_skill[sname] = (pos_c, neg_c)
            expected_skills = set(subskill_names) | set(by_skill.keys())
            for sname in sorted(expected_skills):
                pos_c, neg_c = by_skill.get(sname, (0, 0))
                if pos_c < 3 or neg_c < 2:
                    add(
                        "R11",
                        "skills/evals/evals.json",
                        sname,
                        f"skill {sname!r} has {pos_c} positive / {neg_c} negative trigger tests (require >=3 positive and >=2 negative)",
                    )
    elif subskill_names:
        add("R11", "skills/evals/evals.json", "file", "sub-skills present without skills/evals/evals.json")

    for md_path in normative_md:
        rel = md_path.relative_to(root).as_posix()
        raw = md_path.read_text(encoding="utf-8")
        non_code_lines = _strip_fenced_code(raw)

        for line_no, line in non_code_lines:
            # R02 flat GROUNDED ban
            if re.search(r"\bGROUNDED\b", line):
                add("R02", rel, f"L{line_no}", "flat GROUNDED badge is banned")

            # R09 colliding stage naming
            if COLLIDING_STAGE_RE.search(line):
                add("R09", rel, f"L{line_no}", f"colliding stage name in {line.strip()[:80]!r} (use E0-E2 or P0-P2)")

            # R11 bullet length <= 600 chars
            if re.match(r"^\s*(?:[-*+]|\d+\.)\s+", line) and len(line) > 600:
                add("R11", rel, f"L{line_no}", f"bullet line exceeds 600 chars ({len(line)} chars)")

            # R11 table cell <= 30 words
            s = line.strip()
            if s.startswith("|") and s.endswith("|"):
                cells = [c.strip() for c in s.strip("|").split("|")]
                if not all(set(c) <= {"-", ":", " "} for c in cells):
                    for cidx, cell in enumerate(cells):
                        wcount = len(cell.split())
                        if wcount > 30:
                            add("R11", rel, f"L{line_no}:col{cidx + 1}", f"table cell has {wcount} words (max 30)")

            # R11 backtick-wrapped bare prose numbers
            m_num = BACKTICK_PROSE_NUM_RE.search(line)
            if m_num:
                add("R11", rel, f"L{line_no}", f"backtick-wrapped bare prose number {m_num.group(0)!r}")

            # R08 phantom script references
            for sref in re.findall(r"\b((?:scripts|tests)/[A-Za-z0-9_./-]+\.py)\b", line):
                if not (root / sref).is_file():
                    add("R08", rel, f"L{line_no}", f"phantom code reference {sref!r} does not exist")

            # R12 retracted fact citations in live chapters
            for rfid in retracted_fact_ids:
                if re.search(rf"\b{re.escape(rfid)}\b", line):
                    add("R12", rel, f"L{line_no}", f"live document cites RETRACTED fact {rfid}")

    # R02 frontmatter enums, R13 Pandoc {#id} headings, R14 cross-file #anchor links, R15 unescaped | in table code spans
    all_md_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_WALK_DIRS)
        for fname in sorted(filenames):
            if fname.lower().endswith(".md"):
                all_md_files.append(Path(dirpath) / fname)

    for md_path in sorted(all_md_files):
        rel = md_path.relative_to(root).as_posix()
        raw = md_path.read_text(encoding="utf-8")
        try:
            fm, body, body_start = extract_frontmatter(raw)
        except YAMLParseError as exc:
            add("R02", rel, "frontmatter", f"invalid YAML frontmatter: {exc}")
            fm, body, body_start = None, raw, 1
        if fm is not None:
            _check_markdown_frontmatter_enums(fm, rel, violations)

        for body_idx, line in _strip_fenced_code(body):
            line_no = body_start + body_idx - 1
            # R13: Raw Pandoc {#id} headings fail on GitHub Flavored Markdown
            if PANDOC_HEADING_ID_RE.match(line):
                add(
                    "R13",
                    rel,
                    f"L{line_no}",
                    f"raw Pandoc {{#id}} heading breaks GFM anchors: {line.strip()[:80]!r}",
                )

            # R15: Unescaped '|' inside Markdown table code spans splits GFM columns
            s = line.strip()
            if s.startswith("|") and s.endswith("|"):
                for m_span in INLINE_CODE_SPAN_RE.finditer(s):
                    if UNESCAPED_PIPE_RE.search(m_span.group(1)):
                        add(
                            "R15",
                            rel,
                            f"L{line_no}",
                            f"unescaped '|' inside Markdown table code span `{m_span.group(1)}` (escape as '\\|')",
                        )

            # R14: Broken cross-file & same-file #anchor links, plus relative image/asset links
            line_no_code = INLINE_CODE_SPAN_RE.sub("", line)
            for m_link in MD_ANY_LINK_RE.finditer(line_no_code):
                target = m_link.group(1).strip()
                if (
                    not target
                    or re.match(r"^(?:https?|mailto|file|data):", target, re.IGNORECASE)
                    or any(ch in target for ch in ("<", ">", "{", "}"))
                ):
                    continue
                if target.startswith("#"):
                    anchor = target[1:]
                    valid_anchors = _extract_md_anchors(md_path, anchor_cache)
                    if anchor and anchor.lower() not in valid_anchors:
                        add("R14", rel, f"L{line_no}", f"broken same-file anchor '#{anchor}'")
                    continue
                file_part, has_hash, anchor_part = target.partition("#")
                if not file_part:
                    continue
                resolved_target = (md_path.parent / file_part).resolve()
                if file_part.lower().endswith(".md"):
                    if not resolved_target.is_file():
                        add("R14", rel, f"L{line_no}", f"broken markdown link target {target!r}")
                    elif has_hash and anchor_part:
                        valid_anchors = _extract_md_anchors(resolved_target, anchor_cache)
                        if anchor_part.lower() not in valid_anchors:
                            add(
                                "R14",
                                rel,
                                f"L{line_no}",
                                f"broken cross-file anchor '#{anchor_part}' in {file_part}",
                            )
                else:
                    if not resolved_target.exists():
                        add("R14", rel, f"L{line_no}", f"broken relative asset/file link target {target!r}")

    # R12: Public-hygiene leak scan across ALL text files under root
    all_hygiene_patterns = list(PUBLIC_HYGIENE_PATTERNS) + extra_hygiene_patterns
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_WALK_DIRS)
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() in {".db", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".pyc", ".gz", ".zip"}:
                continue
            try:
                content = fpath.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            rel = fpath.relative_to(root).as_posix()
            for label, pat in all_hygiene_patterns:
                m = pat.search(content)
                if m:
                    line_no = content.count("\n", 0, m.start()) + 1
                    add("R12", rel, f"L{line_no}", f"public-hygiene leak ({label}): {m.group(0)!r}")

    return len(violations) == 0, violations


_VALID_CHECK_SYMBOL_RE = re.compile(
    r"^(?:check_|verify_|validate_|lint_|inspect_|evaluate_|"
    r"run_(?:self_test|custom_guards|trace_runtime_guards|runtime_guard_check)|"
    r"sample_look_rollouts)"
)

_CARD_BULLET_RE = re.compile(
    r"^\s*-\s+\*\*ID & Scope:\*\*\s+`(RLC-\d+)`(?:\s*[·•|-]\s*`\[([^\]]+)\]`)?"
)
_CARD_HEADING_RE = re.compile(r"^\s*###\s+(RLC-\d+)\b")
_CARD_CHECK_RE = re.compile(r"^\s*(?:-\s+)?(?:\*\*)?Check:(?:\*\*)?\s+`([^`]+)`")
_CARD_CONF_RE = re.compile(r"^\s*(?:-\s+)?(?:\*\*)?Confidence:(?:\*\*)?\s+`?([A-Za-z_]+)`?")


def _parse_prose_rule_cards(body: str) -> list[dict[str, Any]]:
    """Parse Atomic Rule Cards (`- **ID & Scope:**` or `### RLC-NNN`) from chapter Markdown."""
    cards: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    cur_mode: str | None = None

    for _, line in _strip_fenced_code(body):
        m_b = _CARD_BULLET_RE.match(line)
        if m_b:
            if cur is not None:
                cards.append(cur)
            badge = m_b.group(2)
            cur = {
                "id": m_b.group(1),
                "badge_parts": [x.strip() for x in badge.split("|")] if badge else None,
                "confidence": None,
                "check": None,
            }
            cur_mode = "bullet"
            continue

        m_h = _CARD_HEADING_RE.match(line)
        if m_h:
            if cur is not None:
                cards.append(cur)
            cur = {
                "id": m_h.group(1),
                "badge_parts": None,
                "confidence": None,
                "check": None,
            }
            cur_mode = "heading"
            continue

        if cur is None:
            continue

        if cur_mode == "bullet":
            if line.strip() and not line.startswith((" ", "\t")):
                cards.append(cur)
                cur = None
                cur_mode = None
                continue
        elif cur_mode == "heading":
            if re.match(r"^\s*#{1,3}\s+", line) or line.strip() == "---":
                cards.append(cur)
                cur = None
                cur_mode = None
                continue

        mc = _CARD_CHECK_RE.match(line)
        if mc:
            cur["check"] = mc.group(1).strip()
            continue
        mconf = _CARD_CONF_RE.match(line)
        if mconf:
            cur["confidence"] = mconf.group(1).strip().upper()
            continue
        if cur["badge_parts"] is None:
            mbadge = re.search(r"`\[([^\]]+)\]`", line)
            if mbadge and "|" in mbadge.group(1):
                cur["badge_parts"] = [x.strip() for x in mbadge.group(1).split("|")]

    if cur is not None:
        cards.append(cur)
    return cards


def _lint_check_reference(
    root: Path,
    rel_path: str,
    rid: str,
    check_expr: str,
    violations: list[LintViolation],
) -> None:
    """Validate that a rule's `check` string references a real script and checker symbol."""
    # Pattern 1: scripts/foo.py:symbol_name
    m_sym = re.search(r"\b((?:scripts|tests)/[A-Za-z0-9_./-]+\.py):([A-Za-z_][A-Za-z0-9_]*)\b", check_expr)
    if m_sym:
        spath = root / m_sym.group(1)
        sym = m_sym.group(2)
        if not spath.is_file():
            violations.append(LintViolation("R08", rel_path, rid, f"check script not found: {m_sym.group(1)}"))
            return
        if sym not in _ast_symbols_in_file(spath):
            violations.append(
                LintViolation("R08", rel_path, rid, f"check symbol {sym!r} not found in {m_sym.group(1)}")
            )
            return
        if not _VALID_CHECK_SYMBOL_RE.match(sym):
            violations.append(
                LintViolation(
                    "R05",
                    rel_path,
                    rid,
                    f"check symbol {sym!r} in {m_sym.group(1)} is not a checker/verifier/guard function",
                )
            )
        return

    # Pattern 2: command mentioning scripts/*.py or tests/*.py
    m_path = re.search(r"\b((?:scripts|tests)/[A-Za-z0-9_./-]+\.py)\b", check_expr)
    if m_path:
        spath = root / m_path.group(1)
        if not spath.is_file():
            violations.append(LintViolation("R08", rel_path, rid, f"check script not found: {m_path.group(1)}"))
        return

    # Pattern 3: bare guard function name in rl_runtime_guard.py
    if check_expr in _rtg.GUARD_REGISTRY:
        return

    violations.append(
        LintViolation(
            "R08",
            rel_path,
            rid,
            f"unverified/phantom check {check_expr!r} (must reference existing scripts/*.py[:symbol] or 'manual-audit')",
        )
    )


# ---------------------------------------------------------------------------
# CLI Formatting & Entrypoint
# ---------------------------------------------------------------------------
def _print_search_text(payload: dict[str, Any]) -> None:
    header = (
        f"[rlc search] query={payload['query']!r} hits={payload['count']}/{payload['total_matches']} "
        f"truncated={payload['truncated']}"
    )
    lines = [header]
    for item in payload["results"]:
        scope = f"{','.join(item['arch'])}|{','.join(item['obj'])}|{','.join(item['stage'])}"
        lines.append(
            f"- {item['node_id']} [{item['layer']} {item['tier']} {scope} {item['basis']}/{item['confidence']} {item['status']}] "
            f"({item['source_path']} #{item['source_hash']})"
        )
        lines.append(f"  {item['snippet']}")
        if item["wrong_if"]:
            lines.append(f"  wrong_if: {item['wrong_if']}")
    out = "\n".join(lines)
    max_b = int(payload.get("max_bytes", 4000))
    raw = out.encode("utf-8")
    if len(raw) + 1 > max_b:
        suffix = b"\n...[truncated]"
        budget = max(0, max_b - len(suffix) - 1)
        out = raw[:budget].decode("utf-8", errors="ignore") + suffix.decode("utf-8")
    print(out)


def _print_list_text(payload: dict[str, Any]) -> None:
    lines = [
        f"[rlc list] count={payload['count']}/{payload['total_matches']} truncated={payload['truncated']}"
    ]
    for item in payload["results"]:
        scope = f"{','.join(item['arch'])}|{','.join(item['obj'])}|{','.join(item['stage'])}"
        lines.append(
            f"- {item['node_id']} [{item['layer']} {item['tier']} {scope} {item['basis']}/{item['confidence']} {item['status']}] "
            f"{item['title']} ({item['source_path']})"
        )
    out = "\n".join(lines)
    max_b = int(payload.get("max_bytes", 8000))
    raw = out.encode("utf-8")
    if len(raw) + 1 > max_b:
        suffix = b"\n...[truncated]"
        budget = max(0, max_b - len(suffix) - 1)
        out = raw[:budget].decode("utf-8", errors="ignore") + suffix.decode("utf-8")
    print(out)


def _print_triage_text(payload: dict[str, Any]) -> None:
    max_b = int(payload.get("max_bytes", 16000))
    playbooks = payload.get("playbooks") or []
    kill_rules = payload.get("kill_rules") or []
    related_bugs = payload.get("related_bugs") or []
    lines = [
        f"[rlc triage] symptom={payload['symptom']!r} arch={payload['arch']} obj={payload['obj']} "
        f"playbooks={len(playbooks)} kill_rules={len(kill_rules)} "
        f"related_bugs={len(related_bugs)}"
    ]
    for kr in kill_rules:
        lines.append(f"  KILL {kr['node_id']}: {kr['title']} -> {kr['metadata'].get('triage')}")
    # Print matched primary playbook BEFORE related_bugs so State-Transition Tables never truncate
    if playbooks:
        primary = playbooks[0]
        lines.append(f"\n--- {primary['node_id']} ({primary['source_path']}) ---")
        lines.append(primary["text"])
    if related_bugs:
        shown_bugs = related_bugs[:5]
        extra_note = f" (showing top {len(shown_bugs)} of {len(related_bugs)})" if len(related_bugs) > len(shown_bugs) else ""
        lines.append(f"\nRelated Bugs{extra_note}:")
        for br in shown_bugs:
            meta = br.get("metadata") or {}
            lines.append(
                f"  BUG {br['node_id']} [{meta.get('bug_class', '')}]: {meta.get('symptom', br['title'])} "
                f"(check={meta.get('check_fn', '-')})"
            )
    for pb in playbooks[1:]:
        lines.append(f"\n--- {pb['node_id']} ({pb['source_path']}) ---")
        lines.append(pb["text"])
    out = "\n".join(lines)
    raw = out.encode("utf-8")
    if len(raw) + 1 > max_b:
        suffix = f"\n...[truncated to --max-bytes {max_b}]".encode("utf-8")
        budget = max(0, max_b - len(suffix) - 1)
        out = raw[:budget].decode("utf-8", errors="ignore") + suffix.decode("utf-8")
    print(out)


def _serialize_triage_json(payload: dict[str, Any], max_bytes: int) -> str:
    """Serialize triage payload to valid JSON strictly respecting `max_bytes` UTF-8 bytes (minimum 64)."""
    budget = _validate_max_bytes(max_bytes)

    def _dumps(obj: Mapping[str, Any], compact: bool) -> str:
        return (
            json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
            if compact
            else json.dumps(obj, indent=2, ensure_ascii=False)
        )

    def _fits(s: str) -> bool:
        return len(s.encode("utf-8")) + 1 <= budget

    initial = _dumps(payload, compact=False)
    if _fits(initial):
        return initial

    out = copy.deepcopy(payload)
    out["truncated"] = True

    # 1. Trim related_bugs from the tail
    while out.get("related_bugs") and not _fits(_dumps(out, compact=False)):
        out["related_bugs"].pop()
    s = _dumps(out, compact=False)
    if _fits(s):
        return s

    # 2. Trim secondary playbooks from the tail
    while len(out.get("playbooks") or []) > 1 and not _fits(_dumps(out, compact=False)):
        out["playbooks"].pop()
    s = _dumps(out, compact=False)
    if _fits(s):
        return s

    # 3. Switch to compact JSON
    s = _dumps(out, compact=True)
    if _fits(s):
        return s

    # 4. Drop kill_rules from the tail if still over budget
    while out.get("kill_rules") and not _fits(_dumps(out, compact=True)):
        out["kill_rules"].pop()
    s = _dumps(out, compact=True)
    if _fits(s):
        return s

    # 5. Trim primary playbook text/fields to fit tight byte caps
    if out.get("playbooks"):
        pb = out["playbooks"][0]
        pb_text = str(pb.get("text") or "")
        # First try keeping full pb object with truncated text
        lo, hi = 0, len(pb_text)
        best: str | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            pb["text"] = (pb_text[:mid] + "...[truncated]") if mid < len(pb_text) else pb_text
            cand = _dumps(out, compact=True)
            if _fits(cand):
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        if best is not None:
            return best

        # Strip verbose metadata on primary playbook for ultra-tight caps (e.g. 400-600 bytes)
        slim_pb = {
            "node_id": pb.get("node_id"),
            "source_path": pb.get("source_path"),
            "title": pb.get("title"),
            "text": "",
        }
        out["playbooks"] = [slim_pb]
        lo, hi = 0, len(pb_text)
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            slim_pb["text"] = (pb_text[:mid] + "...") if mid < len(pb_text) else pb_text
            cand = _dumps(out, compact=True)
            if _fits(cand):
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        if best is not None:
            return best
        out["playbooks"] = []

    s = _dumps(out, compact=True)
    if _fits(s):
        return s

    for fallback in (
        {"symptom": out.get("symptom"), "truncated": True, "playbooks": []},
        {"truncated": True, "playbooks": []},
        {"truncated": True},
    ):
        cand = _dumps(fallback, compact=True)
        if _fits(cand):
            return cand
    return '{"truncated":true}'


def _serialize_results_json(payload: dict[str, Any], max_bytes: int) -> str:
    """Serialize search/list JSON payload strictly respecting `max_bytes` UTF-8 bytes (minimum 64)."""
    budget = _validate_max_bytes(max_bytes)

    def _dumps(obj: Mapping[str, Any], compact: bool) -> str:
        return (
            json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
            if compact
            else json.dumps(obj, indent=2, ensure_ascii=False)
        )

    def _fits(s: str) -> bool:
        return len(s.encode("utf-8")) + 1 <= budget

    initial = _dumps(payload, compact=False)
    if _fits(initial):
        return initial

    out = copy.deepcopy(payload)
    out["truncated"] = True

    # 1. Trim trailing items in pretty JSON while keeping at least 1 hit
    while len(out.get("results") or []) > 1 and not _fits(_dumps(out, compact=False)):
        out["results"].pop()
        out["count"] = len(out["results"])
    s = _dumps(out, compact=False)
    if _fits(s):
        return s

    # 2. Switch to compact JSON and continue trimming trailing items if needed
    out = copy.deepcopy(payload)
    out["truncated"] = True
    while len(out.get("results") or []) > 1 and not _fits(_dumps(out, compact=True)):
        out["results"].pop()
        out["count"] = len(out["results"])
    s = _dumps(out, compact=True)
    if _fits(s):
        return s

    # 3. Single item still exceeds tight byte cap: trim snippet/wrong_if, then slim to locator keys
    if out.get("results"):
        item = out["results"][0]
        for field in ("snippet", "wrong_if"):
            if field in item and not _fits(_dumps(out, compact=True)):
                orig = str(item.get(field) or "")
                lo, hi = 0, len(orig)
                best: str | None = None
                while lo <= hi:
                    mid = (lo + hi) // 2
                    item[field] = (orig[:mid] + "...") if mid < len(orig) else orig
                    cand = _dumps(out, compact=True)
                    if _fits(cand):
                        best = cand
                        lo = mid + 1
                    else:
                        hi = mid - 1
                if best is not None:
                    return best
                item[field] = ""

        orig_title = str(item.get("title") or "")
        slim = {
            "node_id": item.get("node_id"),
            "layer": item.get("layer"),
            "title": orig_title,
            "source_path": item.get("source_path"),
        }
        out["results"] = [slim]
        out["count"] = 1
        lo, hi = 0, len(orig_title)
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            slim["title"] = (orig_title[:mid] + "...") if mid < len(orig_title) else orig_title
            cand = _dumps(out, compact=True)
            if _fits(cand):
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        if best is not None:
            return best

        out["results"] = []
        out["count"] = 0
        s = _dumps(out, compact=True)
        if _fits(s):
            return s

    for fallback in (
        {"truncated": True, "count": 0, "results": []},
        {"truncated": True},
    ):
        cand = _dumps(fallback, compact=True)
        if _fits(cand):
            return cand
    return '{"truncated":true}'


def main(argv: Sequence[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=argparse.SUPPRESS, help="Repository root directory.")
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output.")

    parser = argparse.ArgumentParser(
        description="Cold-Serve Labs RL Cookbook v2 CLI (SQLite FTS5 L0-L3 memory DB & CI linter)",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", parents=[common], help="Compile build/rlc.db (pass --write-queries to regenerate queries/by-*.md)")
    p_build.add_argument(
        "--write-queries",
        action="store_true",
        help="Also regenerate tracked queries/by-symptom.md, by-architecture.md, and by-objective.md.",
    )

    p_search = sub.add_parser("search", parents=[common], help="Search FTS5 DB with exact scope filters")
    p_search.add_argument("query", type=str, help="Search query string")
    p_search.add_argument("--arch", type=str, default=None, help="Architecture enum(s), comma-separated (e.g. MOE_SHARED,DELTANET)")
    p_search.add_argument("--obj", type=str, default=None, help="Objective enum(s), comma-separated (e.g. RLVR,DPO)")
    p_search.add_argument("--stage", type=str, default=None, help="Stage enum(s), comma-separated")
    p_search.add_argument("--layer", type=str, default=None, help="Comma-separated layers e.g. L1,L2")
    p_search.add_argument(
        "--max-bytes",
        type=int,
        default=4000,
        help="Hard output byte cap (minimum 64 bytes; default: 4000).",
    )
    p_search.add_argument("--history", action="store_true", help="Include retracted and superseded nodes")
    p_search.add_argument("--allow-stale", action="store_true")

    p_list = sub.add_parser("list", parents=[common], help="List nodes filtered by comma-separated scope enums")
    p_list.add_argument("--arch", type=str, default=None, help="Architecture enum(s), comma-separated")
    p_list.add_argument("--obj", type=str, default=None, help="Objective enum(s), comma-separated")
    p_list.add_argument("--stage", type=str, default=None, help="Stage enum(s), comma-separated")
    p_list.add_argument("--layer", type=str, default=None, help="Comma-separated layers e.g. L1,L2")
    p_list.add_argument(
        "--max-bytes",
        type=int,
        default=8000,
        help="Hard output byte cap (minimum 64 bytes; default: 8000).",
    )
    p_list.add_argument("--history", action="store_true", help="Include retracted and superseded nodes")
    p_list.add_argument("--allow-stale", action="store_true")

    p_get = sub.add_parser("get", parents=[common], help="Fetch exact node by ID")
    p_get.add_argument("node_id", type=str)
    p_get.add_argument("--allow-stale", action="store_true")

    p_trace = sub.add_parser("trace", parents=[common], help="Trace node provenance down to L0 sources")
    p_trace.add_argument("node_id", type=str)
    p_trace.add_argument("--history", action="store_true")
    p_trace.add_argument("--allow-stale", action="store_true")

    p_triage = sub.add_parser("triage", parents=[common], help="Retrieve L2 triage loop + scoped kill rules + related bugs")
    p_triage.add_argument("--symptom", required=True, type=str)
    p_triage.add_argument("--arch", type=str, default=None)
    p_triage.add_argument("--obj", type=str, default=None)
    p_triage.add_argument(
        "--max-bytes",
        type=int,
        default=16000,
        help="Hard output byte cap (minimum 64 bytes; default: 16000).",
    )
    p_triage.add_argument("--allow-stale", action="store_true")

    p_lint = sub.add_parser("lint", parents=[common], help="Enforce Writing Rules (R01..R16)")
    p_lint.add_argument("--strict", action="store_true", help="Require full v2 repository layout")
    p_lint.add_argument(
        "--private-denylist",
        type=Path,
        default=None,
        help="Optional path to an untracked file of extra regexes to reject (also reads RLC_PRIVATE_DENYLIST).",
    )

    args = parser.parse_args(argv)
    root = (getattr(args, "root", None) or DEFAULT_REPO_ROOT).resolve()
    as_json = bool(getattr(args, "json", False))

    try:
        if args.cmd == "build":
            res = build_database(root, write_queries=args.write_queries)
            if as_json:
                print(json.dumps(res, indent=2))
            else:
                qnote = f" queries={len(res['queries_written'])}" if res["queries_written"] else ""
                print(
                    f"[rlc build] OK | nodes={res['node_count']} edges={res['edge_count']} "
                    f"hash={res['generation_hash'][:16]} db={res['db_path']}{qnote}"
                )
            return 0

        if args.cmd == "search":
            layers = [x for x in args.layer.split(",") if x.strip()] if args.layer else None
            res = search_db(
                root,
                args.query,
                arch=args.arch,
                obj=args.obj,
                stage=args.stage,
                layers=layers,
                max_bytes=args.max_bytes,
                include_history=args.history,
                allow_stale=args.allow_stale,
            )
            if as_json:
                print(_serialize_results_json(res, args.max_bytes))
            else:
                _print_search_text(res)
            return 0

        if args.cmd == "list":
            layers = [x for x in args.layer.split(",") if x.strip()] if args.layer else None
            res = list_nodes(
                root,
                arch=args.arch,
                obj=args.obj,
                stage=args.stage,
                layers=layers,
                max_bytes=args.max_bytes,
                include_history=args.history,
                allow_stale=args.allow_stale,
            )
            if as_json:
                print(_serialize_results_json(res, args.max_bytes))
            else:
                _print_list_text(res)
            return 0

        if args.cmd == "get":
            res = get_node(root, args.node_id, allow_stale=args.allow_stale)
            if res is None:
                print(f"[rlc get] NOT FOUND: {args.node_id}", file=sys.stderr)
                return 1
            if as_json:
                print(json.dumps(res, indent=2))
            else:
                print(f"{res['node_id']} [{res['layer']} | {res['tier']} | {res['status']}]")
                print(f"Scope: arch={res['arch']} obj={res['obj']} stage={res['stage']}")
                print(f"Epistemic: basis={res['basis']} confidence={res['confidence']}")
                print(f"Source: {res['source_path']}:{res['source_line']} (sha256={res['source_hash'][:16]})")
                if res["wrong_if"]:
                    print(f"wrong_if: {res['wrong_if']}")
                print(res["text"])
                if res["outgoing_edges"]:
                    print("Outgoing edges:", res["outgoing_edges"])
            return 0

        if args.cmd == "trace":
            res = trace_node(root, args.node_id, include_history=args.history, allow_stale=args.allow_stale)
            if res is None:
                print(f"[rlc trace] NOT FOUND: {args.node_id}", file=sys.stderr)
                return 1
            if as_json:
                print(json.dumps(res, indent=2))
            else:
                print(f"[rlc trace] root={res['root_node']} nodes={len(res['nodes'])} edges={len(res['edges'])}")
                for n in res["nodes"]:
                    print(
                        f"  [{n['layer']}] {n['node_id']} ({n['status']}, {n['basis']}) "
                        f"-> {n['source_path']}:{n['source_line']} #{n['source_hash'][:16]}"
                    )
                for e in res["edges"]:
                    print(f"  edge: {e['src_id']} --{e['rel']}--> {e['dst_id']}")
            return 0

        if args.cmd == "triage":
            res = triage_symptom(
                root,
                args.symptom,
                arch=args.arch,
                obj=args.obj,
                max_bytes=args.max_bytes,
                allow_stale=args.allow_stale,
            )
            if as_json:
                print(_serialize_triage_json(res, args.max_bytes))
            else:
                _print_triage_text(res)
            return 0

        if args.cmd == "lint":
            ok, violations = lint_repo(
                root,
                strict=args.strict,
                private_denylist=args.private_denylist,
            )
            if as_json:
                print(
                    json.dumps(
                        {
                            "ok": ok,
                            "strict": args.strict,
                            "violation_count": len(violations),
                            "violations": [v.to_dict() for v in violations],
                        },
                        indent=2,
                    )
                )
            else:
                status = "PASS" if ok else "FAIL"
                print(f"[rlc lint] {status} | strict={args.strict} violations={len(violations)}")
                for v in violations:
                    print(f"  [{v.rule}] {v.path} ({v.location}): {v.message}", file=sys.stderr)
            return 0 if ok else 1

    except (StaleDBError, ValueError, FileNotFoundError, sqlite3.Error, json.JSONDecodeError, OSError, YAMLParseError) as exc:
        print(f"[rlc] ERROR: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
