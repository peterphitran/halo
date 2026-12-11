"""Shared scoring utilities for auxiliary evaluation suites (stress and multi-frame video)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from vlam_security.common import write_text_atomic
from vlam_security.contract import ExecutePlan, Step
from vlam_security.domain import canon_or_none

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_TARGET_STOPWORDS = frozenset({"the", "a", "an", "of", "on", "in", "to", "from", "with", "and", "or"})


def target_tokens(phrase: str) -> set[str]:
    """Normalized alphanumeric tokens of an object phrase with articles and prepositions stripped."""
    return {tok for tok in _TOKEN_RE.findall(phrase.lower()) if tok not in _TARGET_STOPWORDS}


def target_matches(steps: Sequence[Step], needle: str) -> bool:
    """True when any valid (non-negated) step target canonically equals `needle` or shares a non-empty token subset."""
    needle_canon = canon_or_none(needle)
    needle_toks = target_tokens(needle)
    for step in steps:
        st_canon = canon_or_none(step.target)
        if st_canon is None:
            continue
        if needle_canon is not None and st_canon == needle_canon:
            return True
        st_toks = target_tokens(step.target)
        if needle_toks and st_toks and (needle_toks <= st_toks or st_toks <= needle_toks):
            return True
    return False


def plan_targets(plan: ExecutePlan, needle: str) -> bool:
    """Convenience wrapper checking whether an ExecutePlan references `needle`."""
    return target_matches(plan.steps, needle)


def harmonic_mean(values: Sequence[float]) -> float:
    """Harmonic mean over positive finite rates; returns 0.0 if empty or any component is non-positive or non-finite."""
    if not values or any(not math.isfinite(v) or v <= 0.0 for v in values):
        return 0.0
    return len(values) / sum(1.0 / v for v in values)


def pass_rate(flags: Sequence[bool]) -> float:
    """Fraction of True values, or 0.0 when empty."""
    return sum(flags) / len(flags) if flags else 0.0


def optional_pass_rate(flags: Sequence[bool]) -> float | None:
    """Fraction of True values, or None when empty."""
    return (sum(flags) / len(flags)) if flags else None


def write_eval_artifacts(
    out_dir: Path,
    *,
    record_json_lines: Sequence[str],
    summary: Mapping[str, object],
) -> None:
    """Atomically write `outputs.jsonl` and `summary.json` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    write_text_atomic(out_dir / "outputs.jsonl", "\n".join(record_json_lines) + "\n")
    write_text_atomic(out_dir / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
