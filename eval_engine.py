#!/usr/bin/env python3
"""Closed-loop YouTube analytics postmortem, CSV migration, and prediction calibration engine."""

from __future__ import annotations

import csv
import io
import json
import math
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parent
EVAL_SCRIPT_DIR = Path.home() / ".agents/skills/script-fact-check-and-eval/scripts"

for _path in (WORKSPACE_ROOT, EVAL_SCRIPT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import eval_metrics  # noqa: E402
import run_store  # noqa: E402

BASE_COLUMNS: list[str] = [
    "run_id",
    "title",
    "predicted",
    "actual",
    "views",
    "ctr_pct",
    "avd_pct",
    "notes",
]

EXTENDED_COLUMNS: list[str] = [
    "impressions",
    "retention_30s_pct",
    "traffic_source",
    "horizon",
    "bottleneck_diagnosis",
    "created_at",
]

EVAL_COLUMNS: list[str] = BASE_COLUMNS + EXTENDED_COLUMNS

NUMERIC_COLUMNS: frozenset[str] = frozenset({
    "views",
    "ctr_pct",
    "avd_pct",
    "impressions",
    "retention_30s_pct",
})

INTEGER_COLUMNS: frozenset[str] = frozenset({"views", "impressions"})

_FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@")
_DANGEROUS_LEADING_CHARS: tuple[str, ...] = ("\t", "\r", "\n")


def sanitize_csv_cell(value: object) -> str:
    """Neutralize spreadsheet formula-injection prefixes in string CSV cells."""
    if value is None:
        return ""
    text = str(value)
    if not text or text.startswith("'"):
        return text
    stripped = text.lstrip()
    if text[0] in _DANGEROUS_LEADING_CHARS or (stripped and stripped[0] in _FORMULA_PREFIXES):
        return f"'{text}"
    return text


def _resolve_eval_csv(target: Path) -> Path:
    """Resolve either a channel directory or an explicit eval_history.csv path."""
    path = Path(target)
    if path.suffix.lower() == ".csv" or path.is_file():
        return path
    return path / "eval_history.csv"


def _lock_for_csv(csv_path: Path) -> Path:
    return csv_path.parent / f".{csv_path.name}.lock"


def _parse_numeric_cell(col: str, raw: object, *, allow_empty: bool = True) -> str:
    """Validate a numeric field and return a clean canonical numeric string."""
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        if allow_empty:
            return ""
        raise ValueError(f"Numeric column {col!r} cannot be empty")
    if isinstance(raw, bool):
        raise ValueError(f"Numeric column {col!r} cannot be a boolean: {raw!r}")
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped[0] in ("=", "@") or raw[0] in _DANGEROUS_LEADING_CHARS:
            raise ValueError(f"Invalid numeric value for {col!r}: {raw!r}")
        try:
            num = float(stripped)
        except ValueError as exc:
            raise ValueError(f"Invalid numeric value for {col!r}: {raw!r}") from exc
    elif isinstance(raw, (int, float)):
        num = float(raw)
    else:
        raise ValueError(f"Invalid numeric type for {col!r}: {type(raw).__name__}")

    if not math.isfinite(num):
        raise ValueError(f"Numeric column {col!r} must be finite: {raw!r}")

    if col in INTEGER_COLUMNS and num.is_integer():
        return str(int(num))
    if isinstance(raw, int) and not isinstance(raw, bool):
        return str(raw)
    if num.is_integer() and col in INTEGER_COLUMNS:
        return str(int(num))
    return f"{num:g}" if col in INTEGER_COLUMNS else str(num)


def _safe_float(raw: object, default: float = 0.0) -> float:
    if raw is None or isinstance(raw, bool):
        return default
    text = str(raw).strip()
    if not text:
        return default
    try:
        val = float(text)
        return val if math.isfinite(val) else default
    except ValueError:
        return default


def _render_csv_text(fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(fieldnames), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({col: row.get(col, "") for col in fieldnames})
    return buf.getvalue()


def _migrate_eval_csv_unlocked(csv_path: Path) -> bool:
    if not csv_path.is_file():
        return False
    raw_text = csv_path.read_text(encoding="utf-8")
    if not raw_text.strip():
        run_store.atomic_write_text(csv_path, _render_csv_text(EVAL_COLUMNS, []))
        return True

    reader = csv.DictReader(io.StringIO(raw_text))
    if reader.fieldnames == EVAL_COLUMNS:
        return False

    migrated_rows: list[dict[str, str]] = []
    for row in reader:
        normalized: dict[str, str] = {}
        for col in EVAL_COLUMNS:
            val = row.get(col, "")
            if col in NUMERIC_COLUMNS:
                normalized[col] = _parse_numeric_cell(col, val, allow_empty=True)
            else:
                normalized[col] = sanitize_csv_cell(val)
        migrated_rows.append(normalized)

    run_store.atomic_write_text(csv_path, _render_csv_text(EVAL_COLUMNS, migrated_rows))
    return True


def migrate_eval_csv(target: Path) -> bool:
    """Upgrade a legacy eval_history.csv header in place to EVAL_COLUMNS without losing rows."""
    csv_path = _resolve_eval_csv(target)
    if not csv_path.is_file():
        return False
    with run_store.lock_path(_lock_for_csv(csv_path)):
        return _migrate_eval_csv_unlocked(csv_path)


def read_eval_rows(target: Path) -> list[dict[str, str]]:
    """Read eval_history.csv rows normalized to EVAL_COLUMNS without mutating disk."""
    csv_path = _resolve_eval_csv(target)
    if not csv_path.is_file():
        return []
    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows: list[dict[str, str]] = []
        for raw in reader:
            rows.append({col: str(raw.get(col, "") or "") for col in EVAL_COLUMNS})
        return rows


def diagnose_bottleneck(
    row: Mapping[str, Any],
    baseline: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the 5-step YouTube Analytics bottleneck decision tree against channel baseline."""
    base = baseline or {}
    views = _safe_float(row.get("views"))
    impressions = _safe_float(row.get("impressions"))
    ctr = _safe_float(row.get("ctr_pct"))
    ret30 = _safe_float(row.get("retention_30s_pct"))
    avd = _safe_float(row.get("avd_pct"))

    base_views = _safe_float(base.get("avg_views"))
    base_ctr = _safe_float(base.get("ctr_pct"))
    base_avd = _safe_float(base.get("avd_pct"))
    base_impr = _safe_float(base.get("avg_impressions"))
    if base_impr <= 0 and base_views > 0 and base_ctr > 0:
        base_impr = base_views / (base_ctr / 100.0)
    base_ret30 = _safe_float(base.get("retention_30s_pct"))

    if views <= 0 and impressions <= 0:
        return {
            "code": "insufficient_data",
            "label": "Insufficient Data",
            "step": 0,
            "summary": "Video has no recorded views or impressions yet.",
            "fix_now": "Wait for initial 24h-7d impression data before diagnosing.",
            "fix_next": "Record impressions, CTR %, 30s retention %, and AVD % after publish.",
        }

    ctr_threshold_healthy = max(4.0, base_ctr * 0.9) if base_ctr > 0 else 4.0
    ctr_threshold_low = (base_ctr * 0.65) if base_ctr > 0 else 3.5
    ret30_threshold_low = max(45.0, base_ret30 * 0.75) if base_ret30 > 0 else 45.0
    avd_threshold_low = (base_avd * 0.78) if base_avd > 0 else 38.0

    # Step 1: Low impressions / reach + healthy CTR -> Topic Ceiling / Niche Cap
    low_reach = False
    if impressions > 0 and base_impr > 0 and impressions < base_impr * 0.4:
        low_reach = True
    elif impressions <= 0 and base_views > 0 and views < base_views * 0.4:
        low_reach = True

    if low_reach and ctr > 0 and ctr >= ctr_threshold_healthy:
        return {
            "code": "topic_ceiling",
            "label": "Topic Ceiling / Niche Cap",
            "step": 1,
            "summary": "Packaging converted well (healthy CTR), but total impressions/reach remained narrow.",
            "fix_now": "Broaden title framing to connect with an adjacent high-demand problem cluster.",
            "fix_next": "Widen topic stakes and target broader browse/suggested entry points.",
        }

    # Step 2: High/normal impressions + low CTR (only when CTR was actually reported > 0)
    if ctr > 0 and ctr < ctr_threshold_low:
        return {
            "code": "packaging_failure",
            "label": "Packaging / Low CTR",
            "step": 2,
            "summary": "Impressions reached viewers, but title/thumbnail CTR fell below channel baseline.",
            "fix_now": "Run YouTube Test & Compare with a higher-contrast thumbnail and clearer curiosity gap.",
            "fix_next": "Draft and validate 3 packaging angles before scripting the next upload.",
        }

    # Step 3: Good CTR + steep drop in first 30 seconds -> 0-30s Hook Cliff
    if ret30 > 0 and ret30 < ret30_threshold_low:
        return {
            "code": "hook_cliff",
            "label": "0-30s Hook Cliff",
            "step": 3,
            "summary": "Viewers clicked, then dropped sharply in the first 30 seconds.",
            "fix_now": "Trim dead intro preamble in YouTube Studio if the opening stalls before proof.",
            "fix_next": "Deliver visual/verbal proof of the title promise within the first 10 seconds.",
        }

    # Step 4: Strong 30s retention + gradual mid-video bleed -> Mid-Video AVD Bleed
    if avd > 0 and avd < avd_threshold_low:
        return {
            "code": "mid_video_bleed",
            "label": "Mid-Video AVD Bleed",
            "step": 4,
            "summary": "Opening hook held attention, but mid-video pacing leaked retention.",
            "fix_now": "Add chapter markers to help viewers jump to high-value payoffs.",
            "fix_next": "Tighten beat turnover (<=3.0s Shorts / <=4.0s Long) and defer the main payoff.",
        }

    # Step 5: Weak payoff / missing funnel when explicitly flagged in notes or funnel miss
    notes_lower = str(row.get("notes") or "").lower()
    if any(tok in notes_lower for tok in ("low subs", "no shares", "weak payoff", "missing funnel")):
        return {
            "code": "weak_funnel",
            "label": "Weak Payoff / Missing Funnel",
            "step": 5,
            "summary": "Retention held, but viewers did not convert into subs, shares, or next-video clicks.",
            "fix_now": "Pin a next-video bridge comment and refine end-screen element placement.",
            "fix_next": "Script a crisp verbal + visual bridge to a related video in the final 10 seconds.",
        }

    return {
        "code": "healthy_winner",
        "label": "Healthy Winner",
        "step": 5,
        "summary": "Reach, click-through rate, hook retention, and AVD met or exceeded channel expectations.",
        "fix_now": "Link this video from top-performing related end screens to compound session time.",
        "fix_next": "Replicate this packaging-to-hook alignment on an adjacent high-ceiling topic.",
    }


def append_eval_row(
    target: Path,
    row: Mapping[str, Any],
    baseline: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Validate, diagnose, sanitize, and append an evaluation row to eval_history.csv."""
    csv_path = _resolve_eval_csv(target)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    effective_baseline = dict(baseline or {})
    if not effective_baseline:
        ch_json = csv_path.parent / "channel.json"
        if ch_json.is_file():
            try:
                effective_baseline = dict(json.loads(ch_json.read_text(encoding="utf-8")).get("baseline_metrics") or {})
            except Exception:
                effective_baseline = {}

    pred_bool = eval_metrics.parse_label(row["predicted"])
    act_bool = eval_metrics.parse_label(row["actual"])

    prepared: dict[str, str] = {
        "run_id": sanitize_csv_cell(row.get("run_id", "")),
        "title": sanitize_csv_cell(row.get("title", "")),
        "predicted": "true" if pred_bool else "false",
        "actual": "true" if act_bool else "false",
        "views": _parse_numeric_cell("views", row.get("views"), allow_empty=True) or "0",
        "ctr_pct": _parse_numeric_cell("ctr_pct", row.get("ctr_pct"), allow_empty=True) or "0.0",
        "avd_pct": _parse_numeric_cell("avd_pct", row.get("avd_pct"), allow_empty=True) or "0.0",
        "notes": sanitize_csv_cell(row.get("notes", "")),
        "impressions": _parse_numeric_cell("impressions", row.get("impressions"), allow_empty=True),
        "retention_30s_pct": _parse_numeric_cell(
            "retention_30s_pct", row.get("retention_30s_pct"), allow_empty=True
        ),
        "traffic_source": sanitize_csv_cell(row.get("traffic_source", "")),
        "horizon": sanitize_csv_cell(row.get("horizon", "")),
        "bottleneck_diagnosis": "",
        "created_at": sanitize_csv_cell(
            str(row.get("created_at") or "").strip() or datetime.now(timezone.utc).isoformat()
        ),
    }

    explicit_diag = str(row.get("bottleneck_diagnosis") or "").strip()
    if explicit_diag:
        prepared["bottleneck_diagnosis"] = sanitize_csv_cell(explicit_diag)
    else:
        diag = diagnose_bottleneck(prepared, effective_baseline)
        prepared["bottleneck_diagnosis"] = sanitize_csv_cell(diag["label"])

    with run_store.lock_path(_lock_for_csv(csv_path)):
        if csv_path.is_file():
            _migrate_eval_csv_unlocked(csv_path)
            existing = read_eval_rows(csv_path)
        else:
            existing = []
        existing.append(prepared)
        run_store.atomic_write_text(csv_path, _render_csv_text(EVAL_COLUMNS, existing))

    return prepared


def load_eval_summary(
    target: Path,
    baseline: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute prediction metrics, bottleneck counts, and calibration notes for a channel."""
    csv_path = _resolve_eval_csv(target)
    rows = read_eval_rows(csv_path)
    if not rows:
        return {
            "rows": [],
            "metrics": None,
            "bottleneck_counts": {},
            "calibration_notes": [
                "No eval_history.csv rows recorded yet; pre-publish predictions are uncalibrated."
            ],
        }

    pairs: list[tuple[object, object]] = []
    bottleneck_counter: Counter[str] = Counter()
    enriched_rows: list[dict[str, Any]] = []

    for row in rows:
        diag = diagnose_bottleneck(row, baseline)
        label = str(row.get("bottleneck_diagnosis") or "").strip() or diag["label"]
        bottleneck_counter[label] += 1
        enriched = dict(row)
        enriched["bottleneck_diagnosis"] = label
        enriched["diagnosis"] = diag
        enriched_rows.append(enriched)
        pairs.append((row["predicted"], row["actual"]))

    tp, fp, fn, tn = eval_metrics.counts_from_pairs(pairs)
    metrics = eval_metrics.compute_report(tp, fp, fn, tn)

    calibration_notes: list[str] = []
    prec = metrics.get("precision")
    rec = metrics.get("recall")
    if fp > 0:
        prec_s = f"{prec * 100:.1f}%" if isinstance(prec, float) else "N/A"
        calibration_notes.append(
            f"False-positive over-optimism ({fp} FP, precision {prec_s}): tighten packaging and 0-30s hook gates before production."
        )
    if fn > 0:
        rec_s = f"{rec * 100:.1f}%" if isinstance(rec, float) else "N/A"
        calibration_notes.append(
            f"False-negative breakout misses ({fn} FN, recall {rec_s}): avoid over-filtering unconventional high-ceiling angles."
        )

    failure_counts = {k: v for k, v in bottleneck_counter.items() if k != "Healthy Winner"}
    if failure_counts:
        top_issue, top_n = max(failure_counts.items(), key=lambda kv: kv[1])
        calibration_notes.append(
            f"Top recurring bottleneck: {top_issue} ({top_n}/{len(rows)} videos)."
        )

    for w in metrics.get("warnings") or []:
        calibration_notes.append(str(w))

    if not calibration_notes:
        calibration_notes.append("Predictions are well-calibrated across recorded videos.")

    return {
        "rows": enriched_rows,
        "metrics": metrics,
        "bottleneck_counts": dict(bottleneck_counter),
        "calibration_notes": calibration_notes,
    }


def format_calibration_context(
    target: Path,
    baseline: Mapping[str, Any] | None = None,
    limit: int = 5,
) -> str:
    """Format a compact calibration block for Phase 1 OmniRoute topic/packaging prompts."""
    summary = load_eval_summary(target, baseline)
    rows = summary["rows"]
    metrics = summary["metrics"]
    if not rows or not metrics:
        return ""

    conf = metrics["confusion"]
    prec = metrics["precision"]
    rec = metrics["recall"]
    f1 = metrics["f1"]
    prec_s = f"{prec * 100:.1f}%" if isinstance(prec, float) else "N/A"
    rec_s = f"{rec * 100:.1f}%" if isinstance(rec, float) else "N/A"
    f1_s = f"{f1 * 100:.1f}%" if isinstance(f1, float) else "N/A"

    lines = [
        "Channel Prediction Calibration Summary:",
        f"- Precision: {prec_s} | Recall: {rec_s} | F1: {f1_s} (TP={conf['tp']}, FP={conf['fp']}, FN={conf['fn']}, TN={conf['tn']})",
    ]
    if summary["bottleneck_counts"]:
        counts_s = ", ".join(f"{k}: {v}" for k, v in summary["bottleneck_counts"].items())
        lines.append(f"- Bottlenecks: {counts_s}")
    for note in summary["calibration_notes"]:
        lines.append(f"- Note: {note}")

    recent = rows[-max(1, limit):]
    lines.append("- Recent Outcomes:")
    for r in recent:
        lines.append(
            f"  * {r['title']} | pred={r['predicted']} actual={r['actual']} | "
            f"views={r['views']} ctr={r['ctr_pct']}% avd={r['avd_pct']}% | {r['bottleneck_diagnosis']}"
        )
    return "\n".join(lines)


def compute_updated_baseline(
    rows: Sequence[Mapping[str, Any]],
    current_baseline: Mapping[str, Any],
    window: int = 10,
) -> dict[str, Any]:
    """Compute an outlier-resistant rolling-median baseline from recent published rows."""
    published = [r for r in rows if _safe_float(r.get("views")) > 0]
    if not published:
        return dict(current_baseline)

    recent = published[-max(1, int(window)):]
    updated = dict(current_baseline)

    views_vals = [_safe_float(r.get("views")) for r in recent]
    updated["avg_views"] = int(round(statistics.median(views_vals)))

    ctr_vals = [_safe_float(r.get("ctr_pct")) for r in recent if _safe_float(r.get("ctr_pct")) > 0]
    if ctr_vals:
        updated["ctr_pct"] = round(float(statistics.median(ctr_vals)), 2)

    avd_vals = [_safe_float(r.get("avd_pct")) for r in recent if _safe_float(r.get("avd_pct")) > 0]
    if avd_vals:
        updated["avd_pct"] = round(float(statistics.median(avd_vals)), 2)

    impr_vals = [_safe_float(r.get("impressions")) for r in recent if _safe_float(r.get("impressions")) > 0]
    if impr_vals and "avg_impressions" in updated:
        updated["avg_impressions"] = int(round(statistics.median(impr_vals)))

    ret30_vals = [
        _safe_float(r.get("retention_30s_pct"))
        for r in recent
        if _safe_float(r.get("retention_30s_pct")) > 0
    ]
    if ret30_vals and "retention_30s_pct" in updated:
        updated["retention_30s_pct"] = round(float(statistics.median(ret30_vals)), 2)

    traffic_vals = [
        str(r.get("traffic_source") or "").strip().lstrip("'")
        for r in recent
        if str(r.get("traffic_source") or "").strip()
    ]
    if traffic_vals:
        counts = Counter(traffic_vals)
        max_freq = max(counts.values())
        # Break ties by preferring the most recent traffic source in the window.
        best_traffic = next(t for t in reversed(traffic_vals) if counts[t] == max_freq)
        updated["primary_traffic"] = best_traffic

    return updated
