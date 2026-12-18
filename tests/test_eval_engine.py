#!/usr/bin/env python3
"""Unit tests for eval_engine (TDD: covers migration, sanitization, bottlenecks, calibration, baseline)."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import eval_engine  # noqa: E402


class TestSanitizeCsvCell(unittest.TestCase):
    def test_neutralizes_formula_prefixes(self) -> None:
        self.assertEqual(eval_engine.sanitize_csv_cell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0")
        self.assertEqual(eval_engine.sanitize_csv_cell("+1+1"), "'+1+1")
        self.assertEqual(eval_engine.sanitize_csv_cell("-2+3"), "'-2+3")
        self.assertEqual(eval_engine.sanitize_csv_cell("@SUM(A1:A2)"), "'@SUM(A1:A2)")
        self.assertEqual(eval_engine.sanitize_csv_cell("\t=1+1"), "'\t=1+1")
        self.assertEqual(eval_engine.sanitize_csv_cell("\r=1+1"), "'\r=1+1")
        self.assertEqual(eval_engine.sanitize_csv_cell("  =1+1"), "'  =1+1")

    def test_preserves_safe_and_already_quoted_strings(self) -> None:
        self.assertEqual(eval_engine.sanitize_csv_cell("TCP vs UDP - Explained"), "TCP vs UDP - Explained")
        self.assertEqual(eval_engine.sanitize_csv_cell(""), "")
        self.assertEqual(eval_engine.sanitize_csv_cell("'=SUM(A1)"), "'=SUM(A1)")


class TestCsvMigrationAndAppending(unittest.TestCase):
    def test_migrates_legacy_8col_csv_without_losing_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            slug_dir = Path(td)
            csv_p = slug_dir / "eval_history.csv"
            with csv_p.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["run_id", "title", "predicted", "actual", "views", "ctr_pct", "avd_pct", "notes"])
                w.writerow(["r1", "Legacy Winner", "true", "true", "12000", "6.8", "54.0", "great hook"])
                w.writerow(["r2", "=SUM(1,2)", "false", "false", "900", "2.1", "41.0", "+bad note"])

            migrated = eval_engine.migrate_eval_csv(csv_p)
            self.assertTrue(migrated)
            # Second migration is a no-op
            self.assertFalse(eval_engine.migrate_eval_csv(csv_p))

            with csv_p.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, eval_engine.EVAL_COLUMNS)
                rows = list(reader)

            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["run_id"], "r1")
            self.assertEqual(rows[0]["title"], "Legacy Winner")
            self.assertEqual(rows[0]["views"], "12000")
            self.assertEqual(rows[0]["impressions"], "")
            self.assertEqual(rows[0]["traffic_source"], "")
            self.assertEqual(rows[1]["title"], "'=SUM(1,2)")
            self.assertEqual(rows[1]["notes"], "'+bad note")

    def test_append_eval_row_sanitizes_strings_and_allows_negative_floats_in_numeric_cols(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            slug_dir = Path(td)
            csv_p = slug_dir / "eval_history.csv"
            with csv_p.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(eval_engine.BASE_COLUMNS)

            eval_engine.append_eval_row(
                slug_dir,
                {
                    "run_id": "@evil_run",
                    "title": "=HYPERLINK(\"http://bad\")",
                    "predicted": True,
                    "actual": False,
                    "views": 1500,
                    "ctr_pct": -1.5,
                    "avd_pct": 42.3,
                    "notes": "-check pacing",
                    "impressions": 30000,
                    "retention_30s_pct": 61.0,
                    "traffic_source": "+Browse",
                    "horizon": "7d",
                },
                baseline={"avg_views": 5000, "ctr_pct": 5.0, "avd_pct": 50.0},
            )

            rows = eval_engine.read_eval_rows(csv_p)
            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertEqual(r["run_id"], "'@evil_run")
            self.assertEqual(r["title"], "'=HYPERLINK(\"http://bad\")")
            self.assertEqual(r["notes"], "'-check pacing")
            self.assertEqual(r["traffic_source"], "'+Browse")
            # Numeric negative float preserved without apostrophe prefix
            self.assertEqual(r["ctr_pct"], "-1.5")
            self.assertEqual(float(r["ctr_pct"]), -1.5)
            self.assertTrue(r["created_at"])
            self.assertTrue(r["bottleneck_diagnosis"])

    def test_append_eval_row_rejects_formula_string_in_numeric_col(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                eval_engine.append_eval_row(
                    Path(td),
                    {
                        "run_id": "r1",
                        "title": "Valid Title",
                        "predicted": True,
                        "actual": True,
                        "views": "=1+1",
                        "ctr_pct": 5.0,
                        "avd_pct": 50.0,
                    },
                )


class TestDiagnoseBottleneck(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = {
            "avg_views": 10000,
            "ctr_pct": 5.0,
            "avd_pct": 50.0,
            "avg_impressions": 200000,
            "retention_30s_pct": 65.0,
            "primary_traffic": "Browse / Shorts Feed",
        }

    def test_topic_ceiling_low_impressions_with_healthy_ctr(self) -> None:
        diag = eval_engine.diagnose_bottleneck(
            {"views": 800, "impressions": 10000, "ctr_pct": 8.0, "retention_30s_pct": 70.0, "avd_pct": 56.0},
            self.baseline,
        )
        self.assertEqual(diag["code"], "topic_ceiling")
        self.assertIn("Topic Ceiling", diag["label"])

    def test_topic_ceiling_legacy_row_without_impressions(self) -> None:
        diag = eval_engine.diagnose_bottleneck(
            {"views": 700, "ctr_pct": 7.2, "avd_pct": 55.0},
            self.baseline,
        )
        self.assertEqual(diag["code"], "topic_ceiling")

    def test_packaging_failure_high_impressions_low_ctr(self) -> None:
        diag = eval_engine.diagnose_bottleneck(
            {"views": 4000, "impressions": 220000, "ctr_pct": 1.8, "retention_30s_pct": 66.0, "avd_pct": 52.0},
            self.baseline,
        )
        self.assertEqual(diag["code"], "packaging_failure")
        self.assertIn("Packaging", diag["label"])

    def test_hook_cliff_steep_drop_in_first_30s(self) -> None:
        diag = eval_engine.diagnose_bottleneck(
            {"views": 9500, "impressions": 160000, "ctr_pct": 5.9, "retention_30s_pct": 34.0, "avd_pct": 28.0},
            self.baseline,
        )
        self.assertEqual(diag["code"], "hook_cliff")
        self.assertIn("0-30s Hook Cliff", diag["label"])

    def test_mid_video_avd_bleed_after_strong_hook(self) -> None:
        diag = eval_engine.diagnose_bottleneck(
            {"views": 11000, "impressions": 180000, "ctr_pct": 6.1, "retention_30s_pct": 68.0, "avd_pct": 31.0},
            self.baseline,
        )
        self.assertEqual(diag["code"], "mid_video_bleed")
        self.assertIn("Mid-Video AVD Bleed", diag["label"])

    def test_healthy_winner(self) -> None:
        diag = eval_engine.diagnose_bottleneck(
            {"views": 22000, "impressions": 320000, "ctr_pct": 6.9, "retention_30s_pct": 72.0, "avd_pct": 57.0, "actual": "true"},
            self.baseline,
        )
        self.assertEqual(diag["code"], "healthy_winner")
        self.assertEqual(diag["label"], "Healthy Winner")

    def test_cold_start_zero_baseline_and_insufficient_data(self) -> None:
        cold_base = {"avg_views": 0, "ctr_pct": 0.0, "avd_pct": 0.0}
        pending = eval_engine.diagnose_bottleneck({"views": 0, "ctr_pct": 0.0, "avd_pct": 0.0}, cold_base)
        self.assertEqual(pending["code"], "insufficient_data")

        winner = eval_engine.diagnose_bottleneck(
            {"views": 2500, "impressions": 35000, "ctr_pct": 7.1, "retention_30s_pct": 69.0, "avd_pct": 54.0},
            cold_base,
        )
        self.assertEqual(winner["code"], "healthy_winner")

    def test_missing_ctr_with_high_views_not_misdiagnosed_as_packaging(self) -> None:
        diag = eval_engine.diagnose_bottleneck(
            {"views": 15000, "ctr_pct": 0.0, "avd_pct": 0.0},
            self.baseline,
        )
        self.assertEqual(diag["code"], "healthy_winner")


class TestCalibrationSummaryAndBaseline(unittest.TestCase):
    def test_empty_eval_history_returns_empty_context(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            slug_dir = Path(td)
            summary = eval_engine.load_eval_summary(slug_dir, {"avg_views": 0, "ctr_pct": 0.0, "avd_pct": 0.0})
            self.assertEqual(summary["rows"], [])
            self.assertIsNone(summary["metrics"])
            self.assertEqual(summary["bottleneck_counts"], {})
            self.assertTrue(summary["calibration_notes"])
            self.assertEqual(eval_engine.format_calibration_context(slug_dir, {}), "")

    def test_summary_and_calibration_context_capture_fp_fn_and_bottlenecks(self) -> None:
        baseline = {"avg_views": 10000, "ctr_pct": 5.0, "avd_pct": 50.0}
        with tempfile.TemporaryDirectory() as td:
            slug_dir = Path(td)
            rows = [
                # TP: Healthy Winner
                {
                    "run_id": "r1",
                    "title": "Why Rust Borrows Work",
                    "predicted": True,
                    "actual": True,
                    "views": 24000,
                    "ctr_pct": 7.0,
                    "avd_pct": 58.0,
                    "impressions": 340000,
                    "retention_30s_pct": 74.0,
                    "traffic_source": "Browse",
                },
                # FP: Packaging Failure
                {
                    "run_id": "r2",
                    "title": "Boring Title Cache Video",
                    "predicted": True,
                    "actual": False,
                    "views": 4000,
                    "ctr_pct": 1.9,
                    "avd_pct": 51.0,
                    "impressions": 210000,
                    "retention_30s_pct": 66.0,
                    "traffic_source": "Browse",
                },
                # FN: Surprise Winner
                {
                    "run_id": "r3",
                    "title": "Unexpected Docker Trick",
                    "predicted": False,
                    "actual": True,
                    "views": 19000,
                    "ctr_pct": 6.4,
                    "avd_pct": 55.0,
                    "impressions": 295000,
                    "retention_30s_pct": 70.0,
                    "traffic_source": "Suggested",
                },
                # TN: Hook Cliff
                {
                    "run_id": "r4",
                    "title": "Slow Intro Database Talk",
                    "predicted": False,
                    "actual": False,
                    "views": 7000,
                    "ctr_pct": 5.5,
                    "avd_pct": 25.0,
                    "impressions": 130000,
                    "retention_30s_pct": 33.0,
                    "traffic_source": "Search",
                },
            ]
            for r in rows:
                eval_engine.append_eval_row(slug_dir, r, baseline=baseline)

            summary = eval_engine.load_eval_summary(slug_dir, baseline)
            self.assertEqual(len(summary["rows"]), 4)
            self.assertEqual(summary["metrics"]["confusion"], {"tp": 1, "fp": 1, "fn": 1, "tn": 1})
            self.assertAlmostEqual(summary["metrics"]["precision"], 0.5)
            self.assertAlmostEqual(summary["metrics"]["recall"], 0.5)
            self.assertEqual(summary["bottleneck_counts"]["Healthy Winner"], 2)
            self.assertEqual(summary["bottleneck_counts"]["Packaging / Low CTR"], 1)
            self.assertEqual(summary["bottleneck_counts"]["0-30s Hook Cliff"], 1)

            notes_joined = "\n".join(summary["calibration_notes"])
            self.assertIn("False-positive", notes_joined)
            self.assertIn("False-negative", notes_joined)

            ctx = eval_engine.format_calibration_context(slug_dir, baseline)
            self.assertIn("Precision", ctx)
            self.assertIn("Recall", ctx)
            self.assertIn("Why Rust Borrows Work", ctx)
            self.assertIn("Boring Title Cache Video", ctx)

    def test_compute_updated_baseline_rolling_median_ignores_unpublished_and_outliers(self) -> None:
        current = {"avg_views": 500, "ctr_pct": 4.0, "avd_pct": 40.0, "primary_traffic": "Browse / Shorts Feed"}
        # Unchanged when no rows have views > 0
        self.assertEqual(
            eval_engine.compute_updated_baseline([{"views": 0, "ctr_pct": 0, "avd_pct": 0}], current),
            current,
        )

        rows = [
            # Old stale row outside window=3
            {"views": 100, "ctr_pct": 1.0, "avd_pct": 20.0, "traffic_source": "External"},
            # Unpublished row (should be ignored)
            {"views": 0, "ctr_pct": 0.0, "avd_pct": 0.0, "traffic_source": "Browse"},
            # Recent 3 valid published rows (including 1 viral outlier)
            {"views": "10000", "ctr_pct": "5.0", "avd_pct": "50.0", "traffic_source": "Browse"},
            {"views": "12000", "ctr_pct": "6.0", "avd_pct": "55.0", "traffic_source": "Browse"},
            {"views": "900000", "ctr_pct": "11.0", "avd_pct": "70.0", "traffic_source": "Suggested"},
        ]
        updated = eval_engine.compute_updated_baseline(rows, current, window=3)
        # Median of [10000, 12000, 900000] = 12000 (not skewed by 900k!)
        self.assertEqual(updated["avg_views"], 12000)
        self.assertEqual(updated["ctr_pct"], 6.0)
        self.assertEqual(updated["avd_pct"], 55.0)
        self.assertEqual(updated["primary_traffic"], "Browse")
        # Original dict was not mutated
        self.assertEqual(current["avg_views"], 500)

    def test_append_eval_row_reads_channel_json_baseline_and_rejects_bad_label(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            slug_dir = Path(td)
            (slug_dir / "channel.json").write_text(
                '{"baseline_metrics": {"avg_views": 10000, "ctr_pct": 5.0, "avd_pct": 50.0}}',
                encoding="utf-8",
            )
            row = eval_engine.append_eval_row(
                slug_dir,
                {
                    "run_id": "r_auto",
                    "title": "Low CTR Auto Baseline",
                    "predicted": "win",
                    "actual": "loss",
                    "views": 3500,
                    "impressions": 200000,
                    "ctr_pct": 1.75,
                    "avd_pct": 52.0,
                },
            )
            self.assertEqual(row["predicted"], "true")
            self.assertEqual(row["actual"], "false")
            self.assertEqual(row["bottleneck_diagnosis"], "Packaging / Low CTR")

            with self.assertRaises(ValueError):
                eval_engine.append_eval_row(
                    slug_dir,
                    {
                        "run_id": "r_bad",
                        "title": "Bad Label",
                        "predicted": "maybe",
                        "actual": "true",
                        "views": 100,
                        "ctr_pct": 5.0,
                        "avd_pct": 50.0,
                    },
                )

    def test_weak_funnel_diagnosis(self) -> None:
        diag = eval_engine.diagnose_bottleneck(
            {
                "views": 11000,
                "impressions": 180000,
                "ctr_pct": 6.1,
                "retention_30s_pct": 70.0,
                "avd_pct": 55.0,
                "notes": "great retention but low subs and weak payoff",
            },
            {"avg_views": 10000, "ctr_pct": 5.0, "avd_pct": 50.0, "retention_30s_pct": 65.0},
        )
        self.assertEqual(diag["code"], "weak_funnel")


if __name__ == "__main__":
    unittest.main()
