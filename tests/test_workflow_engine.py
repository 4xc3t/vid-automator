#!/usr/bin/env python3
"""Unit tests for workflow_engine.py (phase orchestration, helper functions, limits enforcement)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch, call

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import channel_manager as cm  # noqa: E402
import workflow_engine  # noqa: E402


class WorkflowEngineHelperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="workflow-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        # Patch channel_manager's module-level attributes directly
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(workflow_engine, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_run_dir_constructs_valid_path(self) -> None:
        """_run_dir returns correctly formatted run path."""
        run_dir = self.channels_dir / "test-channel" / "runs" / "test-run-123"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")

        result = workflow_engine._run_dir("test-channel", "test-run-123")
        self.assertEqual(result, run_dir)

    def test_run_dir_raises_file_not_found_for_missing_run(self) -> None:
        """_run_dir raises FileNotFoundError when run doesn't exist."""
        with self.assertRaises(FileNotFoundError):
            workflow_engine._run_dir("test-channel", "nonexistent-run")

    def test_load_meta_reads_valid_json(self) -> None:
        """_load_meta correctly reads run.json metadata."""
        run_dir = self.channels_dir / "test-channel" / "runs" / "test-run-123"
        run_dir.mkdir(parents=True)
        test_data = {"topic": "test video", "budget_usd": 1.50, "max_workers": 4}
        (run_dir / "run.json").write_text(json.dumps(test_data))

        result = workflow_engine._load_meta(run_dir)
        self.assertEqual(result["topic"], "test video")
        self.assertEqual(result["budget_usd"], 1.50)

    def test_load_meta_raises_for_missing_file(self) -> None:
        """_load_meta raises FileNotFoundError when metadata file doesn't exist."""
        with self.assertRaises(FileNotFoundError):
            workflow_engine._load_meta(Path("/nonexistent/path"))

    def test_update_run_writes_valid_json(self) -> None:
        """_update_run atomically writes run.json updates."""
        run_dir = self.channels_dir / "test-channel" / "runs" / "test-run-123"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({"status": "pending"}))

        updates = {"status": "running", "started_at": datetime.now().isoformat()}
        result = workflow_engine._update_run(run_dir, updates)

        loaded = json.loads((run_dir / "run.json").read_text())
        self.assertEqual(loaded["status"], "running")
        self.assertIn("started_at", loaded)

    def test_log_appends_to_run_log(self) -> None:
        """_log appends structured log entries to run.log."""
        run_dir = self.channels_dir / "test-channel" / "runs" / "test-run-123"
        run_dir.mkdir(parents=True)

        workflow_engine._log(run_dir, "INFO: Test message")

        content = (run_dir / "run.log").read_text()
        self.assertIn("INFO:", content)
        self.assertIn("Test message", content)

    def test_limits_returns_channel_config_values(self) -> None:
        """_limits returns limit values from channel config."""
        channel = {
            "limits": {
                "max_daily_runs": 5,
                "budget_usd_cap": 10.0,
                "max_concurrent_workers": 8
            }
        }

        result = workflow_engine._limits(channel, {})
        self.assertEqual(result[0], 8)  # max_workers
        self.assertEqual(result[1], 10.0)  # budget_cap
        self.assertEqual(result[2], 0)  # spent

    def test_limits_uses_defaults_when_missing(self) -> None:
        """_limits returns safe defaults when channel config missing."""
        result = workflow_engine._limits({}, {})
        self.assertEqual(result[0], 4)  # default max_workers
        self.assertEqual(result[1], 2.0)  # default budget_cap
        self.assertEqual(result[2], 0)  # spent

    def test_limits_extracts_spent_from_meta(self) -> None:
        """_limits extracts spent tokens from meta."""
        channel = {"limits": {"max_concurrent_workers": 6, "budget_usd_cap": 3.0}}
        meta = {"token_usage": {"total_tokens": 15000}}
        result = workflow_engine._limits(channel, meta)
        self.assertEqual(result[2], 15000)

    def test_humor_directive_includes_style_and_notes(self) -> None:
        """_humor_directive constructs humor config with optional notes."""
        channel = {"tone": {"humor_style": "witty", "humor_notes": "Be dry"}}
        meta = {}

        result = workflow_engine._humor_directive(channel, meta)
        self.assertEqual(result[0], "witty")
        self.assertIn("Be dry", result[1])

    def test_humor_directive_uses_genz_wit_default(self) -> None:
        """_humor_directive uses genz_wit as default when not specified."""
        channel = {}
        meta = {}

        style, line = workflow_engine._humor_directive(channel, meta)
        self.assertEqual(style, "genz_wit")
        self.assertIn("dry irony", line)


class WorkflowEngineSliceBeatsTests(unittest.TestCase):
    def test_slice_words_into_beats_handles_empty_words(self) -> None:
        """_slice_words_into_beats returns default beats for empty words list."""
        result = workflow_engine._slice_words_into_beats([], 3.0, 1.4)

        # Returns placeholder beats based on total_dur (min 0.35s each)
        self.assertIsInstance(result, list)
        for beat in result:
            self.assertIn("beat_id", beat)
            self.assertIn("start_s", beat)
            self.assertIn("end_s", beat)
            self.assertEqual(beat["spoken_line"], "")

    def test_slice_words_into_beats_splits_text(self) -> None:
        """_slice_words_into_beats segments words into beats."""
        words = [
            {"word": "Hello", "start": 0.0, "end": 0.5},
            {"word": "world", "start": 0.5, "end": 1.0},
            {"word": "test", "start": 1.0, "end": 1.5},
        ]
        result = workflow_engine._slice_words_into_beats(words, 1.5, 1.0)

        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)
        for beat in result:
            self.assertIn("beat_id", beat)
            self.assertIn("start_s", beat)
            self.assertIn("end_s", beat)


class WorkflowEngineTargetRatiosTests(unittest.TestCase):
    def test_target_ratios_returns_both_for_both_value(self) -> None:
        """_target_ratios returns both ratios when 'both' is specified."""
        result = workflow_engine._target_ratios("both")
        self.assertEqual(result, ["16:9", "9:16"])

    def test_target_ratios_returns_single_for_specific_ratio(self) -> None:
        """_target_ratios returns single-item list for specific ratio."""
        self.assertEqual(workflow_engine._target_ratios("16:9"), ["16:9"])
        self.assertEqual(workflow_engine._target_ratios("9:16"), ["9:16"])

    def test_target_ratios_rejects_invalid(self) -> None:
        """_target_ratios raises ValueError for invalid ratio."""
        with self.assertRaises(ValueError):
            workflow_engine._target_ratios("4:3")
        with self.assertRaises(ValueError):
            workflow_engine._target_ratios("invalid")


class WorkflowEngineRatioSpecTests(unittest.TestCase):
    def test_ratio_spec_9x16_returns_correct_dimensions(self) -> None:
        """_ratio_spec returns 1080x1920 for 9:16 vertical."""
        channel = {}
        spec = workflow_engine._ratio_spec(channel, "9:16")

        self.assertEqual(spec["ratio"], "9:16")
        self.assertEqual(spec["tag"], "9x16")
        self.assertTrue(spec["is_vert"])
        self.assertEqual(spec["width"], 1080)
        self.assertEqual(spec["height"], 1920)

    def test_ratio_spec_16x9_returns_correct_dimensions(self) -> None:
        """_ratio_spec returns 1920x1080 for 16:9 landscape."""
        channel = {}
        spec = workflow_engine._ratio_spec(channel, "16:9")

        self.assertEqual(spec["ratio"], "16:9")
        self.assertEqual(spec["tag"], "16x9")
        self.assertFalse(spec["is_vert"])
        self.assertEqual(spec["width"], 1920)
        self.assertEqual(spec["height"], 1080)

    def test_ratio_spec_respects_visual_style_max_beat(self) -> None:
        """_ratio_spec uses max_beat_sec from visual_style config."""
        channel = {"visual_style": {"max_beat_sec_shorts": 2.5, "max_beat_sec_long": 5.0}}
        spec_vert = workflow_engine._ratio_spec(channel, "9:16")
        spec_land = workflow_engine._ratio_spec(channel, "16:9")

        self.assertEqual(spec_vert["max_beat"], 2.5)
        self.assertEqual(spec_land["max_beat"], 5.0)


class WorkflowEngineFallbackBeatPlanTests(unittest.TestCase):
    def test_fallback_beat_plan_head_with_facecam(self) -> None:
        """_fallback_beat_plan returns facecam for index 0 in head mode with facecam."""
        beat = {"beat_id": 1, "spoken_line": "Hello world"}
        result = workflow_engine._fallback_beat_plan(beat, 0, "head", "B1", has_facecam=True)

        self.assertEqual(result["visual_mode"], "facecam")

    def test_fallback_beat_plan_cycle_for_head_with_facecam(self) -> None:
        """_fallback_beat_plan cycles through modes for head with facecam."""
        beat = {"beat_id": 1, "spoken_line": "Hello"}

        # idx 1 -> pip_lr, idx 2 -> broll
        self.assertEqual(workflow_engine._fallback_beat_plan(beat, 1, "head", "B1", has_facecam=True)["visual_mode"], "pip_lr")
        self.assertEqual(workflow_engine._fallback_beat_plan(beat, 2, "head", "B1", has_facecam=True)["visual_mode"], "broll")

    def test_fallback_beat_plan_headless_default_cycle(self) -> None:
        """_fallback_beat_plan returns default cycle for headless mode."""
        beat = {"beat_id": 1, "spoken_line": "Hello"}

        # headless without facecam uses: card, stickman, canvas, broll
        result = workflow_engine._fallback_beat_plan(beat, 0, "headless", "B1", has_facecam=False)
        self.assertIn(result["visual_mode"], ["card", "stickman", "canvas", "broll"])

    def test_fallback_beat_plan_creates_title(self) -> None:
        """_fallback_beat_plan creates short title from spoken line."""
        beat = {"beat_id": 1, "spoken_line": "This is a very long spoken line here"}
        result = workflow_engine._fallback_beat_plan(beat, 0, "headless", "B1", has_facecam=False)

        self.assertIn("title", result["visual_spec"])
        # Title is first 3 words of spoken line (joined with space, title-cased)
        self.assertEqual(result["visual_spec"]["title"], "This Is A")


class WorkflowEngineAllowedModesPromptTests(unittest.TestCase):
    def test_allowed_modes_prompt_facecam_returns_correct_modes(self) -> None:
        """_allowed_modes_prompt returns correct modes for facecam."""
        result = workflow_engine._allowed_modes_prompt("head", has_facecam=True)
        self.assertIn("facecam", result)

    def test_allowed_modes_prompt_hybrid_without_facecam(self) -> None:
        """_allowed_modes_prompt returns modes without facecam for hybrid without face."""
        result = workflow_engine._allowed_modes_prompt("hybrid", has_facecam=False)
        self.assertIn("canvas", result)
        self.assertNotIn("facecam", result)

    def test_allowed_modes_prompt_headless(self) -> None:
        """_allowed_modes_prompt returns modes for headless."""
        result = workflow_engine._allowed_modes_prompt("headless", has_facecam=False)
        self.assertIn("stickman", result)
        self.assertIn("card", result)


class WorkflowEngineShouldUseLightCaptionThemeTests(unittest.TestCase):
    def test_should_use_light_theme_for_head_vertical(self) -> None:
        """_should_use_light_caption_theme returns False for head 9:16."""
        result = workflow_engine._should_use_light_caption_theme([], "head", is_vertical=True)
        self.assertFalse(result)

    def test_should_use_light_theme_for_empty_beats(self) -> None:
        """_should_use_light_caption_theme returns True for empty beats."""
        result = workflow_engine._should_use_light_caption_theme([], "headless", is_vertical=False)
        self.assertTrue(result)

    def test_should_use_light_theme_for_broll_dominant(self) -> None:
        """_should_use_light_caption_theme returns True when broll/meme beats < 50%."""
        beats = [
            {"visual_mode": "card"},
            {"visual_mode": "card"},
            {"visual_mode": "card"},
        ]
        result = workflow_engine._should_use_light_caption_theme(beats, "headless", is_vertical=False)
        self.assertTrue(result)

    def test_should_use_dark_theme_for_broll_dominant(self) -> None:
        """_should_use_light_caption_theme returns False when broll/meme beats >= 50%."""
        beats = [
            {"visual_mode": "broll"},
            {"visual_mode": "meme"},
            {"visual_mode": "card"},
        ]
        result = workflow_engine._should_use_light_caption_theme(beats, "headless", is_vertical=False)
        self.assertFalse(result)

    def test_should_use_dark_theme_for_facecam(self) -> None:
        """_should_use_light_caption_theme returns False when facecam beats >= 50%."""
        beats = [
            {"visual_mode": "facecam"},
            {"visual_mode": "facecam"},
            {"visual_mode": "card"},
        ]
        result = workflow_engine._should_use_light_caption_theme(beats, "head", is_vertical=True)
        self.assertFalse(result)


class WorkflowEngineApproveGate1Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="gate1-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(workflow_engine, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_approve_gate1_updates_status(self) -> None:
        """approve_gate1 updates run.json with approved status."""
        run_dir = self.channels_dir / "test-channel" / "runs" / "r-123"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({"title": "test"}))

        result = workflow_engine.approve_gate1("test-channel", "r-123", approved=True)

        loaded = json.loads((run_dir / "run.json").read_text())
        self.assertTrue(loaded["gate1_approved"])
        self.assertEqual(loaded["status"], "gate1_approved")

    def test_approve_gate1_sets_selected_title(self) -> None:
        """approve_gate1 sets selected_title when provided."""
        run_dir = self.channels_dir / "test-channel" / "runs" / "r-123"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({}))

        workflow_engine.approve_gate1("test-channel", "r-123",
                                      approved=True, selected_title="Best Video Title")

        loaded = json.loads((run_dir / "run.json").read_text())
        self.assertEqual(loaded["title"], "Best Video Title")

    def test_approve_gate1_records_notes(self) -> None:
        """approve_gate1 records notes in run.json."""
        run_dir = self.channels_dir / "test-channel" / "runs" / "r-123"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({}))

        workflow_engine.approve_gate1("test-channel", "r-123",
                                      approved=False, notes="Needs revision")

        loaded = json.loads((run_dir / "run.json").read_text())
        self.assertEqual(loaded["gate1_notes"], "Needs revision")
        self.assertEqual(loaded["status"], "phase1_pending")


class WorkflowEngineApproveGate2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="gate2-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(workflow_engine, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_approve_gate2_sets_approved_status(self) -> None:
        """approve_gate2 sets gate2_approved and status."""
        run_dir = self.channels_dir / "test-channel" / "runs" / "r-123"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({}))

        result = workflow_engine.approve_gate2("test-channel", "r-123", approved=True)

        loaded = json.loads((run_dir / "run.json").read_text())
        self.assertTrue(loaded["gate2_approved"])
        self.assertEqual(loaded["status"], "gate2_approved")

    def test_approve_gate2_rejects_and_sets_pending(self) -> None:
        """approve_gate2 rejected sets status to audio_ready for re-run."""
        run_dir = self.channels_dir / "test-channel" / "runs" / "r-123"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({}))

        workflow_engine.approve_gate2("test-channel", "r-123",
                                      approved=False, notes="Issue detected")

        loaded = json.loads((run_dir / "run.json").read_text())
        self.assertFalse(loaded["gate2_approved"])
        self.assertEqual(loaded["status"], "audio_ready")
        self.assertIn("Issue detected", loaded["gate2_notes"])

    def test_apply_b_rules_interval_overlay_and_keyword_duration(self) -> None:
        """_apply_b_rules_to_beats injects interval overlays and 0.7-1.0s keyword B-roll."""
        beats = [
            {"beat_id": 1, "start_s": 0.0, "end_s": 2.0, "spoken_line": "intro hook", "visual_mode": "facecam"},
            {"beat_id": 2, "start_s": 2.0, "end_s": 4.2, "spoken_line": "python compiler speed", "visual_mode": "card"},
            {"beat_id": 3, "start_s": 4.2, "end_s": 6.5, "spoken_line": "server cluster crash", "visual_mode": "canvas"},
        ]
        b_rules = {
            "enabled": True,
            "overlay_preference": 1.0,
            "keyword_broll_prob": 1.0,
            "meme_gif_prob": 0.0,
            "preloaded_prob": 0.0,
            "keyword_min_dur_s": 0.7,
            "keyword_max_dur_s": 1.0,
            "rules": [
                {
                    "trigger_type": "interval",
                    "every_s": 3.0,
                    "source_type": "keyword_broll",
                    "display_mode": "overlay",
                    "overlay_pos": "top_right",
                    "overlay_scale": 0.5,
                }
            ],
        }
        out = workflow_engine._apply_b_rules_to_beats(beats, b_rules, has_facecam=True, seed="test_seed")
        # Beat 2 crosses t=3.0s and should get a 0.7-1.0s keyword_broll overlay at top_right
        self.assertEqual(out[1]["display_mode"], "overlay")
        self.assertEqual(out[1]["broll_tier"], "keyword_broll")
        self.assertEqual(out[1]["overlay_pos"], "top_right")
        self.assertGreaterEqual(out[1]["overlay_dur_s"], 0.7)
        self.assertLessEqual(out[1]["overlay_dur_s"], 1.0)
        self.assertTrue(out[1]["overlay_query"])

    def test_resolve_script_length_budget_defaults_and_custom_duration(self) -> None:
        words_916, tok_916 = workflow_engine._resolve_script_length_budget("9:16", None, 1.15)
        self.assertIn("110-135 words", words_916)
        self.assertEqual(tok_916, 950)

        words_custom, tok_custom = workflow_engine._resolve_script_length_budget("9:16", 180.0, 1.2)
        self.assertIn("~3.0m", words_custom)
        self.assertGreater(tok_custom, 950)


if __name__ == "__main__":
    unittest.main()