#!/usr/bin/env python3
"""Unit tests for channel_manager (TDD: security, concurrency, BGM, voices, presets, CLI)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import channel_manager as cm  # noqa: E402
import run_store  # noqa: E402


class ChannelManagerTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.channels_dir = self.root / "channels"
        self.channels_md = self.root / "CHANNELS.md"
        self.custom_bgm_dir = self.root / "bgm"
        self.audio_lib_dir = self.root / "audio_lib"
        self.styles_dir = self.root / "styles"
        self.kokoro_bin = self.root / "missing_voices.bin"

        self.channels_dir.mkdir(parents=True, exist_ok=True)
        self.custom_bgm_dir.mkdir(parents=True, exist_ok=True)
        self.audio_lib_dir.mkdir(parents=True, exist_ok=True)
        (self.audio_lib_dir / "audio" / "music").mkdir(parents=True, exist_ok=True)

        # Build miniature BGM catalog
        upbeat_mp3 = self.audio_lib_dir / "audio" / "music" / "bgm-sunny.mp3"
        dark_mp3 = self.audio_lib_dir / "audio" / "music" / "bgm-shadow.mp3"
        upbeat_mp3.write_bytes(b"FAKE_MP3_UPBEAT")
        dark_mp3.write_bytes(b"FAKE_MP3_DARK")
        catalog = {
            "assets": [
                {
                    "id": "bgm-sunny",
                    "title": "Sunny",
                    "kind": "music",
                    "category": "upbeat",
                    "tags": ["upbeat", "friendly"],
                    "path": "audio/music/bgm-sunny.mp3",
                },
                {
                    "id": "bgm-shadow",
                    "title": "Shadow",
                    "kind": "music",
                    "category": "epic",
                    "tags": ["epic", "dark"],
                    "path": "audio/music/bgm-shadow.mp3",
                },
            ]
        }
        (self.audio_lib_dir / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")

        custom_track = self.custom_bgm_dir / "custom-groove.mp3"
        custom_track.write_bytes(b"FAKE_MP3_CUSTOM")

        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(cm, "CHANNELS_MD", self.channels_md),
            patch.object(cm, "CUSTOM_BGM_DIR", self.custom_bgm_dir),
            patch.object(cm, "AUDIO_LIB_DIR", self.audio_lib_dir),
            patch.object(cm, "STYLES_DIR", self.styles_dir),
            patch.object(cm, "KOKORO_VOICES_BIN", self.kokoro_bin),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self._td.cleanup()


class TestVoicesAndOptions(ChannelManagerTestBase):
    def test_gemini_voices_has_all_30_and_openai_voices_present(self) -> None:
        self.assertEqual(len(cm.GEMINI_VOICES), 30)
        self.assertEqual(len(set(cm.GEMINI_VOICES)), 30)
        for required in ("Kore", "Puck", "Zephyr", "Sulafat", "Callirrhoe", "Vindemiatrix"):
            self.assertIn(required, cm.GEMINI_VOICES)

        opts = cm.list_options()
        voices = opts["voices"]
        self.assertEqual(len(voices["gemini"]), 30)
        self.assertEqual(
            voices["openai"],
            ["alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse"],
        )

    def test_default_channel_payload_has_optional_bgm_defaults(self) -> None:
        payload = cm._default_channel_payload("demo", "Demo", "Tech", "Devs")
        self.assertEqual(payload["default_bgm_id"], "")
        self.assertEqual(payload["default_bgm_volume_db"], -26.0)


class TestChannelSecurityAndBackwardsCompat(ChannelManagerTestBase):
    def test_rejects_traversal_and_invalid_slugs(self) -> None:
        cm.create_channel("Alpha", "Tech", "Students", slug="alpha")
        for bad in (".", "..", "../alpha", "alpha/../../etc", "BAD_SLUG", "a" * 65):
            with self.subTest(slug=bad):
                with self.assertRaises(ValueError):
                    cm.get_channel(bad)
                with self.assertRaises(ValueError):
                    cm.update_channel(bad, {"name": "X"})
                with self.assertRaises(ValueError):
                    cm.create_run(bad, "Hello")

    def test_legacy_channel_without_new_defaults_loads_cleanly(self) -> None:
        legacy_dir = self.channels_dir / "legacy"
        (legacy_dir / "runs").mkdir(parents=True)
        (legacy_dir / "channel.json").write_text(
            json.dumps({
                "slug": "legacy",
                "name": "Legacy",
                "niche": "Science",
                "target_audience": "Students",
                "mode": "headless",
                "default_ratio": "9:16",
                "limits": {"max_daily_runs": 5, "max_concurrent_workers": 4, "budget_usd_cap": 2.0},
            }),
            encoding="utf-8",
        )
        ch = cm.get_channel("legacy")
        self.assertEqual(ch["default_bgm_id"], "")
        self.assertEqual(ch["default_bgm_volume_db"], -26.0)
        self.assertIn("tone", ch)

    def test_create_and_update_channel_sync_md_and_files(self) -> None:
        created = cm.create_channel(
            name="Tech Byte",
            niche="AI Engineering",
            target_audience="Developers",
            slug="tech-byte",
            default_bgm_id="bgm-sunny",
            default_bgm_volume_db=-22.0,
        )
        self.assertEqual(created["slug"], "tech-byte")
        self.assertTrue((self.channels_dir / "tech-byte" / "channel.json").is_file())
        self.assertTrue((self.channels_dir / "tech-byte" / "eval_history.csv").is_file())
        self.assertTrue((self.channels_dir / "tech-byte" / "README.md").is_file())
        self.assertTrue(self.channels_md.is_file())
        self.assertIn("tech-byte", self.channels_md.read_text(encoding="utf-8"))

        updated = cm.update_channel("tech-byte", {"voice": {"speed": 1.25}, "niche": "Systems"})
        self.assertEqual(updated["voice"]["speed"], 1.25)
        self.assertEqual(updated["voice"]["provider"], "kokoro")
        self.assertEqual(updated["niche"], "Systems")
        self.assertIn("Systems", self.channels_md.read_text(encoding="utf-8"))


class TestRunsQuotasAndConcurrency(ChannelManagerTestBase):
    def test_same_second_run_ids_are_unique_and_valid(self) -> None:
        cm.create_channel("One", "Tech", "Devs", slug="one", max_daily_runs=10)
        fixed_now = datetime(2026, 12, 18, 8, 30, 0, tzinfo=timezone.utc)
        with patch("channel_manager.datetime") as mock_dt:
            mock_dt.now.return_value = fixed_now
            r1 = cm.create_run("one", "Same Second Title")
            r2 = cm.create_run("one", "Same Second Title")

        self.assertNotEqual(r1["run_id"], r2["run_id"])
        self.assertRegex(r1["run_id"], run_store.RUN_ID_RE)
        self.assertRegex(r2["run_id"], run_store.RUN_ID_RE)
        self.assertEqual(cm.count_today_runs(self.channels_dir / "one" / "runs", "20261218"), 2)

    def test_concurrent_create_run_enforces_max_daily_runs_without_race(self) -> None:
        cm.create_channel("Race", "Tech", "Devs", slug="race", max_daily_runs=2)
        results: list[dict[str, object]] = []
        errors: list[Exception] = []
        lock = threading.Lock()
        barrier = threading.Barrier(6)

        def worker(idx: int) -> None:
            barrier.wait()
            try:
                res = cm.create_run("race", f"Video {idx}")
                with lock:
                    results.append(res)
            except RuntimeError as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(results), 2)
        self.assertEqual(len(errors), 4)
        today_prefix = datetime.now(timezone.utc).strftime("%Y%m%d")
        self.assertEqual(cm.count_today_runs(self.channels_dir / "race" / "runs", today_prefix), 2)

    def test_count_today_runs_excludes_error_runs(self) -> None:
        cm.create_channel("Quota", "Tech", "Devs", slug="quota", max_daily_runs=1)
        r1 = cm.create_run("quota", "First")
        run_store.update_run_json(Path(r1["run_dir"]), {"status": "error:phase1"})
        today_prefix = datetime.now(timezone.utc).strftime("%Y%m%d")
        self.assertEqual(cm.count_today_runs(self.channels_dir / "quota" / "runs", today_prefix), 0)
        # Should succeed since the previous run errored out
        r2 = cm.create_run("quota", "Retry")
        self.assertTrue(Path(r2["run_dir"]).is_dir())
        # Next run hits limit unless force=True
        with self.assertRaises(RuntimeError):
            cm.create_run("quota", "Third")
        r3 = cm.create_run("quota", "Forced", force=True)
        self.assertTrue(Path(r3["run_dir"]).is_dir())

    def test_create_run_uses_channel_default_bgm_unless_overridden(self) -> None:
        cm.create_channel(
            "MusicChan",
            "Tech",
            "Devs",
            slug="music-chan",
            default_bgm_id="bgm-sunny",
            default_bgm_volume_db=-20.0,
        )
        r_default = cm.create_run("music-chan", "Uses Default BGM")
        self.assertEqual(r_default["bgm_id"], "bgm-sunny")
        self.assertEqual(r_default["bgm_volume_db"], -20.0)
        self.assertTrue(Path(r_default["bgm_path"]).name == "bgm-sunny.mp3")

        r_off = cm.create_run("music-chan", "No BGM", bgm_id="off")
        self.assertEqual(r_off["bgm_id"], "")
        self.assertEqual(r_off["bgm_path"], "")


class TestBgmResolutionSecurityAndMoods(ChannelManagerTestBase):
    def test_resolve_bgm_random_and_mood(self) -> None:
        rand_path = cm.resolve_bgm_path("random")
        self.assertIsNotNone(rand_path)
        self.assertTrue(rand_path.is_file())

        upbeat = cm.resolve_bgm_path("mood:upbeat")
        self.assertIsNotNone(upbeat)
        self.assertEqual(upbeat.name, "bgm-sunny.mp3")

        dark = cm.resolve_bgm_path("mood:dark")
        self.assertIsNotNone(dark)
        self.assertEqual(dark.name, "bgm-shadow.mp3")

        self.assertIsNone(cm.resolve_bgm_path("mood:nonexistent-mood"))

    def test_resolve_bgm_blocks_arbitrary_paths_by_default_but_allows_safe_dirs_and_cli_opt_in(self) -> None:
        outside_mp3 = self.root / "outside_secret.mp3"
        outside_mp3.write_bytes(b"OUTSIDE")

        # Arbitrary external path rejected by default
        self.assertIsNone(cm.resolve_bgm_path(str(outside_mp3)))
        # Arbitrary path allowed with opt-in
        resolved_opt_in = cm.resolve_bgm_path(str(outside_mp3), allow_arbitrary_path=True)
        self.assertEqual(resolved_opt_in, outside_mp3.resolve())

        # Safe dirs allowed even with allow_arbitrary_path=False
        custom_file = self.custom_bgm_dir / "custom-groove.mp3"
        lib_file = self.audio_lib_dir / "audio" / "music" / "bgm-sunny.mp3"
        self.assertEqual(cm.resolve_bgm_path(str(custom_file)), custom_file.resolve())
        self.assertEqual(cm.resolve_bgm_path(str(lib_file)), lib_file.resolve())
        self.assertEqual(cm.resolve_bgm_path("custom:custom-groove.mp3"), custom_file.resolve())

        # Run assets dir allowed with allow_arbitrary_path=False
        cm.create_channel("Assets", "Tech", "Devs", slug="assets-chan")
        run = cm.create_run("assets-chan", "Asset BGM Test")
        run_asset = Path(run["run_dir"]) / "assets" / "uploaded.mp3"
        run_asset.write_bytes(b"RUN_ASSET")
        self.assertEqual(cm.resolve_bgm_path(str(run_asset)), run_asset.resolve())

        # Non-assets file inside run dir (e.g. run.json) is NOT allowed as BGM path
        self.assertIsNone(cm.resolve_bgm_path(str(Path(run["run_dir"]) / "run.json")))

        # create_run rejects arbitrary bgm_path unless allow_arbitrary_bgm_path=True
        with self.assertRaises(ValueError):
            cm.create_run("assets-chan", "Blocked External", bgm_path=str(outside_mp3))
        cli_run = cm.create_run(
            "assets-chan",
            "Allowed CLI External",
            bgm_path=str(outside_mp3),
            allow_arbitrary_bgm_path=True,
        )
        self.assertEqual(cli_run["bgm_path"], str(outside_mp3.resolve()))


class TestChannelPresetsAndDuplication(ChannelManagerTestBase):
    def test_export_import_and_duplicate_strip_host_bgm_path(self) -> None:
        cm.create_channel(
            "Source Chan",
            "Systems",
            "Engineers",
            slug="source-chan",
            design_recipe="d03_tokyo_neon",
            stickman_style="B2",
            voice_provider="gemini",
            voice_id="Kore",
            speed=1.2,
            default_bgm_id="bgm-sunny",
            default_bgm_volume_db=-24.0,
            banned_topics=["politics"],
        )
        # Inject host-specific bgm_path and nested voice customization
        cm.update_channel(
            "source-chan",
            {
                "bgm_path": "/Users/alice/Music/local-only.mp3",
                "voice": {"comma_ms": 95, "bgm_path": "/tmp/nested-secret.mp3"},
                "baseline": {"avg_views": 50000, "ctr_pct": 7.5, "avd_pct": 60.0},
            },
        )

        preset = cm.export_channel_preset("source-chan")
        self.assertEqual(preset["schema"], cm.CHANNEL_PRESET_SCHEMA)
        self.assertEqual(preset["version"], cm.CHANNEL_PRESET_VERSION)
        self.assertNotIn("bgm_path", json.dumps(preset))
        self.assertEqual(preset["channel"]["default_bgm_id"], "bgm-sunny")
        self.assertEqual(preset["channel"]["voice"]["comma_ms"], 95)

        imported = cm.import_channel_preset(preset, new_slug="imported-chan", new_name="Imported Chan")
        self.assertEqual(imported["slug"], "imported-chan")
        self.assertEqual(imported["name"], "Imported Chan")
        self.assertEqual(imported["visual_style"]["design_recipe"], "d03_tokyo_neon")
        self.assertEqual(imported["voice"]["provider"], "gemini")
        self.assertEqual(imported["voice"]["comma_ms"], 95)
        self.assertEqual(imported["default_bgm_id"], "bgm-sunny")
        self.assertEqual(imported["default_bgm_volume_db"], -24.0)
        self.assertEqual(imported["baseline"]["avg_views"], 0)
        self.assertNotIn("bgm_path", json.dumps(imported))

        dup = cm.duplicate_channel("source-chan", new_name="Clone Chan", new_slug="clone-chan")
        self.assertEqual(dup["slug"], "clone-chan")
        self.assertEqual(dup["name"], "Clone Chan")
        self.assertEqual(dup["guardrails"]["banned_topics"], ["politics"])
        self.assertTrue((self.channels_dir / "clone-chan" / "eval_history.csv").is_file())
        self.assertNotIn("bgm_path", json.dumps(dup))

    def test_import_rejects_invalid_preset_schema_or_version(self) -> None:
        with self.assertRaises(ValueError):
            cm.import_channel_preset({"schema": "wrong", "version": 1, "channel": {}})
        with self.assertRaises(ValueError):
            cm.import_channel_preset({"schema": cm.CHANNEL_PRESET_SCHEMA, "version": 999, "channel": {}})


class TestCLIBackwardsCompatibility(ChannelManagerTestBase):
    def _run_cli(self, argv: list[str]) -> object:
        buf = io.StringIO()
        with patch.object(sys, "argv", argv), redirect_stdout(buf):
            code = cm.main()
        self.assertEqual(code, 0)
        return json.loads(buf.getvalue())

    def test_cli_commands_work_end_to_end(self) -> None:
        opts = self._run_cli(["channel_manager.py", "list-options"])
        self.assertEqual(len(opts["voices"]["gemini"]), 30)

        created = self._run_cli([
            "channel_manager.py",
            "create-channel",
            "--name",
            "CLI Demo",
            "--niche",
            "Coding",
            "--audience",
            "Students",
        ])
        self.assertEqual(created["slug"], "cli-demo")

        channels = self._run_cli(["channel_manager.py", "list-channels"])
        self.assertEqual([c["slug"] for c in channels], ["cli-demo"])

        synced = self._run_cli(["channel_manager.py", "sync-md"])
        self.assertEqual(synced["synced"], str(self.channels_md))

        outside_mp3 = self.root / "cli_local.mp3"
        outside_mp3.write_bytes(b"CLI_MP3")
        run_out = self._run_cli([
            "channel_manager.py",
            "create-run",
            "--channel",
            "cli-demo",
            "--title",
            "CLI Video",
            "--bgm",
            str(outside_mp3),
            "--target-duration-s",
            "120",
        ])
        self.assertEqual(run_out["bgm_path"], str(outside_mp3.resolve()))
        self.assertEqual(run_out["target_duration_s"], 120.0)
        self.assertRegex(run_out["run_id"], run_store.RUN_ID_RE)

        with self.assertRaises(ValueError):
            cm.create_run("cli-demo", "Too Short", target_duration_s=5.0, force=True)


if __name__ == "__main__":
    unittest.main()
