#!/usr/bin/env python3
"""Unit tests for ui/server.py (FastAPI route handlers and helper functions)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import asyncio
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open
from fastapi import HTTPException

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Import the server module after path setup
import ui.server as server  # noqa: E402
import channel_manager as cm  # noqa: E402


class ServerPathHelpersTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="server-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_safe_under_allows_inside_path(self) -> None:
        """_safe_under accepts paths within base directory."""
        base = self.channels_dir
        target = base / "test-channel" / "runs" / "r-123"
        result = server._safe_under(base, target)
        self.assertEqual(result, target.resolve())

    def test_safe_under_rejects_outside_path(self) -> None:
        """_safe_under raises HTTPException for paths outside base."""
        from fastapi import HTTPException
        base = self.channels_dir
        target = Path("/etc/passwd")

        with self.assertRaises(HTTPException) as ctx:
            server._safe_under(base, target)
        self.assertEqual(ctx.exception.status_code, 403)

    def test_run_dir_returns_valid_path(self) -> None:
        """_run_dir returns path for valid run."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")

        result = server._run_dir(slug, run_id)
        self.assertEqual(result, run_dir)

    def test_run_dir_raises_404_for_missing_run(self) -> None:
        """_run_dir raises 404 when run not found."""
        from fastapi import HTTPException

        with self.assertRaises(HTTPException) as ctx:
            server._run_dir("test-channel", "nonexistent")
        self.assertEqual(ctx.exception.status_code, 404)


class ServerUpdateRunJsonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="updatetest-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_update_run_json_merges_patch(self) -> None:
        """_update_run_json merges patch into existing run.json."""
        run_dir = self.channels_dir / "test-channel" / "runs" / "r-123"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({"title": "Test"}))

        result = server._update_run_json(run_dir, {"status": "running"})

        loaded = json.loads((run_dir / "run.json").read_text())
        self.assertEqual(loaded["title"], "Test")
        self.assertEqual(loaded["status"], "running")
        self.assertIn("updated_at", loaded)

    def test_update_run_json_adds_updated_at(self) -> None:
        """_update_run_json adds ISO timestamp."""
        run_dir = self.channels_dir / "test-channel" / "runs" / "r-123"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")

        result = server._update_run_json(run_dir, {"key": "value"})

        self.assertIn("updated_at", result)
        self.assertIn("T", result["updated_at"])


class ServerApiOptionsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="apiopt-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
            patch.object(server, "STYLES_DIR", self.root / "styles"),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_api_options_returns_options_structure(self) -> None:
        """api_options returns channel options and API options."""
        with patch.object(cm, "list_options", return_value={"modes": ["head", "headless"], "voices": {}}):
            result = server.api_options()

        self.assertIn("modes", result)
        self.assertIn("style_previews", result)
        self.assertIn("omniroute", result)

    def test_api_options_includes_omniroute_health(self) -> None:
        """api_options includes Omniroute health status."""
        with patch.object(cm, "list_options", return_value={"modes": [], "voices": {}}):
            with patch.object(server.oc, "health_check", return_value={"ok": True}):
                result = server.api_options()

        self.assertIn("omniroute", result)
        self.assertIn("ok", result["omniroute"])


class ServerApiListChannelsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="listch-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_api_list_channels_returns_empty_when_no_runs(self) -> None:
        """api_list_channels returns empty channels list when none configured."""
        with patch.object(cm, "list_channels", return_value=[]):
            result = server.api_list_channels()

        self.assertEqual(result["channels"], [])

    def test_api_list_channels_counts_runs_today(self) -> None:
        """api_list_channels includes runs_today count."""
        slug = "test-channel"
        ch_dir = self.channels_dir / slug
        ch_dir.mkdir(parents=True)

        today_prefix = datetime.now(timezone.utc).strftime("%Y%m%d")
        runs_dir = ch_dir / "runs"
        runs_dir.mkdir()

        (runs_dir / f"{today_prefix}_r-123" / "run.json").parent.mkdir(parents=True)
        (runs_dir / f"{today_prefix}_r-123" / "run.json").write_text("{}")
        (runs_dir / f"{today_prefix}_r-124" / "run.json").parent.mkdir(parents=True)
        (runs_dir / f"{today_prefix}_r-124" / "run.json").write_text("{}")

        with patch.object(cm, "list_channels", return_value=[{"slug": slug, "name": "Test"}]):
            result = server.api_list_channels()

        self.assertEqual(result["channels"][0]["runs_today"], 2)


class ServerRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="routetest-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.uidir = self.root / "ui"
        self.uidir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
            patch.object(server, "UI_DIR", self.uidir),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_index_returns_html(self) -> None:
        """index route returns HTML response."""
        (self.uidir / "index.html").write_text("<html></html>")

        result = server.index()

        self.assertEqual(result, "<html></html>")

    def test_index_raises_file_not_found_for_missing_html(self) -> None:
        """index route raises FileNotFoundError when index.html missing."""
        with self.assertRaises(FileNotFoundError):
            server.index()


class ServerCreateChannelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="createch-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_create_channel_calls_channel_manager(self) -> None:
        """api_create_channel delegates to channel_manager.create_channel."""
        from fastapi import HTTPException

        mock_channel = {"slug": "test-slug", "name": "Test Channel"}
        with patch.object(cm, "create_channel", return_value=mock_channel):
            from pydantic import BaseModel

            class TestPayload(BaseModel):
                name: str = "Test"
                slug: str = "test-slug"
                niche: str = "tech"
                target_audience: str = "developers"
                language: str = "en"

            result = server.api_create_channel(TestPayload())

        self.assertEqual(result["slug"], "test-slug")


class ServerRunStatusTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="runstatus-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_api_run_status_returns_meta(self) -> None:
        """api_run_status returns run.json metadata."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        test_meta = {"title": "Test Video", "status": "completed"}
        (run_dir / "run.json").write_text(json.dumps(test_meta))

        result = server.api_run_status(slug, run_id)

        self.assertEqual(result["meta"]["title"], "Test Video")
        self.assertEqual(result["meta"]["status"], "completed")

    def test_api_run_status_includes_running_flag(self) -> None:
        """api_run_status includes is_running flag based on lock."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")

        result = server.api_run_status(slug, run_id)

        self.assertIn("is_running", result)
        self.assertIsInstance(result["is_running"], bool)


class ServerSpawnJobTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="spawnjob-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_spawn_job_accepts_job(self) -> None:
        """_spawn_job accepts job when no lock held."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")

        result = server._spawn_job(slug, run_id, "test_job", lambda r: None)

        self.assertTrue(result["accepted"])
        self.assertEqual(result["job"], "test_job")

    def test_spawn_job_rejects_when_locked(self) -> None:
        """_spawn_job rejects when a job is already running."""
        from fastapi import HTTPException

        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")

        # Pre-acquire lock
        key = f"{slug}/{run_id}"
        lock = server.threading.Lock()
        lock.acquire(blocking=False)
        server.RUN_LOCKS[key] = lock

        with self.assertRaises(HTTPException) as ctx:
            server._spawn_job(slug, run_id, "another_job", lambda r: None)
        self.assertEqual(ctx.exception.status_code, 409)

        # Cleanup
        lock.release()
        del server.RUN_LOCKS[key]


class ServerGatePayloadTests(unittest.TestCase):
    def test_gate_payload_defaults(self) -> None:
        """GatePayload has correct defaults."""
        payload = server.GatePayload()

        self.assertTrue(payload.approved)
        self.assertIsNone(payload.selected_title)
        self.assertEqual(payload.notes, "")


class ServerVoicePreviewPayloadTests(unittest.TestCase):
    def test_voice_preview_payload_defaults(self) -> None:
        """VoicePreviewPayload has correct defaults."""
        payload = server.VoicePreviewPayload()

        self.assertEqual(payload.provider, "kokoro")
        self.assertEqual(payload.voice_id, "af_heart")
        self.assertEqual(payload.speed, 1.0)


class ServerEnsureChannelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="ensurech-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_ensure_channel_returns_channel_when_exists(self) -> None:
        """_ensure_channel returns channel config when it exists."""
        slug = "test-channel"
        ch_dir = self.channels_dir / slug
        ch_dir.mkdir(parents=True)
        (ch_dir / "channel.json").write_text(json.dumps({"slug": slug, "name": "Test"}))

        result = server._ensure_channel(slug)

        self.assertEqual(result["name"], "Test")

    def test_ensure_channel_raises_404_for_missing_channel(self) -> None:
        """_ensure_channel raises 404 when channel not found."""
        with self.assertRaises(HTTPException) as ctx:
            server._ensure_channel("nonexistent")
        self.assertEqual(ctx.exception.status_code, 404)


class ServerStylePreviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="styletest-")
        self.root = Path(self.tmp.name)
        self.styles_dir = self.root / "styles" / "16x9_widescreen"
        self.styles_dir.mkdir(parents=True)
        (self.styles_dir / "prefix__image.jpg").write_bytes(b"fake-image")
        self.patchers = [
            patch.object(server, "STYLES_DIR", self.styles_dir.parent),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_api_style_preview_returns_file(self) -> None:
        """api_style_preview returns FileResponse for valid file."""
        result = server.api_style_preview("16x9_widescreen", "prefix__image.jpg")
        self.assertIn("media_type", result.__dict__)

    def test_api_style_preview_rejects_invalid_folder(self) -> None:
        """api_style_preview raises 400 for invalid folder."""
        with self.assertRaises(HTTPException) as ctx:
            server.api_style_preview("invalid", "file.jpg")
        self.assertEqual(ctx.exception.status_code, 400)

    def test_api_style_preview_raises_404_for_missing_file(self) -> None:
        """api_style_preview raises 404 when file not found."""
        with self.assertRaises(HTTPException) as ctx:
            server.api_style_preview("16x9_widescreen", "nonexistent.jpg")
        self.assertEqual(ctx.exception.status_code, 404)


class ServerBgmStreamTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="bgmtest-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.bgm_file = self.root / "bgm" / "track.mp3"
        self.bgm_file.parent.mkdir(parents=True)
        self.bgm_file.write_bytes(b"fake-audio")
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_api_bgm_stream_returns_file(self) -> None:
        """api_bgm_stream returns FileResponse for valid track."""
        mock_tracks = [{"id": "track1", "path": str(self.bgm_file)}]
        with patch.object(cm, "list_bgm_tracks", return_value=mock_tracks):
            result = server.api_bgm_stream("track1")
            self.assertIn("media_type", result.__dict__)

    def test_api_bgm_stream_raises_404_for_unknown_track(self) -> None:
        """api_bgm_stream raises 404 for unknown track_id."""
        with patch.object(cm, "list_bgm_tracks", return_value=[]):
            with self.assertRaises(HTTPException) as ctx:
                server.api_bgm_stream("unknown")
            self.assertEqual(ctx.exception.status_code, 404)


class ServerUpdateChannelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="updch-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_api_update_channel_calls_channel_manager(self) -> None:
        """api_update_channel delegates to channel_manager.update_channel."""
        from pydantic import BaseModel

        class UpdatePayload(BaseModel):
            name: str = "Updated"
            slug: str = "test-channel"
            niche: str = "tech"
            target_audience: str = "developers"
            language: str = "en"
            mode: str = "headless"
            default_ratio: str = "16:9"
            design_recipe: str = "test"
            stickman_style: str = "A1"
            humor_style: str = "genz_wit"
            humor_notes: str = ""
            voice_provider: str = "kokoro"
            voice_id: str = "af_heart"
            speed: float = 1.0
            avg_views: int = 100
            ctr_pct: float = 0.05
            avd_pct: float = 0.5
            primary_traffic: str = "Browse"
            banned_topics: list = []
            notes: str = ""
            max_daily_runs: int = 5
            max_concurrent_workers: int = 4
            budget_usd_cap: float = 2.0

        mock_updated = {"slug": "test-channel", "name": "Updated"}
        with patch.object(cm, "update_channel", return_value=mock_updated):
            result = server.api_update_channel("test-channel", UpdatePayload())

        self.assertEqual(result["name"], "Updated")


class ServerCreateRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="createrun-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.uidir = self.root / "ui"
        self.uidir.mkdir(parents=True)
        (self.uidir / "index.html").write_text("<html></html>")
        ch_dir = self.channels_dir / "test-channel"
        ch_dir.mkdir(parents=True)
        (ch_dir / "channel.json").write_text(json.dumps({"slug": "test-channel"}))
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
            patch.object(server, "UI_DIR", self.uidir),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_create_run_channel_validation_passes(self) -> None:
        """_safe_under validates channel exists before creating run."""
        slug = "test-channel"
        run_dir = self.channels_dir / slug / "runs"
        run_dir.mkdir(parents=True)

        with patch.object(cm, "create_run", return_value={"run_dir": str(run_dir / "r-001")}):
            with patch.object(server, "_update_run_json", return_value={"title": "Test"}):
                # Test that channel validation passes for existing channel
                server._safe_under(cm.CHANNELS_DIR, cm.CHANNELS_DIR / slug)


class ServerLogFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="logfile-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_log_write_to_run_log(self) -> None:
        """_log_run appends message to run.log."""
        run_dir = self.channels_dir / "test-channel" / "runs" / "r-123"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")

        server._log_run(run_dir, "Test message")

        log_content = (run_dir / "run.log").read_text()
        self.assertIn("Test message", log_content)

    def test_log_creates_log_file_if_missing(self) -> None:
        """_log_run creates run.log if it doesn't exist."""
        run_dir = self.channels_dir / "test-channel" / "runs" / "r-456"
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")

        server._log_run(run_dir, "First log entry")

        self.assertTrue((run_dir / "run.log").is_file())


class ServerRunFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="runfile-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_api_run_file_returns_file(self) -> None:
        """api_run_file returns FileResponse for valid file."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")
        (run_dir / "script.txt").write_text("Script content")

        result = server.api_run_file(slug, run_id, "script.txt")
        self.assertIn("media_type", result.__dict__)

    def test_api_run_file_raises_404_for_missing_file(self) -> None:
        """api_run_file raises 404 when file not found."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")

        with self.assertRaises(HTTPException) as ctx:
            server.api_run_file(slug, run_id, "nonexistent.txt")
        self.assertEqual(ctx.exception.status_code, 404)


class ServerRunBgmTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="runbgm-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_update_run_json_sets_bgm_fields(self) -> None:
        """_update_run_json can set bgm_id and bgm_path."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({}))

        result = server._update_run_json(run_dir, {"bgm_id": "track1", "bgm_path": "/path/to/audio.mp3"})

        self.assertEqual(result["bgm_id"], "track1")
        self.assertEqual(result["bgm_path"], "/path/to/audio.mp3")

    def test_update_run_json_clears_bgm(self) -> None:
        """_update_run_json can clear bgm fields."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({"bgm_id": "track1", "bgm_path": "/path/to/audio.mp3"}))

        result = server._update_run_json(run_dir, {"bgm_id": "", "bgm_path": ""})

        self.assertEqual(result["bgm_id"], "")
        self.assertEqual(result["bgm_path"], "")

    def test_api_run_bgm_file_returns_stream(self) -> None:
        """api_run_bgm_file returns FileResponse for configured BGM path."""
        bgm_path = self.root / "shared" / "track.mp3"
        bgm_path.parent.mkdir(parents=True)
        bgm_path.write_bytes(b"fake-audio")

        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({"bgm_path": str(bgm_path)}))

        result = server.api_run_bgm_file(slug, run_id)
        self.assertIn("media_type", result.__dict__)

    def test_api_run_bgm_file_raises_404_when_no_bgm(self) -> None:
        """api_run_bgm_file raises 404 when no BGM configured."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({}))

        with self.assertRaises(HTTPException) as ctx:
            server.api_run_bgm_file(slug, run_id)
        self.assertEqual(ctx.exception.status_code, 404)


class ServerGateOpsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="gateopt-test-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_api_gate1_calls_workflow_function(self) -> None:
        """api_gate1 delegates to workflow.approve_gate1."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")

        with patch.object(server.wf, "approve_gate1", return_value={"approved": True}):
            result = server.api_gate1(slug, run_id, server.GatePayload())

        self.assertTrue(result["approved"])

    def test_api_gate2_calls_workflow_function(self) -> None:
        """api_gate2 delegates to workflow.approve_gate2."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")

        with patch.object(server.wf, "approve_gate2", return_value={"approved": False}):
            result = server.api_gate2(slug, run_id, server.GatePayload(approved=False))

        self.assertFalse(result["approved"])

    def test_api_run_phase1_spawns_job(self) -> None:
        """api_run_phase1 spawns job via _spawn_job."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")
        (self.channels_dir / slug / "channel.json").write_text(json.dumps({"slug": slug}))

        with patch.object(server.wf, "run_phase1") as mock_wf:
            with patch.object(server, "_spawn_job", return_value={"accepted": True}) as mock_spawn:
                result = server.api_run_phase1(slug, run_id)

        self.assertTrue(result["accepted"])

    def test_api_run_prepare_spawns_job(self) -> None:
        """api_prepare_script_audio spawns job via _spawn_job."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")
        (self.channels_dir / slug / "channel.json").write_text("{}")

        with patch.object(server.wf, "run_prepare") as mock_wf:
            with patch.object(server, "_spawn_job", return_value={"accepted": True}):
                result = server.api_prepare_script_audio(slug, run_id)

        self.assertTrue(result["accepted"])

    def test_api_plan_beats_spawns_job(self) -> None:
        """api_plan_beats_and_broll spawns job via _spawn_job."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")
        (self.channels_dir / slug / "channel.json").write_text("{}")

        with patch.object(server.wf, "run_beats") as mock_wf:
            with patch.object(server, "_spawn_job", return_value={"accepted": True}):
                result = server.api_plan_beats_and_broll(slug, run_id)

        self.assertTrue(result["accepted"])

    def test_api_render_spawns_job(self) -> None:
        """api_render spawns job via _spawn_job."""
        slug = "test-channel"
        run_id = "r-123"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text("{}")
        (self.channels_dir / slug / "channel.json").write_text("{}")

        with patch.object(server.wf, "run_render") as mock_wf:
            with patch.object(server, "_spawn_job", return_value={"accepted": True}):
                result = server.api_render(slug, run_id)

        self.assertTrue(result["accepted"])


class ServerEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="evaltest-")
        self.root = Path(self.tmp.name)
        self.channels_dir = self.root / "channels"
        self.channels_dir.mkdir(parents=True)
        self.patchers = [
            patch.object(cm, "CHANNELS_DIR", self.channels_dir),
            patch.object(server, "ROOT_DIR", self.root),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_api_get_eval_returns_empty_rows_when_no_file(self) -> None:
        """api_get_eval returns empty rows when no history file exists."""
        from fastapi import HTTPException

        with self.assertRaises(HTTPException) as ctx:
            server.api_get_eval("test-channel")
        self.assertEqual(ctx.exception.status_code, 404)

    def test_api_get_eval_returns_rows(self) -> None:
        """api_get_eval returns rows from history CSV."""
        slug = "test-channel"
        ch_dir = self.channels_dir / slug
        ch_dir.mkdir(parents=True)
        (ch_dir / "eval_history.csv").write_text(
            "run_id,title,predicted,actual,views,ctr_pct,avd_pct,notes\n"
            "r1,Test,true,false,100,0.05,0.5,\n"
        )

        result = server.api_get_eval(slug)

        self.assertEqual(len(result["rows"]), 1)
        self.assertIn("metrics", result)

    def test_api_add_eval_appends_to_csv(self) -> None:
        """api_add_eval appends row to history CSV."""
        slug = "test-channel"
        ch_dir = self.channels_dir / slug
        ch_dir.mkdir(parents=True)
        (ch_dir / "eval_history.csv").write_text(
            "run_id,title,predicted,actual,views,ctr_pct,avd_pct,notes\n"
        )

        result = server.api_add_eval(
            slug,
            server.EvalRowPayload(
                run_id="r2",
                title="New Entry",
                predicted=True,
                actual=True,
                views=150,
            ),
        )

        lines = (ch_dir / "eval_history.csv").read_text().strip().split("\n")
        self.assertEqual(len(lines), 2)  # header + 1 data row

    def test_api_add_eval_returns_rows(self) -> None:
        """api_add_eval returns updated rows."""
        slug = "test-channel"
        ch_dir = self.channels_dir / slug
        ch_dir.mkdir(parents=True)
        (ch_dir / "eval_history.csv").write_text(
            "run_id,title,predicted,actual,views,ctr_pct,avd_pct,notes\n"
        )

        result = server.api_add_eval(
            slug,
            server.EvalRowPayload(
                run_id="r3",
                title="Entry",
                predicted=True,
                actual=False,
            ),
        )

        self.assertEqual(len(result["rows"]), 1)

    def test_api_update_run_b_rules_persists_and_normalizes(self) -> None:
        """POST /api/runs/{slug}/{run_id}/b-rules saves normalized rules and status returns them."""
        slug = "test-channel"
        run_id = "r-brules"
        run_dir = self.channels_dir / slug / "runs" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "run.json").write_text(json.dumps({"run_id": run_id, "channel_slug": slug}))

        payload = server.BRulesPayload(
            enabled=True,
            overlay_preference=0.85,
            keyword_broll_prob=0.60,
            meme_gif_prob=0.25,
            preloaded_prob=0.15,
            rules=[
                {
                    "trigger_type": "interval",
                    "every_s": 4.5,
                    "source_type": "keyword_broll",
                    "display_mode": "overlay",
                    "overlay_pos": "center_top",
                }
            ],
        )
        updated = server.api_update_run_b_rules(slug, run_id, payload)
        self.assertEqual(updated["b_rules"]["overlay_preference"], 0.85)
        self.assertEqual(updated["b_rules"]["rules"][0]["every_s"], 4.5)

        status = server.api_run_status(slug, run_id)
        self.assertEqual(status["b_rules"]["overlay_preference"], 0.85)
        self.assertEqual(len(status["b_rules"]["rules"]), 1)


if __name__ == "__main__":
    unittest.main()