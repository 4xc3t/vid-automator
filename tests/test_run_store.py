#!/usr/bin/env python3
"""Unit tests for run_store (TDD: validation, path safety, atomic writes, locking, redaction, logging, reconciliation)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import run_store  # noqa: E402


class TestIdentifiers(unittest.TestCase):
    def test_validate_slug_accepts_valid_slugs(self) -> None:
        for slug in ("a", "one", "tech-talks-2026", "0", "a" * 64):
            self.assertEqual(run_store.validate_slug(slug), slug)

    def test_validate_slug_rejects_invalid_and_traversal(self) -> None:
        invalid = [
            "",
            ".",
            "..",
            "../other",
            "a/b",
            "a\\b",
            "-leading",
            "UpperCase",
            "has space",
            "under_score",
            "a" * 65,
            None,
            123,
        ]
        for bad in invalid:
            with self.subTest(slug=bad):
                with self.assertRaises(ValueError):
                    run_store.validate_slug(bad)  # type: ignore[arg-type]

    def test_validate_run_id_accepts_legacy_and_collision_safe_ids(self) -> None:
        valid = [
            "20261217_191555_supervised-learning-explained-form-groun",
            "20261218_070000_a1b2_my-video-title",
            "20261218_070000",
        ]
        for rid in valid:
            self.assertEqual(run_store.validate_run_id(rid), rid)

    def test_validate_run_id_rejects_invalid_and_traversal(self) -> None:
        invalid = [
            "",
            ".",
            "..",
            "../20261218_070000_slug",
            "20261218_070000/sub",
            "20261218_07000_short",
            "20261218_070000_Upper",
            "20261218_070000_with space",
            None,
        ]
        for bad in invalid:
            with self.subTest(run_id=bad):
                with self.assertRaises(ValueError):
                    run_store.validate_run_id(bad)  # type: ignore[arg-type]


class TestResolveWithinDirectory(unittest.TestCase):
    def test_resolves_valid_relative_and_nested_targets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "channels"
            base.mkdir()
            resolved = run_store.resolve_within_directory(base, "one", min_depth=1)
            self.assertEqual(resolved, Path(os.path.realpath(base / "one")))

            nested = run_store.resolve_within_directory(
                base, Path("one") / "runs" / "20261218_070000_ab12_test", min_depth=3
            )
            self.assertEqual(
                nested,
                Path(os.path.realpath(base / "one" / "runs" / "20261218_070000_ab12_test")),
            )

    def test_rejects_depth_zero_and_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "channels"
            base.mkdir()
            outside = Path(td) / "outside.txt"
            outside.write_text("secret", encoding="utf-8")

            for bad in (".", "", "one/..", "../outside.txt", "one/../../outside.txt", str(outside)):
                with self.subTest(target=bad):
                    with self.assertRaises(ValueError):
                        run_store.resolve_within_directory(base, bad, min_depth=1)

    def test_rejects_symlink_escape(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "channels"
            base.mkdir()
            outside_dir = Path(td) / "outside"
            outside_dir.mkdir()
            secret = outside_dir / "secret.txt"
            secret.write_text("secret", encoding="utf-8")

            escape_link = base / "escape"
            escape_link.symlink_to(outside_dir)

            with self.assertRaises(ValueError):
                run_store.resolve_within_directory(base, "escape/secret.txt", min_depth=1)

    def test_require_file_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            subdir = base / "dir"
            subdir.mkdir()
            fpath = subdir / "item.txt"
            fpath.write_text("ok", encoding="utf-8")

            self.assertEqual(
                run_store.resolve_within_directory(base, "dir/item.txt", min_depth=2, require_file=True),
                Path(os.path.realpath(fpath)),
            )
            with self.assertRaises(ValueError):
                run_store.resolve_within_directory(base, "dir/missing.txt", min_depth=2, require_file=True)
            with self.assertRaises(ValueError):
                run_store.resolve_within_directory(base, "dir", min_depth=1, require_file=True)


class TestAtomicWritesAndLocks(unittest.TestCase):
    def test_atomic_write_text_and_json_leave_no_tempfiles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target_txt = Path(td) / "nested" / "note.txt"
            run_store.atomic_write_text(target_txt, "hello world\n")
            self.assertEqual(target_txt.read_text(encoding="utf-8"), "hello world\n")

            target_json = Path(td) / "nested" / "data.json"
            run_store.atomic_write_json(target_json, {"a": 1, "b": "two"})
            self.assertEqual(json.loads(target_json.read_text(encoding="utf-8")), {"a": 1, "b": "two"})

            # Overwrite and ensure no leftover temp files exist
            run_store.atomic_write_json(target_json, {"a": 2})
            self.assertEqual(json.loads(target_json.read_text(encoding="utf-8")), {"a": 2})
            names = sorted(p.name for p in target_json.parent.iterdir())
            self.assertEqual(names, ["data.json", "note.txt"])

    def test_atomic_write_failure_preserves_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target_json = Path(td) / "data.json"
            run_store.atomic_write_json(target_json, {"keep": True})

            with self.assertRaises(TypeError):
                run_store.atomic_write_json(target_json, {"bad": object()})

            self.assertEqual(json.loads(target_json.read_text(encoding="utf-8")), {"keep": True})
            self.assertEqual([p.name for p in Path(td).iterdir()], ["data.json"])

    def test_lock_path_blocks_concurrent_holder_and_times_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_f = Path(td) / "sub" / "test.lock"
            entered = threading.Event()
            release = threading.Event()

            def holder() -> None:
                with run_store.lock_path(lock_f, timeout=5.0):
                    entered.set()
                    release.wait(2.0)

            t = threading.Thread(target=holder)
            t.start()
            self.assertTrue(entered.wait(2.0))
            try:
                with self.assertRaises(TimeoutError):
                    with run_store.lock_path(lock_f, timeout=0.05):
                        pass
            finally:
                release.set()
                t.join(timeout=2.0)

            with run_store.lock_path(lock_f, timeout=1.0):
                pass


class TestRunDirAndUpdateRunJson(unittest.TestCase):
    def test_run_dir_for_validates_and_resolves(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            channels = Path(td) / "channels"
            channels.mkdir()
            rdir = run_store.run_dir_for(channels, "my-chan", "20261218_101500_abcd_demo")
            self.assertEqual(
                rdir,
                Path(os.path.realpath(channels / "my-chan" / "runs" / "20261218_101500_abcd_demo")),
            )
            with self.assertRaises(ValueError):
                run_store.run_dir_for(channels, "..", "20261218_101500_abcd_demo")
            with self.assertRaises(ValueError):
                run_store.run_dir_for(channels, "my-chan", "../bad")

    def test_update_run_json_is_atomic_and_thread_safe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "run"
            rdir.mkdir()
            run_store.atomic_write_json(rdir / "run.json", {"run_id": "r1", "status": "phase1_pending", "tags": {}})

            def worker(idx: int) -> None:
                run_store.update_run_json(rdir, {f"k_{idx}": idx})

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            data = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
            for i in range(12):
                self.assertEqual(data[f"k_{i}"], i)
            self.assertIn("updated_at", data)

    def test_update_run_json_raises_if_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                run_store.update_run_json(Path(td), {"status": "ok"})


class TestRedactAndAppendRunLog(unittest.TestCase):
    def test_redact_sensitive_strips_tokens_auth_urls_and_home(self) -> None:
        fake_home = Path("/home/tester")
        with patch("run_store.Path.home", return_value=fake_home):
            samples = [
                ("sk-proj-abc123456789xyz", "sk-proj-abc123456789xyz"),
                ("rk-secret987654", "rk-secret987654"),
                ("ghp_abcdef1234567890", "ghp_abcdef1234567890"),
                ("github_pat_11ABCDEF1234567890", "github_pat_11ABCDEF1234567890"),
                ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.sig123456", "sig123456"),
                ("Authorization: Bearer super_secret_token_999", "super_secret_token_999"),
                ("Bearer anotherSecretToken123", "anotherSecretToken123"),
                ("https://alice:hunter2@api.example.com/v1/tts?api_key=mykey&mode=fast", "hunter2"),
                ("https://alice:hunter2@api.example.com/v1/tts?api_key=mykey&mode=fast", "mykey"),
                ("/home/tester/Work/vidmaker/out.mp4", "/home/tester"),
            ]
            for raw, secret in samples:
                with self.subTest(raw=raw):
                    out = run_store.redact_sensitive(raw)
                    self.assertNotIn(secret, out)

            home_out = run_store.redact_sensitive("Saved to /home/tester/Work/out.mp4 and /home/tester2/keep")
            self.assertIn("~/Work/out.mp4", home_out)
            self.assertIn("/home/tester2/keep", home_out)

            url_out = run_store.redact_sensitive("POST https://u:p@api.test/gen?token=sec&voice=kore failed")
            self.assertIn("https://api.test/gen?", url_out)
            self.assertNotIn("p@", url_out)
            self.assertNotIn("sec", url_out)
            self.assertIn("token=", url_out)
            self.assertIn("[REDACTED]", url_out)

    def test_append_run_log_writes_sanitized_log_and_events_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "20261218_100000_abcd_demo"
            rdir.mkdir()
            fake_home = Path("/home/tester")
            with patch("run_store.Path.home", return_value=fake_home):
                run_store.append_run_log(
                    rdir,
                    "Calling https://u:pw@api.example.com/v1?key=sk-1234567890 from /home/tester/app",
                    level="warning",
                    event="http_call",
                    extra={
                        "stage": "phase1",
                        "api_key": "raw-secret-value",
                        "notes": "Bearer topsecret123",
                    },
                )

            run_log = (rdir / "run.log").read_text(encoding="utf-8")
            self.assertRegex(run_log, r"^\[\d{2}:\d{2}:\d{2}\]")
            self.assertNotIn("sk-1234567890", run_log)
            self.assertNotIn("pw@", run_log)
            self.assertNotIn("/home/tester", run_log)
            self.assertIn("~/app", run_log)

            lines = (rdir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            evt = json.loads(lines[0])
            self.assertEqual(evt["level"], "warning")
            self.assertEqual(evt["event"], "http_call")
            self.assertEqual(evt["run_id"], "20261218_100000_abcd_demo")
            self.assertIn("ts", evt)
            self.assertEqual(evt["stage"], "phase1")
            self.assertEqual(evt["api_key"], "[REDACTED]")
            self.assertNotIn("topsecret123", evt["notes"])
            self.assertNotIn("sk-1234567890", evt["msg"])

    def test_append_run_log_is_thread_safe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "20261218_100000_abcd_conc"
            rdir.mkdir()

            def writer(idx: int) -> None:
                for j in range(5):
                    run_store.append_run_log(rdir, f"worker {idx} step {j}", extra={"idx": idx, "step": j})

            threads = [threading.Thread(target=writer, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            log_lines = (rdir / "run.log").read_text(encoding="utf-8").splitlines()
            evt_lines = (rdir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(log_lines), 30)
            self.assertEqual(len(evt_lines), 30)
            for line in evt_lines:
                parsed = json.loads(line)
                self.assertIn("ts", parsed)
                self.assertIn("msg", parsed)


class TestReconcileOrphanedRuns(unittest.TestCase):
    def test_reconciles_unlocked_running_runs_and_skips_locked_or_nonrunning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            channels = Path(td) / "channels"
            orphan_dir = channels / "chan-a" / "runs" / "20261218_010000_aaaa_orphan"
            active_dir = channels / "chan-a" / "runs" / "20261218_020000_bbbb_active"
            done_dir = channels / "chan-a" / "runs" / "20261218_030000_cccc_done"
            for d in (orphan_dir, active_dir, done_dir):
                d.mkdir(parents=True)

            run_store.atomic_write_json(
                orphan_dir / "run.json",
                {"run_id": orphan_dir.name, "status": "running:render", "active_job": "render", "last_error": None},
            )
            run_store.atomic_write_json(
                active_dir / "run.json",
                {"run_id": active_dir.name, "status": "running:beats", "active_job": "beats", "last_error": None},
            )
            run_store.atomic_write_json(
                done_dir / "run.json",
                {"run_id": done_dir.name, "status": "completed", "active_job": None, "last_error": None},
            )

            # Hold lock for active_dir in another thread to simulate active process/job
            held = threading.Event()
            release = threading.Event()

            def hold_active() -> None:
                with run_store.lock_path(run_store.job_lock_path(active_dir), timeout=5.0):
                    held.set()
                    release.wait(2.0)

            t = threading.Thread(target=hold_active)
            t.start()
            self.assertTrue(held.wait(2.0))
            try:
                reconciled = run_store.reconcile_orphaned_runs(channels)
            finally:
                release.set()
                t.join(timeout=2.0)

            self.assertEqual(len(reconciled), 1)
            self.assertEqual(reconciled[0]["run_id"], orphan_dir.name)

            orphan_meta = json.loads((orphan_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(orphan_meta["status"], "error:render")
            self.assertIsNone(orphan_meta["active_job"])
            self.assertEqual(orphan_meta["last_error"], "interrupted by server restart")

            active_meta = json.loads((active_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(active_meta["status"], "running:beats")
            self.assertEqual(active_meta["active_job"], "beats")

            done_meta = json.loads((done_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(done_meta["status"], "completed")

    def test_reconcile_skips_when_run_lock_is_held(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            channels = Path(td) / "channels"
            busy_dir = channels / "chan-a" / "runs" / "20261218_050000_eeee_busy"
            busy_dir.mkdir(parents=True)
            run_store.atomic_write_json(
                busy_dir / "run.json",
                {"run_id": busy_dir.name, "status": "running:prepare", "active_job": "prepare"},
            )
            held = threading.Event()
            release = threading.Event()

            def hold_run_lock() -> None:
                with run_store.lock_path(run_store.run_lock_path(busy_dir), timeout=5.0):
                    held.set()
                    release.wait(2.0)

            t = threading.Thread(target=hold_run_lock)
            t.start()
            self.assertTrue(held.wait(2.0))
            try:
                self.assertEqual(run_store.reconcile_orphaned_runs(channels), [])
            finally:
                release.set()
                t.join(timeout=2.0)

            meta = json.loads((busy_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "running:prepare")

    def test_reconcile_handles_missing_dir_and_corrupt_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            channels = Path(td) / "missing_channels"
            self.assertEqual(run_store.reconcile_orphaned_runs(channels), [])

            channels.mkdir()
            bad_run = channels / "chan-a" / "runs" / "20261218_040000_dddd_bad"
            bad_run.mkdir(parents=True)
            (bad_run / "run.json").write_text("{corrupt json", encoding="utf-8")
            self.assertEqual(run_store.reconcile_orphaned_runs(channels), [])


if __name__ == "__main__":
    unittest.main()
