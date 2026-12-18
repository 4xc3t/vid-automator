#!/usr/bin/env python3
"""Unit tests for export_finals (naming, metadata fallback, manifest idempotency, adoption)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import export_finals as ef  # noqa: E402


def _make_run(root: Path, slug: str, run_id: str, title: str, *, script: str = "Hello world. More text.") -> Path:
    run_dir = root / slug / "runs" / run_id
    (run_dir / "out").mkdir(parents=True, exist_ok=True)
    (root / slug / "channel.json").write_text(
        json.dumps({"name": slug, "niche": "Tech talks", "target_audience": "students", "language": "en"}),
        encoding="utf-8",
    )
    (run_dir / "run.json").write_text(json.dumps({"title": title, "ratio": "9:16"}), encoding="utf-8")
    (run_dir / "script.txt").write_text(script, encoding="utf-8")
    (run_dir / "out" / "final.mp4").write_bytes(b"fake-mp4-" + run_id.encode())
    return run_dir


class TestNaming(unittest.TestCase):
    def test_slug_safe_replaces_path_separators_and_controls(self) -> None:
        self.assertEqual(ef.slug_safe("A/B\\C\x00D  \n E"), "A-B-C D E")
        self.assertEqual(ef.slug_safe("  .hidden- "), "hidden")

    def test_fit_filename_joins_all_parts_without_labels(self) -> None:
        name = ef.fit_filename("My Title", "Short description.", ["#AI", "#Shorts"])
        self.assertEqual(name, "My Title Short description. #AI #Shorts.mp4")

    def test_fit_filename_stays_within_byte_budget(self) -> None:
        long_desc = " ".join(["word"] * 120)
        name = ef.fit_filename("T" * 60, long_desc, ["#Shorts", "#Tag"])
        self.assertLessEqual(len(name.encode("utf-8")), ef.MAX_NAME_BYTES)
        self.assertTrue(name.endswith("#Shorts #Tag.mp4"))
        self.assertTrue(name.startswith("T" * 60))


class TestFallbackMetadata(unittest.TestCase):
    def test_uses_phase1_description_when_present(self) -> None:
        ctx = {"title": "Alpha Beta", "script": "", "phase1_description": "Real phase one line.", "slug": "one", "niche": "Tech talks"}
        meta = ef.fallback_metadata(ctx)
        self.assertEqual(meta["description"], "Real phase one line.")
        self.assertIn("#Shorts", meta["hashtags"])

    def test_derives_from_script_first_sentence(self) -> None:
        ctx = {"title": "Why Genius", "script": "First sentence here. Second one.", "phase1_description": "", "slug": "one", "niche": ""}
        meta = ef.fallback_metadata(ctx)
        self.assertEqual(meta["description"], "First sentence here.")

    def test_clean_metadata_enforces_rules(self) -> None:
        ctx = {"title": "x", "slug": "one", "niche": ""}
        self.assertIsNone(ef._clean_metadata({"description": "short", "hashtags": ["#A"]}, ctx))
        cleaned = ef._clean_metadata(
            {"description": "A valid one-line description for the video.", "hashtags": ["#ai", "ai", "#Shorts"]}, ctx
        )
        self.assertEqual(cleaned["hashtags"], ["#ai", "#Shorts"])
        no_shorts = ef._clean_metadata(
            {"description": "Another valid one-line description here.", "hashtags": ["#One", "#Two"]}, ctx
        )
        self.assertIn("#Shorts", no_shorts["hashtags"])


class TestExportFlow(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.channels = self.root / "channels"
        self.out = self.root / "out"
        _make_run(self.channels, "one", "run_a", "Alpha Title")
        _make_run(self.channels, "slop", "run_b", "Beta Title")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_exports_with_fallback_and_is_idempotent(self) -> None:
        res = ef.export_ready_runs(self.channels, self.out, use_llm=False)
        self.assertEqual(len(res), 2)
        self.assertEqual(len(list(self.out.glob("*.mp4"))), 2)
        manifest = json.loads((self.out / ef.MANIFEST_NAME).read_text())
        self.assertEqual(set(manifest["entries"]), {"one/run_a", "slop/run_b"})

        again = ef.export_ready_runs(self.channels, self.out, use_llm=False)
        self.assertEqual(len(again), 2)
        self.assertEqual(sum(r["_spent_tokens"] for r in again), 0)
        self.assertEqual(len(list(self.out.glob("*.mp4"))), 2)

    def test_llm_metadata_used_and_tokens_counted(self) -> None:
        fake = {"description": "Model written line.", "hashtags": ["#AI", "#Shorts"], "model": "fake/model", "tokens": 42}
        with patch.object(ef, "llm_metadata", return_value=fake):
            res = ef.export_ready_runs(self.channels, self.out, channel_slug="one", use_llm=True)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["_spent_tokens"], 42)
        self.assertIn("#AI #Shorts.mp4", Path(res[0]["target"]).name)

    def test_llm_failure_degrades_to_fallback(self) -> None:
        with patch.object(ef, "llm_metadata", side_effect=RuntimeError("offline")):
            res = ef.export_ready_runs(self.channels, self.out, channel_slug="one", use_llm=True)
        self.assertEqual(res[0]["model"], "fallback")
        self.assertTrue(Path(res[0]["target"]).is_file())

    def test_dry_run_copies_nothing_and_writes_no_manifest(self) -> None:
        res = ef.export_ready_runs(self.channels, self.out, use_llm=False, dry_run=True)
        self.assertEqual(len(res), 2)
        self.assertFalse(self.out.exists() and any(self.out.glob("*.mp4")))
        self.assertFalse((self.out / ef.MANIFEST_NAME).exists())

    def test_adopts_preexisting_copy_without_copying_or_llm(self) -> None:
        self.out.mkdir(parents=True)
        existing = self.out / "Alpha Title preexisting name.mp4"
        existing.write_bytes((self.channels / "one/runs/run_a/out/final.mp4").read_bytes())
        with patch.object(ef, "llm_metadata", side_effect=AssertionError("must not call LLM")):
            res = ef.export_ready_runs(self.channels, self.out, channel_slug="one", use_llm=True)
        self.assertEqual(Path(res[0]["target"]), existing.resolve())
        self.assertEqual(res[0]["model"], "adopted")
        self.assertEqual(len(list(self.out.glob("*.mp4"))), 1)

    def test_render_changed_reexports(self) -> None:
        ef.export_ready_runs(self.channels, self.out, channel_slug="one", use_llm=False)
        final = self.channels / "one/runs/run_a/out/final.mp4"
        final.write_bytes(b"new-render-bytes")
        res = ef.export_ready_runs(self.channels, self.out, channel_slug="one", use_llm=False)
        self.assertEqual(len(res), 1)
        self.assertEqual(Path(res[0]["target"]).read_bytes(), b"new-render-bytes")


if __name__ == "__main__":
    unittest.main()
