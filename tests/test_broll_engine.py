#!/usr/bin/env python3
"""Offline unit tests for broll_engine.py (SSRF, media validation, local priority, cache, dedup, attribution)."""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import broll_engine  # noqa: E402


class _FakeHTTPResponse:
    """Minimal file-like HTTP response compatible with urllib context manager."""

    def __init__(
        self,
        body: bytes = b"",
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = headers or {}
        self.closed = False

    def read(self, amt: int = -1) -> bytes:
        return self._buf.read(amt)

    def getcode(self) -> int:
        return self.status

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False


def _make_png_bytes(width: int = 640, height: int = 480, color: tuple[int, int, int] = (40, 120, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _public_getaddrinfo(host, port, *args, **kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", int(port or 443)))]


class BrollEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="broll-test-")
        self.root = Path(self.tmp.name)
        self.global_broll = self.root / "global_broll"
        self.global_broll.mkdir(parents=True)
        self.channel_broll = self.root / "channel_broll"
        self.channel_broll.mkdir(parents=True)
        self.search_cache = self.root / "search_cache"
        self.raw_cache = self.root / "raw_cache"
        self.out_broll = self.root / "run" / "broll"
        self.sources_md = self.root / "run" / "MEDIA_SOURCES.md"

        self.patches = [
            patch.object(broll_engine, "LOCAL_BROLL_DIR", self.global_broll),
            patch.object(broll_engine, "SEARCH_CACHE_DIR", self.search_cache),
            patch.object(broll_engine, "_IMGFLIP_CACHE", None),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    # ------------------------------------------------------------------
    # 1. SSRF URL & Download Validation
    # ------------------------------------------------------------------
    def test_validate_public_https_url_rejects_schemes_and_private_ips(self) -> None:
        bad_urls = [
            "http://example.com/clip.mp4",
            "file:///etc/passwd",
            "ftp://example.com/a.mp4",
            "https://user:pass@example.com/a.mp4",
            "",
        ]
        for u in bad_urls:
            with self.subTest(url=u):
                with self.assertRaises(ValueError):
                    broll_engine._validate_public_https_url(u)

        private_ips = [
            "127.0.0.1",
            "10.0.0.5",
            "172.16.1.1",
            "192.168.1.10",
            "169.254.169.254",
            "0.0.0.0",
            "224.0.0.1",
            "::1",
            "fe80::1",
            "fc00::1",
        ]
        for ip in private_ips:
            with self.subTest(ip=ip):
                with patch(
                    "socket.getaddrinfo",
                    return_value=[(socket.AF_UNSPEC, socket.SOCK_STREAM, 6, "", (ip, 443))],
                ):
                    with self.assertRaises(ValueError):
                        broll_engine._validate_public_https_url("https://internal.example.com/clip.mp4")

        # Dual-stack mix: public IPv4 + loopback IPv6 must still reject
        with patch(
            "socket.getaddrinfo",
            return_value=[
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 443)),
            ],
        ):
            with self.assertRaises(ValueError):
                broll_engine._validate_public_https_url("https://dual.example.com/clip.mp4")

        with patch("socket.getaddrinfo", side_effect=_public_getaddrinfo):
            valid = broll_engine._validate_public_https_url("https://cdn.example.com/video.mp4?t=1")
            self.assertEqual(valid, "https://cdn.example.com/video.mp4?t=1")

    def test_safe_download_blocks_redirect_to_metadata_ip_and_truncation(self) -> None:
        dest = self.root / "downloaded.bin"

        # Redirect to AWS/GCP metadata IP must be blocked before opening hop 2
        def fake_getaddr(host, port, *a, **kw):
            if host == "169.254.169.254":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))]
            return _public_getaddrinfo(host, port)

        redirect_resp = _FakeHTTPResponse(
            b"",
            status=302,
            headers={"Location": "https://169.254.169.254/latest/meta-data/"},
        )
        with (
            patch("socket.getaddrinfo", side_effect=fake_getaddr),
            patch("urllib.request.urlopen", return_value=redirect_resp) as mock_open,
        ):
            with self.assertRaises(ValueError):
                broll_engine._safe_download("https://cdn.example.com/start", dest, max_bytes=1024, timeout_s=5)
            self.assertEqual(mock_open.call_count, 1)
        self.assertFalse(dest.exists())

        # Truncated body vs Content-Length must fail and not leave target file
        trunc_resp = _FakeHTTPResponse(b"abc", status=200, headers={"Content-Length": "10"})
        with (
            patch("socket.getaddrinfo", side_effect=_public_getaddrinfo),
            patch("urllib.request.urlopen", return_value=trunc_resp),
        ):
            with self.assertRaises(ValueError):
                broll_engine._safe_download("https://cdn.example.com/file.mp4", dest, max_bytes=1024, timeout_s=5)
        self.assertFalse(dest.exists())

        # Oversized stream must abort even without Content-Length
        big_resp = _FakeHTTPResponse(b"x" * 2048, status=200, headers={})
        with (
            patch("socket.getaddrinfo", side_effect=_public_getaddrinfo),
            patch("urllib.request.urlopen", return_value=big_resp),
        ):
            with self.assertRaises(ValueError):
                broll_engine._safe_download("https://cdn.example.com/big.mp4", dest, max_bytes=1024, timeout_s=5)
        self.assertFalse(dest.exists())

        # Valid download writes atomically
        ok_resp = _FakeHTTPResponse(b"hello-media", status=200, headers={"Content-Length": "11"})
        with (
            patch("socket.getaddrinfo", side_effect=_public_getaddrinfo),
            patch("urllib.request.urlopen", return_value=ok_resp),
        ):
            written = broll_engine._safe_download("https://cdn.example.com/ok.mp4", dest, max_bytes=1024, timeout_s=5)
        self.assertEqual(written, 11)
        self.assertEqual(dest.read_bytes(), b"hello-media")

    # ------------------------------------------------------------------
    # 2. Local B-roll Fallback Removal, Channel Priority, Metadata & Probe Cache
    # ------------------------------------------------------------------
    def test_no_blind_local_broll_fallback_when_score_below_threshold(self) -> None:
        clip = self.global_broll / "datacenter_server_racks_horizontal_16x9.mp4"
        clip.write_bytes(b"fake-mp4")
        # Probe cache marks it 1920x1080 (16:9)
        (self.global_broll / ".probe_cache.json").write_text(
            json.dumps({
                clip.name: {
                    "mtime_ns": clip.stat().st_mtime_ns,
                    "size": clip.stat().st_size,
                    "width": 1920,
                    "height": 1080,
                    "duration": 6.0,
                }
            }),
            encoding="utf-8",
        )

        # Completely unrelated beat with allow_web=False must stay unmatched (no local_broll_fallback!)
        beats = [
            {
                "beat_id": 1,
                "visual_mode": "broll",
                "broll_query": "quantum banana smoothie",
                "spoken_line": "quantum banana smoothie",
            }
        ]
        res = broll_engine.resolve_broll_beats_parallel(
            beats=beats,
            broll_dir=self.out_broll,
            sources_md=self.sources_md,
            is_vertical=True,
            allow_web=False,
        )
        self.assertEqual(res[0].get("asset_path", ""), "")
        self.assertNotEqual(res[0].get("asset_source"), "local_broll_fallback")

        manifest = json.loads((self.out_broll / "broll_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest[0]["status"], "unmatched")

        # Also when allow_web=True and web returns nothing, still NO local_broll_fallback
        beats2 = [
            {
                "beat_id": 2,
                "visual_mode": "broll",
                "broll_query": "quantum banana smoothie",
                "spoken_line": "quantum banana smoothie",
            }
        ]
        with (
            patch.object(broll_engine, "_search_and_fetch_youtube_cc", return_value=None),
            patch.object(broll_engine, "_search_and_fetch_wikimedia", return_value=None),
            patch.object(broll_engine, "_search_and_fetch_nasa", return_value=None),
            patch.object(broll_engine, "_search_and_fetch_archive", return_value=None),
        ):
            res2 = broll_engine.resolve_broll_beats_parallel(
                beats=beats2,
                broll_dir=self.out_broll,
                sources_md=self.sources_md,
                is_vertical=True,
                allow_web=True,
            )
        self.assertEqual(res2[0].get("asset_path", ""), "")
        self.assertNotEqual(res2[0].get("asset_source"), "local_broll_fallback")

    def test_channel_broll_priority_metadata_probe_cache_and_aspect_filtering(self) -> None:
        g_clip = self.global_broll / "code_typing_horizontal_16x9.mp4"
        g_clip.write_bytes(b"global")
        c_clip = self.channel_broll / "custom_python_demo_9x16.mp4"
        c_clip.write_bytes(b"channel")
        tiny_clip = self.channel_broll / "tiny_broken_code.mp4"
        tiny_clip.write_bytes(b"tiny")

        # metadata.json adds semantic tags to channel clip
        (self.channel_broll / "metadata.json").write_text(
            json.dumps({
                c_clip.name: {
                    "tags": ["code", "typing", "editor"],
                    "description": "developer writing python code",
                }
            }),
            encoding="utf-8",
        )
        (self.channel_broll / "ATTRIBUTION.json").write_text(
            json.dumps({
                c_clip.name: {
                    "title": "Channel Studio Coding Demo",
                    "url": "https://example.com/studio-demo",
                    "licence": "Channel Owned CC-BY-4.0",
                }
            }),
            encoding="utf-8",
        )

        probe_calls: list[str] = []

        def fake_run(cmd, *args, **kwargs):
            if cmd and cmd[0] == "ffprobe":
                target = Path(cmd[-1]).name
                probe_calls.append(target)
                if target == g_clip.name:
                    out = json.dumps({"streams": [{"width": 1920, "height": 1080}], "format": {"duration": "8.0"}})
                elif target == c_clip.name:
                    out = json.dumps({"streams": [{"width": 1080, "height": 1920}], "format": {"duration": "5.0"}})
                elif target == tiny_clip.name:
                    out = json.dumps({"streams": [{"width": 320, "height": 240}], "format": {"duration": "4.0"}})
                else:
                    out = json.dumps({"streams": [{"width": 1080, "height": 1920}], "format": {"duration": "4.0"}})
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with patch("subprocess.run", side_effect=fake_run):
            # Channel vertical clip wins for is_vertical=True (and tiny 320x240 is rejected!)
            hit, score = broll_engine.match_local_broll(
                "code typing",
                is_vertical=True,
                channel_broll_dir=self.channel_broll,
            )
            self.assertEqual(hit, c_clip)
            self.assertGreaterEqual(score, 2)

            # Second call hits .probe_cache.json with zero additional ffprobe invocations
            before_count = len(probe_calls)
            hit_cached, _ = broll_engine.match_local_broll(
                "code typing",
                is_vertical=True,
                strict_aspect=True,
                channel_broll_dir=self.channel_broll,
            )
            self.assertEqual(hit_cached, c_clip)
            self.assertEqual(len(probe_calls), before_count)

            # strict_aspect=True for landscape skips 9x16 channel clip and picks 16x9 global clip
            hit_land, _ = broll_engine.match_local_broll(
                "code typing",
                is_vertical=False,
                strict_aspect=True,
                channel_broll_dir=self.channel_broll,
            )
            self.assertEqual(hit_land, g_clip)

            # Local B-roll attribution is written to MEDIA_SOURCES.md (including ATTRIBUTION.json!)
            beats = [{"beat_id": 1, "visual_mode": "broll", "broll_query": "code typing", "spoken_line": "code typing"}]
            broll_engine.resolve_broll_beats_parallel(
                beats=beats,
                broll_dir=self.out_broll,
                is_vertical=True,
                allow_web=False,
                channel_broll_dir=self.channel_broll,
                media_sources_md=self.sources_md,
            )

        self.assertEqual(beats[0]["asset_path"], str(c_clip))
        self.assertEqual(beats[0]["asset_source"], "local_broll")
        sources_text = self.sources_md.read_text(encoding="utf-8")
        self.assertIn("Channel Studio Coding Demo", sources_text)
        self.assertIn("Channel Owned CC-BY-4.0", sources_text)
        self.assertTrue((self.out_broll / "broll_sheet.jpg").is_file())

    # ------------------------------------------------------------------
    # 3. Imgflip Image Safety & Dimension Gate
    # ------------------------------------------------------------------
    def test_imgflip_validates_extension_size_pillow_and_dimensions(self) -> None:
        bad_memes = [
            {"id": "1", "name": "Bad Extension Meme", "url": "https://i.imgflip.com/bad.svg"},
            {"id": "2", "name": "Tiny Image Meme", "url": "https://i.imgflip.com/tiny.png"},
            {"id": "3", "name": "Corrupt Image Meme", "url": "https://i.imgflip.com/corrupt.jpg"},
        ]
        good_meme = {"id": "4", "name": "Good Drake Meme", "url": "https://i.imgflip.com/good.png"}

        tiny_png = _make_png_bytes(200, 200)
        good_png = _make_png_bytes(600, 600)

        def fake_urlopen(req, timeout=8):
            u = req.full_url
            if "get_memes" in u:
                payload = json.dumps({"success": True, "data": {"memes": bad_memes + [good_meme]}}).encode()
                return _FakeHTTPResponse(payload, status=200)
            if u.endswith("tiny.png"):
                return _FakeHTTPResponse(tiny_png, status=200, headers={"Content-Length": str(len(tiny_png))})
            if u.endswith("corrupt.jpg"):
                return _FakeHTTPResponse(b"NOT_AN_IMAGE", status=200, headers={"Content-Length": "12"})
            if u.endswith("good.png"):
                return _FakeHTTPResponse(good_png, status=200, headers={"Content-Length": str(len(good_png))})
            raise AssertionError(f"Unexpected URL: {u}")

        with (
            patch("socket.getaddrinfo", side_effect=_public_getaddrinfo),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            # Bad extension rejected
            self.assertIsNone(broll_engine._search_and_fetch_imgflip("Bad Extension", self.out_broll, "b1"))
            # Tiny 200x200 rejected (<320x320)
            self.assertIsNone(broll_engine._search_and_fetch_imgflip("Tiny Image", self.out_broll, "b2"))
            # Corrupt bytes rejected by Pillow
            self.assertIsNone(broll_engine._search_and_fetch_imgflip("Corrupt Image", self.out_broll, "b3"))
            # Valid 600x600 PNG accepted
            hit = broll_engine._search_and_fetch_imgflip("Good Drake", self.out_broll, "b4")

        self.assertIsNotNone(hit)
        self.assertEqual(hit["source"], "imgflip")
        self.assertEqual(hit["width"], 600)
        self.assertEqual(hit["height"], 600)
        self.assertTrue(Path(hit["file"]).is_file())

    # ------------------------------------------------------------------
    # 4. YouTube Hardening, License Honesty, Mid-Clip Start & FFmpeg Flags
    # ------------------------------------------------------------------
    def test_youtube_validates_id_flags_license_midclip_and_post_ffprobe(self) -> None:
        search_lines = "\n".join([
            json.dumps({"id": "--exec=evil", "title": "rocket launch space", "duration": 40}),
            json.dumps({"id": "abc123XYZ_9", "title": "rocket launch space", "duration": 40}),
        ])
        full_meta = json.dumps({
            "id": "abc123XYZ_9",
            "title": "rocket launch space",
            "duration": 40,
            "width": 1920,
            "height": 1080,
            "license": "Standard YouTube License",
        })
        cmds_seen: list[list[str]] = []

        def fake_run(cmd, *args, **kwargs):
            cmds_seen.append(list(cmd))
            if cmd[0] == "yt-dlp" and "--flat-playlist" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=search_lines, stderr="")
            if cmd[0] == "yt-dlp" and "--dump-json" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=full_meta, stderr="")
            if cmd[0] == "yt-dlp" and "--download-sections" in cmd:
                out_idx = cmd.index("-o") + 1
                Path(cmd[out_idx]).write_bytes(b"raw-yt-mp4")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if cmd[0] == "ffmpeg":
                Path(cmd[-1]).write_bytes(b"encoded-mp4")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if cmd[0] == "ffprobe":
                out = json.dumps({"streams": [{"width": 1080, "height": 1920}], "format": {"duration": "4.0"}})
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with patch("subprocess.run", side_effect=fake_run):
            hit = broll_engine._search_and_fetch_youtube_cc("rocket launch", self.out_broll, "beat_01", is_vertical=True)

        self.assertIsNotNone(hit)
        self.assertEqual(hit["url"], "https://www.youtube.com/watch?v=abc123XYZ_9")
        # Standard YouTube License MUST NOT be mislabeled as Creative Commons!
        self.assertNotIn("creative commons", hit["licence"].lower())

        dl_cmds = [c for c in cmds_seen if c[0] == "yt-dlp" and "--download-sections" in c]
        self.assertEqual(len(dl_cmds), 1)
        dl = dl_cmds[0]
        # Security flags and -- separator before URL
        self.assertIn("--proto", dl)
        self.assertEqual(dl[dl.index("--proto") + 1], "-all,https")
        self.assertIn("--max-filesize", dl)
        self.assertEqual(dl[dl.index("--max-filesize") + 1], "50M")
        self.assertEqual(dl[-2], "--")
        self.assertEqual(dl[-1], "https://www.youtube.com/watch?v=abc123XYZ_9")
        # Mid-clip start for duration=40 is int(40 * 0.25)=10 -> *10-14
        self.assertEqual(dl[dl.index("--download-sections") + 1], "*10-14")
        # Prefer 720..1080
        self.assertIn("bv*[height>=720][height<=1080]", dl[dl.index("-f") + 1])

        ffmpeg_cmds = [c for c in cmds_seen if c[0] == "ffmpeg"]
        self.assertEqual(len(ffmpeg_cmds), 1)
        ff = ffmpeg_cmds[0]
        self.assertIn("-nostdin", ff)
        self.assertIn("-protocol_whitelist", ff)
        self.assertEqual(ff[ff.index("-protocol_whitelist") + 1], "file,pipe")

    # ------------------------------------------------------------------
    # 5. Wikimedia Dimensions Gate & Post-Encode Validation
    # ------------------------------------------------------------------
    def test_wikimedia_enforces_dimensions_and_post_encode_duration(self) -> None:
        search_json = json.dumps({
            "query": {"search": [{"title": "File:Tiny_rocket.webm"}, {"title": "File:HD_rocket.webm"}]}
        }).encode()
        info_json = json.dumps({
            "query": {
                "pages": {
                    "1": {
                        "title": "File:Tiny_rocket.webm",
                        "imageinfo": [{
                            "url": "https://upload.wikimedia.org/tiny.webm",
                            "size": 1000,
                            "width": 320,
                            "height": 240,
                            "duration": 5.0,
                            "mime": "video/webm",
                            "extmetadata": {"ImageDescription": {"value": "rocket launch"}, "LicenseShortName": {"value": "CC0"}},
                        }],
                    },
                    "2": {
                        "title": "File:HD_rocket.webm",
                        "imageinfo": [{
                            "url": "https://upload.wikimedia.org/hd.webm",
                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:HD_rocket.webm",
                            "size": 4000,
                            "width": 1280,
                            "height": 720,
                            "duration": 6.0,
                            "mime": "video/webm",
                            "extmetadata": {"ImageDescription": {"value": "rocket launch space"}, "LicenseShortName": {"value": "CC-BY-4.0"}},
                        }],
                    },
                }
            }
        }).encode()

        requested_urls: list[str] = []

        def fake_urlopen(req, timeout=8):
            requested_urls.append(req.full_url)
            if "list=search" in req.full_url:
                self.assertIn("commons.wikimedia.org", req.full_url)
                return _FakeHTTPResponse(search_json, status=200)
            if "prop=imageinfo" in req.full_url:
                # Must request dimensions!
                self.assertIn("dimensions", urllib.parse.unquote(req.full_url))
                return _FakeHTTPResponse(info_json, status=200)
            if req.full_url == "https://upload.wikimedia.org/hd.webm":
                return _FakeHTTPResponse(b"webm-bytes", status=200, headers={"Content-Length": "10"})
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        def fake_run_short(cmd, *a, **kw):
            if cmd[0] == "ffmpeg":
                Path(cmd[-1]).write_bytes(b"short-mp4")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if cmd[0] == "ffprobe":
                # Simulate short < 1.5s encoded clip -> must be rejected!
                out = json.dumps({"streams": [{"width": 1080, "height": 1920}], "format": {"duration": "0.8"}})
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with (
            patch("socket.getaddrinfo", side_effect=_public_getaddrinfo),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
            patch("subprocess.run", side_effect=fake_run_short),
        ):
            with self.assertRaises(ValueError):
                broll_engine._search_and_fetch_wikimedia("rocket launch", self.out_broll, "beat_02", is_vertical=True)
        # Ensure tiny 320x240 clip was never downloaded
        self.assertNotIn("https://upload.wikimedia.org/tiny.webm", requested_urls)
        self.assertFalse((self.out_broll / "beat_02.mp4").exists())

    # ------------------------------------------------------------------
    # 6. NASA, Archive, Pexels & Pixabay (incl. Cloudflare & Key Redaction)
    # ------------------------------------------------------------------
    def test_nasa_and_archive_sources_resolve_safely(self) -> None:
        nasa_search = json.dumps({
            "collection": {
                "items": [{
                    "data": [{"nasa_id": "JPL-2026-01", "title": "Mars Rover Driving", "description": "rover surface"}]
                }]
            }
        }).encode()
        nasa_manifest = json.dumps({
            "collection": {
                "items": [
                    {"href": "https://images-assets.nasa.gov/video/JPL-2026-01/JPL-2026-01~medium.mp4"},
                ]
            }
        }).encode()

        def fake_urlopen_nasa(req, timeout=8):
            u = req.full_url
            if "images-api.nasa.gov/search" in u:
                return _FakeHTTPResponse(nasa_search, status=200)
            if "images-api.nasa.gov/asset/" in u:
                return _FakeHTTPResponse(nasa_manifest, status=200)
            if u.endswith("~medium.mp4"):
                return _FakeHTTPResponse(b"nasa-mp4-data", status=200, headers={"Content-Length": "13"})
            raise AssertionError(f"Unexpected NASA URL: {u}")

        def fake_run(cmd, *a, **kw):
            if cmd[0] == "ffmpeg":
                Path(cmd[-1]).write_bytes(b"mp4")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if cmd[0] == "ffprobe":
                out = json.dumps({"streams": [{"width": 1920, "height": 1080}], "format": {"duration": "4.0"}})
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with (
            patch("socket.getaddrinfo", side_effect=_public_getaddrinfo),
            patch("urllib.request.urlopen", side_effect=fake_urlopen_nasa),
            patch("subprocess.run", side_effect=fake_run),
        ):
            nasa_hit = broll_engine._search_and_fetch_nasa("mars rover", self.out_broll, "beat_nasa", is_vertical=False)

        self.assertIsNotNone(nasa_hit)
        self.assertEqual(nasa_hit["source"], "nasa")
        self.assertIn("NASA Public Domain", nasa_hit["licence"])

        ia_search = json.dumps({
            "response": {
                "docs": [{"identifier": "apollo_11_film", "title": "Apollo 11 Moon Landing", "licenseurl": "https://creativecommons.org/publicdomain/mark/1.0/"}]
            }
        }).encode()
        ia_meta = json.dumps({
            "files": [
                {"name": "apollo_11.mp4", "format": "h.264", "size": "1048576", "width": "1280", "height": "720", "length": "30"},
            ]
        }).encode()

        def fake_urlopen_ia(req, timeout=8):
            u = req.full_url
            if "archive.org/advancedsearch.php" in u:
                return _FakeHTTPResponse(ia_search, status=200)
            if "archive.org/metadata/apollo_11_film" in u:
                return _FakeHTTPResponse(ia_meta, status=200)
            if "archive.org/download/apollo_11_film/apollo_11.mp4" in u:
                return _FakeHTTPResponse(b"ia-mp4-data", status=200, headers={"Content-Length": "11"})
            raise AssertionError(f"Unexpected IA URL: {u}")

        with (
            patch("socket.getaddrinfo", side_effect=_public_getaddrinfo),
            patch("urllib.request.urlopen", side_effect=fake_urlopen_ia),
            patch("subprocess.run", side_effect=fake_run),
        ):
            ia_hit = broll_engine._search_and_fetch_archive("apollo moon landing", self.out_broll, "beat_ia", is_vertical=False)

        self.assertIsNotNone(ia_hit)
        self.assertEqual(ia_hit["source"], "archive")
        self.assertEqual(ia_hit["url"], "https://archive.org/details/apollo_11_film")

    def test_pixabay_redacts_api_key_detects_cloudflare_and_never_persists_cdn_url(self) -> None:
        secret = "PXBY_SECRET_TOKEN_98765"

        # 1) Error containing API key in URL must be redacted
        def raise_with_key(req, timeout=8):
            raise urllib.error.URLError(f"failed fetching {req.full_url}")

        with (
            patch.dict(os.environ, {"PIXABAY_API_KEY": secret}, clear=False),
            patch("socket.getaddrinfo", side_effect=_public_getaddrinfo),
            patch("urllib.request.urlopen", side_effect=raise_with_key),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                broll_engine._search_and_fetch_pixabay("server rack", self.out_broll, "beat_px", is_vertical=True)
        self.assertNotIn(secret, str(ctx.exception))

        # 2) Cloudflare HTML challenge returns None / error without treating as JSON
        cf_html = b"<html><title>Just a moment...</title>/cdn-cgi/challenge-platform/</html>"
        cf_resp = _FakeHTTPResponse(
            cf_html,
            status=403,
            headers={"content-type": "text/html", "cf-mitigated": "challenge"},
        )
        with (
            patch.dict(os.environ, {"PIXABAY_API_KEY": secret}, clear=False),
            patch("socket.getaddrinfo", side_effect=_public_getaddrinfo),
            patch("urllib.request.urlopen", return_value=cf_resp),
        ):
            with self.assertRaises(RuntimeError) as cf_ctx:
                broll_engine._search_and_fetch_pixabay("server rack", self.out_broll, "beat_cf", is_vertical=True)
        self.assertIn("Cloudflare", str(cf_ctx.exception))

        # 3) Valid Pixabay hit stores pageURL (not temporary CDN URL) in manifest & MEDIA_SOURCES.md
        px_json = json.dumps({
            "hits": [{
                "id": 777,
                "pageURL": "https://pixabay.com/videos/server-777/?utm_source=api",
                "user": "StudioX",
                "duration": 10,
                "videos": {
                    "tiny": {"url": "https://cdn.pixabay.com/video/tiny.mp4", "width": 360, "height": 640},
                    "medium": {"url": "https://cdn.pixabay.com/video/hd_vert.mp4?token=temp123", "width": 1080, "height": 1920},
                },
            }]
        }).encode()

        def fake_urlopen_ok(req, timeout=8):
            if "pixabay.com/api/videos/" in req.full_url:
                return _FakeHTTPResponse(px_json, status=200, headers={"content-type": "application/json"})
            if "cdn.pixabay.com/video/hd_vert.mp4" in req.full_url:
                return _FakeHTTPResponse(b"px-bytes", status=200, headers={"Content-Length": "8"})
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        def fake_run(cmd, *a, **kw):
            if cmd[0] == "ffmpeg":
                Path(cmd[-1]).write_bytes(b"mp4")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if cmd[0] == "ffprobe":
                out = json.dumps({"streams": [{"width": 1080, "height": 1920}], "format": {"duration": "4.0"}})
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with (
            patch.dict(os.environ, {"PIXABAY_API_KEY": secret}, clear=False),
            patch("socket.getaddrinfo", side_effect=_public_getaddrinfo),
            patch("urllib.request.urlopen", side_effect=fake_urlopen_ok),
            patch("subprocess.run", side_effect=fake_run),
        ):
            beats = [{"beat_id": 1, "visual_mode": "broll", "broll_query": "server room", "spoken_line": "server room"}]
            broll_engine.resolve_broll_beats_parallel(
                beats=beats,
                broll_dir=self.out_broll,
                is_vertical=True,
                allow_web=True,
                media_sources_md=self.sources_md,
            )

        manifest_text = (self.out_broll / "broll_manifest.json").read_text(encoding="utf-8")
        sources_text = self.sources_md.read_text(encoding="utf-8")
        self.assertNotIn("cdn.pixabay.com", manifest_text)
        self.assertNotIn("token=temp123", manifest_text)
        self.assertNotIn("utm_source", manifest_text)
        self.assertIn("https://pixabay.com/videos/server-777/", manifest_text)
        self.assertNotIn("cdn.pixabay.com", sources_text)
        self.assertIn("https://pixabay.com/videos/server-777/", sources_text)

    def test_pexels_filters_orientation_and_min_width_and_redacts_key(self) -> None:
        secret = "PEXELS_KEY_12345"
        pexels_json = json.dumps({
            "videos": [{
                "id": 555,
                "url": "https://www.pexels.com/video/coding-555/?ref=abc",
                "duration": 8,
                "user": {"name": "Jane"},
                "video_files": [
                    {"id": 1, "width": 1920, "height": 1080, "link": "https://videos.pexels.com/land.mp4"},
                    {"id": 2, "width": 540, "height": 960, "link": "https://videos.pexels.com/small_vert.mp4"},
                    {"id": 3, "width": 1080, "height": 1920, "link": "https://videos.pexels.com/hd_vert.mp4"},
                ],
            }]
        }).encode()

        seen_auth: list[str | None] = []

        def fake_urlopen(req, timeout=8):
            seen_auth.append(req.headers.get("Authorization"))
            if "api.pexels.com" in req.full_url:
                self.assertIn("orientation=portrait", req.full_url)
                return _FakeHTTPResponse(pexels_json, status=200)
            if req.full_url == "https://videos.pexels.com/hd_vert.mp4":
                return _FakeHTTPResponse(b"pexels-mp4", status=200, headers={"Content-Length": "10"})
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        def fake_run(cmd, *a, **kw):
            if cmd[0] == "ffmpeg":
                Path(cmd[-1]).write_bytes(b"mp4")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if cmd[0] == "ffprobe":
                out = json.dumps({"streams": [{"width": 1080, "height": 1920}], "format": {"duration": "4.0"}})
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with (
            patch.dict(os.environ, {"PEXELS_API_KEY": secret}, clear=False),
            patch("socket.getaddrinfo", side_effect=_public_getaddrinfo),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
            patch("subprocess.run", side_effect=fake_run),
        ):
            hit = broll_engine._search_and_fetch_pexels("coding", self.out_broll, "beat_pxl", is_vertical=True)

        self.assertIsNotNone(hit)
        self.assertEqual(hit["source"], "pexels")
        # Auth header sent ONLY to api.pexels.com, not CDN download!
        self.assertEqual(seen_auth[0], secret)
        self.assertIsNone(seen_auth[1])

    # ------------------------------------------------------------------
    # 7. Concurrent Deduplication, Error Recording, Search Cache & Raw Cache
    # ------------------------------------------------------------------
    def test_concurrent_dedup_error_recording_and_source_rotation(self) -> None:
        # Two concurrent beats return two candidates in search; dedup lock ensures beat 1 and beat 2 get distinct IDs!
        nasa_search = json.dumps({
            "collection": {
                "items": [
                    {"data": [{"nasa_id": "NASA-1", "title": "Space Rocket Launch A", "description": "rocket"}]},
                    {"data": [{"nasa_id": "NASA-2", "title": "Space Rocket Launch B", "description": "rocket"}]},
                ]
            }
        }).encode()

        def fake_urlopen(req, timeout=8):
            u = req.full_url
            if "images-api.nasa.gov/search" in u:
                return _FakeHTTPResponse(nasa_search, status=200)
            if "images-api.nasa.gov/asset/" in u:
                nid = u.rsplit("/", 1)[-1]
                return _FakeHTTPResponse(
                    json.dumps({"collection": {"items": [{"href": f"https://images-assets.nasa.gov/{nid}~medium.mp4"}]}}).encode(),
                    status=200,
                )
            if "~medium.mp4" in u:
                return _FakeHTTPResponse(b"nasa-bytes", status=200, headers={"Content-Length": "10"})
            raise AssertionError(f"Unexpected URL: {u}")

        def fake_run(cmd, *a, **kw):
            if cmd[0] == "ffmpeg":
                Path(cmd[-1]).write_bytes(b"mp4")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if cmd[0] == "ffprobe":
                out = json.dumps({"streams": [{"width": 1080, "height": 1920}], "format": {"duration": "4.0"}})
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        # Make youtube_cc raise an exception (must be recorded in manifest error, NOT swallowed silently!)
        # and wikimedia/archive return None so both beats resolve via nasa cleanly without duplicate IDs.
        beats = [
            {"beat_id": 1, "visual_mode": "broll", "broll_query": "space rocket launch", "spoken_line": "rocket 1"},
            {"beat_id": 2, "visual_mode": "broll", "broll_query": "space rocket launch", "spoken_line": "rocket 2"},
        ]
        usage_file = self.channel_broll / "source_usage.json"
        with (
            patch("socket.getaddrinfo", side_effect=_public_getaddrinfo),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
            patch("subprocess.run", side_effect=fake_run),
            patch.object(broll_engine, "_search_and_fetch_youtube_cc", side_effect=RuntimeError("yt rate limit")),
            patch.object(broll_engine, "_search_and_fetch_wikimedia", return_value=None),
            patch.object(broll_engine, "_search_and_fetch_archive", return_value=None),
        ):
            broll_engine.resolve_broll_beats_parallel(
                beats=beats,
                broll_dir=self.out_broll,
                is_vertical=True,
                max_workers=2,
                allow_web=True,
                channel_broll_dir=self.channel_broll,
                media_sources_md=self.sources_md,
                source_usage_path=usage_file,
            )

        manifest = json.loads((self.out_broll / "broll_manifest.json").read_text(encoding="utf-8"))
        urls = [m["url"] for m in manifest]
        self.assertEqual(len(set(urls)), 2)
        self.assertTrue(all("yt rate limit" in m["error"] for m in manifest))
        self.assertTrue(usage_file.is_file())
        usage_data = json.loads(usage_file.read_text(encoding="utf-8"))
        self.assertEqual(usage_data["counts"]["nasa"], 2)

        # Verify source rotation: on next run, nasa has higher usage count so archive/wikimedia/youtube run before nasa!
        call_order: list[str] = []

        def record_src(name):
            def _fn(*a, **kw):
                call_order.append(name)
                return None
            return _fn

        beats_rot = [{"beat_id": 1, "visual_mode": "broll", "broll_query": "quantum", "spoken_line": "quantum"}]
        with (
            patch.object(broll_engine, "_search_and_fetch_youtube_cc", side_effect=record_src("youtube_cc")),
            patch.object(broll_engine, "_search_and_fetch_wikimedia", side_effect=record_src("wikimedia")),
            patch.object(broll_engine, "_search_and_fetch_nasa", side_effect=record_src("nasa")),
            patch.object(broll_engine, "_search_and_fetch_archive", side_effect=record_src("archive")),
        ):
            broll_engine.resolve_broll_beats_parallel(
                beats=beats_rot,
                broll_dir=self.root / "run2" / "broll",
                is_vertical=True,
                allow_web=True,
                channel_broll_dir=self.channel_broll,
                source_usage_path=usage_file,
            )
        self.assertEqual(call_order[-1], "nasa")

    def test_search_cache_24h_ttl_and_raw_cache_sharing(self) -> None:
        items = [{"id": "nasa:N1", "title": "Orbital Earth", "url": "https://images.nasa.gov/details/N1"}]
        ok = broll_engine._save_search_cache("nasa", "orbital earth", True, items)
        self.assertTrue(ok)

        loaded = broll_engine._load_search_cache("nasa", "orbital earth", True)
        self.assertEqual(loaded, items)

        # Expire cache file > 24h ago
        cache_files = list(self.search_cache.glob("*.json"))
        self.assertEqual(len(cache_files), 1)
        old_ts = time.time() - (24 * 60 * 60 + 60)
        os.utime(cache_files[0], (old_ts, old_ts))
        self.assertIsNone(broll_engine._load_search_cache("nasa", "orbital earth", True))
        self.assertFalse(cache_files[0].exists())

        # Raw cache shares downloaded media across 16:9 and 9:16 runs without re-downloading!
        dl_calls = 0

        def fake_urlopen(req, timeout=8):
            nonlocal dl_calls
            u = req.full_url
            if "images-api.nasa.gov/search" in u:
                return _FakeHTTPResponse(
                    json.dumps({"collection": {"items": [{"data": [{"nasa_id": "N99", "title": "Earth Horizon", "description": "earth"}]}]}}).encode(),
                    status=200,
                )
            if "images-api.nasa.gov/asset/" in u:
                return _FakeHTTPResponse(
                    json.dumps({"collection": {"items": [{"href": "https://images-assets.nasa.gov/N99~medium.mp4"}]}}).encode(),
                    status=200,
                )
            if u.endswith("~medium.mp4"):
                dl_calls += 1
                return _FakeHTTPResponse(b"shared-raw-video", status=200, headers={"Content-Length": "16"})
            raise AssertionError(f"Unexpected URL: {u}")

        def fake_run(cmd, *a, **kw):
            if cmd[0] == "ffmpeg":
                Path(cmd[-1]).write_bytes(b"mp4")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if cmd[0] == "ffprobe":
                out = json.dumps({"streams": [{"width": 1920, "height": 1080}], "format": {"duration": "4.0"}})
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with (
            patch("socket.getaddrinfo", side_effect=_public_getaddrinfo),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
            patch("subprocess.run", side_effect=fake_run),
        ):
            b1 = [{"beat_id": 1, "visual_mode": "broll", "broll_query": "earth horizon", "spoken_line": "earth"}]
            broll_engine.resolve_broll_beats_parallel(
                beats=b1,
                broll_dir=self.root / "run_both" / "broll_16x9",
                is_vertical=False,
                raw_cache_dir=self.raw_cache,
                media_sources_md=self.sources_md,
            )
            b2 = [{"beat_id": 1, "visual_mode": "broll", "broll_query": "earth horizon", "spoken_line": "earth"}]
            broll_engine.resolve_broll_beats_parallel(
                beats=b2,
                broll_dir=self.root / "run_both" / "broll",
                is_vertical=True,
                raw_cache_dir=self.raw_cache,
                media_sources_md=self.sources_md,
            )

        self.assertEqual(dl_calls, 1)
        self.assertTrue(Path(b1[0]["asset_path"]).is_file())
        self.assertTrue(Path(b2[0]["asset_path"]).is_file())

    def test_backwards_compatible_api_global_local_attribution_and_contact_sheet(self) -> None:
        g_clip = self.global_broll / "code_typing_on_dark_monitor_16x9.mp4"
        g_clip.write_bytes(b"global-clip")
        (self.global_broll / ".probe_cache.json").write_text(
            json.dumps({
                g_clip.name: {
                    "mtime_ns": g_clip.stat().st_mtime_ns,
                    "size": g_clip.stat().st_size,
                    "width": 1920,
                    "height": 1080,
                    "duration": 5.0,
                }
            }),
            encoding="utf-8",
        )
        sfx_dir = self.root / "sfx"
        sfx_dir.mkdir(parents=True)
        (sfx_dir / "whoosh_fast.wav").write_bytes(b"RIFF")

        with patch.object(broll_engine, "LOCAL_SFX_DIR", sfx_dir):
            items = broll_engine.index_local_broll()
            self.assertEqual(len(items), 1)
            hit, score = broll_engine.match_local_broll("code typing", {})
            self.assertEqual(hit, g_clip)
            self.assertGreaterEqual(score, 4)
            self.assertTrue(broll_engine.match_local_sfx("whoosh", 0).endswith("whoosh_fast.wav"))

        meme_png = _make_png_bytes(640, 640)
        meme_file = self.out_broll / "beat_02.png"
        self.out_broll.mkdir(parents=True, exist_ok=True)
        meme_file.write_bytes(meme_png)

        legacy_sources = self.root / "run" / "SOURCES.md"
        beats = [
            {"beat_id": 1, "visual_mode": "broll", "broll_query": "code typing", "spoken_line": "code"},
            {"beat_id": 2, "visual_mode": "meme", "broll_query": "drake", "asset_path": str(meme_file), "asset_source": "imgflip"},
        ]
        # Positional 3-arg legacy call
        broll_engine.resolve_broll_beats_parallel(beats, self.out_broll, legacy_sources, is_vertical=False)

        self.assertEqual(beats[0]["asset_source"], "local_broll")
        sources_text = legacy_sources.read_text(encoding="utf-8")
        self.assertIn(g_clip.name, sources_text)
        sheet_path = self.out_broll / "broll_sheet.jpg"
        self.assertTrue(sheet_path.is_file())
        with Image.open(sheet_path) as im:
            im.load()
            self.assertGreater(im.width, 400)
            self.assertGreater(im.height, 200)

    def test_ipv4_mapped_ipv6_ssrf_and_youtube_low_res_formats_rejection(self) -> None:
        with self.assertRaises(ValueError):
            broll_engine._validate_public_https_url("https://[::ffff:169.254.169.254]/latest/meta-data")

        search_lines = json.dumps({"id": "lowres12345", "title": "rocket launch", "duration": 25})
        lowres_meta = json.dumps({
            "id": "lowres12345",
            "title": "rocket launch",
            "duration": 25,
            "formats": [{"width": 320, "height": 240, "vcodec": "avc1"}],
        })
        cmds: list[list[str]] = []

        def fake_run(cmd, *a, **kw):
            cmds.append(list(cmd))
            if "--flat-playlist" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=search_lines, stderr="")
            if "--dump-json" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=lowres_meta, stderr="")
            raise AssertionError(f"Download should not have run for <480p candidate: {cmd}")

        with patch("subprocess.run", side_effect=fake_run):
            hit = broll_engine._search_and_fetch_youtube_cc("rocket launch", self.out_broll, "beat_low", is_vertical=True)
        self.assertIsNone(hit)
        self.assertFalse(any("--download-sections" in c for c in cmds))

    def test_normalize_b_rules_and_context_query_and_overlay_tier(self) -> None:
        cfg = broll_engine.normalize_b_rules({
            "overlay_preference": 1.5,
            "keyword_min_dur_s": 0.7,
            "keyword_max_dur_s": 1.0,
            "rules": [
                {"trigger_type": "interval", "every_s": 4.0, "keywords": "gpu, cluster", "display_mode": "overlay"},
            ],
        })
        self.assertEqual(cfg["overlay_preference"], 1.0)
        self.assertEqual(cfg["rules"][0]["keywords"], ["gpu", "cluster"])

        anchored = broll_engine.build_context_query("laptop", {"title": "Python AI Agents", "topic": "coding"})
        self.assertIn("laptop", anchored)
        self.assertTrue("python" in anchored or "agents" in anchored)

        local_gif = self.out_broll.parent / "memes" / "shocked_cat.gif"
        local_gif.parent.mkdir(parents=True, exist_ok=True)
        local_gif.write_bytes(b"GIF89a\x01\x00\x01\x00\x00\xff\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;")
        beats = [{
            "beat_id": 1,
            "start_s": 0.0,
            "end_s": 2.0,
            "spoken_line": "my code shocked me",
            "visual_mode": "card",
            "display_mode": "overlay",
            "broll_tier": "meme_gif",
            "overlay_query": "shocked cat",
        }]
        with patch.object(broll_engine, "LOCAL_MEME_DIRS", (local_gif.parent,)):
            res = broll_engine.resolve_broll_beats_parallel(
                beats=beats,
                broll_dir=self.out_broll,
                allow_web=False,
                video_context={"title": "Python coding"},
                b_rules=cfg,
            )
        self.assertEqual(res[0].get("overlay_asset_path"), str(local_gif))
        self.assertEqual(res[0].get("overlay_asset_source"), "local_meme_gif")


if __name__ == "__main__":
    unittest.main()
