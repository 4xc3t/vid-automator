#!/usr/bin/env python3
"""Unit and smoke tests for hardened scene_renderer.py and web_scroll.py."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path.home() / ".local/share/youtube-video-tools"

for p in (str(WORKSPACE_ROOT), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import scene_renderer  # noqa: E402
import web_scroll  # noqa: E402


class TestValidateVisualSpec(unittest.TestCase):
    def test_valid_templates_and_fields_preserved(self) -> None:
        allowed = (
            "kinetic_title",
            "metric_hero",
            "three_pillars",
            "compare_split",
            "flow_pipeline",
            "cluster_scatter",
            "code_spotlight",
            "stickman_act",
        )
        for tpl in allowed:
            with self.subTest(template=tpl):
                out = scene_renderer.validate_visual_spec(
                    {
                        "template": tpl,
                        "title": "Fast Builds",
                        "metric": "99.9%",
                        "items": ["One", "Two"],
                        "stickman_style": "b6",
                        "stickman_action": "celebrate",
                        "include_stickman": True,
                    }
                )
                self.assertEqual(out["template"], tpl)
                self.assertEqual(out["title"], "Fast Builds")
                self.assertEqual(out["metric"], "99.9%")
                self.assertEqual(out["items"], ["One", "Two"])
                self.assertEqual(out["stickman_style"], "B6")
                self.assertEqual(out["stickman_action"], "celebrate")
                self.assertTrue(out["include_stickman"])

    def test_invalid_template_falls_back_to_kinetic_title(self) -> None:
        for bad in ("unknown_tpl", "<script>alert(1)</script>", "", None, 123):
            out = scene_renderer.validate_visual_spec({"template": bad, "title": "Hello"})
            self.assertEqual(out["template"], "kinetic_title")

    def test_stickman_style_and_action_validation(self) -> None:
        for i in range(1, 11):
            out = scene_renderer.validate_visual_spec({"stickman_style": f"b{i}"})
            self.assertEqual(out["stickman_style"], f"B{i}")

        self.assertEqual(
            scene_renderer.validate_visual_spec({"stickman_style": "NONE"})["stickman_style"],
            "none",
        )
        self.assertEqual(
            scene_renderer.validate_visual_spec({"stickman_style": "B99"})["stickman_style"],
            "none",
        )
        self.assertEqual(
            scene_renderer.validate_visual_spec({"stickman_action": "alert(1)"})["stickman_action"],
            "point",
        )
        self.assertEqual(
            scene_renderer.validate_visual_spec({"stickman_action": "SHOCK"})["stickman_action"],
            "shock",
        )

    def test_string_length_and_item_count_caps(self) -> None:
        out = scene_renderer.validate_visual_spec(
            {
                "template": "flow_pipeline",
                "title": "T" * 200,
                "metric": "9" * 100,
                "items": ["A" * 120, "B" * 120, "C", "D", "E", "F"],
            }
        )
        self.assertEqual(len(out["title"]), 120)
        self.assertEqual(len(out["metric"]), 40)
        self.assertEqual(len(out["items"]), 4)
        self.assertTrue(all(len(item) <= 80 for item in out["items"]))

        bad_items = scene_renderer.validate_visual_spec({"items": "not-a-list"})
        self.assertEqual(bad_items["items"], [])


class TestHtmlAndPaletteSecurity(unittest.TestCase):
    def test_palette_css_allowlist_neutralizes_injection(self) -> None:
        malicious_pal = dict(scene_renderer.FALLBACK_PALETTE)
        malicious_pal["canvas_bg"] = "#FFFFFF; } body { background: url(https://evil.invalid/x); } /*"
        malicious_pal["card_surface"] = "expression(alert(1))"
        malicious_pal["grid_line"] = "rgba(10, 20, 30, 0.5)"
        malicious_pal["grid_step"] = "64;evil"  # type: ignore[assignment]

        html = scene_renderer._build_template_html(malicious_pal, "B5", 1080, 1920)
        self.assertNotIn("evil.invalid", html)
        self.assertNotIn("expression(", html)
        self.assertIn("background: #F2F2EE;", html)
        self.assertIn("rgba(10, 20, 30, 0.5)", html)

    def test_stage_cfg_json_script_and_closing_script_escaping(self) -> None:
        pal = dict(scene_renderer.FALLBACK_PALETTE)
        html = scene_renderer._build_template_html(pal, "</script><script>alert(1)</script>", 1080, 1920)

        self.assertIn('<script id="stage-cfg" type="application/json">', html)
        self.assertIn("JSON.parse(document.getElementById('stage-cfg').textContent)", html)
        self.assertNotIn("const PAL = {", html)
        self.assertNotIn("</script><script>alert(1)", html)

        # Also verify direct serializer helper escapes '<' in arbitrary payloads
        serialized = scene_renderer._serialize_stage_cfg({"title": "</script><img src=x>"})
        self.assertNotIn("</script>", serialized)
        self.assertIn("\\u003c/script>", serialized)
        self.assertEqual(json.loads(serialized)["title"], "</script><img src=x>")

    def test_fonts_served_from_virtual_stage_origin_not_file_uris(self) -> None:
        html = scene_renderer._build_template_html(
            dict(scene_renderer.FALLBACK_PALETTE),
            "B5",
            1080,
            1920,
        )
        self.assertNotIn("file://", html)
        self.assertIn("http://stage.local/fonts/", html)

    def test_no_allow_file_access_from_files_flag(self) -> None:
        src = Path(scene_renderer.__file__).read_text(encoding="utf-8")
        self.assertNotIn("--allow-file-access-from-files", src)


class TestBatchRenderingAndSettleOptimization(unittest.TestCase):
    def _run_mocked_batch(
        self,
        spec: dict,
        stickman_style: str = "none",
        dur_s: float = 3.0,
        fps: int = 30,
    ) -> tuple[dict, list[list[str]], MagicMock]:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            html_path = tmp / "stage.html"
            html_path.write_text(
                scene_renderer._build_template_html(
                    dict(scene_renderer.FALLBACK_PALETTE),
                    stickman_style,
                    1080,
                    1920,
                ),
                encoding="utf-8",
            )
            out_mp4 = tmp / "out" / "scene.mp4"
            batch_json = tmp / "batch.json"
            batch_json.write_text(
                json.dumps(
                    {
                        "html_path": str(html_path),
                        "width": 1080,
                        "height": 1920,
                        "fps": fps,
                        "stickman_style": stickman_style,
                        "scenes": [
                            {
                                "beat_id": 1,
                                "dur_s": dur_s,
                                "visual_spec": spec,
                                "out_mp4": str(out_mp4),
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            routes: list = []
            eval_calls: list[tuple] = []
            ffmpeg_cmds: list[list[str]] = []

            mock_page = MagicMock()
            mock_page.route.side_effect = lambda pattern, handler: routes.append((pattern, handler))

            def fake_eval(expr, arg=None):
                eval_calls.append((expr, arg))
                return None

            mock_page.evaluate.side_effect = fake_eval

            def fake_screenshot(path: str | None = None) -> bytes:
                if path is not None:
                    Path(path).write_bytes(b"PNG")
                return b"PNG"

            mock_page.screenshot.side_effect = fake_screenshot

            mock_browser = MagicMock()
            mock_browser.new_page.return_value = mock_page

            mock_pw = MagicMock()
            mock_pw.chromium.launch.return_value = mock_browser

            mock_pw_cm = MagicMock()
            mock_pw_cm.__enter__.return_value = mock_pw
            mock_pw_cm.__exit__.return_value = False

            def fake_subprocess_run(cmd, check=False, **kwargs):
                ffmpeg_cmds.append(list(cmd))
                # Write fake mp4 to the temp output path (last arg)
                Path(cmd[-1]).write_bytes(b"MP4DATA")
                # Return mock with stdout - include h264_nvenc for NVENC detection
                # NVENC check returns encoder list, encoding calls return empty stdout
                if cmd[0] == "ffmpeg" and "-encoders" in cmd:
                    result = SimpleNamespace(returncode=0, stdout=" V....D h264_nvenc\n V....D hevc_nvenc", stderr="")
                else:
                    result = SimpleNamespace(returncode=0, stdout="", stderr="")
                return result

            with (
                patch.object(scene_renderer, "sync_playwright", return_value=mock_pw_cm),
                patch.object(scene_renderer.subprocess, "run", side_effect=fake_subprocess_run),
            ):
                scene_renderer._render_batch(batch_json)

            self.assertTrue(out_mp4.is_file())
            self.assertEqual(out_mp4.read_bytes(), b"MP4DATA")

            launch_kwargs = mock_pw.chromium.launch.call_args.kwargs
            self.assertNotIn("--allow-file-access-from-files", launch_kwargs.get("args", []))
            mock_page.goto.assert_called_once_with("http://stage.local/stage.html", wait_until="load")

            # Verify route handler serves stage.html and aborts external/file URLs
            self.assertEqual(len(routes), 1)
            _, handler = routes[0]

            ext_route = MagicMock()
            ext_route.request.url = "https://evil.example/payload.js"
            handler(ext_route)
            ext_route.abort.assert_called_once()

            file_route = MagicMock()
            file_route.request.url = "file:///etc/passwd"
            handler(file_route)
            file_route.abort.assert_called_once()

            stage_route = MagicMock()
            stage_route.request.url = "http://stage.local/stage.html"
            handler(stage_route)
            stage_route.fulfill.assert_called_once()

            return {"eval_calls": eval_calls}, ffmpeg_cmds, mock_page

    def test_structured_evaluate_and_settle_frame_optimization(self) -> None:
        info, cmds, _ = self._run_mocked_batch(
            spec={"template": "kinetic_title", "title": "Hello'; alert(1);//"},
            stickman_style="none",
            dur_s=3.0,
            fps=30,
        )
        # First evaluate is document.fonts.ready; subsequent are renderSpec structured calls
        render_evals = [c for c in info["eval_calls"] if isinstance(c[0], str) and "window.renderSpec" in c[0]]
        # kinetic_title settles at 0.46s -> ceil(0.46*30)+1 = 15 frames (vs 93 full frames)
        self.assertEqual(len(render_evals), 15)
        for expr, arg in render_evals:
            self.assertEqual(expr, "([spec, t, dur]) => window.renderSpec(spec, t, dur)")
            self.assertIsInstance(arg, list)
            self.assertEqual(len(arg), 3)
            self.assertEqual(arg[0]["template"], "kinetic_title")

        # cmds[0] is the NVENC check, cmds[1] is the actual encoding (uses NVENC since h264_nvenc detected)
        self.assertEqual(len(cmds), 2)
        # Skip the NVENC check command (ffmpeg -encoders)
        enc_cmd = cmds[1]
        self.assertIn("h264_nvenc", enc_cmd)
        self.assertIn("-preset", enc_cmd)
        self.assertEqual(enc_cmd[enc_cmd.index("-preset") + 1], "p1")
        self.assertIn("-rc", enc_cmd)
        self.assertEqual(enc_cmd[enc_cmd.index("-rc") + 1], "constqp")
        self.assertIn("-qp", enc_cmd)
        self.assertEqual(enc_cmd[enc_cmd.index("-qp") + 1], "18")
        self.assertIn("image2pipe", enc_cmd)
        self.assertIn("pipe:0", enc_cmd)
        # VF should NOT include hwupload_cuda; yuv420p handles NVENC input cleanly
        vf_idx = enc_cmd.index("-vf") + 1
        vf = enc_cmd[vf_idx]
        self.assertNotIn("hwupload_cuda", vf)
        self.assertIn("tpad=stop_mode=clone:stop_duration=", vf)
        self.assertIn("scale=out_color_matrix=bt709:out_range=tv", vf)
        self.assertIn("setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv", vf)

    def test_stickman_keeps_full_duration_frames(self) -> None:
        info, cmds, _ = self._run_mocked_batch(
            spec={"template": "kinetic_title", "title": "Animated Sidekick"},
            stickman_style="B5",
            dur_s=3.0,
            fps=30,
        )
        render_evals = [c for c in info["eval_calls"] if isinstance(c[0], str) and "window.renderSpec" in c[0]]
        self.assertEqual(len(render_evals), 93)
        # cmds[1] is the encoding command, cmds[0] is the NVENC check
        # With NVENC available, uses h264_nvenc encoding via image2pipe
        enc_cmd = cmds[1]
        self.assertIn("h264_nvenc", enc_cmd)
        self.assertIn("image2pipe", enc_cmd)
        self.assertIn("pipe:0", enc_cmd)
        vf_idx = enc_cmd.index("-vf") + 1
        vf = enc_cmd[vf_idx]
        # No tpad since full duration frames (93 frames), and no hwupload_cuda
        self.assertNotIn("tpad=", vf)
        self.assertNotIn("hwupload_cuda", vf)
        self.assertIn("setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv", vf)


    def test_gpu_monitor_session_handles_missing_and_failing_nvidia_smi(self) -> None:
        with patch.object(scene_renderer.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi not found")):
            with scene_renderer._gpu_monitor_session(enabled=True):
                pass

        fail_result = SimpleNamespace(returncode=1, stdout="", stderr="nvidia-smi failed")
        with patch.object(scene_renderer.subprocess, "run", return_value=fail_result):
            with scene_renderer._gpu_monitor_session(enabled=True):
                pass


class TestSceneCache(unittest.TestCase):
    def test_version_constant(self) -> None:
        self.assertEqual(scene_renderer.SCENE_RENDERER_VERSION, "canvas-v2")

    def test_cache_hit_skips_subprocesses_and_copies_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            assets_dir = root / "assets"
            cache_dir = root / "cache"
            cache_dir.mkdir(parents=True)
            out_mp4 = assets_dir / "beat_01.mp4"

            raw_spec = {"template": "metric_hero", "title": "Speed", "metric": "10x"}
            validated = scene_renderer.validate_visual_spec(raw_spec)
            key = scene_renderer.compute_scene_cache_key(
                recipe_id="d01_braun_swiss_orange",
                stickman_style="none",
                width=1080,
                height=1920,
                fps=30,
                dur_s=2.5,
                validated_spec=validated,
            )
            cached_file = cache_dir / f"{key}.mp4"
            cached_file.write_bytes(b"CACHED_MP4_BYTES")

            scenes = [
                {
                    "beat_id": 1,
                    "dur_s": 2.5,
                    "visual_spec": raw_spec,
                    "out_mp4": str(out_mp4),
                }
            ]

            with patch.object(scene_renderer.subprocess, "run") as mock_run:
                res = scene_renderer.render_scenes_parallel(
                    scenes=scenes,
                    assets_dir=assets_dir,
                    recipe_id="d01_braun_swiss_orange",
                    stickman_style="none",
                    width=1080,
                    height=1920,
                    fps=30,
                    cache_dir=cache_dir,
                )

            mock_run.assert_not_called()
            self.assertEqual(res, [str(out_mp4)])
            self.assertEqual(out_mp4.read_bytes(), b"CACHED_MP4_BYTES")


class TestWebScrollHardening(unittest.TestCase):
    def test_ssrf_blocks_loopback_private_and_file_schemes(self) -> None:
        blocked = [
            "http://127.0.0.1:8080/",
            "https://127.0.0.1/",
            "https://localhost/admin",
            "file:///etc/passwd",
            "http://example.com/",
            "https://169.254.169.254/latest/meta-data/",
            "https://10.0.0.5/",
            "https://192.168.1.1/",
            "https://[::1]/",
        ]
        for url in blocked:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    web_scroll.validate_scroll_url(url)

    def test_ssrf_blocks_dns_resolving_to_private_ip(self) -> None:
        fake_addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.2.3", 443))]
        with patch.object(web_scroll.socket, "getaddrinfo", return_value=fake_addr):
            with self.assertRaises(ValueError):
                web_scroll.validate_scroll_url("https://rebind.example.com/")

    def test_ssrf_allows_public_https_and_local_with_flag(self) -> None:
        fake_pub = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        with patch.object(web_scroll.socket, "getaddrinfo", return_value=fake_pub):
            self.assertEqual(
                web_scroll.validate_scroll_url("https://example.com/docs"),
                "https://example.com/docs",
            )

        self.assertEqual(
            web_scroll.validate_scroll_url("http://127.0.0.1:8000/", allow_local=True),
            "http://127.0.0.1:8000/",
        )
        with self.assertRaises(ValueError):
            web_scroll.validate_scroll_url("file:///etc/passwd", allow_local=True)

    def test_record_website_scroll_rejects_ssrf_before_launch_and_uses_bt709(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_mp4 = Path(td) / "scroll.mp4"
            with patch.object(web_scroll, "sync_playwright") as mock_pw:
                with self.assertRaises(ValueError):
                    web_scroll.record_website_scroll("http://127.0.0.1:8000", out_mp4)
                mock_pw.assert_not_called()

            mock_page = MagicMock()
            mock_page.screenshot.side_effect = (
                lambda path=None: (Path(path).write_bytes(b"PNG") if path is not None else None) or b"PNG"
            )
            mock_browser = MagicMock()
            mock_browser.new_page.return_value = mock_page
            mock_pw_obj = MagicMock()
            mock_pw_obj.chromium.launch.return_value = mock_browser
            mock_pw_cm = MagicMock()
            mock_pw_cm.__enter__.return_value = mock_pw_obj
            mock_pw_cm.__exit__.return_value = False

            ffmpeg_cmds: list[list[str]] = []

            def fake_run(cmd, check=False, **kwargs):
                ffmpeg_cmds.append(list(cmd))
                Path(cmd[-1]).write_bytes(b"SCROLL_MP4")
                return SimpleNamespace(returncode=0)

            with (
                patch.object(web_scroll, "sync_playwright", return_value=mock_pw_cm),
                patch.object(web_scroll.subprocess, "run", side_effect=fake_run),
            ):
                web_scroll.record_website_scroll(
                    "http://127.0.0.1:8000/",
                    out_mp4,
                    duration_s=0.2,
                    fps=10,
                    allow_local=True,
                )

            self.assertEqual(out_mp4.read_bytes(), b"SCROLL_MP4")
            cmd = ffmpeg_cmds[0]
            self.assertIn("-preset", cmd)
            self.assertEqual(cmd[cmd.index("-preset") + 1], "veryfast")
            self.assertIn("-movflags", cmd)
            self.assertEqual(cmd[cmd.index("-movflags") + 1], "+faststart")
            vf = cmd[cmd.index("-vf") + 1]
            self.assertIn("scale=out_color_matrix=bt709:out_range=tv", vf)
            self.assertIn("setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv", vf)


class TestPlaywrightSmoke(unittest.TestCase):
    def test_real_chromium_one_scene_and_cache_smoke(self) -> None:
        if not (scene_renderer._find_chromium_executable() and shutil.which("ffmpeg")):
            self.skipTest("Chromium or ffmpeg unavailable")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            assets_dir = root / "assets"
            cache_dir = root / "cache"
            out1 = assets_dir / "scene_1.mp4"
            out2 = assets_dir / "scene_2.mp4"
            spec = {"template": "kinetic_title", "title": "Hardened Stage"}

            scene_renderer.render_scenes_parallel(
                scenes=[{"beat_id": 1, "dur_s": 1.0, "visual_spec": spec, "out_mp4": str(out1)}],
                assets_dir=assets_dir,
                recipe_id="d01_braun_swiss_orange",
                stickman_style="none",
                width=640,
                height=360,
                fps=24,
                max_workers=1,
                cache_dir=cache_dir,
            )
            self.assertTrue(out1.is_file())
            self.assertGreater(out1.stat().st_size, 1000)

            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=color_space,color_transfer,color_primaries,color_range,duration",
                    "-of",
                    "json",
                    str(out1),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            stream = json.loads(probe.stdout)["streams"][0]
            self.assertEqual(stream["color_space"], "bt709")
            self.assertEqual(stream["color_transfer"], "bt709")
            self.assertEqual(stream["color_primaries"], "bt709")
            self.assertEqual(stream["color_range"], "tv")
            self.assertAlmostEqual(float(stream["duration"]), 1.0, delta=0.1)

            # Second render with identical params must hit cache with 0 subprocesses
            with patch.object(scene_renderer.subprocess, "run") as mock_run:
                scene_renderer.render_scenes_parallel(
                    scenes=[{"beat_id": 2, "dur_s": 1.0, "visual_spec": spec, "out_mp4": str(out2)}],
                    assets_dir=assets_dir,
                    recipe_id="d01_braun_swiss_orange",
                    stickman_style="none",
                    width=640,
                    height=360,
                    fps=24,
                    max_workers=1,
                    cache_dir=cache_dir,
                )
            mock_run.assert_not_called()
            self.assertEqual(out2.read_bytes(), out1.read_bytes())

    def test_font_face_loads_under_virtual_stage_origin(self) -> None:
        if not scene_renderer._find_chromium_executable():
            self.skipTest("Chromium unavailable")

        pal = scene_renderer.load_palette("d01_braun_swiss_orange")
        html_bytes = scene_renderer._build_template_html(pal, "none", 640, 360).encode("utf-8")
        fonts = {p.name: p.read_bytes() for p in scene_renderer.FONT_FILES.values() if p.is_file()}

        def handle_route(route) -> None:
            url = route.request.url
            if url == scene_renderer.STAGE_HTML_URL:
                route.fulfill(status=200, content_type="text/html; charset=utf-8", body=html_bytes)
                return
            if url.startswith(scene_renderer.STAGE_FONTS_PREFIX):
                fname = url[len(scene_renderer.STAGE_FONTS_PREFIX):].split("?", 1)[0]
                if fname in fonts:
                    route.fulfill(
                        status=200,
                        content_type="font/ttf",
                        headers={"Access-Control-Allow-Origin": "*"},
                        body=fonts[fname],
                    )
                    return
            route.abort()

        with scene_renderer.sync_playwright() as p:
            launch_kwargs = {"headless": True}
            exe = scene_renderer._find_chromium_executable()
            if exe:
                launch_kwargs["executable_path"] = exe
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 640, "height": 360})
            page.route("**/*", handle_route)
            page.goto(scene_renderer.STAGE_HTML_URL, wait_until="load")
            statuses = page.evaluate(
                "async () => { await Promise.all(Array.from(document.fonts).map(f => f.load())); await document.fonts.ready; return Array.from(document.fonts).map(f => f.status); }"
            )
            browser.close()

        self.assertTrue(statuses)
        self.assertTrue(all(st == "loaded" for st in statuses), f"Expected all fonts loaded, got {statuses}")


if __name__ == "__main__":
    unittest.main()
