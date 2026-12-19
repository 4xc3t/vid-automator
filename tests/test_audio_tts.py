#!/usr/bin/env python3
"""Unit tests for audio_tools.py and natural_tts.py."""

from __future__ import annotations

import asyncio
import io
import json
import math
import subprocess
import sys
import tempfile
import time
import types
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import numpy as np

TOOLS_DIR = Path.home() / ".local/share/youtube-video-tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import audio_tools  # noqa: E402
import natural_tts  # noqa: E402


def _write_tone_wav(
    path: Path,
    segments: list[tuple[str, float, float]],
    sr: int = 48000,
) -> None:
    """Write a deterministic 48kHz mono PCM WAV from ('tone'|'silence', dur_s, amp) segments."""
    chunks: list[np.ndarray] = []
    for kind, dur_s, amp in segments:
        n = int(round(dur_s * sr))
        if n <= 0:
            continue
        if kind == "tone":
            t = np.arange(n, dtype=np.float32) / sr
            sig = (amp * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
            fade = min(int(0.005 * sr), n // 4)
            if fade > 1:
                sig[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                sig[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            chunks.append(sig)
        else:
            chunks.append(np.zeros(n, dtype=np.float32))
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    f32 = path.with_suffix(".f32")
    audio.tofile(f32)
    try:
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", str(f32),
                "-c:a", "pcm_s16le", str(path),
            ],
            check=True,
        )
    finally:
        f32.unlink(missing_ok=True)


def _wav_to_mp3_bytes(wav_path: Path) -> bytes:
    mp3_path = wav_path.with_suffix(".mp3")
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(wav_path), "-c:a", "libmp3lame", "-b:a", "128k", str(mp3_path),
        ],
        check=True,
    )
    try:
        return mp3_path.read_bytes()
    finally:
        mp3_path.unlink(missing_ok=True)


def _measure_active_regions(wav_path: Path, threshold_ratio: float = 0.2) -> list[tuple[float, float]]:
    """Return active (non-silent) [start_s, end_s] spans in a WAV using 10ms RMS frames."""
    f32 = wav_path.with_suffix(".probe.f32")
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(wav_path), "-ac", "1", "-ar", "48000", "-f", "f32le", str(f32),
        ],
        check=True,
    )
    try:
        samples = np.fromfile(f32, dtype=np.float32)
    finally:
        f32.unlink(missing_ok=True)
    step = 480  # 10ms
    n_frames = len(samples) // step
    frames = samples[: n_frames * step].reshape(n_frames, step)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(np.max(rms)) if len(rms) else 0.0
    active = rms > (peak * threshold_ratio)
    regions: list[tuple[float, float]] = []
    start: int | None = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            regions.append((start * 0.01, i * 0.01))
            start = None
    if start is not None:
        regions.append((start * 0.01, n_frames * 0.01))
    return regions


class TestRunFfmpegAndValidation(unittest.TestCase):
    def test_run_ffmpeg_includes_nostdin(self) -> None:
        with mock.patch("audio_tools.subprocess.run") as m_run:
            audio_tools.run_ffmpeg(["-i", "in.wav", "out.wav"])
        m_run.assert_called_once()
        cmd = m_run.call_args[0][0]
        self.assertEqual(cmd[0], "ffmpeg")
        self.assertIn("-nostdin", cmd)

    def test_validate_audio_file_accepts_valid_wav_and_mp3(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            wav_p = p / "ok.wav"
            _write_tone_wav(wav_p, [("tone", 0.3, 0.25)])
            info_wav = audio_tools.validate_audio_file(wav_p)
            self.assertTrue(info_wav["valid"])
            self.assertGreater(float(info_wav["duration"]), 0.2)

            mp3_p = p / "ok.mp3"
            mp3_p.write_bytes(_wav_to_mp3_bytes(wav_p))
            info_mp3 = audio_tools.validate_audio_file(mp3_p)
            self.assertTrue(info_mp3["valid"])
            self.assertGreater(float(info_mp3["duration"]), 0.2)

    def test_validate_audio_file_rejects_empty_and_header_only_wav(self) -> None:
        import wave

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            empty = p / "empty.wav"
            empty.write_bytes(b"")
            with self.assertRaises(ValueError):
                audio_tools.validate_audio_file(empty)

            header_only = p / "header_only.wav"
            with wave.open(str(header_only), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(48000)
                w.writeframes(b"")
            with self.assertRaises(ValueError):
                audio_tools.validate_audio_file(header_only)

    def test_validate_audio_file_rejects_oversized_and_corrupt_and_playlist(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            wav_p = p / "ok.wav"
            _write_tone_wav(wav_p, [("tone", 0.2, 0.2)])
            with self.assertRaises(ValueError):
                audio_tools.validate_audio_file(wav_p, max_bytes=128)

            bad_mp3 = p / "corrupt.mp3"
            bad_mp3.write_bytes(b"not valid mp3 audio data " * 30)
            with self.assertRaises(ValueError):
                audio_tools.validate_audio_file(bad_mp3)

            playlist = p / "evil.m3u8"
            playlist.write_text("#EXTM3U\n#EXTINF:1,\n/etc/passwd\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                audio_tools.validate_audio_file(playlist)


class TestAttachScriptPunctuation(unittest.TestCase):
    def test_unicode_nfc_and_punctuation_restoration(self) -> None:
        words = [
            {"word": "Cafe\u0301", "start": 0.0, "end": 0.4},
            {"word": "re\u0301sume\u0301", "start": 0.45, "end": 0.9},
            {"word": "こんにちは", "start": 1.0, "end": 1.5},
            {"word": "世界", "start": 1.55, "end": 2.0},
        ]
        script = "Café, résumé! こんにちは、世界！"
        out = audio_tools.attach_script_punctuation(words, script)
        self.assertEqual([w["word"] for w in out], ["Café,", "résumé!", "こんにちは、", "世界！"])

    def test_repairs_whisper_technical_misspellings_with_trailing_punctuation(self) -> None:
        words = [
            {"word": "Use", "start": 0.0, "end": 0.2},
            {"word": "Kuberneties", "start": 0.25, "end": 0.7},
            {"word": "Dokker", "start": 0.75, "end": 1.1},
            {"word": "and", "start": 1.15, "end": 1.3},
            {"word": "Fastapee", "start": 1.35, "end": 1.8},
        ]
        script = "Use Kubernetes, Docker, and FastAPI."
        out = audio_tools.attach_script_punctuation(words, script)
        self.assertEqual(
            [w["word"] for w in out],
            ["Use", "Kubernetes,", "Docker,", "and", "FastAPI."],
        )

    def test_does_not_overwrite_low_similarity_word_but_transfers_terminal_punct(self) -> None:
        words = [
            {"word": "I", "start": 0.0, "end": 0.1},
            {"word": "saw", "start": 0.15, "end": 0.35},
            {"word": "ten", "start": 0.4, "end": 0.7},
        ]
        script = "I saw 10."
        out = audio_tools.attach_script_punctuation(words, script)
        self.assertEqual([w["word"] for w in out], ["I", "saw", "ten."])


class TestWhisperModelCache(unittest.TestCase):
    def test_transcribe_local_caches_model_instances_by_tuple_key(self) -> None:
        fake_seg = types.SimpleNamespace(
            text="hello",
            start=0.0,
            end=0.4,
            words=[types.SimpleNamespace(word="hello", start=0.0, end=0.4)],
        )
        fake_model = mock.MagicMock()
        fake_model.transcribe.return_value = ([fake_seg], None)
        fake_fw = types.SimpleNamespace(WhisperModel=mock.MagicMock(return_value=fake_model))

        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "sample.wav"
            _write_tone_wav(wav_p, [("tone", 0.2, 0.2)])
            with (
                mock.patch.dict(sys.modules, {"faster_whisper": fake_fw}),
                mock.patch.dict(audio_tools._WHISPER_MODEL_CACHE, {}, clear=True),
                mock.patch.object(audio_tools, "_detect_whisper_cuda", return_value=False),
            ):
                r1 = audio_tools._transcribe_local(wav_p, model_size="base")
                r2 = audio_tools._transcribe_local(wav_p, model_size="base")
                r3 = audio_tools._transcribe_local(wav_p, model_size="small")

        self.assertEqual(r1["words"][0]["word"], "hello")
        self.assertEqual(r2["words"][0]["word"], "hello")
        self.assertEqual(r3["words"][0]["word"], "hello")
        self.assertEqual(fake_fw.WhisperModel.call_count, 2)
        fake_fw.WhisperModel.assert_any_call("base", device="cpu", compute_type="int8")
        fake_fw.WhisperModel.assert_any_call("small", device="cpu", compute_type="int8")


class TestTimelineRemapAndProtectedPauses(unittest.TestCase):
    def test_remap_words_timeline_handles_trim_compression_and_splits(self) -> None:
        segments = [
            (0.20, 1.20, 0.00, 1.00),  # 0.20s leading silence trimmed
            (2.00, 3.50, 1.12, 2.62),  # 0.80s gap compressed to 0.12s
        ]
        words = [
            {"word": "Hello,", "start": 0.25, "end": 0.70, "extra": 1},
            {"word": "world.", "start": 2.05, "end": 2.55},
        ]
        remapped = audio_tools.remap_words_timeline(words, segments, new_duration_s=2.65)
        self.assertAlmostEqual(remapped[0]["start"], 0.05, places=3)
        self.assertAlmostEqual(remapped[0]["end"], 0.50, places=3)
        self.assertEqual(remapped[0]["extra"], 1)
        self.assertAlmostEqual(remapped[1]["start"], 1.17, places=3)
        self.assertAlmostEqual(remapped[1]["end"], 1.67, places=3)

        # Zero-width input split (synthetic pause insertion)
        split_segments = [(0.0, 0.5, 0.0, 0.5), (0.5, 1.0, 0.85, 1.35)]
        split_words = [
            {"word": "Wait", "start": 0.1, "end": 0.5},
            {"word": "now.", "start": 0.5, "end": 0.9},
        ]
        split_remapped = audio_tools.remap_words_timeline(split_words, split_segments, new_duration_s=1.38)
        self.assertAlmostEqual(split_remapped[0]["end"], 0.5, places=3)
        self.assertAlmostEqual(split_remapped[1]["start"], 0.85, places=3)
        self.assertAlmostEqual(split_remapped[1]["end"], 1.25, places=3)

    def test_shape_pauses_and_master_timeline_matches_real_audio_energy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            in_wav = p / "in.wav"
            out_wav = p / "out.wav"
            # 0.30s leading silence, 0.50s tone1, 0.80s gap, 0.50s tone2, 0.40s trailing silence
            _write_tone_wav(
                in_wav,
                [
                    ("silence", 0.30, 0.0),
                    ("tone", 0.50, 0.25),
                    ("silence", 0.80, 0.0),
                    ("tone", 0.50, 0.25),
                    ("silence", 0.40, 0.0),
                ],
            )
            words = [
                {"word": "First,", "start": 0.30, "end": 0.80},
                {"word": "second.", "start": 1.60, "end": 2.10},
            ]
            stats = audio_tools.shape_pauses_and_master(
                in_wav,
                out_wav,
                words=words,
                comma_ms=120,
                period_ms=185,
                other_max_ms=85,
                tail_pad_ms=30,
            )
            self.assertIn("timeline_segments", stats)
            remapped = audio_tools.remap_words_timeline(
                words,
                stats["timeline_segments"],
                float(stats["duration"]),
            )
            active = _measure_active_regions(out_wav)
            self.assertEqual(len(active), 2)
            # First word remapped position matches first active tone within 25ms
            self.assertAlmostEqual(remapped[0]["start"], active[0][0], delta=0.025)
            self.assertAlmostEqual(remapped[0]["end"], active[0][1], delta=0.025)
            # Second word remapped position matches second active tone within 25ms
            self.assertAlmostEqual(remapped[1]["start"], active[1][0], delta=0.025)
            self.assertAlmostEqual(remapped[1]["end"], active[1][1], delta=0.025)
            # Comma gap shaped to ~120ms (not 800ms)
            self.assertAlmostEqual(active[1][0] - active[0][1], 0.12, delta=0.03)

    def test_protected_pause_markers_prevent_crushing_dramatic_pause(self) -> None:
        words = [
            {"word": "Wait.", "start": 0.1, "end": 0.5},
            {"word": "Comma,", "start": 2.0, "end": 2.4},
            {"word": "done.", "start": 3.0, "end": 3.4},
        ]
        # Direct _classify_gap_target_ms check
        self.assertAlmostEqual(
            audio_tools._classify_gap_target_ms(
                0.5, words, 120, 185, 85, 1500.0, protected_pause_markers=[(0, 1.5)]
            ),
            1500.0,
        )
        self.assertAlmostEqual(
            audio_tools._classify_gap_target_ms(
                2.4, words, 120, 185, 85, 600.0, protected_pause_markers=[(0, 1.5)]
            ),
            120.0,
        )

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            in_wav = p / "in.wav"
            out_wav = p / "out.wav"
            _write_tone_wav(
                in_wav,
                [
                    ("silence", 0.10, 0.0),
                    ("tone", 0.40, 0.25),
                    ("silence", 1.50, 0.0),
                    ("tone", 0.40, 0.25),
                    ("silence", 0.60, 0.0),
                    ("tone", 0.40, 0.25),
                ],
            )
            stats = audio_tools.shape_pauses_and_master(
                in_wav,
                out_wav,
                words=words,
                comma_ms=120,
                period_ms=185,
                other_max_ms=85,
                tail_pad_ms=30,
                protected_pause_markers=[(0, 1.5)],
            )
            active = _measure_active_regions(out_wav)
            self.assertEqual(len(active), 3)
            # First gap protected at ~1.50s (not crushed to 185ms)
            self.assertAlmostEqual(active[1][0] - active[0][1], 1.50, delta=0.04)
            # Second gap (unprotected comma) compressed to ~120ms
            self.assertAlmostEqual(active[2][0] - active[1][1], 0.12, delta=0.04)
            self.assertGreaterEqual(int(stats.get("protected_gaps", 0)), 1)

    def test_protected_pause_marker_inserts_short_gap_even_when_unpunctuated_continuous_audio(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            in_wav = p / "continuous.wav"
            out_wav = p / "out.wav"
            _write_tone_wav(in_wav, [("tone", 1.0, 0.25)])
            words = [
                {"word": "First", "start": 0.0, "end": 0.45},
                {"word": "second", "start": 0.45, "end": 1.0},
            ]
            stats = audio_tools.shape_pauses_and_master(
                in_wav,
                out_wav,
                words=words,
                tail_pad_ms=30,
                protected_pause_markers=[(0, 0.35)],
            )
            active = _measure_active_regions(out_wav)
            self.assertEqual(len(active), 2)
            self.assertAlmostEqual(active[1][0] - active[0][1], 0.35, delta=0.05)
            self.assertGreater(float(stats["duration"]), 1.30)


class TestPauseTagParsingAndStripping(unittest.TestCase):
    def test_parse_script_with_pauses_handles_units_clamping_and_invalid(self) -> None:
        script = (
            "Start here [pause: 1.5s] mid [pause: 500ms] tiny [pause: 10ms] "
            "huge [pause: 25s] bad [pause: -2s] zero [pause: 0s] word [paused] [pause: nope] end [pause]."
        )
        segs = natural_tts.parse_script_with_pauses(script)
        pauses = [val for kind, val in segs if kind == "pause"]
        self.assertEqual(pauses, [1.5, 0.5, 0.1, 10.0, 1.0])

        cleaned = natural_tts.remove_pause_tags(script)
        self.assertNotIn("1.5s", cleaned)
        self.assertNotIn("500ms", cleaned)
        self.assertNotIn("-2s", cleaned)
        self.assertNotIn("nope", cleaned)
        self.assertIn("[paused]", cleaned)
        self.assertIn("Start here", cleaned)


class TestCloudTtsHardening(unittest.TestCase):
    def test_elevenlabs_rejects_path_traversal_and_invalid_voice_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_wav = Path(td) / "out.wav"
            bad_ids = ["../admin", "foo/bar", "abc?key=1", "abc#frag", ".", "..", "", "x" * 81, "bad voice"]
            with mock.patch("natural_tts.urllib.request.urlopen") as m_open:
                for vid in bad_ids:
                    with self.subTest(voice_id=vid):
                        with self.assertRaises(ValueError):
                            natural_tts._synth_elevenlabs("Hello", out_wav, vid, 1.0)
            m_open.assert_not_called()

    def test_cloud_tts_retries_connect_timeout_429_5xx_and_never_retries_read_timeout(self) -> None:
        class _Resp:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def read(self) -> bytes:
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as td:
            out_wav = Path(td) / "out.wav"

            # 1. ConnectTimeout (URLError wrapping TimeoutError) -> retries & succeeds
            with (
                mock.patch.dict("os.environ", {"ELEVENLABS_API_KEY": "el-secret-123"}),
                mock.patch(
                    "natural_tts.urllib.request.urlopen",
                    side_effect=[
                        urllib.error.URLError(TimeoutError("connect timed out")),
                        _Resp(b"WAVDATA" * 20),
                    ],
                ) as m_open,
            ):
                natural_tts._synth_elevenlabs("Hello", out_wav, "21m00Tcm4TlvDq8ikWAM", 1.1)
                self.assertEqual(m_open.call_count, 2)
                self.assertEqual(out_wav.read_bytes(), b"WAVDATA" * 20)

            # 2. HTTP 429 & 503 -> retries & succeeds
            err_429 = urllib.error.HTTPError("https://api.openai.com/v1/audio/speech", 429, "Too Many", {}, io.BytesIO(b"rate limit"))
            err_503 = urllib.error.HTTPError("https://api.openai.com/v1/audio/speech", 503, "Unavailable", {}, io.BytesIO(b"busy"))
            with (
                mock.patch.dict("os.environ", {"OPENAI_API_KEY": "sk-openai-secret-999"}),
                mock.patch(
                    "natural_tts.urllib.request.urlopen",
                    side_effect=[err_429, err_503, _Resp(b"OPENAI_WAV")],
                ) as m_open,
            ):
                natural_tts._synth_openai("Hello", out_wav, "alloy", 1.15, "Warm")
                self.assertEqual(m_open.call_count, 3)

            # 3. HTTP 401 -> NO retry
            err_401 = urllib.error.HTTPError("https://api.openai.com/v1/audio/speech", 401, "Unauthorized", {}, io.BytesIO(b"bad key"))
            with (
                mock.patch.dict("os.environ", {"OPENAI_API_KEY": "sk-openai-secret-999"}),
                mock.patch("natural_tts.urllib.request.urlopen", side_effect=err_401) as m_open,
            ):
                with self.assertRaises(urllib.error.HTTPError):
                    natural_tts._synth_openai("Hello", out_wav, "alloy", 1.15, "Warm")
                self.assertEqual(m_open.call_count, 1)

            # 4. ReadTimeout (bare TimeoutError from getresponse/read after body sent) -> NEVER retry on billed APIs
            for label, fn in [
                ("gemini", lambda: natural_tts._synth_omniroute_gemini("Hi", out_wav, "Kore", 1.15, "inst", "m")),
                ("elevenlabs", lambda: natural_tts._synth_elevenlabs("Hi", out_wav, "21m00Tcm4TlvDq8ikWAM", 1.1)),
                ("openai", lambda: natural_tts._synth_openai("Hi", out_wav, "alloy", 1.15, "inst")),
            ]:
                with (
                    self.subTest(provider=label),
                    mock.patch.dict("os.environ", {"ELEVENLABS_API_KEY": "el-1", "OPENAI_API_KEY": "sk-1"}),
                    mock.patch("natural_tts.load_omniroute_config", return_value=("http://127.0.0.1:20128", "omni-secret-xyz")),
                    mock.patch("natural_tts.urllib.request.urlopen", side_effect=TimeoutError("read timed out")) as m_open,
                ):
                    with self.assertRaises(TimeoutError):
                        fn()
                    self.assertEqual(m_open.call_count, 1)

    def test_cloud_tts_redacts_tokens_from_errors_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_wav = Path(td) / "out.wav"
            secret = "sk-verysecret-token-987654321"
            err = urllib.error.HTTPError(
                "https://api.openai.com/v1/audio/speech",
                401,
                f"Invalid Bearer {secret}",
                {},
                io.BytesIO(f"bad token {secret}".encode()),
            )
            with (
                mock.patch.dict("os.environ", {"OPENAI_API_KEY": secret}),
                mock.patch("natural_tts.urllib.request.urlopen", side_effect=err),
                self.assertLogs(natural_tts.logger, level="WARNING") as cm,
            ):
                with self.assertRaises(Exception) as ctx:
                    natural_tts._synth_openai("Hello", out_wav, "alloy", 1.1, "Warm")
            self.assertNotIn(secret, str(ctx.exception))
            self.assertNotIn(secret, "\n".join(cm.output))


class TestEdgeTtsHardening(unittest.TestCase):
    def test_edge_rate_formatting_and_clamping(self) -> None:
        self.assertEqual(natural_tts._edge_rate_percent(1.0), "+0%")
        self.assertEqual(natural_tts._edge_rate_percent(1.004), "+0%")
        self.assertEqual(natural_tts._edge_rate_percent(0.997), "+0%")
        self.assertEqual(natural_tts._edge_rate_percent(1.15), "+15%")
        self.assertEqual(natural_tts._edge_rate_percent(0.85), "-15%")
        self.assertEqual(natural_tts._edge_rate_percent(0.0), "+0%")
        self.assertEqual(natural_tts._edge_rate_percent(-2.0), "+0%")
        self.assertEqual(natural_tts._edge_rate_percent(float("nan")), "+0%")
        self.assertEqual(natural_tts._edge_rate_percent(float("inf")), "+0%")

    def test_edge_idle_timeout_retry_word_boundary_and_atomic_write(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ref_wav = p / "ref.wav"
            _write_tone_wav(ref_wav, [("tone", 0.35, 0.25)])
            mp3_bytes = _wav_to_mp3_bytes(ref_wav)
            out_wav = p / "edge_out.wav"

            attempts = {"n": 0}
            seen_rates: list[str] = []

            class FakeCommunicate:
                def __init__(self, text, voice, rate="+0%", boundary="WordBoundary", **_kw):
                    seen_rates.append(rate)
                    attempts["n"] += 1
                    self.attempt = attempts["n"]

                async def stream(self):
                    if self.attempt == 1:
                        await asyncio.sleep(0.5)  # Exceeds idle_timeout_s=0.12
                    yield {"type": "WordBoundary", "offset": 100_000, "duration": 2_000_000, "text": "Hello"}
                    yield {"type": "audio", "data": mp3_bytes}

            cues: list[dict[str, object]] = []
            with mock.patch("edge_tts.Communicate", FakeCommunicate):
                natural_tts._synth_edge(
                    "Hello",
                    out_wav,
                    "en-US-AndrewMultilingualNeural",
                    1.004,
                    idle_timeout_s=0.12,
                    total_timeout_s=5.0,
                    cues_out=cues,
                )

            self.assertEqual(attempts["n"], 2)
            self.assertEqual(seen_rates, ["+0%", "+0%"])
            self.assertTrue(out_wav.is_file())
            self.assertGreater(out_wav.stat().st_size, 1000)
            self.assertEqual(len(cues), 1)
            self.assertEqual(cues[0]["word"], "Hello")
            self.assertAlmostEqual(float(cues[0]["start"]), 0.01, places=3)

    def test_edge_total_timeout_aborts_boundary_keepalive_stream(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_wav = Path(td) / "out.wav"

            class EndlessBoundaryCommunicate:
                def __init__(self, text, voice, rate="+0%", **_kw):
                    pass

                async def stream(self):
                    for _ in range(50):
                        await asyncio.sleep(0.03)
                        yield {"type": "WordBoundary", "offset": 0, "duration": 1000, "text": "tick"}

            with mock.patch("edge_tts.Communicate", EndlessBoundaryCommunicate):
                with self.assertRaises(RuntimeError) as ctx:
                    natural_tts._synth_edge(
                        "Hello",
                        out_wav,
                        "en-US-AndrewMultilingualNeural",
                        1.15,
                        idle_timeout_s=0.5,
                        total_timeout_s=0.10,
                    )
            self.assertIn("overall limit", str(ctx.exception).lower())

    def test_edge_rejects_corrupt_mp3_before_ffmpeg_decode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_wav = Path(td) / "out.wav"

            class CorruptCommunicate:
                def __init__(self, text, voice, rate="+0%", **_kw):
                    pass

                def stream_sync(self):
                    yield {"type": "audio", "data": b"not-an-mp3-stream" * 50}

            with (
                mock.patch("edge_tts.Communicate", CorruptCommunicate),
                mock.patch("natural_tts.run_ffmpeg") as m_ffmpeg,
            ):
                with self.assertRaises(RuntimeError):
                    natural_tts._synth_edge("Hello", out_wav, "en-US-AndrewMultilingualNeural", 1.15)
            m_ffmpeg.assert_not_called()
            self.assertFalse(out_wav.exists())


class TestSynthesizeNarrationIntegration(unittest.TestCase):
    def test_single_transcription_and_remap_no_double_whisper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "audio"

            def fake_gemini(text, out_raw, voice, speed, instructions, model):
                _write_tone_wav(
                    out_raw,
                    [
                        ("silence", 0.25, 0.0),
                        ("tone", 0.40, 0.25),
                        ("silence", 0.70, 0.0),
                        ("tone", 0.40, 0.25),
                    ],
                )

            transcribe_calls: list[dict[str, object]] = []

            def fake_transcribe(audio_path, out_json, method="auto", model_size="base", language=None, initial_prompt=None):
                transcribe_calls.append({"path": Path(audio_path), "prompt": initial_prompt})
                res = {
                    "text": "Hello Kuberneties",
                    "words": [
                        {"word": "Hello", "start": 0.25, "end": 0.65},
                        {"word": "Kuberneties", "start": 1.35, "end": 1.75},
                    ],
                    "segments": [{"text": "Hello Kuberneties", "start": 0.25, "end": 1.75}],
                    "backend": "mock-whisper",
                    "duration": float(audio_tools.get_media_info(audio_path)["duration"]),
                }
                Path(out_json).parent.mkdir(parents=True, exist_ok=True)
                Path(out_json).write_text(json.dumps(res), encoding="utf-8")
                return res

            with (
                mock.patch("natural_tts._synth_omniroute_gemini", side_effect=fake_gemini),
                mock.patch("natural_tts.transcribe_words", side_effect=fake_transcribe),
            ):
                result = natural_tts.synthesize_narration(
                    text="Hello, Kubernetes.",
                    out_dir=out_dir,
                    provider="gemini",
                    comma_ms=120,
                    period_ms=185,
                )

            # Exactly ONE transcription call (no double Whisper!)
            self.assertEqual(len(transcribe_calls), 1)
            self.assertEqual(transcribe_calls[0]["prompt"], "Hello, Kubernetes.")
            words_data = json.loads((out_dir / "words.json").read_text(encoding="utf-8"))
            words = words_data["words"]
            self.assertEqual([w["word"] for w in words], ["Hello,", "Kubernetes."])
            # Leading 0.25s silence trimmed -> word 0 starts near 0.012s; 0.70s gap compressed to 0.120s
            active = _measure_active_regions(out_dir / "narration.wav")
            self.assertEqual(len(active), 2)
            self.assertAlmostEqual(words[0]["start"], active[0][0], delta=0.025)
            self.assertAlmostEqual(words[1]["start"], active[1][0], delta=0.025)
            self.assertEqual(result["word_count"], 2)

    def test_falls_back_to_transcribe_narration_once_when_raw_words_empty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "audio"

            def fake_gemini(text, out_raw, voice, speed, instructions, model):
                _write_tone_wav(out_raw, [("tone", 0.5, 0.25)])

            call_paths: list[str] = []

            def fake_transcribe(audio_path, out_json, **kwargs):
                call_paths.append(Path(audio_path).name)
                if len(call_paths) == 1:
                    res = {"text": "", "words": [], "segments": [], "backend": "mock", "duration": 0.5}
                else:
                    res = {
                        "text": "Hello",
                        "words": [{"word": "Hello", "start": 0.0, "end": 0.4}],
                        "segments": [],
                        "backend": "mock",
                        "duration": 0.5,
                    }
                Path(out_json).write_text(json.dumps(res), encoding="utf-8")
                return res

            with (
                mock.patch("natural_tts._synth_omniroute_gemini", side_effect=fake_gemini),
                mock.patch("natural_tts.transcribe_words", side_effect=fake_transcribe),
            ):
                res = natural_tts.synthesize_narration(text="Hello.", out_dir=out_dir, provider="gemini")

            self.assertEqual(call_paths, ["raw.wav", "narration.wav"])
            self.assertEqual(res["word_count"], 1)

    def test_edge_word_boundary_fallback_when_whisper_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "audio"

            def fake_edge(text, out_raw, voice, speed, cues_out=None, **_kw):
                _write_tone_wav(out_raw, [("tone", 0.4, 0.25), ("silence", 0.5, 0.0), ("tone", 0.4, 0.25)])
                if cues_out is not None:
                    cues_out.extend([
                        {"word": "First", "start": 0.0, "end": 0.4},
                        {"word": "second", "start": 0.9, "end": 1.3},
                    ])

            with (
                mock.patch("natural_tts._synth_edge", side_effect=fake_edge),
                mock.patch("natural_tts.transcribe_words", side_effect=RuntimeError("whisper unavailable")),
            ):
                res = natural_tts.synthesize_narration(text="First, second.", out_dir=out_dir, provider="edge")

            words_data = json.loads((out_dir / "words.json").read_text(encoding="utf-8"))
            self.assertEqual(words_data["backend"], "edge-tts:WordBoundary")
            self.assertEqual([w["word"] for w in words_data["words"]], ["First,", "second."])
            self.assertAlmostEqual(words_data["words"][1]["start"] - words_data["words"][0]["end"], 0.12, delta=0.03)
            self.assertEqual(res["word_count"], 2)

    def test_synthesize_narration_logs_fallback_and_strips_stitched_pause_tags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "audio"
            spoken_texts: list[str] = []

            def fake_edge(text, out_raw, voice, speed, cues_out=None, **_kw):
                spoken_texts.append(text)
                _write_tone_wav(out_raw, [("tone", 0.35, 0.25)])
                if cues_out is not None:
                    for idx, tok in enumerate(text.split()):
                        cues_out.append({"word": tok, "start": 0.05 + idx * 0.15, "end": 0.18 + idx * 0.15})

            with (
                mock.patch.dict("os.environ", {"ELEVENLABS_API_KEY": "", "OPENAI_API_KEY": ""}, clear=False),
                mock.patch("natural_tts._synth_omniroute_gemini", side_effect=RuntimeError("gemini down tok_xyz")),
                mock.patch("natural_tts._synth_kokoro", side_effect=RuntimeError("kokoro unavailable")),
                mock.patch("natural_tts._synth_edge", side_effect=fake_edge),
                mock.patch("natural_tts.transcribe_words", side_effect=RuntimeError("no whisper")),
                mock.patch("natural_tts.load_omniroute_config", return_value=("http://127.0.0.1:20128", "tok_xyz")),
                self.assertLogs(natural_tts.logger, level="INFO") as cm,
            ):
                res = natural_tts.synthesize_narration(
                    text="Wait here. [pause: 1.5s] Big reveal.",
                    out_dir=out_dir,
                    provider="auto",
                )

            self.assertEqual(res["provider"], "edge")
            self.assertEqual(spoken_texts, ["Wait here.", "Big reveal."])
            log_text = "\n".join(cm.output)
            self.assertIn("gemini", log_text)
            self.assertIn("edge", log_text)
            self.assertNotIn("tok_xyz", log_text)

            active = _measure_active_regions(out_dir / "narration.wav")
            self.assertEqual(len(active), 2)
            # Dramatic 1.5s pause preserved between the two spoken segments
            self.assertAlmostEqual(active[1][0] - active[0][1], 1.50, delta=0.06)

    def test_synthesize_narration_preserves_short_inline_pause_tag_via_protected_marker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "audio"
            spoken_texts: list[str] = []

            def fake_gemini(text, out_raw, voice, speed, instructions, model):
                spoken_texts.append(text)
                _write_tone_wav(out_raw, [("tone", 1.0, 0.25)])

            def fake_transcribe(audio_path, out_json, **kwargs):
                res = {
                    "text": "Wait now please",
                    "words": [
                        {"word": "Wait", "start": 0.0, "end": 0.35},
                        {"word": "now", "start": 0.35, "end": 0.65},
                        {"word": "please", "start": 0.65, "end": 1.0},
                    ],
                    "segments": [],
                    "backend": "mock",
                    "duration": 1.0,
                }
                Path(out_json).write_text(json.dumps(res), encoding="utf-8")
                return res

            with (
                mock.patch("natural_tts._synth_omniroute_gemini", side_effect=fake_gemini),
                mock.patch("natural_tts.transcribe_words", side_effect=fake_transcribe),
            ):
                res = natural_tts.synthesize_narration(
                    text="Wait [pause: 300ms] now please.",
                    out_dir=out_dir,
                    provider="gemini",
                )

            # < 0.5s pause kept in a single TTS call with tag stripped
            self.assertEqual(spoken_texts, ["Wait now please."])
            active = _measure_active_regions(out_dir / "narration.wav")
            self.assertEqual(len(active), 2)
            self.assertAlmostEqual(active[1][0] - active[0][1], 0.30, delta=0.05)
            words = json.loads((out_dir / "words.json").read_text(encoding="utf-8"))["words"]
            self.assertEqual([w["word"] for w in words], ["Wait", "now", "please."])
            self.assertAlmostEqual(words[1]["start"] - words[0]["end"], 0.30, delta=0.05)
            self.assertGreater(float(res["duration"]), 1.25)


if __name__ == "__main__":
    unittest.main()
