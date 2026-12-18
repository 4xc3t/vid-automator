#!/usr/bin/env python3
"""Parallel FFmpeg video compositor, kinetic captions, Shorts slicer, and QA contact sheets."""

from __future__ import annotations

import json
import math
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

TOOLS_DIR = Path.home() / ".local/share/youtube-video-tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from audio_tools import get_media_info, run_ffmpeg  # noqa: E402
import subprocess
from render_tools import (  # noqa: E402
    burn_captions,
    extract_qa_sheet,
    generate_ass_captions,
    validate_beats,
)


import shutil
import subprocess

def _detect_nvenc_available() -> bool:
    """Check if NVIDIA NVENC encoder is available on this system."""
    if not shutil.which("ffmpeg"):
        return False
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
    )
    return "h264_nvenc" in result.stdout


def _get_encoder_settings(use_gpu: bool | None = None) -> dict[str, str]:
    """Return encoder settings, auto-detecting GPU availability if use_gpu is None."""
    if use_gpu is None:
        use_gpu = _detect_nvenc_available()

    if use_gpu:
        return {
            "vcodec": "h264_nvenc",
            "preset": "p1",
            "rc": "constqp",
            "qp": "18",
        }
    return {
        "vcodec": "libx264",
        "preset": "veryfast",
        "crf": "17",
    }

# Detect GPU availability at import time
_NVENC_AVAILABLE = _detect_nvenc_available()
_USE_GPU_ENCODING = _NVENC_AVAILABLE
ENC_SETTINGS = _get_encoder_settings(_USE_GPU_ENCODING)

ENC_VCODEC = ENC_SETTINGS["vcodec"]
ENC_PRESET = ENC_SETTINGS.get("preset", "veryfast")
ENC_RC = ENC_SETTINGS.get("rc", "crf")
ENC_QP = ENC_SETTINGS.get("qp", "17")


def _build_encoder_args(use_gpu: bool = False) -> tuple[list[str], bool]:
    """Build encoder args list based on available encoder settings.

    Args:
        use_gpu: If True and NVENC is available, use GPU-accelerated encoding
                 with hwupload_cuda filter. Falls back to CPU encoding on failure.

    Returns:
        Tuple of (args list, use_hwupload filter flag)
    """
    if use_gpu and ENC_VCODEC == "h264_nvenc":
        args = ["-c:v", ENC_VCODEC, "-preset", ENC_PRESET, "-rc", ENC_RC, "-qp", ENC_QP]
        return args, True
    args = ["-c:v", ENC_VCODEC, "-preset", ENC_PRESET]
    if ENC_RC == "constqp" and ENC_QP:
        args.extend(["-rc", ENC_RC, "-qp", ENC_QP])
    else:
        args.extend(["-crf", ENC_QP])
    return args, False


def _even_ceil(value: float) -> int:
    """Round a positive dimension up to the nearest even integer (>= 2)."""
    n = max(2, int(math.ceil(value)))
    return n if n % 2 == 0 else n + 1


def _render_single_segment(
    idx: int,
    beat: dict[str, Any],
    width: int,
    height: int,
    fps: int,
    out_seg: Path,
    base_video: Path | None = None,
) -> tuple[int, Path]:
    start = float(beat["start_s"])
    end = float(beat["end_s"])
    dur = max(0.10, end - start)
    mode = beat["visual_mode"]
    asset = Path(str(beat["asset_path"])) if beat.get("asset_path") else None

    if mode == "facecam":
        if not base_video:
            raise ValueError(f"Beat {idx}: facecam beat requires base_video")
        zoom = max(1.0, float(beat.get("zoom", 1.0)))
        scaled_w = max(width, _even_ceil(width * zoom))
        scaled_h = max(height, _even_ceil(height * zoom))
        vf = (
            f"scale={scaled_w}:{scaled_h}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height}:(iw-{width})/2:(ih-{height})/2,"
            f"setsar=1,fps={fps},format=yuv420p"
        )
        enc_args = _build_encoder_args()
        run_ffmpeg([
            "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(base_video),
            "-an", "-vf", vf, "-t", f"{dur:.3f}",
            *enc_args,
            str(out_seg),
        ])
        return idx, out_seg

    if mode in ("pip_ll", "pip_lr") and base_video and asset and asset.exists():
        pip_size = _even_ceil(min(width, height) * 0.28)
        pad = int(min(width, height) * 0.045)
        x_pos = pad if mode == "pip_ll" else (width - pip_size - pad)
        y_pos = height - pip_size - pad
        hflip = "hflip," if beat.get("pip_hflip") else ""
        r = pip_size / 2.0
        circ = f"format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='if(lte(hypot(X-{r:.1f},Y-{r:.1f}),{r - 2:.1f}),255,0)'"
        is_img = asset.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        bg_in = (
            ["-framerate", str(fps), "-loop", "1", "-t", f"{dur:.3f}", "-i", str(asset)]
            if is_img
            else ["-stream_loop", "-1", "-t", f"{dur:.3f}", "-i", str(asset)]
        )
        fc = (
            f"[0:v]scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1,fps={fps},format=yuv420p[bg];"
            f"[1:v]{hflip}scale={pip_size}:{pip_size}:force_original_aspect_ratio=increase,crop={pip_size}:{pip_size},setsar=1,fps={fps},{circ}[pip];"
            f"[bg][pip]overlay={x_pos}:{y_pos}:shortest=1,setsar=1,fps={fps},format=yuv420p[out]"
        )
        enc_args = _build_encoder_args()
        run_ffmpeg([
            *bg_in, "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(base_video),
            "-filter_complex", fc, "-map", "[out]", "-an", "-t", f"{dur:.3f}",
            *enc_args,
            str(out_seg),
        ])
        return idx, out_seg

    if asset and asset.exists():
        is_img = asset.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        if is_img:
            pre_w = _even_ceil(width * 1.12)
            pre_h = _even_ceil(height * 1.12)
            frames = max(1, int(round(dur * fps)))
            in_args = ["-i", str(asset)]
            vf = (
                f"scale={pre_w}:{pre_h}:force_original_aspect_ratio=increase,"
                f"crop={pre_w}:{pre_h},"
                f"zoompan=z='min(zoom+0.0018,1.10)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={width}x{height}:fps={fps},"
                f"setsar=1,format=yuv420p"
            )
        else:
            # Avoid seeking past clip length; apply subtle offset only if clip is long enough.
            clip_dur = float(get_media_info(asset).get("duration") or 0.0)
            req_offset = float(beat.get("clip_offset_s") or 0.0)
            ss_args = ["-ss", f"{req_offset:.2f}"] if (clip_dur > dur + req_offset + 0.5) else []
            in_args = ["-stream_loop", "-1", *ss_args, "-t", f"{dur:.3f}", "-i", str(asset)]
            vf = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1,fps={fps},format=yuv420p"
        enc_args = _build_encoder_args()
        run_ffmpeg([
            *in_args, "-an", "-vf", vf, "-t", f"{dur:.3f}",
            *enc_args,
            str(out_seg),
        ])
        return idx, out_seg

    raise FileNotFoundError(f"Missing asset_path for beat {idx} (mode={mode}): {asset}")


def compose_video_parallel(
    beats_path: Path,
    audio_path: Path,
    out_mp4: Path,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    base_video: Path | None = None,
    bgm_path: Path | None = None,
    bgm_volume_db: float = -26.0,
    max_beat_sec: float = 4.0,
    max_workers: int = 16,
) -> dict[str, Any]:
    """Validate beats, render every segment in parallel, concatenate, mix SFX/BGM, and write out_mp4."""
    report = validate_beats(beats_path, max_beat_sec=max_beat_sec)
    if not report["valid"]:
        raise ValueError(f"Invalid beats.json: {report['errors']}")
    beats = json.loads(beats_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="yt-par-render-") as tmp_dir:
        tmp = Path(tmp_dir)
        pool_size = max(1, min(int(max_workers), len(beats)))
        rendered: dict[int, Path] = {}

        with ThreadPoolExecutor(max_workers=pool_size) as pool:
            futs = [
                pool.submit(
                    _render_single_segment,
                    idx,
                    beat,
                    width,
                    height,
                    fps,
                    tmp / f"seg_{idx:04d}.mp4",
                    base_video,
                )
                for idx, beat in enumerate(beats)
            ]
            for fut in as_completed(futs):
                seg_idx, seg_path = fut.result()
                rendered[seg_idx] = seg_path

        seg_files = [rendered[i] for i in range(len(beats))]
        concat_txt = tmp / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p}'" for p in seg_files), encoding="utf-8")
        silent_video = tmp / "video_only.mp4"
        run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(silent_video)])

        sfx_inputs: list[str] = []
        sfx_filters: list[str] = []
        next_in_idx = 1
        for beat in beats:
            sfx_p = beat.get("sfx_path")
            if sfx_p and Path(str(sfx_p)).is_file():
                in_idx = next_in_idx
                next_in_idx += 1
                delay_ms = max(0, int(round(float(beat["start_s"]) * 1000)))
                sfx_inputs.extend(["-i", str(sfx_p)])
                sfx_filters.append(
                    f"[{in_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                    f"volume=-16dB,adelay={delay_ms}|{delay_ms}[sfx{in_idx}]"
                )

        has_sfx = bool(sfx_filters)
        has_bgm = bool(bgm_path and bgm_path.is_file())
        audio_inputs = ["-i", str(audio_path), *sfx_inputs]
        fc_parts: list[str] = []
        mix_labels: list[str] = ["[voice]"]

        if has_bgm:
            fc_parts.append("[0:a]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[voice][sc]")
        elif has_sfx:
            fc_parts.append("[0:a]aformat=sample_rates=48000:channel_layouts=stereo[voice]")

        fc_parts.extend(sfx_filters)
        mix_labels.extend(f"[sfx{i}]" for i in range(1, next_in_idx))

        if has_bgm:
            bgm_idx = next_in_idx
            clamped_db = max(-42.0, min(-10.0, float(bgm_volume_db)))
            audio_inputs.extend(["-stream_loop", "-1", "-i", str(bgm_path)])
            fc_parts.append(
                f"[{bgm_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"afade=t=in:ss=0:d=0.6,volume={clamped_db:.1f}dB[bgm_vol]"
            )
            fc_parts.append(
                "[bgm_vol][sc]sidechaincompress=threshold=0.025:ratio=4:attack=15:release=250[bgm]"
            )
            mix_labels.append("[bgm]")

        mixed_wav = tmp / "mixed.wav"
        if not has_sfx and not has_bgm:
            run_ffmpeg([
                "-i", str(audio_path),
                "-af", "aformat=sample_rates=48000:channel_layouts=stereo",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(mixed_wav),
            ])
        else:
            fc_parts.append(
                f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,"
                "alimiter=limit=0.95:level=false[aout]"
            )
            fc = ";".join(fc_parts)
            run_ffmpeg([
                *audio_inputs, "-filter_complex", fc, "-map", "[aout]",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(mixed_wav),
            ])

        vid_dur = float(get_media_info(silent_video).get("duration") or 0.0)
        aud_dur = float(get_media_info(mixed_wav).get("duration") or 0.0)
        if vid_dur <= 0.0 or aud_dur <= 0.0:
            raise RuntimeError(f"Invalid rendered duration: video={vid_dur:.3f}s, audio={aud_dur:.3f}s")

        report["video_duration"] = round(vid_dur, 3)
        report["audio_duration"] = round(aud_dur, 3)
        diff_s = vid_dur - aud_dur
        if abs(diff_s) > 0.75:
            report.setdefault("warnings", []).append(
                f"Video/audio duration mismatch: video={vid_dur:.3f}s vs audio={aud_dur:.3f}s"
            )

        mux_audio = mixed_wav
        if 0.02 < diff_s <= 1.5:
            padded_wav = tmp / "mixed_aligned.wav"
            run_ffmpeg([
                "-i", str(mixed_wav),
                "-af", "apad",
                "-t", f"{vid_dur:.3f}",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(padded_wav),
            ])
            mux_audio = padded_wav

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        run_ffmpeg([
            "-i", str(silent_video), "-i", str(mux_audio),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
            "-movflags", "+faststart", "-shortest", str(out_mp4),
        ])

    return report


__all__ = [
    "burn_captions",
    "compose_video_parallel",
    "extract_qa_sheet",
    "generate_ass_captions",
    "validate_beats",
]
