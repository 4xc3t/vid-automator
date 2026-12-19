#!/usr/bin/env python3
"""Parallel FFmpeg video compositor, kinetic captions, Shorts slicer, and QA contact sheets."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import threading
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


# Consumer NVIDIA GPUs (e.g. RTX 2060) cap concurrent NVENC sessions.
# Gate NVENC behind a semaphore and overflow/fallback to libx264 on CPU.
_NVENC_MAX_SESSIONS = max(1, int(os.environ.get("VIDMAKER_NVENC_MAX_SESSIONS", "3")))
_NVENC_SEMAPHORE = threading.Semaphore(_NVENC_MAX_SESSIONS)
_CPU_ENC_ARGS = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17"]


def _build_encoder_args(use_gpu: bool = False) -> list[str]:
    """Build encoder args list for GPU (NVENC) or CPU (libx264)."""
    if use_gpu and ENC_VCODEC == "h264_nvenc":
        return ["-c:v", ENC_VCODEC, "-preset", ENC_PRESET, "-rc", ENC_RC, "-qp", ENC_QP]
    return list(_CPU_ENC_ARGS)


def _run_ffmpeg_encoded(base_args: list[str], out_seg: Path) -> None:
    """Encode a segment using NVENC when a slot is free, otherwise/on failure use libx264."""
    if _USE_GPU_ENCODING and _NVENC_SEMAPHORE.acquire(blocking=False):
        try:
            run_ffmpeg([*base_args, *_build_encoder_args(use_gpu=True), str(out_seg)])
            return
        except subprocess.CalledProcessError:
            pass
        finally:
            _NVENC_SEMAPHORE.release()
    run_ffmpeg([*base_args, *_CPU_ENC_ARGS, str(out_seg)])


def _even_ceil(value: float) -> int:
    """Round a positive dimension up to the nearest even integer (>= 2)."""
    n = max(2, int(math.ceil(value)))
    return n if n % 2 == 0 else n + 1


def _overlay_coords(pos: str, width: int, height: int, ov_w: int, ov_h: int) -> tuple[int, int]:
    """Compute (x, y) coordinates for an overlay card on the video canvas."""
    pad_x = max(16, int(width * 0.045))
    pad_y = max(24, int(height * 0.06))
    p = (pos or "center_top").strip().lower()
    if p == "top_right":
        return max(0, width - ov_w - pad_x), pad_y
    if p == "top_left":
        return pad_x, pad_y
    if p == "bottom_right":
        return max(0, width - ov_w - pad_x), max(0, height - ov_h - pad_y * 2)
    if p == "bottom_left":
        return pad_x, max(0, height - ov_h - pad_y * 2)
    if p == "center":
        return max(0, (width - ov_w) // 2), max(0, (height - ov_h) // 2)
    # Default: center_top (leaves lower third clear for kinetic captions)
    return max(0, (width - ov_w) // 2), max(pad_y, int(height * 0.14))


def _media_input_args(path: Path, dur: float, fps: int, clip_offset_s: float = 0.0) -> list[str]:
    """Build FFmpeg input args for static images, animated GIFs, or looping video clips."""
    ext = path.suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        return ["-framerate", str(fps), "-loop", "1", "-t", f"{dur:.3f}", "-i", str(path)]
    if ext == ".gif":
        return ["-ignore_loop", "0", "-t", f"{dur:.3f}", "-i", str(path)]
    clip_dur = float(get_media_info(path).get("duration") or 0.0)
    ss_args = ["-ss", f"{clip_offset_s:.2f}"] if (clip_dur > dur + clip_offset_s + 0.5) else []
    return ["-stream_loop", "-1", *ss_args, "-t", f"{dur:.3f}", "-i", str(path)]


def _render_with_overlay(
    base_args: list[str],
    base_label: str,
    base_fc_prefix: str,
    next_in_idx: int,
    overlay_path: Path,
    beat: dict[str, Any],
    width: int,
    height: int,
    fps: int,
    dur: float,
    out_seg: Path,
) -> None:
    """Composite a timed B-roll/meme/GIF overlay card onto a rendered base segment."""
    ov_scale = max(0.25, min(0.85, float(beat.get("overlay_scale") or 0.52)))
    ov_w = _even_ceil(width * ov_scale)
    ov_h = _even_ceil(min(height * 0.55, ov_w * 0.75))
    ov_x, ov_y = _overlay_coords(str(beat.get("overlay_pos") or "center_top"), width, height, ov_w, ov_h)
    t0 = max(0.0, float(beat.get("overlay_offset_s") or 0.0))
    ov_dur = float(beat.get("overlay_dur_s") or dur)
    t1 = min(dur, t0 + max(0.2, ov_dur))

    ov_in = _media_input_args(overlay_path, dur, fps, float(beat.get("clip_offset_s") or 0.0))
    ov_filter = (
        f"[{next_in_idx}:v]scale={ov_w}:{ov_h}:force_original_aspect_ratio=decrease,"
        f"pad=iw+8:ih+8:4:4:color=white@0.85,setsar=1,fps={fps},format=rgba[ov]"
    )
    fc = (
        f"{base_fc_prefix};"
        f"{ov_filter};"
        f"{base_label}[ov]overlay={ov_x}:{ov_y}:enable='between(t,{t0:.3f},{t1:.3f})':eof_action=pass,"
        f"setsar=1,fps={fps},format=yuv420p[out]"
    )
    _run_ffmpeg_encoded([
        *base_args, *ov_in, "-filter_complex", fc, "-map", "[out]", "-an", "-t", f"{dur:.3f}",
    ], out_seg)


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
    ov_asset = Path(str(beat["overlay_asset_path"])) if beat.get("overlay_asset_path") else None
    has_ov = bool(ov_asset and ov_asset.exists())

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
        base_in = ["-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(base_video)]
        if has_ov and ov_asset is not None:
            _render_with_overlay(
                base_args=base_in,
                base_label="[bg]",
                base_fc_prefix=f"[0:v]{vf}[bg]",
                next_in_idx=1,
                overlay_path=ov_asset,
                beat=beat,
                width=width,
                height=height,
                fps=fps,
                dur=dur,
                out_seg=out_seg,
            )
            return idx, out_seg
        _run_ffmpeg_encoded([*base_in, "-an", "-vf", vf, "-t", f"{dur:.3f}"], out_seg)
        return idx, out_seg

    if mode in ("pip_ll", "pip_lr") and base_video and asset and asset.exists():
        pip_size = _even_ceil(min(width, height) * 0.28)
        pad = int(min(width, height) * 0.045)
        x_pos = pad if mode == "pip_ll" else (width - pip_size - pad)
        y_pos = height - pip_size - pad
        hflip = "hflip," if beat.get("pip_hflip") else ""
        r = pip_size / 2.0
        circ = f"format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='if(lte(hypot(X-{r:.1f},Y-{r:.1f}),{r - 2:.1f}),255,0)'"
        bg_in = _media_input_args(asset, dur, fps)
        fc_prefix = (
            f"[0:v]scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1,fps={fps},format=yuv420p[bg];"
            f"[1:v]{hflip}scale={pip_size}:{pip_size}:force_original_aspect_ratio=increase,crop={pip_size}:{pip_size},setsar=1,fps={fps},{circ}[pip];"
            f"[bg][pip]overlay={x_pos}:{y_pos}:shortest=1[basepip]"
        )
        base_in = [*bg_in, "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(base_video)]
        if has_ov and ov_asset is not None:
            _render_with_overlay(
                base_args=base_in,
                base_label="[basepip]",
                base_fc_prefix=fc_prefix,
                next_in_idx=2,
                overlay_path=ov_asset,
                beat=beat,
                width=width,
                height=height,
                fps=fps,
                dur=dur,
                out_seg=out_seg,
            )
            return idx, out_seg
        fc = f"{fc_prefix};[basepip]setsar=1,fps={fps},format=yuv420p[out]"
        _run_ffmpeg_encoded([
            *base_in, "-filter_complex", fc, "-map", "[out]", "-an", "-t", f"{dur:.3f}",
        ], out_seg)
        return idx, out_seg

    if asset and asset.exists():
        is_img = asset.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        is_gif = asset.suffix.lower() == ".gif"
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
        elif is_gif:
            in_args = ["-ignore_loop", "0", "-t", f"{dur:.3f}", "-i", str(asset)]
            vf = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1,fps={fps},format=yuv420p"
        else:
            # Avoid seeking past clip length; apply subtle offset only if clip is long enough.
            clip_dur = float(get_media_info(asset).get("duration") or 0.0)
            req_offset = float(beat.get("clip_offset_s") or 0.0)
            ss_args = ["-ss", f"{req_offset:.2f}"] if (clip_dur > dur + req_offset + 0.5) else []
            in_args = ["-stream_loop", "-1", *ss_args, "-t", f"{dur:.3f}", "-i", str(asset)]
            vf = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1,fps={fps},format=yuv420p"

        if has_ov and ov_asset is not None:
            _render_with_overlay(
                base_args=in_args,
                base_label="[bg]",
                base_fc_prefix=f"[0:v]{vf}[bg]",
                next_in_idx=1,
                overlay_path=ov_asset,
                beat=beat,
                width=width,
                height=height,
                fps=fps,
                dur=dur,
                out_seg=out_seg,
            )
            return idx, out_seg

        _run_ffmpeg_encoded([
            *in_args, "-an", "-vf", vf, "-t", f"{dur:.3f}",
        ], out_seg)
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
