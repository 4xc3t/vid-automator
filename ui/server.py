#!/usr/bin/env python3
"""Localhost FastAPI control center for the Multi-Channel YouTube Production System."""

from __future__ import annotations

import csv
import json
import re
import shutil
import sys
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path.home() / ".local/share/youtube-video-tools"
EVAL_SCRIPT_DIR = Path.home() / ".agents/skills/script-fact-check-and-eval/scripts"
STYLES_DIR = Path.home() / "Downloads/AI Video Edit - Assets/Styles folder used in the video"

for p in (ROOT_DIR, TOOLS_DIR, EVAL_SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import audio_tools  # noqa: E402
import broll_engine  # noqa: E402
import channel_manager as cm  # noqa: E402
import eval_metrics  # noqa: E402
import natural_tts  # noqa: E402
import omniroute_client as oc  # noqa: E402
import workflow_engine as wf  # noqa: E402

app = FastAPI(title="VidMaker Multi-Channel Studio", version="2.0.0")
UI_DIR = Path(__file__).resolve().parent
RUN_LOCKS: dict[str, threading.Lock] = {}
_ALLOWED_BGM_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}


def _safe_under(base: Path, target: Path) -> Path:
    resolved_base = base.resolve()
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise HTTPException(status_code=403, detail="Path outside allowed workspace")
    return resolved_target


def _ensure_channel(slug: str) -> dict[str, Any]:
    _safe_under(cm.CHANNELS_DIR, cm.CHANNELS_DIR / slug)
    try:
        return cm.get_channel(slug)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _run_dir(slug: str, run_id: str) -> Path:
    rdir = _safe_under(cm.CHANNELS_DIR, cm.CHANNELS_DIR / slug / "runs" / run_id)
    if not (rdir / "run.json").is_file():
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
    return rdir


def _update_run_json(rdir: Path, patch: dict[str, Any]) -> dict[str, Any]:
    meta_p = rdir / "run.json"
    data = json.loads(meta_p.read_text(encoding="utf-8"))
    data.update(patch)
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    meta_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _log_run(rdir: Path, msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    with (rdir / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{ts}] {msg}\n")


def _spawn_job(slug: str, run_id: str, label: str, fn) -> dict[str, Any]:
    key = f"{slug}/{run_id}"
    lock = RUN_LOCKS.setdefault(key, threading.Lock())
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A job is already running for this video")
    try:
        rdir = _run_dir(slug, run_id)
        _update_run_json(rdir, {"status": f"running:{label}", "active_job": label, "last_error": None})
        _log_run(rdir, f"Started {label}")
    except Exception:
        lock.release()
        raise

    def _runner() -> None:
        try:
            fn(rdir)
            _log_run(rdir, f"Completed {label}")
        except Exception as exc:
            _log_run(rdir, f"ERROR in {label}: {exc}")
            _update_run_json(rdir, {"status": f"error:{label}", "last_error": str(exc)})
        finally:
            try:
                if (rdir / "run.json").is_file():
                    _update_run_json(rdir, {"active_job": None})
            finally:
                lock.release()

    try:
        threading.Thread(target=_runner, daemon=True).start()
    except Exception:
        if (rdir / "run.json").is_file():
            _update_run_json(rdir, {"active_job": None})
        lock.release()
        raise
    return {"accepted": True, "job": label, "run_id": run_id}


# --- Pydantic payloads ---

class ChannelCreatePayload(BaseModel):
    name: str
    slug: str | None = None
    niche: str
    target_audience: str
    language: str = "en"
    mode: str = "headless"
    default_ratio: str = "9:16"
    design_recipe: str = "d01_braun_swiss_orange"
    stickman_style: str = "B6"
    humor_style: str = "genz_wit"
    humor_notes: str = cm.DEFAULT_HUMOR_NOTES
    voice_provider: str = "kokoro"
    voice_id: str = "af_heart"
    speed: float = 1.0
    avg_views: int = 0
    ctr_pct: float = 0.0
    avd_pct: float = 0.0
    primary_traffic: str = "Browse / Shorts Feed"
    banned_topics: list[str] = []
    notes: str = ""
    max_daily_runs: int = 5
    max_concurrent_workers: int = 4
    budget_usd_cap: float = 2.0


class VoicePreviewPayload(BaseModel):
    provider: str = "kokoro"
    voice_id: str = "af_heart"
    speed: float = 1.0
    text: str = (
        "Most AI videos fail in the first three seconds, because nothing moves on screen. "
        "Here is how a fast visual beat keeps viewers locked in."
    )


class GatePayload(BaseModel):
    approved: bool = True
    selected_title: str | None = None
    notes: str = ""


class EvalRowPayload(BaseModel):
    run_id: str = "manual"
    title: str
    predicted: bool
    actual: bool
    views: int = 0
    ctr_pct: float = 0.0
    avd_pct: float = 0.0
    notes: str = ""


class BRulesPayload(BaseModel):
    enabled: bool = True
    overlay_preference: float = 0.80
    keyword_broll_prob: float = 0.55
    meme_gif_prob: float = 0.30
    preloaded_prob: float = 0.15
    keyword_min_dur_s: float = 0.7
    keyword_max_dur_s: float = 1.0
    context_strictness: float = 0.70
    default_interval_s: float = 0.0
    rules: list[dict[str, Any]] = []


# --- Routes ---

@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (UI_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/options")
def api_options() -> dict[str, Any]:
    opts = cm.list_options()
    previews: dict[str, list[str]] = {}
    for folder_name in ("16x9_widescreen", "9x16_vertical"):
        fdir = STYLES_DIR / folder_name
        if fdir.is_dir():
            for p in sorted(fdir.iterdir()):
                if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and not p.name.startswith("._"):
                    prefix = p.name.split("__")[0]
                    previews.setdefault(prefix, []).append(f"/api/style-preview/{folder_name}/{p.name}")
    opts["style_previews"] = previews

    # Build stickman preview URLs
    stickman_preview_dir = UI_DIR / "assets" / "stickman_previews"
    stickman_previews: list[str] = []
    if stickman_preview_dir.is_dir():
        for p in sorted(stickman_preview_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".svg", ".png", ".jpg", ".jpeg"} and not p.name.startswith("._"):
                stickman_previews.append(f"/api/stickman-preview/{p.name}")
    opts["stickman_previews"] = stickman_previews

    try:
        opts["omniroute"] = oc.health_check()
    except Exception as exc:
        opts["omniroute"] = {"ok": False, "error": str(exc)}
    return opts


@app.get("/api/style-preview/{folder}/{filename}")
def api_style_preview(folder: str, filename: str) -> FileResponse:
    if folder not in ("16x9_widescreen", "9x16_vertical"):
        raise HTTPException(status_code=400, detail="Invalid style folder")
    p = _safe_under(STYLES_DIR / folder, STYLES_DIR / folder / filename)
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Style preview not found")
    return FileResponse(p)


@app.get("/api/stickman-preview/{filename}")
def api_stickman_preview(filename: str) -> FileResponse:
    preview_dir = UI_DIR / "assets" / "stickman_previews"
    p = _safe_under(preview_dir, preview_dir / filename)
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Stickman preview not found")
    return FileResponse(p)


@app.get("/api/bgm/{track_id}")
def api_bgm_stream(track_id: str) -> FileResponse:
    tracks_by_id = {str(t["id"]): Path(str(t["path"])) for t in cm.list_bgm_tracks()}
    p = tracks_by_id.get(track_id)
    if p is None or not p.is_file():
        raise HTTPException(status_code=404, detail=f"BGM track {track_id!r} not found")
    return FileResponse(p)


@app.get("/api/channels")
def api_list_channels() -> dict[str, Any]:
    channels = cm.list_channels()
    today_prefix = datetime.now(timezone.utc).strftime("%Y%m%d")
    for ch in channels:
        runs_dir = cm.CHANNELS_DIR / ch["slug"] / "runs"
        ch["runs_today"] = len(list(runs_dir.glob(f"{today_prefix}_*"))) if runs_dir.is_dir() else 0
        ch["total_runs"] = len(list(runs_dir.glob("*/run.json"))) if runs_dir.is_dir() else 0
    return {"channels": channels}


@app.post("/api/channels")
def api_create_channel(payload: ChannelCreatePayload) -> dict[str, Any]:
    try:
        return cm.create_channel(**payload.model_dump())
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.put("/api/channels/{slug}")
def api_update_channel(slug: str, payload: ChannelCreatePayload) -> dict[str, Any]:
    _safe_under(cm.CHANNELS_DIR, cm.CHANNELS_DIR / slug)
    try:
        d = payload.model_dump()
        updates = {
            "name": d["name"],
            "niche": d["niche"],
            "target_audience": d["target_audience"],
            "language": d["language"],
            "mode": d["mode"],
            "default_ratio": d["default_ratio"],
            "visual_style": {
                "design_recipe": d["design_recipe"],
                "stickman_style": d["stickman_style"],
            },
            "tone": {
                "humor_style": d["humor_style"],
                "humor_notes": d["humor_notes"],
            },
            "voice": {
                "provider": d["voice_provider"],
                "voice_id": d["voice_id"],
                "speed": d["speed"],
            },
            "baseline": {
                "avg_views": d["avg_views"],
                "ctr_pct": d["ctr_pct"],
                "avd_pct": d["avd_pct"],
                "primary_traffic": d["primary_traffic"],
            },
            "guardrails": {
                "banned_topics": d["banned_topics"],
                "notes": d["notes"],
            },
            "limits": {
                "max_daily_runs": d["max_daily_runs"],
                "max_concurrent_workers": d["max_concurrent_workers"],
                "budget_usd_cap": d["budget_usd_cap"],
            },
        }
        return cm.update_channel(slug, updates)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/voice-preview")
def api_voice_preview(payload: VoicePreviewPayload) -> FileResponse:
    provider = (payload.provider or "kokoro").strip().lower()
    if provider == "auto":
        provider = "kokoro"
    defaults = {
        "kokoro": "af_heart",
        "gemini": "Kore",
        "edge": "en-US-AndrewMultilingualNeural",
    }
    if provider not in defaults:
        raise HTTPException(status_code=400, detail=f"Preview supports kokoro, gemini, or edge (got {payload.provider})")

    voice_id = (payload.voice_id or "").strip() or defaults[provider]
    safe_voice = re.sub(r"[^a-zA-Z0-9_-]", "_", voice_id) or defaults[provider]

    preview_dir = ROOT_DIR / ".voice_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    out_wav = _safe_under(preview_dir, preview_dir / f"{provider}_{safe_voice}_{payload.speed:.2f}.wav")
    with tempfile.TemporaryDirectory(prefix="vp-") as td:
        tmp_wav = Path(td) / "raw.wav"
        if provider == "kokoro":
            natural_tts._synth_kokoro(payload.text, tmp_wav, voice_id, payload.speed)
        elif provider == "gemini":
            natural_tts._synth_omniroute_gemini(
                payload.text, tmp_wav, voice_id, payload.speed, natural_tts.DEFAULT_INSTRUCTIONS, "gemini/gemini-3.1-flash-tts-preview"
            )
        elif provider == "edge":
            natural_tts._synth_edge(payload.text, tmp_wav, voice_id, payload.speed)
        audio_tools.shape_pauses_and_master(tmp_wav, out_wav, words=None, other_max_ms=120, tail_pad_ms=30)
    return FileResponse(out_wav, media_type="audio/wav", filename=out_wav.name)


@app.get("/api/runs/{slug}")
def api_list_runs(slug: str) -> dict[str, Any]:
    ch_dir = _safe_under(cm.CHANNELS_DIR, cm.CHANNELS_DIR / slug)
    try:
        runs_dir = ch_dir / "runs"
        if not runs_dir.is_dir():
            return {"runs": []}
        runs = []
        for rmeta in sorted(runs_dir.glob("*/run.json"), reverse=True):
            runs.append(json.loads(rmeta.read_text(encoding="utf-8")))
        return {"runs": runs}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/runs")
async def api_create_run(
    channel_slug: str = Form(...),
    title: str = Form(...),
    ratio: str | None = Form(None),
    mode: str | None = Form(None),
    target_duration_s: str | None = Form(None),
    humor_style: str | None = Form(None),
    bgm_id: str | None = Form(None),
    bgm_path_local: str | None = Form(None),
    bgm_volume_db: float = Form(-26.0),
    b_rules_json: str | None = Form(None),
    force: bool = Form(False),
    video_path_local: str | None = Form(None),
    audio_path_local: str | None = Form(None),
    video_file: UploadFile | None = File(None),
    audio_file: UploadFile | None = File(None),
    bgm_file: UploadFile | None = File(None),
) -> dict[str, Any]:
    _safe_under(cm.CHANNELS_DIR, cm.CHANNELS_DIR / channel_slug)
    video_local_clean = (video_path_local or "").strip()
    audio_local_clean = (audio_path_local or "").strip()
    bgm_local_clean = (bgm_path_local or "").strip()

    if video_local_clean and not Path(video_local_clean).expanduser().is_file():
        raise HTTPException(status_code=400, detail=f"Local video path not found: {video_path_local}")
    if audio_local_clean and not Path(audio_local_clean).expanduser().is_file():
        raise HTTPException(status_code=400, detail=f"Local audio path not found: {audio_path_local}")
    if bgm_local_clean and not Path(bgm_local_clean).expanduser().is_file():
        raise HTTPException(status_code=400, detail=f"Local BGM path not found: {bgm_path_local}")

    parsed_b_rules: dict[str, Any] | None = None
    if b_rules_json and b_rules_json.strip():
        try:
            raw_br = json.loads(b_rules_json)
            if isinstance(raw_br, dict):
                parsed_b_rules = broll_engine.normalize_b_rules(raw_br)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid b_rules_json: {exc}") from exc

    parsed_target_duration: float | None = None
    if target_duration_s and target_duration_s.strip():
        try:
            parsed_target_duration = float(target_duration_s.strip())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid target_duration_s: {target_duration_s}") from exc

    try:
        res = cm.create_run(
            channel_slug,
            title,
            ratio=ratio or None,
            mode=mode or None,
            force=force,
            humor_style=humor_style or None,
            bgm_id=bgm_id or None,
            bgm_path=bgm_local_clean or None,
            bgm_volume_db=bgm_volume_db,
            b_rules=parsed_b_rules,
            target_duration_s=parsed_target_duration,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rdir = Path(res["run_dir"])
    inputs: dict[str, str] = {}
    patch: dict[str, Any] = {}
    if video_file and video_file.filename:
        dst = rdir / "assets" / "video.mp4"
        with dst.open("wb") as f:
            shutil.copyfileobj(video_file.file, f)
        inputs["video"] = str(dst)
    elif video_local_clean:
        inputs["video"] = str(Path(video_local_clean).expanduser().resolve())

    if audio_file and audio_file.filename:
        ext = Path(audio_file.filename).suffix.lower() or ".mp4"
        dst = rdir / "assets" / f"audio{ext}"
        with dst.open("wb") as f:
            shutil.copyfileobj(audio_file.file, f)
        inputs["audio"] = str(dst)
    elif audio_local_clean:
        inputs["audio"] = str(Path(audio_local_clean).expanduser().resolve())

    if bgm_file and bgm_file.filename:
        ext = Path(bgm_file.filename).suffix.lower() or ".mp3"
        dst = rdir / "assets" / f"bgm{ext}"
        with dst.open("wb") as f:
            shutil.copyfileobj(bgm_file.file, f)
        inputs["bgm"] = str(dst)
        patch["bgm_id"] = "uploaded"
        patch["bgm_path"] = str(dst)

    if inputs:
        patch["inputs"] = inputs
    return _update_run_json(rdir, patch)


@app.post("/api/runs/{slug}/{run_id}/b-rules")
def api_update_run_b_rules(slug: str, run_id: str, body: BRulesPayload) -> dict[str, Any]:
    rdir = _run_dir(slug, run_id)
    normalized = broll_engine.normalize_b_rules(body.model_dump())
    return _update_run_json(rdir, {"b_rules": normalized})


@app.post("/api/runs/{slug}/{run_id}/bgm")
async def api_update_run_bgm(
    slug: str,
    run_id: str,
    bgm_id: str = Form(""),
    bgm_path_local: str = Form(""),
    bgm_volume_db: float = Form(-26.0),
    bgm_file: UploadFile | None = File(None),
) -> dict[str, Any]:
    rdir = _run_dir(slug, run_id)
    patch: dict[str, Any] = {"bgm_volume_db": float(bgm_volume_db)}
    id_clean = bgm_id.strip()
    local_clean = bgm_path_local.strip()
    if bgm_file and bgm_file.filename:
        ext = Path(bgm_file.filename).suffix.lower() or ".mp3"
        dst = rdir / "assets" / f"bgm{ext}"
        with dst.open("wb") as f:
            shutil.copyfileobj(bgm_file.file, f)
        patch["bgm_id"] = "uploaded"
        patch["bgm_path"] = str(dst)
    elif id_clean == "__keep__" and not local_clean:
        meta = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
        patch["bgm_id"] = meta.get("bgm_id", "")
        patch["bgm_path"] = meta.get("bgm_path", "")
    elif id_clean.lower() in ("none", "off") and not local_clean:
        patch["bgm_id"] = ""
        patch["bgm_path"] = ""
    else:
        effective_id = "" if id_clean == "__keep__" else id_clean
        ref = local_clean or effective_id
        resolved = cm.resolve_bgm_path(ref) if ref else None
        if ref and resolved is None:
            raise HTTPException(status_code=400, detail="Selected BGM track or local path not found")
        patch["bgm_id"] = effective_id
        patch["bgm_path"] = str(resolved) if resolved else ""
    return _update_run_json(rdir, patch)


@app.post("/api/runs/{slug}/{run_id}/b-rules")
def api_update_run_b_rules(slug: str, run_id: str, body: BRulesPayload) -> dict[str, Any]:
    rdir = _run_dir(slug, run_id)
    normalized = broll_engine.normalize_b_rules(body.model_dump())
    return _update_run_json(rdir, {"b_rules": normalized})


@app.get("/api/runs/{slug}/{run_id}/bgm-file")
def api_run_bgm_file(slug: str, run_id: str) -> FileResponse:
    rdir = _run_dir(slug, run_id)
    meta = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
    raw_bgm = str(meta.get("bgm_path") or "").strip()
    if not raw_bgm:
        raise HTTPException(status_code=404, detail="No BGM file configured for this run")
    p = Path(raw_bgm).expanduser().resolve()
    if p.suffix.lower() not in _ALLOWED_BGM_EXTS or not p.is_file():
        raise HTTPException(status_code=404, detail="Run BGM audio file not found")
    return FileResponse(p)


@app.get("/api/runs/{slug}/{run_id}/status")
def api_run_status(slug: str, run_id: str) -> dict[str, Any]:
    rdir = _run_dir(slug, run_id)
    meta = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
    lock = RUN_LOCKS.get(f"{slug}/{run_id}")
    is_running = bool(lock and lock.locked())
    log_txt = (rdir / "run.log").read_text(encoding="utf-8") if (rdir / "run.log").is_file() else ""
    phase1 = json.loads((rdir / "phase1.json").read_text(encoding="utf-8")) if (rdir / "phase1.json").is_file() else None
    script_txt = (rdir / "script.txt").read_text(encoding="utf-8") if (rdir / "script.txt").is_file() else None
    beats = json.loads((rdir / "beats.json").read_text(encoding="utf-8")) if (rdir / "beats.json").is_file() else None
    sources_md = (rdir / "SOURCES.md").read_text(encoding="utf-8") if (rdir / "SOURCES.md").is_file() else None
    qa_report = json.loads((rdir / "qa_report.json").read_text(encoding="utf-8")) if (rdir / "qa_report.json").is_file() else None
    sheets = [
        f"/api/runs/{slug}/{run_id}/file/{p.relative_to(rdir).as_posix()}"
        for p in sorted((rdir / "broll").glob("*_sheet.jpg"))
        if p.is_file() and not p.name.startswith("._")
    ]

    out_dir = rdir / "out"
    shorts_dir = out_dir / "shorts"
    final_order = {"final.mp4": 0, "final_16x9.mp4": 1, "final_9x16.mp4": 2}
    raw_mp4s: list[tuple[tuple[int, int, str], Path, str]] = []
    if out_dir.is_dir():
        for p in out_dir.glob("*.mp4"):
            if not p.is_file() or p.name.startswith("._"):
                continue
            if p.name.startswith("final"):
                raw_mp4s.append(((0, final_order.get(p.name, 99), p.name), p, "final"))
            elif p.name.startswith("composite"):
                raw_mp4s.append(((3, 0, p.name), p, "composite"))
            else:
                raw_mp4s.append(((2, 0, p.name), p, "final"))
    if shorts_dir.is_dir():
        for p in shorts_dir.glob("*.mp4"):
            if not p.is_file() or p.name.startswith("._"):
                continue
            raw_mp4s.append(((1, 0, p.name), p, "short"))
    raw_mp4s.sort(key=lambda item: item[0])
    outputs_detail = [
        {
            "url": f"/api/runs/{slug}/{run_id}/file/{p.relative_to(rdir).as_posix()}",
            "name": p.name,
            "kind": kind,
        }
        for _, p, kind in raw_mp4s
    ]
    outs = [item["url"] for item in outputs_detail]

    qa_url = f"/api/runs/{slug}/{run_id}/file/qa.jpg" if (rdir / "qa.jpg").is_file() else None
    narration_url = f"/api/runs/{slug}/{run_id}/file/audio/narration.wav" if (rdir / "audio/narration.wav").is_file() else None
    bgm_id = meta.get("bgm_id") or ""
    bgm_path = meta.get("bgm_path") or ""
    bgm_url = None
    if bgm_path:
        bgm_resolved = Path(bgm_path).expanduser().resolve()
        if bgm_resolved.is_file():
            if bgm_resolved.is_relative_to(rdir.resolve()):
                bgm_url = f"/api/runs/{slug}/{run_id}/file/{bgm_resolved.relative_to(rdir.resolve()).as_posix()}"
            else:
                bgm_url = f"/api/runs/{slug}/{run_id}/bgm-file"
    return {
        "meta": meta,
        "is_running": is_running,
        "log": log_txt[-8000:],
        "phase1": phase1,
        "script": script_txt,
        "beats": beats,
        "sources": sources_md,
        "qa_report": qa_report,
        "sheets": sheets,
        "outputs": outs,
        "outputs_detail": outputs_detail,
        "qa_url": qa_url,
        "narration_url": narration_url,
        "bgm_info": {
            "bgm_id": bgm_id,
            "bgm_path": bgm_path,
            "bgm_name": Path(bgm_path).name if bgm_path else "None",
            "bgm_volume_db": float(meta.get("bgm_volume_db", -26.0)),
            "bgm_url": bgm_url,
        },
        "b_rules": broll_engine.normalize_b_rules(meta.get("b_rules")),
    }


@app.get("/api/runs/{slug}/{run_id}/file/{relpath:path}")
def api_run_file(slug: str, run_id: str, relpath: str) -> FileResponse:
    rdir = _run_dir(slug, run_id)
    target = _safe_under(rdir, rdir / relpath)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(target)


@app.post("/api/runs/{slug}/{run_id}/phase1")
def api_run_phase1(slug: str, run_id: str) -> dict[str, Any]:
    _ensure_channel(slug)
    return _spawn_job(slug, run_id, "phase1", lambda _rdir: wf.run_phase1(slug, run_id))


@app.post("/api/runs/{slug}/{run_id}/gate1")
def api_gate1(slug: str, run_id: str, payload: GatePayload) -> dict[str, Any]:
    _run_dir(slug, run_id)
    return wf.approve_gate1(slug, run_id, approved=payload.approved, selected_title=payload.selected_title, notes=payload.notes)


@app.post("/api/runs/{slug}/{run_id}/prepare")
def api_prepare_script_audio(slug: str, run_id: str) -> dict[str, Any]:
    _ensure_channel(slug)
    return _spawn_job(slug, run_id, "prepare", lambda _rdir: wf.run_prepare(slug, run_id))


@app.post("/api/runs/{slug}/{run_id}/beats")
def api_plan_beats_and_broll(slug: str, run_id: str) -> dict[str, Any]:
    _ensure_channel(slug)
    return _spawn_job(slug, run_id, "beats", lambda _rdir: wf.run_beats(slug, run_id))


@app.post("/api/runs/{slug}/{run_id}/gate2")
def api_gate2(slug: str, run_id: str, payload: GatePayload) -> dict[str, Any]:
    _run_dir(slug, run_id)
    return wf.approve_gate2(slug, run_id, approved=payload.approved, notes=payload.notes)


@app.post("/api/runs/{slug}/{run_id}/render")
def api_render(slug: str, run_id: str) -> dict[str, Any]:
    _ensure_channel(slug)
    return _spawn_job(slug, run_id, "render", lambda _rdir: wf.run_render(slug, run_id))


@app.post("/api/runs/{slug}/{run_id}/auto")
def api_auto_pipeline(slug: str, run_id: str) -> dict[str, Any]:
    ch = _ensure_channel(slug)

    def _job(rdir: Path) -> None:
        meta = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
        wf.run_full_pipeline(
            channel_slug=slug,
            title=meta["title"],
            ratio=meta["ratio"],
            mode=meta["mode"],
            auto_approve=True,
            allow_web_broll=True,
            run_id=run_id,
        )
        _log_run(rdir, f"Auto pipeline finished using {ch['limits']['max_concurrent_workers']} max parallel workers.")

    return _spawn_job(slug, run_id, "auto_pipeline", _job)


@app.get("/api/eval/{slug}")
def api_get_eval(slug: str) -> dict[str, Any]:
    ch_dir = _safe_under(cm.CHANNELS_DIR, cm.CHANNELS_DIR / slug)
    csv_p = ch_dir / "eval_history.csv"
    if not csv_p.is_file():
        raise HTTPException(status_code=404, detail="eval_history.csv not found")
    with csv_p.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {"rows": [], "metrics": None}
    pairs = [(r["predicted"], r["actual"]) for r in rows]
    tp, fp, fn, tn = eval_metrics.counts_from_pairs(pairs)
    return {"rows": rows, "metrics": eval_metrics.compute_report(tp, fp, fn, tn)}


@app.post("/api/eval/{slug}")
def api_add_eval(slug: str, payload: EvalRowPayload) -> dict[str, Any]:
    ch_dir = _safe_under(cm.CHANNELS_DIR, cm.CHANNELS_DIR / slug)
    csv_p = ch_dir / "eval_history.csv"
    if not csv_p.is_file():
        raise HTTPException(status_code=404, detail="eval_history.csv not found")
    with csv_p.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            payload.run_id,
            payload.title,
            str(payload.predicted).lower(),
            str(payload.actual).lower(),
            payload.views,
            payload.ctr_pct,
            payload.avd_pct,
            payload.notes,
        ])
    return api_get_eval(slug)
