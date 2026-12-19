#!/usr/bin/env python3
"""Deterministic n8n-style parallel workflow engine for Multi-Channel YouTube Production."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent
TOOLS_DIR = Path.home() / ".local/share/youtube-video-tools"
SHORTS_SCRIPT = Path.home() / "Downloads/AI Video Edit - Assets/vps_folder/cut_shorts.py"

for p in (ROOT_DIR, TOOLS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import audio_tools  # noqa: E402
import broll_engine  # noqa: E402
import channel_manager as cm  # noqa: E402
import natural_tts  # noqa: E402
import omniroute_client as oc  # noqa: E402
import scene_renderer  # noqa: E402
import video_composer  # noqa: E402


def _run_dir(slug: str, run_id: str) -> Path:
    rdir = (cm.CHANNELS_DIR / slug / "runs" / run_id).resolve()
    if not rdir.is_relative_to(cm.CHANNELS_DIR.resolve()) or not (rdir / "run.json").is_file():
        raise FileNotFoundError(f"Run {slug}/{run_id} not found")
    return rdir


def _load_meta(rdir: Path) -> dict[str, Any]:
    return json.loads((rdir / "run.json").read_text(encoding="utf-8"))


def _update_run(rdir: Path, patch: dict[str, Any]) -> dict[str, Any]:
    meta = _load_meta(rdir)
    meta.update(patch)
    meta["updated_at"] = datetime.now(timezone.utc).isoformat()
    (rdir / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _log(rdir: Path, msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    with (rdir / "run.log").open("a", encoding="utf-8") as fh:
        fh.write(f"[{ts}] {msg}\n")


def _record_usage(rdir: Path, stage: str, worker_results: list[dict[str, Any]]) -> dict[str, Any]:
    meta = _load_meta(rdir)
    usage = meta.get("token_usage") or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "est_usd": 0.0, "stages": {}}
    stage_sum = oc.summarize_usage(worker_results)
    usage["prompt_tokens"] += stage_sum["prompt_tokens"]
    usage["completion_tokens"] += stage_sum["completion_tokens"]
    usage["total_tokens"] += stage_sum["total_tokens"]
    usage["est_usd"] = round((usage["total_tokens"] / 1000.0) * oc.EST_USD_PER_1K_TOKENS, 4)
    usage.setdefault("stages", {})[stage] = stage_sum
    _update_run(rdir, {"token_usage": usage})
    return stage_sum


def _limits(ch: dict[str, Any], meta: dict[str, Any]) -> tuple[int, float, int]:
    lm = ch.get("limits") or {}
    max_workers = max(1, int(lm.get("max_concurrent_workers", 4)))
    budget_cap = float(lm.get("budget_usd_cap", 2.0))
    spent = int((meta.get("token_usage") or {}).get("total_tokens", 0))
    return max_workers, budget_cap, spent


def _humor_directive(ch: dict[str, Any], meta: dict[str, Any]) -> tuple[str, str]:
    style = str(meta.get("humor_style") or (ch.get("tone") or {}).get("humor_style") or "genz_wit")
    notes = str((ch.get("tone") or {}).get("humor_notes") or "").strip()
    directives = {
        "none": "Tone: straightforward, zero jokes.",
        "light": "Tone: crisp with 1-2 subtle dry wit quips.",
        "genz_wit": (
            "Humor: Gen-Z friendly dry irony, self-aware dev/student relatable analogies, "
            "and sharp deadpan twists (2-4 punchy laughs; zero cringe corporate slang)."
        ),
        "unhinged": (
            "Humor: rapid-fire Gen-Z comedic storytelling, relatable chaos, sarcastic asides, "
            "and punchy meme-ready reactions while staying coherent and factual."
        ),
    }
    line = directives.get(style, directives["genz_wit"])
    if notes and style != "none":
        line = f"{line} Note: {notes}"
    return style, line


def run_phase1(slug: str, run_id: str) -> dict[str, Any]:
    """Phase 1: Launch 3 parallel micro-workers (Packaging/SEO, Policy, Performance Forecast)."""
    ch = cm.get_channel(slug)
    rdir = _run_dir(slug, run_id)
    meta = _load_meta(rdir)
    max_workers, budget_cap, spent = _limits(ch, meta)

    humor_style, _ = _humor_directive(ch, meta)
    ctx = {
        "channel": ch["name"],
        "niche": ch["niche"],
        "audience": ch["target_audience"],
        "lang": ch["language"],
        "mode": meta["mode"],
        "ratio": meta["ratio"],
        "humor": humor_style,
        "topic": meta["title"],
        "baseline": ch["baseline"],
        "banned": ch["guardrails"].get("banned_topics", []),
    }
    ctx_str = json.dumps(ctx, ensure_ascii=False)

    tasks = [
        oc.WorkerTask(
            name="packaging",
            tier="fast",
            max_tokens=550,
            system_prompt="YouTube packaging & retention strategist. Return strict JSON only.",
            prompt=(
                f"Context: {ctx_str}\n"
                "Return JSON with:\n"
                "- title_options: 5 crisp high-CTR non-clickbait titles\n"
                "- thumbnail_brief: 1-sentence 3-element visual brief (no text bloat, non-redundant with title)\n"
                "- story_arc_preview: 4-6 short beat steps from 0s hook to payoff"
            ),
        ),
        oc.WorkerTask(
            name="policy",
            tier="reasoning",
            max_tokens=400,
            system_prompt="YouTube policy, copyright & demonetization auditor. Return strict JSON only.",
            prompt=(
                f"Context: {ctx_str}\n"
                "Return JSON with:\n"
                "- strike_risk: none|low|medium|high\n"
                "- demonetization_risk: none|low|medium|high\n"
                "- copyright_risk: none|low|medium|high\n"
                "- age_risk: safe|18plus\n"
                "- ai_synthetic_disclosure: boolean\n"
                "- banned_topics_clear: boolean\n"
                "- flags: array of concise strings (empty if clear)"
            ),
        ),
        oc.WorkerTask(
            name="forecast",
            tier="reasoning",
            max_tokens=400,
            system_prompt="YouTube reach & retention forecaster. Return strict JSON only.",
            prompt=(
                f"Context: {ctx_str}\n"
                "Return JSON with:\n"
                "- predicted_tier: strong|baseline|weak\n"
                "- primary_bottleneck: 1 concise sentence\n"
                "- distribution_fit: Shorts|Browse|Search|Dual\n"
                "- hook_advice: 1 concise actionable sentence for 0-3s"
            ),
        ),
    ]

    _log(rdir, f"Phase 1: Launching 3 parallel workers (max_concurrent_workers={max_workers})...")
    res = oc.run_workers_parallel(tasks, max_workers=max_workers, budget_usd_cap=budget_cap, spent_tokens_so_far=spent)
    usage = _record_usage(rdir, "phase1", list(res.values()))

    pkg = res["packaging"]["data"]
    merged = {
        "title_options": pkg.get("title_options", [meta["title"]]),
        "thumbnail_brief": pkg.get("thumbnail_brief", ""),
        "story_arc_preview": pkg.get("story_arc_preview", []),
        "policy_risk": res["policy"]["data"],
        "performance_forecast": res["forecast"]["data"],
    }
    (rdir / "phase1.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    _log(rdir, f"Phase 1 complete in parallel ({usage['prompt_tokens']} prompt / {usage['completion_tokens']} out tokens).")
    return _update_run(rdir, {"status": "gate1_waiting"})


def approve_gate1(slug: str, run_id: str, approved: bool = True, selected_title: str | None = None, notes: str = "") -> dict[str, Any]:
    rdir = _run_dir(slug, run_id)
    patch: dict[str, Any] = {"gate1_approved": approved, "gate1_notes": notes}
    if selected_title:
        patch["title"] = selected_title
    patch["status"] = "gate1_approved" if approved else "phase1_pending"
    return _update_run(rdir, patch)


def _target_ratios(ratio: str) -> list[str]:
    if ratio == "both":
        return ["16:9", "9:16"]
    if ratio in ("16:9", "9:16"):
        return [ratio]
    raise ValueError(f"Unsupported aspect ratio: {ratio!r}")


def _ratio_spec(ch: dict[str, Any], ratio: str) -> dict[str, Any]:
    is_vert = ratio == "9:16"
    vs = ch.get("visual_style") or {}
    return {
        "ratio": ratio,
        "tag": "9x16" if is_vert else "16x9",
        "is_vert": is_vert,
        "width": 1080 if is_vert else 1920,
        "height": 1920 if is_vert else 1080,
        "max_beat": float(vs.get("max_beat_sec_shorts", 3.0) if is_vert else vs.get("max_beat_sec_long", 4.0)),
    }


def _invalidate_stale_beats(rdir: Path) -> None:
    """Delete stale beat manifests and rendered segments after audio/script regeneration."""
    for name in ("beats.json", "beats_16x9.json", "beats_9x16.json"):
        (rdir / name).unlink(missing_ok=True)
    for seg_folder in ("assets/segments", "assets/segments_16x9", "assets/segments_9x16"):
        seg_dir = rdir / seg_folder
        if seg_dir.is_dir():
            for mp4 in seg_dir.glob("*.mp4"):
                mp4.unlink(missing_ok=True)


def _validate_beats_sync(beats_p: Path, words_p: Path, audio_p: Path) -> list[dict[str, Any]]:
    """Verify beats exist, are newer than words.json, and align with narration.wav duration."""
    if not beats_p.is_file() or not audio_p.is_file():
        raise FileNotFoundError(f"Missing {beats_p.name} or audio/narration.wav.")
    if words_p.is_file() and beats_p.stat().st_mtime < words_p.stat().st_mtime:
        raise RuntimeError(
            f"{beats_p.name} is older than {words_p.name}. Re-run beats stage before rendering."
        )
    beats = json.loads(beats_p.read_text(encoding="utf-8"))
    if not isinstance(beats, list) or not beats:
        raise RuntimeError(f"{beats_p.name} is empty or invalid. Re-run beats stage before rendering.")
    beats_total_dur = float(beats[-1]["end_s"])
    audio_dur = float(audio_tools.get_media_info(audio_p)["duration"])
    diff = abs(beats_total_dur - audio_dur)
    if diff > 0.6:
        raise RuntimeError(
            f"{beats_p.name} duration ({beats_total_dur:.2f}s) is out of sync with "
            f"{audio_p.name} ({audio_dur:.2f}s, diff={diff:.2f}s > 0.60s). Re-run beats stage."
        )
    return beats


def _probe_has_audio_stream(media_path: Path) -> bool | None:
    """Return True/False when ffprobe inspects streams, or None if ffprobe fails."""
    res = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a",
            "-show_entries", "stream=codec_type", "-of", "json", str(media_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    try:
        data = json.loads(res.stdout or "{}")
        return len(data.get("streams", [])) > 0
    except json.JSONDecodeError:
        return None


def _prepare_camera_av(rdir: Path, vid: Path, aud: Path | None, mode_label: str) -> None:
    """Prepare assets/synced.mp4, timing-preserved -14 LUFS narration.wav, and aligned words.json."""
    synced = rdir / "assets/synced.mp4"
    synced.parent.mkdir(parents=True, exist_ok=True)
    audio_dir = rdir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    mastered = audio_dir / "narration.wav"
    words_p = audio_dir / "words.json"

    if aud is not None and aud.is_file():
        _log(rdir, f"{mode_label} mode: Syncing camera video + mic audio...")
        audio_tools.sync_av(vid, aud, synced)
    else:
        if _probe_has_audio_stream(vid) is False:
            raise RuntimeError(
                f"{mode_label} mode: video input {vid.name} has no embedded audio stream and no separate audio file was provided."
            )
        _log(rdir, f"{mode_label} mode: Using embedded audio from {vid.name}...")
        if vid.suffix.lower() == ".mp4":
            if vid.resolve() != synced.resolve():
                shutil.copy2(vid, synced)
        else:
            audio_tools.run_ffmpeg([
                "-i", str(vid), "-map", "0:v:0", "-map", "0:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", str(synced),
            ])

    _log(rdir, f"{mode_label} mode: Mastering audio to -14 LUFS (preserving 1:1 lip-sync timing)...")
    audio_tools.master_audio_preserve_timing(synced, mastered, target_lufs=-14.0)
    _log(rdir, f"{mode_label} mode: Transcribing exact word timestamps from mastered audio...")
    audio_tools.transcribe_words(mastered, words_p, method="auto")


def _resolve_script_length_budget(
    ratio: str,
    target_duration_s: Any = None,
    voice_speed: float = 1.15,
) -> tuple[str, int]:
    """Return (target_words_prompt, max_tokens) from explicit target_duration_s or ratio default."""
    if target_duration_s is not None and str(target_duration_s).strip() != "":
        dur = max(10.0, min(3600.0, float(target_duration_s)))
        speed = max(0.75, min(float(voice_speed or 1.15), 1.6))
        center_words = max(25, round(dur * 2.5 * speed))
        min_words = max(20, round(center_words * 0.90))
        max_words = max(min_words + 10, round(center_words * 1.10))
        dur_label = f"~{dur / 60.0:.1f}m" if dur >= 90.0 else f"~{int(round(dur))}s"
        max_tokens = max(950, min(4096, int(max_words * 2.4) + 350))
        return f"{min_words}-{max_words} words ({dur_label})", max_tokens

    if ratio == "9:16":
        return "110-135 words (~45-55s)", 950
    if ratio == "both":
        return "180-240 words (~75-100s)", 950
    return "320-450 words (~2-3m)", 950


def run_prepare(slug: str, run_id: str) -> dict[str, Any]:
    """Phase 2/3: Sync Head/Hybrid A/V or run 2-stage Headless script+fact-check -> 1.15x natural TTS."""
    ch = cm.get_channel(slug)
    rdir = _run_dir(slug, run_id)
    meta = _load_meta(rdir)
    _, budget_cap, spent = _limits(ch, meta)

    mode = str(meta.get("mode") or "headless")
    inputs = meta.get("inputs") or {}
    vid_raw = str(inputs.get("video") or "").strip()
    aud_raw = str(inputs.get("audio") or "").strip()
    vid = Path(vid_raw) if vid_raw else None
    aud = Path(aud_raw) if aud_raw else None
    has_vid = vid is not None and vid.is_file()

    if mode == "head" and not has_vid:
        raise FileNotFoundError("Head mode requires a video input (with optional separate audio input).")

    if (mode == "head" or mode == "hybrid") and has_vid and vid is not None:
        _prepare_camera_av(rdir, vid, aud, mode.capitalize())
        _invalidate_stale_beats(rdir)
        return _update_run(rdir, {"status": "audio_ready", "gate2_approved": False})

    # Faceless flow (headless or hybrid without camera video): ensure no stale synced.mp4 lingers.
    (rdir / "assets/synced.mp4").unlink(missing_ok=True)

    ratio = str(meta.get("ratio") or "9:16")
    vo = ch["voice"]
    target_words, script_max_tokens = _resolve_script_length_budget(
        ratio=ratio,
        target_duration_s=meta.get("target_duration_s"),
        voice_speed=float(vo.get("speed") or 1.15),
    )

    lang = str(ch.get("language") or "en")
    phase1 = json.loads((rdir / "phase1.json").read_text(encoding="utf-8")) if (rdir / "phase1.json").is_file() else {}
    hook_hint = ((phase1.get("performance_forecast") or {}).get("hook_advice") or "")
    humor_style, humor_line = _humor_directive(ch, meta)

    _log(rdir, f"Stage 2A (reasoning, humor={humor_style}): Writing hook + rhythmic spoken script...")
    draft_res = oc.call_worker(
        name="script_writer",
        tier="reasoning",
        max_tokens=script_max_tokens,
        temperature=0.55 if humor_style in ("genz_wit", "unhinged") else 0.4,
        budget_usd_cap=budget_cap,
        spent_tokens_so_far=spent,
        system_prompt="Elite Gen-Z-savvy YouTube retention scriptwriter. Entertaining, sharp, and factual. Return strict JSON only.",
        prompt=(
            f"Title: {meta['title']}\nNiche: {ch['niche']}\nAudience: {ch['target_audience']}\nLanguage: {lang}\n"
            f"Length: {target_words}\nHook guidance: {hook_hint}\n{humor_line}\n"
            "Rules: Start immediately with a 0-3s hook (zero greetings). Short punchy sentences, natural contractions, "
            "relatable comedic contrast/analogies that land naturally when spoken aloud, clean commas (,) and periods (.) for brisk TTS. "
            "Only include well-established factual numbers.\n"
            "Return JSON: {script_text: string, claims: [{claim: string, source: string}]}"
        ),
    )

    draft_tokens = int((draft_res.get("usage") or {}).get("total_tokens", 0))
    _log(rdir, "Stage 2B (fast): Fact-checking claims while preserving humor & pacing...")
    fact_res = oc.call_worker(
        name="fact_gate",
        tier="fast",
        max_tokens=script_max_tokens,
        temperature=0.15,
        budget_usd_cap=budget_cap,
        spent_tokens_so_far=spent + draft_tokens,
        system_prompt="Strict YouTube script editor & fact-checker. Keep all jokes/wit intact while verifying facts. Return strict JSON only.",
        prompt=(
            f"Draft JSON: {json.dumps(draft_res['data'], ensure_ascii=False)}\n"
            "Verify every quantitative claim: remove or soften dubious stats, keep the comedic voice, dry irony, and snappy punchlines intact, "
            "keep spoken punctuation crisp (, and .), no stage directions or markdown in script_text.\n"
            "Return JSON: {script_text: string, sources: [{claim: string, verification: string}]}"
        ),
    )
    usage = _record_usage(rdir, "prepare", [draft_res, fact_res])

    cleaned_script = str(fact_res["data"].get("script_text") or draft_res["data"].get("script_text") or "").strip()
    (rdir / "script.txt").write_text(cleaned_script + "\n", encoding="utf-8")

    sources_lines = [f"# Verified Sources — {meta['title']}\n\n"]
    for idx, src in enumerate(fact_res["data"].get("sources") or [], start=1):
        sources_lines.append(f"{idx}. **{src.get('claim', '')}** — {src.get('verification', '')}\n")
    (rdir / "SOURCES.md").write_text("".join(sources_lines), encoding="utf-8")

    _log(rdir, f"Stage 2C (0 tokens): Synthesizing {vo['provider']}:{vo['voice_id']} @ {vo['speed']}x ({lang}, -14 LUFS)...")
    natural_tts.synthesize_narration(
        text=cleaned_script,
        out_dir=rdir / "audio",
        provider=vo["provider"],
        voice=vo["voice_id"],
        speed=float(vo["speed"]),
        comma_ms=int(vo["comma_ms"]),
        period_ms=int(vo["period_ms"]),
        max_gap_ms=int(vo["max_gap_ms"]),
        tail_pad_ms=int(vo["tail_ms"]),
        language=lang,
    )
    _invalidate_stale_beats(rdir)
    _log(rdir, f"Script + Voice ready ({usage['prompt_tokens']} prompt tokens).")
    return _update_run(rdir, {"status": "audio_ready", "gate2_approved": False})


def _slice_words_into_beats(words: list[dict[str, Any]], total_dur: float, max_beat_sec: float, min_beat_sec: float = 1.4) -> list[dict[str, Any]]:
    """Deterministically partition words.json into crisp <= max_beat_sec beats aligned to punctuation."""
    if not words:
        beats: list[dict[str, Any]] = []
        t = 0.0
        target_end = max(0.35, round(total_dur, 3))
        while t < target_end - 0.05 or not beats:
            end_t = min(target_end, round(t + max_beat_sec, 3))
            beats.append({"beat_id": len(beats) + 1, "start_s": round(t, 3), "end_s": end_t, "spoken_line": ""})
            t = end_t
        return beats

    beats = []
    cur_words: list[dict[str, Any]] = []
    cur_start = 0.0

    for i, w in enumerate(words):
        w_end = float(w["end"])
        txt = str(w["word"])
        cur_words.append(w)
        span = w_end - cur_start

        is_last = i == len(words) - 1
        next_start = float(words[i + 1]["start"]) if not is_last else total_dur
        would_exceed = (not is_last) and ((float(words[i + 1]["end"]) - cur_start) > max_beat_sec)
        hit_punct = bool(re.search(r"[.,!?;:]$", txt)) and span >= min_beat_sec

        if is_last or would_exceed or hit_punct or span >= max_beat_sec:
            end_t = total_dur if is_last else round((w_end + next_start) / 2.0, 3)
            end_t = min(total_dur, max(cur_start + 0.35, end_t))
            # Hard cap duration strictly <= max_beat_sec
            if end_t - cur_start > max_beat_sec:
                end_t = round(cur_start + max_beat_sec, 3)
            beats.append({
                "beat_id": len(beats) + 1,
                "start_s": round(cur_start, 3),
                "end_s": round(end_t, 3),
                "spoken_line": " ".join(str(x["word"]) for x in cur_words).strip(),
            })
            cur_words = []
            cur_start = end_t

    while cur_start < round(total_dur - 0.05, 3):
        end_t = min(round(total_dur, 3), round(cur_start + max_beat_sec, 3))
        beats.append({
            "beat_id": len(beats) + 1,
            "start_s": round(cur_start, 3),
            "end_s": end_t,
            "spoken_line": "",
        })
        cur_start = end_t

    return beats


def _allowed_modes_prompt(mode: str, has_facecam: bool) -> str:
    if mode == "head" and has_facecam:
        return "facecam (MUST be beat 1), pip_lr, pip_ll, broll, card, canvas, stickman"
    if mode == "hybrid" and has_facecam:
        return "facecam (beat 1 / key talking points), pip_lr, pip_ll, canvas, stickman, card, broll, meme"
    return "card, canvas, stickman, broll, meme"


def _fallback_beat_plan(beat: dict[str, Any], idx: int, mode: str, stickman_style: str, has_facecam: bool = False) -> dict[str, Any]:
    line = beat["spoken_line"]
    short_title = " ".join(line.replace(",", "").replace(".", "").split()[:3]).title() or "Key Point"
    if mode == "head" and has_facecam:
        if idx == 0 or idx % 3 == 0:
            vmode = "facecam"
        elif idx % 3 == 1:
            vmode = "pip_lr"
        else:
            vmode = "broll"
    elif mode == "hybrid" and has_facecam:
        if idx == 0:
            vmode = "facecam"
        else:
            cycle = ["card", "pip_lr", "stickman", "canvas", "broll", "pip_ll", "facecam"]
            vmode = cycle[(idx - 1) % len(cycle)]
            if vmode == "stickman" and stickman_style == "none":
                vmode = "card"
    else:
        cycle = ["card", "stickman", "canvas", "broll"]
        vmode = cycle[idx % len(cycle)]
        if vmode == "stickman" and stickman_style == "none":
            vmode = "card"
    return {
        "beat_id": beat["beat_id"],
        "visual_mode": vmode,
        "visual_spec": {"template": "stickman_act" if vmode == "stickman" else "kinetic_title", "title": short_title, "stickman_action": "point"},
        "broll_query": short_title,
        "sfx_cue": "whoosh" if idx % 2 == 0 else "pop",
    }


def _extract_keyword_query(spoken_line: str, fallback: str = "") -> str:
    """Extract 1-2 sharpest non-stopword tokens for short keyword-specific B-roll."""
    words = [
        w
        for w in re.findall(r"[a-zA-Z0-9]+", spoken_line.lower())
        if len(w) >= 3 and w not in broll_engine.STOPWORDS
    ]
    if words:
        # Prefer longest/most specific tokens while keeping order of appearance
        ranked = sorted(dict.fromkeys(words), key=lambda w: len(w), reverse=True)[:2]
        return " ".join(ranked)
    return (fallback or spoken_line[:36]).strip()


def _apply_b_rules_to_beats(
    beats: list[dict[str, Any]],
    b_rules: dict[str, Any],
    has_facecam: bool,
    seed: str = "",
) -> list[dict[str, Any]]:
    """Apply interval/time-range/keyword B-Rules, tier probabilities, and overlay-first preferences."""
    cfg = broll_engine.normalize_b_rules(b_rules)
    if not cfg.get("enabled", True) or not beats:
        return beats

    rng = random.Random(seed or "b_rules")
    k_prob = float(cfg["keyword_broll_prob"])
    m_prob = float(cfg["meme_gif_prob"])
    p_prob = float(cfg["preloaded_prob"])
    total_w = k_prob + m_prob + p_prob
    if total_w <= 0.0:
        weights = (0.55, 0.30, 0.15)
    else:
        weights = (k_prob / total_w, m_prob / total_w, p_prob / total_w)

    kmin = float(cfg["keyword_min_dur_s"])
    kmax = float(cfg["keyword_max_dur_s"])
    overlay_pref = float(cfg["overlay_preference"])

    def _pick_tier(src_type: str) -> str:
        if src_type in ("keyword_broll", "meme_gif", "preloaded"):
            return src_type
        return rng.choices(["keyword_broll", "meme_gif", "preloaded"], weights=weights, k=1)[0]

    def _pick_display(disp_mode: str) -> str:
        if disp_mode in ("overlay", "fullscreen"):
            return disp_mode
        return "overlay" if rng.random() < overlay_pref else "fullscreen"

    rules: list[dict[str, Any]] = list(cfg.get("rules") or [])
    default_interval = float(cfg.get("default_interval_s") or 0.0)
    if default_interval > 0.0 and not any(r.get("trigger_type") == "interval" for r in rules):
        rules.append({
            "id": "default_interval",
            "trigger_type": "interval",
            "every_s": default_interval,
            "start_s": 0.0,
            "end_s": 0.0,
            "keywords": [],
            "source_type": "auto",
            "display_mode": "auto",
            "overlay_pos": "center_top",
            "overlay_scale": 0.52,
            "duration_s": 0.0,
        })

    # Track next scheduled fire time for each interval rule
    next_fire: dict[int, float] = {
        i: float(r.get("start_s") or 0.0) + float(r.get("every_s") or 5.0)
        for i, r in enumerate(rules)
        if r.get("trigger_type") == "interval"
    }

    for idx, beat in enumerate(beats):
        b_start = float(beat.get("start_s") or 0.0)
        b_end = float(beat.get("end_s") or b_start + 1.0)
        b_dur = max(0.2, b_end - b_start)
        spoken = str(beat.get("spoken_line") or "")
        spoken_lower = spoken.lower()

        matched_rule: dict[str, Any] | None = None
        for r_idx, rule in enumerate(rules):
            trig = rule.get("trigger_type")
            r_start = float(rule.get("start_s") or 0.0)
            r_end = float(rule.get("end_s") or 0.0)
            if trig == "interval":
                every_s = max(0.5, float(rule.get("every_s") or 5.0))
                if b_end >= next_fire[r_idx] and (r_end <= 0.0 or b_start <= r_end):
                    matched_rule = rule
                    while next_fire[r_idx] <= b_end:
                        next_fire[r_idx] += every_s
                    break
            elif trig == "time_range":
                if b_start >= r_start and (r_end <= 0.0 or b_start <= r_end):
                    matched_rule = rule
                    break
            elif trig == "keyword":
                kws = rule.get("keywords") or []
                if any(kw.lower() in spoken_lower for kw in kws):
                    matched_rule = rule
                    break

        is_director_broll = beat.get("visual_mode") in ("broll", "meme")
        if matched_rule is None and not is_director_broll:
            continue

        # Keep beat 1 facecam clean unless an explicit rule targeted t=0
        if has_facecam and idx == 0 and matched_rule is None:
            continue

        if matched_rule is not None:
            tier = _pick_tier(str(matched_rule.get("source_type") or "auto"))
            disp = _pick_display(str(matched_rule.get("display_mode") or "overlay"))
            ov_pos = str(matched_rule.get("overlay_pos") or "center_top")
            ov_scale = float(matched_rule.get("overlay_scale") or 0.52)
            req_dur = float(matched_rule.get("duration_s") or 0.0)
            rule_kws = matched_rule.get("keywords") or []
            kw_override = " ".join(rule_kws[:2]) if rule_kws else ""
        else:
            tier = "meme_gif" if beat.get("visual_mode") == "meme" else _pick_tier("auto")
            disp = _pick_display("auto")
            ov_pos = rng.choice(["center_top", "top_right", "center"])
            ov_scale = 0.52
            req_dur = 0.0
            kw_override = ""

        if req_dur > 0.0:
            ov_dur = min(b_dur, req_dur)
        elif tier == "keyword_broll":
            ov_dur = min(b_dur, round(rng.uniform(kmin, kmax), 2))
        else:
            ov_dur = b_dur

        if kw_override:
            query = kw_override
        elif tier == "keyword_broll":
            query = _extract_keyword_query(spoken, str(beat.get("broll_query") or ""))
        else:
            query = str(beat.get("broll_query") or _extract_keyword_query(spoken))

        beat["broll_tier"] = tier
        beat["display_mode"] = disp
        beat["broll_query"] = query

        if disp == "overlay":
            if beat.get("visual_mode") in ("broll", "meme"):
                beat["visual_mode"] = "facecam" if has_facecam else "card"
                if not beat.get("visual_spec"):
                    beat["visual_spec"] = {"template": "kinetic_title", "title": spoken[:24]}
            beat["overlay_query"] = query
            beat["overlay_dur_s"] = round(ov_dur, 2)
            beat["overlay_offset_s"] = 0.0 if b_dur <= ov_dur + 0.15 else round((b_dur - ov_dur) * 0.25, 2)
            beat["overlay_pos"] = ov_pos
            beat["overlay_scale"] = ov_scale
        else:
            beat["visual_mode"] = "meme" if tier == "meme_gif" else "broll"
            if tier == "keyword_broll" and ov_dur < b_dur:
                beat["broll_flash_dur_s"] = round(ov_dur, 2)

    return beats


def _plan_and_render_ratio_beats(
    rdir: Path,
    ch: dict[str, Any],
    meta: dict[str, Any],
    spec: dict[str, Any],
    words: list[dict[str, Any]],
    total_dur: float,
    has_facecam: bool,
    allow_web_broll: bool,
    max_workers: int,
    budget_cap: float,
    spent_tokens: int,
    seg_dir: Path,
    broll_dir: Path,
    beats_out_p: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Plan beats with Beat Director and render B-roll + template segments for one ratio."""
    mode = str(meta.get("mode") or "headless")
    is_vert = bool(spec["is_vert"])
    w = int(spec["width"])
    h = int(spec["height"])
    max_beat = float(spec["max_beat"])
    sliced = _slice_words_into_beats(words, total_dur, max_beat_sec=min(max_beat, 2.8 if is_vert else 3.6))

    stick_style = ch["visual_style"].get("stickman_style", "B5")
    humor_style, _ = _humor_directive(ch, meta)
    compact_lines = [
        {"id": b["beat_id"], "dur": round(b["end_s"] - b["start_s"], 2), "line": b["spoken_line"]}
        for b in sliced
    ]

    _log(rdir, f"Beat Director [{spec['ratio']}] (1 fast call for {len(sliced)} beats, humor={humor_style})...")
    dir_res = oc.call_worker(
        name=f"beat_director_{spec['tag']}",
        tier="fast",
        max_tokens=1600,
        temperature=0.25,
        budget_usd_cap=budget_cap,
        spent_tokens_so_far=spent_tokens,
        system_prompt="YouTube visual beat director. Return strict JSON only.",
        prompt=(
            f"Mode: {mode} | Ratio: {spec['ratio']} | Stickman: {stick_style} | Humor: {humor_style}\n"
            f"Beats: {json.dumps(compact_lines, ensure_ascii=False)}\n"
            "Assign each beat_id a diverse visual plan.\n"
            f"Allowed visual_mode: {_allowed_modes_prompt(mode, has_facecam)}.\n"
            "Use broll ONLY when real-world footage clearly fits (2-4 word concrete query in broll_query). "
            "Prefer card/canvas/stickman for numbers, comparisons, flows, and concepts; for comedic twists or punchlines use meme, expressive stickman_act (shock/celebrate/think), or deadpan 2-3 word kinetic_title + pop/click SFX.\n"
            "Allowed visual_spec.template: kinetic_title, metric_hero, three_pillars, compare_split, flow_pipeline, cluster_scatter, code_spotlight, stickman_act.\n"
            "Rules: visual_spec.title <= 4 words; items <= 3-4 short labels; zero '//' or HUD tags.\n"
            "Return JSON: {beats: [{beat_id: int, visual_mode: str, visual_spec: {template: str, title: str, metric: str, items: [str], stickman_action: str}, broll_query: str, sfx_cue: str}]}"
        ),
    )

    valid_modes = (
        {"facecam", "pip_lr", "pip_ll", "broll", "card", "canvas", "stickman", "meme"}
        if has_facecam
        else {"card", "canvas", "stickman", "broll", "meme"}
    )
    dir_map = {int(item["beat_id"]): item for item in (dir_res["data"].get("beats") or []) if "beat_id" in item}
    beats: list[dict[str, Any]] = []
    for idx, b in enumerate(sliced):
        plan = dir_map.get(b["beat_id"]) or _fallback_beat_plan(b, idx, mode, stick_style, has_facecam=has_facecam)
        vmode = str(plan.get("visual_mode") or "card")
        if has_facecam and idx == 0:
            vmode = "facecam"
        elif vmode not in valid_modes:
            vmode = _fallback_beat_plan(b, idx, mode, stick_style, has_facecam=has_facecam)["visual_mode"]
        if vmode == "stickman" and stick_style == "none":
            vmode = "card"
        spec_obj = plan.get("visual_spec") or {}
        if vmode == "stickman" and not spec_obj.get("template"):
            spec_obj["template"] = "stickman_act"
        beats.append({
            "beat_id": b["beat_id"],
            "start_s": b["start_s"],
            "end_s": b["end_s"],
            "spoken_line": b["spoken_line"],
            "visual_mode": vmode,
            "visual_spec": spec_obj,
            "broll_query": str(plan.get("broll_query") or b["spoken_line"][:40]),
            "sfx_path": broll_engine.match_local_sfx(str(plan.get("sfx_cue") or ""), idx) if idx % 2 == 0 else "",
            "asset_path": "",
            "zoom": 1.08 if (vmode == "facecam" and idx > 0 and beats[-1]["visual_mode"] == "facecam") else 1.0,
        })

    b_rules = broll_engine.normalize_b_rules(meta.get("b_rules"))
    video_context: dict[str, Any] = {
        "title": str(meta.get("title") or ""),
        "topic": str(ch.get("niche") or ""),
        "niche": str(ch.get("niche") or ""),
        "keywords": [],
    }
    phase1_p = rdir / "phase1.json"
    if phase1_p.is_file():
        try:
            p1 = json.loads(phase1_p.read_text(encoding="utf-8"))
            if isinstance(p1, dict):
                video_context["keywords"] = list(p1.get("keywords") or [])[:8]
        except (OSError, ValueError):
            pass

    beats = _apply_b_rules_to_beats(
        beats,
        b_rules=b_rules,
        has_facecam=has_facecam,
        seed=f"{meta.get('run_id', '')}_{spec['ratio']}",
    )

    seg_dir.mkdir(parents=True, exist_ok=True)
    for stale_mp4 in seg_dir.glob("*.mp4"):
        stale_mp4.unlink(missing_ok=True)

    _log(rdir, f"Launching Parallel Media Swarm [{spec['ratio']}] (max_concurrent_workers={max_workers})...")

    def _run_broll_swarm() -> list[dict[str, Any]]:
        return broll_engine.resolve_broll_beats_parallel(
            beats=beats,
            broll_dir=broll_dir,
            sources_md=rdir / "SOURCES.md",
            is_vertical=is_vert,
            max_workers=max_workers,
            allow_web=allow_web_broll,
            video_context=video_context,
            b_rules=b_rules,
        )

    def _run_scene_swarm() -> list[str]:
        scene_jobs = []
        for b in beats:
            if b["visual_mode"] in ("card", "canvas", "stickman", "pip_ll", "pip_lr"):
                out_mp4 = seg_dir / f"beat_{b['beat_id']:02d}.mp4"
                b["asset_path"] = str(out_mp4)
                scene_jobs.append({
                    "beat_id": b["beat_id"],
                    "dur_s": round(float(b["end_s"]) - float(b["start_s"]), 3),
                    "visual_spec": b.get("visual_spec") or {"template": "kinetic_title", "title": b["spoken_line"][:20]},
                    "out_mp4": str(out_mp4),
                })
        return scene_renderer.render_scenes_parallel(
            scenes=scene_jobs,
            assets_dir=seg_dir,
            recipe_id=ch["visual_style"]["design_recipe"],
            stickman_style=stick_style,
            width=w,
            height=h,
            fps=30,
            max_workers=max_workers,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_broll = pool.submit(_run_broll_swarm)
        f_scene = pool.submit(_run_scene_swarm)
        f_broll.result()
        f_scene.result()

    # Safety promotion: if any broll/meme beat still has no asset_path, render a crisp card template instead of failing.
    fallback_jobs = []
    for b in beats:
        if b.get("overlay_asset_path") and not Path(str(b["overlay_asset_path"])).is_file():
            b["overlay_asset_path"] = ""
        if b["visual_mode"] in ("broll", "meme") and (not b.get("asset_path") or not Path(str(b["asset_path"])).is_file()):
            b["visual_mode"] = "card"
            out_mp4 = seg_dir / f"beat_{b['beat_id']:02d}.mp4"
            b["asset_path"] = str(out_mp4)
            fallback_jobs.append({
                "beat_id": b["beat_id"],
                "dur_s": round(float(b["end_s"]) - float(b["start_s"]), 3),
                "visual_spec": b.get("visual_spec") or {"template": "kinetic_title", "title": b["spoken_line"][:20]},
                "out_mp4": str(out_mp4),
            })
    if fallback_jobs:
        scene_renderer.render_scenes_parallel(
            scenes=fallback_jobs,
            assets_dir=seg_dir,
            recipe_id=ch["visual_style"]["design_recipe"],
            stickman_style=stick_style,
            width=w,
            height=h,
            fps=30,
            max_workers=max_workers,
        )

    # Space out clip offsets if any local B-roll clip appears multiple times.
    seen_clip: dict[str, int] = {}
    for b in beats:
        ap = str(b.get("asset_path") or "")
        if b.get("asset_source", "").startswith("local_broll") and ap:
            count = seen_clip.get(ap, 0)
            b["clip_offset_s"] = count * 3.0
            seen_clip[ap] = count + 1

    beats_out_p.write_text(json.dumps(beats, indent=2), encoding="utf-8")
    rep = video_composer.validate_beats(beats_out_p, max_beat_sec=max_beat)
    if not rep["valid"]:
        raise ValueError(f"Beat validation failed ({spec['ratio']}): {rep['errors']}")
    return beats, rep, dir_res


def run_beats(slug: str, run_id: str, allow_web_broll: bool = True) -> dict[str, Any]:
    """Phase 4: Deterministic beat slicing + 1 compact Beat Director + Parallel Media Swarm."""
    ch = cm.get_channel(slug)
    rdir = _run_dir(slug, run_id)
    meta = _load_meta(rdir)
    max_workers, budget_cap, spent = _limits(ch, meta)

    words_p = rdir / "audio/words.json"
    if not words_p.is_file():
        raise FileNotFoundError("Missing audio/words.json. Run prepare first.")
    words_data = json.loads(words_p.read_text(encoding="utf-8"))
    words = words_data.get("words", [])
    total_dur = float(words_data.get("duration", 0.0))

    mode = str(meta.get("mode") or "headless")
    ratio = str(meta.get("ratio") or "9:16")
    has_facecam = (mode in ("head", "hybrid")) and (rdir / "assets/synced.mp4").is_file()
    ratios = _target_ratios(ratio)

    director_results: list[dict[str, Any]] = []
    reps: dict[str, dict[str, Any]] = {}
    beats_by_ratio: dict[str, list[dict[str, Any]]] = {}
    running_tokens = 0

    for r in ratios:
        spec = _ratio_spec(ch, r)
        if ratio == "both":
            seg_dir = rdir / f"assets/segments_{spec['tag']}"
            broll_dir = rdir / ("broll_16x9" if r == "16:9" else "broll")
            beats_out_p = rdir / f"beats_{spec['tag']}.json"
        else:
            seg_dir = rdir / "assets/segments"
            broll_dir = rdir / "broll"
            beats_out_p = rdir / "beats.json"

        beats, rep, dir_res = _plan_and_render_ratio_beats(
            rdir=rdir,
            ch=ch,
            meta=meta,
            spec=spec,
            words=words,
            total_dur=total_dur,
            has_facecam=has_facecam,
            allow_web_broll=allow_web_broll,
            max_workers=max_workers,
            budget_cap=budget_cap,
            spent_tokens=spent + running_tokens,
            seg_dir=seg_dir,
            broll_dir=broll_dir,
            beats_out_p=beats_out_p,
        )
        director_results.append(dir_res)
        running_tokens += int((dir_res.get("usage") or {}).get("total_tokens", 0))
        reps[r] = rep
        beats_by_ratio[r] = beats

    if ratio == "both":
        # Mirror 9:16 beats to beats.json for UI preview and backward compatibility.
        (rdir / "beats.json").write_text(json.dumps(beats_by_ratio["9:16"], indent=2), encoding="utf-8")
        beat_validation: dict[str, Any] = {**reps["9:16"], "ratios": reps}
        total_beats = f"{len(beats_by_ratio['16:9'])} (16:9) + {len(beats_by_ratio['9:16'])} (9:16)"
    else:
        beat_validation = reps[ratios[0]]
        total_beats = str(len(beats_by_ratio[ratios[0]]))

    usage = _record_usage(rdir, "beats", director_results)
    _log(rdir, f"Media Swarm done ({total_beats} beats validated; director used {usage['prompt_tokens']} prompt tokens).")
    return _update_run(rdir, {"status": "gate2_waiting", "beat_validation": beat_validation})


def approve_gate2(slug: str, run_id: str, approved: bool = True, notes: str = "") -> dict[str, Any]:
    rdir = _run_dir(slug, run_id)
    return _update_run(rdir, {
        "gate2_approved": approved,
        "gate2_notes": notes,
        "status": "gate2_approved" if approved else "audio_ready",
    })


def _should_use_light_caption_theme(beats: list[dict[str, Any]], mode: str, is_vertical: bool) -> bool:
    """Use dark-bg captions (light_theme=False) when facecam/broll/meme >= 50% of beats or in head 9:16."""
    if mode == "head" and is_vertical:
        return False
    if not beats:
        return True
    dark_bg_beats = sum(1 for b in beats if b.get("visual_mode") in ("facecam", "broll", "meme"))
    return (dark_bg_beats * 2) < len(beats)


def _render_ratio_output(
    rdir: Path,
    mode: str,
    spec: dict[str, Any],
    beats_p: Path,
    beats: list[dict[str, Any]],
    audio_p: Path,
    words_p: Path,
    raw_out: Path,
    final_out: Path,
    ass_p: Path,
    base_vid: Path | None,
    bgm_path: Path | None,
    bgm_vol: float,
    max_workers: int,
) -> Path:
    w = int(spec["width"])
    h = int(spec["height"])
    is_vert = bool(spec["is_vert"])
    max_beat = float(spec["max_beat"])

    _log(
        rdir,
        f"Composing {w}x{h} ({spec['ratio']}) video in parallel "
        f"(max_workers={max_workers}, bgm={bgm_path.name if bgm_path else 'none'} @ {bgm_vol:.1f}dB)...",
    )
    video_composer.compose_video_parallel(
        beats_path=beats_p,
        audio_path=audio_p,
        out_mp4=raw_out,
        width=w,
        height=h,
        fps=30,
        base_video=base_vid,
        bgm_path=bgm_path,
        bgm_volume_db=bgm_vol,
        max_beat_sec=max_beat,
        max_workers=max_workers,
    )

    if mode != "head" or is_vert:
        light_theme = _should_use_light_caption_theme(beats, mode, is_vert)
        _log(rdir, f"Burning ASS captions ({spec['ratio']}, light_theme={light_theme})...")
        video_composer.generate_ass_captions(words_p, ass_p, width=w, height=h, light_theme=light_theme)
        video_composer.burn_captions(raw_out, ass_p, final_out)
    else:
        final_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(raw_out, final_out)
    return final_out


def _auto_export(rdir: Path, slug: str, run_id: str) -> None:
    """Copy the finished final.mp4 to the export folder with an LLM-generated filename.

    Non-blocking: export problems are logged to run.log and never fail the render.
    Set VIDMAKER_AUTO_EXPORT=0 to disable.
    """
    if os.environ.get("VIDMAKER_AUTO_EXPORT", "1").strip().lower() in ("0", "false", "no", "off"):
        return
    try:
        import export_finals

        exported = export_finals.export_ready_runs(channel_slug=slug, run_id=run_id)
        for item in exported:
            _log(rdir, f"Exported -> {Path(str(item.get('target', ''))).name}")
    except Exception as exc:  # noqa: BLE001 - export must never break rendering
        _log(rdir, f"Auto-export note (non-blocking): {type(exc).__name__}: {str(exc)[:200]}")


def run_render(slug: str, run_id: str, vision_qa: bool = True) -> dict[str, Any]:
    """Phase 5: Parallel FFmpeg compose + ASS kinetic captions + qa.jpg + Vision QA + Shorts cut."""
    ch = cm.get_channel(slug)
    rdir = _run_dir(slug, run_id)
    meta = _load_meta(rdir)
    max_workers, budget_cap, spent = _limits(ch, meta)

    ratio = str(meta.get("ratio") or "9:16")
    mode = str(meta.get("mode") or "headless")
    beats_p = rdir / "beats.json"
    audio_p = rdir / "audio/narration.wav"
    words_p = rdir / "audio/words.json"

    # Fresh-beats guard before compositing any ratio.
    primary_beats = _validate_beats_sync(beats_p, words_p, audio_p)

    ratios = _target_ratios(ratio)
    render_jobs: list[tuple[dict[str, Any], Path, list[dict[str, Any]], Path, Path, Path]] = []
    for r in ratios:
        spec = _ratio_spec(ch, r)
        if ratio == "both":
            r_beats_p = rdir / f"beats_{spec['tag']}.json"
            r_beats = _validate_beats_sync(r_beats_p, words_p, audio_p)
            raw_out = rdir / f"out/composite_{spec['tag']}.mp4"
            final_out = rdir / f"out/final_{spec['tag']}.mp4"
            ass_p = rdir / f"out/captions_{spec['tag']}.ass"
        else:
            r_beats_p = beats_p
            r_beats = primary_beats
            raw_out = rdir / "out/composite.mp4"
            final_out = rdir / "out/final.mp4"
            ass_p = rdir / "out/captions.ass"
        render_jobs.append((spec, r_beats_p, r_beats, raw_out, final_out, ass_p))

    synced_p = rdir / "assets/synced.mp4"
    base_vid = synced_p if (mode in ("head", "hybrid") and synced_p.is_file()) else None
    bgm_ref = meta.get("bgm_path") or meta.get("bgm_id") or (meta.get("inputs") or {}).get("bgm")
    bgm_path = cm.resolve_bgm_path(str(bgm_ref)) if bgm_ref else None
    bgm_vol = float(meta.get("bgm_volume_db", -26.0))

    rendered_outputs: dict[str, Path] = {}
    for spec, r_beats_p, r_beats, raw_out, final_out, ass_p in render_jobs:
        rendered_outputs[spec["ratio"]] = _render_ratio_output(
            rdir=rdir,
            mode=mode,
            spec=spec,
            beats_p=r_beats_p,
            beats=r_beats,
            audio_p=audio_p,
            words_p=words_p,
            raw_out=raw_out,
            final_out=final_out,
            ass_p=ass_p,
            base_vid=base_vid,
            bgm_path=bgm_path,
            bgm_vol=bgm_vol,
            max_workers=max_workers,
        )

    if ratio == "both":
        compat_final = rdir / "out/final.mp4"
        shutil.copy2(rendered_outputs["9:16"], compat_final)
        qa_target = rendered_outputs["9:16"]
        master_16x9: Path | None = rendered_outputs["16:9"]
    else:
        qa_target = rendered_outputs[ratios[0]]
        master_16x9 = rendered_outputs.get("16:9")

    qa_jpg = rdir / "qa.jpg"
    _log(rdir, "Extracting QA contact sheet...")
    video_composer.extract_qa_sheet(qa_target, qa_jpg, cols=4, samples=12)

    if (
        mode in ("head", "hybrid")
        and base_vid is not None
        and base_vid.is_file()
        and ratio in ("16:9", "both")
        and SHORTS_SCRIPT.is_file()
        and master_16x9 is not None
        and master_16x9.is_file()
    ):
        shorts_dir = rdir / "out/shorts"
        shorts_dir.mkdir(parents=True, exist_ok=True)
        _log(rdir, f"Slicing vertical 9:16 Shorts from 16:9 master ({master_16x9.name})...")
        proc = subprocess.run(
            [sys.executable, str(SHORTS_SCRIPT), "--file", str(master_16x9), "--shorts", str(shorts_dir), "--keep-source"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "").strip()[:400]
            _log(rdir, f"cut_shorts.py exited with {proc.returncode}: {err_msg}")

    qa_report = None
    if vision_qa and qa_jpg.is_file():
        try:
            _log(rdir, "Running Vision QA audit on qa.jpg...")
            qres = oc.call_worker(
                name="vision_qa",
                tier="vision",
                max_tokens=650,
                timeout_s=180,
                image_path=qa_jpg,
                budget_usd_cap=budget_cap,
                spent_tokens_so_far=spent,
                system_prompt="YouTube visual QA inspector. Return strict JSON only.",
                prompt=(
                    "Inspect this 12-frame contact sheet. Check: (1) readable captions with no overlaps, "
                    "(2) zero pill/HUD bloat or '//' separators, (3) crisp visual pacing.\n"
                    "Return JSON: {passed: boolean, issues: [string]}"
                ),
            )
            _record_usage(rdir, "qa", [qres])
            qa_report = qres["data"]
            (rdir / "qa_report.json").write_text(json.dumps(qa_report, indent=2), encoding="utf-8")
        except Exception as exc:
            _log(rdir, f"Vision QA note (non-blocking): {exc}")

    _log(rdir, f"Render completed -> {qa_target.name}")
    result = _update_run(rdir, {"status": "completed", "qa_report": qa_report})
    _auto_export(rdir, slug, run_id)
    return result


def run_full_pipeline(
    channel_slug: str,
    title: str,
    ratio: str | None = None,
    mode: str | None = None,
    force: bool = False,
    auto_approve: bool = True,
    allow_web_broll: bool = True,
    run_id: str | None = None,
    humor_style: str | None = None,
    bgm: str | None = None,
    bgm_volume_db: float = -26.0,
) -> dict[str, Any]:
    """One-click n8n-style end-to-end execution."""
    t0 = time.monotonic()
    if run_id is None:
        created = cm.create_run(
            channel_slug,
            title,
            ratio=ratio,
            mode=mode,
            force=force,
            humor_style=humor_style,
            bgm_id=bgm,
            bgm_volume_db=bgm_volume_db,
        )
        run_id = str(created["run_id"])
    rdir = _run_dir(channel_slug, run_id)
    if humor_style or bgm is not None:
        patch: dict[str, Any] = {}
        if humor_style:
            patch["humor_style"] = humor_style
        if bgm is not None:
            resolved = cm.resolve_bgm_path(bgm)
            patch["bgm_id"] = bgm
            patch["bgm_path"] = str(resolved) if resolved else ""
            patch["bgm_volume_db"] = float(bgm_volume_db)
        if patch:
            _update_run(rdir, patch)

    run_phase1(channel_slug, run_id)
    if not auto_approve:
        return _load_meta(rdir)
    p1 = json.loads((rdir / "phase1.json").read_text(encoding="utf-8"))
    best_title = (p1.get("title_options") or [title])[0]
    approve_gate1(channel_slug, run_id, approved=True, selected_title=best_title, notes="auto-approved")

    run_prepare(channel_slug, run_id)
    run_beats(channel_slug, run_id, allow_web_broll=allow_web_broll)
    approve_gate2(channel_slug, run_id, approved=True, notes="auto-approved")
    res = run_render(channel_slug, run_id, vision_qa=True)
    res["total_elapsed_s"] = round(time.monotonic() - t0, 2)
    return _update_run(rdir, {"total_elapsed_s": res["total_elapsed_s"]})


def main() -> int:
    parser = argparse.ArgumentParser(description="n8n-style parallel YouTube workflow engine.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    prun = sub.add_parser("run", help="Run full end-to-end pipeline.")
    prun.add_argument("--channel", required=True)
    prun.add_argument("--title", required=True)
    prun.add_argument("--ratio", choices=("16:9", "9:16", "both"))
    prun.add_argument("--mode", choices=("head", "headless", "hybrid"))
    prun.add_argument("--humor", choices=("genz_wit", "unhinged", "light", "none"))
    prun.add_argument("--bgm", help="Per-video BGM track ID (e.g. bgm-cipher) or local file path.")
    prun.add_argument("--bgm-db", type=float, default=-26.0)
    prun.add_argument("--force", action="store_true")
    prun.add_argument("--no-web-broll", action="store_true")
    prun.add_argument("--stop-at-gate1", action="store_true")

    for step in ("phase1", "prepare", "beats", "render"):
        ps = sub.add_parser(step)
        ps.add_argument("--channel", required=True)
        ps.add_argument("--run-id", required=True)
        if step == "render":
            ps.add_argument("--bgm", help="Optional BGM track ID or path override.")
            ps.add_argument("--bgm-db", type=float)

    args = parser.parse_args()
    if args.cmd == "run":
        out = run_full_pipeline(
            channel_slug=args.channel,
            title=args.title,
            ratio=args.ratio,
            mode=args.mode,
            force=args.force,
            auto_approve=not args.stop_at_gate1,
            allow_web_broll=not args.no_web_broll,
            humor_style=args.humor,
            bgm=args.bgm,
            bgm_volume_db=args.bgm_db,
        )
    elif args.cmd == "phase1":
        out = run_phase1(args.channel, args.run_id)
    elif args.cmd == "prepare":
        out = run_prepare(args.channel, args.run_id)
    elif args.cmd == "beats":
        out = run_beats(args.channel, args.run_id)
    elif args.cmd == "render":
        if getattr(args, "bgm", None) is not None or getattr(args, "bgm_db", None) is not None:
            rdir = _run_dir(args.channel, args.run_id)
            patch: dict[str, Any] = {}
            if getattr(args, "bgm", None) is not None:
                resolved = cm.resolve_bgm_path(args.bgm)
                patch["bgm_id"] = args.bgm
                patch["bgm_path"] = str(resolved) if resolved else ""
            if getattr(args, "bgm_db", None) is not None:
                patch["bgm_volume_db"] = float(args.bgm_db)
            _update_run(rdir, patch)
        out = run_render(args.channel, args.run_id)
    else:
        return 2
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
