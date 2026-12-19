#!/usr/bin/env python3
"""Multi-channel workspace manager, option catalog, BGM registry, and limit enforcer."""

from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import math
import os
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

WORKSPACE_ROOT = Path(__file__).resolve().parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import run_store  # noqa: E402

CHANNELS_DIR = WORKSPACE_ROOT / "channels"
CHANNELS_MD = WORKSPACE_ROOT / "CHANNELS.md"
CUSTOM_BGM_DIR = WORKSPACE_ROOT / "bgm"
STYLES_DIR = Path.home() / "Downloads/AI Video Edit - Assets/Styles folder used in the video"
AUDIO_LIB_DIR = Path.home() / ".agents/skills/directing-stickman-videos/assets/b-audio-library"
KOKORO_VOICES_BIN = Path.home() / ".local/share/youtube-video-tools/models/kokoro/voices-v1.0.bin"

CHANNEL_PRESET_SCHEMA = "vidmaker.channel-preset"
CHANNEL_PRESET_VERSION = 1

GEMINI_VOICES = [
    "Kore", "Puck", "Charon", "Aoede", "Fenrir", "Leda", "Orus", "Zephyr",
    "Callirrhoe", "Autonoe", "Enceladus", "Iapetus", "Umbriel", "Algieba",
    "Despina", "Erinome", "Algenib", "Rasalgethi", "Laomedeia", "Achernar",
    "Alnilam", "Schedar", "Gacrux", "Pulcherrima", "Achird", "Zubenelgenubi",
    "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat",
]
OPENAI_VOICES = ["alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse"]

STICKMAN_STYLES = [
    {"id": "B1", "name": "Minimal Line Art"},
    {"id": "B2", "name": "Colorful Hand-Drawn"},
    {"id": "B3", "name": "Retro TV (0 API)"},
    {"id": "B4", "name": "Survival Thriller"},
    {"id": "B5", "name": "Avatar Explainer"},
    {"id": "B6", "name": "Dynamic Meme"},
    {"id": "B7", "name": "Pixel Theater (0 API)"},
    {"id": "B8", "name": "Greek Mythology"},
    {"id": "B9", "name": "Whiteboard Sketch (0 API)"},
    {"id": "B10", "name": "Slice of Life (0 API)"},
    {"id": "none", "name": "No Stickman (Canvas + B-Roll Only)"},
]
HUMOR_PROFILES = [
    {
        "id": "genz_wit",
        "name": "Gen-Z Wit (Default — sharp dry irony, relatable analogies, zero cringe)",
    },
    {
        "id": "unhinged",
        "name": "Unhinged / Meme Heavy (rapid punchlines, chaotic self-aware humor)",
    },
    {
        "id": "light",
        "name": "Light Wit (1-2 subtle clever remarks)",
    },
    {
        "id": "none",
        "name": "Straight / Serious (zero humor)",
    },
]
DEFAULT_HUMOR_NOTES = (
    "Sharp Gen-Z dry irony, self-aware dev/student analogies, fast deadpan punchlines, "
    "and relatable exaggerations — zero forced corporate slang."
)


def slugify(name: str) -> str:
    """Convert channel or title string into a safe filesystem slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    if not slug:
        raise ValueError(f"Cannot derive valid slug from {name!r}")
    return slug


def _channel_dir(slug: str) -> Path:
    valid_slug = run_store.validate_slug(slug)
    return run_store.resolve_within_directory(CHANNELS_DIR, valid_slug, min_depth=1)


def _channel_lock_path(slug: str) -> Path:
    valid_slug = run_store.validate_slug(slug)
    return CHANNELS_DIR / f".{valid_slug}.lock"


def _normalize_channel_defaults(ch: dict[str, Any]) -> dict[str, Any]:
    ch.setdefault("tone", {"humor_style": "genz_wit", "humor_notes": DEFAULT_HUMOR_NOTES})
    ch.setdefault("default_bgm_id", "")
    ch.setdefault("default_bgm_volume_db", -26.0)
    return ch


def list_bgm_tracks() -> list[dict[str, object]]:
    """Return all available library + custom workspace background music tracks."""
    tracks: list[dict[str, object]] = []
    if CUSTOM_BGM_DIR.is_dir():
        for p in sorted(CUSTOM_BGM_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in {".mp3", ".wav", ".m4a", ".ogg"} and not p.name.startswith("._"):
                tracks.append({
                    "id": f"custom:{p.name}",
                    "title": p.stem.replace("_", " ").replace("-", " ").title(),
                    "category": "custom",
                    "tags": ["custom"],
                    "path": str(p.resolve()),
                })

    cat_file = AUDIO_LIB_DIR / "catalog.json"
    if cat_file.is_file():
        data = json.loads(cat_file.read_text(encoding="utf-8"))
        for asset in data.get("assets", []):
            if asset.get("kind") != "music":
                continue
            rel = str(asset.get("file") or asset.get("path") or "").lstrip("/")
            if not rel:
                continue
            try:
                fpath = run_store.resolve_within_directory(AUDIO_LIB_DIR, rel, min_depth=1, require_file=True)
            except ValueError:
                continue
            tracks.append({
                "id": str(asset["id"]),
                "title": str(asset.get("title") or asset["id"]),
                "category": str(asset.get("category") or "music"),
                "tags": list(asset.get("tags") or []),
                "path": str(fpath),
            })
    return tracks


def _is_run_asset_bgm(cand: Path) -> Path | None:
    """Allow BGM files stored inside `<CHANNELS_DIR>/<slug>/runs/<run_id>/assets/`."""
    try:
        resolved = run_store.resolve_within_directory(CHANNELS_DIR, cand, min_depth=5, require_file=True)
        channels_real = Path(os.path.realpath(CHANNELS_DIR))
        rel = resolved.relative_to(channels_real)
        if (
            len(rel.parts) >= 5
            and run_store.SLUG_RE.fullmatch(rel.parts[0])
            and rel.parts[1] == "runs"
            and run_store.RUN_ID_RE.fullmatch(rel.parts[2])
            and rel.parts[3] == "assets"
        ):
            return resolved
    except ValueError:
        return None
    return None


def resolve_bgm_path(
    bgm_ref: str | None,
    *,
    allow_arbitrary_path: bool = False,
    allowed_dirs: Sequence[Path] | None = None,
) -> Path | None:
    """Resolve a track ID, 'random', 'mood:<tag>', or safe path to an existing audio file."""
    if not bgm_ref or bgm_ref.strip().lower() in ("none", "off", ""):
        return None
    ref = bgm_ref.strip()
    ref_lower = ref.lower()
    tracks = list_bgm_tracks()

    if ref_lower == "random":
        existing = [Path(str(t["path"])) for t in tracks if Path(str(t["path"])).is_file()]
        return random.choice(existing) if existing else None

    if ref_lower.startswith("mood:"):
        tag = ref_lower.split(":", 1)[1].strip()
        if not tag:
            return None
        matches: list[Path] = []
        for t in tracks:
            category = str(t.get("category") or "").strip().lower()
            tags = [str(item).strip().lower() for item in (t.get("tags") or [])]
            if tag == category or tag in tags:
                p = Path(str(t["path"]))
                if p.is_file():
                    matches.append(p)
        return random.choice(matches) if matches else None

    for t in tracks:
        if t["id"] == ref:
            p = Path(str(t["path"]))
            return p if p.is_file() else None

    cand = Path(ref).expanduser()
    if allow_arbitrary_path:
        return cand.resolve() if cand.is_file() else None

    for safe_root in (CUSTOM_BGM_DIR, AUDIO_LIB_DIR, *(allowed_dirs or ())):
        try:
            return run_store.resolve_within_directory(safe_root, cand, min_depth=1, require_file=True)
        except ValueError:
            continue

    return _is_run_asset_bgm(cand)


def list_options() -> dict[str, object]:
    """Return available design recipes, stickman styles, humor profiles, BGM tracks, and TTS voices."""
    recipes_file = STYLES_DIR / "_design_recipes.json"
    surviving_16x9 = (
        {
            p.name.split("__")[0]
            for p in (STYLES_DIR / "16x9_widescreen").glob("*")
            if p.is_file() and not p.name.startswith("._")
        }
        if (STYLES_DIR / "16x9_widescreen").is_dir()
        else set()
    )
    surviving_9x16 = (
        {
            p.name.split("__")[0]
            for p in (STYLES_DIR / "9x16_vertical").glob("*")
            if p.is_file() and not p.name.startswith("._")
        }
        if (STYLES_DIR / "9x16_vertical").is_dir()
        else set()
    )

    recipes = []
    if recipes_file.is_file():
        data = json.loads(recipes_file.read_text(encoding="utf-8"))
        for rid, info in data.get("directions", {}).items():
            recipes.append({
                "id": rid,
                "name": info.get("name", rid),
                "vibe": info.get("vibe", ""),
                "has_16x9": rid in surviving_16x9,
                "has_9x16": rid in surviving_9x16,
            })

    kokoro_voices: list[str] = []
    if KOKORO_VOICES_BIN.is_file():
        try:
            import numpy as np
            npz = np.load(KOKORO_VOICES_BIN, allow_pickle=False)
            kokoro_voices = sorted(npz.files)
        except Exception:
            kokoro_voices = ["af_heart", "am_michael", "af_bella", "am_adam", "bf_emma", "bm_george"]

    return {
        "modes": ["head", "headless", "hybrid"],
        "ratios": ["16:9", "9:16", "both"],
        "design_recipes": recipes,
        "stickman_styles": STICKMAN_STYLES,
        "humor_profiles": HUMOR_PROFILES,
        "bgm_tracks": list_bgm_tracks(),
        "tts_providers": ["auto", "kokoro", "gemini", "elevenlabs", "openai", "edge"],
        "voices": {
            "kokoro": kokoro_voices,
            "gemini": GEMINI_VOICES,
            "openai": OPENAI_VOICES,
            "edge": ["en-US-AndrewMultilingualNeural", "en-US-AvaMultilingualNeural"],
        },
    }


def _default_channel_payload(
    slug: str,
    name: str,
    niche: str,
    target_audience: str,
    language: str = "en",
    mode: str = "headless",
    default_ratio: str = "9:16",
    design_recipe: str = "d01_braun_swiss_orange",
    stickman_style: str = "B6",
    humor_style: str = "genz_wit",
    humor_notes: str = DEFAULT_HUMOR_NOTES,
    voice_provider: str = "kokoro",
    voice_id: str = "af_heart",
    speed: float = 1.0,
    avg_views: int = 0,
    ctr_pct: float = 0.0,
    avd_pct: float = 0.0,
    primary_traffic: str = "Browse / Shorts Feed",
    banned_topics: list[str] | None = None,
    notes: str = "",
    max_daily_runs: int = 5,
    max_concurrent_workers: int = 4,
    budget_usd_cap: float = 2.0,
    default_bgm_id: str = "",
    default_bgm_volume_db: float = -26.0,
) -> dict[str, object]:
    now_iso = datetime.now(timezone.utc).isoformat()
    return {
        "slug": slug,
        "name": name,
        "niche": niche,
        "target_audience": target_audience,
        "language": language,
        "mode": mode,
        "default_ratio": default_ratio,
        "default_bgm_id": default_bgm_id,
        "default_bgm_volume_db": float(default_bgm_volume_db),
        "visual_style": {
            "design_recipe": design_recipe,
            "stickman_style": stickman_style,
            "max_beat_sec_long": 4.0,
            "max_beat_sec_shorts": 3.0,
            "animation_speed_mult": 1.5,
        },
        "tone": {
            "humor_style": humor_style,
            "humor_notes": humor_notes,
        },
        "voice": {
            "provider": voice_provider,
            "voice_id": voice_id,
            "speed": speed,
            "comma_ms": 120,
            "period_ms": 185,
            "max_gap_ms": 85,
            "tail_ms": 30,
        },
        "baseline": {
            "avg_views": avg_views,
            "ctr_pct": ctr_pct,
            "avd_pct": avd_pct,
            "primary_traffic": primary_traffic,
        },
        "guardrails": {
            "banned_topics": banned_topics or [],
            "notes": notes,
        },
        "limits": {
            "max_daily_runs": max_daily_runs,
            "max_concurrent_workers": max_concurrent_workers,
            "budget_usd_cap": budget_usd_cap,
        },
        "created_at": now_iso,
        "updated_at": now_iso,
    }


def list_channels() -> list[dict[str, object]]:
    """Return all configured channel configs sorted by slug."""
    if not CHANNELS_DIR.is_dir():
        return []
    out = []
    for cfg in sorted(CHANNELS_DIR.glob("*/channel.json")):
        try:
            run_store.validate_slug(cfg.parent.name)
            run_store.resolve_within_directory(CHANNELS_DIR, cfg.parent, min_depth=1)
        except ValueError:
            continue
        ch = json.loads(cfg.read_text(encoding="utf-8"))
        out.append(_normalize_channel_defaults(ch))
    return out


def _read_channel_json(slug: str, cfg_path: Path) -> dict[str, Any]:
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Channel {slug!r} not found at {cfg_path}")
    return _normalize_channel_defaults(json.loads(cfg_path.read_text(encoding="utf-8")))


def get_channel(slug: str) -> dict[str, object]:
    """Load a single channel's configuration."""
    ch_dir = _channel_dir(slug)
    return _read_channel_json(slug, ch_dir / "channel.json")


def sync_channels_md() -> Path:
    """Regenerate CHANNELS.md from all channels/*/channel.json files."""
    with run_store.lock_path(CHANNELS_DIR / ".sync_md.lock"):
        channels = list_channels()
        lines = [
            "# YouTube Channels Registry",
            "",
            "> Auto-generated from `channels/*/channel.json` by `channel_manager.py`. Do not edit manually if using the Web UI/CLI.",
            "",
        ]
        if not channels:
            lines.append("_No channels created yet. Use the Web UI or `python3 channel_manager.py create-channel ...` to add one._")
        else:
            for ch in channels:
                vs = ch.get("visual_style") or {}
                vo = ch.get("voice") or {}
                bl = ch.get("baseline") or {}
                lm = ch.get("limits") or {}
                gr = ch.get("guardrails") or {}
                tn = ch.get("tone") or {}
                slug = ch.get("slug", "")
                name = ch.get("name", slug)
                niche = ch.get("niche", "")
                audience = ch.get("target_audience", "")
                lang = ch.get("language", "en")
                mode = ch.get("mode", "headless")
                ratio = ch.get("default_ratio", "9:16")
                lines.extend([
                    f"## Channel: {slug} ({name})",
                    f"- **Workspace:** `channels/{slug}/`",
                    f"- **Niche & Audience:** {niche} — {audience} (`{lang}`)",
                    f"- **Mode & Ratio:** `{mode}` | `{ratio}`",
                    f"- **Visual Style:** `{vs.get('design_recipe', 'd01_braun_swiss_orange')}` + Stickman `{vs.get('stickman_style', 'B6')}` (max beat `{vs.get('max_beat_sec_shorts', 3.0)}s` Shorts / `{vs.get('max_beat_sec_long', 4.0)}s` Long, `{vs.get('animation_speed_mult', 1.5)}x` motion)",
                    f"- **Tone & Humor:** `{tn.get('humor_style', 'genz_wit')}` — {tn.get('humor_notes', DEFAULT_HUMOR_NOTES)}",
                    f"- **Voice:** `{vo.get('provider', 'kokoro')}` (`{vo.get('voice_id', 'af_heart')}`, speed `{vo.get('speed', 1.0)}x`, `,` `{vo.get('comma_ms', 120)}ms`, `.` `{vo.get('period_ms', 185)}ms`, tail `{vo.get('tail_ms', 30)}ms`)",
                    f"- **Baseline:** {bl.get('avg_views', 0)} views | {bl.get('ctr_pct', 0.0)}% CTR | {bl.get('avd_pct', 0.0)}% AVD | {bl.get('primary_traffic', 'Browse / Shorts Feed')}",
                    f"- **Limits:** max `{lm.get('max_daily_runs', 5)}` runs/day | `{lm.get('max_concurrent_workers', 4)}` parallel workers | `${float(lm.get('budget_usd_cap', 2.0)):.2f}` cap/run",
                    f"- **Guardrails:** banned={gr.get('banned_topics') or 'none'} | {gr.get('notes') or 'standard anti-bloat & YouTube policy gates'}",
                    "",
                ])
        run_store.atomic_write_text(CHANNELS_MD, "\n".join(lines).rstrip() + "\n")
        return CHANNELS_MD


def _derive_target_slug(slug: str | None, name: str) -> str:
    if slug is not None and slug != "":
        return run_store.validate_slug(slug)
    derived = slugify(name)[:64].rstrip("-")
    return run_store.validate_slug(derived)


def create_channel(
    name: str,
    niche: str,
    target_audience: str,
    slug: str | None = None,
    **kwargs: object,
) -> dict[str, object]:
    """Create an isolated channel workspace and register it in CHANNELS.md."""
    ch_slug = _derive_target_slug(slug, name)
    ch_dir = _channel_dir(ch_slug)
    with run_store.lock_path(_channel_lock_path(ch_slug)):
        if (ch_dir / "channel.json").exists():
            raise FileExistsError(f"Channel {ch_slug!r} already exists")

        (ch_dir / "runs").mkdir(parents=True, exist_ok=True)
        payload = _default_channel_payload(slug=ch_slug, name=name, niche=niche, target_audience=target_audience, **kwargs)
        run_store.atomic_write_json(ch_dir / "channel.json", payload)

        eval_csv = ch_dir / "eval_history.csv"
        if not eval_csv.exists():
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["run_id", "title", "predicted", "actual", "views", "ctr_pct", "avd_pct", "notes"])
            run_store.atomic_write_text(eval_csv, buf.getvalue())

        run_store.atomic_write_text(
            ch_dir / "README.md",
            f"# {name} (`{ch_slug}`)\n\n"
            f"- **Niche:** {niche}\n"
            f"- **Audience:** {target_audience}\n"
            f"- **Config:** [channel.json](./channel.json)\n"
            f"- **Evaluation Log:** [eval_history.csv](./eval_history.csv)\n",
        )
    sync_channels_md()
    return payload


def update_channel(slug: str, updates: dict[str, object]) -> dict[str, object]:
    """Deep-merge top-level or nested fields into channel.json and resync CHANNELS.md."""
    ch_dir = _channel_dir(slug)
    cfg_path = ch_dir / "channel.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Channel {slug!r} not found at {cfg_path}")

    with run_store.lock_path(_channel_lock_path(slug)):
        ch = _read_channel_json(slug, cfg_path)
        for k, v in updates.items():
            if isinstance(v, dict) and isinstance(ch.get(k), dict):
                ch[k].update(v)
            else:
                ch[k] = v
        ch["updated_at"] = datetime.now(timezone.utc).isoformat()
        run_store.atomic_write_json(cfg_path, ch)
    sync_channels_md()
    return ch


def count_today_runs(runs_dir: Path, today_prefix: str) -> int:
    """Count today's runs, excluding crashed runs whose status starts with 'error:'."""
    if not runs_dir.is_dir():
        return 0
    count = 0
    for rdir in runs_dir.glob(f"{today_prefix}_*"):
        if not rdir.is_dir():
            continue
        meta_p = rdir / "run.json"
        if meta_p.is_file():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if str(meta.get("status", "")).startswith("error:"):
                    continue
            except Exception:
                pass
        count += 1
    return count


_count_today_runs = count_today_runs


def _normalize_target_duration_s(value: float | int | str | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        dur = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid target_duration_s: {value!r}") from exc
    if not math.isfinite(dur) or dur < 10.0 or dur > 3600.0:
        raise ValueError("target_duration_s must be between 10 and 3600 seconds")
    return round(dur, 1)


def create_run(
    channel_slug: str,
    title: str,
    ratio: str | None = None,
    mode: str | None = None,
    force: bool = False,
    humor_style: str | None = None,
    bgm_id: str | None = None,
    bgm_path: str | None = None,
    bgm_volume_db: float | None = None,
    allow_arbitrary_bgm_path: bool = False,
    b_rules: dict[str, Any] | None = None,
    target_duration_s: float | None = None,
) -> dict[str, object]:
    """Create a per-video run directory while enforcing the channel's max_daily_runs limit."""
    ch_dir = _channel_dir(channel_slug)
    cfg_path = ch_dir / "channel.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Channel {channel_slug!r} not found at {cfg_path}")

    with run_store.lock_path(_channel_lock_path(channel_slug)):
        ch = _read_channel_json(channel_slug, cfg_path)
        runs_dir = ch_dir / "runs"
        now = datetime.now(timezone.utc)
        today_prefix = now.strftime("%Y%m%d")
        today_runs_count = count_today_runs(runs_dir, today_prefix)
        limit = int((ch.get("limits") or {}).get("max_daily_runs", 5))
        if not force and today_runs_count >= limit:
            raise RuntimeError(f"Daily run limit reached for {channel_slug} ({today_runs_count}/{limit}). Pass --force to override.")

        bgm_path_clean = (bgm_path or "").strip()
        if bgm_id is None and not bgm_path_clean:
            bgm_id_clean = str(ch.get("default_bgm_id") or "").strip()
        else:
            bgm_id_clean = (bgm_id or "").strip()

        resolved_bgm: Path | None = None
        if bgm_path_clean:
            resolved_bgm = resolve_bgm_path(bgm_path_clean, allow_arbitrary_path=allow_arbitrary_bgm_path)
            if resolved_bgm is None:
                raise ValueError(f"BGM path not found: {bgm_path}")
        if bgm_id_clean and bgm_id_clean.lower() not in ("none", "off"):
            resolved_from_id = resolve_bgm_path(bgm_id_clean, allow_arbitrary_path=allow_arbitrary_bgm_path)
            if resolved_from_id is None:
                raise ValueError(f"BGM track not found: {bgm_id_clean}")
            if resolved_bgm is None:
                resolved_bgm = resolved_from_id

        effective_bgm_db = float(ch.get("default_bgm_volume_db", -26.0) if bgm_volume_db is None else bgm_volume_db)

        hms = now.strftime("%H%M%S")
        title_slug = slugify(title)[:36].rstrip("-") or "run"
        run_id = ""
        run_dir: Path | None = None
        for _ in range(16):
            candidate_id = f"{today_prefix}_{hms}_{uuid4().hex[:4]}_{title_slug}"
            run_store.validate_run_id(candidate_id)
            candidate_dir = run_store.run_dir_for(CHANNELS_DIR, channel_slug, candidate_id)
            if not candidate_dir.exists():
                run_id = candidate_id
                run_dir = candidate_dir
                break
        if run_dir is None:
            raise RuntimeError("Failed to allocate unique run_id")

        for sub in ("assets", "broll", "out"):
            (run_dir / sub).mkdir(parents=True, exist_ok=True)

        stored_bgm_id = "" if bgm_id_clean.lower() in ("none", "off", "") else bgm_id_clean
        import broll_engine  # local import to avoid circular dependency

        effective_b_rules = broll_engine.normalize_b_rules(
            b_rules if b_rules is not None else ch.get("default_b_rules")
        )
        normalized_target_duration_s = _normalize_target_duration_s(target_duration_s)
        run_meta = {
            "run_id": run_id,
            "channel_slug": channel_slug,
            "title": title,
            "mode": mode or ch["mode"],
            "ratio": ratio or ch["default_ratio"],
            "target_duration_s": normalized_target_duration_s,
            "humor_style": humor_style or (ch.get("tone") or {}).get("humor_style", "genz_wit"),
            "bgm_id": stored_bgm_id,
            "bgm_path": str(resolved_bgm) if resolved_bgm else "",
            "bgm_volume_db": effective_bgm_db,
            "b_rules": effective_b_rules,
            "status": "phase1_pending",
            "gate1_approved": False,
            "gate2_approved": False,
            "created_at": now.isoformat(),
        }
        run_store.atomic_write_json(run_dir / "run.json", run_meta)
        return {"run_dir": str(run_dir), **run_meta}


def _strip_host_paths(value: Any) -> Any:
    """Recursively strip host-specific `bgm_path` entries and path-like BGM IDs from presets."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if k == "bgm_path":
                continue
            if k == "default_bgm_id" and isinstance(v, str):
                trimmed = v.strip()
                if trimmed.startswith("~") or "/" in trimmed or "\\" in trimmed:
                    cleaned[k] = ""
                else:
                    cleaned[k] = trimmed
            else:
                cleaned[k] = _strip_host_paths(v)
        return cleaned
    if isinstance(value, list):
        return [_strip_host_paths(item) for item in value]
    return copy.deepcopy(value)


def export_channel_preset(slug: str) -> dict[str, Any]:
    """Export a portable channel configuration preset stripped of host-specific paths."""
    ch = get_channel(slug)
    bl = ch.get("baseline") or {}
    channel_payload = _strip_host_paths({
        "name": ch.get("name", slug),
        "niche": ch.get("niche", ""),
        "target_audience": ch.get("target_audience", ""),
        "language": ch.get("language", "en"),
        "mode": ch.get("mode", "headless"),
        "default_ratio": ch.get("default_ratio", "9:16"),
        "default_bgm_id": ch.get("default_bgm_id", ""),
        "default_bgm_volume_db": float(ch.get("default_bgm_volume_db", -26.0)),
        "visual_style": ch.get("visual_style") or {},
        "tone": ch.get("tone") or {},
        "voice": ch.get("voice") or {},
        "baseline": {
            "primary_traffic": bl.get("primary_traffic", "Browse / Shorts Feed"),
        },
        "guardrails": ch.get("guardrails") or {},
        "limits": ch.get("limits") or {},
    })
    return {
        "schema": CHANNEL_PRESET_SCHEMA,
        "version": CHANNEL_PRESET_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "channel": channel_payload,
    }


def import_channel_preset(
    preset: dict[str, Any],
    new_slug: str | None = None,
    new_name: str | None = None,
) -> dict[str, Any]:
    """Create a new channel workspace from an exported preset dict."""
    if not isinstance(preset, dict):
        raise ValueError("Channel preset must be a JSON object")
    if "schema" in preset and preset["schema"] != CHANNEL_PRESET_SCHEMA:
        raise ValueError(f"Unsupported channel preset schema: {preset.get('schema')!r}")
    if "version" in preset and preset["version"] != CHANNEL_PRESET_VERSION:
        raise ValueError(f"Unsupported channel preset version: {preset.get('version')!r}")

    raw_channel = preset["channel"] if "channel" in preset else preset
    if not isinstance(raw_channel, dict):
        raise ValueError("Channel preset must contain a 'channel' object")

    src = _strip_host_paths(raw_channel)
    name = str(new_name if new_name is not None else src.get("name") or "").strip()
    if not name:
        raise ValueError("Channel name is required in preset or new_name")

    niche = str(src.get("niche") or "").strip()
    target_audience = str(src.get("target_audience") or "").strip()
    if not niche or not target_audience:
        raise ValueError("Channel preset must include niche and target_audience")

    target_slug = _derive_target_slug(new_slug, name)
    vs = src.get("visual_style") or {}
    tn = src.get("tone") or {}
    vo = src.get("voice") or {}
    gr = src.get("guardrails") or {}
    lm = src.get("limits") or {}
    bl = src.get("baseline") or {}

    created = create_channel(
        name=name,
        niche=niche,
        target_audience=target_audience,
        slug=target_slug,
        language=str(src.get("language") or "en"),
        mode=str(src.get("mode") or "headless"),
        default_ratio=str(src.get("default_ratio") or "9:16"),
        design_recipe=str(vs.get("design_recipe") or "d01_braun_swiss_orange"),
        stickman_style=str(vs.get("stickman_style") or "B6"),
        humor_style=str(tn.get("humor_style") or "genz_wit"),
        humor_notes=str(tn.get("humor_notes") or DEFAULT_HUMOR_NOTES),
        voice_provider=str(vo.get("provider") or "kokoro"),
        voice_id=str(vo.get("voice_id") or "af_heart"),
        speed=float(vo.get("speed", 1.0)),
        primary_traffic=str(bl.get("primary_traffic") or "Browse / Shorts Feed"),
        banned_topics=list(gr.get("banned_topics") or []),
        notes=str(gr.get("notes") or ""),
        max_daily_runs=int(lm.get("max_daily_runs", 5)),
        max_concurrent_workers=int(lm.get("max_concurrent_workers", 4)),
        budget_usd_cap=float(lm.get("budget_usd_cap", 2.0)),
        default_bgm_id=str(src.get("default_bgm_id") or ""),
        default_bgm_volume_db=float(src.get("default_bgm_volume_db", -26.0)),
    )

    nested_updates: dict[str, object] = {}
    extra_vs = {k: vs[k] for k in ("max_beat_sec_long", "max_beat_sec_shorts", "animation_speed_mult") if k in vs}
    if extra_vs:
        nested_updates["visual_style"] = extra_vs
    extra_vo = {k: vo[k] for k in ("comma_ms", "period_ms", "max_gap_ms", "tail_ms") if k in vo}
    if extra_vo:
        nested_updates["voice"] = extra_vo
    if nested_updates:
        return update_channel(target_slug, nested_updates)
    return created


def duplicate_channel(
    source_slug: str,
    new_name: str,
    new_slug: str | None = None,
) -> dict[str, Any]:
    """Clone an existing channel's portable configuration into a fresh channel workspace."""
    preset = export_channel_preset(source_slug)
    return import_channel_preset(preset, new_slug=new_slug, new_name=new_name)


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-channel workspace & limit manager.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-options", help="Print available styles, humor profiles, BGM tracks, and voices.")
    sub.add_parser("list-channels", help="List all configured channels as JSON.")
    sub.add_parser("sync-md", help="Regenerate CHANNELS.md.")

    pc = sub.add_parser("create-channel", help="Create a new channel workspace.")
    pc.add_argument("--name", required=True)
    pc.add_argument("--slug")
    pc.add_argument("--niche", required=True)
    pc.add_argument("--audience", required=True)
    pc.add_argument("--language", default="en")
    pc.add_argument("--mode", choices=("head", "headless", "hybrid"), default="headless")
    pc.add_argument("--ratio", choices=("16:9", "9:16", "both"), default="9:16")
    pc.add_argument("--recipe", default="d01_braun_swiss_orange")
    pc.add_argument("--stickman", default="B6")
    pc.add_argument("--humor", default="genz_wit", choices=("genz_wit", "unhinged", "light", "none"))
    pc.add_argument("--humor-notes", default=DEFAULT_HUMOR_NOTES)
    pc.add_argument("--voice-provider", default="kokoro")
    pc.add_argument("--voice-id", default="af_heart")
    pc.add_argument("--speed", type=float, default=1.0)
    pc.add_argument("--avg-views", type=int, default=0)
    pc.add_argument("--ctr", type=float, default=0.0)
    pc.add_argument("--avd", type=float, default=0.0)
    pc.add_argument("--max-daily-runs", type=int, default=5)
    pc.add_argument("--max-workers", type=int, default=4)
    pc.add_argument("--budget-cap", type=float, default=2.0)
    pc.add_argument("--notes", default="")

    pr = sub.add_parser("create-run", help="Create a video run workspace under a channel.")
    pr.add_argument("--channel", required=True)
    pr.add_argument("--title", required=True)
    pr.add_argument("--ratio", choices=("16:9", "9:16", "both"))
    pr.add_argument("--mode", choices=("head", "headless", "hybrid"))
    pr.add_argument("--humor", choices=("genz_wit", "unhinged", "light", "none"))
    pr.add_argument("--bgm", help="Library track ID (e.g. bgm-cipher) or local file path.")
    pr.add_argument("--bgm-db", type=float, default=-26.0)
    pr.add_argument("--target-duration-s", type=float, default=None, help="Optional target video length in seconds (10-3600).")
    pr.add_argument("--force", action="store_true")

    args = parser.parse_args()
    if args.cmd == "list-options":
        print(json.dumps(list_options(), indent=2))
    elif args.cmd == "list-channels":
        print(json.dumps(list_channels(), indent=2))
    elif args.cmd == "sync-md":
        p = sync_channels_md()
        print(json.dumps({"synced": str(p)}))
    elif args.cmd == "create-channel":
        res = create_channel(
            name=args.name,
            slug=args.slug,
            niche=args.niche,
            target_audience=args.audience,
            language=args.language,
            mode=args.mode,
            default_ratio=args.ratio,
            design_recipe=args.recipe,
            stickman_style=args.stickman,
            humor_style=args.humor,
            humor_notes=args.humor_notes,
            voice_provider=args.voice_provider,
            voice_id=args.voice_id,
            speed=args.speed,
            avg_views=args.avg_views,
            ctr_pct=args.ctr,
            avd_pct=args.avd,
            max_daily_runs=args.max_daily_runs,
            max_concurrent_workers=args.max_workers,
            budget_usd_cap=args.budget_cap,
            notes=args.notes,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "create-run":
        print(json.dumps(
            create_run(
                args.channel,
                args.title,
                ratio=args.ratio,
                mode=args.mode,
                force=args.force,
                humor_style=args.humor,
                bgm_id=args.bgm,
                bgm_volume_db=args.bgm_db,
                allow_arbitrary_bgm_path=True,
                target_duration_s=args.target_duration_s,
            ),
            indent=2,
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
