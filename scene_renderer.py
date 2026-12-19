#!/usr/bin/env python3
"""Reusable parameterized d01-d10 + Stickman B1-B10 Playwright scene renderer (parallel)."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

STYLES_DIR = Path.home() / "Downloads/AI Video Edit - Assets/Styles folder used in the video"
RECIPES_JSON = STYLES_DIR / "_design_recipes.json"
CHROMIUM_PATH = "/usr/bin/chromium"
SCENE_RENDERER_VERSION = "canvas-v2"

_NVENC_MAX_SESSIONS = max(1, int(os.environ.get("VIDMAKER_NVENC_MAX_SESSIONS", "3")))
_NVENC_SEMAPHORE = threading.Semaphore(_NVENC_MAX_SESSIONS)


@contextmanager
def _gpu_monitor_session(enabled: bool | None = None):
    """Optionally sample GPU/NVENC utilization and VRAM via nvidia-smi every 0.5s."""
    is_enabled = (
        bool(enabled)
        if enabled is not None
        else os.environ.get("VIDMAKER_GPU_MONITOR", "").strip().lower() in ("1", "true", "yes")
    )
    if not is_enabled:
        yield
        return

    stop_event = threading.Event()
    samples: list[tuple[float, float, float]] = []

    def _sample_loop() -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.encoder,memory.used",
            "--format=csv,noheader,nounits",
        ]
        while not stop_event.is_set():
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=2.0)
                if res.returncode == 0 and res.stdout:
                    for line in res.stdout.strip().splitlines():
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) >= 3:
                            try:
                                samples.append((float(parts[0]), float(parts[1]), float(parts[2])))
                            except ValueError:
                                continue
            except FileNotFoundError:
                break
            except (OSError, subprocess.SubprocessError):
                pass
            stop_event.wait(0.5)

    thread = threading.Thread(target=_sample_loop, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop_event.set()
        thread.join(timeout=2.0)
        if samples:
            gpu_vals = [s[0] for s in samples]
            enc_vals = [s[1] for s in samples]
            mem_vals = [s[2] for s in samples]
            print(
                f"[gpu-monitor] samples={len(samples)} "
                f"gpu_util(avg={sum(gpu_vals) / len(gpu_vals):.1f}%, peak={max(gpu_vals):.1f}%) "
                f"enc_util(avg={sum(enc_vals) / len(enc_vals):.1f}%, peak={max(enc_vals):.1f}%) "
                f"vram_mib(avg={sum(mem_vals) / len(mem_vals):.1f}, peak={max(mem_vals):.1f})"
            )

STAGE_ORIGIN = "http://stage.local"
STAGE_HTML_URL = f"{STAGE_ORIGIN}/stage.html"
STAGE_FONTS_PREFIX = f"{STAGE_ORIGIN}/fonts/"

ALLOWED_TEMPLATES = (
    "kinetic_title",
    "metric_hero",
    "three_pillars",
    "compare_split",
    "flow_pipeline",
    "cluster_scatter",
    "code_spotlight",
    "stickman_act",
)
ALLOWED_STICKMAN_STYLES = (
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "B9",
    "B10",
    "none",
)
ALLOWED_STICKMAN_ACTIONS = (
    "point",
    "wave",
    "explain",
    "celebrate",
    "jump",
    "hype",
    "cheer",
    "think",
    "confused",
    "ponder",
    "shock",
    "surprised",
    "panic",
    "wow",
    "walk",
    "shrug",
    "facepalm",
    "idle",
    "none",
)

# Exact settle times (seconds) derived from easing durations in window.renderSpec.
# All easing helpers clamp at t >= 1.0, so frames after settle_s are pixel-identical
# whenever stickman_style == "none" and template != "stickman_act".
TEMPLATE_SETTLE_TIMES_S: dict[str, float] = {
    "kinetic_title": 0.46,
    "metric_hero": 0.48,
    "three_pillars": 0.56,
    "compare_split": 0.44,
    "flow_pipeline": 0.60,
    "cluster_scatter": 0.65,
    "code_spotlight": 0.36,
}

TITLE_MAX_LEN = 120
METRIC_MAX_LEN = 40
ITEMS_MAX_COUNT = 4
ITEM_MAX_LEN = 80

_CSS_HEX_RE = re.compile(r"^#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{4}|[0-9A-Fa-f]{6}|[0-9A-Fa-f]{8})$")
_CSS_RGB_RE = re.compile(
    r"^rgba?\(\s*(?:25[0-5]|2[0-4]\d|1?\d?\d)\s*,\s*(?:25[0-5]|2[0-4]\d|1?\d?\d)\s*,\s*(?:25[0-5]|2[0-4]\d|1?\d?\d)"
    r"(?:\s*,\s*(?:0(?:\.\d+)?|1(?:\.0+)?|\.\d+))?\s*\)$"
)
_SAFE_NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")

FONT_FILES = {
    "sans_black": Path("/usr/share/fonts/noto/NotoSans-Black.ttf"),
    "sans_bold": Path("/usr/share/fonts/noto/NotoSans-Bold.ttf"),
    "sans_reg": Path("/usr/share/fonts/noto/NotoSans-Regular.ttf"),
    "mono_bold": Path("/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Bold.ttf"),
    "mono_reg": Path("/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Regular.ttf"),
    "serif_bold": Path("/usr/share/fonts/liberation/LiberationSerif-Bold.ttf"),
}

FALLBACK_PALETTE = {
    "canvas_bg": "#F2F2EE",
    "canvas_bg_grad": None,
    "card_surface": "#FFFFFF",
    "card_fill": "#FFFFFF",
    "card_border": "rgba(17, 21, 28, 0.09)",
    "grid_line": "rgba(17, 17, 17, 0.075)",
    "grid_minor": "",
    "intersection_dot": "",
    "dot_matrix": "",
    "text_primary": "#111111",
    "text_secondary": "#7A7A75",
    "ink_border": "#111111",
    "accent_primary": "#E62E2D",
    "accent_secondary": "#0055FF",
    "accent_yellow": "#FFE600",
    "accent_mint": "#A7F3D0",
    "accent_emerald": "#059669",
    "grid_step": 96,
    "is_dots": False,
    "is_serif": False,
    "is_brutal": False,
    "is_frosted": False,
    "is_tactile": False,
}

RECIPE_FALLBACKS: dict[str, dict[str, Any]] = {
    "d04_frosted_ice_glass": {
        "canvas_bg": "#F2F7FC",
        "canvas_bg_grad": ["#F8FBFF", "#EAF1F8"],
        "card_surface": "#FFFFFF",
        "card_fill": "rgba(255, 255, 255, 0.78)",
        "card_border": "#FFFFFF",
        "grid_line": "rgba(15, 23, 42, 0.055)",
        "grid_step": 48,
        "text_primary": "#0F172A",
        "text_secondary": "#64748B",
        "accent_primary": "#FF5A1F",
        "accent_secondary": "#0284C7",
        "is_frosted": True,
    },
    "d05_neo_brutalist_zine": {
        "canvas_bg": "#F7F7F2",
        "card_surface": "#FFFFFF",
        "card_fill": "#FFFFFF",
        "card_border": "#111111",
        "grid_line": "#BDBDB2",
        "grid_step": 36,
        "text_primary": "#111111",
        "text_secondary": "#52524E",
        "ink_border": "#111111",
        "accent_yellow": "#FFE600",
        "accent_mint": "#A7F3D0",
        "accent_emerald": "#059669",
        "accent_primary": "#059669",
        "accent_secondary": "#FFE600",
        "is_dots": True,
        "is_brutal": True,
    },
    "d06_cad_cyanotype_light": {
        "canvas_bg": "#F3F8FC",
        "card_surface": "#FFFFFF",
        "card_fill": "#FFFFFF",
        "grid_line": "rgba(2, 132, 199, 0.11)",
        "grid_minor": "rgba(2, 132, 199, 0.04)",
        "grid_step": 80,
        "text_primary": "#0C2338",
        "text_secondary": "#5B7287",
        "accent_primary": "#0284C7",
        "accent_secondary": "#F59E0B",
    },
    "d09_macos_ide_indigo": {
        "canvas_bg": "#F4F5FB",
        "card_surface": "#FFFFFF",
        "card_fill": "#FFFFFF",
        "grid_line": "#C7CEEA",
        "dot_matrix": "#C7CEEA",
        "grid_step": 32,
        "text_primary": "#1E1B4B",
        "text_secondary": "#5B5F8D",
        "accent_primary": "#4F46E5",
        "accent_secondary": "#0284C7",
        "is_dots": True,
    },
    "d10_tactile_3d": {
        "canvas_bg": "#F4F6FA",
        "card_surface": "#FFFFFF",
        "card_fill": "#FFFFFF",
        "card_border": "rgba(15, 23, 42, 0.08)",
        "grid_line": "rgba(15, 23, 42, 0.06)",
        "grid_step": 72,
        "text_primary": "#0F172A",
        "text_secondary": "#64748B",
        "accent_primary": "#0055FF",
        "accent_secondary": "#FF5500",
        "is_tactile": True,
    },
}


def load_palette(recipe_id: str) -> dict[str, Any]:
    """Extract clean hex/grid tokens for recipe_id (d01-d10) from _design_recipes.json."""
    out = dict(FALLBACK_PALETTE)
    if recipe_id in RECIPE_FALLBACKS:
        out.update(RECIPE_FALLBACKS[recipe_id])
    if not RECIPES_JSON.is_file():
        return out

    data = json.loads(RECIPES_JSON.read_text(encoding="utf-8"))
    info = (data.get("directions") or {}).get(recipe_id) or {}
    if not info:
        return out

    grid_spec = str(info.get("grid_spec") or "")
    step_match = re.search(r"(\d+)\s*px", grid_spec)
    if step_match:
        out["grid_step"] = max(16, int(step_match.group(1)))

    pal = info.get("palette") or {}
    if pal:
        bg_raw = str(pal.get("canvas_bg") or out["canvas_bg"])
        if bg_raw.startswith("radial-gradient"):
            hexes = re.findall(r"#[0-9A-Fa-f]{6}", bg_raw)
            if len(hexes) >= 2:
                out["canvas_bg_grad"] = [hexes[0], hexes[1]]
                out["canvas_bg"] = hexes[0]
            else:
                out["canvas_bg"] = hexes[0] if hexes else "#F4F8FC"
        else:
            out["canvas_bg"] = bg_raw

        card_raw = str(pal.get("card_surface") or pal.get("surface_contrast") or out["card_surface"])
        if "backdrop-filter" in card_raw or " with " in card_raw:
            rgba_m = re.search(r"rgba\([^)]+\)", card_raw)
            out["card_fill"] = rgba_m.group(0) if rgba_m else "rgba(255, 255, 255, 0.78)"
            out["card_surface"] = "#FFFFFF"
            out["is_frosted"] = True
        else:
            out["card_surface"] = card_raw
            out["card_fill"] = card_raw

        if pal.get("card_border"):
            border_raw = str(pal["card_border"])
            b_hex = re.search(r"#[0-9A-Fa-f]{6}|rgba\([^)]+\)", border_raw)
            out["card_border"] = b_hex.group(0) if b_hex else border_raw

        spec_hex = re.search(r"#[0-9A-Fa-f]{6}", grid_spec)
        grid_val = (
            pal.get("dot_matrix")
            or pal.get("grid_line")
            or pal.get("grid_major")
            or (spec_hex.group(0) if spec_hex else None)
            or out["grid_line"]
        )
        out["grid_line"] = str(grid_val)
        if pal.get("grid_minor"):
            out["grid_minor"] = str(pal["grid_minor"])
        if pal.get("intersection_dot"):
            out["intersection_dot"] = str(pal["intersection_dot"])
        if pal.get("dot_matrix"):
            out["dot_matrix"] = str(pal["dot_matrix"])

        for k in ("ink_border", "accent_yellow", "accent_mint", "accent_emerald"):
            if pal.get(k):
                out[k] = str(pal[k])

        out["text_primary"] = str(pal.get("text_primary") or pal.get("ink_border") or out["text_primary"])
        out["text_secondary"] = str(pal.get("text_secondary") or pal.get("text_muted") or out["text_secondary"])
        out["accent_primary"] = str(pal.get("accent_primary") or pal.get("accent_emerald") or out["accent_primary"])
        out["accent_secondary"] = str(
            pal.get("accent_secondary")
            or pal.get("accent_positive")
            or pal.get("accent_yellow")
            or out["accent_secondary"]
        )

    gs_l = grid_spec.lower()
    out["is_dots"] = ("dot-matrix" in gs_l) or ("dot matrix" in gs_l) or ("dot_matrix" in pal) or bool(out.get("is_dots"))
    out["is_serif"] = "serif" in str((info.get("fonts") or {}).get("display", "")).lower()
    out["is_brutal"] = ("brutal" in recipe_id) or ("ink_border" in pal) or bool(out.get("is_brutal"))
    out["is_frosted"] = ("frosted" in recipe_id) or ("glass" in recipe_id) or bool(out.get("is_frosted"))
    out["is_tactile"] = ("tactile" in recipe_id) or bool(out.get("is_tactile"))
    if out["is_brutal"]:
        out["card_border"] = out.get("ink_border") or out["text_primary"]
    return validate_palette(out)


def _validate_css_color(value: Any, fallback: str, allow_empty: bool = False) -> str:
    """Validate a CSS color token against strict hex/rgb/rgba allowlists."""
    if value is None:
        return "" if allow_empty else fallback
    s = str(value).strip()
    if not s:
        return "" if allow_empty else fallback
    if _CSS_HEX_RE.fullmatch(s) or _CSS_RGB_RE.fullmatch(s):
        return s
    return "" if allow_empty else fallback


def _validate_safe_int(value: Any, fallback: int, minimum: int = 1, maximum: int = 8192) -> int:
    """Validate a numeric CSS/dimension value via strict digit allowlist."""
    if isinstance(value, bool):
        return fallback
    s = str(value).strip()
    if not _SAFE_NUM_RE.fullmatch(s):
        return fallback
    num = int(float(s))
    return max(minimum, min(maximum, num))


def validate_palette(palette: dict[str, Any]) -> dict[str, Any]:
    """Sanitize all palette CSS colors, numbers, and booleans before emitting HTML/CSS."""
    src = palette if isinstance(palette, dict) else {}
    out = dict(FALLBACK_PALETTE)
    optional_empty_keys = {"grid_minor", "intersection_dot", "dot_matrix"}
    color_keys = (
        "canvas_bg",
        "card_surface",
        "card_fill",
        "card_border",
        "grid_line",
        "grid_minor",
        "intersection_dot",
        "dot_matrix",
        "text_primary",
        "text_secondary",
        "ink_border",
        "accent_primary",
        "accent_secondary",
        "accent_yellow",
        "accent_mint",
        "accent_emerald",
    )
    for key in color_keys:
        fallback = str(FALLBACK_PALETTE[key])
        out[key] = _validate_css_color(
            src.get(key, fallback),
            fallback=fallback,
            allow_empty=key in optional_empty_keys,
        )

    grad_raw = src.get("canvas_bg_grad")
    if isinstance(grad_raw, (list, tuple)) and len(grad_raw) >= 2:
        c0 = _validate_css_color(grad_raw[0], "")
        c1 = _validate_css_color(grad_raw[1], "")
        out["canvas_bg_grad"] = [c0, c1] if (c0 and c1) else None
    else:
        out["canvas_bg_grad"] = None

    out["grid_step"] = _validate_safe_int(src.get("grid_step", FALLBACK_PALETTE["grid_step"]), 96, 16, 512)
    for bkey in ("is_dots", "is_serif", "is_brutal", "is_frosted", "is_tactile"):
        out[bkey] = bool(src.get(bkey, False))
    return out


def validate_stickman_style(style: Any, default: str = "none") -> str:
    """Normalize stickman style to B1-B10 or none."""
    if not isinstance(style, str):
        return default
    norm = style.strip()
    if not norm:
        return default
    if norm.lower() == "none":
        return "none"
    up = norm.upper()
    if up in ALLOWED_STICKMAN_STYLES:
        return up
    return default


def _coerce_bounded_text(value: Any, max_len: int) -> str:
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return str(value).strip()[:max_len]
    return ""


def validate_visual_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Validate and bound untrusted LLM visual_spec fields before JS rendering."""
    raw = spec if isinstance(spec, dict) else {}
    raw_tpl = raw.get("template")
    template = raw_tpl if isinstance(raw_tpl, str) and raw_tpl in ALLOWED_TEMPLATES else "kinetic_title"

    title = _coerce_bounded_text(raw.get("title"), TITLE_MAX_LEN)
    metric = _coerce_bounded_text(raw.get("metric"), METRIC_MAX_LEN)

    raw_items = raw.get("items")
    items: list[str] = []
    if isinstance(raw_items, (list, tuple)):
        for item in raw_items[:ITEMS_MAX_COUNT]:
            txt = _coerce_bounded_text(item, ITEM_MAX_LEN)
            if txt:
                items.append(txt)

    stickman_style = validate_stickman_style(raw.get("stickman_style"), default="none")

    raw_action = raw.get("stickman_action")
    if raw_action is None or (isinstance(raw_action, str) and not raw_action.strip()):
        stickman_action = "point" if template == "stickman_act" else "none"
    elif isinstance(raw_action, str) and raw_action.strip().lower() in ALLOWED_STICKMAN_ACTIONS:
        stickman_action = raw_action.strip().lower()
    else:
        stickman_action = "point"

    return {
        "template": template,
        "title": title,
        "metric": metric,
        "items": items,
        "stickman_style": stickman_style,
        "stickman_action": stickman_action,
        "include_stickman": bool(raw.get("include_stickman", False)),
    }


def _serialize_stage_cfg(cfg: dict[str, Any]) -> str:
    """Serialize config JSON safely for embedding inside <script type='application/json'>."""
    return json.dumps(cfg, allow_nan=False).replace("<", "\\u003c")


def _find_chromium_executable() -> str | None:
    """Discover Chromium/Chrome executable cleanly, or return None for Playwright default."""
    if Path(CHROMIUM_PATH).is_file():
        return CHROMIUM_PATH
    return shutil.which("chromium") or shutil.which("google-chrome")


def _build_template_html(palette: dict[str, Any], stickman_style: str, width: int, height: int) -> str:
    safe_palette = validate_palette(palette)
    safe_stickman_style = validate_stickman_style(stickman_style, default="none")
    safe_w = _validate_safe_int(width, 1080, 16, 7680)
    safe_h = _validate_safe_int(height, 1920, 16, 7680)

    font_faces = []
    for key, path in FONT_FILES.items():
        if path.is_file():
            uri = f"{STAGE_FONTS_PREFIX}{path.name}"
            if key == "sans_black":
                font_faces.append(f"@font-face {{ font-family: 'DisplaySans'; src: url('{uri}'); font-weight: 900; }}")
            elif key == "sans_bold":
                font_faces.append(f"@font-face {{ font-family: 'DisplaySans'; src: url('{uri}'); font-weight: 700; }}")
            elif key == "sans_reg":
                font_faces.append(f"@font-face {{ font-family: 'DisplaySans'; src: url('{uri}'); font-weight: 400; }}")
            elif key == "mono_bold":
                font_faces.append(f"@font-face {{ font-family: 'MonoLocal'; src: url('{uri}'); font-weight: 700; }}")
            elif key == "mono_reg":
                font_faces.append(f"@font-face {{ font-family: 'MonoLocal'; src: url('{uri}'); font-weight: 400; }}")
            elif key == "serif_bold":
                font_faces.append(f"@font-face {{ font-family: 'SerifLocal'; src: url('{uri}'); font-weight: 700; }}")

    disp_font = "SerifLocal, DisplaySans, sans-serif" if safe_palette.get("is_serif") else "DisplaySans, sans-serif"
    stage_cfg_json = _serialize_stage_cfg(
        {
            "W": safe_w,
            "H": safe_h,
            "PAL": safe_palette,
            "STICK_STYLE": safe_stickman_style,
            "FONT_DISP": disp_font,
            "FONT_MONO": "MonoLocal, monospace",
        }
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
{chr(10).join(font_faces)}
html, body {{
  margin: 0; padding: 0;
  width: {safe_w}px; height: {safe_h}px;
  overflow: hidden;
  background: {safe_palette['canvas_bg']};
}}
canvas {{ display: block; width: {safe_w}px; height: {safe_h}px; }}
</style>
</head>
<body>
<canvas id="c" width="{safe_w}" height="{safe_h}"></canvas>
<script id="stage-cfg" type="application/json">{stage_cfg_json}</script>
<script>
const STAGE_CFG = JSON.parse(document.getElementById('stage-cfg').textContent);
const W = Number(STAGE_CFG.W), H = Number(STAGE_CFG.H);
const PAL = STAGE_CFG.PAL;
const STICK_STYLE = STAGE_CFG.STICK_STYLE;
const FONT_DISP = STAGE_CFG.FONT_DISP;
const FONT_MONO = STAGE_CFG.FONT_MONO;
const IS_VERT = H > W;

const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');

const clamp01 = x => Math.max(0, Math.min(1, x));
const lerp = (a, b, t) => a + (b - a) * t;
const easeOutCubic = t => 1 - Math.pow(1 - clamp01(t), 3);
const easeOutExpo = t => {{ const u = clamp01(t); return u >= 1 ? 1 : 1 - Math.pow(2, -10 * u); }};
const springSnappy = t => {{ const u = clamp01(t); return u >= 1 ? 1 : 1 - Math.exp(-7.0 * u) * Math.cos(10.0 * u); }};

function withAlpha(hexOrColor, alpha) {{
  const s = String(hexOrColor || '').trim();
  if (/^#[0-9A-Fa-f]{{6}}$/.test(s)) {{
    const r = parseInt(s.slice(1, 3), 16);
    const g = parseInt(s.slice(3, 5), 16);
    const b = parseInt(s.slice(5, 7), 16);
    return `rgba(${{r}}, ${{g}}, ${{b}}, ${{alpha}})`;
  }}
  return `rgba(17, 21, 28, ${{alpha}})`;
}}

function readableAccent(col) {{
  const c = String(col || '').toUpperCase();
  if (c === '#FFE600' || c === '#A7F3D0') return PAL.accent_emerald || '#059669';
  return col || PAL.accent_primary;
}}

function drawGrid() {{
  if (Array.isArray(PAL.canvas_bg_grad) && PAL.canvas_bg_grad.length >= 2) {{
    const grad = ctx.createRadialGradient(W * 0.5, H * 0.25, 0, W * 0.5, H * 0.25, Math.max(W, H) * 0.85);
    grad.addColorStop(0, PAL.canvas_bg_grad[0]);
    grad.addColorStop(1, PAL.canvas_bg_grad[1]);
    ctx.fillStyle = grad;
  }} else {{
    ctx.fillStyle = PAL.canvas_bg;
  }}
  ctx.fillRect(0, 0, W, H);

  const step = Number(PAL.grid_step) || (IS_VERT ? 96 : 80);
  if (PAL.is_dots) {{
    ctx.fillStyle = PAL.grid_line;
    const off = step / 2;
    for (let x = off; x < W; x += step) {{
      for (let y = off; y < H; y += step) {{
        ctx.beginPath();
        ctx.arc(x, y, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }}
    }}
  }} else {{
    if (PAL.grid_minor) {{
      const minor = Math.max(12, Math.round(step / 4));
      ctx.strokeStyle = PAL.grid_minor;
      ctx.lineWidth = 1;
      for (let x = 0; x <= W; x += minor) {{
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
      }}
      for (let y = 0; y <= H; y += minor) {{
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
      }}
    }}
    ctx.strokeStyle = PAL.grid_line;
    ctx.lineWidth = 1.5;
    for (let x = 0; x <= W; x += step) {{
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    }}
    for (let y = 0; y <= H; y += step) {{
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }}
    if (PAL.intersection_dot) {{
      ctx.fillStyle = PAL.intersection_dot;
      for (let x = 0; x <= W; x += step) {{
        for (let y = 0; y <= H; y += step) {{
          ctx.beginPath();
          ctx.arc(x, y, 2.0, 0, Math.PI * 2);
          ctx.fill();
        }}
      }}
    }}
  }}
}}

function drawCard(x, y, w, h, radius = 22, accentStripe = false, stripeColor = null) {{
  ctx.save();
  const borderCol = PAL.ink_border || PAL.text_primary;
  if (PAL.is_brutal) {{
    ctx.fillStyle = borderCol;
    ctx.beginPath(); ctx.roundRect(x + 10, y + 10, w, h, radius); ctx.fill();
  }} else if (PAL.is_tactile) {{
    ctx.shadowColor = 'rgba(15, 23, 42, 0.11)';
    ctx.shadowBlur = 48;
    ctx.shadowOffsetY = 20;
  }} else {{
    ctx.shadowColor = PAL.is_frosted ? 'rgba(15, 23, 42, 0.08)' : 'rgba(17, 21, 28, 0.08)';
    ctx.shadowBlur = PAL.is_frosted ? 38 : 44;
    ctx.shadowOffsetY = PAL.is_frosted ? 16 : 18;
  }}
  ctx.fillStyle = PAL.is_frosted ? (PAL.card_fill || 'rgba(255, 255, 255, 0.78)') : PAL.card_surface;
  ctx.beginPath(); ctx.roundRect(x, y, w, h, radius); ctx.fill();
  ctx.shadowColor = 'transparent';

  if (accentStripe) {{
    const stripeH = PAL.is_brutal ? 16 : 10;
    const sc = stripeColor || (PAL.is_brutal ? (PAL.accent_yellow || PAL.accent_primary) : PAL.accent_primary);
    ctx.fillStyle = sc;
    ctx.beginPath();
    ctx.roundRect(x, y, w, stripeH, [radius, radius, 0, 0]);
    ctx.fill();
    if (PAL.is_brutal) {{
      ctx.strokeStyle = borderCol;
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(x, y + stripeH); ctx.lineTo(x + w, y + stripeH); ctx.stroke();
    }}
  }}

  if (PAL.is_brutal) {{
    ctx.strokeStyle = borderCol;
    ctx.lineWidth = 4;
  }} else if (PAL.is_frosted) {{
    ctx.strokeStyle = PAL.card_border || '#FFFFFF';
    ctx.lineWidth = 2.5;
  }} else {{
    ctx.strokeStyle = PAL.card_border || 'rgba(17, 21, 28, 0.09)';
    ctx.lineWidth = 2;
  }}
  ctx.beginPath(); ctx.roundRect(x, y, w, h, radius); ctx.stroke();

  if (PAL.is_tactile) {{
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(x + radius, y + 2);
    ctx.lineTo(x + w - radius, y + 2);
    ctx.stroke();
  }}
  ctx.restore();
}}

function drawStickman(cx, cy, scale, action, tSec) {{
  const style = String(STICK_STYLE || '').trim().toUpperCase();
  if (!style || style === 'NONE') return;

  const s = scale;
  const rawAct = String(action || 'point').trim().toLowerCase();
  const act = (
    rawAct === 'jump' || rawAct === 'hype' || rawAct === 'cheer' ? 'celebrate' :
    rawAct === 'wave' || rawAct === 'explain' ? 'point' :
    rawAct === 'confused' || rawAct === 'ponder' ? 'think' :
    rawAct === 'surprised' || rawAct === 'panic' || rawAct === 'wow' ? 'shock' :
    rawAct
  );
  const bob = Math.sin(tSec * 5.2) * (act === 'celebrate' ? 8 : 5) * s;
  const wave = Math.sin(tSec * 7.5);
  const stride = act === 'walk' ? Math.sin(tSec * 8.0) * 24 * s : 0;
  const ink = PAL.text_primary;
  const acc1 = readableAccent(PAL.accent_primary);
  const acc2 = PAL.accent_secondary && String(PAL.accent_secondary).toUpperCase() !== '#FFE600'
    ? PAL.accent_secondary : '#2563EB';

  ctx.save();
  ctx.translate(cx, cy + bob);

  // B7: Crisp pixel/blocky 8-bit geometry
  if (style === 'B7') {{
    const u = 8 * s;
    const snap = v => Math.round(v / u) * u;
    ctx.fillStyle = 'rgba(17, 21, 28, 0.14)';
    ctx.fillRect(-6 * u, 15 * u, 12 * u, 1.5 * u);
    // Pixel legs + shoes
    const lx = snap(-stride * 0.45);
    ctx.fillStyle = ink;
    ctx.fillRect(-3 * u + lx, 5 * u, 2 * u, 9 * u);
    ctx.fillRect(1 * u - lx, 5 * u, 2 * u, 9 * u);
    ctx.fillStyle = acc1;
    ctx.fillRect(-4 * u + lx, 13 * u, 3 * u, 2 * u);
    ctx.fillRect(1 * u - lx, 13 * u, 3 * u, 2 * u);
    // Pixel torso
    ctx.fillStyle = acc1;
    ctx.fillRect(-3 * u, -5 * u, 6 * u, 10 * u);
    // Pixel arms
    ctx.fillStyle = ink;
    if (act === 'celebrate') {{
      ctx.fillRect(-6 * u, -10 * u, 2 * u, 6 * u);
      ctx.fillRect(-5 * u, -5 * u, 2 * u, 2 * u);
      ctx.fillRect(4 * u, -10 * u, 2 * u, 6 * u);
      ctx.fillRect(3 * u, -5 * u, 2 * u, 2 * u);
    }} else if (act === 'point') {{
      ctx.fillRect(-5 * u, -4 * u, 2 * u, 6 * u);
      ctx.fillRect(3 * u, -5 * u, 7 * u, 2 * u);
    }} else if (act === 'think') {{
      ctx.fillRect(-5 * u, -4 * u, 2 * u, 6 * u);
      ctx.fillRect(3 * u, -4 * u, 4 * u, 2 * u);
      ctx.fillRect(5 * u, -8 * u, 2 * u, 4 * u);
    }} else {{
      ctx.fillRect(-5 * u, -4 * u, 2 * u, 6 * u);
      ctx.fillRect(3 * u, -4 * u, 2 * u, 6 * u);
    }}
    // Pixel head + face
    ctx.fillStyle = PAL.card_surface;
    ctx.fillRect(-4.5 * u, -14.5 * u, 9 * u, 9 * u);
    ctx.strokeStyle = ink;
    ctx.lineWidth = Math.max(2, 0.85 * u);
    ctx.strokeRect(-4.5 * u, -14.5 * u, 9 * u, 9 * u);
    ctx.fillStyle = ink;
    ctx.fillRect(-2.5 * u, -11.5 * u, 1.4 * u, 1.8 * u);
    ctx.fillRect(1.1 * u, -11.5 * u, 1.4 * u, 1.8 * u);
    if (act === 'shock') {{
      ctx.fillRect(-1 * u, -8.5 * u, 2 * u, 2 * u);
    }} else {{
      ctx.fillRect(-2 * u, -8 * u, 4 * u, 1.2 * u);
    }}
    ctx.restore();
    return;
  }}

  // B3: Retro CRT monitor frame with scanlines and glowing phosphor figure
  let strokeCol = ink;
  let headFill = PAL.card_surface;
  let baseLW = 9 * s;
  if (style === 'B1') {{
    baseLW = 5.5 * s;
  }} else if (style === 'B3') {{
    // Retro TV casing + antennas behind stickman
    const bw = 228 * s, bh = 276 * s;
    const bx = -bw / 2, by = -138 * s;
    ctx.strokeStyle = ink;
    ctx.lineWidth = 6 * s;
    ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(-18 * s, by); ctx.lineTo(-56 * s, by - 42 * s); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(18 * s, by); ctx.lineTo(56 * s, by - 42 * s); ctx.stroke();
    ctx.fillStyle = '#1E293B';
    ctx.beginPath(); ctx.roundRect(bx - 12 * s, by - 10 * s, bw + 24 * s, bh + 20 * s, 26 * s); ctx.fill();
    ctx.fillStyle = '#07131E';
    ctx.beginPath(); ctx.roundRect(bx, by, bw, bh, 18 * s); ctx.fill();
    ctx.shadowColor = '#38BDF8';
    ctx.shadowBlur = 14 * s;
    strokeCol = '#5EEAD4';
    headFill = '#0B1E2E';
    baseLW = 8 * s;
  }} else if (style === 'B4') {{
    // Survival thriller: dramatic dark silhouette + rim highlight
    const halo = ctx.createRadialGradient(0, -25 * s, 10 * s, 0, -25 * s, 130 * s);
    halo.addColorStop(0, withAlpha(acc1, 0.22));
    halo.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = halo;
    ctx.beginPath(); ctx.arc(0, -25 * s, 130 * s, 0, Math.PI * 2); ctx.fill();
    strokeCol = '#0B0E14';
    headFill = '#0B0E14';
    baseLW = 12 * s;
  }} else if (style === 'B6') {{
    baseLW = 10.5 * s;
  }} else if (style === 'B9') {{
    strokeCol = '#334155';
    baseLW = 6.5 * s;
  }}

  // Ground shadow
  if (style === 'B9') {{
    ctx.strokeStyle = 'rgba(51, 65, 85, 0.28)';
    ctx.lineWidth = 2.5 * s;
    for (let hx = -44; hx <= 40; hx += 10) {{
      ctx.beginPath(); ctx.moveTo(hx * s, 132 * s); ctx.lineTo((hx + 12) * s, 122 * s); ctx.stroke();
    }}
  }} else if (style !== 'B3') {{
    ctx.fillStyle = style === 'B4' ? 'rgba(11, 14, 20, 0.22)' : 'rgba(17, 21, 28, 0.10)';
    ctx.beginPath(); ctx.ellipse(0, 128 * s, (style === 'B1' ? 42 : 52) * s, 10 * s, 0, 0, Math.PI * 2); ctx.fill();
  }}

  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  const drawLimb = (x1, y1, x2, y2, lw, col = strokeCol) => {{
    ctx.strokeStyle = col;
    ctx.lineWidth = lw;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    if (style === 'B9') {{
      ctx.save();
      ctx.globalAlpha *= 0.42;
      ctx.lineWidth = lw * 0.55;
      ctx.beginPath(); ctx.moveTo(x1 + 2.4 * s, y1 - 1.6 * s); ctx.lineTo(x2 + 2.0 * s, y2 + 1.8 * s); ctx.stroke();
      ctx.restore();
    }} else if (style === 'B2') {{
      ctx.save();
      ctx.globalAlpha *= 0.35;
      ctx.lineWidth = lw * 0.5;
      ctx.beginPath(); ctx.moveTo(x1 - 2.0 * s, y1 + 1.4 * s); ctx.lineTo(x2 - 1.6 * s, y2 - 1.2 * s); ctx.stroke();
      ctx.restore();
    }}
  }};

  // Legs
  const legCol = style === 'B2' ? acc2 : strokeCol;
  drawLimb(-6 * s, 40 * s, -26 * s - stride, 118 * s, baseLW, legCol);
  drawLimb(6 * s, 40 * s, 26 * s + stride, 118 * s, baseLW, legCol);
  if (style === 'B2') {{
    ctx.fillStyle = acc1;
    ctx.beginPath(); ctx.ellipse(-28 * s - stride, 120 * s, 12 * s, 6 * s, 0, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(28 * s + stride, 120 * s, 12 * s, 6 * s, 0, 0, Math.PI * 2); ctx.fill();
  }}

  // Torso per style
  if (style === 'B5') {{
    ctx.fillStyle = acc1;
    ctx.beginPath(); ctx.roundRect(-24 * s, -42 * s, 48 * s, 86 * s, 20 * s); ctx.fill();
    ctx.strokeStyle = strokeCol; ctx.lineWidth = 6 * s; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(-10 * s, -42 * s); ctx.lineTo(0, -24 * s); ctx.lineTo(10 * s, -42 * s); ctx.stroke();
  }} else if (style === 'B10') {{
    // Slice-of-life cozy hoodie + hood + drawstrings
    ctx.fillStyle = acc2;
    ctx.beginPath(); ctx.roundRect(-28 * s, -42 * s, 56 * s, 88 * s, 24 * s); ctx.fill();
    ctx.strokeStyle = strokeCol; ctx.lineWidth = 6 * s; ctx.stroke();
    ctx.fillStyle = acc2;
    ctx.beginPath(); ctx.ellipse(0, -40 * s, 26 * s, 10 * s, 0, 0, Math.PI); ctx.fill(); ctx.stroke();
    ctx.strokeStyle = '#FFFFFF'; ctx.lineWidth = 3.5 * s;
    ctx.beginPath(); ctx.moveTo(-8 * s, -32 * s); ctx.lineTo(-9 * s, -8 * s); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(8 * s, -32 * s); ctx.lineTo(9 * s, -12 * s); ctx.stroke();
  }} else if (style === 'B8') {{
    // Greek myth draped chiton tunic + gold/terracotta sash
    ctx.fillStyle = '#FFFDF7';
    ctx.beginPath();
    ctx.moveTo(-22 * s, -42 * s); ctx.lineTo(22 * s, -42 * s);
    ctx.lineTo(28 * s, 48 * s); ctx.lineTo(-28 * s, 48 * s); ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = strokeCol; ctx.lineWidth = 6 * s; ctx.stroke();
    ctx.strokeStyle = acc1; ctx.lineWidth = 9 * s;
    ctx.beginPath(); ctx.moveTo(-20 * s, -40 * s); ctx.lineTo(22 * s, 24 * s); ctx.stroke();
  }} else if (style === 'B4') {{
    ctx.fillStyle = strokeCol;
    ctx.beginPath(); ctx.roundRect(-22 * s, -42 * s, 44 * s, 84 * s, 18 * s); ctx.fill();
    ctx.strokeStyle = acc1; ctx.lineWidth = 3.5 * s;
    ctx.beginPath(); ctx.moveTo(20 * s, -36 * s); ctx.lineTo(20 * s, 36 * s); ctx.stroke();
  }} else if (style === 'B2') {{
    drawLimb(0, -40 * s, 0, 42 * s, 15 * s, acc1);
  }} else {{
    drawLimb(0, -40 * s, 0, 40 * s, baseLW, strokeCol);
  }}

  // Arms based on action
  const armLW = style === 'B1' ? 5.2 * s : baseLW * 0.92;
  const shoulderX = (style === 'B5' || style === 'B10' || style === 'B8' || style === 'B4') ? 21 * s : 3 * s;
  if (act === 'celebrate') {{
    drawLimb(-shoulderX, -28 * s, -68 * s, -84 * s + wave * 10 * s, armLW);
    drawLimb(shoulderX, -28 * s, 68 * s, -84 * s - wave * 10 * s, armLW);
  }} else if (act === 'point') {{
    drawLimb(-shoulderX, -26 * s, -50 * s, 20 * s, armLW);
    drawLimb(shoulderX, -26 * s, 86 * s, -54 * s + wave * 6 * s, armLW);
  }} else if (act === 'think') {{
    drawLimb(-shoulderX, -26 * s, -42 * s, 26 * s, armLW);
    drawLimb(shoulderX, -26 * s, 44 * s, -12 * s, armLW);
    drawLimb(44 * s, -12 * s, 24 * s, -56 * s, armLW);
  }} else if (act === 'shrug') {{
    drawLimb(-shoulderX, -26 * s, -62 * s, -16 * s, armLW);
    drawLimb(-62 * s, -16 * s, -74 * s, -40 * s, armLW);
    drawLimb(shoulderX, -26 * s, 62 * s, -16 * s, armLW);
    drawLimb(62 * s, -16 * s, 74 * s, -40 * s, armLW);
  }} else if (act === 'facepalm') {{
    drawLimb(-shoulderX, -26 * s, -44 * s, 22 * s, armLW);
    drawLimb(shoulderX, -26 * s, 42 * s, -34 * s, armLW);
    drawLimb(42 * s, -34 * s, 10 * s, -82 * s, armLW);
  }} else {{
    drawLimb(-shoulderX, -26 * s, -56 * s, 16 * s + wave * 8 * s, armLW);
    drawLimb(shoulderX, -26 * s, 56 * s, 16 * s - wave * 8 * s, armLW);
  }}

  // Head
  ctx.fillStyle = headFill;
  ctx.strokeStyle = strokeCol;
  ctx.lineWidth = style === 'B1' ? 5.5 * s : (style === 'B9' ? 6 * s : 8 * s);
  ctx.beginPath(); ctx.arc(0, -82 * s, 38 * s, 0, Math.PI * 2); ctx.fill();
  if (style !== 'B4') ctx.stroke();

  if (style === 'B9') {{
    ctx.save();
    ctx.globalAlpha *= 0.40;
    ctx.lineWidth = 3.5 * s;
    ctx.beginPath(); ctx.arc(2.5 * s, -83.5 * s, 38 * s, 0, Math.PI * 2); ctx.stroke();
    ctx.restore();
  }}
  if (style === 'B4') {{
    ctx.strokeStyle = acc1;
    ctx.lineWidth = 4 * s;
    ctx.beginPath(); ctx.arc(0, -82 * s, 38 * s, -0.45 * Math.PI, 0.35 * Math.PI); ctx.stroke();
  }}

  // B8: Olive/laurel crown wreath
  if (style === 'B8') {{
    for (const side of [-1, 1]) {{
      for (let li = 0; li < 4; li++) {{
        const ang = -Math.PI / 2 + side * (0.28 + li * 0.24);
        const lx = Math.cos(ang) * 41 * s;
        const ly = -82 * s + Math.sin(ang) * 41 * s;
        ctx.save();
        ctx.translate(lx, ly);
        ctx.rotate(ang + side * 0.6);
        ctx.fillStyle = li % 2 === 0 ? '#16A34A' : '#CA8A04';
        ctx.beginPath(); ctx.ellipse(0, 0, 9 * s, 4.5 * s, 0, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
      }}
    }}
  }}

  // Cheek blush for B2 / B10
  if (style === 'B2' || style === 'B10') {{
    ctx.fillStyle = 'rgba(244, 114, 182, 0.45)';
    ctx.beginPath(); ctx.ellipse(-20 * s, -74 * s, 7.5 * s, 4.5 * s, 0, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(20 * s, -74 * s, 7.5 * s, 4.5 * s, 0, 0, Math.PI * 2); ctx.fill();
  }}

  // Eyes + expression
  const eyeCol = style === 'B4' ? '#FFFFFF' : strokeCol;
  ctx.fillStyle = eyeCol;
  ctx.strokeStyle = eyeCol;
  if (style === 'B4') {{
    ctx.beginPath(); ctx.moveTo(-19 * s, -88 * s); ctx.lineTo(-6 * s, -84 * s); ctx.lineTo(-17 * s, -81 * s); ctx.closePath(); ctx.fill();
    ctx.beginPath(); ctx.moveTo(19 * s, -88 * s); ctx.lineTo(6 * s, -84 * s); ctx.lineTo(17 * s, -81 * s); ctx.closePath(); ctx.fill();
  }} else if (style === 'B6' && act === 'shock') {{
    ctx.fillStyle = '#FFFFFF';
    ctx.lineWidth = 4 * s;
    ctx.beginPath(); ctx.arc(-13 * s, -86 * s, 9 * s, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.beginPath(); ctx.arc(13 * s, -86 * s, 9 * s, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = ink;
    ctx.beginPath(); ctx.arc(-13 * s, -86 * s, 3 * s, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(13 * s, -86 * s, 3 * s, 0, Math.PI * 2); ctx.fill();
    // Sweat drop + shock burst
    ctx.fillStyle = '#38BDF8';
    ctx.beginPath(); ctx.arc(28 * s, -98 * s, 4.5 * s, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = acc1; ctx.lineWidth = 4 * s;
    ctx.beginPath(); ctx.moveTo(-48 * s, -110 * s); ctx.lineTo(-62 * s, -124 * s); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(48 * s, -110 * s); ctx.lineTo(62 * s, -124 * s); ctx.stroke();
  }} else {{
    const eyeR = style === 'B1' ? 3.5 * s : 4.5 * s;
    ctx.beginPath(); ctx.arc(-12 * s, -86 * s, eyeR, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(12 * s, -86 * s, eyeR, 0, Math.PI * 2); ctx.fill();
  }}

  // Dynamic eyebrows for B6 (or subtle brows for B5)
  if (style === 'B6') {{
    ctx.strokeStyle = strokeCol;
    ctx.lineWidth = 4.5 * s;
    if (act === 'shock') {{
      ctx.beginPath(); ctx.moveTo(-21 * s, -101 * s); ctx.lineTo(-6 * s, -105 * s); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(6 * s, -105 * s); ctx.lineTo(21 * s, -101 * s); ctx.stroke();
    }} else if (act === 'think') {{
      ctx.beginPath(); ctx.moveTo(-20 * s, -96 * s); ctx.lineTo(-6 * s, -95 * s); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(6 * s, -102 * s); ctx.lineTo(21 * s, -97 * s); ctx.stroke();
    }} else {{
      ctx.beginPath(); ctx.moveTo(-20 * s, -98 * s); ctx.lineTo(-6 * s, -94 * s); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(6 * s, -94 * s); ctx.lineTo(20 * s, -98 * s); ctx.stroke();
    }}
    if (act === 'celebrate' || act === 'point') {{
      ctx.strokeStyle = acc1; ctx.lineWidth = 4 * s;
      const sx = act === 'point' ? 98 * s : 56 * s;
      const sy = act === 'point' ? -64 * s : -114 * s;
      ctx.beginPath(); ctx.moveTo(sx - 8 * s, sy); ctx.lineTo(sx + 8 * s, sy); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(sx, sy - 8 * s); ctx.lineTo(sx, sy + 8 * s); ctx.stroke();
    }}
  }}

  // Mouth
  if (style !== 'B4') {{
    ctx.strokeStyle = strokeCol;
    ctx.lineWidth = style === 'B1' ? 3.8 * s : 5 * s;
    ctx.beginPath();
    if (act === 'shock') {{
      ctx.arc(0, -68 * s, 9 * s, 0, Math.PI * 2);
    }} else if (act === 'think' || act === 'facepalm') {{
      ctx.moveTo(-10 * s, -68 * s); ctx.lineTo(10 * s, -70 * s);
    }} else if (act === 'celebrate') {{
      ctx.arc(0, -74 * s, 14 * s, 0.1 * Math.PI, 0.9 * Math.PI);
    }} else {{
      ctx.arc(0, -72 * s, 12 * s, 0.15 * Math.PI, 0.85 * Math.PI);
    }}
    ctx.stroke();
  }}

  // B3: CRT scanline overlay inside TV bezel
  if (style === 'B3') {{
    ctx.shadowBlur = 0;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
    ctx.lineWidth = Math.max(1, 1.5 * s);
    const bx = -114 * s, by = -138 * s, bw = 228 * s, bh = 276 * s;
    for (let sy = by + 6 * s; sy < by + bh - 4 * s; sy += 7 * s) {{
      ctx.beginPath(); ctx.moveTo(bx + 6 * s, sy); ctx.lineTo(bx + bw - 6 * s, sy); ctx.stroke();
    }}
  }}

  ctx.restore();
}}

function makeFont(weight, px, family) {{
  return `${{weight}} ${{Math.round(px)}}px ${{family}}`;
}}

function truncateToWidth(text, maxWidth) {{
  let s = String(text || '').trim();
  if (!s || ctx.measureText(s).width <= maxWidth) return s;
  while (s.length > 1 && ctx.measureText(s + '…').width > maxWidth) {{
    s = s.slice(0, -1);
  }}
  return s + '…';
}}

function breakLongToken(tok, maxWidth) {{
  const parts = [];
  let cur = '';
  for (const ch of tok) {{
    if (cur && ctx.measureText(cur + ch).width > maxWidth) {{
      parts.push(cur);
      cur = ch;
    }} else {{
      cur += ch;
    }}
  }}
  if (cur) parts.push(cur);
  return parts;
}}

function wrapLinesPx(text, maxWidth) {{
  const rawWords = String(text || '').trim().split(/\\s+/).filter(Boolean);
  if (!rawWords.length) return [];
  const words = [];
  for (const w of rawWords) {{
    if (ctx.measureText(w).width > maxWidth) {{
      words.push(...breakLongToken(w, maxWidth));
    }} else {{
      words.push(w);
    }}
  }}
  const lines = [];
  let cur = '';
  for (const w of words) {{
    const cand = cur ? cur + ' ' + w : w;
    if (cur && ctx.measureText(cand).width > maxWidth) {{
      lines.push(cur);
      cur = w;
    }} else {{
      cur = cand;
    }}
  }}
  if (cur) lines.push(cur);
  return lines;
}}

function fitWrappedText(text, weight, family, startPx, minPx, maxWidth, maxLines = 3) {{
  const clean = String(text || '').trim();
  if (!clean) return {{ fontSize: startPx, lines: [] }};
  for (let px = startPx; px >= minPx; px -= 2) {{
    ctx.font = makeFont(weight, px, family);
    const lines = wrapLinesPx(clean, maxWidth);
    if (lines.length <= maxLines && lines.every(l => ctx.measureText(l).width <= maxWidth)) {{
      return {{ fontSize: px, lines }};
    }}
  }}
  ctx.font = makeFont(weight, minPx, family);
  let lines = wrapLinesPx(clean, maxWidth);
  if (lines.length > maxLines) {{
    const head = lines.slice(0, maxLines - 1);
    const tail = lines.slice(maxLines - 1).join(' ');
    lines = [...head, truncateToWidth(tail, maxWidth)];
  }} else {{
    lines = lines.map(l => truncateToWidth(l, maxWidth));
  }}
  return {{ fontSize: minPx, lines }};
}}

function fitSingleLine(text, weight, family, startPx, minPx, maxWidth) {{
  const clean = String(text || '');
  for (let px = startPx; px >= minPx; px -= 2) {{
    ctx.font = makeFont(weight, px, family);
    if (ctx.measureText(clean).width <= maxWidth) return px;
  }}
  ctx.font = makeFont(weight, minPx, family);
  return minPx;
}}

function drawFittedLines(fitObj, weight, family, x, centerY, lineMult, color, align, maxWidth) {{
  if (!fitObj.lines.length) return;
  const lineH = fitObj.fontSize * lineMult;
  const startY = centerY - ((fitObj.lines.length - 1) * lineH) / 2;
  ctx.font = makeFont(weight, fitObj.fontSize, family);
  ctx.fillStyle = color;
  ctx.textAlign = align;
  fitObj.lines.forEach((ln, idx) => {{
    ctx.fillText(ln, x, startY + idx * lineH, maxWidth);
  }});
}}

function drawSidekickIfRequested(spec, tSec) {{
  if (!spec || !spec.include_stickman) return;
  if (String(spec.stickman_action || '').toLowerCase() === 'none') return;
  const sx = IS_VERT ? W - 190 : W - 120;
  const sy = IS_VERT ? H - 490 : H - 190;
  const sc = IS_VERT ? 0.74 : 0.58;
  drawStickman(sx, sy, sc, spec.stickman_action || 'point', tSec);
}}

window.renderSpec = function(spec, tSec, durSec) {{
  drawGrid();
  const hasAct = Boolean(spec.stickman_action && String(spec.stickman_action).toLowerCase() !== 'none');
  const kind = spec.template || (hasAct ? 'stickman_act' : 'kinetic_title');
  const p = springSnappy(tSec / 0.28);
  const p2 = easeOutCubic((tSec - 0.10) / 0.26);
  const p3 = easeOutCubic((tSec - 0.20) / 0.26);
  const safeX = IS_VERT ? 92 : 150;
  const contentW = W - safeX * 2;
  const cy = IS_VERT ? H * 0.44 : H * 0.48;
  const accText = readableAccent(PAL.accent_primary);

  ctx.textBaseline = 'middle';

  if (kind === 'metric_hero') {{
    const cardW = contentW;
    const cardH = IS_VERT ? 540 : 440;
    const cardY = cy - cardH / 2;
    const yOff = (1 - p) * 40;
    ctx.save();
    ctx.globalAlpha = clamp01(p);
    drawCard(safeX, cardY + yOff, cardW, cardH, 28, true);

    const numStr = String(spec.metric || '99.9%');
    const match = numStr.match(/^([^0-9]*)([0-9]+(?:\\.[0-9]+)?)(.*)$/);
    let shown = numStr;
    if (match) {{
      const val = parseFloat(match[2]);
      const decimals = (match[2].split('.')[1] || '').length;
      const cur = val * easeOutExpo(tSec / 0.48);
      shown = match[1] + cur.toFixed(decimals) + match[3];
    }}
    const metricMaxW = cardW - 96;
    const metricPx = fitSingleLine(shown, 900, FONT_DISP, IS_VERT ? 156 : 168, 52, metricMaxW);
    const titleFit = fitWrappedText(String(spec.title || ''), 700, FONT_DISP, IS_VERT ? 50 : 52, 26, cardW - 104, 2);
    const multiTitle = titleFit.lines.length > 1;

    ctx.fillStyle = accText;
    ctx.font = makeFont(900, metricPx, FONT_DISP);
    ctx.textAlign = 'center';
    ctx.fillText(shown, W / 2, cardY + cardH * (multiTitle ? 0.37 : 0.41) + yOff, metricMaxW);

    ctx.globalAlpha = clamp01(p2);
    drawFittedLines(titleFit, 700, FONT_DISP, W / 2, cardY + cardH * (multiTitle ? 0.74 : 0.73) + yOff, 1.24, PAL.text_primary, 'center', cardW - 104);
    ctx.restore();
    drawSidekickIfRequested(spec, tSec);
    return;
  }}

  if (kind === 'three_pillars') {{
    const items = (spec.items && spec.items.length ? spec.items : ['First', 'Second', 'Third']).slice(0, 3);
    const gap = 28;
    const cardW = IS_VERT ? contentW : (contentW - gap * 2) / 3;
    const cardH = IS_VERT ? 216 : 388;
    const titleFit = spec.title ? fitWrappedText(String(spec.title), 900, FONT_DISP, IS_VERT ? 58 : 64, 30, contentW, 2) : null;
    const titleShift = titleFit && titleFit.lines.length > 1 ? 26 : 0;
    const startY = IS_VERT ? (cy - (cardH * 3 + gap * 2) / 2 + titleShift) : (cy - cardH / 2 + 44 + titleShift);

    if (titleFit && titleFit.lines.length) {{
      const titleCenterY = startY - (titleFit.lines.length > 1 ? 92 : 76);
      drawFittedLines(titleFit, 900, FONT_DISP, W / 2, titleCenterY, 1.18, PAL.text_primary, 'center', contentW);
    }}

    items.forEach((lbl, idx) => {{
      const prog = springSnappy((tSec - idx * 0.14) / 0.28);
      if (prog <= 0.01) return;
      const x = IS_VERT ? safeX : safeX + idx * (cardW + gap);
      const y = IS_VERT ? startY + idx * (cardH + gap) : startY;
      const yOff = (1 - prog) * 34;
      const padX = 36;
      const innerW = cardW - padX * 2;
      ctx.save();
      ctx.globalAlpha = clamp01(prog);
      drawCard(x, y + yOff, cardW, cardH, 22, idx === items.length - 1);
      ctx.fillStyle = idx === items.length - 1 ? accText : PAL.text_secondary;
      ctx.font = makeFont(700, 30, FONT_MONO);
      ctx.textAlign = 'left';
      ctx.fillText(`0${{idx + 1}}`, x + padX, y + (IS_VERT ? 58 : 68) + yOff);

      const lblFit = fitWrappedText(String(lbl), 900, FONT_DISP, IS_VERT ? 46 : 40, 22, innerW, IS_VERT ? 2 : 3);
      const bodyCenterY = y + (IS_VERT ? 142 : 230) + yOff;
      drawFittedLines(lblFit, 900, FONT_DISP, x + padX, bodyCenterY, 1.22, PAL.text_primary, 'left', innerW);
      ctx.restore();
    }});
    drawSidekickIfRequested(spec, tSec);
    return;
  }}

  if (kind === 'compare_split') {{
    const items = (spec.items && spec.items.length >= 2 ? spec.items : ['Before', 'After']).slice(0, 2);
    const gap = 32;
    const cardW = IS_VERT ? contentW : (contentW - gap) / 2;
    const cardH = IS_VERT ? 280 : 420;
    const titleFit = spec.title ? fitWrappedText(String(spec.title), 900, FONT_DISP, IS_VERT ? 56 : 58, 28, contentW, 2) : null;
    const shiftY = titleFit && titleFit.lines.length ? 36 : 0;
    const startY = IS_VERT ? (cy - cardH - gap / 2 + shiftY) : (cy - cardH / 2 + shiftY);

    if (titleFit && titleFit.lines.length) {{
      drawFittedLines(titleFit, 900, FONT_DISP, W / 2, startY - (titleFit.lines.length > 1 ? 88 : 70), 1.18, PAL.text_primary, 'center', contentW);
    }}

    items.forEach((lbl, idx) => {{
      const prog = springSnappy((tSec - idx * 0.16) / 0.28);
      if (prog <= 0.01) return;
      const x = IS_VERT ? safeX : safeX + idx * (cardW + gap);
      const y = IS_VERT ? startY + idx * (cardH + gap) : startY;
      const yOff = (1 - prog) * 36;
      const innerW = cardW - 84;
      ctx.save();
      ctx.globalAlpha = clamp01(prog);
      drawCard(x, y + yOff, cardW, cardH, 24, idx === 1);
      const lblFit = fitWrappedText(String(lbl), 900, FONT_DISP, IS_VERT ? 58 : 54, 24, innerW, 3);
      drawFittedLines(lblFit, 900, FONT_DISP, x + cardW / 2, y + cardH / 2 + yOff, 1.22, idx === 1 ? accText : PAL.text_secondary, 'center', innerW);
      ctx.restore();
    }});
    drawSidekickIfRequested(spec, tSec);
    return;
  }}

  if (kind === 'flow_pipeline') {{
    const nodes = (spec.items && spec.items.length ? spec.items : ['Input', 'Guess', 'Error', 'Update']).slice(0, 4);
    const gap = IS_VERT ? 42 : 30;
    const totalGaps = gap * Math.max(0, nodes.length - 1);
    const boxW = IS_VERT ? contentW * 0.82 : Math.min(460, (contentW - totalGaps) / nodes.length);
    const boxH = IS_VERT ? 132 : 184;
    const totalW = nodes.length * boxW + totalGaps;
    const startX = IS_VERT ? (W - boxW) / 2 : (W - totalW) / 2;
    const titleFit = spec.title ? fitWrappedText(String(spec.title), 900, FONT_DISP, IS_VERT ? 54 : 56, 28, contentW, 2) : null;
    const shiftY = titleFit && titleFit.lines.length ? 34 : 0;
    const startY = IS_VERT ? (cy - (nodes.length * boxH + (nodes.length - 1) * gap) / 2 + shiftY) : (cy - boxH / 2 + shiftY);

    if (titleFit && titleFit.lines.length) {{
      drawFittedLines(titleFit, 900, FONT_DISP, W / 2, startY - (titleFit.lines.length > 1 ? 86 : 68), 1.18, PAL.text_primary, 'center', contentW);
    }}

    nodes.forEach((lbl, idx) => {{
      const prog = springSnappy((tSec - idx * 0.12) / 0.24);
      const x = IS_VERT ? startX : startX + idx * (boxW + gap);
      const y = IS_VERT ? startY + idx * (boxH + gap) : startY;
      if (idx < nodes.length - 1) {{
        ctx.strokeStyle = accText;
        ctx.lineWidth = 5;
        ctx.beginPath();
        if (IS_VERT) {{
          ctx.moveTo(W / 2, y + boxH); ctx.lineTo(W / 2, y + boxH + gap);
        }} else {{
          ctx.moveTo(x + boxW, y + boxH / 2); ctx.lineTo(x + boxW + gap, y + boxH / 2);
        }}
        ctx.stroke();
      }}
      ctx.save();
      ctx.globalAlpha = clamp01(prog);
      drawCard(x, y, boxW, boxH, 20, idx === nodes.length - 1);
      const innerW = boxW - 44;
      const lblFit = fitWrappedText(String(lbl), 900, FONT_DISP, IS_VERT ? 44 : 34, 18, innerW, IS_VERT ? 2 : 3);
      drawFittedLines(lblFit, 900, FONT_DISP, x + boxW / 2, y + boxH / 2, 1.22, PAL.text_primary, 'center', innerW);
      ctx.restore();
    }});
    drawSidekickIfRequested(spec, tSec);
    return;
  }}

  if (kind === 'cluster_scatter') {{
    const cardH = IS_VERT ? 620 : 480;
    const titleFit = spec.title ? fitWrappedText(String(spec.title), 900, FONT_DISP, IS_VERT ? 54 : 52, 26, contentW, 2) : null;
    const cardY = cy - cardH / 2 + (titleFit && titleFit.lines.length > 1 ? 24 : 0);
    drawCard(safeX, cardY, contentW, cardH, 26, false);
    const prog = easeOutCubic(tSec / 0.65);
    const c2 = PAL.accent_secondary && String(PAL.accent_secondary).toUpperCase() !== '#FFE600'
      ? PAL.accent_secondary : '#2563EB';
    const centers = [
      [safeX + contentW * 0.28, cardY + cardH * 0.36, accText],
      [safeX + contentW * 0.72, cardY + cardH * 0.36, c2],
      [safeX + contentW * 0.50, cardY + cardH * 0.72, PAL.text_primary],
    ];
    for (let i = 0; i < 36; i++) {{
      const grp = centers[i % 3];
      const ang = (i * 2.39996);
      const rad = 32 + ((i * 17) % 62);
      const sx = safeX + 80 + ((i * 137) % (contentW - 160));
      const sy = cardY + 80 + ((i * 97) % (cardH - 160));
      const tx = grp[0] + Math.cos(ang) * rad;
      const ty = grp[1] + Math.sin(ang) * rad;
      ctx.fillStyle = grp[2];
      ctx.beginPath();
      ctx.arc(lerp(sx, tx, prog), lerp(sy, ty, prog), 12, 0, Math.PI * 2);
      ctx.fill();
    }}
    if (Array.isArray(spec.items) && spec.items.length) {{
      spec.items.slice(0, 3).forEach((lbl, idx) => {{
        const grp = centers[idx];
        const tagFit = fitWrappedText(String(lbl), 700, FONT_DISP, 24, 16, 220, 2);
        ctx.save();
        ctx.globalAlpha = clamp01(p2);
        drawFittedLines(tagFit, 700, FONT_DISP, grp[0], grp[1] + (idx === 2 ? 96 : -96), 1.15, grp[2], 'center', 220);
        ctx.restore();
      }});
    }}
    if (titleFit && titleFit.lines.length) {{
      drawFittedLines(titleFit, 900, FONT_DISP, W / 2, cardY - (titleFit.lines.length > 1 ? 80 : 62), 1.18, PAL.text_primary, 'center', contentW);
    }}
    drawSidekickIfRequested(spec, tSec);
    return;
  }}

  if (kind === 'code_spotlight') {{
    const codeLines = (spec.items && spec.items.length ? spec.items : ['if rule:', '  return static()', 'model.learn(data)']).slice(0, 4);
    const maxCodeW = contentW - 104;
    let fontPx = IS_VERT ? 36 : 34;
    while (fontPx > 20) {{
      ctx.font = makeFont(700, fontPx, FONT_MONO);
      if (codeLines.every(l => ctx.measureText(String(l)).width <= maxCodeW)) break;
      fontPx -= 2;
    }}
    ctx.font = makeFont(700, fontPx, FONT_MONO);
    const wrappedBlocks = codeLines.map(line => {{
      const s = String(line);
      if (ctx.measureText(s).width <= maxCodeW) return [s];
      return wrapLinesPx(s, maxCodeW).slice(0, 2).map(sub => truncateToWidth(sub, maxCodeW));
    }});
    const subLineH = Math.round(fontPx * 1.38);
    const blockGap = 22;
    const totalInnerH = wrappedBlocks.reduce((acc, blk, i) => acc + blk.length * subLineH + (i > 0 ? blockGap : 0), 0);
    const cardH = Math.max(180, totalInnerH + 92);
    const cardY = cy - cardH / 2;
    drawCard(safeX, cardY, contentW, cardH, 24, false);

    let curY = cardY + 46;
    wrappedBlocks.forEach((blk, idx) => {{
      const active = idx === wrappedBlocks.length - 1;
      const blkH = blk.length * subLineH;
      ctx.save();
      ctx.globalAlpha = active ? clamp01(p2) : 0.30;
      if (active) {{
        ctx.fillStyle = withAlpha(accText, 0.10);
        ctx.beginPath(); ctx.roundRect(safeX + 24, curY - 10, contentW - 48, blkH + 20, 12); ctx.fill();
      }}
      ctx.fillStyle = active ? accText : PAL.text_primary;
      ctx.font = makeFont(700, fontPx, FONT_MONO);
      ctx.textAlign = 'left';
      blk.forEach((sub, si) => {{
        ctx.fillText(sub, safeX + 52, curY + subLineH * 0.5 + si * subLineH, maxCodeW);
      }});
      ctx.restore();
      curY += blkH + blockGap;
    }});
    drawSidekickIfRequested(spec, tSec);
    return;
  }}

  if (kind === 'stickman_act') {{
    const maxTitlePx = Math.min(IS_VERT ? 88 : 80, Math.round(H * 0.088));
    const titleFit = fitWrappedText(String(spec.title || 'Learn Fast'), 900, FONT_DISP, maxTitlePx, 30, contentW, 3);
    const lineH = titleFit.fontSize * 1.16;
    const startY = IS_VERT ? H * 0.24 : Math.max(96, H * 0.20);
    titleFit.lines.forEach((ln, idx) => {{
      const lp = springSnappy((tSec - idx * 0.08) / 0.24);
      ctx.save();
      ctx.globalAlpha = clamp01(lp);
      ctx.fillStyle = idx === titleFit.lines.length - 1 ? PAL.text_primary : PAL.text_secondary;
      ctx.font = makeFont(900, titleFit.fontSize, FONT_DISP);
      ctx.textAlign = 'center';
      ctx.fillText(ln, W / 2, startY + idx * lineH + (1 - lp) * 28, contentW);
      ctx.restore();
    }});
    const textBottom = startY + Math.max(0, titleFit.lines.length - 1) * lineH + titleFit.fontSize * 0.56;
    const availBottom = IS_VERT ? H * 0.77 : H * 0.87;
    const availH = Math.max(180, availBottom - textBottom - 24);
    const topSpan = String(STICK_STYLE || '').trim().toUpperCase() === 'B3' ? 190 : 132;
    const baseScale = IS_VERT ? 1.38 : Math.min(1.12, H / 740);
    const fitScale = Math.min(baseScale, availH / (topSpan + 138));
    const stickY = textBottom + 20 + topSpan * fitScale + Math.max(0, (availH - (topSpan + 138) * fitScale) * 0.45);
    drawStickman(W / 2, stickY, fitScale, spec.stickman_action || 'point', tSec);
    return;
  }}

  // Default: kinetic_title
  const titleFit = fitWrappedText(String(spec.title || 'Key Idea'), 900, FONT_DISP, IS_VERT ? 96 : 92, 40, contentW, 3);
  const lineH = titleFit.fontSize * 1.18;
  const startY = cy - ((titleFit.lines.length - 1) * lineH) / 2;
  titleFit.lines.forEach((ln, idx) => {{
    const lp = springSnappy((tSec - idx * 0.09) / 0.26);
    ctx.save();
    ctx.globalAlpha = clamp01(lp);
    ctx.fillStyle = idx === titleFit.lines.length - 1 ? PAL.text_primary : PAL.text_secondary;
    ctx.font = makeFont(900, titleFit.fontSize, FONT_DISP);
    ctx.textAlign = 'center';
    ctx.fillText(ln, W / 2, startY + idx * lineH + (1 - lp) * 30, contentW);
    ctx.restore();
  }});
  if (p3 > 0.05) {{
    ctx.fillStyle = accText;
    ctx.beginPath();
    ctx.arc(W / 2, startY + Math.max(1, titleFit.lines.length) * lineH + 10, 14 * clamp01(p3), 0, Math.PI * 2);
    ctx.fill();
  }}
  drawSidekickIfRequested(spec, tSec);
}};
</script>
</body>
</html>"""


def compute_scene_cache_key(
    recipe_id: str,
    stickman_style: str,
    width: int,
    height: int,
    fps: int,
    dur_s: float,
    validated_spec: dict[str, Any],
) -> str:
    """Compute a deterministic content-addressed SHA-256 cache key for a scene."""
    payload = [
        SCENE_RENDERER_VERSION,
        str(recipe_id),
        validate_stickman_style(stickman_style, default="none"),
        int(width),
        int(height),
        int(fps),
        round(float(dur_s), 6),
        validated_spec,
    ]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _atomic_copy_or_link(src: Path, dst: Path) -> None:
    """Hardlink or copy src to dst atomically using a temporary path + os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = dst.parent / f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        os.link(src, tmp_link)
        os.replace(tmp_link, dst)
        return
    except OSError:
        if tmp_link.exists():
            tmp_link.unlink(missing_ok=True)

    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.stem}-", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(src, tmp_path)
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _compute_settle_frames(
    validated_spec: dict[str, Any],
    stickman_style: str,
    fps: int,
    total_frames: int,
) -> int:
    """Return frames to capture before static-tail freeze padding, or total_frames when animated."""
    template = validated_spec.get("template", "kinetic_title")
    if stickman_style != "none" or template == "stickman_act":
        return total_frames
    settle_s = TEMPLATE_SETTLE_TIMES_S.get(template)
    if settle_s is None:
        return total_frames
    settle_frames = max(2, int(math.ceil(settle_s * fps)) + 1)
    return min(total_frames, settle_frames)


def _render_batch(batch_json: Path) -> None:
    payload = json.loads(batch_json.read_text(encoding="utf-8"))
    html_path = Path(payload["html_path"])
    width = _validate_safe_int(payload["width"], 1080, 16, 7680)
    height = _validate_safe_int(payload["height"], 1920, 16, 7680)
    fps = _validate_safe_int(payload["fps"], 30, 1, 240)
    stickman_style = validate_stickman_style(payload.get("stickman_style", "B5"), default="none")
    scenes = payload["scenes"]

    html_bytes = html_path.read_bytes()
    font_bytes_map = {
        p.name: p.read_bytes()
        for p in FONT_FILES.values()
        if p.is_file()
    }

    def _handle_stage_route(route: Any) -> None:
        url = route.request.url
        if url == STAGE_HTML_URL:
            route.fulfill(
                status=200,
                content_type="text/html; charset=utf-8",
                body=html_bytes,
            )
            return
        if url.startswith(STAGE_FONTS_PREFIX):
            fname = url[len(STAGE_FONTS_PREFIX):].split("?", 1)[0]
            data = font_bytes_map.get(fname)
            if data is not None:
                route.fulfill(
                    status=200,
                    content_type="font/ttf",
                    headers={"Access-Control-Allow-Origin": "*"},
                    body=data,
                )
                return
        route.abort()

    # Detect NVENC availability once at start of batch (optimization)
    # Always run subprocess check; tests can mock scene_renderer.subprocess.run
    nvenc_available = False
    try:
        nvenc_check = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True, text=True
        )
        nvenc_available = "h264_nvenc" in nvenc_check.stdout
    except (subprocess.CalledProcessError, FileNotFoundError, AttributeError):
        pass

    with _gpu_monitor_session():
        with sync_playwright() as p:
            # Chromium GPU launch args - optimized for hardware acceleration
            # KEY FIX: Removed --use-angle=swiftshader which forces software rasterization
            # Use appropriate ANGLE backend based on hardware availability
            angle_arg = "--use-angle=gl" if nvenc_available else "--use-angle=swiftshader"

            launch_kwargs: dict[str, Any] = {
                "headless": True,
                "args": [
                    "--enable-gpu",
                    "--ignore-gpu-blocklist",
                    "--gpu-rasterization=enabled",
                    "--enable-native-gpu-memory-buffers",
                    "--enable-zero-copy",
                    angle_arg,
                    "--disable-software-rasterizer",
                    "--enable-features=WebRSTERasterizer,HardwareMediaKeyHandling",
                ],
            }
            chromium_exe = _find_chromium_executable()
            if chromium_exe:
                launch_kwargs["executable_path"] = chromium_exe
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            page.route("**/*", _handle_stage_route)
            page.goto(STAGE_HTML_URL, wait_until="load")
            page.evaluate(
                "async () => { await Promise.all(Array.from(document.fonts).map(f => f.load())); await document.fonts.ready; }"
            )

            for sc in scenes:
                out_mp4 = Path(sc["out_mp4"])
                out_mp4.parent.mkdir(parents=True, exist_ok=True)
                dur = float(sc["dur_s"])
                spec = validate_visual_spec(sc.get("visual_spec") or {})
                total_frames = max(6, int(math.ceil((dur + 0.10) * fps)))
                capture_frames = _compute_settle_frames(spec, stickman_style, fps, total_frames)

                frames_bytes: list[bytes] = []
                for idx in range(capture_frames):
                    t_sec = min(dur, idx / fps)
                    page.evaluate("([spec, t, dur]) => window.renderSpec(spec, t, dur)", [spec, t_sec, dur])
                    frames_bytes.append(page.screenshot())
                payload = b"".join(frames_bytes)

                bt709_vf = (
                    "scale=out_color_matrix=bt709:out_range=tv,"
                    "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
                )
                extra_dur_args: list[str] = []
                if capture_frames < total_frames:
                    captured_dur = capture_frames / fps
                    stop_duration = max(0.0, dur - captured_dur) + 0.10
                    vf = f"tpad=stop_mode=clone:stop_duration={stop_duration:.3f},{bt709_vf}"
                    extra_dur_args = ["-t", f"{dur:.3f}"]
                else:
                    vf = bt709_vf

                fd, tmp_out_name = tempfile.mkstemp(dir=out_mp4.parent, prefix=f".{out_mp4.stem}-", suffix=".mp4")
                os.close(fd)
                tmp_out_mp4 = Path(tmp_out_name)

                render_vf = vf

                def _encode_pipe(enc_args: list[str]) -> None:
                    subprocess.run(
                        [
                            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                            "-framerate", str(fps),
                            "-f", "image2pipe", "-vcodec", "png",
                            "-i", "pipe:0",
                            "-vf", render_vf,
                            *extra_dur_args,
                            *enc_args,
                            "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart",
                            str(tmp_out_mp4),
                        ],
                        input=payload,
                        check=True,
                    )

                # Try NVENC with GPU acceleration (gated by semaphore), fall back to libx264 on busy or failure
                encoded = False
                if nvenc_available and _NVENC_SEMAPHORE.acquire(blocking=False):
                    try:
                        _encode_pipe(["-c:v", "h264_nvenc", "-preset", "p1", "-rc", "constqp", "-qp", "18"])
                        encoded = True
                    except subprocess.CalledProcessError:
                        nvenc_available = False
                    finally:
                        _NVENC_SEMAPHORE.release()

                # Fallback: use libx264 CPU encoding
                if not encoded:
                    _encode_pipe(["-c:v", "libx264", "-preset", "veryfast", "-crf", "17"])

                if tmp_out_mp4.exists():
                    os.replace(tmp_out_mp4, out_mp4)

                cache_mp4 = sc.get("cache_mp4")
                if cache_mp4:
                    _atomic_copy_or_link(out_mp4, Path(cache_mp4))
            browser.close()


def render_scenes_parallel(
    scenes: list[dict[str, Any]],
    assets_dir: Path,
    recipe_id: str,
    stickman_style: str = "B5",
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    max_workers: int = 16,
    cache_dir: Path | None = None,
) -> list[str]:
    """Render template/stickman scenes across parallel Chromium subprocesses."""
    if not scenes:
        return []
    assets_dir.mkdir(parents=True, exist_ok=True)
    palette = load_palette(recipe_id)
    safe_stickman = validate_stickman_style(stickman_style, default="none")

    pending_scenes: list[dict[str, Any]] = []
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    for sc in scenes:
        validated_spec = validate_visual_spec(sc.get("visual_spec") or {})
        sc_copy = dict(sc)
        sc_copy["visual_spec"] = validated_spec
        if cache_dir is not None:
            key = compute_scene_cache_key(
                recipe_id=recipe_id,
                stickman_style=safe_stickman,
                width=width,
                height=height,
                fps=fps,
                dur_s=float(sc["dur_s"]),
                validated_spec=validated_spec,
            )
            cached_mp4 = cache_dir / f"{key}.mp4"
            if cached_mp4.is_file() and cached_mp4.stat().st_size > 0:
                _atomic_copy_or_link(cached_mp4, Path(sc["out_mp4"]))
                continue
            sc_copy["cache_mp4"] = str(cached_mp4)
        pending_scenes.append(sc_copy)

    if not pending_scenes:
        return [str(sc["out_mp4"]) for sc in scenes]

    # Cap concurrent Chromium instances to avoid exhausting 6GB VRAM / GL contexts.
    chromium_cap = max(1, int(os.environ.get("VIDMAKER_CHROMIUM_MAX_WORKERS", "6")))
    worker_count = max(1, min(int(max_workers), chromium_cap, len(pending_scenes)))
    chunks: list[list[dict[str, Any]]] = [[] for _ in range(worker_count)]
    for i, sc in enumerate(pending_scenes):
        chunks[i % worker_count].append(sc)

    with tempfile.TemporaryDirectory(dir=assets_dir, prefix="scene-tmp-") as td:
        tmp_dir = Path(td)
        html_path = tmp_dir / "_template_stage.html"
        html_path.write_text(_build_template_html(palette, safe_stickman, width, height), encoding="utf-8")

        batch_files: list[Path] = []
        for wi, chunk in enumerate(chunks):
            if not chunk:
                continue
            bf = tmp_dir / f"_batch_{wi}.json"
            bf.write_text(
                json.dumps({
                    "html_path": str(html_path),
                    "width": width,
                    "height": height,
                    "fps": fps,
                    "stickman_style": safe_stickman,
                    "scenes": chunk,
                }),
                encoding="utf-8",
            )
            batch_files.append(bf)

        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            futs = [
                pool.submit(
                    subprocess.run,
                    [sys.executable, str(Path(__file__).resolve()), "--batch", str(bf)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                for bf in batch_files
            ]
            for fut in as_completed(futs):
                fut.result()

    return [str(sc["out_mp4"]) for sc in scenes]


def main() -> int:
    parser = argparse.ArgumentParser(description="Render parameterized light-theme scenes.")
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    _render_batch(args.batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
