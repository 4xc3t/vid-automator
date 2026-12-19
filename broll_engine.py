#!/usr/bin/env python3
"""Fast, SSRF-safe, preview-first parallel B-roll & local asset resolver."""

from __future__ import annotations

import functools
import hashlib
import ipaddress
import json
import math
import os
import re
import shutil
import socket
import stat
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

try:
    from PIL import Image, ImageDraw, ImageFont, ImageOps
except ImportError:  # pragma: no cover - optional only if PIL absent outside venv
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]

STYLES_DIR = Path.home() / "Downloads/AI Video Edit - Assets/Styles folder used in the video"
LOCAL_BROLL_DIR = STYLES_DIR / "B rolls"
LOCAL_SFX_DIR = STYLES_DIR / "sound_effects"
SEARCH_CACHE_DIR = Path.home() / ".cache" / "vidmaker" / "broll_search"
SEARCH_CACHE_TTL_SECONDS = 24 * 60 * 60
_CACHE_CLEANUP_INTERVAL_SECONDS = 60 * 60
_CACHE_FORMAT_VERSION = 1

USER_AGENT = "VidMaker-FastBroll/1.0"
MAX_WIKIMEDIA_BYTES = 8_000_000
MAX_VIDEO_BYTES = 50 * 1024 * 1024
MAX_IMGFLIP_BYTES = 15 * 1024 * 1024
MAX_JSON_BYTES = 10 * 1024 * 1024
MAX_REDIRECT_HOPS = 5

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_GIF_EXTS = {".gif"}
LOCAL_VIDEO_EXTS = {".mp4", ".mov", ".webm"}
LOCAL_MEME_DIRS = (STYLES_DIR / "memes", STYLES_DIR / "gifs")

_VALID_OVERLAY_POSITIONS = {
    "center_top",
    "top_right",
    "top_left",
    "center",
    "bottom_right",
    "bottom_left",
}
_VALID_TRIGGER_TYPES = {"interval", "time_range", "keyword"}
_VALID_SOURCE_TYPES = {"auto", "keyword_broll", "meme_gif", "preloaded"}
_VALID_DISPLAY_MODES = {"auto", "overlay", "fullscreen"}


def default_b_rules() -> dict[str, Any]:
    """Return default B-Rules configuration favoring overlays and keyword -> meme/gif -> preloaded priority."""
    return {
        "enabled": True,
        "overlay_preference": 0.80,
        "keyword_broll_prob": 0.55,
        "meme_gif_prob": 0.30,
        "preloaded_prob": 0.15,
        "keyword_min_dur_s": 0.7,
        "keyword_max_dur_s": 1.0,
        "context_strictness": 0.70,
        "default_interval_s": 0.0,
        "rules": [],
    }


def _clamp_float(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(lo, min(hi, num))


def normalize_b_rules(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and clamp a B-Rules payload into canonical form."""
    base = default_b_rules()
    if not isinstance(raw, dict):
        return base

    base["enabled"] = bool(raw.get("enabled", True))
    base["overlay_preference"] = round(_clamp_float(raw.get("overlay_preference"), 0.0, 1.0, 0.80), 3)
    base["keyword_broll_prob"] = round(_clamp_float(raw.get("keyword_broll_prob"), 0.0, 1.0, 0.55), 3)
    base["meme_gif_prob"] = round(_clamp_float(raw.get("meme_gif_prob"), 0.0, 1.0, 0.30), 3)
    base["preloaded_prob"] = round(_clamp_float(raw.get("preloaded_prob"), 0.0, 1.0, 0.15), 3)
    kmin = round(_clamp_float(raw.get("keyword_min_dur_s"), 0.5, 2.0, 0.7), 2)
    kmax = round(_clamp_float(raw.get("keyword_max_dur_s"), kmin, 2.5, max(kmin, 1.0)), 2)
    base["keyword_min_dur_s"] = kmin
    base["keyword_max_dur_s"] = kmax
    base["context_strictness"] = round(_clamp_float(raw.get("context_strictness"), 0.0, 1.0, 0.70), 3)
    base["default_interval_s"] = round(_clamp_float(raw.get("default_interval_s"), 0.0, 120.0, 0.0), 2)

    raw_rules = raw.get("rules")
    norm_rules: list[dict[str, Any]] = []
    if isinstance(raw_rules, list):
        for idx, item in enumerate(raw_rules[:64]):
            if not isinstance(item, dict):
                continue
            trig = str(item.get("trigger_type") or "interval").strip().lower()
            if trig not in _VALID_TRIGGER_TYPES:
                trig = "interval"
            src = str(item.get("source_type") or "auto").strip().lower()
            if src not in _VALID_SOURCE_TYPES:
                src = "auto"
            disp = str(item.get("display_mode") or "overlay").strip().lower()
            if disp not in _VALID_DISPLAY_MODES:
                disp = "overlay"
            pos = str(item.get("overlay_pos") or "center_top").strip().lower()
            if pos not in _VALID_OVERLAY_POSITIONS:
                pos = "center_top"
            raw_kw = item.get("keywords")
            if isinstance(raw_kw, str):
                kws = [k.strip() for k in raw_kw.split(",") if k.strip()]
            elif isinstance(raw_kw, list):
                kws = [str(k).strip() for k in raw_kw if str(k).strip()]
            else:
                kws = []
            start_s = round(_clamp_float(item.get("start_s"), 0.0, 7200.0, 0.0), 2)
            end_s = round(_clamp_float(item.get("end_s"), 0.0, 7200.0, 0.0), 2)
            if end_s > 0.0 and end_s < start_s:
                start_s, end_s = end_s, start_s
            norm_rules.append({
                "id": str(item.get("id") or f"rule_{idx + 1}")[:48],
                "trigger_type": trig,
                "every_s": round(_clamp_float(item.get("every_s"), 0.5, 300.0, 5.0), 2),
                "start_s": start_s,
                "end_s": end_s,
                "keywords": kws[:16],
                "source_type": src,
                "display_mode": disp,
                "overlay_pos": pos,
                "overlay_scale": round(_clamp_float(item.get("overlay_scale"), 0.25, 0.85, 0.52), 2),
                "duration_s": round(_clamp_float(item.get("duration_s"), 0.0, 5.0, 0.0), 2),
            })
    base["rules"] = norm_rules
    return base
MIN_CLIP_DIMENSION = 480
MIN_IMGFLIP_DIMENSION = 320
MIN_STOCK_API_WIDTH = 720
MIN_ENCODED_DURATION_S = 1.5

_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_CACHE_FILE_RE = re.compile(r"^[0-9a-f]{64}\.json$")
_CACHE_TMP_RE = re.compile(r"^\.[0-9a-f]{64}-[A-Za-z0-9_]+\.tmp$")

_IMGFLIP_TTL_S = 900.0
_IMGFLIP_LOCK = threading.Lock()
_IMGFLIP_CACHE: tuple[float, list[dict[str, Any]]] | None = None
_SOURCES_LOCK = threading.Lock()
_PROBE_CACHE_LOCK = threading.Lock()
_USAGE_LOCK = threading.Lock()
_CACHE_LOCKS = tuple(threading.Lock() for _ in range(256))
_CLEANUP_LOCK = threading.Lock()
_LAST_CLEANUP_MONOTONIC: float | None = None

_ORIG_URLOPEN = urllib.request.urlopen
_ORIG_BUILD_OPENER = urllib.request.build_opener

STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "of", "to", "in", "on", "with",
    "is", "are", "was", "were", "how", "why", "what", "when", "from", "into",
    "that", "this", "it", "you", "your", "they", "their", "its", "about",
    "video", "clip", "broll", "footage", "real", "world", "modern",
}

SYNONYM_GROUPS: dict[str, set[str]] = {
    "code": {"code", "coding", "programming", "software", "developer", "script", "rules", "if", "else", "algorithm"},
    "chip": {"ai", "ml", "machine", "learning", "model", "neural", "weights", "compute", "gpu", "cpu", "hardware", "microchip", "circuit"},
    "server": {"datacenter", "server", "cloud", "network", "email", "gmail", "spam", "filter", "database", "backend", "internet"},
    "fiber": {"data", "network", "signal", "stream", "fast", "latency", "packet", "cluster", "patterns", "hidden"},
    "robot": {"robot", "robotics", "reinforcement", "agent", "autonomous", "walk", "humanoid", "control", "trial"},
    "phone": {"phone", "smartphone", "app", "netflix", "viewer", "scrolling", "feed", "recommendation", "user", "social"},
    "hacker": {"fraud", "security", "phishing", "spam", "malware", "cybersecurity", "attack", "anomaly"},
    "chart": {"stock", "market", "metrics", "loss", "reward", "score", "growth", "revenue", "finance", "money"},
    "earth": {"global", "world", "planet", "scale", "billion", "million", "earth"},
    "stress": {"fail", "error", "mistake", "wrong", "bug", "crash", "frustrated", "problem"},
    "team": {"team", "startup", "office", "meeting", "work", "people", "collaborating"},
    "cash": {"money", "cost", "price", "dollar", "profit", "budget", "billion"},
}

OFFTOPIC_TERMS = {
    "sars", "cov-2", "omicron", "coronavirus", "pathology", "histology",
    "shell", "slate", "snail", "fossil", "specimen", "taxidermy", "podcast",
    "full movie", "audiobook", "karaoke", "ambient sleep", "10 hours",
}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable urllib automatic redirect following so every hop can be SSRF-checked."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}-",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _atomic_write_json(target: Path, data: Any, *, indent: int | None = 2) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=indent, separators=None if indent else (",", ":"))
    _atomic_write_text(target, text)


def _redact_secret(message: Any, *secrets: str) -> str:
    safe = str(message)
    for secret in secrets:
        if not secret:
            continue
        safe = safe.replace(secret, "***")
        for encoded in (urllib.parse.quote(secret), urllib.parse.quote_plus(secret)):
            if encoded and encoded != secret:
                safe = safe.replace(encoded, "***")
    return safe


def _header_get(headers: Any, name: str) -> str | None:
    if not headers:
        return None
    if hasattr(headers, "get"):
        val = headers.get(name)
        if isinstance(val, str):
            return val
        lower = name.lower()
        try:
            for k, v in headers.items():
                if isinstance(k, str) and k.lower() == lower and isinstance(v, str):
                    return v
        except Exception:
            pass
    return None


def _is_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        if not _is_public_ip(ip_obj.ipv4_mapped):
            return False
    return not (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def _validate_public_https_url(url: str) -> str:
    """Validate that url uses https://, has no embedded credentials, and resolves only to public IPs."""
    if not isinstance(url, str):
        raise ValueError("URL must be a string")
    cleaned = url.strip()
    if not cleaned or any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise ValueError("Invalid or empty URL")
    try:
        parsed = urllib.parse.urlsplit(cleaned)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Malformed URL: {exc}") from exc

    if parsed.scheme.lower() != "https":
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
    if parsed.scheme != "https":
        cleaned = urllib.parse.urlunsplit(("https", parsed.netloc, parsed.path, parsed.query, parsed.fragment))
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Credentials in URL are forbidden")
    host = parsed.hostname
    if not host:
        raise ValueError("URL missing hostname")

    host_l = host.lower().rstrip(".")
    if host_l in {"localhost", "ip6-localhost", "ip6-loopback"} or host_l.endswith((".localhost", ".local", ".internal")):
        raise ValueError(f"Forbidden internal hostname: {host}")

    host_bare = host.strip("[]").split("%", 1)[0]
    try:
        literal_ip = ipaddress.ip_address(host_bare)
    except ValueError:
        literal_ip = None
    if literal_ip is not None and not _is_public_ip(literal_ip):
        raise ValueError(f"Non-public IP address blocked: {host_bare}")

    try:
        records = socket.getaddrinfo(host_bare, port or 443)
    except socket.gaierror as exc:
        raise ValueError(f"DNS resolution failed for {host_bare}: {exc}") from exc
    if not records:
        raise ValueError(f"No DNS records resolved for {host_bare}")

    for rec in records:
        sockaddr = rec[4] if len(rec) >= 5 else None
        if not sockaddr:
            raise ValueError(f"Invalid DNS sockaddr for {host_bare}")
        ip_raw = str(sockaddr[0]).split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(ip_raw)
        except ValueError as exc:
            raise ValueError(f"Unparseable resolved IP {ip_raw!r}") from exc
        if not _is_public_ip(ip_obj):
            raise ValueError(f"Blocked non-public resolved IP {ip_raw} for {host_bare}")

    return cleaned


def _safe_public_url(value: Any) -> str | None:
    """Return an HTTPS page URL stripped of query string, fragment, and credentials."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = urllib.parse.urlsplit(value.strip())
    except ValueError:
        return None
    if parsed.scheme.lower() != "https" or not parsed.hostname or parsed.username is not None or parsed.password is not None:
        return None
    return urllib.parse.urlunsplit(("https", parsed.netloc, parsed.path, "", ""))


def _open_url_once(req: urllib.request.Request, timeout_s: int):
    if urllib.request.urlopen is not _ORIG_URLOPEN:
        return urllib.request.urlopen(req, timeout=timeout_s)
    opener = (
        urllib.request.build_opener(_NoRedirectHandler())
        if urllib.request.build_opener is not _ORIG_BUILD_OPENER
        else _NO_REDIRECT_OPENER
    )
    return opener.open(req, timeout=timeout_s)


def _open_with_redirects(
    url: str,
    timeout_s: int,
    headers: dict[str, str] | None = None,
    secrets: tuple[str, ...] = (),
):
    current_url = _validate_public_https_url(url)
    for hop in range(MAX_REDIRECT_HOPS + 1):
        req_headers = {"User-Agent": USER_AGENT}
        if headers and hop == 0:
            req_headers.update(headers)
        req = urllib.request.Request(current_url, headers=req_headers)
        try:
            resp = _open_url_once(req, timeout_s)
        except urllib.error.HTTPError as err:
            if err.code in {301, 302, 303, 307, 308}:
                location = _header_get(getattr(err, "headers", None), "Location")
                err.close()
                if not location:
                    raise ValueError("HTTP redirect missing Location header") from err
                current_url = _validate_public_https_url(urllib.parse.urljoin(current_url, location))
                continue
            status = err.code
            err_headers = getattr(err, "headers", None)
            cf_mitigated = (_header_get(err_headers, "cf-mitigated") or "").lower()
            ctype = (_header_get(err_headers, "content-type") or "").lower()
            snippet = ""
            try:
                snippet = err.read(2048).decode("utf-8", errors="ignore").lower()
            except Exception:
                pass
            err.close()
            if cf_mitigated == "challenge" or ("text/html" in ctype and ("just a moment" in snippet or "/cdn-cgi/challenge-platform/" in snippet)):
                raise RuntimeError("Blocked by Cloudflare HTML challenge") from None
            raise RuntimeError(_redact_secret(f"HTTP {status} for {current_url}", *secrets)) from None
        except Exception as exc:
            raise RuntimeError(_redact_secret(f"{type(exc).__name__}: {exc}", *secrets)) from None

        status = getattr(resp, "status", None)
        if not isinstance(status, int):
            getcode = getattr(resp, "getcode", None)
            if callable(getcode):
                code_val = getcode()
                if isinstance(code_val, int):
                    status = code_val
        if isinstance(status, int) and status in {301, 302, 303, 307, 308}:
            location = _header_get(getattr(resp, "headers", None), "Location")
            if hasattr(resp, "close"):
                resp.close()
            if not location:
                raise ValueError("HTTP redirect missing Location header")
            current_url = _validate_public_https_url(urllib.parse.urljoin(current_url, location))
            continue
        if isinstance(status, int) and status >= 400:
            resp_headers = getattr(resp, "headers", None)
            cf_mitigated = (_header_get(resp_headers, "cf-mitigated") or "").lower()
            ctype = (_header_get(resp_headers, "content-type") or "").lower()
            snippet = ""
            try:
                snippet = resp.read(2048).decode("utf-8", errors="ignore").lower()
            except Exception:
                pass
            if hasattr(resp, "close"):
                resp.close()
            if cf_mitigated == "challenge" or ("text/html" in ctype and ("just a moment" in snippet or "/cdn-cgi/challenge-platform/" in snippet)):
                raise RuntimeError("Blocked by Cloudflare HTML challenge")
            raise RuntimeError(_redact_secret(f"HTTP {status} for {current_url}", *secrets))
        return resp
    raise ValueError("Too many HTTP redirects")


def _parse_content_length(headers: Any) -> int | None:
    cl_raw = _header_get(headers, "Content-Length")
    if cl_raw is None:
        return None
    cl_str = cl_raw.strip()
    if not cl_str:
        return None
    try:
        cl_val = int(cl_str)
    except ValueError as exc:
        raise ValueError(f"Invalid Content-Length header: {cl_raw!r}") from exc
    if cl_val < 0:
        raise ValueError(f"Negative Content-Length header: {cl_val}")
    return cl_val


def _safe_download(
    url: str,
    dest_tmp: Path,
    max_bytes: int,
    timeout_s: int = 12,
    headers: dict[str, str] | None = None,
    secrets: tuple[str, ...] = (),
) -> int:
    """Download an SSRF-checked HTTPS resource atomically with size caps and truncation checks."""
    dest_tmp.parent.mkdir(parents=True, exist_ok=True)
    resp = _open_with_redirects(url, timeout_s=timeout_s, headers=headers, secrets=secrets)
    staged_path: Path | None = None
    total = 0
    try:
        expected_len = _parse_content_length(getattr(resp, "headers", None))
        if expected_len is not None and expected_len > max_bytes:
            raise ValueError(f"Content-Length {expected_len} exceeds limit {max_bytes}")

        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest_tmp.parent,
            prefix=f".{dest_tmp.name}-",
            suffix=".part",
            delete=False,
        ) as fh:
            staged_path = Path(fh.name)
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"Download exceeded byte limit ({max_bytes})")
                fh.write(chunk)
            fh.flush()
            os.fsync(fh.fileno())

        if total == 0:
            raise ValueError("Empty download payload")
        if expected_len is not None and total != expected_len:
            raise ValueError(f"Truncated download: got {total} bytes, expected {expected_len}")

        os.replace(staged_path, dest_tmp)
        staged_path = None
        return total
    finally:
        if hasattr(resp, "close"):
            try:
                resp.close()
            except Exception:
                pass
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)


def _http_json(
    url: str,
    timeout_s: int = 8,
    headers: dict[str, str] | None = None,
    secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    resp = _open_with_redirects(url, timeout_s=timeout_s, headers=headers, secrets=secrets)
    try:
        resp_headers = getattr(resp, "headers", None)
        cf_mitigated = (_header_get(resp_headers, "cf-mitigated") or "").lower()
        ctype = (_header_get(resp_headers, "content-type") or "").lower()
        if cf_mitigated == "challenge":
            raise RuntimeError("Blocked by Cloudflare HTML challenge")
        expected_len = _parse_content_length(resp_headers)
        if expected_len is not None and expected_len > MAX_JSON_BYTES:
            raise ValueError(f"JSON Content-Length {expected_len} exceeds limit {MAX_JSON_BYTES}")
        raw = resp.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            raise ValueError(f"JSON payload exceeded {MAX_JSON_BYTES} bytes")
        text = raw.decode("utf-8", errors="replace")
        if "text/html" in ctype:
            low = text[:4096].lower()
            if "just a moment" in low or "/cdn-cgi/challenge-platform/" in low:
                raise RuntimeError("Blocked by Cloudflare HTML challenge")
            raise RuntimeError(_redact_secret(f"Unexpected HTML response from {url}", *secrets))
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(_redact_secret(f"Invalid JSON response: {exc}", *secrets)) from None
    finally:
        if hasattr(resp, "close"):
            try:
                resp.close()
            except Exception:
                pass


# ----------------------------------------------------------------------
# Tokenization, Local B-Roll Indexing & ffprobe Cache
# ----------------------------------------------------------------------
def _tokens(text: str) -> set[str]:
    words = {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 2 and w not in STOPWORDS}
    expanded = set(words)
    for w in words:
        for group_key, syns in SYNONYM_GROUPS.items():
            if w in syns:
                expanded.add(group_key)
                expanded.update(syns)
    return expanded


def _load_json_safe(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _parse_sidecar_map(raw: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if isinstance(raw, dict):
        src = raw.get("clips") if isinstance(raw.get("clips"), dict) else raw
        for k, v in src.items():
            if not isinstance(k, str):
                continue
            entry = dict(v) if isinstance(v, dict) else {"description": str(v)}
            out[k] = entry
            out[Path(k).stem] = entry
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            key = item.get("file") or item.get("filename") or item.get("name")
            if isinstance(key, str) and key:
                out[key] = item
                out[Path(key).stem] = item
    return out


def _probe_media(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height:format=duration",
        "-of", "json",
        str(path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=6, check=False)
    except (OSError, subprocess.SubprocessError):
        return {"width": 0, "height": 0, "duration": 0.0, "probed": False}
    if res.returncode != 0 or not res.stdout.strip():
        return {"width": 0, "height": 0, "duration": 0.0, "probed": False}
    try:
        data = json.loads(res.stdout)
    except ValueError:
        return {"width": 0, "height": 0, "duration": 0.0, "probed": False}
    streams = data.get("streams") or []
    s0 = streams[0] if streams and isinstance(streams[0], dict) else {}
    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
    try:
        width = int(s0.get("width") or 0)
        height = int(s0.get("height") or 0)
    except (TypeError, ValueError):
        width, height = 0, 0
    try:
        duration = float(fmt.get("duration") or s0.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration):
        duration = 0.0
    return {
        "width": width,
        "height": height,
        "duration": duration,
        "probed": width > 0 and height > 0,
    }


def _scan_broll_dir(directory: Path, scope: str) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    meta_map = _parse_sidecar_map(_load_json_safe(directory / "metadata.json"))
    attr_map = _parse_sidecar_map(_load_json_safe(directory / "ATTRIBUTION.json"))
    probe_cache_path = directory / ".probe_cache.json"

    with _PROBE_CACHE_LOCK:
        raw_probe = _load_json_safe(probe_cache_path)
        probe_cache: dict[str, dict[str, Any]] = dict(raw_probe) if isinstance(raw_probe, dict) else {}
        probe_dirty = False

    candidates = sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in LOCAL_VIDEO_EXTS
    )

    items: list[dict[str, Any]] = []
    for p in candidates:
        try:
            st = p.stat()
        except OSError:
            continue

        meta_entry = meta_map.get(p.name) or meta_map.get(p.stem) or {}
        attr_entry = attr_map.get(p.name) or attr_map.get(p.stem) or {}

        cached = probe_cache.get(p.name)
        width, height, duration, probed = 0, 0, 0.0, False
        if (
            isinstance(cached, dict)
            and cached.get("mtime_ns") == st.st_mtime_ns
            and cached.get("size") == st.st_size
            and int(cached.get("width") or 0) > 0
            and int(cached.get("height") or 0) > 0
        ):
            width = int(cached["width"])
            height = int(cached["height"])
            duration = float(cached.get("duration") or 0.0)
            probed = True
        else:
            info = _probe_media(p)
            if info["probed"]:
                width = int(info["width"])
                height = int(info["height"])
                duration = float(info["duration"])
                probed = True
                with _PROBE_CACHE_LOCK:
                    probe_cache[p.name] = {
                        "mtime_ns": st.st_mtime_ns,
                        "size": st.st_size,
                        "width": width,
                        "height": height,
                        "duration": duration,
                    }
                    probe_dirty = True
            elif meta_entry.get("width") and meta_entry.get("height"):
                try:
                    width = int(meta_entry["width"])
                    height = int(meta_entry["height"])
                    duration = float(meta_entry.get("duration") or 0.0)
                    probed = width > 0 and height > 0
                except (TypeError, ValueError):
                    pass

        extra_parts: list[str] = []
        explicit_tag_words: set[str] = set()
        for field in ("title", "description"):
            val = meta_entry.get(field)
            if isinstance(val, str) and val.strip():
                extra_parts.append(val)
        for field in ("tags", "keywords", "queries"):
            val = meta_entry.get(field)
            if isinstance(val, list):
                joined = " ".join(str(x) for x in val if x)
                extra_parts.append(joined)
                explicit_tag_words.update(
                    w for w in re.findall(r"[a-z0-9]+", joined.lower()) if len(w) >= 2 and w not in STOPWORDS
                )
            elif isinstance(val, str) and val.strip():
                extra_parts.append(val)
                explicit_tag_words.update(
                    w for w in re.findall(r"[a-z0-9]+", val.lower()) if len(w) >= 2 and w not in STOPWORDS
                )

        combined_text = f"{p.stem.replace('_', ' ')} {' '.join(extra_parts)}"
        items.append({
            "path": p,
            "name": p.stem,
            "tokens": _tokens(combined_text),
            "explicit_words": explicit_tag_words,
            "scope": scope,
            "width": width,
            "height": height,
            "duration": duration,
            "probed": probed,
            "metadata": meta_entry,
            "attribution": attr_entry,
        })

    if probe_dirty:
        with _PROBE_CACHE_LOCK:
            try:
                _atomic_write_json(probe_cache_path, probe_cache)
            except OSError:
                pass

    return items


def index_local_broll(channel_broll_dir: Path | None = None) -> list[dict[str, Any]]:
    """Index channel-specific B-roll (if provided) followed by global LOCAL_BROLL_DIR."""
    items: list[dict[str, Any]] = []
    seen_resolved: set[Path] = set()

    if channel_broll_dir is not None and channel_broll_dir.is_dir():
        for item in _scan_broll_dir(channel_broll_dir, scope="channel"):
            rp = item["path"].resolve()
            if rp not in seen_resolved:
                seen_resolved.add(rp)
                items.append(item)

    if LOCAL_BROLL_DIR.is_dir():
        for item in _scan_broll_dir(LOCAL_BROLL_DIR, scope="global"):
            rp = item["path"].resolve()
            if rp not in seen_resolved:
                seen_resolved.add(rp)
                items.append(item)

    return items


def _clip_matches_orientation(item: dict[str, Any], is_vertical: bool) -> bool:
    w = int(item.get("width") or 0)
    h = int(item.get("height") or 0)
    if w > 0 and h > 0:
        return (h > w) if is_vertical else (w > h)
    name_l = str(item.get("name") or "").lower()
    has_vert_hint = any(tok in name_l for tok in ("9x16", "vertical", "portrait"))
    has_land_hint = any(tok in name_l for tok in ("16x9", "horizontal", "landscape"))
    if has_vert_hint and not has_land_hint:
        return is_vertical
    if has_land_hint and not has_vert_hint:
        return not is_vertical
    return True


def _match_local_broll_item(
    query: str,
    used_counts: dict[str, int] | None = None,
    is_vertical: bool | None = None,
    strict_aspect: bool = False,
    channel_broll_dir: Path | None = None,
) -> tuple[dict[str, Any] | None, int, bool]:
    items = index_local_broll(channel_broll_dir=channel_broll_dir)
    if not items:
        return None, 0, False

    q_raw = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) >= 2 and w not in STOPWORDS}
    q_exp = _tokens(query)
    best_item: dict[str, Any] | None = None
    best_adj = -1e9
    best_raw_score = 0
    best_orient_ok = False

    for item in items:
        if item.get("probed") and (int(item.get("width") or 0) < MIN_CLIP_DIMENSION or int(item.get("height") or 0) < MIN_CLIP_DIMENSION):
            continue

        orient_ok = True if is_vertical is None else _clip_matches_orientation(item, is_vertical)
        if strict_aspect and is_vertical is not None and not orient_ok:
            continue

        name_words = set(re.findall(r"[a-z0-9]+", item["name"].lower())) | set(item.get("explicit_words") or set())
        direct_hits = len(q_raw & name_words)
        syn_hits = len(q_exp & item["tokens"])
        raw_score = direct_hits * 3 + syn_hits
        if raw_score <= 0:
            continue

        penalty = (used_counts or {}).get(str(item["path"]), 0) * 1.5
        channel_boost = 2.0 if item.get("scope") == "channel" else 0.0
        aspect_penalty = 3.0 if (is_vertical is not None and not orient_ok) else 0.0
        adj = raw_score + channel_boost - penalty - aspect_penalty

        if adj > best_adj:
            best_adj = adj
            best_raw_score = raw_score
            best_item = item
            best_orient_ok = orient_ok

    if best_item is None:
        return None, 0, False
    return best_item, best_raw_score, best_orient_ok


def match_local_broll(
    query: str,
    used_counts: dict[str, int] | None = None,
    is_vertical: bool | None = None,
    strict_aspect: bool = False,
    channel_broll_dir: Path | None = None,
) -> tuple[Path | None, int]:
    """Return best matching local B-roll clip and its relevance score."""
    item, raw_score, _ = _match_local_broll_item(
        query=query,
        used_counts=used_counts,
        is_vertical=is_vertical,
        strict_aspect=strict_aspect,
        channel_broll_dir=channel_broll_dir,
    )
    return (item["path"] if item is not None else None), raw_score


def match_local_sfx(cue: str = "whoosh", idx: int = 0) -> str:
    """Pick a clean local WAV SFX matching a transition/pop/impact cue."""
    if not LOCAL_SFX_DIR.is_dir():
        return ""
    all_sfx = sorted(p for p in LOCAL_SFX_DIR.glob("*.wav") if not p.name.startswith("._"))
    if not all_sfx:
        return ""
    cue_l = (cue or "").lower()
    filtered = [p for p in all_sfx if cue_l in p.name.lower()]
    pool = filtered or all_sfx
    return str(pool[idx % len(pool)])


# ----------------------------------------------------------------------
# 24h TTL Search Cache & Raw Cache Sharing
# ----------------------------------------------------------------------
def _cache_key(provider: str, query: str, is_vertical: bool) -> str:
    raw = json.dumps(
        {
            "provider": str(provider).strip().lower(),
            "query": str(query).strip(),
            "is_vertical": bool(is_vertical),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _get_search_cache_lock(provider: str, query: str, is_vertical: bool) -> threading.Lock:
    digest = _cache_key(provider, query, is_vertical)
    return _CACHE_LOCKS[int(digest[:8], 16) % len(_CACHE_LOCKS)]


def _is_same_file(path: Path, expected: os.stat_result) -> bool:
    try:
        cur = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return False
    return stat.S_ISREG(cur.st_mode) and (
        cur.st_dev, cur.st_ino, cur.st_mtime_ns, cur.st_size
    ) == (expected.st_dev, expected.st_ino, expected.st_mtime_ns, expected.st_size)


def _sanitize_cache_url(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = urllib.parse.urlsplit(value.strip())
    except ValueError:
        return None
    if parsed.scheme.lower() != "https" or not parsed.hostname or parsed.username is not None or parsed.password is not None:
        return None
    if parsed.query:
        q_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        filtered = [
            (k, v)
            for k, v in q_pairs
            if k.lower() not in {"key", "api_key", "apikey", "access_token", "auth"}
        ]
        new_query = urllib.parse.urlencode(filtered)
    else:
        new_query = ""
    return urllib.parse.urlunsplit(("https", parsed.netloc, parsed.path, new_query, ""))


def _cleanup_expired_search_cache(*, now: float | None = None, force: bool = False) -> int:
    global _LAST_CLEANUP_MONOTONIC
    mono = time.monotonic()
    with _CLEANUP_LOCK:
        if not force and _LAST_CLEANUP_MONOTONIC is not None and mono - _LAST_CLEANUP_MONOTONIC < _CACHE_CLEANUP_INTERVAL_SECONDS:
            return 0
        _LAST_CLEANUP_MONOTONIC = mono

    if not SEARCH_CACHE_DIR.is_dir():
        return 0
    current_time = time.time() if now is None else now
    deleted = 0
    try:
        with os.scandir(SEARCH_CACHE_DIR) as entries:
            for entry in entries:
                if not (_CACHE_FILE_RE.fullmatch(entry.name) or _CACHE_TMP_RE.fullmatch(entry.name)):
                    continue
                try:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    st = os.stat(entry.path, follow_symlinks=False)
                    age = current_time - st.st_mtime
                    if _CACHE_TMP_RE.fullmatch(entry.name):
                        if age < SEARCH_CACHE_TTL_SECONDS:
                            continue
                    elif 0 <= age < SEARCH_CACHE_TTL_SECONDS:
                        continue
                    p = Path(entry.path)
                    if _is_same_file(p, st):
                        p.unlink(missing_ok=True)
                        deleted += 1
                except OSError:
                    continue
    except OSError:
        pass
    return deleted


def _load_search_cache(provider: str, query: str, is_vertical: bool, *, now: float | None = None) -> list[dict[str, Any]] | None:
    digest = _cache_key(provider, query, is_vertical)
    cache_path = SEARCH_CACHE_DIR / f"{digest}.json"
    try:
        st = cache_path.stat()
    except OSError:
        return None

    current_time = time.time() if now is None else now
    age = current_time - st.st_mtime
    if age < 0 or age >= SEARCH_CACHE_TTL_SECONDS:
        if _is_same_file(cache_path, st):
            cache_path.unlink(missing_ok=True)
        return None

    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("version") != _CACHE_FORMAT_VERSION
            or not isinstance(payload.get("items"), list)
            or not payload["items"]
        ):
            raise ValueError("invalid cache payload")
        items: list[dict[str, Any]] = []
        for raw_item in payload["items"]:
            if not isinstance(raw_item, dict):
                raise ValueError("invalid cache item")
            cleaned = dict(raw_item)
            for ufield in ("url", "download_url", "page_url", "asset_manifest"):
                if ufield in cleaned and cleaned[ufield]:
                    san = _sanitize_cache_url(cleaned[ufield])
                    if not san:
                        raise ValueError(f"unsafe cached URL in {ufield}")
                    cleaned[ufield] = san
            items.append(cleaned)
        return items
    except (OSError, ValueError):
        if _is_same_file(cache_path, st):
            cache_path.unlink(missing_ok=True)
        return None


def _save_search_cache(provider: str, query: str, is_vertical: bool, items: list[dict[str, Any]]) -> bool:
    if not items:
        return False
    sanitized_items: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        cleaned = dict(item)
        valid = True
        for ufield in ("url", "download_url", "page_url", "asset_manifest"):
            if ufield in cleaned and cleaned[ufield]:
                san = _sanitize_cache_url(cleaned[ufield])
                if not san:
                    valid = False
                    break
                cleaned[ufield] = san
        if valid:
            sanitized_items.append(cleaned)
    if not sanitized_items:
        return False

    digest = _cache_key(provider, query, is_vertical)
    cache_path = SEARCH_CACHE_DIR / f"{digest}.json"
    _cleanup_expired_search_cache()
    payload = {"version": _CACHE_FORMAT_VERSION, "items": sanitized_items}
    try:
        _atomic_write_json(cache_path, payload, indent=None)
        return True
    except OSError:
        return False


def _cached_search(
    provider: str,
    query: str,
    is_vertical: bool,
    fetch_fn: Callable[[], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    cached = _load_search_cache(provider, query, is_vertical)
    if cached is not None:
        return cached
    lock = _get_search_cache_lock(provider, query, is_vertical)
    with lock:
        cached = _load_search_cache(provider, query, is_vertical)
        if cached is not None:
            return cached
        items = fetch_fn()
        if items:
            _save_search_cache(provider, query, is_vertical, items)
        return items


def _fetch_raw_to_path(
    cache_key_str: str,
    ext: str,
    raw_dest: Path,
    raw_cache_dir: Path | None,
    download_fn: Callable[[Path], Any],
) -> Path:
    """Reuse raw_cache_dir across 16:9 / 9:16 runs when available; fall back to raw_dest."""
    safe_ext = ext if ext in {".mp4", ".webm", ".mov", ".ogv", ".jpg", ".jpeg", ".png", ".webp"} else ".mp4"
    if raw_cache_dir is None:
        download_fn(raw_dest)
        return raw_dest

    raw_cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(cache_key_str.encode("utf-8")).hexdigest()[:24]
    cached_path = raw_cache_dir / f"{digest}{safe_ext}"
    if cached_path.is_file() and cached_path.stat().st_size > 0:
        return cached_path

    download_fn(raw_dest)
    if not raw_dest.is_file() or raw_dest.stat().st_size == 0:
        raise ValueError("Download produced no output")

    tmp_cache: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=raw_cache_dir,
            prefix=f".{digest}-",
            suffix=f"{safe_ext}.part",
            delete=False,
        ) as fh:
            tmp_cache = Path(fh.name)
            with raw_dest.open("rb") as src:
                shutil.copyfileobj(src, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_cache, cached_path)
        tmp_cache = None
        return cached_path
    finally:
        if tmp_cache is not None:
            tmp_cache.unlink(missing_ok=True)


# ----------------------------------------------------------------------
# Candidate Scoring & FFmpeg Transcode/Validation
# ----------------------------------------------------------------------
def _score_candidate(query: str, title: str, extra: str = "") -> int:
    q_raw = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) >= 2 and w not in STOPWORDS}
    cand_text = f"{title} {extra}".lower()
    for bad in OFFTOPIC_TERMS:
        if bad in cand_text and bad not in query.lower():
            return -10
    cand_words = set(re.findall(r"[a-z0-9]+", cand_text))
    direct = len(q_raw & cand_words)
    expanded = len(_tokens(query) & _tokens(cand_text))
    return direct * 3 + expanded


@functools.lru_cache(maxsize=1)
def _detect_cuda_broll_support() -> bool:
    """Return True if ffmpeg supports both scale_cuda and h264_nvenc."""
    try:
        filters = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        if "scale_cuda" not in (filters.stdout or ""):
            return False
        encoders = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return "h264_nvenc" in (encoders.stdout or "")
    except Exception:
        return False


def _transcode_and_validate(
    raw_path: Path,
    final_mp4: Path,
    is_vertical: bool,
    *,
    sec_start: float = 0.0,
    timeout_s: int = 20,
) -> tuple[int, int, float]:
    w, h = (1080, 1920) if is_vertical else (1920, 1080)
    vf = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1,fps=30,format=yuv420p"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-protocol_whitelist", "file,pipe",
        "-y",
    ]
    if sec_start > 0:
        cmd.extend(["-ss", f"{sec_start:.3f}"])
    cmd.extend([
        "-i", str(raw_path),
        "-t", "4.0",
        "-an",
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "18",
        str(final_mp4),
    ])
    used_gpu = False
    if _detect_cuda_broll_support():
        gpu_vf = (
            f"scale_cuda={w}:{h}:force_original_aspect_ratio=increase:"
            f"reset_sar=1:format=nv12,hwdownload,format=nv12,crop={w}:{h},fps=30,format=yuv420p"
        )
        gpu_cmd = (
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel", "error",
                "-protocol_whitelist", "file,pipe",
                "-y",
                "-hwaccel", "cuda",
                "-hwaccel_output_format", "cuda",
            ]
            + (["-ss", f"{sec_start:.3f}"] if sec_start > 0 else [])
            + [
                "-i", str(raw_path),
                "-t", "4.0",
                "-an",
                "-vf", gpu_vf,
                "-c:v", "h264_nvenc",
                "-preset", "p1",
                "-rc", "constqp",
                "-qp", "18",
                str(final_mp4),
            ]
        )
        try:
            subprocess.run(gpu_cmd, timeout=timeout_s, check=True)
            used_gpu = True
        except subprocess.CalledProcessError:
            pass
    if not used_gpu:
        subprocess.run(cmd, timeout=timeout_s, check=True)
    probe = _probe_media(final_mp4)
    out_w = int(probe.get("width") or 0)
    out_h = int(probe.get("height") or 0)
    out_dur = float(probe.get("duration") or 0.0)
    if not probe.get("probed") or out_w < MIN_CLIP_DIMENSION or out_h < MIN_CLIP_DIMENSION or out_dur < MIN_ENCODED_DURATION_S:
        final_mp4.unlink(missing_ok=True)
        raise ValueError(
            f"Encoded clip failed validation ({out_w}x{out_h}, {out_dur:.2f}s)"
        )
    return out_w, out_h, out_dur


def _claim_candidate(claim_fn: Callable[[list[str]], bool] | None, keys: list[str]) -> bool:
    clean_keys = [k for k in keys if k]
    if not clean_keys or claim_fn is None:
        return True
    return claim_fn(clean_keys)


# ----------------------------------------------------------------------
# Media Providers
# ----------------------------------------------------------------------
def _search_and_fetch_youtube_cc(
    query: str,
    out_dir: Path,
    stem: str,
    is_vertical: bool,
    timeout_s: int = 16,
    claim_fn: Callable[[list[str]], bool] | None = None,
    raw_cache_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Search YouTube metadata first, inspect license/resolution via --dump-json, and slice 4s safely."""
    safe_query = re.sub(r"[\r\n\x00]+", " ", query).strip()
    if not safe_query:
        return None

    def _run_search() -> list[dict[str, Any]]:
        cmd = [
            "yt-dlp",
            "--flat-playlist",
            "--dump-json",
            "--no-warnings",
            "--proto", "-all,https",
            "--",
            f"ytsearch4:{safe_query} creative commons",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        if res.returncode != 0 or not res.stdout.strip():
            return []
        hits: list[dict[str, Any]] = []
        for line in res.stdout.splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            vid = str(item.get("id") or "")
            if not _YT_ID_RE.fullmatch(vid):
                continue
            dur = float(item.get("duration") or 0)
            if dur and (dur < 4 or dur > 420):
                continue
            title = str(item.get("title") or "")
            score = _score_candidate(safe_query, title)
            if score < 3:
                continue
            hits.append({
                "id": f"yt:{vid}",
                "vid": vid,
                "title": title or vid,
                "url": f"https://www.youtube.com/watch?v={vid}",
                "duration": dur,
                "score": score,
            })
        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits

    candidates = _cached_search("youtube_cc", safe_query, is_vertical, _run_search)
    if not candidates:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    for cand in candidates:
        vid = str(cand.get("vid") or "")
        if not _YT_ID_RE.fullmatch(vid):
            continue
        url = f"https://www.youtube.com/watch?v={vid}"
        meta_cmd = [
            "yt-dlp",
            "--dump-json",
            "--no-playlist",
            "--no-warnings",
            "--proto", "-all,https",
            "--",
            url,
        ]
        meta_res = subprocess.run(meta_cmd, capture_output=True, text=True, timeout=10, check=False)
        if meta_res.returncode != 0 or not meta_res.stdout.strip():
            continue
        try:
            info = json.loads(meta_res.stdout.splitlines()[0])
        except ValueError:
            continue

        info_w = int(info.get("width") or 0)
        info_h = int(info.get("height") or 0)
        if info_w == 0 or info_h == 0:
            fmt_dims = [
                (int(f.get("width") or 0), int(f.get("height") or 0))
                for f in (info.get("formats") or [])
                if isinstance(f, dict) and f.get("vcodec") != "none" and f.get("width") and f.get("height")
            ]
            if fmt_dims:
                info_w, info_h = max(fmt_dims, key=lambda d: d[0] * d[1])
        if info_w > 0 and info_h > 0 and (info_w < MIN_CLIP_DIMENSION or info_h < MIN_CLIP_DIMENSION):
            continue

        raw_license = str(info.get("license") or "").strip()
        if "creative commons" in raw_license.lower():
            licence = raw_license
            source_name = "youtube_cc"
        else:
            licence = "YouTube standard/uploader license (verify rights before reuse)"
            source_name = "youtube"

        dur = float(info.get("duration") or cand.get("duration") or 20.0)
        sec_start = max(0, int(dur * 0.25)) if dur > 16 else 0
        if dur > 4 and sec_start + 4 > dur:
            sec_start = max(0, int(dur) - 4)
        sec_end = sec_start + 4

        if not _claim_candidate(claim_fn, [f"yt:{vid}", url]):
            continue

        raw_mp4 = out_dir / f".raw_{stem}.mp4"
        final_mp4 = out_dir / f"{stem}.mp4"

        def _dl_yt(dest_path: Path) -> None:
            dl_cmd = [
                "yt-dlp",
                "--no-warnings",
                "--no-playlist",
                "--proto", "-all,https",
                "--max-filesize", "50M",
                "--download-sections", f"*{sec_start:02d}-{sec_end:02d}",
                "--force-keyframes-at-cuts",
                "-f", "bv*[height>=720][height<=1080][ext=mp4]/bv*[height>=720][height<=1080]/bv*[height<=1080][ext=mp4]/b[height<=1080][ext=mp4]/b[height<=720]",
                "-o", str(dest_path),
                "--",
                url,
            ]
            dl = subprocess.run(dl_cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
            if not dest_path.is_file():
                alt = sorted(dest_path.parent.glob(f"{dest_path.name}.*"))
                if alt:
                    os.replace(alt[0], dest_path)
            if dl.returncode != 0 or not dest_path.is_file():
                raise RuntimeError(f"yt-dlp failed for {vid}")

        try:
            src_raw = _fetch_raw_to_path(
                f"yt:{vid}:{sec_start}-{sec_end}",
                ".mp4",
                raw_mp4,
                raw_cache_dir,
                _dl_yt,
            )
            out_w, out_h, out_dur = _transcode_and_validate(src_raw, final_mp4, is_vertical)
        except Exception:
            final_mp4.unlink(missing_ok=True)
            raise
        finally:
            raw_mp4.unlink(missing_ok=True)
            for p in out_dir.glob(f".raw_{stem}*"):
                p.unlink(missing_ok=True)

        return {
            "id": f"yt:{vid}",
            "file": str(final_mp4),
            "source": source_name,
            "title": str(info.get("title") or cand.get("title") or vid),
            "url": url,
            "licence": licence,
            "width": out_w,
            "height": out_h,
            "duration": out_dur,
            "score": cand["score"],
        }
    return None


def _search_and_fetch_wikimedia(
    query: str,
    out_dir: Path,
    stem: str,
    is_vertical: bool,
    timeout_s: int = 12,
    claim_fn: Callable[[list[str]], bool] | None = None,
    raw_cache_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Search Wikimedia with size/dimensions/duration/description pre-filter BEFORE downloading."""

    def _run_search() -> list[dict[str, Any]]:
        params = urllib.parse.urlencode({
            "action": "query",
            "list": "search",
            "srsearch": f"filemime:video/webm {query}",
            "srnamespace": 6,
            "srlimit": 5,
            "format": "json",
        })
        data = _http_json(f"https://commons.wikimedia.org/w/api.php?{params}", timeout_s=8)
        titles = [r["title"] for r in data.get("query", {}).get("search", []) if r.get("title")]
        if not titles:
            return []

        info_params = urllib.parse.urlencode({
            "action": "query",
            "titles": "|".join(titles),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|dimensions|extmetadata",
            "format": "json",
        })
        info_data = _http_json(f"https://commons.wikimedia.org/w/api.php?{info_params}", timeout_s=8)
        hits: list[dict[str, Any]] = []
        for page in (info_data.get("query", {}).get("pages") or {}).values():
            title = str(page.get("title") or "").replace("File:", "")
            info = (page.get("imageinfo") or [{}])[0]
            url = str(info.get("url") or "")
            size = int(info.get("size") or 0)
            dur = float(info.get("duration") or 0)
            w = int(info.get("width") or 0)
            h = int(info.get("height") or 0)
            if not url or size > MAX_WIKIMEDIA_BYTES or dur > 60:
                continue
            if w < MIN_CLIP_DIMENSION or h < MIN_CLIP_DIMENSION:
                continue
            desc = ((info.get("extmetadata") or {}).get("ImageDescription") or {}).get("value", "")
            score = _score_candidate(query, title, desc)
            if score < 4:
                continue
            lic = ((info.get("extmetadata") or {}).get("LicenseShortName") or {}).get("value") or "Wikimedia Commons"
            page_url = _safe_public_url(info.get("descriptionurl")) or _safe_public_url(url) or url
            hits.append({
                "id": f"wm:{title}",
                "title": title,
                "url": page_url,
                "download_url": url,
                "licence": lic,
                "width": w,
                "height": h,
                "score": score,
            })
        hits.sort(key=lambda x: x["score"], reverse=True)
        return hits

    candidates = _cached_search("wikimedia", query, is_vertical, _run_search)
    if not candidates:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    for cand in candidates:
        dl_url = str(cand.get("download_url") or "")
        page_url = str(cand.get("url") or dl_url)
        if not _claim_candidate(claim_fn, [cand["id"], page_url, dl_url]):
            continue

        ext = Path(urllib.parse.urlsplit(dl_url).path).suffix.lower()
        if ext not in {".webm", ".mp4", ".ogv"}:
            ext = ".webm"
        raw_path = out_dir / f".raw_{stem}{ext}"
        final_mp4 = out_dir / f"{stem}.mp4"

        try:
            src_raw = _fetch_raw_to_path(
                cand["id"],
                ext,
                raw_path,
                raw_cache_dir,
                lambda dest: _safe_download(dl_url, dest, max_bytes=MAX_WIKIMEDIA_BYTES, timeout_s=timeout_s),
            )
            out_w, out_h, out_dur = _transcode_and_validate(src_raw, final_mp4, is_vertical)
        except Exception:
            final_mp4.unlink(missing_ok=True)
            raise
        finally:
            raw_path.unlink(missing_ok=True)
            for p in out_dir.glob(f".raw_{stem}*"):
                p.unlink(missing_ok=True)

        return {
            "id": cand["id"],
            "file": str(final_mp4),
            "source": "wikimedia",
            "title": cand["title"],
            "url": page_url,
            "licence": cand["licence"],
            "width": out_w,
            "height": out_h,
            "duration": out_dur,
            "score": cand["score"],
        }
    return None


def _search_and_fetch_nasa(
    query: str,
    out_dir: Path,
    stem: str,
    is_vertical: bool,
    timeout_s: int = 16,
    claim_fn: Callable[[list[str]], bool] | None = None,
    raw_cache_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Search NASA Images & Video Library (zero-key public domain)."""

    def _run_search() -> list[dict[str, Any]]:
        params = urllib.parse.urlencode({
            "q": query,
            "media_type": "video",
            "page_size": 6,
        })
        data = _http_json(f"https://images-api.nasa.gov/search?{params}", timeout_s=8)
        hits: list[dict[str, Any]] = []
        for item in data.get("collection", {}).get("items", []):
            meta = (item.get("data") or [{}])[0]
            nasa_id = str(meta.get("nasa_id") or "").strip()
            if not nasa_id or not _SAFE_ID_RE.fullmatch(nasa_id):
                continue
            title = str(meta.get("title") or nasa_id)
            desc = str(meta.get("description") or "")
            score = _score_candidate(query, title, desc)
            if score < 3:
                continue
            hits.append({
                "id": f"nasa:{nasa_id}",
                "nasa_id": nasa_id,
                "title": title,
                "url": f"https://images.nasa.gov/details/{nasa_id}",
                "asset_manifest": f"https://images-api.nasa.gov/asset/{urllib.parse.quote(nasa_id)}",
                "licence": "NASA Public Domain (attribution appreciated, no endorsement)",
                "score": score,
            })
        hits.sort(key=lambda x: x["score"], reverse=True)
        return hits

    candidates = _cached_search("nasa", query, is_vertical, _run_search)
    if not candidates:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    for cand in candidates:
        if not _claim_candidate(claim_fn, [cand["id"], cand["url"]]):
            continue
        manifest = _http_json(cand["asset_manifest"], timeout_s=8)
        items = manifest.get("collection", {}).get("items", [])
        hrefs = [i["href"] for i in items if isinstance(i, dict) and isinstance(i.get("href"), str)]

        chosen_url = ""
        for pref in ("~medium.mp4", "~orig.mp4", ".mp4"):
            for href in hrefs:
                if href.lower().endswith(pref):
                    parsed_h = urllib.parse.urlsplit(href)
                    if parsed_h.scheme == "http" and parsed_h.hostname == "images-assets.nasa.gov":
                        chosen_url = urllib.parse.urlunsplit(("https", parsed_h.netloc, parsed_h.path, parsed_h.query, ""))
                    elif parsed_h.scheme == "https":
                        chosen_url = href
                    if chosen_url:
                        break
            if chosen_url:
                break
        if not chosen_url:
            continue

        raw_mp4 = out_dir / f".raw_{stem}.mp4"
        final_mp4 = out_dir / f"{stem}.mp4"
        try:
            src_raw = _fetch_raw_to_path(
                cand["id"],
                ".mp4",
                raw_mp4,
                raw_cache_dir,
                lambda dest: _safe_download(chosen_url, dest, max_bytes=MAX_VIDEO_BYTES, timeout_s=timeout_s),
            )
            out_w, out_h, out_dur = _transcode_and_validate(src_raw, final_mp4, is_vertical)
        except Exception:
            final_mp4.unlink(missing_ok=True)
            raise
        finally:
            raw_mp4.unlink(missing_ok=True)
            for p in out_dir.glob(f".raw_{stem}*"):
                p.unlink(missing_ok=True)

        return {
            "id": cand["id"],
            "file": str(final_mp4),
            "source": "nasa",
            "title": cand["title"],
            "url": cand["url"],
            "licence": cand["licence"],
            "width": out_w,
            "height": out_h,
            "duration": out_dur,
            "score": cand["score"],
        }
    return None


def _search_and_fetch_archive(
    query: str,
    out_dir: Path,
    stem: str,
    is_vertical: bool,
    timeout_s: int = 16,
    claim_fn: Callable[[list[str]], bool] | None = None,
    raw_cache_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Search Internet Archive movies collection (zero-key)."""

    def _run_search() -> list[dict[str, Any]]:
        params = urllib.parse.urlencode({
            "q": f"mediatype:movies AND ({query})",
            "fl[]": "identifier,title,description,licenseurl,creator",
            "rows": 6,
            "output": "json",
        })
        data = _http_json(f"https://archive.org/advancedsearch.php?{params}", timeout_s=8)
        hits: list[dict[str, Any]] = []
        for doc in data.get("response", {}).get("docs", []):
            ident = str(doc.get("identifier") or "").strip()
            if not ident or not _SAFE_ID_RE.fullmatch(ident):
                continue
            title = str(doc.get("title") or ident)
            desc = str(doc.get("description") or "")
            score = _score_candidate(query, title, desc)
            if score < 3:
                continue
            hits.append({
                "id": f"ia:{ident}",
                "ident": ident,
                "title": title,
                "url": f"https://archive.org/details/{ident}",
                "licence": str(doc.get("licenseurl") or "Internet Archive (check item license)"),
                "score": score,
            })
        hits.sort(key=lambda x: x["score"], reverse=True)
        return hits

    candidates = _cached_search("archive", query, is_vertical, _run_search)
    if not candidates:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    for cand in candidates:
        ident = cand["ident"]
        if not _SAFE_ID_RE.fullmatch(ident):
            continue
        if not _claim_candidate(claim_fn, [cand["id"], cand["url"]]):
            continue

        meta = _http_json(f"https://archive.org/metadata/{urllib.parse.quote(ident)}", timeout_s=8)
        files = meta.get("files") if isinstance(meta, dict) else None
        if not isinstance(files, list):
            continue

        chosen_file: dict[str, Any] | None = None
        for f in files:
            if not isinstance(f, dict):
                continue
            fname = str(f.get("name") or "")
            if not fname.lower().endswith(".mp4") or ".." in fname or "\\" in fname or fname.startswith("/"):
                continue
            try:
                fsize = int(f.get("size") or 0)
            except (TypeError, ValueError):
                continue
            if fsize <= 0 or fsize > MAX_VIDEO_BYTES:
                continue
            try:
                fw = int(f.get("width") or 0)
                fh = int(f.get("height") or 0)
            except (TypeError, ValueError):
                fw, fh = 0, 0
            if fw > 0 and fh > 0 and (fw < MIN_CLIP_DIMENSION or fh < MIN_CLIP_DIMENSION):
                continue
            try:
                flen = float(f.get("length") or 0.0)
            except (TypeError, ValueError):
                flen = 0.0
            if flen > 600:
                continue
            chosen_file = f
            break

        if chosen_file is None:
            continue

        dl_url = f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(str(chosen_file['name']))}"
        try:
            flen = float(chosen_file.get("length") or 0.0)
        except (TypeError, ValueError):
            flen = 0.0
        sec_start = max(0, int(flen * 0.25)) if flen > 16 else 0

        raw_mp4 = out_dir / f".raw_{stem}.mp4"
        final_mp4 = out_dir / f"{stem}.mp4"
        try:
            src_raw = _fetch_raw_to_path(
                f"{cand['id']}:{chosen_file['name']}",
                ".mp4",
                raw_mp4,
                raw_cache_dir,
                lambda dest: _safe_download(dl_url, dest, max_bytes=MAX_VIDEO_BYTES, timeout_s=timeout_s),
            )
            out_w, out_h, out_dur = _transcode_and_validate(src_raw, final_mp4, is_vertical, sec_start=float(sec_start))
        except Exception:
            final_mp4.unlink(missing_ok=True)
            raise
        finally:
            raw_mp4.unlink(missing_ok=True)
            for p in out_dir.glob(f".raw_{stem}*"):
                p.unlink(missing_ok=True)

        return {
            "id": cand["id"],
            "file": str(final_mp4),
            "source": "archive",
            "title": cand["title"],
            "url": cand["url"],
            "licence": cand["licence"],
            "width": out_w,
            "height": out_h,
            "duration": out_dur,
            "score": cand["score"],
        }
    return None


def _search_and_fetch_pexels(
    query: str,
    out_dir: Path,
    stem: str,
    is_vertical: bool,
    timeout_s: int = 16,
    claim_fn: Callable[[list[str]], bool] | None = None,
    raw_cache_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Optional Pexels stock video search when PEXELS_API_KEY is configured."""
    api_key = os.environ.get("PEXELS_API_KEY", "").strip()
    if not api_key:
        return None

    def _run_search() -> list[dict[str, Any]]:
        params = urllib.parse.urlencode({
            "query": query,
            "per_page": 10,
            "orientation": "portrait" if is_vertical else "landscape",
        })
        data = _http_json(
            f"https://api.pexels.com/v1/videos/search?{params}",
            timeout_s=8,
            headers={"Authorization": api_key},
            secrets=(api_key,),
        )
        hits: list[dict[str, Any]] = []
        for v in data.get("videos") or []:
            if not isinstance(v, dict):
                continue
            vid = v.get("id")
            dur = float(v.get("duration") or 0)
            if dur and (dur < 2 or dur > 180):
                continue
            renditions: list[tuple[int, int, int, str]] = []
            for vf in v.get("video_files") or []:
                if not isinstance(vf, dict):
                    continue
                try:
                    vw = int(vf.get("width") or 0)
                    vh = int(vf.get("height") or 0)
                except (TypeError, ValueError):
                    continue
                link = str(vf.get("link") or "")
                if not link or vw < MIN_STOCK_API_WIDTH or vh < MIN_CLIP_DIMENSION:
                    continue
                orient_ok = (vh > vw) if is_vertical else (vw > vh)
                if not orient_ok:
                    continue
                renditions.append((vw * vh, vw, vh, link))
            if not renditions:
                continue
            _, vw, vh, link = min(renditions, key=lambda x: x[0])
            page_url = _safe_public_url(v.get("url")) or f"https://www.pexels.com/video/{vid}/"
            creator = ((v.get("user") or {}).get("name") or "").strip() if isinstance(v.get("user"), dict) else ""
            lic = f"Pexels License (by {creator})" if creator else "Pexels License"
            hits.append({
                "id": f"pexels:{vid}",
                "title": f"Pexels #{vid} ({query})",
                "url": page_url,
                "download_url": link,
                "licence": lic,
                "width": vw,
                "height": vh,
                "score": 5,
            })
        return hits

    try:
        candidates = _cached_search("pexels", query, is_vertical, _run_search)
    except Exception as exc:
        raise RuntimeError(_redact_secret(str(exc), api_key)) from None

    if not candidates:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    for cand in candidates:
        dl_url = str(cand.get("download_url") or "")
        if not dl_url:
            continue
        if not _claim_candidate(claim_fn, [cand["id"], cand["url"], dl_url]):
            continue
        raw_mp4 = out_dir / f".raw_{stem}.mp4"
        final_mp4 = out_dir / f"{stem}.mp4"
        try:
            src_raw = _fetch_raw_to_path(
                cand["id"],
                ".mp4",
                raw_mp4,
                raw_cache_dir,
                lambda dest: _safe_download(dl_url, dest, max_bytes=MAX_VIDEO_BYTES, timeout_s=timeout_s, secrets=(api_key,)),
            )
            out_w, out_h, out_dur = _transcode_and_validate(src_raw, final_mp4, is_vertical)
        except Exception as exc:
            final_mp4.unlink(missing_ok=True)
            raise RuntimeError(_redact_secret(str(exc), api_key)) from None
        finally:
            raw_mp4.unlink(missing_ok=True)
            for p in out_dir.glob(f".raw_{stem}*"):
                p.unlink(missing_ok=True)

        return {
            "id": cand["id"],
            "file": str(final_mp4),
            "source": "pexels",
            "title": cand["title"],
            "url": cand["url"],
            "licence": cand["licence"],
            "width": out_w,
            "height": out_h,
            "duration": out_dur,
            "score": cand["score"],
        }
    return None


def _search_and_fetch_pixabay(
    query: str,
    out_dir: Path,
    stem: str,
    is_vertical: bool,
    timeout_s: int = 16,
    claim_fn: Callable[[list[str]], bool] | None = None,
    raw_cache_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Optional Pixabay stock video search when PIXABAY_API_KEY is configured."""
    api_key = os.environ.get("PIXABAY_API_KEY", "").strip()
    if not api_key:
        return None

    def _run_search() -> list[dict[str, Any]]:
        params = urllib.parse.urlencode({
            "q": query,
            "video_type": "all",
            "per_page": 20,
            "key": api_key,
        })
        data = _http_json(
            f"https://pixabay.com/api/videos/?{params}",
            timeout_s=8,
            secrets=(api_key,),
        )
        hits: list[dict[str, Any]] = []
        for v in data.get("hits") or []:
            if not isinstance(v, dict):
                continue
            vid = v.get("id")
            dur = float(v.get("duration") or 0)
            if dur and (dur < 2 or dur > 180):
                continue
            videos = v.get("videos")
            if not isinstance(videos, dict):
                continue
            renditions: list[tuple[int, int, int, str]] = []
            for rdata in videos.values():
                if not isinstance(rdata, dict):
                    continue
                try:
                    vw = int(rdata.get("width") or 0)
                    vh = int(rdata.get("height") or 0)
                except (TypeError, ValueError):
                    continue
                vurl = str(rdata.get("url") or "")
                if not vurl or vw < MIN_STOCK_API_WIDTH or vh < MIN_CLIP_DIMENSION:
                    continue
                orient_ok = (vh > vw) if is_vertical else (vw > vh)
                if not orient_ok:
                    continue
                renditions.append((vw * vh, vw, vh, vurl))
            if not renditions:
                continue
            _, vw, vh, vurl = min(renditions, key=lambda x: x[0])
            page_url = _safe_public_url(v.get("pageURL")) or f"https://pixabay.com/videos/id-{vid}/"
            user = str(v.get("user") or "").strip()
            lic = f"Pixabay License (by {user})" if user else "Pixabay License"
            hits.append({
                "id": f"pixabay:{vid}",
                "title": f"Pixabay #{vid} ({query})",
                "url": page_url,
                "download_url": vurl,
                "licence": lic,
                "width": vw,
                "height": vh,
                "score": 5,
            })
        return hits

    try:
        candidates = _cached_search("pixabay", query, is_vertical, _run_search)
    except Exception as exc:
        raise RuntimeError(_redact_secret(str(exc), api_key)) from None

    if not candidates:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    for cand in candidates:
        dl_url = str(cand.get("download_url") or "")
        if not dl_url:
            continue
        if not _claim_candidate(claim_fn, [cand["id"], cand["url"]]):
            continue
        raw_mp4 = out_dir / f".raw_{stem}.mp4"
        final_mp4 = out_dir / f"{stem}.mp4"
        try:
            src_raw = _fetch_raw_to_path(
                cand["id"],
                ".mp4",
                raw_mp4,
                raw_cache_dir,
                lambda dest: _safe_download(dl_url, dest, max_bytes=MAX_VIDEO_BYTES, timeout_s=timeout_s, secrets=(api_key,)),
            )
            out_w, out_h, out_dur = _transcode_and_validate(src_raw, final_mp4, is_vertical)
        except Exception as exc:
            final_mp4.unlink(missing_ok=True)
            raise RuntimeError(_redact_secret(str(exc), api_key)) from None
        finally:
            raw_mp4.unlink(missing_ok=True)
            for p in out_dir.glob(f".raw_{stem}*"):
                p.unlink(missing_ok=True)

        # Never persist temporary Pixabay CDN URLs in manifests/attribution; keep pageURL only.
        return {
            "id": cand["id"],
            "file": str(final_mp4),
            "source": "pixabay",
            "title": cand["title"],
            "url": cand["url"],
            "licence": cand["licence"],
            "width": out_w,
            "height": out_h,
            "duration": out_dur,
            "score": cand["score"],
        }
    return None


def _get_imgflip_memes(timeout_s: int = 6) -> list[dict[str, Any]]:
    """Fetch and cache the Imgflip meme catalog safely across worker threads."""
    global _IMGFLIP_CACHE
    with _IMGFLIP_LOCK:
        now = time.monotonic()
        if _IMGFLIP_CACHE is not None and (now - _IMGFLIP_CACHE[0]) < _IMGFLIP_TTL_S:
            return _IMGFLIP_CACHE[1]
        data = _http_json("https://api.imgflip.com/get_memes", timeout_s=timeout_s)
        memes = list((data.get("data") or {}).get("memes") or [])
        if memes:
            _IMGFLIP_CACHE = (time.monotonic(), memes)
        return memes


def _search_and_fetch_imgflip(
    query: str,
    out_dir: Path,
    stem: str,
    claim_fn: Callable[[list[str]], bool] | None = None,
    raw_cache_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Fast meme image lookup on Imgflip with extension, SSRF, Pillow decode, and dimension gates."""
    if Image is None:
        raise RuntimeError("Pillow is required to verify Imgflip images")

    memes = _get_imgflip_memes(timeout_s=6)
    scored: list[tuple[int, dict[str, Any]]] = []
    for m in memes:
        score = _score_candidate(query, str(m.get("name") or ""))
        if score >= 3:
            scored.append((score, m))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    for score, m in scored:
        img_url = str(m.get("url") or "")
        ext = Path(urllib.parse.urlsplit(img_url).path).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTS:
            continue
        mid = f"imgflip:{m.get('id', img_url)}"
        if not _claim_candidate(claim_fn, [mid, img_url]):
            continue

        dest = out_dir / f"{stem}{ext}"
        staged = out_dir / f".raw_{stem}{ext}"
        try:
            src_img = _fetch_raw_to_path(
                mid,
                ext,
                staged,
                raw_cache_dir,
                lambda d: _safe_download(img_url, d, max_bytes=MAX_IMGFLIP_BYTES, timeout_s=8),
            )
            with Image.open(src_img) as im:
                im.verify()
            with Image.open(src_img) as im2:
                im2.load()
                w, h = im2.size
                fmt = (im2.format or "").upper()
            if fmt not in {"JPEG", "PNG", "WEBP"} or w < MIN_IMGFLIP_DIMENSION or h < MIN_IMGFLIP_DIMENSION:
                continue
            if src_img != dest:
                tmp_dest = out_dir / f".tmp_{stem}{ext}"
                shutil.copyfile(src_img, tmp_dest)
                os.replace(tmp_dest, dest)
            return {
                "id": mid,
                "file": str(dest),
                "source": "imgflip",
                "title": str(m.get("name") or stem),
                "url": img_url,
                "licence": "Meme template via Imgflip (check fair use)",
                "width": w,
                "height": h,
                "score": score,
            }
        except Exception:
            dest.unlink(missing_ok=True)
            continue
        finally:
            staged.unlink(missing_ok=True)
            for p in out_dir.glob(f".raw_{stem}*"):
                p.unlink(missing_ok=True)
    return None


# ----------------------------------------------------------------------
# Source Usage Rotation & Contact Sheet Generation
# ----------------------------------------------------------------------
def _resolve_usage_path(
    broll_dir: Path,
    channel_broll_dir: Path | None,
    source_usage_path: Path | None,
) -> Path | None:
    if source_usage_path is not None:
        return source_usage_path
    if channel_broll_dir is not None:
        return channel_broll_dir / "source_usage.json"
    if broll_dir.parent.parent.name == "runs":
        return broll_dir.parent.parent.parent / "source_usage.json"
    return None


def _ordered_broll_providers(usage_path: Path | None) -> list[str]:
    active: list[str] = []
    if os.environ.get("PEXELS_API_KEY", "").strip():
        active.append("pexels")
    if os.environ.get("PIXABAY_API_KEY", "").strip():
        active.append("pixabay")
    active.extend(["youtube_cc", "wikimedia", "nasa", "archive"])

    counts: dict[str, int] = {}
    if usage_path is not None:
        data = _load_json_safe(usage_path)
        if isinstance(data, dict) and isinstance(data.get("counts"), dict):
            counts = {str(k): int(v or 0) for k, v in data["counts"].items()}

    return [p for _, p in sorted(enumerate(active), key=lambda pair: (counts.get(pair[1], 0), pair[0]))]


def _update_source_usage(usage_path: Path | None, used_sources: list[str]) -> None:
    if usage_path is None or not used_sources:
        return
    with _USAGE_LOCK:
        existing = _load_json_safe(usage_path)
        counts: dict[str, int] = {}
        if isinstance(existing, dict) and isinstance(existing.get("counts"), dict):
            counts = {str(k): int(v or 0) for k, v in existing["counts"].items()}
        for src in used_sources:
            counts[src] = counts.get(src, 0) + 1
        try:
            _atomic_write_json(usage_path, {"counts": counts})
        except OSError:
            pass


def _load_sheet_font(size: int = 16):
    if ImageFont is None:
        return None
    for p in (
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _generate_broll_sheet(
    resolved_entries: list[dict[str, Any]],
    out_path: Path,
    is_vertical: bool = True,
) -> Path | None:
    """Create a Pillow/FFmpeg broll_sheet.jpg contact sheet for all resolved B-roll/meme beats."""
    if Image is None or not resolved_entries:
        return None

    tile_w, tile_h = (270, 480) if is_vertical else (480, 270)
    font = _load_sheet_font(15)
    tiles: list[Any] = []

    with tempfile.TemporaryDirectory(prefix="broll-sheet-") as tmp_dir:
        tmp = Path(tmp_dir)
        for entry in resolved_entries:
            asset = Path(str(entry.get("asset_path") or ""))
            if not asset.is_file():
                continue
            bid = int(entry.get("beat_id") or 0)
            source = str(entry.get("asset_source") or "broll")
            label = f"B{bid:02d} · {source}"
            tile: Any = None

            if asset.suffix.lower() in ALLOWED_IMAGE_EXTS:
                try:
                    with Image.open(asset) as im:
                        tile = ImageOps.fit(im.convert("RGB"), (tile_w, tile_h))
                except Exception:
                    tile = None
            else:
                frame_p = tmp / f"b_{bid:02d}.jpg"
                mid_s = max(0.0, float(entry.get("duration") or 2.0) * 0.5)
                for ss in (mid_s, 0.0):
                    try:
                        res = subprocess.run(
                            [
                                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                                "-protocol_whitelist", "file,pipe", "-y",
                                "-ss", f"{ss:.2f}", "-i", str(asset),
                                "-frames:v", "1", "-vf", f"scale={tile_w}:{tile_h}:force_original_aspect_ratio=increase,crop={tile_w}:{tile_h}",
                                str(frame_p),
                            ],
                            capture_output=True,
                            timeout=8,
                            check=False,
                        )
                        if res.returncode == 0 and frame_p.is_file() and frame_p.stat().st_size > 0:
                            with Image.open(frame_p) as im:
                                tile = ImageOps.fit(im.convert("RGB"), (tile_w, tile_h))
                            break
                    except Exception:
                        continue

            if tile is None:
                tile = Image.new("RGB", (tile_w, tile_h), (28, 32, 42))
                d = ImageDraw.Draw(tile)
                d.text((14, tile_h // 2 - 10), asset.name[:28], fill=(180, 190, 210), font=font)

            rgba = tile.convert("RGBA")
            overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            bbox = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.rounded_rectangle((8, 8, 22 + tw, 18 + th), radius=6, fill=(14, 17, 24, 215))
            draw.text((15 - bbox[0], 13 - bbox[1]), label, font=font, fill=(255, 232, 96, 255))
            tiles.append(Image.alpha_composite(rgba, overlay).convert("RGB"))

    if not tiles:
        return None

    cols = min(4, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    pad = 8
    sheet = Image.new("RGB", (cols * tile_w + (cols + 1) * pad, rows * tile_h + (rows + 1) * pad), (18, 18, 22))
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        sheet.paste(tile, (pad + c * (tile_w + pad), pad + r * (tile_h + pad)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_jpg = out_path.with_name(f".{out_path.stem}-{os.getpid()}.tmp.jpg")
    try:
        sheet.save(tmp_jpg, format="JPEG", quality=88)
        os.replace(tmp_jpg, out_path)
    finally:
        tmp_jpg.unlink(missing_ok=True)
    return out_path


def _local_attribution_fields(item: dict[str, Any]) -> tuple[str, str, str]:
    path: Path = item["path"]
    attr = item.get("attribution") if isinstance(item.get("attribution"), dict) else {}
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    title = str(attr.get("title") or meta.get("title") or path.stem.replace("_", " ").title())
    url = str(attr.get("url") or meta.get("url") or f"local://{path.name}")
    licence = str(
        attr.get("licence")
        or attr.get("license")
        or meta.get("licence")
        or meta.get("license")
        or (f"Local {item.get('scope', 'global')} curated B-roll")
    )
    return title, url, licence


def build_context_query(query: str, video_context: dict[str, Any] | None) -> str:
    """Anchor short/generic queries to the video's title/topic/keywords so B-roll stays on-context."""
    clean_q = " ".join(str(query or "").split()).strip()
    if not video_context or not isinstance(video_context, dict):
        return clean_q
    ctx_parts = [
        str(video_context.get("title") or ""),
        str(video_context.get("topic") or ""),
        str(video_context.get("niche") or ""),
    ]
    kws = video_context.get("keywords")
    if isinstance(kws, list):
        ctx_parts.extend(str(k) for k in kws)
    ctx_text = " ".join(ctx_parts)
    q_words = [w for w in re.findall(r"[a-z0-9]+", clean_q.lower()) if len(w) >= 2 and w not in STOPWORDS]
    if len(q_words) >= 3:
        return clean_q
    q_set = set(q_words)
    ctx_candidates: list[str] = []
    for w in re.findall(r"[a-z0-9]+", ctx_text.lower()):
        if len(w) >= 3 and w not in STOPWORDS and w not in q_set and w not in ctx_candidates:
            ctx_candidates.append(w)
        if len(ctx_candidates) >= 2:
            break
    if not ctx_candidates:
        return clean_q
    return f"{clean_q} {' '.join(ctx_candidates)}".strip()


def _score_candidate_with_context(
    query: str,
    title: str,
    extra: str = "",
    video_context: dict[str, Any] | None = None,
    context_strictness: float = 0.7,
) -> int:
    base = _score_candidate(query, title, extra)
    if base < 0 or not video_context:
        return base
    ctx_text = " ".join(
        str(video_context.get(k) or "") for k in ("title", "topic", "niche")
    )
    if isinstance(video_context.get("keywords"), list):
        ctx_text += " " + " ".join(str(k) for k in video_context["keywords"])
    ctx_toks = _tokens(ctx_text)
    cand_toks = _tokens(f"{title} {extra}")
    ctx_overlap = len(ctx_toks & cand_toks)
    if ctx_overlap > 0:
        return base + min(3, ctx_overlap)
    if context_strictness >= 0.75 and base < 3:
        return max(-1, base - 2)
    return base


def _search_local_memes_and_gifs(
    query: str,
    used_counts: dict[str, int],
    video_context: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Scan local meme/gif directories for matching .gif/.png/.jpg/.webp/.mp4 assets."""
    candidates: list[tuple[int, int, Path]] = []
    search_dirs = [*LOCAL_MEME_DIRS, LOCAL_BROLL_DIR]
    for d in search_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.name.startswith("._"):
                continue
            ext = p.suffix.lower()
            is_meme_dir = d in LOCAL_MEME_DIRS
            if ext not in ALLOWED_GIF_EXTS and not (is_meme_dir and ext in (ALLOWED_IMAGE_EXTS | LOCAL_VIDEO_EXTS)):
                continue
            score = _score_candidate_with_context(query, p.stem.replace("_", " ").replace("-", " "), video_context=video_context, context_strictness=0.4)
            if score >= 1 or (is_meme_dir and ext in ALLOWED_GIF_EXTS):
                uses = used_counts.get(str(p), 0)
                candidates.append((score - uses * 2, 1 if ext in ALLOWED_GIF_EXTS else 0, p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1], x[2].name), reverse=True)
    best_score, _, best_path = candidates[0]
    if best_score < 1:
        return None
    return {
        "id": f"local_meme:{best_path.name}",
        "file": str(best_path),
        "source": "local_meme_gif",
        "title": best_path.stem.replace("_", " "),
        "url": f"local://{best_path.name}",
        "licence": "Local meme/GIF asset",
        "width": 0,
        "height": 0,
        "score": best_score,
    }


# ----------------------------------------------------------------------
# Parallel Orchestrator
# ----------------------------------------------------------------------
def resolve_broll_beats_parallel(
    beats: list[dict[str, Any]],
    broll_dir: Path,
    sources_md: Path | None = None,
    is_vertical: bool = True,
    max_workers: int = 16,
    allow_web: bool = True,
    channel_broll_dir: Path | None = None,
    raw_cache_dir: Path | None = None,
    media_sources_md: Path | None = None,
    source_usage_path: Path | None = None,
    video_context: dict[str, Any] | None = None,
    b_rules: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Resolve all broll/meme/overlay beats concurrently with context anchoring and tier priority."""
    broll_dir.mkdir(parents=True, exist_ok=True)
    rules_cfg = normalize_b_rules(b_rules) if b_rules is not None else None
    ctx_strict = float(rules_cfg["context_strictness"]) if rules_cfg else 0.70
    target_sources_md = (
        media_sources_md
        if media_sources_md is not None
        else (sources_md if sources_md is not None else broll_dir.parent / "MEDIA_SOURCES.md")
    )
    usage_path = _resolve_usage_path(broll_dir, channel_broll_dir, source_usage_path)
    provider_order = _ordered_broll_providers(usage_path)
    env_secrets = tuple(
        v
        for v in (os.environ.get("PEXELS_API_KEY", "").strip(), os.environ.get("PIXABAY_API_KEY", "").strip())
        if v
    )

    used_counts: dict[str, int] = {}
    web_targets: list[dict[str, Any]] = []
    beat_meta: dict[int, dict[str, Any]] = {}
    resolved_sheet_entries: list[dict[str, Any]] = []
    source_lines: list[str] = []

    def _is_overlay_target(b: dict[str, Any]) -> bool:
        return bool(b.get("overlay_query")) or (
            b.get("visual_mode") in ("broll", "meme") and b.get("display_mode") == "overlay"
        )

    def _assign_beat_asset(b: dict[str, Any], path_str: str, source_str: str) -> None:
        if _is_overlay_target(b):
            b["overlay_asset_path"] = path_str
            b["overlay_asset_source"] = source_str
        else:
            b["asset_path"] = path_str
            b["asset_source"] = source_str

    for beat in beats:
        mode = beat.get("visual_mode")
        has_overlay_req = _is_overlay_target(beat)
        if mode not in ("broll", "meme") and not has_overlay_req:
            continue
        bid = int(beat["beat_id"])
        existing_path = beat.get("overlay_asset_path") if has_overlay_req else beat.get("asset_path")
        if existing_path and Path(str(existing_path)).is_file():
            ep = Path(str(existing_path))
            probe = _probe_media(ep) if ep.suffix.lower() in LOCAL_VIDEO_EXTS else {"width": 0, "height": 0, "duration": 0.0}
            beat_meta[bid] = {
                "status": "resolved",
                "url": f"local://{ep.name}",
                "licence": "Existing beat asset",
                "width": int(probe.get("width") or 0),
                "height": int(probe.get("height") or 0),
                "error": "",
                "errors": [],
            }
            resolved_sheet_entries.append({
                "beat_id": bid,
                "asset_path": str(ep),
                "asset_source": (beat.get("overlay_asset_source") if has_overlay_req else beat.get("asset_source")) or "existing",
                "duration": float(probe.get("duration") or 2.0),
            })
            continue

        raw_query = str(
            beat.get("overlay_query") or beat.get("broll_query") or beat.get("spoken_line") or ""
        ).strip()
        tier = str(beat.get("broll_tier") or "").strip().lower()

        # Tier: meme_gif -> try local meme/gif first, then web imgflip
        if tier == "meme_gif" or (not tier and mode == "meme"):
            local_meme = _search_local_memes_and_gifs(raw_query, used_counts, video_context=video_context)
            if local_meme is not None:
                _assign_beat_asset(beat, local_meme["file"], local_meme["source"])
                used_counts[local_meme["file"]] = used_counts.get(local_meme["file"], 0) + 1
                beat_meta[bid] = {
                    "status": "resolved",
                    "url": local_meme["url"],
                    "licence": local_meme["licence"],
                    "width": 0,
                    "height": 0,
                    "error": "",
                    "errors": [],
                }
                resolved_sheet_entries.append({
                    "beat_id": bid,
                    "asset_path": local_meme["file"],
                    "asset_source": local_meme["source"],
                    "duration": 1.5,
                })
                continue
            if allow_web:
                web_targets.append(beat)
                continue

        # Tier: preloaded (or default legacy mode) -> local HD library first
        if tier in ("preloaded", "") and (mode == "broll" or has_overlay_req):
            local_item, local_score, orient_ok = _match_local_broll_item(
                query=raw_query,
                used_counts=used_counts,
                is_vertical=is_vertical,
                channel_broll_dir=channel_broll_dir,
            )
            min_local_score = 2 if orient_ok else 4
            if local_item is not None and local_score >= min_local_score:
                local_hit: Path = local_item["path"]
                _assign_beat_asset(beat, str(local_hit), "local_broll")
                used_counts[str(local_hit)] = used_counts.get(str(local_hit), 0) + 1
                title, url, licence = _local_attribution_fields(local_item)
                beat_meta[bid] = {
                    "status": "resolved",
                    "url": url,
                    "licence": licence,
                    "width": int(local_item.get("width") or 0),
                    "height": int(local_item.get("height") or 0),
                    "error": "",
                    "errors": [],
                }
                source_lines.append(f"- `{local_hit.name}` (Beat {bid}): {title} — {url} ({licence})\n")
                resolved_sheet_entries.append({
                    "beat_id": bid,
                    "asset_path": str(local_hit),
                    "asset_source": "local_broll",
                    "duration": float(local_item.get("duration") or 2.0),
                })
                continue

        if allow_web:
            web_targets.append(beat)
        else:
            # Offline cascade: try preloaded local broll even for keyword_broll/meme_gif when allow_web=False
            local_item, local_score, orient_ok = _match_local_broll_item(
                query=raw_query,
                used_counts=used_counts,
                is_vertical=is_vertical,
                channel_broll_dir=channel_broll_dir,
            )
            min_local_score = 2 if orient_ok else 4
            if local_item is not None and local_score >= min_local_score:
                local_hit = local_item["path"]
                _assign_beat_asset(beat, str(local_hit), "local_broll")
                used_counts[str(local_hit)] = used_counts.get(str(local_hit), 0) + 1
                title, url, licence = _local_attribution_fields(local_item)
                beat_meta[bid] = {
                    "status": "resolved",
                    "url": url,
                    "licence": licence,
                    "width": int(local_item.get("width") or 0),
                    "height": int(local_item.get("height") or 0),
                    "error": "",
                    "errors": [],
                }
                source_lines.append(f"- `{local_hit.name}` (Beat {bid}): {title} — {url} ({licence})\n")
                resolved_sheet_entries.append({
                    "beat_id": bid,
                    "asset_path": str(local_hit),
                    "asset_source": "local_broll",
                    "duration": float(local_item.get("duration") or 2.0),
                })
            else:
                beat_meta[bid] = {
                    "status": "unmatched",
                    "url": "",
                    "licence": "",
                    "width": 0,
                    "height": 0,
                    "error": "",
                    "errors": [],
                }

    if web_targets:
        claim_lock = threading.Lock()
        claimed_keys: set[str] = set()

        def _claim_fn(keys: list[str]) -> bool:
            with claim_lock:
                if any(k in claimed_keys for k in keys):
                    return False
                claimed_keys.update(keys)
                return True

        provider_fns: dict[str, Callable[..., dict[str, Any] | None]] = {
            "pexels": _search_and_fetch_pexels,
            "pixabay": _search_and_fetch_pixabay,
            "youtube_cc": _search_and_fetch_youtube_cc,
            "wikimedia": _search_and_fetch_wikimedia,
            "nasa": _search_and_fetch_nasa,
            "archive": _search_and_fetch_archive,
        }

        def _fetch_one(beat: dict[str, Any]) -> tuple[int, dict[str, Any] | None, list[str]]:
            bid = int(beat["beat_id"])
            is_ov = _is_overlay_target(beat)
            stem = f"beat_{bid:02d}_ov" if is_ov else f"beat_{bid:02d}"
            raw_q = str(beat.get("overlay_query") or beat.get("broll_query") or beat.get("spoken_line") or "").strip()
            query = build_context_query(raw_q, video_context) if (video_context and ctx_strict >= 0.35) else raw_q
            mode = beat.get("visual_mode")
            tier = str(beat.get("broll_tier") or "").strip().lower()
            errors: list[str] = []
            hit: dict[str, Any] | None = None

            def _try_imgflip() -> dict[str, Any] | None:
                try:
                    return _search_and_fetch_imgflip(
                        raw_q,
                        broll_dir,
                        stem,
                        claim_fn=_claim_fn,
                        raw_cache_dir=raw_cache_dir,
                    )
                except Exception as exc:
                    errors.append(_redact_secret(f"imgflip: {type(exc).__name__}: {exc}", *env_secrets))
                    return None

            def _try_web_providers() -> dict[str, Any] | None:
                for src_name in provider_order:
                    fn = provider_fns.get(src_name)
                    if fn is None:
                        continue
                    try:
                        res = fn(
                            query,
                            broll_dir,
                            stem,
                            is_vertical=is_vertical,
                            claim_fn=_claim_fn,
                            raw_cache_dir=raw_cache_dir,
                        )
                        if res is not None:
                            return res
                    except Exception as exc:
                        errors.append(_redact_secret(f"{src_name}: {type(exc).__name__}: {exc}", *env_secrets))
                return None

            if tier == "meme_gif" or (not tier and mode == "meme"):
                hit = _try_imgflip()
                if hit is None and tier == "meme_gif":
                    hit = _try_web_providers()
                return bid, hit, errors

            hit = _try_web_providers()
            if hit is None and tier == "keyword_broll":
                # Priority cascade: keyword_broll -> meme_gif -> preloaded
                hit = _search_local_memes_and_gifs(raw_q, used_counts, video_context=video_context)
                if hit is None:
                    hit = _try_imgflip()
            return bid, hit, errors

        pool_size = max(1, min(int(max_workers), len(web_targets)))
        fetched: dict[int, tuple[dict[str, Any] | None, list[str]]] = {}
        with ThreadPoolExecutor(max_workers=pool_size) as pool:
            futs = [pool.submit(_fetch_one, b) for b in web_targets]
            for fut in as_completed(futs):
                bid, hit, errs = fut.result()
                fetched[bid] = (hit, errs)

        used_web_sources: list[str] = []
        for beat in web_targets:
            bid = int(beat["beat_id"])
            hit, errs = fetched.get(bid, (None, []))
            if errs:
                beat["broll_errors"] = errs
            err_summary = "; ".join(errs)
            if not hit:
                # Final cascade fallback to preloaded local B-roll if web/meme yielded nothing
                raw_q = str(beat.get("overlay_query") or beat.get("broll_query") or beat.get("spoken_line") or "").strip()
                local_item, local_score, orient_ok = _match_local_broll_item(
                    query=raw_q,
                    used_counts=used_counts,
                    is_vertical=is_vertical,
                    channel_broll_dir=channel_broll_dir,
                )
                if local_item is not None and local_score >= (2 if orient_ok else 4):
                    local_hit = local_item["path"]
                    hit = {
                        "file": str(local_hit),
                        "source": "local_broll",
                        "title": local_hit.stem.replace("_", " "),
                        "url": f"local://{local_hit.name}",
                        "licence": "Local curated B-roll",
                        "width": int(local_item.get("width") or 0),
                        "height": int(local_item.get("height") or 0),
                        "duration": float(local_item.get("duration") or 2.0),
                    }
                    used_counts[str(local_hit)] = used_counts.get(str(local_hit), 0) + 1

            if hit:
                _assign_beat_asset(beat, hit["file"], hit["source"])
                if hit["source"] != "local_broll":
                    used_web_sources.append(hit["source"])
                source_lines.append(
                    f"- `{Path(hit['file']).name}` (Beat {bid}): {hit['title']} — {hit['url']} ({hit['licence']})\n"
                )
                beat_meta[bid] = {
                    "status": "resolved",
                    "url": str(hit.get("url") or ""),
                    "licence": str(hit.get("licence") or ""),
                    "width": int(hit.get("width") or 0),
                    "height": int(hit.get("height") or 0),
                    "error": err_summary,
                    "errors": errs,
                }
                resolved_sheet_entries.append({
                    "beat_id": bid,
                    "asset_path": hit["file"],
                    "asset_source": hit["source"],
                    "duration": float(hit.get("duration") or 2.0),
                })
            else:
                beat_meta[bid] = {
                    "status": "error" if errs else "unmatched",
                    "url": "",
                    "licence": "",
                    "width": 0,
                    "height": 0,
                    "error": err_summary,
                    "errors": errs,
                }

        _update_source_usage(usage_path, used_web_sources)

    if source_lines:
        with _SOURCES_LOCK:
            target_sources_md.parent.mkdir(parents=True, exist_ok=True)
            if not target_sources_md.exists():
                target_sources_md.write_text("# Verified Media & Claim Sources\n\n", encoding="utf-8")
            existing = target_sources_md.read_text(encoding="utf-8")
            with target_sources_md.open("a", encoding="utf-8") as fh:
                for ln in source_lines:
                    if ln not in existing:
                        fh.write(ln)
                        existing += ln

    if resolved_sheet_entries:
        resolved_sheet_entries.sort(key=lambda e: int(e["beat_id"]))
        try:
            _generate_broll_sheet(resolved_sheet_entries, broll_dir / "broll_sheet.jpg", is_vertical=is_vertical)
        except Exception:
            pass

    manifest_rows = []
    for b in beats:
        is_ov = _is_overlay_target(b)
        if b.get("visual_mode") not in ("broll", "meme") and not is_ov:
            continue
        bid = int(b["beat_id"])
        meta = beat_meta.get(bid, {})
        manifest_rows.append({
            "beat_id": bid,
            "visual_mode": b["visual_mode"],
            "display_mode": b.get("display_mode") or ("overlay" if is_ov else "fullscreen"),
            "broll_tier": b.get("broll_tier", ""),
            "query": b.get("overlay_query") or b.get("broll_query", ""),
            "asset_path": b.get("overlay_asset_path") if is_ov else b.get("asset_path", ""),
            "asset_source": b.get("overlay_asset_source") if is_ov else b.get("asset_source", ""),
            "status": meta.get("status", "unmatched"),
            "url": meta.get("url", ""),
            "licence": meta.get("licence", ""),
            "width": meta.get("width", 0),
            "height": meta.get("height", 0),
            "error": meta.get("error", ""),
            "errors": meta.get("errors", []),
        })

    _atomic_write_json(broll_dir / "broll_manifest.json", manifest_rows)
    return beats
