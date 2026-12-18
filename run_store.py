#!/usr/bin/env python3
"""Safe path resolution, atomic file persistence, file locking, log redaction, and crash recovery."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit, urlunsplit

import filelock

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
RUN_ID_RE = re.compile(r"^\d{8}_\d{6}(?:_[a-z0-9-]+)*$")

_REDACTED = "[REDACTED]"
_TOKEN_RE = re.compile(
    r"\b(?:sk|rk|sess|ghp|github_pat)[-_][A-Za-z0-9_-]{6,}|"
    r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*"
)
_URL_RE = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s<>\"']+", re.IGNORECASE)
_AUTH_HEADER_RE = re.compile(
    r"(?i)(\bauthorization\b[\"']?\s*[:=]\s*[\"']?)(?:(bearer|basic|token)\s+)?([^\"'\s,;}\]\n\r]+)"
)
_BEARER_RE = re.compile(r"(?i)(\bbearer\s+)([A-Za-z0-9._~+/=-]{6,})")
_SECRET_KV_RE = re.compile(
    r"(?i)(\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|"
    r"x-api-key|xi-api-key|secret[_-]?key)\b[\"']?\s*[:=]\s*[\"']?)([^\"'\s,;}\]\n\r]+)"
)
_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+*-]+(?:@|%40)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}",
    re.IGNORECASE,
)
_SECRET_FIELD_KEY = re.compile(
    r"authorization|cookie|password|passwd|secret|credential|signature|"
    r"apikey|accesskey|privatekey|clientkey|devicecode|deviceauthid|usercode|"
    r"authorizationcode|(?:access|refresh|id|auth|api|bearer)token"
)
_EXACT_SECRET_FIELDS = frozenset({"key", "token", "headers", "cookies", "code", "codeverifier", "nonce"})
_RESERVED_EVENT_KEYS = frozenset({"ts", "level", "event", "run_id", "msg"})


def validate_slug(slug: str) -> str:
    """Validate that a channel slug is lowercase alphanumeric/hyphen, 1-64 chars, and traversal-free."""
    if not isinstance(slug, str) or not SLUG_RE.fullmatch(slug):
        raise ValueError(f"Invalid channel slug {slug!r}: expected 1-64 lowercase alphanumeric or '-' chars")
    return slug


def validate_run_id(run_id: str) -> str:
    """Validate that a run ID matches YYYYMMDD_HHMMSS[_slug...] with safe characters only."""
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise ValueError(f"Invalid run_id {run_id!r}: expected YYYYMMDD_HHMMSS[_suffix] format")
    return run_id


def resolve_within_directory(
    base_dir: Path,
    unsafe_target: Path | str,
    *,
    min_depth: int = 1,
    require_file: bool = False,
) -> Path:
    """Resolve `unsafe_target` via realpath and verify containment and minimum depth within `base_dir`."""
    if unsafe_target is None:
        raise ValueError("empty path is not allowed")
    target_str = os.fspath(unsafe_target)
    if not target_str or "\x00" in target_str:
        raise ValueError("empty or null path is not allowed")

    base_real = Path(os.path.realpath(base_dir))
    candidate = Path(target_str)
    if not candidate.is_absolute():
        candidate = base_real / candidate
    resolved = Path(os.path.realpath(candidate))

    try:
        common = os.path.commonpath([str(base_real), str(resolved)])
    except ValueError as exc:
        raise ValueError("path is outside the allowed directory") from exc

    if common != str(base_real):
        raise ValueError("path is outside the allowed directory")

    rel = resolved.relative_to(base_real)
    if len(rel.parts) < min_depth:
        raise ValueError(f"path depth {len(rel.parts)} is below required min_depth={min_depth}")

    if require_file and not resolved.is_file():
        raise ValueError(f"file does not exist: {resolved}")

    return resolved


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via temp file + flush + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=target.parent,
            delete=False,
        ) as tmp:
            tmp_name = tmp.name
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, target)
        tmp_name = None
    finally:
        if tmp_name is not None:
            Path(tmp_name).unlink(missing_ok=True)


def atomic_write_json(path: Path, value: Any) -> None:
    """Atomically serialize and write JSON with 2-space indentation."""
    atomic_write_text(path, json.dumps(value, indent=2))


def run_lock_path(rdir: Path) -> Path:
    """Return the metadata lock file path for a run directory."""
    return Path(rdir) / ".run.lock"


def job_lock_path(rdir: Path) -> Path:
    """Return the active pipeline job lock file path for a run directory."""
    return Path(rdir) / ".job.lock"


def log_lock_path(rdir: Path) -> Path:
    """Return the log append lock file path for a run directory."""
    return Path(rdir) / ".log.lock"


@contextmanager
def lock_path(lock_file: Path, timeout: float = 30.0) -> Iterator[None]:
    """Acquire an OS-backed filelock on `lock_file`, creating parent directories if needed."""
    lf = Path(lock_file)
    lf.parent.mkdir(parents=True, exist_ok=True)
    lock = filelock.FileLock(str(lf), timeout=timeout)
    with lock:
        yield


def run_dir_for(channels_dir: Path, slug: str, run_id: str, *, must_exist: bool = False) -> Path:
    """Validate `slug` and `run_id` and resolve `<channels_dir>/<slug>/runs/<run_id>` safely."""
    valid_slug = validate_slug(slug)
    valid_run_id = validate_run_id(run_id)
    rdir = resolve_within_directory(channels_dir, Path(valid_slug) / "runs" / valid_run_id, min_depth=3)
    if must_exist and not (rdir / "run.json").is_file():
        raise FileNotFoundError(f"Run {valid_slug}/{valid_run_id} not found")
    return rdir


def update_run_json(rdir: Path, patch: dict[str, Any]) -> dict[str, Any]:
    """Atomically merge `patch` into `<rdir>/run.json` under the per-run lock."""
    run_dir = Path(rdir)
    meta_p = run_dir / "run.json"
    with lock_path(run_lock_path(run_dir)):
        if not meta_p.is_file():
            raise FileNotFoundError(f"run.json not found in {run_dir}")
        data = json.loads(meta_p.read_text(encoding="utf-8"))
        data.update(patch)
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(meta_p, data)
        return data


def _redact_url_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    trailing = ""
    while raw and raw[-1] in ".,;:!?)}\"'":
        if raw[-1] == ")" and raw.count("(") >= raw.count(")"):
            break
        trailing = raw[-1] + trailing
        raw = raw[:-1]
    try:
        parts = urlsplit(raw)
        netloc = parts.netloc.rsplit("@", 1)[-1]
        query_pairs = parse_qsl(parts.query, keep_blank_values=True)
        query = "&".join(f"{k}={_REDACTED}" for k, _ in query_pairs)
        path = _EMAIL_RE.sub(_REDACTED, _TOKEN_RE.sub(_REDACTED, parts.path))
        sanitized = urlunsplit((parts.scheme, netloc, path, query, ""))
        return _TOKEN_RE.sub(_REDACTED, sanitized) + trailing
    except ValueError:
        return "[invalid URL]" + trailing


def redact_sensitive(text: str) -> str:
    """Strip API tokens, Authorization/Bearer secrets, URL userinfo/query values, and Path.home() prefix."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return ""

    out = _URL_RE.sub(_redact_url_match, text)
    out = _AUTH_HEADER_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2) + ' ' if m.group(2) else ''}{_REDACTED}",
        out,
    )
    out = _BEARER_RE.sub(rf"\1{_REDACTED}", out)
    out = _SECRET_KV_RE.sub(rf"\1{_REDACTED}", out)
    out = _TOKEN_RE.sub(_REDACTED, out)

    home_candidates: list[str] = []
    home = str(Path.home())
    if home and home != "/":
        home_candidates.append(home)
    home_real = os.path.realpath(home) if home else ""
    if home_real and home_real != "/" and home_real not in home_candidates:
        home_candidates.append(home_real)
    for home_prefix in sorted(home_candidates, key=len, reverse=True):
        out = re.sub(
            re.escape(home_prefix) + r"(?=/|$|[\s'\",:;)\]\}])",
            "~",
            out,
        )
    return out


def _is_secret_field_name(key: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", key.lower())
    return normalized in _EXACT_SECRET_FIELDS or bool(_SECRET_FIELD_KEY.search(normalized))


def _sanitize_value(value: Any, depth: int = 0) -> Any:
    if depth > 6:
        return "[truncated]"
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = redact_sensitive(str(k))
            if _is_secret_field_name(str(k)):
                sanitized[key_str] = _REDACTED
            else:
                sanitized[key_str] = _sanitize_value(v, depth + 1)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item, depth + 1) for item in value]
    if isinstance(value, str):
        return redact_sensitive(value)
    if isinstance(value, Path):
        return redact_sensitive(str(value))
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return redact_sensitive(str(value))


def append_run_log(
    rdir: Path,
    msg: str,
    *,
    level: str = "info",
    event: str = "log",
    extra: dict[str, Any] | None = None,
) -> None:
    """Append a sanitized line to `run.log` and a structured JSON record to `events.jsonl` under a per-run lock."""
    run_dir = Path(rdir)
    run_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    level_norm = str(level or "info").lower()
    event_name = str(event or "log")
    safe_msg = redact_sensitive(msg)

    ts_short = now.strftime("%H:%M:%S")
    if level_norm == "info":
        log_line = f"[{ts_short}] {safe_msg}\n"
    else:
        log_line = f"[{ts_short}] [{level_norm.upper()}] {safe_msg}\n"

    record: dict[str, Any] = {}
    if isinstance(extra, Mapping):
        sanitized_extra = _sanitize_value(extra)
        if isinstance(sanitized_extra, dict):
            for k, v in sanitized_extra.items():
                if k not in _RESERVED_EVENT_KEYS:
                    record[k] = v

    record["ts"] = now.isoformat()
    record["level"] = level_norm
    record["event"] = event_name
    record["run_id"] = run_dir.name
    record["msg"] = safe_msg
    event_line = json.dumps(record, ensure_ascii=False) + "\n"

    with lock_path(log_lock_path(run_dir)):
        with (run_dir / "run.log").open("a", encoding="utf-8") as fh:
            fh.write(log_line)
            fh.flush()
        with (run_dir / "events.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(event_line)
            fh.flush()


def reconcile_orphaned_runs(channels_dir: Path) -> list[dict[str, Any]]:
    """Mark unlocked `running:<stage>` runs as `error:<stage>` after an unclean server restart."""
    root = Path(channels_dir)
    if not root.is_dir():
        return []

    reconciled: list[dict[str, Any]] = []
    for meta_p in sorted(root.glob("*/runs/*/run.json")):
        try:
            initial = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(initial, dict):
            continue
        status = initial.get("status")
        if not isinstance(status, str) or not status.startswith("running:"):
            continue

        rdir = meta_p.parent
        try:
            with ExitStack() as stack:
                # Probe existing job/legacy lock files non-blockingly before taking .run.lock
                for maybe_lock in (job_lock_path(rdir), rdir / ".lock"):
                    if maybe_lock.exists():
                        stack.enter_context(lock_path(maybe_lock, timeout=0.0))
                stack.enter_context(lock_path(run_lock_path(rdir), timeout=0.0))

                data = json.loads(meta_p.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    continue
                cur_status = data.get("status")
                if not isinstance(cur_status, str) or not cur_status.startswith("running:"):
                    continue

                stage = cur_status.split(":", 1)[1].strip() or "unknown"
                new_status = f"error:{stage}"
                data["status"] = new_status
                data["active_job"] = None
                data["last_error"] = "interrupted by server restart"
                data["updated_at"] = datetime.now(timezone.utc).isoformat()
                atomic_write_json(meta_p, data)

                reconciled.append({
                    "channel_slug": rdir.parent.parent.name,
                    "run_id": data.get("run_id") or rdir.name,
                    "run_dir": str(rdir),
                    "previous_status": cur_status,
                    "status": new_status,
                })
        except (filelock.Timeout, TimeoutError):
            continue
        except Exception:
            continue

    return reconciled
