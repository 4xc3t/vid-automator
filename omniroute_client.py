#!/usr/bin/env python3
"""Ultra-low-token direct HTTP OmniRoute client with parallel worker execution."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger("omniroute_client")

TIER_ALIASES = {
    "fast": "auto/best-fast",
    "coding": "auto/best-coding",
    "coding-fast": "auto/best-coding-fast",
    "reliable": "auto/coding:reliable",
    "reasoning": "auto/best-reasoning",
    "vision": "auto/best-vision",
}

# Conservative blended ceiling ($/1M tokens) used only for budget guardrails when exact price isn't returned.
EST_USD_PER_1K_TOKENS = 0.005
TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}
RETRY_BACKOFF_S = (1.0, 2.5)

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens"})
_MAX_RETRY_TOKENS = 4096

_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.IGNORECASE | re.DOTALL)
_UNOPENED_THINK_BLOCK_RE = re.compile(r"^.*</think\s*>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*$", re.IGNORECASE | re.DOTALL)

_URL_RE = re.compile(r"https?://[^\s\"'<>()]+", re.IGNORECASE)
_URL_USERINFO_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*://)([^/?#@]+@)")
_URL_QUERY_VAL_RE = re.compile(r"([?&][^=&#]+)=([^&#]+)")
_BEARER_RE = re.compile(r"(?i)\bBearer\s*:?\s*[A-Za-z0-9._~+/=-]+")
_API_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:(?:sk|rk)-[A-Za-z0-9_-]{4,}|gh[pousr]_[A-Za-z0-9_]{4,}|github_pat_[A-Za-z0-9_]{4,})"
)
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")


def strip_thinking_tags(text: str) -> str:
    """Remove paired, unopened, and unclosed <think>...</think> reasoning blocks."""
    if text is None:
        return ""
    cleaned = text if isinstance(text, str) else str(text)
    cleaned = _THINK_BLOCK_RE.sub("", cleaned)
    cleaned = _UNOPENED_THINK_BLOCK_RE.sub("", cleaned)
    cleaned = _UNCLOSED_THINK_BLOCK_RE.sub("", cleaned)
    return cleaned.strip()


def _redact_url(match: re.Match[str]) -> str:
    url = match.group(0)
    url = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", url)
    base, hash_sep, frag = url.partition("#")
    path_part, q_sep, query_part = base.partition("?")
    if q_sep:
        redacted_query = _URL_QUERY_VAL_RE.sub(r"\1=[REDACTED]", "?" + query_part)
        base = path_part + redacted_query
    return f"{base}{hash_sep}{frag}"


def sanitize_error_text(text: str) -> str:
    """Redact API keys, GitHub PATs, JWTs, Bearer headers, and URL userinfo/query values."""
    if text is None:
        return ""
    cleaned = text if isinstance(text, str) else str(text)
    cleaned = _URL_RE.sub(_redact_url, cleaned)
    cleaned = _BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    cleaned = _API_TOKEN_RE.sub("[REDACTED]", cleaned)
    cleaned = _JWT_RE.sub("[REDACTED]", cleaned)
    return cleaned


def check_budget(budget_usd_cap: float | None, spent_tokens_so_far: int) -> None:
    """Raise RuntimeError if estimated token spend has reached budget_usd_cap."""
    if budget_usd_cap is not None and budget_usd_cap > 0:
        est_spent = (max(0, int(spent_tokens_so_far)) / 1000.0) * EST_USD_PER_1K_TOKENS
        if est_spent >= budget_usd_cap:
            raise RuntimeError(
                f"Estimated run spend (${est_spent:.3f}) reached budget_usd_cap (${budget_usd_cap:.2f})."
            )


class BudgetTracker:
    """Thread-safe USD/token budget tracker with reserve/settle semantics and usage callbacks."""

    def __init__(
        self,
        budget_usd_cap: float | None,
        spent_tokens_so_far: int = 0,
        tier_rates: dict[str, float] | None = None,
        on_usage: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.budget_usd_cap = float(budget_usd_cap) if budget_usd_cap is not None else None
        self.tier_rates: dict[str, float] = {str(k): float(v) for k, v in (tier_rates or {}).items()}
        self.on_usage = on_usage
        self._lock = threading.Lock()
        self._local = threading.local()
        self._spent_tokens = max(0, int(spent_tokens_so_far))
        self._reserved_tokens = 0
        self._spent_usd = (self._spent_tokens / 1000.0) * self._rate_for_tier(None)
        self._reserved_usd = 0.0

    def _rate_for_tier(self, tier: str | None = None) -> float:
        if tier and tier in self.tier_rates:
            return self.tier_rates[tier]
        if tier:
            resolved = TIER_ALIASES.get(tier)
            if resolved and resolved in self.tier_rates:
                return self.tier_rates[resolved]
        return self.tier_rates.get("default", EST_USD_PER_1K_TOKENS)

    @property
    def spent_tokens(self) -> int:
        with self._lock:
            return self._spent_tokens

    @property
    def reserved_tokens(self) -> int:
        with self._lock:
            return self._reserved_tokens

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent_usd

    @property
    def reserved_usd(self) -> float:
        with self._lock:
            return self._reserved_usd

    @property
    def remaining_usd(self) -> float | None:
        if self.budget_usd_cap is None or self.budget_usd_cap <= 0:
            return None
        with self._lock:
            return max(0.0, self.budget_usd_cap - self._spent_usd - self._reserved_usd)

    def _thread_stack(self) -> list[tuple[int, float, str | None]]:
        stack = getattr(self._local, "reservations", None)
        if stack is None:
            stack = []
            self._local.reservations = stack
        return stack

    def can_afford(self, estimated_tokens: int, tier: str | None = None) -> bool:
        """Return True if reserving estimated_tokens would stay within budget_usd_cap."""
        if self.budget_usd_cap is None or self.budget_usd_cap <= 0:
            return True
        est = max(0, int(estimated_tokens))
        est_usd = (est / 1000.0) * self._rate_for_tier(tier)
        with self._lock:
            committed = self._spent_usd + self._reserved_usd
            return committed < self.budget_usd_cap and (committed + est_usd) <= self.budget_usd_cap + 1e-12

    def reserve(self, estimated_tokens: int, tier: str | None = None) -> int:
        """Atomically reserve estimated_tokens against budget_usd_cap, raising RuntimeError if over cap."""
        est = max(0, int(estimated_tokens))
        est_usd = (est / 1000.0) * self._rate_for_tier(tier)
        with self._lock:
            if self.budget_usd_cap is not None and self.budget_usd_cap > 0:
                committed = self._spent_usd + self._reserved_usd
                if committed >= self.budget_usd_cap:
                    raise RuntimeError(
                        f"Estimated run spend (${committed:.3f}) reached budget_usd_cap (${self.budget_usd_cap:.2f})."
                    )
                if committed + est_usd > self.budget_usd_cap + 1e-12:
                    raise RuntimeError(
                        f"Budget reservation (${est_usd:.4f}) plus committed (${committed:.4f}) "
                        f"exceeds budget_usd_cap (${self.budget_usd_cap:.2f})."
                    )
            self._reserved_tokens += est
            self._reserved_usd += est_usd
        self._thread_stack().append((est, est_usd, tier))
        return est

    def release(self, reserved_tokens: int | None = None, tier: str | None = None) -> None:
        """Release a prior reservation without recording spend (e.g., on pre-response failure)."""
        stack = self._thread_stack()
        rate = self._rate_for_tier(tier)
        with self._lock:
            if reserved_tokens is not None:
                res_tok = max(0, int(reserved_tokens))
                if stack and stack[-1][0] == res_tok:
                    _, popped_usd, popped_tier = stack.pop()
                    res_usd = popped_usd if tier is None else (res_tok / 1000.0) * rate
                else:
                    res_usd = (res_tok / 1000.0) * rate
            elif stack:
                res_tok, res_usd, _ = stack.pop()
            else:
                res_tok, res_usd = 0, 0.0
            self._reserved_tokens = max(0, self._reserved_tokens - res_tok)
            self._reserved_usd = max(0.0, self._reserved_usd - res_usd)

    def settle(
        self,
        used_tokens: int,
        reserved_tokens: int | None = None,
        tier: str | None = None,
        name: str | None = None,
        usage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Convert a reservation into actual spent tokens and notify on_usage outside the lock."""
        used = max(0, int(used_tokens))
        stack = self._thread_stack()

        with self._lock:
            popped_tier: str | None = None
            if reserved_tokens is not None:
                res_tok = max(0, int(reserved_tokens))
                if stack and stack[-1][0] == res_tok:
                    _, popped_usd, popped_tier = stack.pop()
                    res_usd = popped_usd if tier is None else (res_tok / 1000.0) * self._rate_for_tier(tier)
                else:
                    res_usd = (res_tok / 1000.0) * self._rate_for_tier(tier)
            elif stack:
                res_tok, res_usd, popped_tier = stack.pop()
            else:
                res_tok, res_usd = 0, 0.0

            effective_tier = tier if tier is not None else popped_tier
            used_usd = (used / 1000.0) * self._rate_for_tier(effective_tier)
            self._reserved_tokens = max(0, self._reserved_tokens - res_tok)
            self._reserved_usd = max(0.0, self._reserved_usd - res_usd)
            self._spent_tokens += used
            self._spent_usd += used_usd
            event: dict[str, Any] = {
                "name": name,
                "tier": effective_tier,
                "used_tokens": used,
                "used_usd": round(used_usd, 6),
                "spent_tokens": self._spent_tokens,
                "spent_usd": round(self._spent_usd, 6),
                "reserved_tokens": self._reserved_tokens,
                "budget_usd_cap": self.budget_usd_cap,
                "usage": dict(usage) if usage else None,
            }

        if self.on_usage is not None:
            self.on_usage(event)
        return event


def _validate_base_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(url)
    scheme = (parsed.scheme or "").lower()
    hostname = (parsed.hostname or "").lower()
    if scheme not in {"http", "https"} or not hostname:
        raise ValueError(
            f"Invalid OmniRoute base_url: expected http(s) URL with hostname, got {sanitize_error_text(url)!r}."
        )
    if scheme == "http" and hostname not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Insecure http:// base_url is not allowed for non-loopback host {hostname!r}; use https://."
        )
    return url


def load_omniroute_config() -> tuple[str, str]:
    """Return (base_url, auth_token) from environment or ~/.claude/settings.json."""
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "").strip()
    token = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
    settings_path = Path.home() / ".claude/settings.json"
    if (not base_url or not token) and settings_path.is_file():
        data = json.loads(settings_path.read_text(encoding="utf-8"))
        env = data.get("env", {})
        base_url = base_url or str(env.get("ANTHROPIC_BASE_URL", "http://localhost:20128")).strip()
        token = token or str(env.get("ANTHROPIC_AUTH_TOKEN", "")).strip()
    validated_url = _validate_base_url(base_url or "http://localhost:20128")
    return validated_url, token


def health_check() -> dict[str, object]:
    """Query OmniRoute /v1/models (0 tokens) and verify tier availability."""
    base_url, token = load_omniroute_config()
    req = urllib.request.Request(
        f"{base_url}/v1/models",
        headers={"Authorization": f"Bearer {token}"} if token else {},
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.load(resp)
    models = {m.get("id", "") for m in data.get("data", [])}
    return {
        "ok": len(models) > 0,
        "base_url": base_url,
        "total_models": len(models),
        "tiers": {k: (v in models) for k, v in TIER_ALIASES.items()},
        "tts_models": sorted(m for m in models if "tts" in m.lower()),
        "whisper_models": sorted(m for m in models if "whisper" in m.lower()),
    }


def _matches_expected_type(obj: Any, expected_type: type | tuple[type, ...] | None) -> bool:
    if expected_type is None:
        return True
    if expected_type is int and isinstance(obj, bool):
        return False
    return isinstance(obj, expected_type)


def _scan_json_raw_decode(
    text: str,
    expected_type: type | tuple[type, ...] | None = None,
) -> tuple[bool, Any]:
    """Scan from each '{' or '[' using JSONDecoder.raw_decode to parse the first matching JSON value."""
    decoder = json.JSONDecoder()
    idx = 0
    length = len(text)
    while idx < length:
        if text[idx] in ("{", "["):
            try:
                obj, end_idx = decoder.raw_decode(text, idx)
                if _matches_expected_type(obj, expected_type):
                    return True, obj
                idx = max(idx + 1, end_idx)
                continue
            except json.JSONDecodeError:
                pass
        idx += 1
    return False, None


def extract_json_payload(
    text: str,
    expected_type: type | tuple[type, ...] | None = None,
) -> Any:
    """Parse JSON from raw text, stripping <think> tags, markdown code fences, or prose."""
    raw = strip_thinking_tags(text)
    if raw:
        try:
            obj = json.loads(raw)
            if _matches_expected_type(obj, expected_type):
                return obj
            exp_name = expected_type.__name__ if isinstance(expected_type, type) else str(expected_type)
            raise ValueError(f"Expected JSON {exp_name}, got {type(obj).__name__}")
        except json.JSONDecodeError:
            pass

    for block in re.findall(r"```(?:[a-zA-Z0-9_-]+)?\s*(.*?)```", raw, flags=re.DOTALL):
        candidate = block.strip()
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            if _matches_expected_type(obj, expected_type):
                return obj
            continue
        except json.JSONDecodeError:
            ok, obj = _scan_json_raw_decode(candidate, expected_type=expected_type)
            if ok:
                return obj

    cleaned = re.sub(r"```[a-zA-Z0-9_-]*", "", raw).strip()
    for source in (raw, cleaned):
        if not source:
            continue
        try:
            obj = json.loads(source)
            if _matches_expected_type(obj, expected_type):
                return obj
            continue
        except json.JSONDecodeError:
            ok, obj = _scan_json_raw_decode(source, expected_type=expected_type)
            if ok:
                return obj

    snippet = sanitize_error_text(cleaned)[:240]
    if expected_type is not None:
        exp_name = expected_type.__name__ if isinstance(expected_type, type) else str(expected_type)
        raise ValueError(f"Model did not return valid JSON ({exp_name}): {snippet}")
    raise ValueError(f"Model did not return valid JSON: {snippet}")


def normalize_hashtags(tags: list[str] | tuple[str, ...] | str, max_count: int = 8) -> list[str]:
    """Normalize hashtags to deduplicated #tag strings while preserving Unicode combining marks."""
    if max_count is not None and max_count <= 0:
        return []
    if isinstance(tags, str):
        candidates = re.split(r"[\s,，、;；#]+", tags)
    elif isinstance(tags, (list, tuple)):
        candidates = [str(entry) for entry in tags if entry is not None]
    else:
        candidates = []

    seen: set[str] = set()
    result: list[str] = []
    for item in candidates:
        characters: list[str] = []
        can_attach_mark = False
        for character in item:
            if character in {"\ufe0e", "\ufe0f", "\u20e3"}:
                can_attach_mark = False
            elif character.isalnum() or character == "_":
                characters.append(character)
                can_attach_mark = True
            elif can_attach_mark and unicodedata.category(character).startswith("M"):
                characters.append(character)
            else:
                can_attach_mark = False
        tag = "".join(characters)
        if not tag:
            continue
        key = unicodedata.normalize("NFC", tag).lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(f"#{tag}")
        if max_count is not None and len(result) >= max_count:
            break
    return result


def _post_chat(payload: dict[str, Any], timeout_s: int) -> dict[str, Any]:
    base_url, token = load_omniroute_config()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.load(resp)


def _format_http_error(exc: urllib.error.HTTPError, name: str) -> RuntimeError:
    body = ""
    try:
        body = exc.read().decode("utf-8", errors="ignore")
    except Exception:
        body = str(exc)
    sanitized = sanitize_error_text(body)[:300]
    return RuntimeError(f"OmniRoute HTTP {exc.code} in {name}: {sanitized}")


def _post_chat_with_retries(payload: dict[str, Any], timeout_s: int, name: str) -> dict[str, Any]:
    """Call _post_chat with bounded exponential-backoff retries on transient HTTP/network failures."""
    for attempt in range(len(RETRY_BACKOFF_S) + 1):
        try:
            return _post_chat(payload, timeout_s=timeout_s)
        except urllib.error.HTTPError as exc:
            if exc.code in TRANSIENT_HTTP_CODES and attempt < len(RETRY_BACKOFF_S):
                delay = RETRY_BACKOFF_S[attempt]
                logger.warning(
                    "event=http_retry worker=%s status=%s attempt=%s backoff_s=%.1f",
                    name,
                    exc.code,
                    attempt + 1,
                    delay,
                )
                time.sleep(delay)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            sanitized = sanitize_error_text(str(exc))
            if attempt < len(RETRY_BACKOFF_S):
                delay = RETRY_BACKOFF_S[attempt]
                logger.warning(
                    "event=network_retry worker=%s attempt=%s backoff_s=%.1f error=%s",
                    name,
                    attempt + 1,
                    delay,
                    sanitized[:160],
                )
                time.sleep(delay)
                continue
            logger.error("event=network_error worker=%s error=%s", name, sanitized[:240])
            raise RuntimeError(f"OmniRoute network/timeout error in {name}: {sanitized}") from exc
    raise RuntimeError(f"OmniRoute request exhausted retries in {name}")


def _estimate_request_tokens(
    prompt: str,
    system_prompt: str,
    max_tokens: int,
    image_path: Path | None = None,
) -> int:
    text_chars = len(prompt or "") + len(system_prompt or "")
    est_prompt = max(1, text_chars // 4) if text_chars > 0 else 0
    est_image = 256 if (image_path is not None and image_path.is_file()) else 0
    return est_prompt + est_image + max(0, int(max_tokens))


def _can_afford_tokens(
    *,
    budget_tracker: BudgetTracker | None,
    budget_usd_cap: float | None,
    local_spent_tokens: int,
    prompt: str,
    system_prompt: str,
    candidate_max_tokens: int,
    tier: str,
    image_path: Path | None,
) -> bool:
    est = _estimate_request_tokens(prompt, system_prompt, candidate_max_tokens, image_path=image_path)
    if budget_tracker is not None:
        return budget_tracker.can_afford(est, tier=tier)
    if budget_usd_cap is None or budget_usd_cap <= 0:
        return True
    spent_usd = (max(0, int(local_spent_tokens)) / 1000.0) * EST_USD_PER_1K_TOKENS
    est_usd = (est / 1000.0) * EST_USD_PER_1K_TOKENS
    return spent_usd < budget_usd_cap and (spent_usd + est_usd) <= budget_usd_cap + 1e-12


def _is_truncated_finish_reason(finish_reason: Any) -> bool:
    reason = getattr(finish_reason, "value", finish_reason)
    return isinstance(reason, str) and reason.strip().lower() in _TRUNCATED_FINISH_REASONS


def call_worker(
    tier: str,
    prompt: str,
    system_prompt: str = "Return concise accurate output.",
    expect_json: bool = True,
    max_tokens: int = 1200,
    temperature: float = 0.2,
    image_path: Path | None = None,
    timeout_s: int = 90,
    name: str = "worker",
    budget_usd_cap: float | None = None,
    spent_tokens_so_far: int = 0,
    expected_type: type | tuple[type, ...] | None = dict,
    parse_retries: int = 1,
    budget_tracker: BudgetTracker | None = None,
) -> dict[str, Any]:
    """Execute one zero-bloat direct OmniRoute /v1/chat/completions worker call."""
    if budget_tracker is None:
        try:
            check_budget(budget_usd_cap, spent_tokens_so_far)
        except RuntimeError as exc:
            logger.error("event=budget_exceeded worker=%s tier=%s error=%s", name, tier, str(exc))
            raise

    t0 = time.monotonic()
    model = TIER_ALIASES.get(tier, tier)
    local_spent_tokens = max(0, int(spent_tokens_so_far))
    current_max_tokens = max(1, int(max_tokens))
    max_parse_attempts = 1 + max(0, int(parse_retries))

    if image_path is not None and image_path.is_file():
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        user_content: Any = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
    else:
        user_content = prompt

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": current_max_tokens,
        "temperature": temperature,
    }

    agg_pt = 0
    agg_ct = 0
    agg_tt = 0
    response_format_disabled = False
    raw: dict[str, Any] = {}
    parsed: Any = None

    for attempt in range(max_parse_attempts):
        payload["max_tokens"] = current_max_tokens
        if expect_json and not response_format_disabled:
            payload["response_format"] = {"type": "json_object"}
        else:
            payload.pop("response_format", None)

        reserved = 0
        if budget_tracker is not None:
            est_tokens = _estimate_request_tokens(prompt, system_prompt, current_max_tokens, image_path=image_path)
            try:
                reserved = budget_tracker.reserve(est_tokens, tier=tier)
            except RuntimeError as exc:
                logger.error("event=budget_exceeded worker=%s tier=%s error=%s", name, tier, sanitize_error_text(str(exc)))
                raise

        try:
            try:
                raw = _post_chat_with_retries(payload, timeout_s=timeout_s, name=name)
            except urllib.error.HTTPError as exc:
                # Some upstream models reject response_format=json_object; retry once without it.
                if expect_json and not response_format_disabled and exc.code in (400, 422):
                    logger.warning("event=response_format_fallback worker=%s tier=%s status=%s", name, tier, exc.code)
                    response_format_disabled = True
                    payload.pop("response_format", None)
                    try:
                        raw = _post_chat_with_retries(payload, timeout_s=timeout_s, name=name)
                    except urllib.error.HTTPError as retry_exc:
                        err = _format_http_error(retry_exc, name)
                        logger.error(
                            "event=http_error worker=%s tier=%s status=%s detail=%s",
                            name, tier, retry_exc.code, str(err),
                        )
                        raise err from retry_exc
                else:
                    err = _format_http_error(exc, name)
                    logger.error("event=http_error worker=%s tier=%s status=%s detail=%s", name, tier, exc.code, str(err))
                    raise err from exc
        except Exception:
            if budget_tracker is not None:
                budget_tracker.release(reserved, tier=tier)
            raise

        usage = raw.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        raw_tt = usage.get("total_tokens")
        tt = int(raw_tt) if raw_tt is not None else (pt + ct)
        agg_pt += pt
        agg_ct += ct
        agg_tt += tt
        local_spent_tokens += tt

        if budget_tracker is not None:
            budget_tracker.settle(
                tt,
                reserved_tokens=reserved,
                tier=tier,
                name=name,
                usage={"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": tt},
            )

        choices = raw.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            logger.error("event=empty_choices worker=%s tier=%s", name, tier)
            raise ValueError(f"Model in {name} returned empty choices")

        choice0 = choices[0]
        finish_reason = choice0.get("finish_reason")
        is_truncated = _is_truncated_finish_reason(finish_reason)
        msg = choice0.get("message") or {}
        raw_content = msg.get("content")

        if not expect_json:
            if is_truncated:
                logger.error(
                    "event=output_truncated worker=%s tier=%s finish_reason=%s max_tokens=%s",
                    name, tier, finish_reason, current_max_tokens,
                )
                raise ValueError(
                    f"Worker {name} output truncated at token limit (finish_reason={finish_reason})"
                )
            cleaned_prose = strip_thinking_tags("" if raw_content is None else str(raw_content))
            if not cleaned_prose:
                logger.error("event=empty_content worker=%s tier=%s finish_reason=%s", name, tier, finish_reason)
                raise ValueError(f"Model in {name} returned empty content")
            parsed = cleaned_prose
            break

        raw_text = "" if raw_content is None else str(raw_content)
        try:
            if not strip_thinking_tags(raw_text):
                raise ValueError(f"Model in {name} returned empty content")
            parsed = extract_json_payload(raw_text, expected_type=expected_type)
            break
        except ValueError as parse_exc:
            if attempt + 1 >= max_parse_attempts:
                logger.error(
                    "event=parse_error worker=%s tier=%s finish_reason=%s error=%s",
                    name, tier, finish_reason, sanitize_error_text(str(parse_exc))[:200],
                )
                raise

            next_max_tokens = current_max_tokens
            if is_truncated:
                bumped = min(_MAX_RETRY_TOKENS, max(current_max_tokens, int(current_max_tokens * 1.5)))
                if bumped > current_max_tokens and _can_afford_tokens(
                    budget_tracker=budget_tracker,
                    budget_usd_cap=budget_usd_cap,
                    local_spent_tokens=local_spent_tokens,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    candidate_max_tokens=bumped,
                    tier=tier,
                    image_path=image_path,
                ):
                    next_max_tokens = bumped

            if not _can_afford_tokens(
                budget_tracker=budget_tracker,
                budget_usd_cap=budget_usd_cap,
                local_spent_tokens=local_spent_tokens,
                prompt=prompt,
                system_prompt=system_prompt,
                candidate_max_tokens=next_max_tokens,
                tier=tier,
                image_path=image_path,
            ):
                logger.error(
                    "event=parse_retry_budget_blocked worker=%s tier=%s finish_reason=%s max_tokens=%s",
                    name, tier, finish_reason, next_max_tokens,
                )
                raise

            logger.warning(
                "event=parse_retry worker=%s tier=%s attempt=%s reason=%s finish_reason=%s "
                "old_max_tokens=%s new_max_tokens=%s",
                name,
                tier,
                attempt + 1,
                "truncated" if is_truncated else "malformed_json",
                finish_reason,
                current_max_tokens,
                next_max_tokens,
            )
            current_max_tokens = next_max_tokens

    return {
        "name": name,
        "tier": tier,
        "model": raw.get("model") or model,
        "data": parsed,
        "usage": {
            "prompt_tokens": agg_pt,
            "completion_tokens": agg_ct,
            "total_tokens": agg_tt,
        },
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
    }


@dataclass
class WorkerTask:
    name: str
    tier: str
    prompt: str
    system_prompt: str = "Return concise accurate output."
    expect_json: bool = True
    max_tokens: int = 1200
    temperature: float = 0.2
    image_path: Path | None = None
    timeout_s: int = 90
    expected_type: type | tuple[type, ...] | None = dict
    parse_retries: int = 1


def run_workers_parallel(
    tasks: list[WorkerTask],
    max_workers: int = 4,
    budget_usd_cap: float | None = None,
    spent_tokens_so_far: int = 0,
    budget_tracker: BudgetTracker | None = None,
    tier_rates: dict[str, float] | None = None,
    on_usage: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run independent WorkerTasks concurrently bounded by channel max_concurrent_workers and budget cap."""
    if not tasks:
        return {}
    if budget_tracker is None:
        check_budget(budget_usd_cap, spent_tokens_so_far)

    tracker = budget_tracker or BudgetTracker(
        budget_usd_cap=budget_usd_cap,
        spent_tokens_so_far=spent_tokens_so_far,
        tier_rates=tier_rates,
        on_usage=on_usage,
    )

    pool_size = max(1, min(int(max_workers), len(tasks)))
    results: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=pool_size) as pool:
        futs = {
            pool.submit(
                call_worker,
                tier=t.tier,
                prompt=t.prompt,
                system_prompt=t.system_prompt,
                expect_json=t.expect_json,
                max_tokens=t.max_tokens,
                temperature=t.temperature,
                image_path=t.image_path,
                timeout_s=t.timeout_s,
                name=t.name,
                budget_usd_cap=tracker.budget_usd_cap,
                spent_tokens_so_far=tracker.spent_tokens,
                expected_type=t.expected_type,
                parse_retries=t.parse_retries,
                budget_tracker=tracker,
            ): t.name
            for t in tasks
        }
        for fut in as_completed(futs):
            wname = futs[fut]
            try:
                results[wname] = fut.result()
            except Exception as exc:
                errors[wname] = sanitize_error_text(str(exc))

    if errors:
        logger.error("event=parallel_workers_failed errors=%s", json.dumps(errors))
        raise RuntimeError(f"Parallel workers failed: {json.dumps(errors)}")
    return results


def summarize_usage(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate prompt/completion/total tokens and max latency across worker outputs."""
    pt = sum(int((r.get("usage") or {}).get("prompt_tokens", 0)) for r in results)
    ct = sum(int((r.get("usage") or {}).get("completion_tokens", 0)) for r in results)
    tt = sum(int((r.get("usage") or {}).get("total_tokens", 0)) for r in results)
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": tt,
        "est_usd": round((tt / 1000.0) * EST_USD_PER_1K_TOKENS, 4),
        "workers": [
            {
                "name": r.get("name"),
                "tier": r.get("tier"),
                "model": r.get("model"),
                "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens", 0),
                "completion_tokens": (r.get("usage") or {}).get("completion_tokens", 0),
                "elapsed_ms": r.get("elapsed_ms", 0),
            }
            for r in results
        ],
    }
