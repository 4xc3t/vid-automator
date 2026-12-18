#!/usr/bin/env python3
"""Export finished runs to the delivery folder with title+description+hashtags filenames.

For every completed run under ``channels/<slug>/runs/<run_id>/out/final.mp4`` this module:

1. Asks OmniRoute (``omniroute_client.call_worker``) for a short YouTube description and
   4-6 hashtags, using the run's title, script excerpt, and channel tone as context.
2. Builds one flat filename: ``<title> <description> <hashtags>.mp4`` (no labels, no separators).
3. Copies the video to ``~/Work/vidmaker/out/`` atomically and records it in a manifest so
   re-runs never re-pay for tokens or create duplicates.

Usage::

    python export_finals.py                  # export every ready run once
    python export_finals.py --watch          # keep watching for new renders (each session)
    python export_finals.py --channel one    # only one channel
    python export_finals.py --run <run_id>   # only one run
    python export_finals.py --no-llm         # deterministic metadata, zero tokens
    python export_finals.py --dry-run        # print names, copy nothing

Set ``VIDMAKER_AUTO_EXPORT=0`` to stop ``workflow_engine.run_render`` from calling this module.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import omniroute_client as oc  # noqa: E402  (local sibling module)

logger = logging.getLogger("export_finals")

DEFAULT_OUT_DIR = Path(os.environ.get("VIDMAKER_EXPORT_DIR", str(Path.home() / "Work/vidmaker/out")))
CHANNELS_ROOT = HERE / "channels"
MANIFEST_NAME = ".export_manifest.json"
LOG_NAME = ".export_log.jsonl"
MAX_NAME_BYTES = 250
DEFAULT_TIER = "fast"
SCRIPT_EXCERPT_CHARS = 700

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

_STOPWORDS = frozenset(
    """a an the and or but if then than that this these those is are was were be been being
    to of in on at for from with without into over under about your you yours my me we our
    it its as by not no so very just how why what when who whom which all any can could
    will would should do does did done get gets got make makes made more most much many
    explained simply full guide part""".split()
)


# --------------------------------------------------------------------------- names


def slug_safe(text: str, *, strip_edges: bool = True) -> str:
    """Make text safe as a single filename component (no separators, no control chars)."""
    text = str(text).replace("/", "-").replace("\\", "-")
    text = _CONTROL_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text.strip(" .-") if strip_edges else text


def fit_filename(title: str, description: str, hashtags: Iterable[str], suffix: str = ".mp4") -> str:
    """Join title + description + hashtags into one filename capped at MAX_NAME_BYTES."""
    title = slug_safe(title)
    desc_words = slug_safe(description, strip_edges=False).split()
    tags = " ".join(slug_safe(t, strip_edges=False) for t in hashtags if slug_safe(t, strip_edges=False))
    tag_bytes = len(tags.encode("utf-8")) + 1 if tags else 0

    def build(words: list[str]) -> str:
        parts = [title] if title else []
        if words:
            parts.append(" ".join(words))
        if tags:
            parts.append(tags)
        return f"{' '.join(parts)}{suffix}"

    name = build(desc_words)
    while desc_words and len(name.encode("utf-8")) > MAX_NAME_BYTES:
        desc_words.pop()
        name = build(desc_words)
    if len(name.encode("utf-8")) <= MAX_NAME_BYTES:
        return name

    # Extremely long title with no description left: trim the title itself.
    title_words = title.split()
    while title_words and len(build([]).encode("utf-8")) > MAX_NAME_BYTES:
        title_words.pop()
        title = " ".join(title_words)
        name = build([])
    if len(name.encode("utf-8")) > MAX_NAME_BYTES:
        budget = MAX_NAME_BYTES - tag_bytes - len(suffix.encode("utf-8")) - 2
        name = f"{title.encode('utf-8')[: max(1, budget)].decode('utf-8', 'ignore').strip()} {tags}{suffix}"
        name = slug_safe(name)
    return name


# ----------------------------------------------------------------------- run context


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _script_excerpt(run_dir: Path, limit: int = SCRIPT_EXCERPT_CHARS) -> str:
    try:
        text = (run_dir / "script.txt").read_text(encoding="utf-8")
    except OSError:
        return ""
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text[:limit]


def run_context(channels_root: Path, slug: str, run_id: str) -> dict[str, Any]:
    """Collect the small amount of context the metadata model needs."""
    run_dir = channels_root / slug / "runs" / run_id
    meta = _read_json(run_dir / "run.json")
    phase1 = _read_json(run_dir / "phase1.json")
    channel = _read_json(channels_root / slug / "channel.json")
    tone = channel.get("tone") or {}
    return {
        "slug": slug,
        "run_id": run_id,
        "run_dir": run_dir,
        "title": str(meta.get("title") or run_id),
        "ratio": str(meta.get("ratio") or ""),
        "humor": str(meta.get("humor_style") or tone.get("humor_style") or ""),
        "niche": str(channel.get("niche") or ""),
        "audience": str(channel.get("target_audience") or ""),
        "language": str(channel.get("language") or "en"),
        "phase1_description": str(phase1.get("description") or "").strip(),
        "script": _script_excerpt(run_dir),
        "budget_usd_cap": (channel.get("limits") or {}).get("budget_usd_cap"),
        "spent_tokens": int((meta.get("token_usage") or {}).get("total_tokens") or 0),
    }


# ------------------------------------------------------------------------- metadata


def build_prompt(ctx: dict[str, Any]) -> str:
    """Compact JSON prompt: ~150 tokens of input per video."""
    payload = {
        "channel": ctx["slug"],
        "niche": ctx["niche"],
        "audience": ctx["audience"],
        "tone": ctx["humor"],
        "title": ctx["title"],
        "script": ctx["script"],
    }
    return (
        f"Context: {json.dumps(payload, ensure_ascii=False)}\n"
        "Write YouTube upload metadata for this Short.\n"
        "Return JSON: {\"description\": string, \"hashtags\": [string]}\n"
        "Rules: description is 1-2 sentences, <=150 chars, plain text, no hashtags, "
        "no repeating the title, no clickbait; hashtags are 4-6 single words in #CamelCase, "
        "no spaces, must include #Shorts, relevant to the script."
    )


def _title_hashtags(ctx: dict[str, Any], limit: int = 3) -> list[str]:
    words = [w for w in _WORD_RE.findall(ctx["title"]) if len(w) > 2 and w.lower() not in _STOPWORDS]
    tags: list[str] = []
    for word in words:
        tag = f"#{word[0].upper()}{word[1:].lower()}"
        if tag not in tags:
            tags.append(tag)
        if len(tags) >= limit:
            break
    if not tags:
        tags.append(f"#{slug_safe(ctx['slug']).replace(' ', '') or 'Shorts'}")
    niche_word = next((w for w in _WORD_RE.findall(ctx["niche"]) if len(w) > 3), "")
    if niche_word:
        tag = f"#{niche_word[0].upper()}{niche_word[1:].lower()}"
        if tag not in tags:
            tags.append(tag)
    return tags[:limit]


def fallback_metadata(ctx: dict[str, Any]) -> dict[str, Any]:
    """Deterministic metadata used when the model is unavailable or --no-llm is set."""
    description = ctx["phase1_description"]
    if not description:
        first_sentence = re.split(r"(?<=[.!?])\s+", ctx["script"].strip())[0] if ctx["script"] else ""
        description = first_sentence or f"{ctx['title']} in under a minute."
    if len(description) > 150:
        description = description[:147].rsplit(" ", 1)[0].rstrip(",.;:") + "..."
    hashtags = _title_hashtags(ctx) + ["#Shorts"]
    return {"description": description, "hashtags": hashtags, "model": "fallback", "tokens": 0}


def _clean_metadata(data: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any] | None:
    description = slug_safe(str(data.get("description") or ""), strip_edges=False)
    if not 15 <= len(description) <= 220:
        return None
    raw_tags = data.get("hashtags")
    if isinstance(raw_tags, str):
        raw_tags = re.split(r"[\s,]+", raw_tags)
    if not isinstance(raw_tags, list):
        return None
    tags = oc.normalize_hashtags([str(t) for t in raw_tags], max_count=6)
    if len(tags) < 2:
        return None
    if not any(t.lower() == "#shorts" for t in tags):
        tags = (tags + ["#Shorts"])[:6]
    return {"description": description, "hashtags": tags}


def llm_metadata(ctx: dict[str, Any], tier: str = DEFAULT_TIER, max_tokens: int = 220) -> dict[str, Any]:
    """Ask OmniRoute for description + hashtags, falling back to deterministic metadata."""
    res = oc.call_worker(
        name="export_metadata",
        tier=tier,
        prompt=build_prompt(ctx),
        system_prompt="YouTube metadata writer. Return strict JSON only.",
        expect_json=True,
        max_tokens=max_tokens,
        temperature=0.4,
        timeout_s=60,
        budget_usd_cap=ctx.get("budget_usd_cap"),
        spent_tokens_so_far=int(ctx.get("spent_tokens") or 0),
    )
    cleaned = _clean_metadata(res.get("data") or {}, ctx)
    if cleaned is None:
        raise ValueError("model returned unusable metadata")
    cleaned["model"] = str(res.get("model") or tier)
    cleaned["tokens"] = int((res.get("usage") or {}).get("total_tokens") or 0)
    return cleaned


# ------------------------------------------------------------------------- manifest


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_manifest(out_dir: Path) -> dict[str, Any]:
    data = _read_json(out_dir / MANIFEST_NAME)
    if not isinstance(data.get("entries"), dict):
        data = {"version": 1, "entries": {}}
    return data


def save_manifest(out_dir: Path, manifest: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"{MANIFEST_NAME}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out_dir / MANIFEST_NAME)


def _append_log(out_dir: Path, event: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / LOG_NAME).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"at": _now(), **event}, ensure_ascii=False) + "\n")


def _is_current(entry: dict[str, Any] | None, source: Path, out_dir: Path) -> bool:
    if not entry:
        return False
    target = Path(str(entry.get("target") or ""))
    if not target.is_file() or not target.is_relative_to(out_dir.resolve()):
        return False
    try:
        stat = source.stat()
    except OSError:
        return False
    return int(entry.get("size") or -1) == stat.st_size and int(entry.get("mtime_ns") or -1) == stat.st_mtime_ns


def _adopt_existing(out_dir: Path, source: Path, title: str) -> Path | None:
    """Find a previously exported copy of this run (files made before the manifest existed)."""
    if not out_dir.is_dir():
        return None
    prefix = slug_safe(title).lower()[:40]
    if len(prefix) < 8:
        return None
    size = source.stat().st_size
    for cand in sorted(out_dir.glob("*.mp4")):
        if cand.name.lower().startswith(prefix) and cand.stat().st_size == size:
            return cand
    return None


# --------------------------------------------------------------------------- export


def discover_runs(channels_root: Path, channel_slug: str | None = None, run_id: str | None = None) -> list[tuple[str, str]]:
    """Return (slug, run_id) pairs whose out/final.mp4 exists."""
    found: list[tuple[str, str]] = []
    pattern = f"{channel_slug}/runs/*/out/final.mp4" if channel_slug else "*/runs/*/out/final.mp4"
    for final in sorted(channels_root.glob(pattern)):
        rid = final.parents[1].name
        slug = final.parents[3].name
        if run_id and rid != run_id:
            continue
        found.append((slug, rid))
    return found


def export_run(
    channels_root: Path,
    slug: str,
    run_id: str,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    force: bool = False,
    use_llm: bool = True,
    tier: str = DEFAULT_TIER,
    dry_run: bool = False,
    manifest: dict[str, Any] | None = None,
    save: bool = True,
) -> dict[str, Any] | None:
    """Export one run's final.mp4. Returns the manifest entry (or None when skipped)."""
    run_dir = channels_root / slug / "runs" / run_id
    source = run_dir / "out/final.mp4"
    if not source.is_file():
        return None

    manifest = manifest if manifest is not None else load_manifest(out_dir)
    entries = manifest.setdefault("entries", {})
    key = f"{slug}/{run_id}"
    entry = entries.get(key)

    if not force and _is_current(entry, source, out_dir):
        logger.debug("skip %s (already exported)", key)
        return {**entry, "_spent_tokens": 0}

    ctx = run_context(channels_root, slug, run_id)

    if not force and entry is None:
        adopted = _adopt_existing(out_dir, source, ctx["title"])
        if adopted is not None:
            stat = source.stat()
            entries[key] = {
                "source": str(source),
                "target": str(adopted),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "title": ctx["title"],
                "description": "",
                "hashtags": [],
                "model": "adopted",
                "tokens": 0,
                "exported_at": _now(),
            }
            logger.info("adopt  %s -> %s", key, adopted.name)
            _append_log(out_dir, {"event": "adopt", "run": key, "target": str(adopted)})
            if save and not dry_run:
                save_manifest(out_dir, manifest)
            return {**entries[key], "_spent_tokens": 0}

    if use_llm:
        try:
            meta = llm_metadata(ctx, tier=tier)
        except Exception as exc:  # noqa: BLE001 - any model/network failure degrades gracefully
            logger.warning("llm    %s failed (%s); using fallback metadata", key, exc)
            meta = fallback_metadata(ctx)
    else:
        meta = fallback_metadata(ctx)

    name = fit_filename(ctx["title"], meta["description"], meta["hashtags"])
    target = out_dir / name

    spent = int(meta.get("tokens") or 0)
    if dry_run:
        logger.info("dry    %s -> %s", key, name)
        return {"run": key, "target": str(target), "dry_run": True, **meta, "_spent_tokens": spent}

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    shutil.copy2(source, tmp)
    os.replace(tmp, target)
    stat = source.stat()

    if entry and entry.get("target") and entry["target"] != str(target):
        stale = Path(str(entry["target"]))
        if stale.is_file() and stale.is_relative_to(out_dir.resolve()) and stale.stat().st_size == int(entry.get("size") or -1):
            try:
                stale.unlink()
                logger.info("remove %s (renamed by --force)", stale.name)
            except OSError:
                pass

    entries[key] = {
        "source": str(source),
        "target": str(target),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "title": ctx["title"],
        "description": meta["description"],
        "hashtags": meta["hashtags"],
        "model": meta.get("model", ""),
        "tokens": int(meta.get("tokens") or 0),
        "exported_at": _now(),
    }
    if save:
        save_manifest(out_dir, manifest)
    _append_log(
        out_dir,
        {"event": "export", "run": key, "target": str(target), "model": entries[key]["model"], "tokens": entries[key]["tokens"]},
    )
    logger.info("export %s -> %s (%.1f MB, %s)", key, name, target.stat().st_size / 1e6, entries[key]["model"])
    return {**entries[key], "_spent_tokens": spent}


def export_ready_runs(
    channels_root: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    channel_slug: str | None = None,
    run_id: str | None = None,
    force: bool = False,
    use_llm: bool = True,
    tier: str = DEFAULT_TIER,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Export every ready run; safe to call repeatedly (manifest makes it idempotent)."""
    if channels_root is None:
        channels_root = CHANNELS_ROOT
    channels_root = Path(channels_root)
    manifest = load_manifest(out_dir)
    results: list[dict[str, Any]] = []
    for slug, rid in discover_runs(channels_root, channel_slug=channel_slug, run_id=run_id):
        try:
            entry = export_run(
                channels_root,
                slug,
                rid,
                out_dir,
                force=force,
                use_llm=use_llm,
                tier=tier,
                dry_run=dry_run,
                manifest=manifest,
            )
        except Exception as exc:  # noqa: BLE001 - one bad run must not stop the batch
            logger.error("failed %s/%s: %s", slug, rid, exc)
            _append_log(out_dir, {"event": "error", "run": f"{slug}/{rid}", "error": str(exc)[:300]})
            continue
        if entry:
            results.append(entry)
    return results


# ----------------------------------------------------------------------------- watch


def watch(
    channels_root: Path,
    out_dir: Path,
    *,
    interval: float = 60.0,
    settle_seconds: float = 30.0,
    channel_slug: str | None = None,
    use_llm: bool = True,
    tier: str = DEFAULT_TIER,
    force: bool = False,
) -> None:
    """Poll for newly rendered finals; export each one once it has stopped being written."""
    logger.info("watching %s every %.0fs -> %s", channels_root, interval, out_dir)
    while True:
        try:
            for slug, rid in discover_runs(channels_root, channel_slug=channel_slug):
                final = channels_root / slug / "runs" / rid / "out/final.mp4"
                age = time.time() - final.stat().st_mtime
                if age < settle_seconds:
                    continue
                export_run(
                    channels_root,
                    slug,
                    rid,
                    out_dir,
                    force=force,
                    use_llm=use_llm,
                    tier=tier,
                )
        except KeyboardInterrupt:
            logger.info("stopped")
            return
        except Exception as exc:  # noqa: BLE001 - keep the daemon alive
            logger.error("watch iteration failed: %s", exc)
        time.sleep(interval)


# ------------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export rendered finals with title+description+hashtags filenames.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="destination folder (default: ~/Work/vidmaker/out)")
    parser.add_argument("--channel", help="only this channel slug")
    parser.add_argument("--run", help="only this run id")
    parser.add_argument("--force", action="store_true", help="re-generate metadata and re-copy even if exported")
    parser.add_argument("--dry-run", action="store_true", help="print filenames without copying")
    parser.add_argument("--no-llm", action="store_true", help="deterministic metadata, zero tokens")
    parser.add_argument("--tier", default=DEFAULT_TIER, help=f"OmniRoute tier alias (default: {DEFAULT_TIER})")
    parser.add_argument("--watch", action="store_true", help="keep running and export new renders")
    parser.add_argument("--interval", type=float, default=60.0, help="watch poll interval in seconds")
    parser.add_argument("--settle-seconds", type=float, default=30.0, help="ignore files modified more recently than this")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    channels_root = CHANNELS_ROOT
    out_dir = args.out.expanduser().resolve()

    if args.watch:
        watch(
            channels_root,
            out_dir,
            interval=args.interval,
            settle_seconds=args.settle_seconds,
            channel_slug=args.channel,
            use_llm=not args.no_llm,
            tier=args.tier,
            force=args.force,
        )
        return 0

    results = export_ready_runs(
        channels_root,
        out_dir,
        channel_slug=args.channel,
        run_id=args.run,
        force=args.force,
        use_llm=not args.no_llm,
        tier=args.tier,
        dry_run=args.dry_run,
    )
    if not results:
        logger.info("nothing to export")
        return 0
    tokens = sum(int(r.get("_spent_tokens") or 0) for r in results)
    logger.info("done: %d file(s), %d tokens spent this pass", len(results), tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
