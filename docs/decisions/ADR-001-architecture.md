# ADR-001: Multi-Channel YouTube Production System Architecture

## Status
Accepted

## Date
2026-12-18

## Context
The Multi-Channel YouTube Production System (`~/Work/vidmaker/multichannel system/`) orchestrates end-to-end Head and Headless YouTube video production across isolated channel workspaces, exposing both a Python CLI (`workflow_engine.py`, `channel_manager.py`) and a localhost FastAPI control center (`ui/server.py`).

Key system constraints:
- **Token and cost efficiency:** Each video run executes multiple LLM stages (packaging, research/script, beat planning, vision QA) and must stay within a per-run `budget_usd_cap` (default `$2.00`) while supporting parallel workers (`max_concurrent_workers`).
- **Visual fidelity and deterministic timing:** Videos combine `d01–d10` curated design recipes, Stickman `B1–B10` animations, kinetic `.ass` captions, and B-roll clips with strict beat turnover (`<= 3.0s` Shorts, `<= 4.0s` Long-form) and `-14 LUFS` audio mastering.
- **Local-first reliability:** The system runs on a single workstation/server without requiring external databases or message brokers, yet multiple CLI processes and FastAPI background threads may read/write `channel.json`, `run.json`, and `eval_history.csv` concurrently.
- **Cross-tool interoperability:** Standalone skills (`youtube-head-editor`, `youtube-headless-studio`, `script-fact-check-and-eval`) already rely on shared utilities in `~/.local/share/youtube-video-tools/` and `~/.local/share/youtube-video-venv/`.

## Decision
We adopt four foundational architectural choices:

1. **Direct OmniRoute HTTP (`omniroute_client.py`) over CLI Sandbox (`omniroute_sandbox.py`)** for `workflow_engine.py` pipeline execution.
2. **Playwright Canvas2D + FFmpeg (`scene_renderer.py` + `video_composer.py` + `render_tools.py`) over MoviePy** for visual rendering and video composition.
3. **Filesystem JSON + `filelock` (`run_store.py`) over Redis or SQLite/PostgreSQL** for channel, run, and evaluation persistence.
4. **Shared `~/.local/share/youtube-video-tools/` compatibility** via explicit `sys.path` wiring rather than vendoring duplicate copies into this workspace.

## Alternatives Considered

### 1. LLM Execution: Direct OmniRoute HTTP vs. CLI Agent Sandbox
- **CLI Sandbox (`omniroute_sandbox.py`):** Spawns headless Claude Code subprocesses per step.
  - *Pros:* Full tool-use loop and autonomous file editing when doing ad-hoc manual edits.
  - *Cons:* High token overhead (repeated system prompts and tool schemas per worker), slower process startup, harder per-call token accounting, and awkward thread-safe `budget_usd_cap` reservation.
- **Direct OmniRoute HTTP (`omniroute_client.py`):** Calls OmniRoute `/v1/chat/completions` directly via `urllib.request` with compact JSON schemas, `<think>` stripping, transient HTTP retry (`429/500/502/503/504`), and a thread-safe `BudgetTracker` reserving `EST_USD_PER_1K_TOKENS` across `ThreadPoolExecutor` workers.
  - *Chosen:* Reduces input token usage by ~80–90%, enforces `budget_usd_cap` atomically across parallel workers, and keeps `omniroute_sandbox.py` reserved for manual skill-driven sessions.

### 2. Rendering & Composition: Playwright Canvas2D + FFmpeg vs. MoviePy
- **MoviePy:** Python-level frame-by-frame compositing over `numpy` arrays.
  - *Pros:* Single Python API for basic overlays.
  - *Cons:* Slow CPU frame iteration in Python, fragile memory usage on multi-beat HD/4K timelines, lacks native HTML/CSS/Canvas2D typography and layout fidelity for `d01–d10` Swiss/editorial recipes, and complicates custom FFmpeg sidechain audio ducking.
- **Playwright Canvas2D + FFmpeg:** `scene_renderer.py` renders `d01–d10` and Stickman `B1–B10` HTML/Canvas2D scenes in headless Chromium via Playwright; `video_composer.py` + `render_tools.py` composite parallel normalized segments, `.ass` kinetic captions, and `-14 LUFS` sidechain-ducked BGM directly via FFmpeg subprocesses.
  - *Chosen:* Produces crisp, CSS/Canvas2D-accurate scenes and fast hardware/multicore FFmpeg encoding while isolating each beat into an independent, parallelizable unit.

### 3. State & Concurrency: Filesystem JSON + `filelock` vs. Redis / Database
- **Redis / SQLite / PostgreSQL:** Centralized state store or job queue.
  - *Pros:* Built-in query indexing and multi-host scaling.
  - *Cons:* Adds operational setup/daemons (Redis/Postgres), separates metadata from the run directory artifacts (`script.txt`, `beats.json`, `qa.jpg`, `out/`), and complicates inspecting or archiving a single channel or run folder.
- **Filesystem JSON + `filelock` (`run_store.py`):** Stores `channel.json`, `run.json`, `phase1.json`, `qa_report.json`, and `eval_history.csv` directly in human-inspectable channel/run folders, using `tempfile` + `os.replace` atomic writes, `filelock.FileLock` per-channel/per-run/per-CSV locks, path-traversal guards (`validate_slug`, `validate_run_id`), and secret redaction on `run.log` / `events.jsonl`.
  - *Chosen:* Zero-daemon portability, trivial run inspection/backup, and safe concurrent access across CLI runs and FastAPI UI threads.

### 4. Shared Toolchain: Reuse `~/.local/share/youtube-video-tools/` vs. Vendoring
- **Vendoring into the repo:** Copying `audio_tools.py`, `natural_tts.py`, `render_tools.py`, `web_scroll.py`, and `omniroute_sandbox.py` into `multichannel system/`.
  - *Pros:* Self-contained repo imports without `sys.path` adjustment.
  - *Cons:* Immediate code drift between standalone skill scripts (`youtube-head-editor`, `youtube-headless-studio`) and the multichannel orchestrator, plus duplicated TTS/Whisper/FFmpeg fixes.
- **Shared `~/.local/share/youtube-video-tools/` compatibility:** `workflow_engine.py`, `video_composer.py`, `ui/server.py`, and `eval_engine.py` explicitly add `~/.local/share/youtube-video-tools/` (and `~/.agents/skills/script-fact-check-and-eval/scripts/` for `eval_metrics.py`) to `sys.path`, while `pyproject.toml` declares the matching runtime dependencies for `~/.local/share/youtube-video-venv/`.
  - *Chosen:* Single source of truth for audio mastering, TTS, Whisper alignment, caption burning, and evaluation metrics across all agent skills and the multichannel UI.

## Consequences
- **Positive:**
  - Predictable per-run cost control and parallel throughput bounded by `channel.json` `limits`.
  - Any run folder is self-contained and debuggable (`run.json`, `run.log`, `events.jsonl`, `qa.jpg`, `out/`).
  - Updates to shared audio/render/eval tools immediately benefit both standalone skill workflows and the multichannel system.
- **Trade-offs & Mitigations:**
  - Local `filelock` assumes single-host filesystem execution; if multi-host distributed workers are ever introduced, `run_store.py` locking must be replaced with a distributed store.
  - Modules depend on `~/.local/share/youtube-video-tools/` and `~/.agents/skills/script-fact-check-and-eval/scripts/` existing on the host; `pyproject.toml` and `AGENTS.md` document these runtime paths explicitly.
  - `eval_history.csv` schema extensions must remain backward-compatible with legacy 8-column rows, handled automatically via `eval_engine.migrate_eval_csv()`.
