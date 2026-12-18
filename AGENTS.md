# Multi-Channel YouTube Production System (`~/Work/vidmaker/multichannel system/`)

This workspace manages isolated YouTube channel workspaces, production runs, rate/budget limits, and evaluation history—shared by Antigravity, Claude Code, Codex, OpenCode, and the Web UI.

## Workspace Layout

- `CHANNELS.md` — Auto-generated summary of all configured channels (always read before planning a video).
- `channels/<slug>/channel.json` — Canonical channel configuration (niche, audience, mode, visual recipe, voice settings, baseline metrics, guardrails, and limits).
- `channels/<slug>/runs/<run_id>/` — Per-video workspace (`run.json`, `phase1.json`, `script.txt`, `beats.json`, `SOURCES.md`, `CLAIM_SOURCES.md`, `MEDIA_SOURCES.md`, `packaging.json`, `METADATA.md`, `qa.jpg`, `qa_report.json`, `run.log`, `events.jsonl`, `audio/`, `broll/`, `assets/`, `out/`, `out/shorts/`).
- `channels/<slug>/eval_history.csv` — Predicted vs. actual video performance log (8-column base schema or 14-column extended schema managed by `eval_engine.py`).
- `channel_manager.py` — Shared Python backend & CLI for creating/updating channels, enforcing `max_daily_runs`, listing available voices/recipes/BGM tracks, and syncing `CHANNELS.md`.
- `run_store.py` — Safe path validation, atomic file writes, per-channel/per-run `filelock` locking, log secret redaction, and crash recovery.
- `eval_engine.py` — Local closed-loop analytics postmortem & calibration wrapper around `~/.agents/skills/script-fact-check-and-eval/scripts/eval_metrics.py` (CSV migration, formula sanitization, 5-step bottleneck diagnosis, calibration context formatting, rolling-median baseline updates).
- `workflow_engine.py` — Deterministic n8n-style parallel DAG orchestrator (`run`, `phase1`, `prepare`, `beats`, `render`) using `omniroute_client.py`, `broll_engine.py`, `scene_renderer.py`, and `video_composer.py`.
- `start_ui.sh` & `ui/` — Localhost FastAPI Web UI (`http://127.0.0.1:8765`) for managing channels, limits, Head/Headless video runs, voice auditions, and Precision/Recall evals.
- `tests/` — Unit test suite (`test_*.py`) covering `channel_manager`, `run_store`, `omniroute_client`, `broll_engine`, `eval_engine`, and audio/TTS tools.
- `docs/decisions/` — Architecture Decision Records (ADRs) documenting core design choices and trade-offs.

## Agent & Production Rules

1. **Token-Minimal n8n Rule (DO NOT re-read skill manuals per video):** When `channel.json` is already configured, **run `workflow_engine.py` (or the Web UI) directly** instead of reading multiple `SKILL.md` files or hand-coding per-video Playwright scripts. `workflow_engine.py` calls OmniRoute `/v1/chat/completions` directly with compact JSON payloads (~80–90% fewer input tokens), runs parallel worker pools bounded by `limits.max_concurrent_workers`, and renders `d01–d10` + Stickman `B1–B10` scenes via reusable templates in `scene_renderer.py`.
2. **Always check `CHANNELS.md` and `channels/<slug>/channel.json` first** so tone, visual style, voice, and baseline metrics match the target channel.
3. **Respect channel `limits`:** `max_daily_runs` is enforced when creating runs in `channel_manager.py` (`create_run`) and the Web UI (`POST /api/runs`), while `budget_usd_cap` and `max_concurrent_workers` are enforced during execution in `workflow_engine.py` / `omniroute_client.py`.
4. **Fast B-Roll Rule:** Use `broll_engine.py` (local HD `B rolls/` first, then preview/size/relevance-gated short clips in parallel—never blindly download huge full-length Wikimedia videos).
5. **External Skills & Eval Scripts:**
   - Talking-head footage (`video*.mp4` + `audio*.mp4`) → `youtube-head-editor`
   - Title-only faceless videos → `youtube-headless-studio`
   - Post-publish review → `youtube-analytics-postmortem`, `script-fact-check-and-eval`
   - `eval_metrics.py` lives in `~/.agents/skills/script-fact-check-and-eval/scripts/` and is wrapped locally by `eval_engine.py` (and imported by `ui/server.py`).
6. **Shared Toolchain & Testing:**
   - Python 3.12 venv: `~/.local/share/youtube-video-venv/bin/python`
   - Run unit tests with: `~/.local/share/youtube-video-venv/bin/python -m unittest discover -s tests -p "test_*.py" -v`
   - Shared video scripts: `~/.local/share/youtube-video-tools/` (`omniroute_sandbox.py`, `audio_tools.py`, `natural_tts.py`, `web_scroll.py`, `render_tools.py`)
   - Curated design assets: `~/Downloads/AI Video Edit - Assets/Styles folder used in the video/`
7. **Tone, Humor & Per-Video Background Music:**
   - Default channel tone is `tone.humor_style = "genz_wit"` (dry self-aware irony, relatable dev/student analogies, snappy punchlines, zero cringe forced slang). Can be overridden per video (`--humor` or UI Run form).
   - **Per-video BGM:** Never force one global track—each video run specifies its own `bgm_id`/`bgm_path` (resolved from the `directing-stickman-videos` audio library, custom tracks in `bgm/` when created, or per-run uploads saved under `channels/<slug>/runs/<run_id>/assets/`) and `bgm_volume_db` (default `-26.0` dB, ducked smoothly behind `-14 LUFS` speech).
8. **Pacing & Audio Defaults:**
   - Visual beat turnover: `<= 3.0s` (Shorts `9:16`) / `<= 4.0s` (Long-form `16:9`)
   - TTS speed: channel default `1.15x` (overridden per channel in `channel.json`, e.g. `one` uses `1.18x`) with punctuation-aware pauses (`,` `< 150ms`, `.` `> 150ms`, minimal `30ms` end tail), `-14 LUFS` mastered.
