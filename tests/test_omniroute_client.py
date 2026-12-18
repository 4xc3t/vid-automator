#!/usr/bin/env python3
"""Offline unit tests for omniroute_client and omniroute_sandbox security/reliability hardening."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path("/home/kq/.local/share/youtube-video-tools")
for _p in (WORKSPACE_ROOT, TOOLS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import omniroute_client as oc  # noqa: E402
import omniroute_sandbox as osb  # noqa: E402


def _make_response(
    content: str | None,
    finish_reason: str = "stop",
    prompt_tokens: int = 20,
    completion_tokens: int = 30,
    total_tokens: int | None = None,
    model: str = "auto/best-fast",
) -> dict:
    tt = total_tokens if total_tokens is not None else (prompt_tokens + completion_tokens)
    return {
        "model": model,
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": tt,
        },
    }


def _make_http_error(code: int, body: str, url: str = "https://example.com/v1/chat/completions") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url=url,
        code=code,
        msg="Error",
        hdrs=None,
        fp=io.BytesIO(body.encode("utf-8")),
    )


class TestStripThinkingTags(unittest.TestCase):
    def test_strips_paired_unopened_and_unclosed_think_blocks(self) -> None:
        self.assertEqual(
            oc.strip_thinking_tags("<think>step 1\nstep 2</think>\n{\"ok\": true}"),
            '{"ok": true}',
        )
        self.assertEqual(
            oc.strip_thinking_tags("hidden reasoning</think >Final answer"),
            "Final answer",
        )
        self.assertEqual(
            oc.strip_thinking_tags("Final answer<THINK mode=\"deep\">unfinished"),
            "Final answer",
        )
        self.assertEqual(
            oc.strip_thinking_tags("<think>one</think> stray</think>{\"k\": 1}<think>tail"),
            '{"k": 1}',
        )
        self.assertEqual(oc.strip_thinking_tags("<think>only reasoning</think>"), "")

    def test_call_worker_prose_strips_thinking_tags(self) -> None:
        resp = _make_response("<think>drafting hook</think>\nHook line here.", finish_reason="stop")
        with patch.object(oc, "_post_chat", return_value=resp):
            out = oc.call_worker("fast", "Write a hook", expect_json=False)
        self.assertEqual(out["data"], "Hook line here.")


class TestExtractJsonPayload(unittest.TestCase):
    def test_parses_json_with_thinking_tags_and_fences(self) -> None:
        raw = "<think>reasoning</think>\n```json\n{\"title\": \"Test\", \"n\": 1}\n```"
        self.assertEqual(oc.extract_json_payload(raw), {"title": "Test", "n": 1})

    def test_expected_type_dict_rejects_list(self) -> None:
        with self.assertRaises(ValueError):
            oc.extract_json_payload("[1, 2, 3]", expected_type=dict)
        with self.assertRaises(ValueError):
            oc.extract_json_payload("```json\n[{\"a\": 1}]\n```", expected_type=dict)

    def test_expected_type_list_rejects_dict_without_plucking_nested_list(self) -> None:
        with self.assertRaises(ValueError):
            oc.extract_json_payload('{"items": [1, 2, 3]}', expected_type=list)
        with self.assertRaises(ValueError):
            oc.extract_json_payload('Here is result: {"items": [1, 2, 3]}', expected_type=list)

    def test_expected_type_dict_skips_prose_bracket_prefix(self) -> None:
        raw = 'Note [1] gives details:\n{"ok": true}'
        self.assertEqual(oc.extract_json_payload(raw, expected_type=dict), {"ok": True})

    def test_expected_type_none_preserves_backwards_compatibility(self) -> None:
        self.assertEqual(oc.extract_json_payload("[1, 2]", expected_type=None), [1, 2])
        self.assertEqual(oc.extract_json_payload('{"a": 1}'), {"a": 1})


class TestSanitizeErrorText(unittest.TestCase):
    def test_redacts_tokens_bearer_userinfo_and_query_values(self) -> None:
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTYifQ.sig_value_987"
        raw = (
            "Failed with sk-proj-secret12345, rk-live-98765, ghp_abcdef123456, "
            "github_pat_11ABC_def456, "
            f"jwt={jwt}, "
            "Authorization: Bearer super-secret-bearer-token, "
            "url=https://alice:topsecret@api.example.com:8443/v1/chat?api_key=mykey&mode=fast#frag"
        )
        cleaned = oc.sanitize_error_text(raw)
        for secret in (
            "sk-proj-secret12345",
            "rk-live-98765",
            "ghp_abcdef123456",
            "github_pat_11ABC_def456",
            jwt,
            "super-secret-bearer-token",
            "alice",
            "topsecret",
            "mykey",
        ):
            self.assertNotIn(secret, cleaned)
        self.assertIn("https://[REDACTED]@api.example.com:8443/v1/chat?api_key=[REDACTED]&mode=[REDACTED]#frag", cleaned)
        self.assertIn("Bearer [REDACTED]", cleaned)

    def test_preserves_normal_hyphenated_identifiers(self) -> None:
        msg = "task-123 work-456 failed with status 500"
        self.assertEqual(oc.sanitize_error_text(msg), msg)

    def test_http_and_network_errors_do_not_leak_secrets(self) -> None:
        http_err = _make_http_error(
            401,
            '{"error":"Invalid Bearer sk-ant-api03-secretvalue123 at https://u:pw@host.example/v1?key=abc"}',
        )
        formatted = oc._format_http_error(http_err, "test_worker")
        self.assertNotIn("sk-ant-api03-secretvalue123", str(formatted))
        self.assertNotIn("pw", str(formatted))
        self.assertNotIn("key=abc", str(formatted))

        url_err = urllib.error.URLError(
            "connect failed for https://user:secretpass@omni.example.com/v1/chat?token=ghp_secret12345"
        )
        with patch.object(oc, "_post_chat", side_effect=url_err), patch.object(oc.time, "sleep"):
            with self.assertRaises(RuntimeError) as ctx:
                oc.call_worker("fast", "hi", name="net_test")
        err_str = str(ctx.exception)
        self.assertNotIn("secretpass", err_str)
        self.assertNotIn("ghp_secret12345", err_str)
        self.assertNotIn("token=ghp_", err_str)


class TestLoadOmnirouteConfig(unittest.TestCase):
    def test_allows_loopback_http_and_remote_https(self) -> None:
        for url in (
            "http://localhost:20128",
            "http://127.0.0.1:20128/",
            "http://[::1]:20128",
            "https://omniroute.example.com/api",
        ):
            with patch.dict(os.environ, {"ANTHROPIC_BASE_URL": url, "ANTHROPIC_AUTH_TOKEN": "tok"}, clear=True):
                base, tok = oc.load_omniroute_config()
            self.assertEqual(base, url.rstrip("/"))
            self.assertEqual(tok, "tok")

    def test_rejects_non_loopback_http_and_non_http_schemes(self) -> None:
        for bad_url in (
            "http://omniroute.example.com:20128",
            "http://192.168.1.50:20128",
            "http://localhost.evil.com:20128",
            "http://user:supersecret@remote.example.com/v1?k=secret",
            "ftp://localhost:20128",
        ):
            with patch.dict(os.environ, {"ANTHROPIC_BASE_URL": bad_url, "ANTHROPIC_AUTH_TOKEN": "tok"}, clear=True):
                with self.assertRaises(ValueError) as ctx:
                    oc.load_omniroute_config()
                self.assertNotIn("supersecret", str(ctx.exception))

    def test_validates_settings_json_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            claude_dir = home / ".claude"
            claude_dir.mkdir()
            (claude_dir / "settings.json").write_text(
                json.dumps({"env": {"ANTHROPIC_BASE_URL": "http://10.0.0.8:20128", "ANTHROPIC_AUTH_TOKEN": "t"}}),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True), patch.object(Path, "home", return_value=home):
                with self.assertRaises(ValueError):
                    oc.load_omniroute_config()


class TestCallWorkerTruncationAndRetries(unittest.TestCase):
    def test_prose_rejects_truncated_finish_reason(self) -> None:
        for reason in ("length", "MAX_TOKENS", "max_tokens"):
            resp = _make_response("Half written script", finish_reason=reason)
            with patch.object(oc, "_post_chat", return_value=resp):
                with self.assertRaisesRegex(ValueError, "truncated at token limit"):
                    oc.call_worker("fast", "Write script", expect_json=False)

    def test_prose_rejects_empty_or_think_only_content(self) -> None:
        for content in ("", "   ", None, "<think>only reasoning</think>"):
            resp = _make_response(content, finish_reason="stop")
            with patch.object(oc, "_post_chat", return_value=resp):
                with self.assertRaises(ValueError):
                    oc.call_worker("fast", "Write script", expect_json=False)

    def test_json_accepts_complete_json_even_if_finish_reason_length(self) -> None:
        resp = _make_response('{"ok": true}', finish_reason="length")
        with patch.object(oc, "_post_chat", return_value=resp) as post:
            out = oc.call_worker("fast", "Check", expect_json=True)
        self.assertEqual(out["data"], {"ok": True})
        self.assertEqual(post.call_count, 1)

    def test_json_truncation_retries_with_bumped_max_tokens_capped_at_4096(self) -> None:
        seen_max_tokens: list[int] = []
        responses = [
            _make_response('{"partial": "cut', finish_reason="length", prompt_tokens=10, completion_tokens=100),
            _make_response('{"partial": "complete"}', finish_reason="stop", prompt_tokens=10, completion_tokens=120),
        ]

        def fake_post(payload, timeout_s):
            seen_max_tokens.append(payload["max_tokens"])
            return responses[len(seen_max_tokens) - 1]

        with patch.object(oc, "_post_chat", side_effect=fake_post):
            out = oc.call_worker("fast", "Give JSON", max_tokens=3000, parse_retries=1)

        self.assertEqual(out["data"], {"partial": "complete"})
        # 3000 * 1.5 = 4500 -> clamped to 4096
        self.assertEqual(seen_max_tokens, [3000, 4096])
        self.assertEqual(out["usage"]["total_tokens"], 240)

    def test_json_max_tokens_finish_reason_also_bumps_and_retries(self) -> None:
        seen_max_tokens: list[int] = []
        responses = [
            _make_response('{"a":', finish_reason="MAX_TOKENS", prompt_tokens=10, completion_tokens=50),
            _make_response('{"a": 1}', finish_reason="stop", prompt_tokens=10, completion_tokens=60),
        ]

        def fake_post(payload, timeout_s):
            seen_max_tokens.append(payload["max_tokens"])
            return responses[len(seen_max_tokens) - 1]

        with patch.object(oc, "_post_chat", side_effect=fake_post):
            out = oc.call_worker("fast", "Give JSON", max_tokens=400, parse_retries=1)

        self.assertEqual(out["data"], {"a": 1})
        self.assertEqual(seen_max_tokens, [400, 600])

    def test_json_truncation_does_not_bump_max_tokens_beyond_budget(self) -> None:
        seen_max_tokens: list[int] = []
        # Cap $0.008 = 1600 tokens. Attempt 1 max_tokens=800 uses 600 -> 1000 left.
        # Bumped would be 1200 (>1000 left), whereas 800 fits within 1000 left!
        tracker = oc.BudgetTracker(budget_usd_cap=0.008)
        responses = [
            _make_response('{"cut":', finish_reason="length", prompt_tokens=100, completion_tokens=500),
            _make_response('{"cut": false}', finish_reason="stop", prompt_tokens=100, completion_tokens=300),
        ]

        def fake_post(payload, timeout_s):
            seen_max_tokens.append(payload["max_tokens"])
            return responses[len(seen_max_tokens) - 1]

        with patch.object(oc, "_post_chat", side_effect=fake_post):
            out = oc.call_worker("fast", "Give JSON", max_tokens=800, parse_retries=1, budget_tracker=tracker)

        self.assertEqual(out["data"], {"cut": False})
        self.assertEqual(seen_max_tokens, [800, 800])
        self.assertEqual(tracker.spent_tokens, 1000)

    def test_json_wrong_expected_type_retries_then_raises(self) -> None:
        resp_list = _make_response("[1, 2, 3]", finish_reason="stop")
        with patch.object(oc, "_post_chat", return_value=resp_list) as post:
            with self.assertRaises(ValueError):
                oc.call_worker("fast", "Give dict", expected_type=dict, parse_retries=1)
        self.assertEqual(post.call_count, 2)

    def test_response_format_fallback_on_400(self) -> None:
        seen_payloads: list[dict] = []

        def fake_post(payload, timeout_s):
            seen_payloads.append(dict(payload))
            if len(seen_payloads) == 1:
                raise _make_http_error(400, "response_format unsupported")
            return _make_response('{"ok": true}')

        with patch.object(oc, "_post_chat", side_effect=fake_post):
            out = oc.call_worker("fast", "Give JSON")
        self.assertEqual(out["data"], {"ok": True})
        self.assertIn("response_format", seen_payloads[0])
        self.assertNotIn("response_format", seen_payloads[1])

    def test_health_check_backwards_compatible(self) -> None:
        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(
                    {
                        "data": [
                            {"id": "auto/best-fast"},
                            {"id": "gemini-tts"},
                            {"id": "whisper-large"},
                        ]
                    }
                ).encode("utf-8")

        with (
            patch.dict(os.environ, {"ANTHROPIC_BASE_URL": "http://localhost:20128", "ANTHROPIC_AUTH_TOKEN": "t"}, clear=True),
            patch.object(oc.urllib.request, "urlopen", return_value=_FakeResp()),
        ):
            hc = oc.health_check()
        self.assertTrue(hc["ok"])
        self.assertTrue(hc["tiers"]["fast"])
        self.assertEqual(hc["tts_models"], ["gemini-tts"])
        self.assertEqual(hc["whisper_models"], ["whisper-large"])


class TestBudgetTrackerAndParallelWorkers(unittest.TestCase):
    def test_check_budget_backwards_compatible(self) -> None:
        oc.check_budget(0.01, 1999)
        with self.assertRaises(RuntimeError):
            oc.check_budget(0.01, 2000)

    def test_budget_tracker_reserve_settle_tier_rates_and_on_usage(self) -> None:
        events: list[dict] = []
        tracker = oc.BudgetTracker(
            budget_usd_cap=0.02,
            spent_tokens_so_far=0,
            tier_rates={"fast": 0.002, "reasoning": 0.01},
            on_usage=events.append,
        )
        # fast rate = 0.002/1k -> 1000 tokens = $0.002
        tracker.reserve(1000, tier="fast")
        self.assertEqual(tracker.reserved_tokens, 1000)
        tracker.settle(500, tier="fast", name="w1")
        self.assertEqual(tracker.reserved_tokens, 0)
        self.assertEqual(tracker.spent_tokens, 500)
        self.assertAlmostEqual(tracker.spent_usd, 0.001, places=6)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["name"], "w1")
        # reasoning rate = 0.01/1k -> remaining $0.019 -> 2000 tokens ($0.020) exceeds cap!
        with self.assertRaises(RuntimeError):
            tracker.reserve(2000, tier="reasoning")

    def test_budget_tracker_thread_safety_under_concurrent_reservations(self) -> None:
        # Cap $0.01 = 2000 tokens at default 0.005/1k. 10 threads each try to reserve 500 tokens.
        tracker = oc.BudgetTracker(budget_usd_cap=0.01)
        barrier = threading.Barrier(10)
        successes: list[int] = []
        failures: list[Exception] = []
        lock = threading.Lock()

        def worker() -> None:
            barrier.wait()
            try:
                res = tracker.reserve(500)
                time.sleep(0.01)
                tracker.settle(500, reserved_tokens=res)
                with lock:
                    successes.append(res)
            except RuntimeError as exc:
                with lock:
                    failures.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(successes), 4)
        self.assertEqual(len(failures), 6)
        self.assertLessEqual(tracker.spent_usd, 0.01 + 1e-9)

    def test_run_workers_parallel_prevents_parallel_overspend_and_forwards_usage(self) -> None:
        # Cap $0.007 = 1400 tokens. 3 tasks each with max_tokens=600 -> 2 can fit (1200+prompt), 3rd must be blocked.
        tasks = [
            oc.WorkerTask(name=f"t{i}", tier="fast", prompt="short", max_tokens=600)
            for i in range(3)
        ]
        dispatched: list[str] = []
        dispatched_lock = threading.Lock()
        events: list[dict] = []

        def fake_post(payload, timeout_s):
            time.sleep(0.02)
            with dispatched_lock:
                dispatched.append(payload["messages"][1]["content"])
            return _make_response('{"ok": true}', prompt_tokens=10, completion_tokens=100, total_tokens=110)

        with patch.object(oc, "_post_chat", side_effect=fake_post):
            with self.assertRaises(RuntimeError) as ctx:
                oc.run_workers_parallel(
                    tasks,
                    max_workers=3,
                    budget_usd_cap=0.007,
                    spent_tokens_so_far=0,
                    on_usage=events.append,
                )

        self.assertIn("Parallel workers failed", str(ctx.exception))
        # At most 2 tasks could reserve within 1400 tokens; 3rd task was blocked before hitting _post_chat.
        self.assertLessEqual(len(dispatched), 2)
        self.assertEqual(len(events), len(dispatched))

    def test_run_workers_parallel_success_and_summarize_usage(self) -> None:
        tasks = [
            oc.WorkerTask(name="a", tier="fast", prompt="p1", max_tokens=300),
            oc.WorkerTask(name="b", tier="coding", prompt="p2", max_tokens=300),
        ]
        events: list[dict] = []
        with patch.object(oc, "_post_chat", return_value=_make_response('{"ok": true}', prompt_tokens=10, completion_tokens=20)):
            res = oc.run_workers_parallel(tasks, max_workers=2, budget_usd_cap=0.5, on_usage=events.append)
        self.assertEqual(set(res.keys()), {"a", "b"})
        self.assertEqual(len(events), 2)
        summary = oc.summarize_usage(list(res.values()))
        self.assertEqual(summary["total_tokens"], 60)

    def test_budget_tracker_releases_reservation_on_http_error(self) -> None:
        tracker = oc.BudgetTracker(budget_usd_cap=0.01)
        err = _make_http_error(403, "forbidden")
        with patch.object(oc, "_post_chat", side_effect=err):
            with self.assertRaises(RuntimeError):
                oc.call_worker("fast", "hi", max_tokens=400, budget_tracker=tracker)
        self.assertEqual(tracker.reserved_tokens, 0)
        self.assertEqual(tracker.spent_tokens, 0)

    def test_budget_tracker_settle_inherits_reserved_tier(self) -> None:
        tracker = oc.BudgetTracker(budget_usd_cap=0.05, tier_rates={"reasoning": 0.01})
        tracker.reserve(1000, tier="reasoning")
        evt = tracker.settle(500)
        self.assertEqual(evt["tier"], "reasoning")
        self.assertAlmostEqual(tracker.spent_usd, 0.005, places=6)
        self.assertEqual(tracker.reserved_tokens, 0)


class TestNormalizeHashtags(unittest.TestCase):
    def test_normalizes_dedupes_and_clamps_unicode_and_combining_marks(self) -> None:
        self.assertEqual(
            oc.normalize_hashtags(["#Python", "python", "#YouTube Shorts", "@bad!tag", "#☕️", "#1️⃣", "#1"], max_count=8),
            ["#Python", "#YouTubeShorts", "#badtag", "#1"],
        )
        self.assertEqual(
            oc.normalize_hashtags("#旅行，#美食、#日常；#東京#グルメ", max_count=5),
            ["#旅行", "#美食", "#日常", "#東京", "#グルメ"],
        )
        # Hindi, Bengali, Tamil, Thai, NFD Vietnamese, CJK IVS
        nfd_vn = unicodedata.normalize("NFD", "#việtnam")
        tags = oc.normalize_hashtags(["#भारत", "#বাংলা", "#தமிழ்", "#ท่องเที่ยว", nfd_vn, "#邊\ufe00"], max_count=8)
        self.assertEqual(tags, ["#भारत", "#বাংলা", "#தமிழ்", "#ท่องเที่ยว", nfd_vn, "#邊\ufe00"])

    def test_drops_orphan_marks_and_emoji_selectors_without_consuming_slots(self) -> None:
        self.assertEqual(
            oc.normalize_hashtags(["#☕️", "#\u0301", "#coffee☕️", "#coffee", "#Travel", "#Shorts"], max_count=3),
            ["#coffee", "#Travel", "#Shorts"],
        )
        self.assertEqual(oc.normalize_hashtags(["#a", "#b"], max_count=0), [])


class TestLoggingHooks(unittest.TestCase):
    def test_logs_retries_fallback_and_errors_without_leaking_secrets(self) -> None:
        calls = {"n": 0}

        def fake_post(payload, timeout_s):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _make_http_error(503, "upstream busy sk-secret123456")
            if calls["n"] == 2:
                raise _make_http_error(400, "bad response_format Bearer secret_tok_999")
            if calls["n"] == 3:
                return _make_response('{"cut":', finish_reason="length")
            return _make_response('{"cut": "fixed"}', finish_reason="stop")

        with patch.object(oc, "_post_chat", side_effect=fake_post), patch.object(oc.time, "sleep"):
            with self.assertLogs("omniroute_client", level="WARNING") as logs:
                out = oc.call_worker("fast", "SECRET_BODY_DO_NOT_LOG", max_tokens=400, parse_retries=1, name="log_test")

        self.assertEqual(out["data"], {"cut": "fixed"})
        joined = "\n".join(logs.output)
        self.assertIn("http_retry", joined)
        self.assertIn("response_format_fallback", joined)
        self.assertIn("parse_retry", joined)
        self.assertNotIn("sk-secret123456", joined)
        self.assertNotIn("secret_tok_999", joined)
        self.assertNotIn("SECRET_BODY_DO_NOT_LOG", joined)


class TestOmnirouteSandbox(unittest.TestCase):
    def test_env_allowlist_and_stdin_prompt_and_utf8_encoding(self) -> None:
        captured: dict = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"type": "result", "is_error": False, "result": "ok"}),
                stderr="",
            )

        dirty_env = {
            "PATH": "/usr/bin",
            "HOME": "/tmp/home",
            "LANG": "en_US.UTF-8",
            "LC_ALL": "en_US.UTF-8",
            "TERM": "xterm-256color",
            "TMPDIR": "/tmp",
            "CLAUDE_CODE_OAUTH_TOKEN": "oauth-123",
            "ANTHROPIC_BASE_URL": "http://localhost:20128",
            "ANTHROPIC_AUTH_TOKEN": "omni-tok",
            "ELEVENLABS_API_KEY": "el-must-not-leak",
            "OPENAI_API_KEY": "sk-must-not-leak",
            "AWS_SECRET_ACCESS_KEY": "aws-must-not-leak",
        }

        with (
            patch.dict(os.environ, dirty_env, clear=True),
            patch.object(osb.subprocess, "run", side_effect=fake_run),
        ):
            out = osb.run_worker("fast", "Huge prompt\nwith newlines 🚀")

        self.assertEqual(out["result"], "ok")
        cmd = captured["cmd"]
        kwargs = captured["kwargs"]
        # Prompt must NOT be in argv after -p
        self.assertIn("-p", cmd)
        self.assertNotIn("Huge prompt\nwith newlines 🚀", cmd)
        self.assertEqual(kwargs["input"], "Huge prompt\nwith newlines 🚀")
        self.assertEqual(kwargs["encoding"], "utf-8")
        self.assertEqual(kwargs["errors"], "replace")
        env = kwargs["env"]
        self.assertNotIn("ELEVENLABS_API_KEY", env)
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("AWS_SECRET_ACCESS_KEY", env)
        self.assertEqual(env["CLAUDE_CODE_OAUTH_TOKEN"], "oauth-123")
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "http://localhost:20128")
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "omni-tok")
        self.assertEqual(env["ANTHROPIC_API_KEY"], "omni-tok")
        self.assertEqual(env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"], "1")

    def test_parses_json_is_error_even_on_nonzero_exit_and_zero_exit(self) -> None:
        # Case 1: non-zero exit with structured JSON is_error + readable result
        proc_nonzero_json = subprocess.CompletedProcess(
            ["claude"],
            1,
            stdout=json.dumps({"type": "result", "is_error": True, "result": "Subscription quota exhausted"}),
            stderr="",
        )
        with (
            patch.dict(os.environ, {"ANTHROPIC_BASE_URL": "http://localhost:20128", "ANTHROPIC_AUTH_TOKEN": "t"}, clear=True),
            patch.object(osb.subprocess, "run", return_value=proc_nonzero_json),
        ):
            with self.assertRaisesRegex(RuntimeError, "Subscription quota exhausted"):
                osb.run_worker("fast", "hello")

        # Case 2: zero exit with is_error=True
        proc_zero_is_error = subprocess.CompletedProcess(
            ["claude"],
            0,
            stdout=json.dumps({"type": "result", "is_error": True, "result": "Authentication required"}),
            stderr="",
        )
        with (
            patch.dict(os.environ, {"ANTHROPIC_BASE_URL": "http://localhost:20128", "ANTHROPIC_AUTH_TOKEN": "t"}, clear=True),
            patch.object(osb.subprocess, "run", return_value=proc_zero_is_error),
        ):
            with self.assertRaisesRegex(RuntimeError, "Authentication required"):
                osb.run_worker("fast", "hello")

    def test_sandbox_load_omniroute_config_rejects_non_loopback_http(self) -> None:
        with patch.dict(os.environ, {"ANTHROPIC_BASE_URL": "http://remote.example.com:20128", "ANTHROPIC_AUTH_TOKEN": "t"}, clear=True):
            with self.assertRaises(ValueError):
                osb.load_omniroute_config()

    def test_sandbox_nonzero_non_json_stderr_sanitizes_secrets(self) -> None:
        proc = subprocess.CompletedProcess(
            ["claude"],
            2,
            stdout="",
            stderr="fatal error connecting with Bearer sk-ant-secret123456",
        )
        with (
            patch.dict(os.environ, {"ANTHROPIC_BASE_URL": "http://localhost:20128", "ANTHROPIC_AUTH_TOKEN": "t"}, clear=True),
            patch.object(osb.subprocess, "run", return_value=proc),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                osb.run_worker("fast", "hello")
        self.assertNotIn("sk-ant-secret123456", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
