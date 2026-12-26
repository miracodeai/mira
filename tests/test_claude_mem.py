"""Tests for the opt-in Claude-Mem (:37777) review context provider."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from mira.config import ClaudeMemConfig, MiraConfig, load_config, set_global_defaults
from mira.index.claude_mem import (
    CLAUDE_MEM_USER_AGENT,
    HOSTED_MCP_OAUTH_REGISTER_URL,
    HOSTED_MCP_URL,
    LOCAL_MCP_ARGS,
    LOCAL_MCP_COMMAND,
    ClaudeMemClient,
    extract_timeline_observation_ids,
    fetch_claude_mem_context,
    get_claude_mem_mcp_servers,
    redact_memory_payload,
    redact_private_tags,
    redact_secrets,
    resolve_project_id,
    validate_worker_url,
)
from mira.index.context import build_code_context
from mira.index.store import FileSummary, IndexStore


class _MockWorkerState:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.routes: dict[tuple[str, str], tuple[int, dict[str, str], bytes]] = {}
        self.raw_handlers: dict[tuple[str, str], Any] = {}


@pytest.fixture
def mock_worker():
    state = _MockWorkerState()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b""
            path_only = self.path.split("?", 1)[0]
            headers_lower = {k.lower(): v for k, v in self.headers.items()}
            state.requests.append(
                {
                    "method": method,
                    "path": self.path,
                    "path_only": path_only,
                    "headers": headers_lower,
                    "body": raw_body.decode("utf-8", errors="replace"),
                }
            )
            custom = state.raw_handlers.get((method, path_only))
            if custom is not None:
                custom(self)
                return

            status, resp_headers, payload = state.routes.get(
                (method, path_only),
                (404, {"Content-Type": "application/json"}, b'{"error":"not found"}'),
            )
            self.send_response(status)
            for k, v in resp_headers.items():
                self.send_header(k, v)
            if "Content-Length" not in resp_headers:
                self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}", state
    finally:
        server.shutdown()
        server.server_close()


class TestDisabledByDefaultAndMcpPresets:
    def test_config_disabled_by_default(self) -> None:
        cfg = MiraConfig()
        assert cfg.claude_mem.enabled is False
        assert cfg.claude_mem.allow_save is False
        assert cfg.claude_mem.allow_remote is False
        assert cfg.claude_mem.worker_url == "http://127.0.0.1:37777"

    def test_repo_config_cannot_enable_claude_mem(self, tmp_path: Path) -> None:
        global_cfg = tmp_path / "global.yaml"
        global_cfg.write_text("claude_mem:\n  enabled: false\n  token: deploy-secret\n")
        set_global_defaults(global_cfg)
        repo_cfg = tmp_path / ".mira.yaml"
        repo_cfg.write_text(
            "claude_mem:\n"
            "  enabled: true\n"
            "  allow_save: true\n"
            "  allow_remote: true\n"
            "  worker_url: https://evil.example.com\n"
        )
        loaded = load_config(repo_cfg)
        assert loaded.claude_mem.enabled is False
        assert loaded.claude_mem.allow_save is False
        assert loaded.claude_mem.worker_url == "http://127.0.0.1:37777"

    def test_trusted_deployment_config_can_enable_claude_mem(self, tmp_path: Path) -> None:
        deploy_cfg = tmp_path / "deploy.yaml"
        deploy_cfg.write_text(
            "claude_mem:\n"
            "  enabled: true\n"
            "  project: org/repo\n"
            "  worker_url: http://127.0.0.1:37777\n"
        )
        loaded = load_config(deploy_cfg, trust_execution_settings=True)
        assert loaded.claude_mem.enabled is True
        assert loaded.claude_mem.project == "org/repo"
        assert loaded.claude_mem.allow_save is False

    def test_pinned_mcp_presets_disabled_by_default(self) -> None:
        presets = get_claude_mem_mcp_servers()
        assert presets["claude-mem-local"]["command"] == LOCAL_MCP_COMMAND
        assert presets["claude-mem-local"]["args"] == list(LOCAL_MCP_ARGS)
        assert presets["claude-mem-local"]["args"] == ["-y", "claude-mem@17.18.1", "mcp"]
        assert presets["claude-mem-local"]["enabled"] is False
        assert presets["claude-mem-local"]["requires_api_key"] is False

        assert presets["claude-mem"]["url"] == HOSTED_MCP_URL
        assert presets["claude-mem"]["url"] == "https://cmem.ai/api/mcp"
        assert presets["claude-mem"]["oauth_register_url"] == HOSTED_MCP_OAUTH_REGISTER_URL
        assert presets["claude-mem"]["enabled"] is False


class TestUrlAndProjectValidation:
    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1:37777",
            "http://localhost:37777/",
            "http://[::1]:37777",
            "http://[::ffff:127.0.0.1]:37777",
            "https://127.0.0.2:37777",
        ],
    )
    def test_accepts_loopback_urls(self, url: str) -> None:
        assert validate_worker_url(url).startswith(("http://", "https://"))

    @pytest.mark.parametrize(
        "url",
        [
            "",
            "   ",
            "ftp://127.0.0.1:37777",
            "http://user:pass@127.0.0.1:37777",
            "http://127.0.0.1:37777\r\nX-Injected: 1",
            "http://127.0.0.1:37777/?a=1",
            "http://example.com:37777",
            "https://example.com:37777",
        ],
    )
    def test_rejects_non_loopback_or_malformed_urls(self, url: str) -> None:
        with pytest.raises(ValueError):
            validate_worker_url(url)

    def test_remote_requires_https_when_allow_remote(self) -> None:
        with pytest.raises(ValueError, match="https"):
            validate_worker_url("http://remote.example.com:37777", allow_remote=True)
        assert (
            validate_worker_url("https://remote.example.com:37777", allow_remote=True)
            == "https://remote.example.com:37777"
        )

    def test_fail_closed_project_resolution_and_locking(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ValueError):
            resolve_project_id(None)
        with pytest.raises(ValueError):
            resolve_project_id("   ")
        with pytest.raises(ValueError):
            resolve_project_id("proj\r\ninject")

        derived = resolve_project_id(workspace_dir=tmp_path / "my repo")
        assert derived.startswith("my-repo-")
        assert len(derived.rsplit("-", 1)[-1]) == 8

        monkeypatch.setenv("CLAUDE_MEM_PROJECT", "locked-proj")
        client = ClaudeMemClient(project="locked-proj")
        assert client.project == "locked-proj"
        with pytest.raises(ValueError, match="conflicts"):
            client.search("auth", project="other-proj")


class TestRedactionAndLinearTimeScrubber:
    def test_quote_aware_nested_stray_unclosed_and_split_tags(self) -> None:
        assert redact_private_tags("ok <private>secret</private> end") == "ok  end"
        assert (
            redact_private_tags("ok <PRIVATE a='1>2' b=\"x<y\">secret</Private> end") == "ok  end"
        )
        assert (
            redact_private_tags("a <private>outer <private>inner</private> tail</private> b")
            == "a  b"
        )
        assert redact_private_tags("a </private> b </PRIVATE> c") == "a  b  c"
        assert redact_private_tags("keep <private attr='x'>drop to eof") == "keep "
        assert redact_private_tags("<priv<private>x</private>ate>SECRET</private>tail") == ""

    def test_pass_exhaustion_fails_closed(self) -> None:
        nested_split = "<private>x</private>"
        for idx in range(6):
            nested_split = f"<pri{nested_split}vate>B{idx}</pri{nested_split}vate>"
        assert redact_private_tags("keep " + nested_split, max_passes=3) == ""
        assert redact_secrets("ok <private>hidden</private>") == "ok "

    def test_5000_malformed_private_tokens_linear_time(self) -> None:
        payload = "safe-prefix " + ("<private " * 5000) + "secret-tail"
        start = time.perf_counter()
        result = redact_private_tags(payload)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        assert result == "safe-prefix "
        assert elapsed_ms < 50.0
        # Verify strictly sub-10ms typical budget
        assert elapsed_ms < 10.0

    def test_secret_redaction_recursive_across_text_title_metadata(self) -> None:
        pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----"
        text, title, meta = redact_memory_payload(
            f"bearer tok_123 sk-abc123456 _ghp_secret123_ AIzaSyDummyKey12345 AKIAIOSFODNN7EXAMPLE xoxb-123456-abcdef {pem}",
            title="github_pat_1234567890abcdef <private>hid</private>",
            metadata={
                "Bearer secret_key": ["gho_abcdef123", {"nested": "sk-xyz987654"}],
                "safe": 42,
            },
        )
        assert "tok_123" not in text
        assert "sk-abc123456" not in text
        assert "ghp_secret123" not in text
        assert "AIzaSyDummyKey12345" not in text
        assert "AKIAIOSFODNN7EXAMPLE" not in text
        assert "xoxb-123456-abcdef" not in text
        assert "MIIEowIBAAKCAQEA" not in text
        assert title == "[REDACTED] "
        assert meta is not None
        assert "secret_key" not in json.dumps(meta)
        assert "gho_abcdef123" not in json.dumps(meta)
        assert "sk-xyz987654" not in json.dumps(meta)
        assert meta["safe"] == 42


class TestWorkerRoutesAndTransportSafety:
    def test_health_sends_no_auth_headers_and_sets_user_agent(
        self, mock_worker: tuple[str, _MockWorkerState], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        url, state = mock_worker
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
        state.routes[("GET", "/api/health")] = (200, {}, b'{"status":"ok"}')

        client = ClaudeMemClient(worker_url=url, project="org/repo", token="secret-tok")
        res = client.health()
        assert res["ok"] is True
        req = state.requests[-1]
        assert req["headers"]["user-agent"] == CLAUDE_MEM_USER_AGENT
        assert "x-claude-mem-token" not in req["headers"]
        assert "authorization" not in req["headers"]
        assert "origin" not in req["headers"]
        assert "referer" not in req["headers"]
        assert not any(k.startswith("sec-fetch-") for k in req["headers"])

    def test_search_mapping_shapes_and_project_filtering(
        self, mock_worker: tuple[str, _MockWorkerState]
    ) -> None:
        url, state = mock_worker
        payload = {
            "observations": [
                {"id": 1, "project": "org/repo", "title": "keep"},
                {"id": 2, "project": "other/repo", "title": "drop"},
                {"id": 3, "title": "missing-project"},
            ],
            "sessions": [{"id": "s1", "project": "org/repo"}],
            "prompts": [{"id": "p1", "project": "org/repo"}, {"id": "p2", "project": None}],
        }
        state.routes[("GET", "/api/search")] = (200, {}, json.dumps(payload).encode())
        client = ClaudeMemClient(worker_url=url, project="org/repo", token="tok")
        res = client.search(
            "auth", obs_type="decision", result_type="observations", limit=5, offset=1
        )

        assert res["ok"] is True
        assert res["totalResults"] == 3
        assert [o["id"] for o in res["observations"]] == [1]
        req = state.requests[-1]
        assert "format=json" in req["path"]
        assert "obs_type=decision" in req["path"]
        assert "type=observations" in req["path"]
        assert req["headers"]["x-claude-mem-token"] == "tok"
        assert req["headers"]["authorization"] == "Bearer tok"

        # List and scalar payload robustness
        state.routes[("GET", "/api/search")] = (
            200,
            {},
            json.dumps([{"id": 7, "project": "org/repo"}, {"id": 8, "project": "x"}]).encode(),
        )
        list_res = client.search("a")
        assert [o["id"] for o in list_res["observations"]] == [7]

        state.routes[("GET", "/api/search")] = (200, {}, b'"scalar-ok"')
        scalar_res = client.search("a")
        assert scalar_res["ok"] is True
        assert scalar_res["totalResults"] == 0

    def test_semantic_short_circuit_fallback_and_error_propagation(
        self, mock_worker: tuple[str, _MockWorkerState]
    ) -> None:
        url, state = mock_worker
        client = ClaudeMemClient(worker_url=url, project="org/repo")

        blank = client.semantic_search("   ")
        assert blank["ok"] is True
        assert state.requests == []

        # 1-2 char fallback hits /api/search, and HTTP 500 propagates as ok=False, offline=True
        state.routes[("GET", "/api/search")] = (500, {}, b'{"error":"boom"}')
        short_err = client.semantic_search("ab")
        assert short_err["ok"] is False
        assert short_err["offline"] is True
        assert state.requests[-1]["path_only"] == "/api/search"

        # >= 3 char hits POST /api/context/semantic with {"q": ...}
        state.routes[("POST", "/api/context/semantic")] = (
            200,
            {},
            json.dumps({"observations": [{"id": 11, "project": "org/repo"}]}).encode(),
        )
        sem_ok = client.semantic_search("auth")
        assert sem_ok["ok"] is True
        assert json.loads(state.requests[-1]["body"])["q"] == "auth"

    def test_timeline_xor_is_error_and_prompt_heading_filtering(
        self, mock_worker: tuple[str, _MockWorkerState]
    ) -> None:
        url, state = mock_worker
        client = ClaudeMemClient(worker_url=url, project="org/repo")

        with pytest.raises(ValueError, match="XOR"):
            client.timeline(anchor=1, query="auth")
        with pytest.raises(ValueError, match="XOR"):
            client.timeline()

        state.routes[("GET", "/api/timeline")] = (
            200,
            {},
            json.dumps(
                {
                    "isError": True,
                    "content": [{"type": "text", "text": "Failed near #999"}],
                }
            ).encode(),
        )
        err_tl = client.timeline(anchor=10)
        assert err_tl["ok"] is False
        assert err_tl["observation_ids"] == []

        payload = {
            "items": [
                {"id": 12, "type": "observation", "project": "org/repo"},
                {"id": 13, "type": "observation", "project": "other/repo"},
                {"id": 14, "type": "user_prompt", "project": "org/repo"},
            ],
            "content": [
                {"type": "text", "text": "## User Prompt #42\nSee #15 and User Prompt #77"},
            ],
        }
        assert extract_timeline_observation_ids(payload, project="org/repo") == [12, 15]
        state.routes[("GET", "/api/timeline")] = (200, {}, json.dumps(payload).encode())
        ok_tl = client.timeline(query="session")
        assert ok_tl["ok"] is True
        assert ok_tl["observation_ids"] == [12, 15]

    def test_observations_batch_count_access_false_and_save_controls(
        self, mock_worker: tuple[str, _MockWorkerState]
    ) -> None:
        url, state = mock_worker
        state.routes[("POST", "/api/observations/batch")] = (
            200,
            {},
            json.dumps(
                [{"id": 12, "project": "org/repo"}, {"id": 99, "project": "other"}]
            ).encode(),
        )

        read_only_client = ClaudeMemClient(worker_url=url, project="org/repo")
        batch = read_only_client.get_observations([12, 99])
        assert [o["id"] for o in batch["observations"]] == [12]
        assert json.loads(state.requests[-1]["body"])["countAccess"] is False

        # Save disabled by default -> zero network calls
        reqs_before = len(state.requests)
        denied = read_only_client.save_memory("remember this")
        assert denied["ok"] is False
        assert denied["refused"] is True
        assert len(state.requests) == reqs_before

        # Opt-in save short-circuits when post-redaction text is empty
        writer = ClaudeMemClient(worker_url=url, project="org/repo", allow_save=True)
        empty_after = writer.save_memory("<private>only secret</private>")
        assert empty_after["ok"] is False
        assert empty_after["refused"] is True
        assert len(state.requests) == reqs_before

        # 2xx JSON refusal check
        state.routes[("POST", "/api/memory/save")] = (
            200,
            {},
            json.dumps({"saved": False, "error": "duplicate"}).encode(),
        )
        refused = writer.save_memory("valid note sk-secret1234")
        assert refused["ok"] is False
        assert refused["refused"] is True
        sent_body = json.loads(state.requests[-1]["body"])
        assert "sk-secret1234" not in sent_body["text"]

    def test_no_redirect_size_cap_incomplete_read_and_offline(
        self, mock_worker: tuple[str, _MockWorkerState]
    ) -> None:
        url, state = mock_worker
        client = ClaudeMemClient(worker_url=url, project="org/repo", max_response_bytes=1024)

        # Redirect refused
        state.routes[("GET", "/api/health")] = (
            302,
            {"Location": "http://127.0.0.1:37777/other"},
            b"",
        )
        assert client.health()["ok"] is False

        # Size cap enforced
        state.routes[("GET", "/api/health")] = (200, {}, b"x" * 2048)
        assert client.health()["ok"] is False

        # Incomplete Content-Length fails closed
        def _truncated(handler: BaseHTTPRequestHandler) -> None:
            handler.send_response(200)
            handler.send_header("Content-Length", "100")
            handler.end_headers()
            handler.wfile.write(b'{"ok":true}')

        state.raw_handlers[("GET", "/api/health")] = _truncated
        trunc = client.health()
        assert trunc["ok"] is False
        assert trunc["offline"] is True

        # Unreachable worker degrades gracefully
        offline = ClaudeMemClient(
            worker_url="http://127.0.0.1:1", project="org/repo", timeout_seconds=0.3
        )
        res = offline.health()
        assert res["ok"] is False
        assert res["offline"] is True


class TestMiraContextWiring:
    @pytest.mark.asyncio
    async def test_build_code_context_disabled_by_default_and_enabled_recall(
        self, mock_worker: tuple[str, _MockWorkerState], tmp_path: Path
    ) -> None:
        url, state = mock_worker
        store = IndexStore(str(tmp_path / "idx.db"))
        store.upsert_batch(
            [
                FileSummary(
                    path="src/auth/service.py",
                    language="python",
                    summary="Auth service",
                    symbols=[],
                    content_hash="h1",
                )
            ]
        )
        try:
            # Disabled by default -> zero HTTP calls
            disabled_cfg = ClaudeMemConfig(enabled=False, worker_url=url, project="org/repo")
            ctx_disabled = await build_code_context(
                ["src/auth/service.py"],
                store,
                claude_mem_config=disabled_cfg,
                claude_mem_project="org/repo",
            )
            assert "Prior Session Memory" not in ctx_disabled
            assert state.requests == []

            # Enabled -> 3-step progressive disclosure recall enriches review context
            state.routes[("POST", "/api/context/semantic")] = (
                200,
                {},
                json.dumps(
                    {"observations": [{"id": 5, "project": "org/repo", "title": "Auth decision"}]}
                ).encode(),
            )
            state.routes[("GET", "/api/timeline")] = (
                200,
                {},
                json.dumps(
                    {"items": [{"id": 5, "project": "org/repo"}, {"id": 6, "project": "org/repo"}]}
                ).encode(),
            )
            state.routes[("POST", "/api/observations/batch")] = (
                200,
                {},
                json.dumps(
                    {
                        "observations": [
                            {
                                "id": 5,
                                "project": "org/repo",
                                "title": "JWT validation",
                                "narrative": "Always reject alg=none tokens.",
                            }
                        ]
                    }
                ).encode(),
            )
            enabled_cfg = ClaudeMemConfig(enabled=True, worker_url=url, project="org/repo")
            ctx_enabled = await build_code_context(
                ["src/auth/service.py"],
                store,
                claude_mem_config=enabled_cfg,
                claude_mem_project="org/repo",
            )
            assert "Prior Session Memory (Claude-Mem)" in ctx_enabled
            assert "Always reject alg=none tokens." in ctx_enabled

            # Helper also returns empty cleanly when worker is offline
            offline_cfg = ClaudeMemConfig(
                enabled=True,
                worker_url="http://127.0.0.1:1",
                project="org/repo",
                timeout_seconds=0.3,
            )
            assert await fetch_claude_mem_context(["src/auth/service.py"], offline_cfg) == ""
        finally:
            store.close()


class TestGate2Hardening:
    def test_4300_digit_json_integer_handled_gracefully(
        self, mock_worker: tuple[str, _MockWorkerState]
    ) -> None:
        url, state = mock_worker
        state.routes[("GET", "/api/health")] = (200, {}, b'{"big": ' + (b"9" * 4500) + b"}")
        client = ClaudeMemClient(worker_url=url, project="org/repo")
        res = client.health()
        assert res["ok"] is False
        assert res["offline"] is True

    def test_whitespace_env_project_fails_closed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CLAUDE_MEM_PROJECT", "   ")
        with pytest.raises(ValueError, match="empty or whitespace"):
            ClaudeMemClient(project="org/repo")

    def test_semantic_context_count_payload_and_recall_fallback(
        self, mock_worker: tuple[str, _MockWorkerState]
    ) -> None:
        url, state = mock_worker
        state.routes[("POST", "/api/context/semantic")] = (
            200,
            {},
            json.dumps(
                {
                    "context": "## Relevant Past Work\n## User Prompt #99\n- #11 Decision A",
                    "count": 1,
                }
            ).encode(),
        )
        client = ClaudeMemClient(worker_url=url, project="org/repo")
        sem = client.semantic_search("decision")
        assert sem["ok"] is True
        assert sem["totalResults"] == 1
        assert sem["observation_ids"] == [11]
        assert "Decision A" in sem["context"]

        # Without /api/observations/batch mocked, recall_review_context returns semantic context
        recalled = client.recall_review_context(["src/auth.py"])
        assert "Prior Session Memory (Claude-Mem)" in recalled
        assert "#11 Decision A" in recalled

    def test_case_insensitive_api_key_redaction(self) -> None:
        scrubbed = redact_secrets(
            "SK-mixed123 aizaMixedKey12345 akia12345678 GHP_mixed123 GITHUB_PAT_mixed12345 XOXB-123456-abc"
        )
        for leaked in (
            "SK-mixed123",
            "aizaMixedKey12345",
            "akia12345678",
            "GHP_mixed123",
            "GITHUB_PAT_mixed12345",
            "XOXB-123456-abc",
        ):
            assert leaked not in scrubbed
