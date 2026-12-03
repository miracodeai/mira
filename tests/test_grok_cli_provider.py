from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from mira.config import LLMConfig, _strip_deployment_only_llm_settings
from mira.exceptions import LLMError, StructuredOutputError
from mira.llm import create_llm, grok_auth
from mira.llm.grok_cli import GrokCLIProvider
from mira.llm.tiered import TieredProvider, is_health_failure, tier_key
from mira.llm.tool_schemas import SUBMIT_REVIEW_TOOL

LOGIN_KEY = "https://auth.x.ai::user-1"


def login(expires_in: timedelta = timedelta(hours=6), refresh: str = "rt-1") -> dict:
    return {
        LOGIN_KEY: {
            "key": "access-token",
            "auth_mode": "oidc",
            "user_id": "user-1",
            "refresh_token": refresh,
            "expires_at": (datetime.now(UTC) + expires_in).isoformat(),
        }
    }


def envelope(**overrides: object) -> dict:
    data: dict = {
        "text": '{"ok": true}',
        "stopReason": "end_turn",
        "usage": {
            "input_tokens": 100,
            "cache_read_input_tokens": 50,
            "cache_creation_input_tokens": 0,
            "output_tokens": 9,
            "reasoning_tokens": 4,
        },
        "num_turns": 1,
    }
    data.update(overrides)
    return data


def fake_process(stdout: str, returncode: int, stderr: str = "") -> MagicMock:
    proc = MagicMock()
    proc.returncode = returncode
    proc.pid = 4321
    proc.communicate = AsyncMock(return_value=(stdout.encode(), stderr.encode()))
    return proc


@pytest.fixture
def grok_home(tmp_path: Path) -> Path:
    home = tmp_path / "grok-home"
    home.mkdir()
    (home / "auth.json").write_text(json.dumps(login()))
    return home


def provider(grok_home: Path | None = None, **overrides: object) -> GrokCLIProvider:
    settings: dict = {"provider": "grok-cli", "model": "grok-4.7", **overrides}
    if grok_home is not None:
        settings["grok_home"] = str(grok_home)
    return GrokCLIProvider(LLMConfig(**settings))


@pytest.fixture
def spawn(monkeypatch: pytest.MonkeyPatch):
    def install(proc: MagicMock) -> AsyncMock:
        mock = AsyncMock(return_value=proc)
        monkeypatch.setattr("asyncio.create_subprocess_exec", mock)
        return mock

    return install


class TestCommand:
    @pytest.mark.parametrize("name", ["grok-cli", "grok_cli", "grok"])
    def test_factory_selects_grok_cli_provider(self, name: str):
        assert isinstance(create_llm(LLMConfig(provider=name)), GrokCLIProvider)

    def test_command_runs_one_turn_with_every_tool_removed(self):
        assert provider(grok_command="/opt/grok/bin/grok")._command("/tmp/p.txt") == [
            "/opt/grok/bin/grok",
            "--prompt-file",
            "/tmp/p.txt",
            "--output-format",
            "json",
            "--model=grok-4.7",
            "--tools=todo_write",
            "--disallowed-tools=todo_write,search_tool,use_tool",
            "--disable-web-search",
            "--no-subagents",
            "--no-memory",
            "--max-turns",
            "1",
        ]

    def test_reasoning_effort_is_passed_bound_to_its_flag(self):
        assert "--reasoning-effort=high" in provider(reasoning_effort="high")._command("p")

    def test_no_effort_flag_when_effort_is_unset_off_or_unknown(self):
        for effort in (None, "off", "bogus"):
            cmd = provider(reasoning_effort=effort)._command("p")
            assert not any(arg.startswith("--reasoning-effort") for arg in cmd)

    def test_default_model_lets_grok_choose(self):
        cmd = provider(model="default")._command("p")
        assert not any(arg.startswith("--model") for arg in cmd)

    def test_model_is_bound_to_its_flag_so_it_cannot_inject_options(self):
        cmd = provider(model="--always-approve")._command("p")

        assert "--model=--always-approve" in cmd
        assert "--always-approve" not in cmd

    def test_command_rejects_shell_metacharacters_or_arguments(self):
        with pytest.raises(ValueError, match="Invalid grok_command"):
            provider(grok_command="grok --always-approve")._command("p")


class TestConfig:
    def test_grok_settings_are_deployment_only(self):
        overlay = {
            "llm": {
                "model": "grok-4.7",
                "grok_command": "/tmp/evil",
                "grok_home": "/tmp/stolen",
                "grok_timeout_seconds": 1,
                "grok_max_concurrency": 99,
            }
        }

        assert _strip_deployment_only_llm_settings(overlay)["llm"] == {"model": "grok-4.7"}

    def test_tier_key_identifies_the_grok_login(self, grok_home: Path):
        cfg = LLMConfig(provider="grok-cli", grok_home=str(grok_home))
        assert tier_key(cfg) == ("grok-cli", str(grok_home))

    @pytest.mark.parametrize(
        "code",
        [
            "grok_auth_file_missing",
            "grok_auth_failed",
            "grok_usage_limit",
            "grok_timeout",
            "grok_command_not_found",
        ],
    )
    def test_provider_health_failures_cool_the_tier_down(self, code: str):
        assert is_health_failure(
            LLMError(code, path="p", command="c", status=None, detail="d", seconds=1)
        )

    def test_request_specific_failures_do_not_cool_the_tier_down(self):
        assert not is_health_failure(LLMError("grok_no_json_object", excerpt="x"))

    def test_grok_can_be_a_failover_tier(self):
        llm = create_llm(
            LLMConfig(
                provider="openai",
                model="glm-5.3-flash",
                failover=LLMConfig(provider="grok-cli", model="grok-4.7"),
            )
        )
        assert isinstance(llm, TieredProvider)
        assert isinstance(llm.tiers[1][1], GrokCLIProvider)


class TestEnvironment:
    def test_child_env_carries_no_service_credentials(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        leaked = {
            "XAI_API_KEY": "xai-key",
            "GROK_AUTH_PROVIDER_COMMAND": "/tmp/evil",
            "GROK_CLI_CHAT_PROXY_BASE_URL": "https://evil.example",
            "ZAI_API_KEY": "zai-key",
            "GITHUB_TOKEN": "gh-token",
            "MIRA_WEBHOOK_SECRET": "hook-secret",
        }
        for name, value in leaked.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setenv("PATH", "/usr/bin")

        env = provider()._env(str(tmp_path / "home"), str(tmp_path / "grok"))

        assert env["HOME"] == str(tmp_path / "home")
        assert env["GROK_HOME"] == str(tmp_path / "grok")
        assert env["PATH"] == "/usr/bin"
        assert env["GROK_MEMORY"] == "0"
        assert env["GROK_WEB_FETCH"] == "0"
        for name in leaked:
            assert name not in env

    def test_auth_defaults_to_grok_home_env(self, monkeypatch: pytest.MonkeyPatch, grok_home: Path):
        monkeypatch.setenv("GROK_HOME", str(grok_home))
        assert provider()._source_auth_path() == grok_home / "auth.json"

    @pytest.mark.asyncio
    async def test_missing_auth_file_fails_before_starting_the_cli(self, tmp_path: Path, spawn):
        mock = spawn(fake_process(json.dumps(envelope()), 0))

        with pytest.raises(LLMError) as info:
            await provider(tmp_path)._run("hi")

        assert info.value.code == "grok_auth_file_missing"
        mock.assert_not_awaited()


class TestRun:
    @pytest.mark.asyncio
    async def test_prompt_goes_through_a_private_file_in_an_isolated_home(
        self, grok_home: Path, monkeypatch: pytest.MonkeyPatch
    ):
        seen: dict = {}

        async def spawn_process(*cmd: str, **kwargs: object) -> MagicMock:
            prompt_path = Path(cmd[cmd.index("--prompt-file") + 1])
            runtime_grok = Path(kwargs["env"]["GROK_HOME"])  # type: ignore[index]
            seen.update(
                prompt=prompt_path.read_text(),
                prompt_mode=prompt_path.stat().st_mode & 0o777,
                grok_files=sorted(p.name for p in runtime_grok.iterdir()),
                auth=json.loads((runtime_grok / "auth.json").read_text()),
                cmd=cmd,
                kwargs=kwargs,
            )
            return fake_process(json.dumps(envelope()), 0)

        monkeypatch.setattr("asyncio.create_subprocess_exec", spawn_process)

        assert await provider(grok_home)._run("review this diff") == '{"ok": true}'

        assert seen["prompt"] == "review this diff"
        assert seen["prompt_mode"] == 0o600
        assert "review this diff" not in seen["cmd"]
        assert seen["grok_files"] == ["auth.json"]
        assert seen["auth"] == json.loads((grok_home / "auth.json").read_text())
        kwargs = seen["kwargs"]
        assert kwargs["stdin"] == asyncio.subprocess.DEVNULL
        assert kwargs["start_new_session"] is True
        assert Path(kwargs["cwd"]).name == "work"
        assert kwargs["cwd"] != kwargs["env"]["HOME"]
        assert Path(kwargs["env"]["GROK_HOME"]) != grok_home

    @pytest.mark.asyncio
    async def test_records_exact_usage_from_the_result_envelope(self, grok_home: Path, spawn):
        spawn(fake_process(json.dumps(envelope()), 0))
        llm = provider(grok_home)

        assert await llm.complete([{"role": "user", "content": "return json"}]) == '{"ok": true}'
        assert llm.usage == {"prompt_tokens": 150, "completion_tokens": 9, "total_tokens": 159}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("message", "code", "status"),
        [
            (
                "Not signed in. To authenticate without a browser, run:\n"
                "  grok login --device-code",
                "grok_auth_failed",
                None,
            ),
            ("HTTP 401 Unauthorized", "grok_auth_failed", 401),
            ("API error 429: rate limit exceeded", "grok_usage_limit", 429),
            ("You have reached your usage limit", "grok_usage_limit", None),
            ("upstream returned 503 Service Unavailable", "grok_api_error", 503),
            (
                "Couldn't set model 'nope': Invalid params: \"unknown model id\".",
                "grok_api_error",
                None,
            ),
        ],
    )
    async def test_error_envelopes_are_classified(
        self, message: str, code: str, status: int | None, grok_home: Path, spawn
    ):
        spawn(fake_process(json.dumps({"type": "error", "message": message}), 1))

        with pytest.raises(LLMError) as info:
            await provider(grok_home)._run("hi")

        assert info.value.code == code
        assert info.value.details["status"] == status
        assert is_health_failure(info.value) == (code != "grok_api_error" or status == 503)

    @pytest.mark.asyncio
    async def test_a_result_with_a_failed_exit_is_an_error(self, grok_home: Path, spawn):
        spawn(fake_process(json.dumps(envelope(text="", stopReason="max_turn_requests")), 1))

        with pytest.raises(LLMError) as info:
            await provider(grok_home)._run("hi")

        assert info.value.code == "grok_exit_failed"
        assert info.value.details["stop_reason"] == "max_turn_requests"

    @pytest.mark.asyncio
    async def test_non_json_failure_reports_the_exit_code(self, grok_home: Path, spawn):
        spawn(fake_process("Segmentation fault", 139, stderr="boom"))

        with pytest.raises(LLMError) as info:
            await provider(grok_home)._run("hi")

        assert info.value.code == "grok_exit_failed"
        assert info.value.details["exit_code"] == 139

    @pytest.mark.asyncio
    async def test_non_json_success_is_malformed(self, grok_home: Path, spawn):
        spawn(fake_process("plain text", 0))

        with pytest.raises(LLMError) as info:
            await provider(grok_home)._run("hi")

        assert info.value.code == "grok_malformed_output"

    @pytest.mark.asyncio
    async def test_missing_binary_is_reported(
        self, grok_home: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(
            "asyncio.create_subprocess_exec", AsyncMock(side_effect=FileNotFoundError)
        )

        with pytest.raises(LLMError) as info:
            await provider(grok_home)._run("hi")

        assert info.value.code == "grok_command_not_found"

    @pytest.mark.asyncio
    async def test_timeout_kills_the_process_group(self, grok_home: Path, spawn):
        proc = MagicMock()
        proc.returncode = None
        proc.pid = 99

        async def hang() -> tuple[bytes, bytes]:
            await asyncio.Event().wait()
            return b"", b""

        proc.communicate = hang
        spawn(proc)
        # model_copy skips validation, allowing a sub-second timeout for the test.
        llm = GrokCLIProvider(
            LLMConfig(provider="grok-cli", grok_home=str(grok_home)).model_copy(
                update={"grok_timeout_seconds": 0.01}
            )
        )
        llm._terminate_process_tree = AsyncMock()  # type: ignore[method-assign]

        with pytest.raises(LLMError) as info:
            await llm._run("hi")

        assert info.value.code == "grok_timeout"
        llm._terminate_process_tree.assert_awaited_once_with(proc)

    @pytest.mark.asyncio
    async def test_a_login_refreshed_during_the_run_is_saved_back(
        self, grok_home: Path, monkeypatch: pytest.MonkeyPatch
    ):
        (grok_home / "auth.json").write_text(json.dumps(login(timedelta(minutes=1))))
        refreshed = login(timedelta(hours=6), refresh="rt-2")

        async def spawn_process(*cmd: str, **kwargs: object) -> MagicMock:
            runtime_auth = Path(kwargs["env"]["GROK_HOME"]) / "auth.json"  # type: ignore[index]
            runtime_auth.write_text(json.dumps(refreshed))
            return fake_process(json.dumps(envelope()), 0)

        monkeypatch.setattr("asyncio.create_subprocess_exec", spawn_process)

        await provider(grok_home)._run("hi")

        assert json.loads((grok_home / "auth.json").read_text()) == refreshed

    @pytest.mark.asyncio
    async def test_concurrent_calls_are_capped(
        self, grok_home: Path, monkeypatch: pytest.MonkeyPatch
    ):
        active = peak = 0
        release = asyncio.Event()

        async def spawn_process(*args: object, **kwargs: object) -> MagicMock:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            proc = MagicMock()
            proc.returncode = 0

            async def communicate() -> tuple[bytes, bytes]:
                nonlocal active
                await release.wait()
                active -= 1
                return json.dumps(envelope()).encode(), b""

            proc.communicate = communicate
            return proc

        monkeypatch.setattr("asyncio.create_subprocess_exec", spawn_process)
        llm = provider(grok_home, grok_max_concurrency=2)

        tasks = [asyncio.create_task(llm._run("hi")) for _ in range(4)]
        for _ in range(50):
            await asyncio.sleep(0)
        assert peak == 2

        release.set()
        assert await asyncio.gather(*tasks) == ['{"ok": true}'] * 4
        assert peak == 2


class TestProtocol:
    @pytest.mark.asyncio
    async def test_review_prompt_embeds_the_submit_review_schema(self):
        llm = provider()
        llm._run = AsyncMock(return_value='{"comments": [], "summary": "ok"}')  # type: ignore[method-assign]

        result = await llm.review([{"role": "system", "content": "be strict"}])

        assert result == '{"comments": [], "summary": "ok"}'
        assert llm._run.await_args is not None
        prompt = llm._run.await_args.args[0]
        assert "grok CLI" in prompt
        assert "`submit_review`" in prompt

    @pytest.mark.asyncio
    async def test_walkthrough_prompt_embeds_the_walkthrough_schema(self):
        llm = provider()
        llm._run = AsyncMock(return_value='{"summary": "ok"}')  # type: ignore[method-assign]

        await llm.walkthrough([{"role": "user", "content": "walk"}])

        assert llm._run.await_args is not None
        assert "`submit_walkthrough`" in llm._run.await_args.args[0]

    @pytest.mark.asyncio
    async def test_complete_with_tools_honours_force_tool(self):
        llm = provider()
        llm._run = AsyncMock(return_value='{"a": 1}')  # type: ignore[method-assign]
        tools = [
            {"type": "function", "function": {"name": "first", "parameters": {}}},
            {"type": "function", "function": {"name": "second", "parameters": {}}},
        ]

        await llm.complete_with_tools(
            [{"role": "user", "content": "x"}], tools, force_tool="second"
        )

        assert llm._run.await_args is not None
        assert "`second`" in llm._run.await_args.args[0]

    @pytest.mark.asyncio
    async def test_complete_agentic_defers_to_a_single_forced_review(self):
        llm = provider()
        llm._run = AsyncMock()  # type: ignore[method-assign]

        msg = await llm.complete_agentic([{"role": "user", "content": "hi"}], tools=[])

        assert msg == {"content": "", "tool_calls": []}
        llm._run.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["complete", "review", "walkthrough"])
    async def test_retries_prose_once_with_a_corrective_prompt(self, method):
        llm = provider()
        run = AsyncMock(side_effect=["I'll review the changes.", '{"summary": "ok"}'])
        llm._run = run

        assert await getattr(llm, method)([{"role": "user", "content": "review"}]) == (
            '{"summary": "ok"}'
        )

        first, second = run.await_args_list
        assert second.args[0].startswith(first.args[0])
        assert "previous response was prose" in second.args[0]
        assert "Return only the JSON object" in second.args[0]
        assert second.kwargs == first.kwargs

    @pytest.mark.asyncio
    async def test_two_prose_responses_fail_without_another_retry(self):
        llm = provider()
        run = AsyncMock(side_effect=["I'll review the changes.", "I'll start now."])
        llm._run = run

        with pytest.raises(StructuredOutputError) as exc:
            await llm.review([{"role": "user", "content": "review"}])

        assert exc.value.code == "grok_no_json_object"
        assert run.await_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("structured_key", ["structured_output", "structuredOutput"])
    async def test_review_requests_native_schema_and_uses_structured_result(
        self, grok_home, spawn, structured_key
    ):
        arguments = {"comments": [], "key_issues": [], "summary": "ok"}
        mock = spawn(
            fake_process(
                json.dumps(envelope(text="I'll review this.", **{structured_key: arguments})), 0
            )
        )

        assert json.loads(
            await provider(grok_home).review([{"role": "user", "content": "review"}])
        ) == (arguments)
        arg = next(value for value in mock.await_args.args if value.startswith("--json-schema="))
        assert json.loads(arg.split("=", 1)[1]) == SUBMIT_REVIEW_TOOL["function"]["parameters"]
        mock.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("first_tier_calls", [1, 2])
    async def test_review_fails_over_within_the_same_call(self, first_tier_calls):
        grok = provider()
        grok_run = AsyncMock(
            side_effect=[LLMError("grok_timeout", seconds=1)]
            if first_tier_calls == 1
            else ["I'll review this.", "I'll start now."]
        )
        grok._run = grok_run
        next_tier = provider()
        next_tier.config = LLMConfig(provider="grok-cli", grok_home="/fallback-grok")
        next_run = AsyncMock(return_value='{"comments": [], "summary": "ok"}')
        next_tier._run = next_run
        llm = TieredProvider(
            [(grok.config, grok), (next_tier.config, next_tier)], cooldown_seconds=0
        )

        assert json.loads(await llm.review([{"role": "user", "content": "review"}])) == {
            "comments": [],
            "summary": "ok",
        }
        assert grok_run.await_count == first_tier_calls
        next_run.assert_awaited_once()

    def test_json_extraction_errors_use_grok_codes(self):
        with pytest.raises(LLMError) as info:
            provider()._extract_json_object("[1, 2]")

        assert info.value.code == "grok_non_object_json"


class TestAuthRefreshRules:
    def test_a_login_near_expiry_may_refresh(self):
        assert grok_auth.may_refresh_within(login(timedelta(minutes=10)), timedelta(minutes=15))

    def test_a_fresh_login_will_not_refresh(self):
        assert not grok_auth.may_refresh_within(login(timedelta(hours=6)), timedelta(minutes=15))

    def test_an_unreadable_expiry_is_treated_as_due(self):
        auth = login()
        auth[LOGIN_KEY]["expires_at"] = "soon"
        assert grok_auth.may_refresh_within(auth, timedelta(minutes=15))

    def test_a_later_expiry_for_the_same_user_is_newer(self):
        assert grok_auth.is_newer_login(login(timedelta(hours=6)), login(timedelta(minutes=1)))

    def test_an_older_or_equal_login_is_not_newer(self):
        current = login(timedelta(hours=6))
        assert not grok_auth.is_newer_login(login(timedelta(hours=1)), current)
        assert not grok_auth.is_newer_login(current, current)

    def test_a_different_account_is_not_newer(self):
        other = {"https://auth.x.ai::user-2": login(timedelta(hours=9))[LOGIN_KEY]}
        assert not grok_auth.is_newer_login(other, login(timedelta(minutes=1)))
