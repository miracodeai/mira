from __future__ import annotations

import signal
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from mira.config import LLMConfig
from mira.exceptions import LLMError
from mira.llm import create_llm
from mira.llm.codex_cli import CodexCLIProvider


class TestCodexCLIProvider:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["review", "walkthrough"])
    async def test_schema_import_entrypoints(self, method):
        provider = CodexCLIProvider(LLMConfig(provider="codex-cli"))
        provider.complete_with_tools = AsyncMock(return_value="{}")

        assert await getattr(provider, method)([{"role": "user", "content": "test"}]) == "{}"

        provider.complete_with_tools.assert_awaited_once()
        assert provider.complete_with_tools.call_args.kwargs["tools"][0]["type"] == "function"

    def test_factory_selects_codex_cli_provider(self):
        provider = create_llm(LLMConfig(provider="codex-cli", model="gpt-5-codex"))
        assert isinstance(provider, CodexCLIProvider)

    def test_command_uses_stdin_oauth_cli_not_http_api(self):
        provider = CodexCLIProvider(
            LLMConfig(
                provider="codex-cli",
                model="gpt-5-codex",
                codex_command="/usr/local/bin/codex",
                codex_sandbox="read-only",
            )
        )
        cmd = provider._command("/tmp/out.txt")
        assert cmd == [
            "/usr/local/bin/codex",
            "exec",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--output-last-message",
            "/tmp/out.txt",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "-c",
            'shell_environment_policy.inherit="none"',
            "-m",
            "gpt-5-codex",
            "-",
        ]

    def test_command_passes_reasoning_effort(self):
        provider = CodexCLIProvider(
            LLMConfig(provider="codex-cli", model="gpt-5-codex", reasoning_effort="high")
        )
        cmd = provider._command("/tmp/out.txt")
        assert 'model_reasoning_effort="high"' in cmd

    def test_command_omits_reasoning_effort_when_off(self):
        provider = CodexCLIProvider(
            LLMConfig(provider="codex-cli", model="gpt-5-codex", reasoning_effort="off")
        )
        cmd = provider._command("/tmp/out.txt")
        assert not any("model_reasoning_effort" in part for part in cmd)

    def test_command_omits_model_for_codex_default(self):
        provider = CodexCLIProvider(LLMConfig(provider="codex-cli", model="codex-default"))
        cmd = provider._command("/tmp/out.txt")
        assert "-m" not in cmd
        assert cmd[-1] == "-"

    def test_command_rejects_shell_metacharacters_or_arguments(self):
        provider = CodexCLIProvider(
            LLMConfig(provider="codex-cli", codex_command="codex --dangerous-flag")
        )

        with pytest.raises(ValueError, match="Invalid codex_command"):
            provider._command("/tmp/out.txt")

    def test_subprocess_environment_excludes_service_secrets(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ):
        monkeypatch.setenv("GITHUB_TOKEN", "do-not-inherit")
        monkeypatch.setenv("DATABASE_URL", "postgres://secret")
        monkeypatch.setenv("MIRA_WEBHOOK_SECRET", "do-not-inherit")
        monkeypatch.setenv("PATH", "/usr/local/bin:/usr/bin")
        provider = CodexCLIProvider(
            LLMConfig(provider="codex-cli", codex_home="/trusted/codex-home")
        )

        env = provider._env(str(tmp_path), "/private/runtime-codex-home")

        assert env["PATH"] == "/usr/local/bin:/usr/bin"
        assert env["HOME"] == str(tmp_path)
        assert env["CODEX_HOME"] == "/private/runtime-codex-home"
        assert "GITHUB_TOKEN" not in env
        assert "DATABASE_URL" not in env
        assert "MIRA_WEBHOOK_SECRET" not in env

    def test_runtime_codex_home_copies_only_auth_file(self, tmp_path):
        source = tmp_path / "mounted-codex-home"
        source.mkdir()
        (source / "auth.json").write_text('{"tokens": "secret"}')
        (source / "config.toml").write_text("dangerous_user_config = true")
        provider = CodexCLIProvider(LLMConfig(provider="codex-cli", codex_home=str(source)))

        runtime_home = Path(provider._prepare_codex_home(str(tmp_path / "invocation")))

        assert (runtime_home / "auth.json").read_text() == '{"tokens": "secret"}'
        assert not (runtime_home / "config.toml").exists()

    def test_command_disables_user_rules_and_shell_environment_inheritance(self):
        provider = CodexCLIProvider(LLMConfig(provider="codex-cli"))

        cmd = provider._command("/tmp/out.txt")

        assert "--ignore-user-config" in cmd
        assert "--ignore-rules" in cmd
        assert 'shell_environment_policy.inherit="none"' in cmd

    def test_extracts_fenced_json(self):
        provider = CodexCLIProvider(LLMConfig(provider="codex-cli"))
        assert provider._extract_json_object('Here you go:\n```json\n{"comments": []}\n```') == (
            '{"comments": []}'
        )

    def test_rejects_non_object_json_output(self):
        provider = CodexCLIProvider(LLMConfig(provider="codex-cli"))

        with pytest.raises(LLMError, match="JSON object"):
            provider._extract_json_object('[{"comments": []}]')

    @pytest.mark.asyncio
    async def test_complete_json_mode_returns_json_only(self):
        provider = CodexCLIProvider(LLMConfig(provider="codex-cli"))
        provider._run_codex = AsyncMock(return_value='text before {"ok": true} text after')  # type: ignore[method-assign]

        result = await provider.complete([{"role": "user", "content": "return json"}])

        assert result == '{"ok": true}'
        provider._run_codex.assert_awaited_once()
        assert provider.total_prompt_tokens > 0
        assert provider.total_completion_tokens > 0

    @pytest.mark.asyncio
    async def test_complete_json_mode_counts_extracted_response_tokens(self):
        provider = CodexCLIProvider(LLMConfig(provider="codex-cli"))
        provider._run_codex = AsyncMock(return_value='text before {"ok": true} text after')  # type: ignore[method-assign]
        provider.count_tokens = lambda text: len(text)  # type: ignore[method-assign]

        result = await provider.complete([{"role": "user", "content": "return json"}])

        assert result == '{"ok": true}'
        assert provider.total_completion_tokens == len('{"ok": true}')

    @pytest.mark.asyncio
    async def test_complete_with_tools_prompts_for_tool_arguments_json(self):
        provider = CodexCLIProvider(LLMConfig(provider="codex-cli"))
        provider._run_codex = AsyncMock(return_value='{"comments": [], "summary": "ok"}')  # type: ignore[method-assign]
        tool = {
            "type": "function",
            "function": {
                "name": "submit_review",
                "parameters": {
                    "type": "object",
                    "properties": {"comments": {"type": "array"}, "summary": {"type": "string"}},
                    "required": ["comments", "summary"],
                },
            },
        }

        result = await provider.complete_with_tools(
            [{"role": "user", "content": "review this"}], tools=[tool]
        )

        await_args = provider._run_codex.await_args
        assert await_args is not None
        prompt = await_args.args[0]
        assert "Return ONLY a JSON object containing the arguments for `submit_review`" in prompt
        assert '"required": [' in prompt
        assert result == '{"comments": [], "summary": "ok"}'

    @pytest.mark.asyncio
    async def test_subprocess_starts_in_an_isolated_process_group(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate.return_value = (b'{"ok": true}', b"")
        spawn = AsyncMock(return_value=proc)
        monkeypatch.setattr("asyncio.create_subprocess_exec", spawn)
        provider = CodexCLIProvider(LLMConfig(provider="codex-cli"))

        result = await provider._run_codex("return JSON")

        assert result == '{"ok": true}'
        await_args = spawn.await_args
        assert await_args is not None
        assert await_args.kwargs["start_new_session"] is True

    @pytest.mark.asyncio
    async def test_process_group_exit_race_does_not_rekill_direct_child(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        provider = CodexCLIProvider(LLMConfig(provider="codex-cli"))
        proc = MagicMock()
        proc.returncode = None
        proc.pid = 123
        proc.wait = AsyncMock()
        monkeypatch.setattr("os.killpg", MagicMock(side_effect=ProcessLookupError))

        await provider._terminate_process_tree(proc)

        proc.kill.assert_not_called()
        proc.wait.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_exited_group_leader_still_triggers_descendant_cleanup(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        provider = CodexCLIProvider(LLMConfig(provider="codex-cli"))
        proc = MagicMock()
        proc.returncode = 0
        proc.pid = 456
        proc.wait = AsyncMock()
        killpg = MagicMock()
        monkeypatch.setattr("os.killpg", killpg)

        await provider._terminate_process_tree(proc)

        killpg.assert_called_once_with(456, signal.SIGKILL)
        proc.kill.assert_not_called()
        proc.wait.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_complete_agentic_defers_without_starting_a_second_cli_review(self):
        provider = CodexCLIProvider(LLMConfig(provider="codex-cli"))
        provider._run_codex = AsyncMock(return_value='{"comments": []}')  # type: ignore[method-assign]

        msg = await provider.complete_agentic([{"role": "user", "content": "hi"}], tools=[])

        assert msg == {"content": "", "tool_calls": []}
        provider._run_codex.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["success", "disabled", "older", "invalid", "other", "concurrent", "failure"]
)
async def test_refresh_writeback(case, tmp_path, monkeypatch):
    import json
    import os

    if os.name != "posix":
        pytest.skip("POSIX advisory locks")
    source = tmp_path / "auth.json"
    tokens = {"account_id": "one", "access_token": "old", "refresh_token": "old"}
    original = {"tokens": tokens, "last_refresh": "2025-01-01T00:00:00Z"}
    source.write_text(json.dumps(original))
    monkeypatch.setenv("MIRA_CODEX_PERSIST_REFRESH", "0" if case == "disabled" else "1")
    provider = CodexCLIProvider(LLMConfig(provider="codex-cli", codex_home=str(tmp_path)))

    async def spawn(*args, env, **kwargs):
        runtime = Path(env["CODEX_HOME"]) / "auth.json"
        updated = {**tokens, "access_token": "new", "refresh_token": "rotated"}
        if case == "other":
            updated["account_id"] = "two"
        stamp = "2024-12-31T23:59:59Z" if case == "older" else "2025-01-01T00:00:00.123Z"
        runtime.write_text(
            "{"
            if case == "invalid"
            else json.dumps({"tokens": updated, "last_refresh": stamp, "extra": True})
        )
        if case == "concurrent":
            source.write_text("{}")
        proc = AsyncMock()
        proc.returncode = int(case == "failure")
        proc.communicate.return_value = (b'{"ok":true}', b"")
        return proc

    monkeypatch.setattr("asyncio.create_subprocess_exec", spawn)
    if case == "failure":
        with pytest.raises(LLMError):
            await provider._run_codex.__wrapped__(provider, "test")
    else:
        await provider._run_codex("test")
    saved = json.loads(source.read_text())
    if case in ("success", "failure"):
        assert saved["tokens"]["refresh_token"] == "rotated"
        assert "extra" not in saved
        assert source.stat().st_mode & 0o777 == 0o600
    else:
        assert saved == ({} if case == "concurrent" else original)
    assert list(tmp_path.iterdir()) == [source]
