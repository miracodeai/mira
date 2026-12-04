"""grok CLI-backed provider authenticated with a grok.com (SuperGrok/X) login.

Auth comes from the operator's ``$GROK_HOME/auth.json`` (``grok login``); no
xAI API key is read or sent. Each run gets a private temporary ``GROK_HOME``
holding only a copy of that file, so no user config, MCP servers, hooks,
plugins, skills, memory or saved sessions are loaded, and a refreshed login is
written back to the operator's file. The prompt carries untrusted pull-request
content, so the CLI runs one turn with every built-in tool removed, in an empty
working directory.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shlex
import tempfile
import weakref
from datetime import timedelta
from pathlib import Path

from mira.exceptions import LLMError
from mira.llm.cli_base import CLIProviderBase
from mira.llm.grok_auth import GrokAuthSync

logger = logging.getLogger(__name__)

PROVIDER_NAMES = frozenset({"grok-cli", "grok_cli", "grok"})

# `--tools` with no names is ignored (every tool stays), so allow one harmless
# tool and then remove it together with the always-on integration tools. This
# leaves the model with no tools at all.
_TOOL_ARGS = (
    "--tools=todo_write",
    "--disallowed-tools=todo_write,search_tool,use_tool",
)
_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})
_STATUS = re.compile(r"\b([45]\d\d)\b")

_gates: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)


def _concurrency_gate(limit: int) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    gate = _gates.get(loop)
    if gate is None:
        gate = _gates[loop] = asyncio.Semaphore(limit)
    return gate


class GrokCLIProvider(CLIProviderBase):
    """LLM provider that shells out to xAI's grok CLI."""

    backend_label = "grok CLI"
    error_prefix = "grok"
    records_own_usage = True

    def _source_auth_path(self) -> Path:
        home = self.config.grok_home or os.environ.get("GROK_HOME") or "~/.grok"
        source = Path(home).expanduser() / "auth.json"
        if not source.is_file():
            raise LLMError("grok_auth_file_missing", path=str(source))
        return source

    def _env(self, runtime_home: str, grok_home: str) -> dict[str, str]:
        env = self._safe_env()
        env.update(
            {
                "HOME": runtime_home,
                "GROK_HOME": grok_home,
                "GROK_MEMORY": "0",
                "GROK_SUBAGENTS": "0",
                "GROK_WEB_FETCH": "0",
                "GROK_TELEMETRY_ENABLED": "0",
                "GROK_FEEDBACK_ENABLED": "0",
            }
        )
        return env

    def _command(self, prompt_path: str, schema: dict | None = None) -> list[str]:
        command = self.config.grok_command or "grok"
        if any(char in command for char in (" ", "\t", "\n", ";", "|", "&")):
            raise ValueError(
                f"Invalid grok_command: {command!r}. "
                "Set it to a single executable path/name without arguments."
            )
        cmd = [command, "--prompt-file", prompt_path, "--output-format", "json"]
        if schema is not None:
            cmd.append("--json-schema=" + json.dumps(schema, separators=(",", ":")))
        if self.config.model not in {"", "default", "grok-default"}:
            # Bound form, so a model id starting with "-" can't become an option.
            cmd.append(f"--model={self.config.model}")
        if self.config.reasoning_effort in _EFFORTS:
            cmd.append(f"--reasoning-effort={self.config.reasoning_effort}")
        cmd.extend(
            [
                *_TOOL_ARGS,
                "--disable-web-search",
                "--no-subagents",
                "--no-memory",
                "--max-turns",
                "1",
            ]
        )
        return cmd

    async def _run_with_schema(self, prompt: str, schema: dict) -> str:
        return await self._run(prompt, schema=schema)

    async def _run(self, prompt: str, *, schema: dict | None = None) -> str:
        async with _concurrency_gate(self.config.grok_max_concurrency):
            source_auth = self._source_auth_path()
            with tempfile.TemporaryDirectory(prefix="mira-grok-") as tmpdir:
                runtime_home, grok_home, workdir = (
                    Path(tmpdir) / name for name in ("home", "grok", "work")
                )
                for directory in (runtime_home, grok_home, workdir):
                    directory.mkdir(mode=0o700)
                runtime_auth = grok_home / "auth.json"
                runtime_auth.write_bytes(source_auth.read_bytes())
                runtime_auth.chmod(0o600)
                prompt_path = Path(tmpdir) / "prompt.txt"
                prompt_path.write_text(prompt, encoding="utf-8")
                prompt_path.chmod(0o600)

                cmd = self._command(str(prompt_path), schema)
                env = self._env(str(runtime_home), str(grok_home))
                # grok.com logins rotate refresh tokens; save refreshes back.
                auth_sync = GrokAuthSync(source_auth, runtime_auth)
                await auth_sync.start(timedelta(seconds=self.config.grok_timeout_seconds))
                watcher = asyncio.create_task(auth_sync.watch())
                logger.debug("Running grok CLI provider: %s", shlex.join(cmd))
                try:
                    stdout, stderr, returncode = await self._execute(cmd, env, str(workdir))
                finally:
                    watcher.cancel()
                    await asyncio.gather(watcher, return_exceptions=True)
                    auth_sync.close()

        return self._parse_output(prompt, stdout, stderr, returncode)

    async def _execute(self, cmd: list[str], env: dict[str, str], cwd: str) -> tuple[str, str, int]:
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=cwd,
                start_new_session=os.name == "posix",
            )
        except FileNotFoundError as exc:
            raise LLMError("grok_command_not_found", command=cmd[0]) from exc

        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=self.config.grok_timeout_seconds
            )
        except TimeoutError as exc:
            await self._terminate_process_tree(proc)
            raise LLMError("grok_timeout", seconds=self.config.grok_timeout_seconds) from exc
        except BaseException:
            await self._terminate_process_tree(proc)
            raise
        return (
            stdout.decode("utf-8", errors="replace"),
            stderr.decode("utf-8", errors="replace"),
            proc.returncode if proc.returncode is not None else -1,
        )

    def _parse_output(self, prompt: str, stdout: str, stderr: str, returncode: int) -> str:
        try:
            envelope = json.loads(stdout)
        except ValueError:
            envelope = None
        if not isinstance(envelope, dict):
            if returncode != 0:
                detail = (stderr or stdout).strip()[-2000:]
                raise self._classify(detail, returncode, fallback="grok_exit_failed")
            raise LLMError("grok_malformed_output", excerpt=stdout[:1000])

        if envelope.get("type") == "error":
            message = str(envelope.get("message") or "unknown error")
            detail = message[:500]
            structured = envelope
            # The CLI nests its retry metadata inside an "Internal error"
            # message. Only the explicit error kind is a provider timeout;
            # request failures that merely mention a deadline stay unchanged.
            if envelope.get("error_kind") is None and message.startswith("Internal error:"):
                try:
                    inner = json.loads(message.removeprefix("Internal error:").strip())
                except ValueError:
                    inner = None
                if isinstance(inner, dict):
                    structured = inner
            if structured.get("error_kind") == "retry_deadline":
                duration = re.search(r"\b(\d+(?:\.\d+)?)s\b", str(structured.get("message") or ""))
                raise LLMError(
                    "grok_timeout",
                    seconds=duration.group(1) if duration else "unknown",
                    error_kind="retry_deadline",
                    detail=detail,
                )
            raise self._classify(detail, returncode, fallback="grok_api_error")

        self._record_usage(envelope.get("usage"), prompt, str(envelope.get("text") or ""))
        if returncode != 0:
            raise LLMError(
                "grok_exit_failed",
                exit_code=returncode,
                stop_reason=envelope.get("stopReason"),
                detail=stderr.strip()[-2000:],
            )
        structured = envelope.get("structured_output")
        if structured is None:
            structured = envelope.get("structuredOutput")
        if isinstance(structured, dict):
            return json.dumps(structured, ensure_ascii=False)
        return str(envelope.get("text") or "")

    @staticmethod
    def _classify(detail: str, returncode: int, fallback: str) -> LLMError:
        lowered = detail.lower()
        match = _STATUS.search(detail)
        status = int(match.group(1)) if match else None
        if status in (401, 403) or any(
            term in lowered
            for term in ("not signed in", "sign in", "grok login", "unauthorized", "authenticat")
        ):
            return LLMError("grok_auth_failed", status=status, detail=detail)
        if status == 429 or any(
            term in lowered
            for term in ("rate limit", "usage limit", "limit reached", "quota", "too many requests")
        ):
            return LLMError("grok_usage_limit", status=status, detail=detail)
        return LLMError(fallback, status=status, exit_code=returncode, detail=detail)

    def _record_usage(self, usage: object, prompt: str, result: str) -> None:
        if isinstance(usage, dict) and "input_tokens" in usage:
            self.total_prompt_tokens += (
                int(usage.get("input_tokens") or 0)
                + int(usage.get("cache_creation_input_tokens") or 0)
                + int(usage.get("cache_read_input_tokens") or 0)
            )
            self.total_completion_tokens += int(usage.get("output_tokens") or 0)
            return
        self.total_prompt_tokens += self.count_tokens(prompt)
        self.total_completion_tokens += self.count_tokens(result)
