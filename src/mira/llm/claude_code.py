"""Claude Code-backed provider using a Claude subscription login.

Each call runs ``claude -p`` once with every built-in tool disabled, so Claude
Code acts as a plain model endpoint. Authentication is the long-lived token from
``claude setup-token``. API keys never reach the child process, so an exhausted
plan fails the review instead of silently billing an Anthropic API account.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
import tempfile
from contextlib import suppress
from pathlib import Path
from weakref import WeakKeyDictionary

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from mira.config import LLMConfig
from mira.exceptions import LLMError, NonRetriableLLMError
from mira.llm.utils import _ensure_json_hint, strip_code_fences

logger = logging.getLogger(__name__)

_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"

_SAFE_ENV_KEYS = frozenset(
    {
        "PATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "NODE_EXTRA_CA_CERTS",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
    }
)

_DEFAULT_SYSTEM_PROMPT = "Follow the user's instructions exactly."
_USAGE_LIMIT_RE = re.compile(r"\bhit your\b.*\blimit\b|\busage limit\b", re.IGNORECASE | re.DOTALL)

# One semaphore per event loop, shared by every provider instance: Mira builds a
# provider per purpose, and the cap protects the host and the plan as a whole.
_slots: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = WeakKeyDictionary()


def _retriable(exc: BaseException) -> bool:
    return isinstance(exc, LLMError) and not isinstance(exc, NonRetriableLLMError)


def _text(content: object) -> str:
    """Flatten chat message content (string, content parts, or None) to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def _split_messages(messages: list[dict]) -> tuple[str, str]:
    """Return the system prompt and the stdin prompt for a chat conversation."""
    system: list[str] = []
    turns: list[tuple[str, str]] = []
    for message in messages:
        text = _text(message.get("content"))
        if not text:
            continue
        role = message.get("role", "user")
        if role == "system":
            system.append(text)
        else:
            turns.append((role, text))
    if len(turns) == 1:
        prompt = turns[0][1]
    else:
        prompt = "\n\n".join(f"## {role}\n{text}" for role, text in turns)
    return "\n\n".join(system) or _DEFAULT_SYSTEM_PROMPT, prompt


def _extract_json_object(text: str) -> str:
    candidate = strip_code_fences(text)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        try:
            parsed = json.JSONDecoder().raw_decode(candidate, start)[0] if start >= 0 else None
        except json.JSONDecodeError:
            parsed = None
    if not isinstance(parsed, dict):
        raise LLMError("claude_code_no_json_object", excerpt=text[:1000])
    return json.dumps(parsed)


class ClaudeCodeProvider:
    """LLM provider that shells out to Claude Code in print mode."""

    supports_json_mode: bool = True
    supports_tool_calling: bool = False
    supports_temperature: bool = False
    supports_max_tokens: bool = False

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    @property
    def usage(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
        }

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4) if text else 0

    @property
    def _effort(self) -> str | None:
        effort = self.config.reasoning_effort
        return effort if effort and effort != "off" else None

    def _env(self, home: Path) -> dict[str, str]:
        """Build a minimal child environment without Mira credentials or API keys."""
        token = os.environ.get(_TOKEN_ENV, "").strip()
        if not token:
            raise NonRetriableLLMError("claude_code_token_missing")
        env = {key: value for key, value in os.environ.items() if key in _SAFE_ENV_KEYS}
        env["HOME"] = str(home)
        env[_TOKEN_ENV] = token
        env["DISABLE_AUTOUPDATER"] = "1"
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        if self._effort is None:
            env["MAX_THINKING_TOKENS"] = "0"
        return env

    def _command(self, system_file: Path, schema: dict | None) -> list[str]:
        command = self.config.claude_code_command
        if not command or any(char in command for char in " \t\n;|&"):
            raise ValueError(
                f"Invalid claude_code_command: {command!r}. "
                "Set it to a single executable path/name without arguments."
            )
        cmd = [
            command,
            "-p",
            "--output-format",
            "json",
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--system-prompt-file",
            str(system_file),
        ]
        model = self.config.model.rsplit("/", 1)[-1]
        if model not in {"", "default", "claude-code-default"}:
            # OpenRouter-style ids use dots where Anthropic's own ids use dashes.
            cmd.extend(["--model", model.replace(".", "-")])
        if self._effort:
            cmd.extend(["--effort", self._effort])
        if schema is not None:
            cmd.extend(["--json-schema", json.dumps(schema)])
        return cmd

    async def _kill(self, proc: asyncio.subprocess.Process) -> None:
        """Kill Claude Code and anything it started before returning."""
        with suppress(ProcessLookupError, PermissionError):
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        await proc.wait()

    def _slot(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if loop not in _slots:
            _slots[loop] = asyncio.Semaphore(self.config.claude_code_max_concurrency)
        return _slots[loop]

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception(_retriable),
        reraise=True,
    )
    async def _run(self, messages: list[dict], schema: dict | None = None) -> dict:
        """Run one ``claude -p`` call and return its result envelope."""
        system, prompt = _split_messages(messages)
        # The timeout starts once a slot is free, so queueing never expires a call.
        async with self._slot():
            with tempfile.TemporaryDirectory(
                prefix="mira-claude-", ignore_cleanup_errors=True
            ) as tmp:
                home, workspace = Path(tmp) / "home", Path(tmp) / "workspace"
                home.mkdir(mode=0o700)
                workspace.mkdir(mode=0o700)
                # A file, because Linux caps a single argument at 128 KiB.
                system_file = Path(tmp) / "system-prompt.txt"
                system_file.write_text(system, encoding="utf-8")
                exit_code, stdout, stderr = await self._execute(
                    self._command(system_file, schema), self._env(home), workspace, prompt
                )
        return self._parse(exit_code, stdout, stderr)

    async def _execute(
        self, cmd: list[str], env: dict[str, str], cwd: Path, prompt: str
    ) -> tuple[int | None, str, str]:
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=cwd,
                start_new_session=os.name == "posix",
            )
        except (FileNotFoundError, PermissionError) as exc:
            raise NonRetriableLLMError("claude_code_command_not_found", command=cmd[0]) from exc

        timeout = self.config.claude_code_timeout_seconds
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(prompt.encode("utf-8")), timeout=timeout
            )
        except TimeoutError as exc:
            await self._kill(proc)
            raise NonRetriableLLMError("claude_code_timeout", seconds=timeout) from exc
        except BaseException:
            await self._kill(proc)
            raise
        return (
            proc.returncode,
            stdout.decode("utf-8", errors="replace"),
            stderr.decode("utf-8", errors="replace"),
        )

    def _parse(self, exit_code: int | None, stdout: str, stderr: str) -> dict:
        try:
            envelope = json.loads(stdout)
        except json.JSONDecodeError:
            envelope = None
        if not isinstance(envelope, dict):
            detail = (stderr.strip() or stdout.strip())[-2000:]
            raise LLMError("claude_code_failed", exit_code=exit_code, detail=detail)

        self._record_usage(envelope.get("usage") or {})
        if exit_code == 0 and not envelope.get("is_error"):
            return envelope

        detail = str(
            envelope.get("result") or envelope.get("errors") or envelope.get("subtype") or ""
        )
        status = envelope.get("api_error_status")
        limited = status == 429 or _USAGE_LIMIT_RE.search(detail)
        detail = detail[-2000:]
        if limited:
            raise NonRetriableLLMError("claude_code_usage_limit", detail=detail)
        if status in {401, 403} or envelope.get("api_error") == "no_credential":
            raise NonRetriableLLMError("claude_code_auth_failed", detail=detail)
        raise LLMError("claude_code_failed", exit_code=exit_code, detail=detail)

    def _record_usage(self, usage: dict) -> None:
        self.total_prompt_tokens += sum(
            usage.get(key) or 0
            for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        self.total_completion_tokens += usage.get("output_tokens") or 0

    async def complete(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
        *,
        omit_temperature: bool = False,
    ) -> str:
        envelope = await self._run(_ensure_json_hint(messages) if json_mode else messages)
        text = str(envelope.get("result") or "")
        return _extract_json_object(text) if json_mode else text

    async def complete_with_tools(
        self,
        messages: list[dict[str, str]],
        tools: list[dict],
        temperature: float | None = None,
        force_tool: str | None = None,
    ) -> str:
        functions = [tool.get("function", {}) for tool in tools]
        function = next(
            (f for f in functions if f.get("name") == force_tool), functions[0] if functions else {}
        )
        envelope = await self._run(messages, function.get("parameters") or {"type": "object"})
        output = envelope.get("structured_output")
        if not isinstance(output, dict):
            raise LLMError(
                "claude_code_no_json_object", excerpt=str(envelope.get("result") or "")[:1000]
            )
        return json.dumps(output)

    async def complete_agentic(
        self,
        messages: list,
        tools: list[dict],
        temperature: float | None = None,
    ) -> dict:
        # Print mode does not hand Mira's tool calls back to the caller. Defer
        # immediately so the caller performs exactly one forced review.
        return {"content": "", "tool_calls": []}

    async def review(self, messages: list[dict[str, str]], temperature: float | None = None) -> str:
        from mira.llm.tool_schemas import SUBMIT_REVIEW_TOOL

        return await self.complete_with_tools(
            messages, tools=[SUBMIT_REVIEW_TOOL], temperature=temperature
        )

    async def walkthrough(self, messages: list[dict[str, str]]) -> str:
        from mira.llm.tool_schemas import SUBMIT_WALKTHROUGH_TOOL

        return await self.complete_with_tools(messages, tools=[SUBMIT_WALKTHROUGH_TOOL])
