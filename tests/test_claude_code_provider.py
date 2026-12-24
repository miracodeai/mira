"""Claude Code provider tests, run against a fake ``claude`` executable."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pytest

from mira.config import LLMConfig, MiraConfig
from mira.core.engine import ReviewEngine
from mira.core.passes import agentic_review_loop
from mira.exceptions import LLMError, NonRetriableLLMError
from mira.llm import create_llm
from mira.llm.claude_code import ClaudeCodeProvider

pytestmark = pytest.mark.skipif(os.name != "posix", reason="fake CLI needs a shebang")

TOOL = {
    "type": "function",
    "function": {
        "name": "submit_review",
        "parameters": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
        },
    },
}
USER = [{"role": "user", "content": "review this"}]


def envelope(**fields) -> dict:
    return {
        "type": "result",
        "is_error": False,
        "subtype": "success",
        "result": "",
        "usage": {
            "input_tokens": 10,
            "cache_creation_input_tokens": 200,
            "cache_read_input_tokens": 3000,
            "output_tokens": 40,
        },
        **fields,
    }


class FakeClaude:
    """Writes an executable that records each call and replays a canned reply."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / "claude"
        self.log = root / "calls.jsonl"

    def reply(self, payload: dict | str, *, exit_code: int = 0, sleep: float = 0) -> None:
        stdout = payload if isinstance(payload, str) else json.dumps(payload)
        self.path.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys, time\n"
            "argv = sys.argv[1:]\n"
            "start = time.time()\n"
            "stdin = sys.stdin.read()\n"
            "system = open(argv[argv.index('--system-prompt-file') + 1]).read()\n"
            f"time.sleep({sleep})\n"
            "call = dict(argv=argv, env=dict(os.environ), stdin=stdin, system=system,\n"
            "            cwd=os.listdir('.'), start=start, end=time.time())\n"
            f"with open({str(self.log)!r}, 'a') as fh:\n"
            "    fh.write(json.dumps(call) + '\\n')\n"
            f"sys.stdout.write({stdout!r})\n"
            f"sys.exit({exit_code})\n"
        )
        self.path.chmod(0o700)

    @property
    def calls(self) -> list[dict]:
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]


@pytest.fixture
def fake(tmp_path, monkeypatch) -> FakeClaude:
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-token")
    # Exercise the real retry policy without its real waits.
    monkeypatch.setattr(ClaudeCodeProvider._run.retry, "sleep", _no_sleep)
    return FakeClaude(tmp_path)


async def _no_sleep(_seconds: float) -> None:
    return None


def provider(fake: FakeClaude, **settings) -> ClaudeCodeProvider:
    return ClaudeCodeProvider(
        LLMConfig(provider="claude-code", claude_code_command=str(fake.path), **settings)
    )


def flag(call: dict, name: str) -> str:
    return call["argv"][call["argv"].index(name) + 1]


@pytest.mark.parametrize("name", ["claude-code", "claude_code"])
def test_factory_selects_provider(name):
    assert isinstance(create_llm(LLMConfig(provider=name)), ClaudeCodeProvider)


async def test_structured_output_is_returned_for_the_forced_tool_schema(fake):
    fake.reply(envelope(structured_output={"summary": "ok"}))
    other = {"type": "function", "function": {"name": "other", "parameters": {"type": "object"}}}

    raw = await provider(fake).complete_with_tools(
        USER, tools=[other, TOOL], force_tool="submit_review"
    )

    assert json.loads(raw) == {"summary": "ok"}
    assert json.loads(flag(fake.calls[0], "--json-schema")) == TOOL["function"]["parameters"]


async def test_missing_structured_output_is_an_error(fake):
    fake.reply(envelope(result="Looks good to me!"))
    with pytest.raises(LLMError) as err:
        await provider(fake).complete_with_tools(USER, tools=[TOOL])
    assert err.value.code == "claude_code_no_json_object"


async def test_runs_isolated_with_every_tool_disabled(fake):
    fake.reply(envelope(result="hi"))
    await provider(fake).complete(USER, json_mode=False)

    call = fake.calls[0]
    assert flag(call, "--tools") == ""
    assert flag(call, "--setting-sources") == ""
    for name in ("-p", "--strict-mcp-config", "--disable-slash-commands"):
        assert name in call["argv"]
    assert "--no-session-persistence" in call["argv"]
    assert call["cwd"] == []


async def test_child_never_sees_api_keys_or_service_secrets(fake, monkeypatch):
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_USE_BEDROCK",
        "GITHUB_TOKEN",
        "DATABASE_URL",
    ):
        monkeypatch.setenv(name, "do-not-inherit")
    fake.reply(envelope(result="hi"))

    await provider(fake).complete(USER, json_mode=False)

    env = fake.calls[0]["env"]
    assert "do-not-inherit" not in env.values()
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth-token"
    assert env["HOME"] != os.environ.get("HOME")


async def test_missing_token_fails_before_starting_claude(fake, monkeypatch):
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "paid-key")
    fake.reply(envelope(result="hi"))

    with pytest.raises(NonRetriableLLMError) as err:
        await provider(fake).complete(USER)

    assert err.value.code == "claude_code_token_missing"
    assert fake.calls == []


async def test_system_messages_become_the_system_prompt(fake):
    fake.reply(envelope(result="hi"))
    big = "rules " * 40_000  # larger than Linux allows for one argv entry

    await provider(fake).complete(
        [{"role": "system", "content": big}, {"role": "user", "content": "the diff"}],
        json_mode=False,
    )

    assert fake.calls[0]["system"] == big
    assert fake.calls[0]["stdin"] == "the diff"


async def test_conversation_turns_keep_their_roles(fake):
    fake.reply(envelope(result="hi"))
    await provider(fake).complete(
        [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": None},
            {"role": "assistant", "content": "second"},
            {"role": "user", "content": [{"type": "text", "text": "third"}]},
        ],
        json_mode=False,
    )
    assert fake.calls[0]["stdin"] == "## user\nfirst\n\n## assistant\nsecond\n\n## user\nthird"


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("anthropic/claude-sonnet-4-6", "claude-sonnet-4-6"),
        ("haiku", "haiku"),
        ("claude-code-default", None),
    ],
)
async def test_model_selection(fake, model, expected):
    fake.reply(envelope(result="hi"))
    await provider(fake, model=model).complete(USER, json_mode=False)
    call = fake.calls[0]
    assert (flag(call, "--model") if "--model" in call["argv"] else None) == expected


async def test_reasoning_effort_is_forwarded(fake):
    fake.reply(envelope(result="hi"))
    await provider(fake, reasoning_effort="high").complete(USER, json_mode=False)
    assert flag(fake.calls[0], "--effort") == "high"
    assert "MAX_THINKING_TOKENS" not in fake.calls[0]["env"]


@pytest.mark.parametrize("effort", [None, "off"])
async def test_no_reasoning_turns_thinking_off(fake, effort):
    fake.reply(envelope(result="hi"))
    await provider(fake, reasoning_effort=effort).complete(USER, json_mode=False)
    assert "--effort" not in fake.calls[0]["argv"]
    assert fake.calls[0]["env"]["MAX_THINKING_TOKENS"] == "0"


async def test_json_mode_extracts_the_object(fake):
    fake.reply(envelope(result='Here:\n```json\n{"ok": true}\n```'))
    raw = await provider(fake).complete(USER)
    assert json.loads(raw) == {"ok": True}
    assert "JSON object" in fake.calls[0]["stdin"]


@pytest.mark.parametrize("text", ["no json here", "[1, 2]", ""])
async def test_json_mode_rejects_anything_but_an_object(fake, text):
    fake.reply(envelope(result=text))
    with pytest.raises(LLMError) as err:
        await provider(fake).complete(USER)
    assert err.value.code == "claude_code_no_json_object"


async def test_usage_counts_cached_input(fake):
    fake.reply(envelope(result="hi"))
    llm = provider(fake)
    await llm.complete(USER, json_mode=False)
    assert llm.usage == {"prompt_tokens": 3210, "completion_tokens": 40, "total_tokens": 3250}


@pytest.mark.parametrize(
    ("fields", "code"),
    [
        ({"api_error_status": 429, "result": "Rejected"}, "claude_code_usage_limit"),
        (
            {"result": "You've hit your session limit · resets 3pm"},
            "claude_code_usage_limit",
        ),
        ({"api_error": "no_credential", "result": "Not logged in"}, "claude_code_auth_failed"),
        ({"api_error_status": 401, "result": "Invalid token"}, "claude_code_auth_failed"),
    ],
)
async def test_limit_and_auth_failures_are_not_retried(fake, fields, code):
    fake.reply(envelope(is_error=True, **fields), exit_code=1)
    with pytest.raises(NonRetriableLLMError) as err:
        await provider(fake).complete(USER)
    assert err.value.code == code
    assert len(fake.calls) == 1


async def test_other_failures_are_retried_once(fake):
    fake.reply(envelope(is_error=True, api_error_status=529, result="Overloaded"), exit_code=1)
    with pytest.raises(LLMError, match="Overloaded") as err:
        await provider(fake).complete(USER)
    assert err.value.code == "claude_code_failed"
    assert "Overloaded" not in err.value.safe_message
    assert len(fake.calls) == 2


async def test_unparseable_output_is_an_error(fake):
    fake.reply("Segmentation fault", exit_code=139)
    with pytest.raises(LLMError, match="Segmentation fault"):
        await provider(fake).complete(USER)


async def test_missing_command(fake):
    with pytest.raises(NonRetriableLLMError) as err:
        await provider(fake).complete(USER)
    assert err.value.code == "claude_code_command_not_found"


async def test_command_with_arguments_is_rejected(fake):
    llm = ClaudeCodeProvider(
        LLMConfig(provider="claude-code", claude_code_command="claude --dangerous")
    )
    with pytest.raises(ValueError, match="Invalid claude_code_command"):
        await llm.complete(USER)


async def test_timeout_kills_claude_without_a_second_attempt(fake):
    fake.reply(envelope(result="late"), sleep=30)
    started = time.monotonic()
    with pytest.raises(LLMError) as err:
        await provider(fake, claude_code_timeout_seconds=1).complete(USER)
    assert err.value.code == "claude_code_timeout"
    assert time.monotonic() - started < 10
    assert fake.calls == []


async def test_concurrency_cap_is_shared_between_providers(fake):
    fake.reply(envelope(result="hi"), sleep=0.2)
    llms = [provider(fake, claude_code_max_concurrency=1) for _ in range(3)]

    await asyncio.gather(*(llm.complete(USER, json_mode=False) for llm in llms))

    calls = sorted(fake.calls, key=lambda c: c["start"])
    assert len(calls) == 3
    assert all(a["end"] <= b["start"] for a, b in zip(calls, calls[1:], strict=False))


async def test_agentic_defers_to_the_single_forced_review(fake):
    fake.reply(envelope(result="hi"))
    msg = await provider(fake).complete_agentic(USER, tools=[TOOL])
    assert msg == {"content": "", "tool_calls": []}
    assert fake.calls == []


@pytest.mark.parametrize("method", ["review", "walkthrough"])
async def test_review_and_walkthrough_use_their_schema(fake, method):
    fake.reply(envelope(structured_output={"summary": "ok"}))
    assert json.loads(await getattr(provider(fake), method)(USER)) == {"summary": "ok"}
    assert "properties" in json.loads(flag(fake.calls[0], "--json-schema"))


@pytest.mark.parametrize("name", ["claude-code", "claude_code"])
def test_indexing_does_not_request_omitted_temperature(name):
    from mira.index.indexer import _indexing_temperature_kwargs

    llm = create_llm(LLMConfig(provider=name, indexing_temperature="omit"))
    assert _indexing_temperature_kwargs(llm) == {"temperature": 0.0}


async def test_agentic_loop_reviews_once_without_offering_missing_tools(fake):
    fake.reply(envelope(structured_output={"comments": [], "summary": "ok"}))
    messages = [{"role": "system", "content": "Review code."}, *USER]
    result = await agentic_review_loop(provider(fake), messages, executor=None)
    assert json.loads(result.raw_arguments) == {"comments": [], "summary": "ok"}
    [call] = fake.calls
    assert call["system"] == "Review code."
    assert call["stdin"] == "review this"


async def test_agentic_loop_surfaces_the_plan_limit(fake):
    fake.reply(envelope(is_error=True, api_error_status=429, result="limit"), exit_code=1)
    with pytest.raises(NonRetriableLLMError) as err:
        await agentic_review_loop(provider(fake), USER, executor=None)
    assert err.value.code == "claude_code_usage_limit"
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    "text", ["You've hit your\nsession limit", "You've hit your session limit. " + "x" * 3000]
)
async def test_limit_text_is_recognised_in_long_or_wrapped_messages(fake, text):
    fake.reply(envelope(is_error=True, result=text), exit_code=1)
    with pytest.raises(NonRetriableLLMError) as err:
        await provider(fake).complete(USER)
    assert err.value.code == "claude_code_usage_limit"


async def test_plan_limit_is_named_in_the_review_failure(fake):
    fake.reply(envelope(is_error=True, api_error_status=429, result="limit"), exit_code=1)
    config = MiraConfig()
    config.review.walkthrough = False
    config.review.security_pass = False
    diff = "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n"
    result = await ReviewEngine(config=config, llm=provider(fake)).review_diff(diff)
    [failure] = result.failed_chunks
    assert "Claude subscription limit reached" in failure.reason
