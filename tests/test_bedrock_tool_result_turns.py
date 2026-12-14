"""Regression tests for issue #461: Converse needs one user turn per tool round."""

from __future__ import annotations

import copy
import json
import sys
import types

import pytest

from mira.config import LLMConfig
from mira.core.passes import agentic_review_loop
from mira.llm.bedrock import BedrockProvider, _messages_to_bedrock

_REVIEW = {"comments": [], "summary": "LGTM"}
_PROMPT = [
    {"role": "system", "content": "You are a reviewer."},
    {"role": "user", "content": "Review this diff."},
]


def _tool_call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _tool_use_reply(*calls: tuple[str, str, dict]) -> dict:
    """A Converse response whose assistant turn calls the given tools."""
    content = [
        {"toolUse": {"toolUseId": call_id, "name": name, "input": tool_input}}
        for call_id, name, tool_input in calls
    ]
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "usage": {"inputTokens": 10, "outputTokens": 5},
        "stopReason": "tool_use",
    }


def _block_ids(message: dict, kind: str) -> list[str]:
    return [block[kind]["toolUseId"] for block in message["content"] if kind in block]


def _converse_rejection(messages: list[dict]) -> str | None:
    """The transcript rules Converse applies to Claude requests."""
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        following = messages[index + 1] if index + 1 < len(messages) else {"content": []}
        answered = _block_ids(following, "toolResult")
        missing = [i for i in _block_ids(message, "toolUse") if i not in answered]
        if missing:
            return (
                f"Expected toolResult blocks at messages.{index + 1}.content "
                f"for the following Ids: {missing}"
            )
    for previous, message in zip(messages, messages[1:], strict=False):
        if previous["role"] == message["role"]:
            return "A conversation must alternate between user and assistant roles."
    return None


class _FakeConverseClient:
    """Stands in for the bedrock-runtime client; no AWS call is made."""

    def __init__(self, replies: list[dict]) -> None:
        self._replies = list(replies)
        self.requests: list[list[dict]] = []

    def converse(self, **kwargs: object) -> dict:
        messages = copy.deepcopy(kwargs["messages"])
        assert isinstance(messages, list)
        self.requests.append(messages)
        rejection = _converse_rejection(messages)
        if rejection:
            raise RuntimeError(
                "An error occurred (ValidationException) when calling the "
                f"Converse operation: {rejection}"
            )
        return self._replies.pop(0)


class _RecordingExecutor:
    def __init__(self) -> None:
        self.paths: list[str] = []

    async def execute(self, name: str, args: dict) -> str:
        self.paths.append(args["path"])
        return f"contents of {args['path']}"


def _provider(monkeypatch: pytest.MonkeyPatch, client: _FakeConverseClient) -> BedrockProvider:
    session = types.SimpleNamespace(client=lambda service: client)
    fake_boto3 = types.SimpleNamespace(Session=lambda **kwargs: session)
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
    return BedrockProvider(
        LLMConfig(provider="bedrock", model="us.anthropic.claude-sonnet-4-6", region="us-east-1")
    )


class TestMessageConversion:
    def test_parallel_tool_results_share_one_user_message(self):
        messages = [
            {"role": "user", "content": "Review this diff."},
            {
                "role": "assistant",
                "content": "Reading both files.",
                "tool_calls": [
                    _tool_call("tooluse_a", "read_file", {"path": "a.py"}),
                    _tool_call("tooluse_b", "read_file", {"path": "b.py"}),
                ],
            },
            {"role": "tool", "tool_call_id": "tooluse_a", "content": "contents of a.py"},
            {"role": "tool", "tool_call_id": "tooluse_b", "content": "contents of b.py"},
        ]

        _, conversation = _messages_to_bedrock(messages)

        assert [m["role"] for m in conversation] == ["user", "assistant", "user"]
        assert conversation[2]["content"] == [
            {
                "toolResult": {
                    "toolUseId": "tooluse_a",
                    "content": [{"json": {"result": "contents of a.py"}}],
                }
            },
            {
                "toolResult": {
                    "toolUseId": "tooluse_b",
                    "content": [{"json": {"result": "contents of b.py"}}],
                }
            },
        ]
        assert _converse_rejection(conversation) is None

    def test_user_text_after_a_tool_result_joins_the_same_message(self):
        messages = [
            {"role": "user", "content": "Review this diff."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_tool_call("tooluse_a", "read_file", {"path": "a.py"})],
            },
            {"role": "tool", "tool_call_id": "tooluse_a", "content": "contents of a.py"},
            {"role": "user", "content": "You have reached the tool-call limit."},
        ]

        _, conversation = _messages_to_bedrock(messages)

        assert [m["role"] for m in conversation] == ["user", "assistant", "user"]
        # Claude requires the toolResult blocks ahead of any text in the turn.
        assert conversation[2]["content"] == [
            {
                "toolResult": {
                    "toolUseId": "tooluse_a",
                    "content": [{"json": {"result": "contents of a.py"}}],
                }
            },
            {"text": "You have reached the tool-call limit."},
        ]

    def test_consecutive_assistant_messages_are_merged(self):
        messages = [
            {"role": "user", "content": "Review this diff."},
            {"role": "assistant", "content": "The diff looks fine."},
            {"role": "assistant", "content": "Submitted review:\n{}"},
            {"role": "user", "content": "Second pass."},
        ]

        _, conversation = _messages_to_bedrock(messages)

        assert [m["role"] for m in conversation] == ["user", "assistant", "user"]
        assert conversation[1]["content"] == [
            {"text": "The diff looks fine."},
            {"text": "Submitted review:\n{}"},
        ]


class TestAgenticLoopOnBedrock:
    @pytest.mark.asyncio
    async def test_parallel_tool_calls_continue_to_submit_review(self, monkeypatch):
        client = _FakeConverseClient(
            [
                _tool_use_reply(
                    ("tooluse_a", "read_file", {"path": "a.py"}),
                    ("tooluse_b", "read_file", {"path": "b.py"}),
                ),
                _tool_use_reply(("tooluse_submit", "submit_review", _REVIEW)),
            ]
        )
        executor = _RecordingExecutor()

        result = await agentic_review_loop(
            _provider(monkeypatch, client), _PROMPT, executor, max_hops=3
        )

        assert result.error is None
        assert json.loads(result.raw_arguments) == _REVIEW
        assert executor.paths == ["a.py", "b.py"]
        assert len(client.requests) == 2
        follow_up = client.requests[1]
        assert [m["role"] for m in follow_up] == ["user", "assistant", "user"]
        assert _block_ids(follow_up[2], "toolResult") == ["tooluse_a", "tooluse_b"]

    @pytest.mark.asyncio
    async def test_hop_cap_nudge_follows_the_tool_result_in_one_message(self, monkeypatch):
        client = _FakeConverseClient(
            [
                _tool_use_reply(("tooluse_a", "read_file", {"path": "a.py"})),
                _tool_use_reply(("tooluse_submit", "submit_review", _REVIEW)),
            ]
        )

        result = await agentic_review_loop(
            _provider(monkeypatch, client), _PROMPT, _RecordingExecutor(), max_hops=1
        )

        assert result.hit_hop_cap is True
        assert result.error is None
        assert json.loads(result.raw_arguments) == _REVIEW
        assert len(client.requests) == 2
        forced = client.requests[1]
        assert [m["role"] for m in forced] == ["user", "assistant", "user"]
        assert _block_ids(forced[2], "toolResult") == ["tooluse_a"]
        assert forced[2]["content"][-1]["text"].startswith("You have reached the tool-call limit.")
