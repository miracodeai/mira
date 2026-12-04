"""The command alias must not decide which GitHub review threads Mira owns.

GraphQL, source reads, model verification, and resolution writes are all fakes.
"""

from __future__ import annotations

import itertools
import json
import re
from unittest.mock import AsyncMock, MagicMock

import pytest

from mira.core.threads import resolve_verified_threads
from mira.models import PRInfo
from mira.providers.github import GitHubProvider


def pr_info(platform="github"):
    return PRInfo(
        "t",
        "",
        "main",
        "branch",
        "https://github.com/example/project/pull/7",
        7,
        "example",
        "project",
        platform=platform,
        head_sha="a" * 40,
    )


def node(thread_id, author):
    return {
        "id": thread_id,
        "isResolved": False,
        "isOutdated": False,
        "comments": {
            "nodes": [
                {
                    "author": {"login": author},
                    "path": "fixed.py",
                    "line": 1,
                    "body": f"**Issue {thread_id}**\n\nAn earlier concern.",
                }
            ]
        },
    }


def github_provider(order=(0, 1, 2)):
    nodes = [node("OWN", "mira-pm"), node("ALIAS", "mira"), node("HUMAN", "human")]
    provider = GitHubProvider(token="fake-test-token")
    provider._graphql_request = AsyncMock(
        return_value={
            "viewer": {"login": "mira-pm[bot]"},
            "repository": {
                "pullRequest": {
                    "reviewThreads": {
                        "nodes": [nodes[i] for i in order],
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                    }
                }
            },
        }
    )
    provider.get_file_content = AsyncMock(return_value="fixed_code = True\n")
    provider.resolve_threads = AsyncMock(side_effect=lambda _pr, ids: len(ids))
    return provider


def verifier():
    async def confirm_only_supplied_threads(messages, **_kwargs):
        ids = re.findall(r'\(id: "([^"]+)"\)', messages[1]["content"])
        return json.dumps({"results": [{"id": i, "fixed": True} for i in ids]})

    llm = MagicMock()
    llm.complete = AsyncMock(side_effect=confirm_only_supplied_threads)
    return llm


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
@pytest.mark.parametrize("command_alias", ["mira", "miracodeai", "mira-pm"])
async def test_resolution_uses_authenticated_author_independent_of_alias_and_order(
    order, command_alias
):
    provider, llm = github_provider(order), verifier()
    checked, resolved, remaining, decisions = await resolve_verified_threads(
        provider,
        llm,
        pr_info(),
        command_alias,
        False,
    )
    assert (checked, resolved, remaining) == (1, 1, [])
    assert [d.thread_id for d in decisions] == ["OWN"]
    provider.resolve_threads.assert_awaited_once_with(pr_info(), ["OWN"])
    prompt = llm.complete.await_args.args[0][1]["content"]
    assert '(id: "OWN")' in prompt
    assert '(id: "ALIAS")' not in prompt
    assert '(id: "HUMAN")' not in prompt


@pytest.mark.parametrize("include_own", [False, True])
async def test_model_cannot_resolve_another_authors_or_unknown_thread(include_own):
    provider, llm = github_provider(), MagicMock()
    llm.complete = AsyncMock(
        return_value=json.dumps(
            {
                "results": [
                    {"id": thread_id, "fixed": True}
                    for thread_id in (("OWN", "OWN") if include_own else ())
                    + ("HUMAN", "ALIAS", "UNKNOWN")
                ]
            }
        )
    )
    checked, resolved, remaining, decisions = await resolve_verified_threads(
        provider,
        llm,
        pr_info(),
        "mira-pm",
        False,
    )
    assert (checked, resolved) == (1, int(include_own))
    assert [t.thread_id for t in remaining] == ([] if include_own else ["OWN"])
    if include_own:
        provider.resolve_threads.assert_awaited_once_with(pr_info(), ["OWN"])
    else:
        provider.resolve_threads.assert_not_awaited()
    assert [d.thread_id for d in decisions] == ["OWN"]


@pytest.mark.parametrize("platform", ["gitlab", "forgejo", "bitbucket"])
async def test_other_platforms_keep_their_explicit_author_filter(platform):
    provider = MagicMock()
    provider.get_unresolved_bot_threads = AsyncMock(return_value=[])
    llm = MagicMock()
    result = await resolve_verified_threads(
        provider, llm, pr_info(platform), "configured-bot", False
    )
    assert result == (0, 0, [], [])
    provider.get_unresolved_bot_threads.assert_awaited_once_with(
        pr_info(platform), "configured-bot"
    )
    llm.complete.assert_not_called()


async def test_dry_run_uses_same_ownership_filter_without_a_resolution_write():
    provider, llm = github_provider(), verifier()
    checked, resolved, remaining, decisions = await resolve_verified_threads(
        provider,
        llm,
        pr_info(),
        "mira",
        True,
    )
    assert (checked, resolved, remaining) == (1, 1, [])
    assert [d.thread_id for d in decisions] == ["OWN"]
    provider.resolve_threads.assert_not_awaited()
