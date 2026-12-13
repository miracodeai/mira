"""Verified webhook deliveries leave only the decision in dashboard history."""

from __future__ import annotations

import hashlib
import hmac
import json
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from mira.config import FilterConfig, MiraConfig, ReviewConfig
from mira.dashboard import api
from mira.dashboard.db import AppDatabase
from mira.platforms.server import create_app


@pytest.fixture
def db(monkeypatch):
    database = AppDatabase(":memory:", admin_password="synthetic")
    monkeypatch.setattr(api, "_app_db", database)
    yield database
    database.close()


@pytest.fixture
def client(db):
    auth = AsyncMock()
    auth.get_bot_identity.return_value = "mira"
    auth.get_bot_ids.return_value = {"mira"}
    return TestClient(
        create_app(
            auth,
            "secret",
            "mira",
            gitlab_auth=auth,
            gitlab_webhook_secret="secret",
            forgejo_auth=auth,
            forgejo_webhook_secret="secret",
            bitbucket_auth=auth,
            bitbucket_webhook_secret="secret",
        )
    )


def _post(client, platform, event, payload, secret=b"secret"):
    body = json.dumps(payload).encode()
    sig = hmac.new(secret, body, hashlib.sha256).hexdigest()
    headers = {
        "github": {
            "X-GitHub-Event": event,
            "X-Hub-Signature-256": f"sha256={sig}",
            "X-GitHub-Delivery": "delivery-id",
        },
        "forgejo": {"X-Forgejo-Event": event, "X-Forgejo-Signature": sig},
        "gitlab": {"X-Gitlab-Event": event, "X-Gitlab-Token": secret.decode()},
        "bitbucket": {"X-Event-Key": event, "X-Hub-Signature": f"sha256={sig}"},
    }
    return client.post(f"/{platform}/webhook", content=body, headers=headers[platform])


def test_allowlist_skip_is_private_and_idempotent(client, db):
    payload = {
        "repository": {"owner": {"login": "org"}, "name": "app"},
        "action": "opened",
        "pull_request": {"number": 7, "body": "confidential", "title": "private title"},
        "sender": {"login": "Contributor"},
    }
    cfg = MiraConfig(filter=FilterConfig(allowed_authors=["contributor"]))
    with patch("mira.platforms.github.webhook.load_config", return_value=cfg):
        assert _post(client, "github", "pull_request", payload, b"wrong").status_code == 401
        assert db.list_webhook_skips() == []
        for _ in range(2):
            assert _post(client, "github", "pull_request", payload).json() == {"status": "ignored"}
    (skip,) = db.list_webhook_skips()
    assert (skip.platform, skip.repository, skip.pr_number) == ("github", "org/app", 7)
    assert skip.created_at > 0 and skip.event == "pull_request"
    assert skip.filter_name == "filter.allowed_authors"
    assert "case-sensitive" in skip.reason
    stored = str(db._rows("SELECT * FROM webhook_skips")).lower()
    for value in ("contributor", "confidential", "private title", "secret", "delivery-id"):
        assert value not in stored


@pytest.mark.parametrize(
    "platform,event,fields,status,expected",
    [
        (
            "github",
            "push",
            {"ref": "refs/heads/main", "sender": {"login": "bot[bot]"}},
            "ignored",
            "filter.blocked_authors",
        ),
        (
            "github",
            "issue_comment",
            {"action": "created", "issue": {"number": 7, "pull_request": {}}},
            "ignored",
            "mention",
        ),
        (
            "github",
            "pull_request",
            {
                "action": "opened",
                "pull_request": {"number": 7, "labels": [{"name": "mira-paused"}]},
            },
            "paused",
            "mira-paused",
        ),
        (
            "gitlab",
            "Merge Request Hook",
            {"object_attributes": {"action": "open", "iid": 7, "description": "@mira ignore"}},
            "processing",
            "ignore",
        ),
        (
            "forgejo",
            "pull_request",
            {"action": "synchronized", "pull_request": {"number": 7}},
            "processing",
            "review.review_on_synchronize",
        ),
        (
            "bitbucket",
            "pullrequest:created",
            {"pullrequest": {"id": 7, "destination": {"branch": {"name": "private-branch"}}}},
            "ignored",
            "base_branch_policy",
        ),
    ],
)
def test_dispatch_and_background_filters(client, db, platform, event, fields, status, expected):
    cfg = MiraConfig(
        filter=FilterConfig(
            blocked_authors=["bot"],
            allowed_base_branches=["main"] if platform == "bitbucket" else [],
        ),
        review=ReviewConfig(review_on_synchronize=False),
    )
    if platform == "gitlab":
        fields["project"] = {"path_with_namespace": "org/sub/app"}
    else:
        fields["repository"] = {"full_name": "org/app"}
    with patch(f"mira.platforms.{platform}.webhook.load_config", return_value=cfg):
        assert _post(client, platform, event, fields).json() == {"status": status}
    (skip,) = db.list_webhook_skips()
    assert (skip.platform, skip.event, skip.filter_name) == (platform, event, expected)
    assert skip.repository == ("org/sub/app" if platform == "gitlab" else "org/app")
    assert skip.pr_number == (None if event == "push" else 7)
    assert "private-branch" not in str(skip)


def test_failed_write_preserves_response(client, db):
    with patch.object(db, "record_webhook_skip", side_effect=RuntimeError) as write:
        response = _post(client, "github", "push", {"repository": {"full_name": "org/app"}})
    write.assert_called_once()
    assert response.status_code == 200 and response.json() == {"status": "ignored"}


def test_processing_does_not_imply_a_skip(client, db):
    payload = {
        "action": "opened",
        "repository": {"full_name": "org/app"},
        "pull_request": {"number": 7},
    }
    with patch("mira.platforms.github.webhook.handle_pull_request", new=AsyncMock()) as handler:
        assert _post(client, "github", "pull_request", payload).json() == {"status": "processing"}
    handler.assert_awaited_once()
    assert db.list_webhook_skips() == []


def test_review_already_running_is_visible_after_dispatch(client, db):
    payload = {
        "action": "opened",
        "repository": {"owner": {"login": "org"}, "name": "app"},
        "pull_request": {"number": 7},
    }
    with (
        patch("mira.platforms.github.webhook.create_provider"),
        patch("mira.platforms.handlers.review_tracker.try_start", return_value=False),
    ):
        assert _post(client, "github", "pull_request", payload).json() == {"status": "processing"}
    (skip,) = db.list_webhook_skips()
    assert skip.filter_name == "review_tracker"


def test_uninstall_respects_keep_and_deletes_pre_registration_skips(client, db):
    from mira.dashboard.auth import SESSION_COOKIE

    client.cookies.set(SESSION_COOKIE, db.create_session(1))
    db.add_pending_uninstall(37, "org")
    response = _post(
        client,
        "github",
        "push",
        {
            "installation": {"id": 37},
            "repository": {"full_name": "org/early"},
            "ref": "refs/heads/topic",
        },
    )
    assert response.json() == {"status": "ignored"}
    assert db.list_repos() == []
    path = "/api/activity/skipped-webhooks"
    assert client.post("/api/uninstalls/37/keep").status_code == 200
    (row,) = client.get(path).json()
    assert row["repository"] == "org/early"
    assert "installation_id" not in row
    db.add_pending_uninstall(37, "org")
    assert client.post("/api/uninstalls/37/delete").status_code == 200
    assert client.get(path).json() == []


def _review_request(platform, command="review"):
    body = f"@mira {command}"
    if platform == "gitlab":
        return "Note Hook", {
            "object_attributes": {"noteable_type": "MergeRequest", "note": body},
            "merge_request": {"iid": 7},
            "project": {"path_with_namespace": "org/app"},
            "user": {"username": "tester"},
        }
    repo = {"full_name": "org/app", "owner": {"login": "org"}, "name": "app"}
    if platform == "bitbucket":
        return "pullrequest:comment_created", {
            "repository": repo,
            "pullrequest": {"id": 7},
            "actor": {"nickname": "tester"},
            "comment": {"content": {"raw": body}},
        }
    return "issue_comment", {
        "action": "created",
        "repository": repo,
        "issue": {"number": 7, "pull_request": {}},
        "is_pull": True,
        "comment": {"body": body, "user": {"login": "tester"}},
    }


@pytest.mark.parametrize("platform", ["github", "gitlab", "forgejo", "bitbucket"])
def test_denied_manual_review(client, db, platform):
    cfg = MiraConfig()
    cfg.commands.blocked_users = ["tester"]
    with (
        patch("mira.platforms.handlers.load_config", return_value=cfg),
        patch(f"mira.platforms.{platform}.webhook.create_provider", return_value=AsyncMock()),
        patch("mira.platforms.handlers.create_llm") as llm,
    ):
        result = _post(client, platform, *_review_request(platform))
    assert result.json() == {"status": "processing"}
    llm.assert_not_called()
    (skip,) = db.list_webhook_skips()
    assert (skip.platform, skip.pr_number, skip.filter_name) == (platform, 7, "commands")
    assert "tester" not in str(skip)


@pytest.mark.parametrize(
    "command,remaining,expected",
    [
        ("review", [], "review_tracker"),
        ("review-rest", ["a"], "review_tracker"),
        ("review-rest", [], "review_rest"),
    ],
)
def test_skipped_manual_review(client, db, command, remaining, expected):
    from mira.dashboard.db import PRReviewProgress

    db.upsert_pr_review_progress(PRReviewProgress("org", "app", 7, ["a"], [], remaining))
    cfg = MiraConfig()
    cfg.commands.allowed_users = ["tester"]
    with (
        patch("mira.platforms.handlers.load_config", return_value=cfg),
        patch("mira.platforms.github.webhook.create_provider", return_value=AsyncMock()),
        patch("mira.platforms.handlers.create_llm"),
        patch("mira.platforms.handlers.ReviewEngine") as engine,
        patch("mira.platforms.handlers.review_tracker.try_start", return_value=False),
    ):
        result = _post(client, "github", *_review_request("github", command))
    assert result.json() == {"status": "processing"}
    engine.return_value.review_pr.assert_not_called()
    (skip,) = db.list_webhook_skips()
    assert skip.filter_name == expected


@pytest.mark.parametrize(
    "platform,event",
    [("github", "push"), ("gitlab", "Push Hook"), ("forgejo", "push"), ("bitbucket", "repo:push")],
)
@pytest.mark.parametrize(
    "branch,ready,expected",
    [
        ("topic", True, "default_branch"),
        ("main", False, "index_status"),
        ("main", True, "file_changes"),
    ],
)
def test_push_filters(client, db, platform, event, branch, ready, expected):
    db.register_repo("org", "app", platform=platform)
    if ready:
        db.set_repo_status("org", "app", "ready", platform=platform)
    payload = {"ref": f"refs/heads/{branch}"}
    if platform == "gitlab":
        payload["project"] = {"path_with_namespace": "org/app", "default_branch": "main"}
    else:
        payload["repository"] = {
            "full_name": "org/app",
            "owner": {"login": "org"},
            "name": "app",
            "default_branch": "main",
            "mainbranch": {"name": "main"},
        }
    if platform == "bitbucket":
        payload["push"] = {"changes": [{"new": {"type": "branch", "name": branch}}]}
    response = _post(client, platform, event, payload)
    early = branch == "topic" and platform in {"github", "gitlab"}
    assert response.json() == {"status": "ignored" if early else "processing"}
    (skip,) = db.list_webhook_skips()
    assert (skip.platform, skip.event, skip.filter_name) == (platform, event, expected)
    assert skip.pr_number is None


@pytest.mark.parametrize("delivery_header", ["webhook-id", "Idempotency-Key", None])
def test_gitlab_recursive_events_are_distinct_from_retries(client, db, delivery_header):
    headers = {
        "X-Gitlab-Token": "secret",
        "X-Gitlab-Event": "Note Hook",
        "X-Gitlab-Event-UUID": "shared-chain",
    }
    for iid in (1, 2, 2):
        if delivery_header:
            headers[delivery_header] = f"delivery-{iid}"
        payload = {
            "project": {"path_with_namespace": "org/app"},
            "object_attributes": {"noteable_type": "MergeRequest", "note": "Hello"},
            "merge_request": {"iid": iid},
            "user": {"username": "dev"},
        }
        response = client.post("/gitlab/webhook", json=payload, headers=headers)
        assert response.json() == {"status": "ignored"}
    expected = [2, 1] if delivery_header else [2, 2, 1]
    assert [row.pr_number for row in db.list_webhook_skips()] == expected


async def test_custom_scheduler_can_await_skip_off_the_event_loop(db):
    import threading

    from mira.platforms.github.webhook import dispatch_github_event

    class Collector:
        def __init__(self):
            self.tasks = []

        def add_task(self, func, *args, **kwargs):
            self.tasks.append((func, args, kwargs))

        async def run(self):
            for func, args, kwargs in self.tasks:
                await func(*args, **kwargs)

    tasks = Collector()
    payload = {"repository": {"full_name": "org/app"}, "ref": "refs/heads/topic"}
    status = await dispatch_github_event("push", payload, AsyncMock(), "mira", tasks)
    assert status == "ignored"
    threads = []

    def fail_write(*args, **kwargs):
        threads.append(threading.get_ident())
        raise RuntimeError("unavailable")

    with patch.object(db, "record_webhook_skip", side_effect=fail_write):
        await tasks.run()
    assert len(threads) == 1 and threads[0] != threading.get_ident()


@pytest.mark.parametrize("choice", ["keep", "delete"])
def test_dashboard_sync_preserves_uninstall_choice(client, db, monkeypatch, choice):
    from mira.dashboard.auth import SESSION_COOKIE
    from mira.dashboard.db import WebhookSkip

    monkeypatch.setenv("MIRA_GITHUB_APP_ID", "1")
    monkeypatch.setenv("MIRA_GITHUB_PRIVATE_KEY", "synthetic")
    client.cookies.set(SESSION_COOKIE, db.create_session(1))
    db.register_repo("org", "app", installation_id=37)
    db.add_pending_uninstall(37, "org")
    skip = WebhookSkip(1, "github", "org/app", 3, "pull_request", "ignore", "Ignored")
    db.record_webhook_skip(skip, installation_id=37)
    db.record_webhook_skip(skip)  # Requires the registry mapping for cleanup.

    auth = AsyncMock()
    auth.list_installations.return_value = [{"id": 38}]
    auth.list_installation_repos.return_value = [{"full_name": "other/repo"}]
    with (
        patch("mira.platforms.github.auth.GitHubAppAuth", return_value=auth),
        patch("mira.platforms.github.webhook._count_files_for_repos", new=AsyncMock()),
    ):
        assert client.post("/api/repos/sync").status_code == 200
        assert client.get("/api/uninstalls/pending").json() == [
            {"installation_id": 37, "owner": "org"}
        ]
        assert db.list_webhook_skips() == [skip, skip]
        assert client.post(f"/api/uninstalls/37/{choice}").status_code == 200
        assert client.post("/api/repos/sync").status_code == 200
    assert db.list_webhook_skips() == ([skip, skip] if choice == "keep" else [])
    assert db.get_repo("other", "repo")


async def test_batch_removal_runs_off_the_event_loop(db):
    import threading

    from mira.platforms.github.webhook import handle_repos_removed

    payload = {"repositories_removed": [{"full_name": "org/one"}, {"full_name": "org/two"}]}
    calls = []

    def remove(owner, repo):
        calls.append((owner, repo, threading.get_ident()))

    with patch.object(db, "delete_repo", side_effect=remove):
        await handle_repos_removed(payload, AsyncMock(), "mira")
    assert [(owner, repo) for owner, repo, _ in calls] == [("org", "one"), ("org", "two")]
    assert all(thread != threading.get_ident() for _, _, thread in calls)


def test_cleanup_failure_does_not_interrupt_repository_removal(client, db, caplog):
    from mira.dashboard.db import WebhookSkip

    for repo in ("first", "second"):
        db.register_repo("org", repo, installation_id=37)
        db.record_webhook_skip(
            WebhookSkip(1, "github", f"org/{repo}", 3, "pull_request", "ignore", "Ignored")
        )
    db._exec(
        "CREATE TRIGGER fail_cleanup BEFORE DELETE ON webhook_skips "
        "WHEN OLD.repository='org/first' BEGIN SELECT RAISE(ABORT, 'unavailable'); END"
    )
    response = _post(
        client,
        "github",
        "installation_repositories",
        {
            "action": "removed",
            "repositories_removed": [{"full_name": "org/first"}, {"full_name": "org/second"}],
        },
    )
    assert response.json() == {"status": "processing"}
    assert db.list_repos() == []
    assert [row.repository for row in db.list_webhook_skips()] == ["org/first"]
    assert "Could not clear webhook skip history" in caplog.text
    assert not db._sqlite_conn.in_transaction
    assert not db._skip_conn.in_transaction


@pytest.mark.parametrize("removal", ["installation", "unregistered", "legacy", "repo"])
def test_delayed_skip_cannot_restore_deleted_history(client, db, removal):
    import asyncio

    from fastapi import BackgroundTasks

    from mira.dashboard.auth import SESSION_COOKIE
    from mira.platforms.github.webhook import dispatch_github_event

    client.cookies.set(SESSION_COOKIE, db.create_session(1))
    if removal != "unregistered":
        db.register_repo("org", "app", installation_id=37)
    payload = {"repository": {"full_name": "org/app"}, "ref": "refs/heads/topic"}
    if removal != "legacy":
        payload["installation"] = {"id": 37}
    tasks = BackgroundTasks()
    status = asyncio.run(dispatch_github_event("push", payload, AsyncMock(), "mira", tasks))
    assert status == "ignored"
    if removal == "repo":
        db.delete_repo("org", "app")
    else:
        db.add_pending_uninstall(37, "org")
        assert client.post("/api/uninstalls/37/delete").status_code == 200
    asyncio.run(tasks())
    assert client.get("/api/activity/skipped-webhooks").json() == []

    assert _post(client, "github", "push", payload).json() == {"status": "ignored"}
    assert len(db.list_webhook_skips()) == 1


@pytest.mark.parametrize("removal", ["repo", "installation", "expired", "none"])
async def test_deferred_review_decision_respects_receipt_time(db, removal):
    from fastapi import BackgroundTasks

    from mira.dashboard.db import WEBHOOK_SKIP_MAX_DELAY
    from mira.platforms.github.webhook import dispatch_github_event

    db.register_repo("org", "app", installation_id=37)
    event, payload = _review_request("github")
    payload["installation"] = {"id": 37}
    auth = AsyncMock()
    auth.get_bot_identity.return_value = "mira"
    cfg = MiraConfig()
    cfg.commands.blocked_users = ["tester"]
    tasks = BackgroundTasks()
    with patch("time.time", return_value=100):
        assert await dispatch_github_event(event, payload, auth, "mira", tasks) == "processing"
    with patch("time.time", return_value=101):
        if removal == "installation":
            assert db.delete_repos_by_installation(37) == 1
        elif removal != "none":
            db.delete_repo("org", "app")

    decision_time = 102 + (WEBHOOK_SKIP_MAX_DELAY if removal == "expired" else 0)
    with (
        patch("time.time", return_value=decision_time),
        patch("mira.platforms.handlers.load_config", return_value=cfg),
        patch("mira.platforms.github.webhook.create_provider", return_value=AsyncMock()),
    ):
        if removal == "expired":
            db.delete_repo("org", "other")
        await tasks()
    if removal == "none":
        (skip,) = db.list_webhook_skips()
        assert (skip.created_at, skip.filter_name) == (decision_time, "commands")
    else:
        assert db.list_webhook_skips() == []


async def test_old_queued_skip_expires_with_deletion_markers(db):
    from fastapi import BackgroundTasks

    from mira.dashboard.db import WEBHOOK_SKIP_MAX_DELAY
    from mira.platforms.github.webhook import dispatch_github_event

    tasks = BackgroundTasks()
    payload = {"repository": {"full_name": "org/app"}, "ref": "refs/heads/topic"}
    await dispatch_github_event("push", payload, AsyncMock(), "mira", tasks)
    db.delete_repo("org", "app")
    ((digest, deleted_at),) = db._rows("SELECT scope_hash, deleted_at FROM webhook_skip_deletions")
    assert "org/app" not in digest
    with patch("time.time", return_value=deleted_at + WEBHOOK_SKIP_MAX_DELAY + 1):
        db.delete_repo("org", "other")
        await tasks()
    assert db.list_webhook_skips() == []
    assert db._rows("SELECT count(*) FROM webhook_skip_deletions") == [(1,)]
