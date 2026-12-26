"""PgIndexStore tests against a SQLite-backed psycopg stand-in.

The real ``_PG_SCHEMA`` happens to parse under SQLite, so these tests run the
store's actual SQL (with ``%s`` swapped for ``?``) against an in-memory
database — real behavior coverage without a Postgres server.
"""

from __future__ import annotations

import sqlite3
import time
from types import SimpleNamespace

import pytest

from mira.dashboard import api
from mira.dashboard.db import AppDatabase, User
from mira.dashboard.routers import rules
from mira.index import pg_store
from mira.index.pg_store import _PG_SCHEMA, PgIndexStore
from mira.index.store import IndexStore
from mira.models import PRFingerprint
from tests.go_package_cases import check_directory_targets_are_go_only, check_go_package_edges


class _FakeCursor:
    def __init__(self, conn: sqlite3.Connection):
        self._cur = conn.cursor()

    def execute(self, sql, params=()):
        self._cur.execute(sql.replace("%s", "?"), params)
        return self

    def executemany(self, sql, seq_of_params):
        self._cur.executemany(sql.replace("%s", "?"), seq_of_params)
        return self

    def fetchone(self):
        return self._cur.fetchone()

    def fetchall(self):
        return self._cur.fetchall()

    def close(self):
        self._cur.close()


class _FakeConn:
    def __init__(self):
        self._conn = sqlite3.connect(":memory:")
        # SERIAL isn't a rowid alias in SQLite — ids would insert as NULL.
        self._conn.executescript(_PG_SCHEMA.replace("SERIAL PRIMARY KEY", "INTEGER PRIMARY KEY"))

    def cursor(self):
        return _FakeCursor(self._conn)

    def commit(self):
        self._conn.commit()


@pytest.fixture
def fake_conn(monkeypatch):
    conn = _FakeConn()
    monkeypatch.setattr(pg_store, "_get_conn", lambda url: conn)
    return conn


@pytest.fixture
def store(fake_conn):
    return PgIndexStore("acme", "widgets", "postgresql://fake")


def _fp(number, *, head_sha="sha", updated_at=0.0, paths=None, symbols=None):
    return PRFingerprint(
        pr_number=number,
        head_sha=head_sha,
        title=f"PR {number}",
        body="",
        paths=paths or [],
        symbols=symbols or [],
        updated_at=updated_at,
    )


def test_org_wide_learnings_expose_registry_owner(fake_conn, monkeypatch):
    app_db = AppDatabase(url="", admin_password="admin")
    app_db.register_repo("clients/gasilova/splashart", "site", platform="gitlab")
    monkeypatch.setattr(api, "_app_db", app_db)
    monkeypatch.setenv("DATABASE_URL", "postgresql://fake")
    fake_conn._conn.execute(
        "INSERT INTO learned_rules (owner, repo, rule_text) VALUES (?, ?, ?)",
        ("_gitlab/clients/gasilova/splashart", "site", "Keep controllers thin."),
    )

    rows = pg_store.list_learned_rules_org_wide("postgresql://fake")

    assert len(rows) == 1
    assert rows[0]["owner"] == "clients/gasilova/splashart"
    assert rows[0]["repo"] == "site"

    listed = rules.list_org_learned_rules()
    request = SimpleNamespace(
        state=SimpleNamespace(user=User(id=1, username="admin", is_admin=True))
    )
    detail = rules.get_learned_rule_detail(
        listed[0].owner,
        listed[0].repo,
        listed[0].id,
        request,  # type: ignore[arg-type]
    )

    assert detail.rule_text == "Keep controllers thin."
    app_db.close()


def test_org_wide_poller_packages_keep_storage_owner(fake_conn):
    fake_conn._conn.execute(
        "INSERT INTO package_manifests "
        "(owner, repo, name, kind, version, file_path) VALUES (?, ?, ?, ?, ?, ?)",
        ("_gitlab/clients/gasilova/splashart", "site", "react", "npm", "19.0.0", "package.json"),
    )

    rows = pg_store.list_packages_org_wide("postgresql://fake")

    assert rows[0]["owner"] == "_gitlab/clients/gasilova/splashart"


def test_fingerprint_upsert_and_list(store):
    store.upsert_pr_fingerprint(_fp(7, paths=["a.py", "b.py"], symbols=["foo"]))

    rows = store.list_pr_fingerprints()
    assert len(rows) == 1
    got = rows[0]
    assert got.pr_number == 7
    assert got.title == "PR 7"
    assert got.paths == ["a.py", "b.py"]
    assert got.symbols == ["foo"]
    assert got.updated_at > 0


def test_fingerprint_upsert_replaces_on_conflict(store):
    store.upsert_pr_fingerprint(_fp(7, head_sha="old", paths=["a.py"]))
    store.upsert_pr_fingerprint(_fp(7, head_sha="new", paths=["a.py", "c.py"]))

    rows = store.list_pr_fingerprints()
    assert len(rows) == 1
    assert rows[0].head_sha == "new"
    assert rows[0].paths == ["a.py", "c.py"]


def test_fingerprint_upsert_prunes_stale_rows(store):
    now = time.time()
    store.upsert_pr_fingerprint(_fp(1, updated_at=now - IndexStore._FINGERPRINT_TTL - 3600))
    store.upsert_pr_fingerprint(_fp(2, updated_at=now - 60))
    store.upsert_pr_fingerprint(_fp(3))

    numbers = {fp.pr_number for fp in store.list_pr_fingerprints()}
    assert numbers == {2, 3}


def test_add_and_list_review_comments(store):
    store.add_review_comments(
        1,
        42,
        "https://github.com/acme/widgets/pull/42",
        [
            {"path": "a.py", "line": 3, "severity": "warning", "title": "t1", "body": "b1"},
            {"path": "b.py", "line": 9, "severity": "blocker", "title": "t2", "body": "b2"},
        ],
    )

    rows = store.list_review_comments(42)
    assert [(r.path, r.line, r.severity) for r in rows] == [
        ("a.py", 3, "warning"),
        ("b.py", 9, "blocker"),
    ]


def test_record_and_list_replies(store):
    row = store.record_reply(
        42,
        "https://github.com/acme/widgets/pull/42",
        author="alice",
        body="looks fixed",
        comment_path="a.py",
        comment_line=3,
    )
    assert row.id > 0

    rows = store.list_replies(42)
    assert len(rows) == 1
    assert rows[0].author == "alice"
    assert rows[0].body == "looks fixed"


def test_fingerprints_scoped_by_repo(fake_conn):
    a = PgIndexStore("acme", "widgets", "postgresql://fake")
    b = PgIndexStore("acme", "gadgets", "postgresql://fake")
    now = time.time()

    # A stale row in repo B must survive repo A's prune-on-write.
    b.upsert_pr_fingerprint(_fp(1, updated_at=now - IndexStore._FINGERPRINT_TTL - 3600))
    a.upsert_pr_fingerprint(_fp(1, updated_at=now))

    assert [fp.pr_number for fp in a.list_pr_fingerprints()] == [1]
    assert [fp.pr_number for fp in b.list_pr_fingerprints()] == [1]
    assert b.list_pr_fingerprints()[0].updated_at < now - IndexStore._FINGERPRINT_TTL


def _feedback(signal, pr_author):
    return {
        "pr_number": 1,
        "pr_url": "",
        "comment_path": "a.py",
        "comment_line": 1,
        "comment_category": "bug",
        "comment_severity": "warning",
        "comment_title": "t",
        "signal": signal,
        "actor": "maintainer",
        "pr_author": pr_author,
    }


def test_review_quality_by_author(store):
    store.record_review(1, "a", "", 3, 1, 2, author="alice", created_at=100.0)
    store.record_review(2, "b", "", 1, 0, 1, suggestions=4, author="alice", created_at=200.0)
    store.record_review(3, "c", "", 5, 5, 5, author="bob", created_at=200.0)
    other = PgIndexStore("acme", "gadgets", "postgresql://fake")
    other.record_review(4, "d", "", 9, 9, 9, author="alice", created_at=200.0)

    assert store.get_review_quality_by_author("alice") == {
        "reviews": 2,
        "blockers": 1,
        "warnings": 3,
        "suggestions": 4,
        "comments_posted": 4,
    }
    assert store.get_review_quality_by_author("alice", since=150.0)["reviews"] == 1
    assert store.get_review_quality_by_author("nobody") == {
        "reviews": 0,
        "blockers": 0,
        "warnings": 0,
        "suggestions": 0,
        "comments_posted": 0,
    }


def test_feedback_quality_by_author(store):
    store.record_bulk_feedback(
        [
            _feedback("accepted", "alice"),
            _feedback("accepted", "alice"),
            _feedback("human_review", "alice"),
            _feedback("rejected", "bob"),
        ]
    )
    store.record_feedback(1, "", "a.py", 1, "bug", "warning", "t", "rejected", "x", "alice")
    other = PgIndexStore("acme", "gadgets", "postgresql://fake")
    other.record_bulk_feedback([_feedback("accepted", "alice")])

    assert store.get_feedback_quality_by_author("alice") == {
        "accepted": 2,
        "rejected": 1,
        "human_review": 1,
    }
    assert store.get_feedback_quality_by_author("nobody") == {
        "accepted": 0,
        "rejected": 0,
        "human_review": 0,
    }


def test_go_callers_are_found_by_package(store):
    check_go_package_edges(store)


def test_directory_targets_only_match_go_files(store):
    check_directory_targets_are_go_only(store)
