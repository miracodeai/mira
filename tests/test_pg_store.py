"""PgIndexStore tests against a SQLite-backed psycopg stand-in.

The real ``_PG_SCHEMA`` happens to parse under SQLite, so these tests run the
store's actual SQL (with ``%s`` swapped for ``?``) against an in-memory
database — real behavior coverage without a Postgres server.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from mira.dashboard import api
from mira.dashboard.db import AppDatabase, User
from mira.dashboard.routers import rules
from mira.index import pg_store
from mira.index.pg_store import _PG_SCHEMA, PgIndexStore
from mira.index.store import ExternalRef, IndexStore
from mira.models import PRFingerprint
from tests.dependency_ranking_cases import EXPECTED_RANKINGS, ranking_summaries


def _sqlite_query(sql, params):
    """Translate psycopg placeholders, expanding ``= ANY(%s)`` list params."""
    pieces = sql.split("%s")
    out, args = [pieces[0]], []
    for param, piece in zip(params, pieces[1:], strict=True):
        if isinstance(param, list):
            assert out[-1].endswith("= ANY("), sql
            out[-1] = out[-1][: -len("= ANY(")] + "IN (" + ", ".join("?" * len(param))
            args.extend(param)
        else:
            out[-1] += "?"
            args.append(param)
        out.append(piece)
    return "".join(out), args


class _FakeCursor:
    def __init__(self, conn: sqlite3.Connection):
        self._cur = conn.cursor()

    def execute(self, sql, params=()):
        self._cur.execute(*_sqlite_query(sql, params))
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


def test_dependency_rankings(store):
    store.upsert_batch(ranking_summaries())
    # Another repo's refs to the same paths must not leak into the ranking.
    other = PgIndexStore("acme", "gadgets", "postgresql://fake")
    other.upsert_batch(ranking_summaries())

    assert store.get_dependency_rankings() == EXPECTED_RANKINGS


def test_dependency_rankings_empty(store):
    assert store.get_dependency_rankings() == []


def test_symbol_refs_has_target_index(fake_conn):
    # Caller lookups filter by target; the primary key leads with the source.
    columns = [
        row[2]
        for row in fake_conn._conn.execute(
            "PRAGMA index_info('idx_pg_symbol_refs_target')"
        ).fetchall()
    ]

    assert columns == ["owner", "repo", "target_path", "target_symbol"]


def test_get_summaries_matches_get_summary_in_constant_queries(store, fake_conn, monkeypatch):
    summaries = ranking_summaries()
    summaries[0].external_refs = [ExternalRef("core.py", "http", "https://api", "API")]
    summaries[1].imports = ["core.py"]
    store.upsert_batch(summaries)
    paths = [s.path for s in summaries] + ["missing.py"]
    expected = {p: store.get_summary(p) for p in paths if store.get_summary(p) is not None}

    executed: list[str] = []
    real_cursor = fake_conn.cursor

    def counting_cursor():
        cur = real_cursor()
        real_execute = cur.execute

        def execute(sql, params=()):
            executed.append(sql)
            return real_execute(sql, params)

        cur.execute = execute
        return cur

    monkeypatch.setattr(fake_conn, "cursor", counting_cursor)
    monkeypatch.setattr(pg_store, "_SUMMARY_BATCH_SIZE", 2)

    assert store.get_summaries(paths) == expected
    # One query per table per batch of paths, never one per file.
    assert len(executed) == 5 * 3


def test_get_summaries_empty(store):
    assert store.get_summaries([]) == {}


def test_rankings_and_summaries_on_real_postgres(postgres_url):
    store = PgIndexStore("acme", "widgets", postgres_url)
    store.upsert_batch(ranking_summaries())
    PgIndexStore("acme", "gadgets", postgres_url).upsert_batch(ranking_summaries())
    paths = [s.path for s in ranking_summaries()]

    assert store.get_dependency_rankings() == EXPECTED_RANKINGS

    def normalized(fs):
        # Neither query orders child rows; Postgres may return them in any order.
        return replace(
            fs,
            symbols=sorted(fs.symbols, key=repr),
            imports=sorted(fs.imports),
            symbol_refs=sorted(fs.symbol_refs),
            external_refs=sorted(fs.external_refs, key=repr),
        )

    bulk = store.get_summaries(paths + ["missing.py"])
    assert list(bulk) == paths
    assert [normalized(bulk[p]) for p in paths] == [normalized(store.get_summary(p)) for p in paths]
