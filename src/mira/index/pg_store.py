"""PostgreSQL-backed index store — implements the same interface as IndexStore.

One shared database with `owner`/`repo` columns on every table for scoping.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from typing import Any
from uuid import uuid4

from mira.index._package_search import PackageGroups
from mira.index._store_shared import _StoreSharedMixin
from mira.index.store import (
    _DEPENDENCY_REF_COLUMNS,
    BlastRadiusEntry,
    DependencyRanking,
    DirectorySummary,
    ExternalRef,
    FeedbackEventRow,
    FileSummary,
    IndexingSuperseded,
    IndexRun,
    IndexStore,
    LearnedRuleRow,
    ManifestPackageMigrationError,
    ReplyRow,
    ReviewCommentRow,
    ReviewContext,
    ReviewEvent,
    SymbolInfo,
    _manifest_packages_for_write,
    _rank_dependency_rows,
)
from mira.models import PRFingerprint

logger = logging.getLogger(__name__)

_INDEX_RUNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS index_runs (
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    token TEXT NOT NULL,
    pending BOOLEAN NOT NULL,
    PRIMARY KEY (owner, repo)
);
"""

_PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    path TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL DEFAULT '',
    loc INTEGER NOT NULL DEFAULT 0,
    updated_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    PRIMARY KEY (owner, repo, path)
);

CREATE TABLE IF NOT EXISTS symbols (
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    file_path TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'function',
    signature TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (owner, repo, file_path, name)
);

CREATE TABLE IF NOT EXISTS imports (
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    source_path TEXT NOT NULL,
    target_path TEXT NOT NULL,
    PRIMARY KEY (owner, repo, source_path, target_path)
);

CREATE TABLE IF NOT EXISTS symbol_refs (
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_symbol TEXT NOT NULL,
    target_path TEXT NOT NULL,
    target_symbol TEXT NOT NULL,
    PRIMARY KEY (owner, repo, source_path, source_symbol, target_path, target_symbol)
);

-- Caller lookups (blast radius, dependency ranking) filter by target; the
-- primary key's source columns stop it serving them past (owner, repo).
CREATE INDEX IF NOT EXISTS idx_pg_symbol_refs_target
    ON symbol_refs(owner, repo, target_path, target_symbol);

CREATE TABLE IF NOT EXISTS directories (
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    path TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    file_count INTEGER NOT NULL DEFAULT 0,
    updated_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    PRIMARY KEY (owner, repo, path)
);

CREATE TABLE IF NOT EXISTS external_refs (
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    file_path TEXT NOT NULL,
    kind TEXT NOT NULL,
    target TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (owner, repo, file_path, kind, target)
);

CREATE TABLE IF NOT EXISTS review_events (
    id SERIAL PRIMARY KEY,
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    pr_number INTEGER NOT NULL DEFAULT 0,
    pr_title TEXT NOT NULL DEFAULT '',
    pr_url TEXT NOT NULL DEFAULT '',
    comments_posted INTEGER NOT NULL DEFAULT 0,
    blockers INTEGER NOT NULL DEFAULT 0,
    warnings INTEGER NOT NULL DEFAULT 0,
    suggestions INTEGER NOT NULL DEFAULT 0,
    files_reviewed INTEGER NOT NULL DEFAULT 0,
    lines_changed INTEGER NOT NULL DEFAULT 0,
    tokens_used INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    categories TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    author_avatar_url TEXT NOT NULL DEFAULT '',
    reviewed_paths TEXT NOT NULL DEFAULT '',
    outcome_json TEXT NOT NULL DEFAULT '',
    created_at DOUBLE PRECISION NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS review_comments (
    id SERIAL PRIMARY KEY,
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    review_id INTEGER NOT NULL DEFAULT 0,
    pr_number INTEGER NOT NULL DEFAULT 0,
    pr_url TEXT NOT NULL DEFAULT '',
    path TEXT NOT NULL DEFAULT '',
    line INTEGER NOT NULL DEFAULT 0,
    severity TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    github_comment_id BIGINT NOT NULL DEFAULT 0,
    created_at DOUBLE PRECISION NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS pr_replies (
    id SERIAL PRIMARY KEY,
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    pr_number INTEGER NOT NULL DEFAULT 0,
    pr_url TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    author_avatar_url TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    comment_path TEXT NOT NULL DEFAULT '',
    comment_line INTEGER NOT NULL DEFAULT 0,
    github_comment_id BIGINT NOT NULL DEFAULT 0,
    in_reply_to_id BIGINT NOT NULL DEFAULT 0,
    created_at DOUBLE PRECISION NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS pr_fingerprints (
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    pr_number INTEGER NOT NULL,
    head_sha TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    paths TEXT NOT NULL DEFAULT '[]',
    symbols TEXT NOT NULL DEFAULT '[]',
    updated_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    PRIMARY KEY (owner, repo, pr_number)
);

CREATE TABLE IF NOT EXISTS review_context (
    id SERIAL PRIMARY KEY,
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    created_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    updated_at DOUBLE PRECISION NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS feedback_events (
    id SERIAL PRIMARY KEY,
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    pr_number INTEGER NOT NULL DEFAULT 0,
    pr_url TEXT NOT NULL DEFAULT '',
    comment_path TEXT NOT NULL DEFAULT '',
    comment_line INTEGER NOT NULL DEFAULT 0,
    comment_category TEXT NOT NULL DEFAULT '',
    comment_severity TEXT NOT NULL DEFAULT '',
    comment_title TEXT NOT NULL DEFAULT '',
    signal TEXT NOT NULL DEFAULT '',
    actor TEXT NOT NULL DEFAULT '',
    pr_author TEXT NOT NULL DEFAULT '',
    created_at DOUBLE PRECISION NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS learned_rules (
    id SERIAL PRIMARY KEY,
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    rule_text TEXT NOT NULL DEFAULT '',
    source_signal TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT '',
    path_pattern TEXT NOT NULL DEFAULT '',
    sample_count INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'approved',
    created_by TEXT NOT NULL DEFAULT '',
    created_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    updated_at DOUBLE PRECISION NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS package_manifests (
    id SERIAL PRIMARY KEY,
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT '',
    version TEXT NOT NULL DEFAULT '',
    file_path TEXT NOT NULL DEFAULT '',
    is_dev INTEGER NOT NULL DEFAULT 0,
    updated_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    scan_eligible INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_pg_pkg_manifest_name
    ON package_manifests(owner, repo, name);

CREATE TABLE IF NOT EXISTS vulnerabilities (
    id SERIAL PRIMARY KEY,
    owner TEXT NOT NULL,
    repo TEXT NOT NULL,
    package_name TEXT NOT NULL,
    ecosystem TEXT NOT NULL,
    package_version TEXT NOT NULL DEFAULT '',
    cve_id TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    severity TEXT NOT NULL DEFAULT 'unknown',
    advisory_url TEXT NOT NULL DEFAULT '',
    fixed_in TEXT NOT NULL DEFAULT '',
    first_seen_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    last_seen_at DOUBLE PRECISION NOT NULL DEFAULT 0,
    UNIQUE(owner, repo, package_name, ecosystem, package_version, cve_id)
);

CREATE INDEX IF NOT EXISTS idx_pg_vuln_package
    ON vulnerabilities(owner, repo, package_name, ecosystem, package_version);
CREATE INDEX IF NOT EXISTS idx_pg_vuln_severity
    ON vulnerabilities(severity);
"""

# Paths per query in ``get_summaries``; bounds each result set and array.
_SUMMARY_BATCH_SIZE = 1000

# Module-level shared connection — initialized lazily
_pg_conn = None
_schema_initialized = False
_lock = threading.Lock()
_index_write_connection: ContextVar[tuple[PgIndexStore, Any] | None] = ContextVar(
    "index_write_connection", default=None
)


def index_write_connection(url: str) -> Any | None:
    """Return the guarded connection for a dashboard write on the same database."""
    scoped = _index_write_connection.get()
    return scoped[1] if scoped is not None and scoped[0]._url == url else None


@contextmanager
def _index_transaction(url: str) -> Iterator[Any]:
    from mira.db.postgres import connect

    # Use a dedicated connection so no shared-cursor retry or commit can
    # detach the ownership check from the writes it protects.
    with connect(url) as conn, conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
        yield conn


def _drop_pg_conn() -> None:
    """Close and discard the module-level shared connection."""
    global _pg_conn
    with _lock:
        if _pg_conn is not None:
            with suppress(Exception):
                _pg_conn.close()
            _pg_conn = None


def _legacy_manifest_constraint(cur: Any) -> str | None:
    cur.execute(
        "SELECT i.indisprimary, c.conname, ARRAY(SELECT a.attname "
        "FROM unnest(i.indkey) WITH ORDINALITY AS k(attnum, position) "
        "LEFT JOIN pg_attribute a ON a.attrelid=i.indrelid AND a.attnum=k.attnum "
        "ORDER BY k.position) "
        "FROM pg_index i LEFT JOIN pg_constraint c ON c.conindid=i.indexrelid "
        "AND c.conrelid=i.indrelid AND c.contype='u' "
        "WHERE i.indrelid='package_manifests'::regclass AND i.indisunique"
    )
    legacy = None
    for primary, constraint, columns in cur.fetchall():
        if primary and tuple(columns) == ("id",):
            continue
        if (
            legacy is not None
            or constraint is None
            or tuple(columns) != ("owner", "repo", "name", "kind", "file_path")
        ):
            raise ManifestPackageMigrationError("Unsupported package manifest uniqueness")
        legacy = constraint
    return legacy


def _migrate_manifest_package_version_identity(url: str) -> None:
    try:
        from psycopg import sql

        from mira.db.postgres import connect

        # Schema upgrades must not open a transaction on the shared writer connection.
        with connect(url) as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("LOCK TABLE package_manifests IN ACCESS EXCLUSIVE MODE")
            legacy = _legacy_manifest_constraint(cur)
            cur.execute(
                "ALTER TABLE package_manifests ADD COLUMN IF NOT EXISTS "
                "scan_eligible INTEGER NOT NULL DEFAULT 1"
            )
            if legacy is not None:
                cur.execute(
                    sql.SQL("ALTER TABLE package_manifests DROP CONSTRAINT {}").format(
                        sql.Identifier(legacy)
                    )
                )
    except ManifestPackageMigrationError:
        raise
    except Exception as exc:
        raise ManifestPackageMigrationError(f"Package manifest migration failed: {exc}") from exc


def _get_conn(url: str) -> Any:
    """Get the shared Postgres connection, initializing schema on first use."""
    global _pg_conn, _schema_initialized
    with _lock:
        from psycopg.errors import UndefinedColumn

        from mira.db.postgres import connect

        if _pg_conn is None:
            _pg_conn = connect(url)
        if not _schema_initialized:
            with _pg_conn.cursor() as cur:
                cur.execute(_PG_SCHEMA)
                # Lightweight migration for columns added post-schema.
                cur.execute(
                    "ALTER TABLE files ADD COLUMN IF NOT EXISTS loc INTEGER NOT NULL DEFAULT 0"
                )
                for col in ("author", "author_avatar_url", "reviewed_paths", "outcome_json"):
                    cur.execute(
                        f"ALTER TABLE review_events ADD COLUMN IF NOT EXISTS {col} "
                        "TEXT NOT NULL DEFAULT ''"
                    )
                cur.execute(
                    "ALTER TABLE feedback_events ADD COLUMN IF NOT EXISTS pr_author "
                    "TEXT NOT NULL DEFAULT ''"
                )
                cur.execute(
                    "ALTER TABLE learned_rules ADD COLUMN IF NOT EXISTS status "
                    "TEXT NOT NULL DEFAULT 'approved'"
                )
                cur.execute(
                    "ALTER TABLE learned_rules ADD COLUMN IF NOT EXISTS created_by "
                    "TEXT NOT NULL DEFAULT ''"
                )
                try:
                    needs_migration = _legacy_manifest_constraint(cur) is not None
                    if not needs_migration:
                        try:
                            cur.execute("SELECT scan_eligible FROM package_manifests LIMIT 0")
                        except UndefinedColumn:
                            needs_migration = True
                except ManifestPackageMigrationError:
                    raise
                except Exception as exc:
                    raise ManifestPackageMigrationError(
                        f"Package manifest identity validation failed: {exc}"
                    ) from exc
            if needs_migration:
                _migrate_manifest_package_version_identity(url)
            _schema_initialized = True
        return _pg_conn


@contextmanager
def _pg_cursor(url: str) -> Iterator[Any]:
    """Yield a cursor that reconnects once on stale-connection errors."""
    from mira.db.postgres import ReconnectingCursor

    def refresh() -> Any:
        _drop_pg_conn()
        return _get_conn(url)

    conn = _get_conn(url)
    with ReconnectingCursor(conn.cursor(), on_reconnect=refresh) as cur:
        yield cur


def _registry_owner(storage_owner: str) -> str:
    """Translate the Postgres storage namespace back to the registry owner.

    Non-GitHub repositories are stored under a synthetic ``_{platform}/``
    prefix so equal owner/repo pairs from different providers cannot collide.
    Dashboard responses must never expose that implementation detail: callers
    use the clean owner to resolve the repository and ``IndexStore.open`` adds
    the storage prefix again after determining its platform.
    """
    for platform in ("gitlab", "forgejo", "bitbucket"):
        prefix = f"_{platform}/"
        if storage_owner.startswith(prefix):
            return storage_owner[len(prefix) :]
    return storage_owner


def rename_repo_pg(url: str, owner: str, old: str, new: str) -> None:
    """Move every index row for owner/old to owner/new in one transaction."""
    tables = (
        "files", "symbols", "imports", "symbol_refs", "directories", "external_refs",
        "review_events", "review_comments", "pr_replies", "pr_fingerprints",
        "review_context", "feedback_events", "learned_rules", "package_manifests",
        "vulnerabilities",
    )  # fmt: skip
    # A dedicated connection: the shared cursor's reconnect-and-retry would commit
    # the remaining updates outside this transaction.
    with _index_transaction(url) as conn:
        for table in tables:
            conn.execute(
                f"UPDATE {table} SET repo=%s WHERE owner=%s AND repo=%s", (new, owner, old)
            )
        # Move the indexing lease too, keeping its recovery flag. A run still writing
        # under the old name then finds no lease and stops instead of orphaning rows.
        if conn.execute("SELECT to_regclass('index_runs')").fetchone()[0] is not None:
            conn.execute(
                "UPDATE index_runs SET repo=%s WHERE owner=%s AND repo=%s AND NOT EXISTS "
                "(SELECT 1 FROM index_runs WHERE owner=%s AND repo=%s)",
                (new, owner, old, owner, new),
            )
            conn.execute("DELETE FROM index_runs WHERE owner=%s AND repo=%s", (owner, old))


def list_learned_rules_org_wide(
    url: str, limit: int = 1000, status: str | None = None
) -> list[dict]:
    """List learned rules across every repo, optionally filtered by status.
    Used by the org-wide learnings dashboard so admins can review, approve, and
    manage what Mira has synthesized across the org."""
    where = "WHERE status = %s" if status else ""
    params: tuple = (status, limit) if status else (limit,)
    with _pg_cursor(url) as cur:
        cur.execute(
            "SELECT id, owner, repo, rule_text, source_signal, category, "
            "path_pattern, sample_count, active, status, created_by, "
            "created_at, updated_at "
            f"FROM learned_rules {where} "
            "ORDER BY updated_at DESC LIMIT %s",
            params,
        )
        rows = cur.fetchall()
    return [
        {
            "id": r[0],
            "owner": _registry_owner(r[1]),
            "repo": r[2],
            "rule_text": r[3],
            "source_signal": r[4],
            "category": r[5],
            "path_pattern": r[6],
            "sample_count": r[7],
            "active": bool(r[8]),
            "status": r[9],
            "created_by": r[10],
            "created_at": r[11],
            "updated_at": r[12],
        }
        for r in rows
    ]


def count_vulnerabilities_org_wide(url: str) -> dict[str, int]:
    """Count open vulnerabilities org-wide by severity, for the dashboard widget."""
    with _pg_cursor(url) as cur:
        cur.execute("SELECT severity, COUNT(*) FROM vulnerabilities GROUP BY severity")
        rows = cur.fetchall()
    return {r[0]: r[1] for r in rows}


def list_vulnerabilities_org_wide(url: str, limit: int = 1000) -> list[dict]:
    """List every open vulnerability across the org, ordered by severity."""
    with _pg_cursor(url) as cur:
        cur.execute(
            "SELECT owner, repo, package_name, ecosystem, package_version, "
            "cve_id, summary, severity, advisory_url, fixed_in, last_seen_at "
            "FROM vulnerabilities "
            "ORDER BY CASE severity "
            "WHEN 'critical' THEN 0 WHEN 'high' THEN 1 "
            "WHEN 'moderate' THEN 2 WHEN 'low' THEN 3 ELSE 4 END, "
            "LOWER(package_name) "
            "LIMIT %s",
            (limit,),
        )
        rows = cur.fetchall()
    return [
        {
            "owner": _registry_owner(r[0]),
            "repo": r[1],
            "package_name": r[2],
            "ecosystem": r[3],
            "package_version": r[4],
            "cve_id": r[5],
            "summary": r[6],
            "severity": r[7],
            "advisory_url": r[8],
            "fixed_in": r[9],
            "last_seen_at": r[10],
        }
        for r in rows
    ]


def list_packages_org_wide(url: str) -> list[dict]:
    """List every (owner, repo, ecosystem, name, version, file_path) tuple
    across the whole org. Used by the OSV poller to know what to query;
    file_path lets the poller prefer lockfile rows over manifest rows."""
    with _pg_cursor(url) as cur:
        cur.execute(
            "SELECT DISTINCT owner, repo, kind, name, version, file_path, scan_eligible "
            "FROM package_manifests "
            "WHERE kind IN ('npm', 'pip', 'go', 'rust', 'composer') AND version <> ''"
        )
        rows = cur.fetchall()
    return [
        {
            # The vulnerability poller opens PgIndexStore directly, so this
            # internal helper must retain the storage-scoped owner.
            "owner": r[0],
            "repo": r[1],
            "kind": r[2],
            "name": r[3],
            "version": r[4],
            "file_path": r[5],
            "scan_eligible": bool(r[6]),
        }
        for r in rows
    ]


def _package_search_query(
    name: str | None,
    version: str | None,
    kind: str | None,
    is_dev: bool | None,
    limit: int | None,
) -> tuple[str, tuple]:
    """Share the existing backend matching/order between raw and grouped reads."""
    clauses: list[str] = []
    params: list = []
    if name:
        clauses.append("name ILIKE %s")
        params.append(f"%{name}%")
    if version:
        clauses.append("version ILIKE %s")
        params.append(f"%{version}%")
    if kind:
        clauses.append("kind = %s")
        params.append(kind)
    if is_dev is not None:
        clauses.append("is_dev = %s")
        params.append(1 if is_dev else 0)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = (
        "SELECT owner, repo, name, kind, version, file_path, is_dev "
        f"FROM package_manifests {where} "
        "ORDER BY LOWER(name), owner, repo "
    )
    if limit is not None:
        sql += "LIMIT %s"
        params.append(limit)
    return sql, tuple(params)


def search_packages_org_wide(
    url: str,
    name: str | None = None,
    version: str | None = None,
    kind: str | None = None,
    is_dev: bool | None = None,
    limit: int = 500,
) -> list[dict]:
    """Search for packages across every repo in the org.

    Returns rows of {owner, repo, name, kind, version, file_path, is_dev}.
    Case-insensitive name and version match (ILIKE with implicit wildcards).
    Empty/None filters are ignored. Backs the org-wide package search page —
    used for incident response ("which repos use lodash@4.17.20 after this
    CVE?") and upgrade audits.
    """
    sql, params = _package_search_query(name, version, kind, is_dev, limit)

    with _pg_cursor(url) as cur:
        cur.execute(sql, tuple(params))
        rows = cur.fetchall()

    return [
        {
            "owner": _registry_owner(r[0]),
            "repo": r[1],
            "name": r[2],
            "kind": r[3],
            "version": r[4],
            "file_path": r[5],
            "is_dev": bool(r[6]),
        }
        for r in rows
    ]


def search_package_groups_org_wide(
    url: str,
    name: str | None = None,
    version: str | None = None,
    kind: str | None = None,
    is_dev: bool | None = None,
    limit: int = 500,
) -> list[dict]:
    """Stream final groups in the existing database order on a server cursor."""
    from mira.db.postgres import connect

    groups = PackageGroups(limit, postgres_order=True)
    sql, params = _package_search_query(name, version, kind, is_dev, None)
    _get_conn(url)  # Preserve the raw helper's lazy schema initialization.
    with connect(url) as conn, conn.transaction():
        conn.execute("SET TRANSACTION READ ONLY")
        with conn.cursor(name="mira_package_search") as cursor:
            cursor.itersize = 128
            cursor.execute(sql, params)
            for r in cursor:
                groups.add(
                    {
                        "owner": _registry_owner(r[0]),
                        "repo": r[1],
                        "name": r[2],
                        "kind": r[3],
                        "version": r[4],
                        "file_path": r[5],
                        "is_dev": bool(r[6]),
                    }
                )
    return groups.finish()


class PgIndexStore(_StoreSharedMixin):
    """PostgreSQL-backed index store with owner/repo scoping.

    Implements the same public interface as IndexStore. Shares a single
    connection across all instances.
    """

    def __init__(self, owner: str, repo: str, url: str) -> None:
        self._owner = owner
        self._repo = repo
        self._url = url
        _get_conn(url)  # eager connect + schema init

    def claim_index_run(self) -> IndexRun:
        if _index_write_connection.get() is not None:
            raise RuntimeError("Cannot claim an index run inside another transaction")
        token = uuid4().hex
        key = (self._owner, self._repo)
        with _index_transaction(self._url) as conn:
            # An existing installation can start multiple workers at once.
            if conn.execute("SELECT to_regclass('index_runs')").fetchone()[0] is None:
                conn.execute("SELECT pg_advisory_xact_lock(hashtext('mira.index_runs'), 371)")
                conn.execute(_INDEX_RUNS_SCHEMA)
            conn.execute(
                "INSERT INTO index_runs (owner, repo, token, pending) VALUES (%s, %s, %s, FALSE) "
                "ON CONFLICT (owner, repo) DO NOTHING",
                (*key, token),
            )
            (pending,) = conn.execute(
                "SELECT pending FROM index_runs WHERE owner=%s AND repo=%s FOR UPDATE", key
            ).fetchone()
            conn.execute(
                "UPDATE index_runs SET token=%s, pending=TRUE WHERE owner=%s AND repo=%s",
                (token, *key),
            )
        return IndexRun(token, pending)

    @contextmanager
    def index_write(self, run: IndexRun) -> Iterator[None]:
        if _index_write_connection.get() is not None:
            raise RuntimeError("Nested index write")
        with _index_transaction(self._url) as conn:
            row = conn.execute(
                "SELECT token FROM index_runs WHERE owner=%s AND repo=%s FOR UPDATE",
                (self._owner, self._repo),
            ).fetchone()
            if row != (run.token,):
                raise IndexingSuperseded
            context = _index_write_connection.set((self, conn))
            try:
                yield
            finally:
                _index_write_connection.reset(context)

    def finish_index_run(self, run: IndexRun) -> None:
        with self.index_write(run), self._cursor() as cur:
            cur.execute(
                "UPDATE index_runs SET pending=FALSE WHERE owner=%s AND repo=%s",
                (self._owner, self._repo),
            )

    def _refresh_conn(self) -> Any:
        """Drop the shared module connection and bind a fresh handle."""
        _drop_pg_conn()
        return _get_conn(self._url)

    @contextmanager
    def _cursor(self) -> Iterator[Any]:
        """Cursor on the current shared connection; reconnects once on idle drop."""
        from mira.db.postgres import ReconnectingCursor

        scoped = _index_write_connection.get()
        if scoped is not None and scoped[0] is self:
            with scoped[1].cursor() as cur:
                yield cur
            return
        with ReconnectingCursor(
            _get_conn(self._url).cursor(), on_reconnect=self._refresh_conn
        ) as cur:
            yield cur

    def _commit(self) -> None:
        # Always commit the current shared connection — a reconnect (from this
        # or any other store instance) closes the old handle, so caching one
        # per instance would commit on a dead connection.
        scoped = _index_write_connection.get()
        if scoped is None or scoped[0] is not self:
            _get_conn(self._url).commit()

    def _exec(self, sql: str, params: tuple = ()):
        """Execute a query and return the cursor."""
        with self._cursor() as cur:
            cur.execute(sql, params)
            return cur

    def _fetchone(self, sql: str, params: tuple = ()):
        with self._cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchone()

    def _fetchall(self, sql: str, params: tuple = ()):
        with self._cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()

    # ── File summaries ──

    def get_summary(self, path: str) -> FileSummary | None:
        row = self._fetchone(
            "SELECT path, language, summary, content_hash, loc, updated_at FROM files "
            "WHERE owner=%s AND repo=%s AND path=%s",
            (self._owner, self._repo, path),
        )
        if row is None:
            return None
        fs = FileSummary(
            path=row[0],
            language=row[1],
            summary=row[2],
            content_hash=row[3],
            loc=row[4] or 0,
            updated_at=row[5],
        )
        fs.symbols = self._load_symbols(path)
        fs.imports = self._load_imports(path)
        fs.symbol_refs = self._load_symbol_refs(path)
        fs.external_refs = self._load_external_refs(path)
        return fs

    def get_summaries(self, paths: list[str]) -> dict[str, FileSummary]:
        """Load many summaries with one query per table per batch of paths.

        The shared fallback calls ``get_summary`` per path (five queries each),
        which for a whole large repo means ~150k round trips on the shared
        connection.
        """
        result: dict[str, FileSummary] = {}
        unique = list(dict.fromkeys(paths))
        for start in range(0, len(unique), _SUMMARY_BATCH_SIZE):
            result.update(self._load_summary_batch(unique[start : start + _SUMMARY_BATCH_SIZE]))
        return {p: result[p] for p in paths if p in result}

    def _load_summary_batch(self, paths: list[str]) -> dict[str, FileSummary]:
        def rows(columns: str, table: str, path_column: str) -> list[tuple]:
            # One array parameter, not an IN list: once psycopg prepares the
            # statement, Postgres' generic plan for a 1000-parameter IN list
            # filters every row of the repo instead of probing the primary
            # key (seconds per batch on a 100k-row repo).
            return self._fetchall(
                f"SELECT {path_column}, {columns} FROM {table} "
                f"WHERE owner=%s AND repo=%s AND {path_column} = ANY(%s)",
                (self._owner, self._repo, paths),
            )

        found = {
            r[0]: FileSummary(
                path=r[0],
                language=r[1],
                summary=r[2],
                content_hash=r[3],
                loc=r[4] or 0,
                updated_at=r[5],
            )
            for r in rows("language, summary, content_hash, loc, updated_at", "files", "path")
        }
        for r in rows("name, kind, signature, description", "symbols", "file_path"):
            if r[0] in found:
                found[r[0]].symbols.append(
                    SymbolInfo(name=r[1], kind=r[2], signature=r[3], description=r[4])
                )
        for r in rows("target_path", "imports", "source_path"):
            if r[0] in found:
                found[r[0]].imports.append(r[1])
        for r in rows("source_symbol, target_path, target_symbol", "symbol_refs", "source_path"):
            if r[0] in found:
                found[r[0]].symbol_refs.append((r[1], r[2], r[3]))
        for r in rows("kind, target, description", "external_refs", "file_path"):
            if r[0] in found:
                found[r[0]].external_refs.append(
                    ExternalRef(file_path=r[0], kind=r[1], target=r[2], description=r[3])
                )
        return found

    def get_dependents(self, path: str) -> list[str]:
        rows = self._fetchall(
            "SELECT source_path FROM imports WHERE owner=%s AND repo=%s AND target_path=%s",
            (self._owner, self._repo, path),
        )
        return [r[0] for r in rows]

    def upsert_summary(self, summary: FileSummary) -> None:
        now = time.time()
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO files (owner, repo, path, language, summary, content_hash, "
                "loc, updated_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (owner, repo, path) DO UPDATE SET "
                "language=EXCLUDED.language, summary=EXCLUDED.summary, "
                "content_hash=EXCLUDED.content_hash, loc=EXCLUDED.loc, "
                "updated_at=EXCLUDED.updated_at",
                (
                    self._owner,
                    self._repo,
                    summary.path,
                    summary.language,
                    summary.summary,
                    summary.content_hash,
                    summary.loc,
                    now,
                ),
            )
            # Replace symbols
            cur.execute(
                "DELETE FROM symbols WHERE owner=%s AND repo=%s AND file_path=%s",
                (self._owner, self._repo, summary.path),
            )
            for sym in summary.symbols:
                # Two symbols can share a name in one file (overloads, or LLM
                # dupes) and collide on the PK — keep the last, don't crash.
                cur.execute(
                    "INSERT INTO symbols (owner, repo, file_path, name, kind, signature, description) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (owner, repo, file_path, name) DO UPDATE SET "
                    "kind=EXCLUDED.kind, signature=EXCLUDED.signature, "
                    "description=EXCLUDED.description",
                    (
                        self._owner,
                        self._repo,
                        summary.path,
                        sym.name,
                        sym.kind,
                        sym.signature,
                        sym.description,
                    ),
                )
            # Replace imports (dedup)
            cur.execute(
                "DELETE FROM imports WHERE owner=%s AND repo=%s AND source_path=%s",
                (self._owner, self._repo, summary.path),
            )
            for target in set(summary.imports):
                cur.execute(
                    "INSERT INTO imports (owner, repo, source_path, target_path) "
                    "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                    (self._owner, self._repo, summary.path, target),
                )
            # Replace symbol refs (dedup)
            cur.execute(
                "DELETE FROM symbol_refs WHERE owner=%s AND repo=%s AND source_path=%s",
                (self._owner, self._repo, summary.path),
            )
            for src_sym, tgt_path, tgt_sym in set(summary.symbol_refs):
                cur.execute(
                    "INSERT INTO symbol_refs (owner, repo, source_path, source_symbol, target_path, target_symbol) "
                    "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                    (self._owner, self._repo, summary.path, src_sym, tgt_path, tgt_sym),
                )
            # Replace external refs (dedup by kind+target)
            cur.execute(
                "DELETE FROM external_refs WHERE owner=%s AND repo=%s AND file_path=%s",
                (self._owner, self._repo, summary.path),
            )
            seen_refs = set()
            for ref in summary.external_refs:
                key = (ref.kind, ref.target)
                if key in seen_refs:
                    continue
                seen_refs.add(key)
                cur.execute(
                    "INSERT INTO external_refs (owner, repo, file_path, kind, target, description) "
                    "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                    (self._owner, self._repo, summary.path, ref.kind, ref.target, ref.description),
                )

    def remove_paths(self, paths: list[str]) -> None:
        with self._cursor() as cur:
            for path in paths:
                for table in ("files", "symbols", "imports", "symbol_refs", "external_refs"):
                    col = (
                        "file_path"
                        if table in ("symbols", "external_refs")
                        else ("source_path" if table in ("imports", "symbol_refs") else "path")
                    )
                    cur.execute(
                        f"DELETE FROM {table} WHERE owner=%s AND repo=%s AND {col}=%s",
                        (self._owner, self._repo, path),
                    )

    def all_paths(self) -> set[str]:
        rows = self._fetchall(
            "SELECT path FROM files WHERE owner=%s AND repo=%s",
            (self._owner, self._repo),
        )
        return {r[0] for r in rows}

    # ── Directories ──

    def get_directory_summary(self, path: str) -> DirectorySummary | None:
        row = self._fetchone(
            "SELECT path, summary, file_count, updated_at FROM directories "
            "WHERE owner=%s AND repo=%s AND path=%s",
            (self._owner, self._repo, path),
        )
        if row is None:
            return None
        return DirectorySummary(path=row[0], summary=row[1], file_count=row[2], updated_at=row[3])

    def upsert_directory(self, summary: DirectorySummary) -> None:
        now = time.time()
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO directories (owner, repo, path, summary, file_count, updated_at) "
                "VALUES (%s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (owner, repo, path) DO UPDATE SET "
                "summary=EXCLUDED.summary, file_count=EXCLUDED.file_count, updated_at=EXCLUDED.updated_at",
                (self._owner, self._repo, summary.path, summary.summary, summary.file_count, now),
            )

    # ── Call graph / blast radius ──

    def get_call_graph(self, path: str, symbol: str) -> list[tuple[str, str]]:
        rows = self._fetchall(
            "SELECT source_path, source_symbol FROM symbol_refs "
            "WHERE owner=%s AND repo=%s AND target_path=%s AND target_symbol=%s",
            (self._owner, self._repo, path, symbol),
        )
        return [(r[0], r[1]) for r in rows]

    def get_dependency_rankings(self) -> list[DependencyRanking]:
        """Rank indexed files by distinct callers from other files, in one query."""
        rows = self._fetchall(
            f"SELECT {_DEPENDENCY_REF_COLUMNS} FROM symbol_refs r "
            "JOIN files f ON f.owner = r.owner AND f.repo = r.repo AND f.path = r.target_path "
            "JOIN symbols s ON s.owner = r.owner AND s.repo = r.repo "
            "AND s.file_path = r.target_path AND s.name = r.target_symbol "
            "WHERE r.owner = %s AND r.repo = %s AND r.source_path <> r.target_path",
            (self._owner, self._repo),
        )
        return _rank_dependency_rows(rows)

    def get_reverse_deps(self, path: str, max_depth: int = 3) -> list[str]:
        visited: set[str] = set()
        frontier = {path}
        for _ in range(max_depth):
            next_frontier: set[str] = set()
            for p in frontier:
                if p in visited:
                    continue
                visited.add(p)
                for dep in self.get_dependents(p):
                    if dep not in visited:
                        next_frontier.add(dep)
            frontier = next_frontier
            if not frontier:
                break
        visited.discard(path)
        return sorted(visited)

    def get_inbound_edge_counts(self, paths: list[str]) -> dict[str, int]:
        """Count how many other files reference each path via symbol_refs or imports."""
        counts: dict[str, int] = {}
        with self._cursor() as cur:
            for path in paths:
                cur.execute(
                    "SELECT COUNT(*) FROM imports WHERE owner=%s AND repo=%s AND target_path=%s",
                    (self._owner, self._repo, path),
                )
                import_count = cur.fetchone()[0]
                cur.execute(
                    "SELECT COUNT(DISTINCT source_path) FROM symbol_refs "
                    "WHERE owner=%s AND repo=%s AND target_path=%s",
                    (self._owner, self._repo, path),
                )
                ref_count = cur.fetchone()[0]
                counts[path] = import_count + ref_count
        return counts

    def get_blast_radius(self, changed_paths: list[str]) -> list[BlastRadiusEntry]:
        entries: dict[str, BlastRadiusEntry] = {}

        for changed_path in changed_paths:
            symbols = self._load_symbols(changed_path)
            for sym in symbols:
                callers = self.get_call_graph(changed_path, sym.name)
                for caller_path, caller_symbol in callers:
                    if caller_path in changed_paths:
                        continue
                    if caller_path not in entries:
                        row = self._fetchone(
                            "SELECT summary FROM files WHERE owner=%s AND repo=%s AND path=%s",
                            (self._owner, self._repo, caller_path),
                        )
                        summary = row[0] if row else ""
                        entries[caller_path] = BlastRadiusEntry(
                            path=caller_path,
                            summary=summary,
                            affected_symbols=[],
                            depth=1,
                        )
                    entry = entries[caller_path]
                    if caller_symbol not in entry.affected_symbols:
                        entry.affected_symbols.append(caller_symbol)

        depth1_paths = list(entries.keys())
        for d1_path in depth1_paths:
            d1_entry = entries[d1_path]
            for affected_sym in list(d1_entry.affected_symbols):
                callers = self.get_call_graph(d1_path, affected_sym)
                for caller_path, caller_symbol in callers:
                    if caller_path in changed_paths or caller_path in depth1_paths:
                        continue
                    if caller_path not in entries:
                        row = self._fetchone(
                            "SELECT summary FROM files WHERE owner=%s AND repo=%s AND path=%s",
                            (self._owner, self._repo, caller_path),
                        )
                        summary = row[0] if row else ""
                        entries[caller_path] = BlastRadiusEntry(
                            path=caller_path,
                            summary=summary,
                            affected_symbols=[],
                            depth=2,
                        )
                    entry = entries[caller_path]
                    if caller_symbol not in entry.affected_symbols:
                        entry.affected_symbols.append(caller_symbol)

        return sorted(entries.values(), key=lambda e: (e.depth, e.path))

    # ── Review events ──

    def record_review(
        self,
        pr_number: int,
        pr_title: str,
        pr_url: str,
        comments_posted: int,
        blockers: int,
        warnings: int,
        suggestions: int = 0,
        files_reviewed: int = 0,
        lines_changed: int = 0,
        tokens_used: int = 0,
        duration_ms: int = 0,
        categories: str = "",
        created_at: float | None = None,
        author: str = "",
        author_avatar_url: str = "",
        reviewed_paths: str = "",
        outcome_json: str = "",
    ) -> ReviewEvent:
        now = created_at if created_at is not None else time.time()
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO review_events (owner, repo, pr_number, pr_title, pr_url, "
                "comments_posted, blockers, warnings, suggestions, files_reviewed, "
                "lines_changed, tokens_used, duration_ms, categories, author, "
                "author_avatar_url, reviewed_paths, created_at, outcome_json) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "RETURNING id",
                (
                    self._owner,
                    self._repo,
                    pr_number,
                    pr_title,
                    pr_url,
                    comments_posted,
                    blockers,
                    warnings,
                    suggestions,
                    files_reviewed,
                    lines_changed,
                    tokens_used,
                    duration_ms,
                    categories,
                    author,
                    author_avatar_url,
                    reviewed_paths,
                    now,
                    outcome_json,
                ),
            )
            row_id = cur.fetchone()[0]
        return ReviewEvent(
            id=row_id,
            pr_number=pr_number,
            pr_title=pr_title,
            pr_url=pr_url,
            comments_posted=comments_posted,
            blockers=blockers,
            warnings=warnings,
            suggestions=suggestions,
            files_reviewed=files_reviewed,
            lines_changed=lines_changed,
            tokens_used=tokens_used,
            duration_ms=duration_ms,
            categories=categories,
            created_at=now,
            author=author,
            author_avatar_url=author_avatar_url,
            reviewed_paths=reviewed_paths,
            outcome_json=outcome_json,
        )

    def upsert_pr_fingerprint(self, fp: PRFingerprint) -> None:
        now = fp.updated_at or time.time()
        with self._cursor() as cur:
            cur.execute(
                "DELETE FROM pr_fingerprints WHERE owner=%s AND repo=%s AND updated_at < %s",
                (self._owner, self._repo, now - IndexStore._FINGERPRINT_TTL),
            )
            cur.execute(
                "INSERT INTO pr_fingerprints "
                "(owner, repo, pr_number, head_sha, title, body, paths, symbols, updated_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (owner, repo, pr_number) DO UPDATE SET "
                "head_sha=EXCLUDED.head_sha, title=EXCLUDED.title, body=EXCLUDED.body, "
                "paths=EXCLUDED.paths, symbols=EXCLUDED.symbols, updated_at=EXCLUDED.updated_at",
                (
                    self._owner,
                    self._repo,
                    fp.pr_number,
                    fp.head_sha,
                    fp.title,
                    fp.body,
                    json.dumps(fp.paths),
                    json.dumps(fp.symbols),
                    now,
                ),
            )

    def list_pr_fingerprints(self) -> list[PRFingerprint]:
        rows = self._fetchall(
            "SELECT pr_number, head_sha, title, body, paths, symbols, updated_at "
            "FROM pr_fingerprints WHERE owner=%s AND repo=%s",
            (self._owner, self._repo),
        )
        return [
            PRFingerprint(
                pr_number=r[0],
                head_sha=r[1],
                title=r[2],
                body=r[3],
                paths=json.loads(r[4] or "[]"),
                symbols=json.loads(r[5] or "[]"),
                updated_at=r[6],
            )
            for r in rows
        ]

    @contextmanager
    def iter_review_events(self) -> Iterator[Iterator[ReviewEvent]]:
        """Stream history on a dedicated read-only transaction and server cursor."""
        from mira.db.postgres import connect

        with connect(self._url) as conn, conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            with conn.cursor(name="mira_review_history") as cursor:
                cursor.itersize = 128
                cursor.execute(
                    "SELECT id, pr_number, pr_title, pr_url, author, comments_posted, blockers, warnings, "
                    "suggestions, files_reviewed, lines_changed, tokens_used, duration_ms, "
                    "categories, created_at, author_avatar_url, reviewed_paths, outcome_json "
                    "FROM review_events WHERE owner=%s AND repo=%s "
                    "ORDER BY created_at DESC, id ASC",
                    (self._owner, self._repo),
                )
                yield (ReviewEvent(*row) for row in cursor)

    def list_review_events(self, limit: int = 100) -> list[ReviewEvent]:
        rows = self._fetchall(
            "SELECT id, pr_number, pr_title, pr_url, comments_posted, blockers, warnings, "
            "suggestions, files_reviewed, lines_changed, tokens_used, duration_ms, "
            "categories, created_at, author, author_avatar_url, reviewed_paths, outcome_json "
            "FROM review_events WHERE owner=%s AND repo=%s "
            "ORDER BY created_at DESC LIMIT %s",
            (self._owner, self._repo, limit),
        )
        return [
            ReviewEvent(
                id=r[0],
                pr_number=r[1],
                pr_title=r[2],
                pr_url=r[3],
                comments_posted=r[4],
                blockers=r[5],
                warnings=r[6],
                suggestions=r[7],
                files_reviewed=r[8],
                lines_changed=r[9],
                tokens_used=r[10],
                duration_ms=r[11],
                categories=r[12],
                created_at=r[13],
                author=r[14],
                author_avatar_url=r[15],
                reviewed_paths=r[16],
                outcome_json=r[17],
            )
            for r in rows
        ]

    def list_review_events_for_pr(self, pr_number: int) -> list[ReviewEvent]:
        rows = self._fetchall(
            "SELECT id, pr_number, pr_title, pr_url, comments_posted, blockers, warnings, "
            "suggestions, files_reviewed, lines_changed, tokens_used, duration_ms, "
            "categories, created_at, author, author_avatar_url, reviewed_paths, outcome_json "
            "FROM review_events WHERE owner=%s AND repo=%s AND pr_number=%s "
            "ORDER BY created_at DESC",
            (self._owner, self._repo, pr_number),
        )
        return [
            ReviewEvent(
                id=r[0],
                pr_number=r[1],
                pr_title=r[2],
                pr_url=r[3],
                comments_posted=r[4],
                blockers=r[5],
                warnings=r[6],
                suggestions=r[7],
                files_reviewed=r[8],
                lines_changed=r[9],
                tokens_used=r[10],
                duration_ms=r[11],
                categories=r[12],
                created_at=r[13],
                author=r[14],
                author_avatar_url=r[15],
                reviewed_paths=r[16],
                outcome_json=r[17],
            )
            for r in rows
        ]

    def add_review_comments(
        self, review_id: int, pr_number: int, pr_url: str, comments: list[dict]
    ) -> None:
        if not comments:
            return
        now = time.time()
        with self._cursor() as cur:
            cur.executemany(
                "INSERT INTO review_comments (owner, repo, review_id, pr_number, pr_url, "
                "path, line, severity, category, title, body, github_comment_id, created_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        self._owner,
                        self._repo,
                        review_id,
                        pr_number,
                        pr_url,
                        c.get("path", ""),
                        c.get("line", 0),
                        c.get("severity", ""),
                        c.get("category", ""),
                        c.get("title", ""),
                        c.get("body", ""),
                        c.get("github_comment_id", 0),
                        now,
                    )
                    for c in comments
                ],
            )

    def list_review_comments(self, pr_number: int) -> list[ReviewCommentRow]:
        rows = self._fetchall(
            "SELECT id, review_id, pr_number, pr_url, path, line, severity, category, "
            "title, body, github_comment_id, created_at "
            "FROM review_comments WHERE owner=%s AND repo=%s AND pr_number=%s "
            "ORDER BY created_at",
            (self._owner, self._repo, pr_number),
        )
        return [
            ReviewCommentRow(
                id=r[0],
                review_id=r[1],
                pr_number=r[2],
                pr_url=r[3],
                path=r[4],
                line=r[5],
                severity=r[6],
                category=r[7],
                title=r[8],
                body=r[9],
                github_comment_id=r[10],
                created_at=r[11],
            )
            for r in rows
        ]

    def record_reply(
        self,
        pr_number: int,
        pr_url: str,
        author: str,
        body: str,
        author_avatar_url: str = "",
        comment_path: str = "",
        comment_line: int = 0,
        github_comment_id: int = 0,
        in_reply_to_id: int = 0,
        created_at: float | None = None,
    ) -> ReplyRow:
        now = created_at if created_at is not None else time.time()
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO pr_replies (owner, repo, pr_number, pr_url, author, "
                "author_avatar_url, body, comment_path, comment_line, github_comment_id, "
                "in_reply_to_id, created_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (
                    self._owner,
                    self._repo,
                    pr_number,
                    pr_url,
                    author,
                    author_avatar_url,
                    body,
                    comment_path,
                    comment_line,
                    github_comment_id,
                    in_reply_to_id,
                    now,
                ),
            )
            row_id = cur.fetchone()[0]
        return ReplyRow(
            id=row_id,
            pr_number=pr_number,
            pr_url=pr_url,
            author=author,
            author_avatar_url=author_avatar_url,
            body=body,
            comment_path=comment_path,
            comment_line=comment_line,
            github_comment_id=github_comment_id,
            in_reply_to_id=in_reply_to_id,
            created_at=now,
        )

    def list_replies(self, pr_number: int) -> list[ReplyRow]:
        rows = self._fetchall(
            "SELECT id, pr_number, pr_url, author, author_avatar_url, body, comment_path, "
            "comment_line, github_comment_id, in_reply_to_id, created_at "
            "FROM pr_replies WHERE owner=%s AND repo=%s AND pr_number=%s ORDER BY created_at",
            (self._owner, self._repo, pr_number),
        )
        return [
            ReplyRow(
                id=r[0],
                pr_number=r[1],
                pr_url=r[2],
                author=r[3],
                author_avatar_url=r[4],
                body=r[5],
                comment_path=r[6],
                comment_line=r[7],
                github_comment_id=r[8],
                in_reply_to_id=r[9],
                created_at=r[10],
            )
            for r in rows
        ]

    def get_review_quality_by_author(self, author: str, since: float | None = None) -> dict:
        """Sum the blockers/warnings/suggestions raised on one author's PRs."""
        params: list = [self._owner, self._repo, author]
        since_clause = ""
        if since is not None:
            since_clause = " AND created_at >= %s"
            params.append(since)
        row = self._fetchone(
            "SELECT COUNT(*), COALESCE(SUM(blockers),0), COALESCE(SUM(warnings),0), "
            "COALESCE(SUM(suggestions),0), COALESCE(SUM(comments_posted),0) "
            f"FROM review_events WHERE owner=%s AND repo=%s AND author=%s{since_clause}",
            tuple(params),
        )
        return {
            "reviews": int(row[0] or 0),
            "blockers": int(row[1] or 0),
            "warnings": int(row[2] or 0),
            "suggestions": int(row[3] or 0),
            "comments_posted": int(row[4] or 0),
        }

    def get_feedback_quality_by_author(self, pr_author: str) -> dict:
        """Accept/reject tallies for Mira's feedback on one author's PRs."""
        rows = self._fetchall(
            "SELECT signal, COUNT(*) FROM feedback_events "
            "WHERE owner=%s AND repo=%s AND pr_author=%s GROUP BY signal",
            (self._owner, self._repo, pr_author),
        )
        counts = {signal: int(count) for signal, count in rows}
        return {
            "accepted": counts.get("accepted", 0),
            "rejected": counts.get("rejected", 0),
            "human_review": counts.get("human_review", 0),
        }

    def get_review_stats(self, since: float | None = None) -> dict:
        params: list = [self._owner, self._repo]
        since_clause = ""
        if since is not None:
            since_clause = " AND created_at >= %s"
            params.append(since)

        row = self._fetchone(
            "SELECT COUNT(*), COALESCE(SUM(comments_posted),0), COALESCE(SUM(blockers),0), "
            "COALESCE(SUM(warnings),0), COALESCE(SUM(suggestions),0), "
            "COALESCE(SUM(files_reviewed),0), COALESCE(SUM(lines_changed),0), "
            "COALESCE(SUM(tokens_used),0), COALESCE(AVG(duration_ms),0) "
            f"FROM review_events WHERE owner=%s AND repo=%s{since_clause}",
            tuple(params),
        )

        cat_params: list = [self._owner, self._repo]
        if since is not None:
            cat_params.append(since)
        cat_rows = self._fetchall(
            "SELECT categories FROM review_events "
            f"WHERE owner=%s AND repo=%s AND categories != ''{since_clause}",
            tuple(cat_params),
        )
        cat_counts: dict[str, int] = {}
        for (cats,) in cat_rows:
            for c in cats.split(","):
                c = c.strip()
                if c:
                    cat_counts[c] = cat_counts.get(c, 0) + 1

        return {
            "total_reviews": row[0],
            "total_comments": row[1],
            "total_blockers": row[2],
            "total_warnings": row[3],
            "total_suggestions": row[4],
            "total_files_reviewed": row[5],
            "total_lines_changed": row[6],
            "total_tokens": row[7],
            "avg_duration_ms": int(row[8]),
            "categories": cat_counts,
        }

    # ── Review context ──

    def list_review_context(self) -> list[ReviewContext]:
        rows = self._fetchall(
            "SELECT id, title, content, created_at, updated_at FROM review_context "
            "WHERE owner=%s AND repo=%s ORDER BY updated_at DESC",
            (self._owner, self._repo),
        )
        return [
            ReviewContext(id=r[0], title=r[1], content=r[2], created_at=r[3], updated_at=r[4])
            for r in rows
        ]

    def get_review_context(self, context_id: int) -> ReviewContext | None:
        row = self._fetchone(
            "SELECT id, title, content, created_at, updated_at FROM review_context "
            "WHERE owner=%s AND repo=%s AND id=%s",
            (self._owner, self._repo, context_id),
        )
        if row is None:
            return None
        return ReviewContext(
            id=row[0], title=row[1], content=row[2], created_at=row[3], updated_at=row[4]
        )

    def upsert_review_context(
        self, title: str, content: str, context_id: int | None = None
    ) -> ReviewContext:
        now = time.time()
        with self._cursor() as cur:
            if context_id is not None:
                cur.execute(
                    "UPDATE review_context SET title=%s, content=%s, updated_at=%s "
                    "WHERE owner=%s AND repo=%s AND id=%s",
                    (title, content, now, self._owner, self._repo, context_id),
                )
            else:
                cur.execute(
                    "INSERT INTO review_context (owner, repo, title, content, created_at, updated_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                    (self._owner, self._repo, title, content, now, now),
                )
                context_id = cur.fetchone()[0]
        return self.get_review_context(context_id)  # type: ignore[return-value]

    def delete_review_context(self, context_id: int) -> None:
        with self._cursor() as cur:
            cur.execute(
                "DELETE FROM review_context WHERE owner=%s AND repo=%s AND id=%s",
                (self._owner, self._repo, context_id),
            )

    def get_files_referencing(self, target: str) -> list[ExternalRef]:
        rows = self._fetchall(
            "SELECT file_path, kind, target, description FROM external_refs "
            "WHERE owner=%s AND repo=%s AND target LIKE %s",
            (self._owner, self._repo, f"%{target}%"),
        )
        return [ExternalRef(file_path=r[0], kind=r[1], target=r[2], description=r[3]) for r in rows]

    def get_all_external_targets(self) -> list[str]:
        rows = self._fetchall(
            "SELECT DISTINCT target FROM external_refs WHERE owner=%s AND repo=%s",
            (self._owner, self._repo),
        )
        return [r[0] for r in rows]

    def _load_external_refs(self, path: str) -> list[ExternalRef]:
        rows = self._fetchall(
            "SELECT file_path, kind, target, description FROM external_refs "
            "WHERE owner=%s AND repo=%s AND file_path=%s",
            (self._owner, self._repo, path),
        )
        return [ExternalRef(file_path=r[0], kind=r[1], target=r[2], description=r[3]) for r in rows]

    def _load_symbols(self, path: str) -> list[SymbolInfo]:
        rows = self._fetchall(
            "SELECT name, kind, signature, description FROM symbols "
            "WHERE owner=%s AND repo=%s AND file_path=%s",
            (self._owner, self._repo, path),
        )
        return [SymbolInfo(name=r[0], kind=r[1], signature=r[2], description=r[3]) for r in rows]

    def _load_imports(self, path: str) -> list[str]:
        rows = self._fetchall(
            "SELECT target_path FROM imports WHERE owner=%s AND repo=%s AND source_path=%s",
            (self._owner, self._repo, path),
        )
        return [r[0] for r in rows]

    def _load_symbol_refs(self, path: str) -> list[tuple[str, str, str]]:
        rows = self._fetchall(
            "SELECT source_symbol, target_path, target_symbol FROM symbol_refs "
            "WHERE owner=%s AND repo=%s AND source_path=%s",
            (self._owner, self._repo, path),
        )
        return [(r[0], r[1], r[2]) for r in rows]

    # ── Feedback events ──

    def record_feedback(
        self,
        pr_number: int,
        pr_url: str,
        comment_path: str,
        comment_line: int,
        comment_category: str,
        comment_severity: str,
        comment_title: str,
        signal: str,
        actor: str,
        pr_author: str = "",
    ) -> FeedbackEventRow:
        now = time.time()
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO feedback_events "
                "(owner, repo, pr_number, pr_url, comment_path, comment_line, "
                "comment_category, comment_severity, comment_title, signal, actor, pr_author, "
                "created_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (
                    self._owner,
                    self._repo,
                    pr_number,
                    pr_url,
                    comment_path,
                    comment_line,
                    comment_category,
                    comment_severity,
                    comment_title,
                    signal,
                    actor,
                    pr_author,
                    now,
                ),
            )
            row_id = cur.fetchone()[0]
        self._commit()
        return FeedbackEventRow(
            id=row_id,
            pr_number=pr_number,
            pr_url=pr_url,
            comment_path=comment_path,
            comment_line=comment_line,
            comment_category=comment_category,
            comment_severity=comment_severity,
            comment_title=comment_title,
            signal=signal,
            actor=actor,
            pr_author=pr_author,
            created_at=now,
        )

    def record_bulk_feedback(self, events: list[dict]) -> int:
        """Insert multiple feedback events in a single transaction.

        Each dict must contain the same keys as record_feedback's parameters.
        Returns the number of rows inserted.
        """
        if not events:
            return 0
        now = time.time()
        rows = [
            (
                self._owner,
                self._repo,
                e["pr_number"],
                e["pr_url"],
                e["comment_path"],
                e["comment_line"],
                e["comment_category"],
                e["comment_severity"],
                e["comment_title"],
                e["signal"],
                e["actor"],
                e.get("pr_author", ""),
                now,
            )
            for e in events
        ]
        with self._cursor() as cur:
            cur.executemany(
                "INSERT INTO feedback_events "
                "(owner, repo, pr_number, pr_url, comment_path, comment_line, "
                "comment_category, comment_severity, comment_title, signal, actor, pr_author, "
                "created_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                rows,
            )
        self._commit()
        return len(rows)

    def list_feedback(self, limit: int = 500) -> list[FeedbackEventRow]:
        rows = self._fetchall(
            "SELECT id, pr_number, pr_url, comment_path, comment_line, "
            "comment_category, comment_severity, comment_title, signal, actor, created_at "
            "FROM feedback_events WHERE owner=%s AND repo=%s "
            "ORDER BY created_at DESC LIMIT %s",
            (self._owner, self._repo, limit),
        )
        return [
            FeedbackEventRow(
                id=r[0],
                pr_number=r[1],
                pr_url=r[2],
                comment_path=r[3],
                comment_line=r[4],
                comment_category=r[5],
                comment_severity=r[6],
                comment_title=r[7],
                signal=r[8],
                actor=r[9],
                created_at=r[10],
            )
            for r in rows
        ]

    def get_feedback_stats(self) -> dict:
        rows = self._fetchall(
            "SELECT signal, comment_category, comment_path, COUNT(*) "
            "FROM feedback_events WHERE owner=%s AND repo=%s "
            "GROUP BY signal, comment_category, comment_path",
            (self._owner, self._repo),
        )
        stats: dict[str, dict[str, int]] = {}
        for signal, category, _path, count in rows:
            key = f"{signal}:{category}"
            stats.setdefault(key, {"total": 0})
            stats[key]["total"] += count
        return stats

    # ── Learned rules ──

    def upsert_learned_rule(
        self,
        rule_text: str,
        source_signal: str,
        category: str,
        path_pattern: str,
        sample_count: int,
        status: str = "pending",
    ) -> LearnedRuleRow:
        now = time.time()
        existing = self._fetchone(
            "SELECT id, status FROM learned_rules WHERE owner=%s AND repo=%s "
            "AND category=%s AND path_pattern=%s",
            (self._owner, self._repo, category, path_pattern),
        )
        if existing:
            # Preserve the existing approval status across re-synthesis.
            if existing[1] == "rejected":
                # An admin rejected this rule: leave their decision, and the
                # text they rejected, untouched rather than re-describing it
                # under the same verdict.
                rejected = self.get_learned_rule(existing[0])
                if rejected is not None:
                    return rejected
            with self._cursor() as cur:
                cur.execute(
                    "UPDATE learned_rules SET rule_text=%s, source_signal=%s, "
                    "sample_count=%s, updated_at=%s WHERE id=%s",
                    (rule_text, source_signal, sample_count, now, existing[0]),
                )
            self._commit()
            return LearnedRuleRow(
                id=existing[0],
                rule_text=rule_text,
                source_signal=source_signal,
                category=category,
                path_pattern=path_pattern,
                sample_count=sample_count,
                status=existing[1],
                created_at=now,
                updated_at=now,
            )
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO learned_rules "
                "(owner, repo, rule_text, source_signal, category, path_pattern, "
                "sample_count, active, status, created_at, updated_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, 1, %s, %s, %s) RETURNING id",
                (
                    self._owner,
                    self._repo,
                    rule_text,
                    source_signal,
                    category,
                    path_pattern,
                    sample_count,
                    status,
                    now,
                    now,
                ),
            )
            row_id = cur.fetchone()[0]
        self._commit()
        return LearnedRuleRow(
            id=row_id,
            rule_text=rule_text,
            source_signal=source_signal,
            category=category,
            path_pattern=path_pattern,
            sample_count=sample_count,
            status=status,
            created_at=now,
            updated_at=now,
        )

    _LR_COLS = (
        "id, rule_text, source_signal, category, path_pattern, "
        "sample_count, active, status, created_by, created_at, updated_at"
    )

    def _row_to_learned_rule(self, r: tuple) -> LearnedRuleRow:
        return LearnedRuleRow(
            id=r[0],
            rule_text=r[1],
            source_signal=r[2],
            category=r[3],
            path_pattern=r[4],
            sample_count=r[5],
            active=bool(r[6]),
            status=r[7],
            created_by=r[8],
            created_at=r[9],
            updated_at=r[10],
        )

    def list_active_learned_rules(self) -> list[LearnedRuleRow]:
        rows = self._fetchall(
            f"SELECT {self._LR_COLS} FROM learned_rules "
            "WHERE owner=%s AND repo=%s AND active=1 AND status='approved' "
            "ORDER BY sample_count DESC",
            (self._owner, self._repo),
        )
        return [self._row_to_learned_rule(r) for r in rows]

    def list_learned_rules(self, status: str | None = None) -> list[LearnedRuleRow]:
        if status:
            rows = self._fetchall(
                f"SELECT {self._LR_COLS} FROM learned_rules "
                "WHERE owner=%s AND repo=%s AND status=%s ORDER BY updated_at DESC",
                (self._owner, self._repo, status),
            )
        else:
            rows = self._fetchall(
                f"SELECT {self._LR_COLS} FROM learned_rules "
                "WHERE owner=%s AND repo=%s ORDER BY updated_at DESC",
                (self._owner, self._repo),
            )
        return [self._row_to_learned_rule(r) for r in rows]

    def get_learned_rule(self, rule_id: int) -> LearnedRuleRow | None:
        row = self._fetchone(
            f"SELECT {self._LR_COLS} FROM learned_rules WHERE id=%s AND owner=%s AND repo=%s",
            (rule_id, self._owner, self._repo),
        )
        return self._row_to_learned_rule(row) if row else None

    def create_learned_rule(
        self,
        rule_text: str,
        category: str,
        path_pattern: str = "",
        source_signal: str = "manual",
        status: str = "approved",
        active: bool = True,
        created_by: str = "",
    ) -> LearnedRuleRow:
        now = time.time()
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO learned_rules "
                "(owner, repo, rule_text, source_signal, category, path_pattern, "
                "sample_count, active, status, created_by, created_at, updated_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, 0, %s, %s, %s, %s, %s) RETURNING id",
                (
                    self._owner,
                    self._repo,
                    rule_text,
                    source_signal,
                    category,
                    path_pattern,
                    int(active),
                    status,
                    created_by,
                    now,
                    now,
                ),
            )
            row_id = cur.fetchone()[0]
        self._commit()
        return self.get_learned_rule(row_id)  # type: ignore[return-value]

    def update_learned_rule(
        self, rule_id: int, rule_text: str, category: str, path_pattern: str
    ) -> None:
        with self._cursor() as cur:
            cur.execute(
                "UPDATE learned_rules SET rule_text=%s, category=%s, path_pattern=%s, "
                "updated_at=%s WHERE id=%s AND owner=%s AND repo=%s",
                (rule_text, category, path_pattern, time.time(), rule_id, self._owner, self._repo),
            )
        self._commit()

    def set_learned_rule_status(self, rule_id: int, status: str) -> None:
        with self._cursor() as cur:
            cur.execute(
                "UPDATE learned_rules SET status=%s, updated_at=%s "
                "WHERE id=%s AND owner=%s AND repo=%s",
                (status, time.time(), rule_id, self._owner, self._repo),
            )
        self._commit()

    def set_learned_rule_active(self, rule_id: int, active: bool) -> None:
        with self._cursor() as cur:
            cur.execute(
                "UPDATE learned_rules SET active=%s, updated_at=%s "
                "WHERE id=%s AND owner=%s AND repo=%s",
                (int(active), time.time(), rule_id, self._owner, self._repo),
            )
        self._commit()

    def delete_learned_rule(self, rule_id: int) -> None:
        with self._cursor() as cur:
            cur.execute(
                "DELETE FROM learned_rules WHERE id=%s AND owner=%s AND repo=%s",
                (rule_id, self._owner, self._repo),
            )
        self._commit()

    def replace_manifest_packages(
        self,
        file_path: str,
        packages: list[dict],
    ) -> int:
        now = time.time()
        rows = [
            (
                self._owner,
                self._repo,
                p["name"],
                p["kind"],
                p["version"],
                file_path,
                int(bool(p.get("is_dev"))),
                now,
                int(p.get("scan_eligible", True)),
            )
            for p in _manifest_packages_for_write(file_path, packages)
        ]
        # Raw version strings can exceed a PostgreSQL B-tree index key. Dedupe
        # exact identities in memory and serialize replacements of the same
        # file. The hash is only a lock key: collisions serialize two files.
        lock_key = json.dumps(["package_manifests", self._owner, self._repo, file_path])
        scoped = _index_write_connection.get()
        transaction = (
            nullcontext(scoped[1])
            if scoped is not None and scoped[0] is self
            else _index_transaction(self._url)
        )
        with transaction as conn, conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (lock_key,))
            cur.execute(
                "DELETE FROM package_manifests WHERE owner=%s AND repo=%s AND file_path=%s",
                (self._owner, self._repo, file_path),
            )
            if rows:
                cur.executemany(
                    "INSERT INTO package_manifests "
                    "(owner, repo, name, kind, version, file_path, is_dev, updated_at, scan_eligible) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    rows,
                )
        return len(packages)

    def list_manifest_packages(self):  # type: ignore[no-untyped-def]
        from mira.index.store import PackageManifestRow

        rows = self._fetchall(
            "SELECT id, name, kind, version, file_path, is_dev, updated_at, scan_eligible "
            "FROM package_manifests WHERE owner=%s AND repo=%s "
            "ORDER BY LOWER(name)",
            (self._owner, self._repo),
        )
        return [
            PackageManifestRow(
                id=r[0],
                name=r[1],
                kind=r[2],
                version=r[3],
                file_path=r[4],
                is_dev=bool(r[5]),
                updated_at=r[6],
                scan_eligible=bool(r[7]),
            )
            for r in rows
        ]

    def clear_manifest_packages_for_missing_files(self, live_paths: set[str]) -> int:
        rows = self._fetchall(
            "SELECT DISTINCT file_path FROM package_manifests WHERE owner=%s AND repo=%s",
            (self._owner, self._repo),
        )
        existing = {r[0] for r in rows}
        stale = existing - live_paths
        if not stale:
            return 0
        with self._cursor() as cur:
            cur.executemany(
                "DELETE FROM package_manifests WHERE owner=%s AND repo=%s AND file_path=%s",
                [(self._owner, self._repo, p) for p in stale],
            )
        self._commit()
        return len(stale)

    # ── Vulnerabilities ──

    def replace_vulnerabilities_for_package(
        self,
        package_name: str,
        ecosystem: str,
        package_version: str,
        vulns: list[dict],
    ) -> int:
        now = time.time()
        existing = {
            r[0]: r[1]
            for r in self._fetchall(
                "SELECT cve_id, first_seen_at FROM vulnerabilities "
                "WHERE owner=%s AND repo=%s AND package_name=%s "
                "AND ecosystem=%s AND package_version=%s",
                (self._owner, self._repo, package_name, ecosystem, package_version),
            )
        }
        with self._cursor() as cur:
            cur.execute(
                "DELETE FROM vulnerabilities "
                "WHERE owner=%s AND repo=%s AND package_name=%s "
                "AND ecosystem=%s AND package_version=%s",
                (self._owner, self._repo, package_name, ecosystem, package_version),
            )
            if vulns:
                rows = [
                    (
                        self._owner,
                        self._repo,
                        package_name,
                        ecosystem,
                        package_version,
                        v["cve_id"],
                        v.get("summary", ""),
                        v.get("severity", "unknown"),
                        v.get("advisory_url", ""),
                        v.get("fixed_in", ""),
                        existing.get(v["cve_id"], now),
                        now,
                    )
                    for v in vulns
                ]
                cur.executemany(
                    "INSERT INTO vulnerabilities "
                    "(owner, repo, package_name, ecosystem, package_version, "
                    "cve_id, summary, severity, advisory_url, fixed_in, "
                    "first_seen_at, last_seen_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    rows,
                )
        self._commit()
        return len(vulns)

    def prune_stale_vulnerabilities(self, active_keys: set[tuple[str, str, str]]) -> int:
        """Delete vulnerability rows whose (name, ecosystem, version) tuple
        is no longer in this repo's dependency set.

        Called by the OSV poller before each scan so that, e.g., when a
        manifest constraint (`>=1.30`) is replaced by a lockfile resolution
        (`1.81.10`), the stale `1.30` advisories don't linger in the UI.
        """
        rows = self._fetchall(
            "SELECT DISTINCT package_name, ecosystem, package_version "
            "FROM vulnerabilities WHERE owner=%s AND repo=%s",
            (self._owner, self._repo),
        )
        stale = [(n, e, v) for n, e, v in rows if (n, e, v) not in active_keys]
        if not stale:
            return 0
        with self._cursor() as cur:
            cur.executemany(
                "DELETE FROM vulnerabilities WHERE owner=%s AND repo=%s "
                "AND package_name=%s AND ecosystem=%s AND package_version=%s",
                [(self._owner, self._repo, *k) for k in stale],
            )
        self._commit()
        return len(stale)

    def list_vulnerabilities(self):  # type: ignore[no-untyped-def]
        from mira.index.store import VulnerabilityRow

        rows = self._fetchall(
            "SELECT id, package_name, ecosystem, package_version, cve_id, "
            "summary, severity, advisory_url, fixed_in, first_seen_at, last_seen_at "
            "FROM vulnerabilities WHERE owner=%s AND repo=%s "
            "ORDER BY CASE severity "
            "WHEN 'critical' THEN 0 WHEN 'high' THEN 1 "
            "WHEN 'moderate' THEN 2 WHEN 'low' THEN 3 ELSE 4 END, "
            "LOWER(package_name)",
            (self._owner, self._repo),
        )
        return [
            VulnerabilityRow(
                id=r[0],
                package_name=r[1],
                ecosystem=r[2],
                package_version=r[3],
                cve_id=r[4],
                summary=r[5],
                severity=r[6],
                advisory_url=r[7],
                fixed_in=r[8],
                first_seen_at=r[9],
                last_seen_at=r[10],
            )
            for r in rows
        ]

    def count_vulnerabilities_by_severity(self) -> dict[str, int]:
        rows = self._fetchall(
            "SELECT severity, COUNT(*) FROM vulnerabilities "
            "WHERE owner=%s AND repo=%s GROUP BY severity",
            (self._owner, self._repo),
        )
        return {r[0]: r[1] for r in rows}

    def close(self) -> None:
        """No-op — connection is shared across all instances."""
