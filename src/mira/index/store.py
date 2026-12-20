"""SQLite-backed storage for file summaries. One DB per repo."""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from mira.index._package_search import PackageGroups, matching_sqlite_packages
from mira.index._store_shared import _StoreSharedMixin
from mira.models import PRFingerprint

logger = logging.getLogger(__name__)

_INDEX_DIR = os.environ.get("MIRA_INDEX_DIR", "/data/indexes")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS index_runs (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    token TEXT NOT NULL,
    pending INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    language TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL DEFAULT '',
    loc INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS symbols (
    file_path TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'function',
    signature TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (file_path, name),
    FOREIGN KEY (file_path) REFERENCES files(path) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS imports (
    source_path TEXT NOT NULL,
    target_path TEXT NOT NULL,
    PRIMARY KEY (source_path, target_path),
    FOREIGN KEY (source_path) REFERENCES files(path) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS symbol_refs (
    source_path TEXT NOT NULL,
    source_symbol TEXT NOT NULL,
    target_path TEXT NOT NULL,
    target_symbol TEXT NOT NULL,
    PRIMARY KEY (source_path, source_symbol, target_path, target_symbol),
    FOREIGN KEY (source_path) REFERENCES files(path) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS directories (
    path TEXT PRIMARY KEY,
    summary TEXT NOT NULL DEFAULT '',
    file_count INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS external_refs (
    file_path TEXT NOT NULL,
    kind TEXT NOT NULL,
    target TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (file_path, kind, target),
    FOREIGN KEY (file_path) REFERENCES files(path) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS review_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pr_number INTEGER NOT NULL DEFAULT 0,
    pr_title TEXT NOT NULL DEFAULT '',
    pr_url TEXT NOT NULL DEFAULT '',
    -- GitHub login of the PR author, so the blockers/warnings a person's PRs
    -- trigger can be attributed to them in contributor analytics.
    author TEXT NOT NULL DEFAULT '',
    comments_posted INTEGER NOT NULL DEFAULT 0,
    blockers INTEGER NOT NULL DEFAULT 0,
    warnings INTEGER NOT NULL DEFAULT 0,
    suggestions INTEGER NOT NULL DEFAULT 0,
    files_reviewed INTEGER NOT NULL DEFAULT 0,
    lines_changed INTEGER NOT NULL DEFAULT 0,
    tokens_used INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    categories TEXT NOT NULL DEFAULT '',
    author_avatar_url TEXT NOT NULL DEFAULT '',
    reviewed_paths TEXT NOT NULL DEFAULT '',
    outcome_json TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL DEFAULT 0
);

-- Individual review comments Mira posted (one row per comment, per pass).
CREATE TABLE IF NOT EXISTS review_comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    review_id INTEGER NOT NULL DEFAULT 0,
    pr_number INTEGER NOT NULL DEFAULT 0,
    pr_url TEXT NOT NULL DEFAULT '',
    path TEXT NOT NULL DEFAULT '',
    line INTEGER NOT NULL DEFAULT 0,
    severity TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    github_comment_id INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL DEFAULT 0
);

-- Human replies on a PR (for the conversation timeline).
CREATE TABLE IF NOT EXISTS pr_replies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pr_number INTEGER NOT NULL DEFAULT 0,
    pr_url TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    author_avatar_url TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    comment_path TEXT NOT NULL DEFAULT '',
    comment_line INTEGER NOT NULL DEFAULT 0,
    github_comment_id INTEGER NOT NULL DEFAULT 0,
    in_reply_to_id INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS pr_fingerprints (
    pr_number INTEGER PRIMARY KEY,
    head_sha TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    paths TEXT NOT NULL DEFAULT '[]',
    symbols TEXT NOT NULL DEFAULT '[]',
    updated_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS review_context (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS feedback_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pr_number INTEGER NOT NULL DEFAULT 0,
    pr_url TEXT NOT NULL DEFAULT '',
    comment_path TEXT NOT NULL DEFAULT '',
    comment_line INTEGER NOT NULL DEFAULT 0,
    comment_category TEXT NOT NULL DEFAULT '',
    comment_severity TEXT NOT NULL DEFAULT '',
    comment_title TEXT NOT NULL DEFAULT '',
    signal TEXT NOT NULL DEFAULT '',
    actor TEXT NOT NULL DEFAULT '',
    -- GitHub login of the PR author (distinct from `actor`, who is the human
    -- that accepted/rejected). Lets accept/reject rate attribute to the author.
    pr_author TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS learned_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_text TEXT NOT NULL DEFAULT '',
    source_signal TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT '',
    path_pattern TEXT NOT NULL DEFAULT '',
    sample_count INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    -- 'pending' | 'approved' | 'rejected'. Auto-synthesized rules start
    -- 'pending' and only feed reviews once an admin approves them.
    status TEXT NOT NULL DEFAULT 'approved',
    -- Username of the admin who authored a manual rule; '' for synthesized.
    created_by TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS package_manifests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT '',
    version TEXT NOT NULL DEFAULT '',
    file_path TEXT NOT NULL DEFAULT '',
    is_dev INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0,
    scan_eligible INTEGER NOT NULL DEFAULT 1,
    UNIQUE(name, kind, version, file_path)
);

CREATE INDEX IF NOT EXISTS idx_pkg_manifest_name ON package_manifests(name);

CREATE TABLE IF NOT EXISTS vulnerabilities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    package_name TEXT NOT NULL,
    ecosystem TEXT NOT NULL,
    package_version TEXT NOT NULL DEFAULT '',
    cve_id TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    severity TEXT NOT NULL DEFAULT 'unknown',
    advisory_url TEXT NOT NULL DEFAULT '',
    fixed_in TEXT NOT NULL DEFAULT '',
    first_seen_at REAL NOT NULL DEFAULT 0,
    last_seen_at REAL NOT NULL DEFAULT 0,
    UNIQUE(package_name, ecosystem, package_version, cve_id)
);

CREATE INDEX IF NOT EXISTS idx_vuln_package
    ON vulnerabilities(package_name, ecosystem, package_version);
CREATE INDEX IF NOT EXISTS idx_vuln_severity ON vulnerabilities(severity);
"""


@dataclass
class SymbolInfo:
    name: str
    kind: str  # "function", "class", "method", "constant"
    signature: str  # e.g. "def authenticate(token: str) -> Session"
    description: str  # one-line description


@dataclass
class FileSummary:
    path: str
    language: str
    summary: str
    symbols: list[SymbolInfo] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    # (source_symbol, target_path, target_symbol)
    symbol_refs: list[tuple[str, str, str]] = field(default_factory=list)
    external_refs: list[ExternalRef] = field(default_factory=list)
    content_hash: str = ""
    loc: int = 0
    updated_at: float = 0.0


@dataclass
class DirectorySummary:
    path: str
    summary: str
    file_count: int
    updated_at: float = 0.0


@dataclass
class ExternalRef:
    file_path: str
    kind: str  # terraform_module, docker_image, api_endpoint, go_import, git_url, npm_package, pip_package
    target: str
    description: str = ""


@dataclass
class ReviewEvent:
    id: int
    pr_number: int
    pr_title: str
    pr_url: str
    author: str
    comments_posted: int
    blockers: int
    warnings: int
    suggestions: int
    files_reviewed: int
    lines_changed: int
    tokens_used: int
    duration_ms: int
    categories: str  # comma-separated: "bug,security,performance"
    created_at: float = 0.0
    author_avatar_url: str = ""
    reviewed_paths: str = ""  # JSON array of filenames reviewed this pass
    outcome_json: str = ""


@dataclass
class ReviewCommentRow:
    id: int
    review_id: int
    pr_number: int
    pr_url: str
    path: str
    line: int
    severity: str
    category: str
    title: str
    body: str
    github_comment_id: int = 0
    created_at: float = 0.0


@dataclass
class ReplyRow:
    id: int
    pr_number: int
    pr_url: str
    author: str
    author_avatar_url: str
    body: str
    comment_path: str
    comment_line: int
    github_comment_id: int = 0
    in_reply_to_id: int = 0
    created_at: float = 0.0


@dataclass
class ReviewContext:
    id: int
    title: str
    content: str
    created_at: float = 0.0
    updated_at: float = 0.0


@dataclass
class FeedbackEventRow:
    id: int
    pr_number: int
    pr_url: str
    comment_path: str
    comment_line: int
    comment_category: str
    comment_severity: str
    comment_title: str
    signal: str
    actor: str
    pr_author: str = ""
    created_at: float = 0.0


@dataclass
class LearnedRuleRow:
    id: int
    rule_text: str
    source_signal: str
    category: str
    path_pattern: str
    sample_count: int
    active: bool = True
    status: str = "approved"  # 'pending' | 'approved' | 'rejected'
    created_by: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0


@dataclass
class PackageManifestRow:
    id: int
    name: str
    kind: str  # "npm" | "pip" | "docker" | "go" | "rust" | "composer"
    version: str
    file_path: str
    is_dev: bool = False
    updated_at: float = 0.0
    scan_eligible: bool = True


@dataclass
class VulnerabilityRow:
    id: int
    package_name: str
    ecosystem: str  # Mira's internal kind ("npm" | "pip" | "go" | "rust")
    package_version: str
    cve_id: str
    summary: str
    severity: str  # "critical" | "high" | "moderate" | "low" | "unknown"
    advisory_url: str
    fixed_in: str
    first_seen_at: float = 0.0
    last_seen_at: float = 0.0


@dataclass
class BlastRadiusEntry:
    path: str
    summary: str
    affected_symbols: list[str]
    depth: int


def _manifest_packages_for_write(
    file_path: str, packages: list[dict], *, replace_order: bool = False
) -> list[dict]:
    """Retain npm lockfile versions and preserve last-value semantics elsewhere."""
    npm_lockfile = file_path.rsplit("/", 1)[-1] == "package-lock.json"
    rows: dict[tuple[str, str, str], dict] = {}
    for pkg in packages:
        if pkg["file_path"] != file_path:
            raise ValueError("Manifest package belongs to a different file")
        kind = pkg["kind"]
        keep_versions = npm_lockfile and kind == "npm"
        version = pkg["version"] if keep_versions else ""
        key = (kind, pkg["name"], version)
        previous = rows.pop(key, None) if replace_order or keep_versions else rows.get(key)
        if version and previous is not None and previous.get("scan_eligible", True):
            pkg = {**pkg, "scan_eligible": True}
        rows[key] = pkg
    return list(rows.values())


class ManifestPackageMigrationError(RuntimeError):
    """Package identity validation or migration could not complete safely."""


@dataclass(frozen=True)
class IndexRun:
    token: str
    needs_reconciliation: bool


class IndexingSuperseded(Exception):
    """A newer indexing run owns this repository."""


class IndexStore(_StoreSharedMixin):
    """SQLite-backed index for a single repository."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._index_write_active = False
        self._conn = sqlite3.connect(db_path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        # Lightweight migration for the loc column added post-schema.
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(files)").fetchall()}
        if "loc" not in cols:
            self._conn.execute("ALTER TABLE files ADD COLUMN loc INTEGER NOT NULL DEFAULT 0")
        # Columns added to review_events post-schema (PR author + reviewed files).
        re_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(review_events)").fetchall()}
        for col in ("author", "author_avatar_url", "reviewed_paths", "outcome_json"):
            if col not in re_cols:
                self._conn.execute(
                    f"ALTER TABLE review_events ADD COLUMN {col} TEXT NOT NULL DEFAULT ''"
                )
        feedback_cols = {
            r[1] for r in self._conn.execute("PRAGMA table_info(feedback_events)").fetchall()
        }
        if "pr_author" not in feedback_cols:
            self._conn.execute(
                "ALTER TABLE feedback_events ADD COLUMN pr_author TEXT NOT NULL DEFAULT ''"
            )
        # learned_rules.status added post-schema. Default 'approved' so existing
        # rules keep feeding reviews; new synthesized rules are inserted 'pending'.
        lr_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(learned_rules)").fetchall()}
        if "status" not in lr_cols:
            self._conn.execute(
                "ALTER TABLE learned_rules ADD COLUMN status TEXT NOT NULL DEFAULT 'approved'"
            )
        if "created_by" not in lr_cols:
            self._conn.execute(
                "ALTER TABLE learned_rules ADD COLUMN created_by TEXT NOT NULL DEFAULT ''"
            )
        self._conn.commit()
        try:
            self._migrate_manifest_package_version_identity()
        except Exception as exc:
            self._conn.close()
            if isinstance(exc, ManifestPackageMigrationError):
                raise
            raise ManifestPackageMigrationError(
                f"Package manifest migration failed: {exc}"
            ) from exc

    def _migrate_manifest_package_version_identity(self) -> None:
        def has_legacy_identity(table: str, *, allow_legacy: bool = True) -> bool:
            legacy = ("name", "kind", "file_path")
            current = ("name", "kind", "version", "file_path")
            expected = {legacy, current} if allow_legacy else {current}
            identities: set[tuple] = set()
            indexes = self._conn.execute("SELECT * FROM pragma_index_list(?)", (table,)).fetchall()
            for index in indexes:
                if not index[2]:
                    continue
                keys = self._conn.execute(
                    'SELECT name, coll FROM pragma_index_xinfo(?) WHERE "key"=1 ORDER BY seqno',
                    (index[1],),
                ).fetchall()
                columns = tuple(row[0] for row in keys)
                if index[3] == "pk" and columns == ("id",):
                    continue
                if (
                    index[3] != "u"
                    or index[4]
                    or columns not in expected
                    or any(collation != "BINARY" for _, collation in keys)
                ):
                    raise ManifestPackageMigrationError("Unsupported package manifest uniqueness")
                identities.add(columns)
            if not identities:
                raise ManifestPackageMigrationError("Unsupported package manifest identity schema")
            return legacy in identities

        if not has_legacy_identity("package_manifests"):
            return
        if self._conn.in_transaction:
            raise ManifestPackageMigrationError(
                "Package manifest migration must run outside a transaction"
            )
        self._conn.execute("PRAGMA foreign_keys=OFF")
        try:
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                if not has_legacy_identity("package_manifests"):
                    return
                schema = self._conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='package_manifests'"
                ).fetchone()[0]
                schema, count = re.subn(
                    r"UNIQUE\s*\(\s*name\s*,\s*kind\s*,\s*file_path\s*\)",
                    "UNIQUE(name, kind, version, file_path)",
                    schema,
                    flags=re.IGNORECASE,
                )
                if count != 1:
                    raise ManifestPackageMigrationError(
                        "Unsupported package manifest identity schema"
                    )
                schema, count = re.subn(
                    r'^(CREATE TABLE\s+)(?:"package_manifests"|package_manifests)(?=\s*\()',
                    r"\1package_manifests_version_identity",
                    schema,
                    count=1,
                    flags=re.IGNORECASE,
                )
                if count != 1:
                    raise ManifestPackageMigrationError("Unsupported package manifest table schema")
                objects = self._conn.execute(
                    "SELECT sql FROM sqlite_master WHERE tbl_name='package_manifests' "
                    "AND type IN ('index', 'trigger') AND sql IS NOT NULL"
                ).fetchall()
                sequence = self._conn.execute(
                    "SELECT seq FROM sqlite_sequence WHERE name='package_manifests'"
                ).fetchone()
                self._conn.execute(schema)
                has_legacy_identity("package_manifests_version_identity", allow_legacy=False)
                self._conn.execute(
                    "INSERT INTO package_manifests_version_identity SELECT * FROM package_manifests"
                )
                self._conn.execute("DROP TABLE package_manifests")
                self._conn.execute(
                    "ALTER TABLE package_manifests_version_identity RENAME TO package_manifests"
                )
                self._conn.execute(
                    "ALTER TABLE package_manifests ADD COLUMN scan_eligible "
                    "INTEGER NOT NULL DEFAULT 1"
                )
                for (sql,) in objects:
                    self._conn.execute(sql)
                if sequence is not None:
                    updated = self._conn.execute(
                        "UPDATE sqlite_sequence SET seq=MAX(seq, ?) WHERE name='package_manifests'",
                        sequence,
                    )
                    if not updated.rowcount:
                        self._conn.execute(
                            "INSERT INTO sqlite_sequence(name, seq) VALUES ('package_manifests', ?)",
                            sequence,
                        )
                if self._conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise ManifestPackageMigrationError(
                        "Package manifest migration violates foreign keys"
                    )
        finally:
            self._conn.execute("PRAGMA foreign_keys=ON")

    @classmethod
    def open(  # type: ignore[no-untyped-def]
        cls, owner: str, repo: str, platform: str = "github", *, allow_fallback: bool = True
    ):
        """Open (or create) the index store for a repo.

        Returns a PgIndexStore if DATABASE_URL is set, otherwise an IndexStore
        backed by a per-repo SQLite file. Non-GitHub platforms are namespaced
        (``_{platform}/{owner}``) so a same-named repo on another platform gets
        its own store; GitHub paths are unchanged for back-compat.
        """
        key_owner = owner if platform == "github" else f"_{platform}/{owner}"
        db_url = os.environ.get("DATABASE_URL", "")
        if db_url.startswith("postgresql://") or db_url.startswith("postgres://"):
            try:
                from mira.index.pg_store import PgIndexStore

                return PgIndexStore(key_owner, repo, db_url)
            except ManifestPackageMigrationError:
                raise
            except Exception as exc:
                if not allow_fallback:
                    raise
                logger.warning("Postgres store unavailable (%s), falling back to SQLite", exc)

        index_dir = os.environ.get("MIRA_INDEX_DIR", _INDEX_DIR)
        repo_dir = os.path.join(index_dir, key_owner)
        os.makedirs(repo_dir, exist_ok=True)
        db_path = os.path.join(repo_dir, f"{repo}.db")
        return cls(db_path)

    def claim_index_run(self) -> IndexRun:
        """Persist a new owner before acquiring any index input."""
        if self._conn.in_transaction:
            raise RuntimeError("Cannot claim an index run inside another transaction")
        token = uuid4().hex
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            previous = self._conn.execute("SELECT pending FROM index_runs WHERE id=1").fetchone()
            self._conn.execute(
                "INSERT INTO index_runs (id, token, pending) VALUES (1, ?, 1) "
                "ON CONFLICT(id) DO UPDATE SET token=excluded.token, pending=1",
                (token,),
            )
        return IndexRun(token, bool(previous and previous[0]))

    @contextmanager
    def index_write(self, run: IndexRun) -> Iterator[None]:
        """Hold ownership and publish a synchronous batch in one transaction."""
        if self._conn.in_transaction:
            raise RuntimeError("Nested index write")
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute("SELECT token FROM index_runs WHERE id=1").fetchone()
            if row != (run.token,):
                raise IndexingSuperseded
            self._index_write_active = True
            try:
                yield
            finally:
                self._index_write_active = False

    def finish_index_run(self, run: IndexRun) -> None:
        with self.index_write(run):
            self._conn.execute("UPDATE index_runs SET pending=0 WHERE id=1")

    def _commit_index_write(self) -> None:
        if not self._index_write_active:
            self._conn.commit()

    def get_summary(self, path: str) -> FileSummary | None:
        """Get the summary for a single file."""
        row = self._conn.execute(
            "SELECT path, language, summary, content_hash, loc, updated_at "
            "FROM files WHERE path = ?",
            (path,),
        ).fetchone()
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

    def get_dependents(self, path: str) -> list[str]:
        """Files that import this path."""
        rows = self._conn.execute(
            "SELECT source_path FROM imports WHERE target_path = ?", (path,)
        ).fetchall()
        return [r[0] for r in rows]

    def get_directory_summary(self, path: str) -> DirectorySummary | None:
        """Get summary for a single directory."""
        row = self._conn.execute(
            "SELECT path, summary, file_count, updated_at FROM directories WHERE path = ?",
            (path,),
        ).fetchone()
        if row is None:
            return None
        return DirectorySummary(path=row[0], summary=row[1], file_count=row[2], updated_at=row[3])

    def upsert_summary(self, summary: FileSummary) -> None:
        """Insert or update a file summary and its related data."""
        now = time.time()
        self._conn.execute(
            """INSERT INTO files (path, language, summary, content_hash, loc, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(path) DO UPDATE SET
                 language=excluded.language,
                 summary=excluded.summary,
                 content_hash=excluded.content_hash,
                 loc=excluded.loc,
                 updated_at=excluded.updated_at""",
            (
                summary.path,
                summary.language,
                summary.summary,
                summary.content_hash,
                summary.loc,
                now,
            ),
        )
        self._conn.execute("DELETE FROM symbols WHERE file_path = ?", (summary.path,))
        for sym in summary.symbols:
            # Two symbols can share a name in one file (overloads, or LLM dupes)
            # and collide on the PK — keep the last, don't raise.
            self._conn.execute(
                "INSERT OR REPLACE INTO symbols (file_path, name, kind, signature, description) "
                "VALUES (?, ?, ?, ?, ?)",
                (summary.path, sym.name, sym.kind, sym.signature, sym.description),
            )
        self._conn.execute("DELETE FROM imports WHERE source_path = ?", (summary.path,))
        for target in set(summary.imports):
            self._conn.execute(
                "INSERT OR IGNORE INTO imports (source_path, target_path) VALUES (?, ?)",
                (summary.path, target),
            )
        self._conn.execute("DELETE FROM symbol_refs WHERE source_path = ?", (summary.path,))
        for src_sym, tgt_path, tgt_sym in set(summary.symbol_refs):
            self._conn.execute(
                "INSERT OR IGNORE INTO symbol_refs "
                "(source_path, source_symbol, target_path, target_symbol) "
                "VALUES (?, ?, ?, ?)",
                (summary.path, src_sym, tgt_path, tgt_sym),
            )
        self._conn.execute("DELETE FROM external_refs WHERE file_path = ?", (summary.path,))
        seen_refs: set[tuple[str, str]] = set()
        for ref in summary.external_refs:
            key = (ref.kind, ref.target)
            if key in seen_refs:
                continue
            seen_refs.add(key)
            self._conn.execute(
                "INSERT OR IGNORE INTO external_refs (file_path, kind, target, description) "
                "VALUES (?, ?, ?, ?)",
                (summary.path, ref.kind, ref.target, ref.description),
            )
        self._commit_index_write()

    def upsert_directory(self, summary: DirectorySummary) -> None:
        """Insert or update a directory summary."""
        now = time.time()
        self._conn.execute(
            """INSERT INTO directories (path, summary, file_count, updated_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(path) DO UPDATE SET
                 summary=excluded.summary,
                 file_count=excluded.file_count,
                 updated_at=excluded.updated_at""",
            (summary.path, summary.summary, summary.file_count, now),
        )
        self._commit_index_write()

    def remove_paths(self, paths: list[str]) -> None:
        """Remove files (and their symbols/imports via CASCADE) from the index."""
        for path in paths:
            self._conn.execute("DELETE FROM files WHERE path = ?", (path,))
        self._commit_index_write()

    def all_paths(self) -> set[str]:
        """Return all indexed file paths."""
        rows = self._conn.execute("SELECT path FROM files").fetchall()
        return {r[0] for r in rows}

    def get_call_graph(self, path: str, symbol: str) -> list[tuple[str, str]]:
        """Who calls this symbol? Returns list of (file_path, calling_symbol)."""
        rows = self._conn.execute(
            "SELECT source_path, source_symbol FROM symbol_refs "
            "WHERE target_path = ? AND target_symbol = ?",
            (path, symbol),
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def get_reverse_deps(self, path: str, max_depth: int = 3) -> list[str]:
        """All files that (transitively) depend on this file, up to max_depth."""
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
        """Count how many other files reference each path via symbol_refs or imports.

        Used to rank files by importance — files with more callers/importers
        should get priority in the context budget.
        """
        counts: dict[str, int] = {}
        for path in paths:
            # Count import dependents
            import_count = self._conn.execute(
                "SELECT COUNT(*) FROM imports WHERE target_path = ?", (path,)
            ).fetchone()[0]
            # Count symbol_ref callers
            ref_count = self._conn.execute(
                "SELECT COUNT(DISTINCT source_path) FROM symbol_refs WHERE target_path = ?",
                (path,),
            ).fetchone()[0]
            counts[path] = import_count + ref_count
        return counts

    def get_blast_radius(self, changed_paths: list[str]) -> list[BlastRadiusEntry]:
        """For changed files, compute which files + symbols are affected."""
        entries: dict[str, BlastRadiusEntry] = {}

        for changed_path in changed_paths:
            # Get all symbols in the changed file
            symbols = self._load_symbols(changed_path)
            for sym in symbols:
                callers = self.get_call_graph(changed_path, sym.name)
                for caller_path, caller_symbol in callers:
                    if caller_path in changed_paths:
                        continue
                    if caller_path not in entries:
                        # Fetch summary for the caller file
                        row = self._conn.execute(
                            "SELECT summary FROM files WHERE path = ?", (caller_path,)
                        ).fetchone()
                        summary = row[0] if row else ""
                        entries[caller_path] = BlastRadiusEntry(
                            path=caller_path, summary=summary, affected_symbols=[], depth=1
                        )
                    entry = entries[caller_path]
                    if caller_symbol not in entry.affected_symbols:
                        entry.affected_symbols.append(caller_symbol)

        # Depth 2: callers of callers
        depth1_paths = list(entries.keys())
        for d1_path in depth1_paths:
            d1_entry = entries[d1_path]
            for affected_sym in list(d1_entry.affected_symbols):
                callers = self.get_call_graph(d1_path, affected_sym)
                for caller_path, caller_symbol in callers:
                    if caller_path in changed_paths or caller_path in depth1_paths:
                        continue
                    if caller_path not in entries:
                        row = self._conn.execute(
                            "SELECT summary FROM files WHERE path = ?", (caller_path,)
                        ).fetchone()
                        summary = row[0] if row else ""
                        entries[caller_path] = BlastRadiusEntry(
                            path=caller_path, summary=summary, affected_symbols=[], depth=2
                        )
                    entry = entries[caller_path]
                    if caller_symbol not in entry.affected_symbols:
                        entry.affected_symbols.append(caller_symbol)

        return sorted(entries.values(), key=lambda e: (e.depth, e.path))

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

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
        self._conn.execute(
            "INSERT INTO review_events "
            "(pr_number, pr_title, pr_url, author, comments_posted, blockers, warnings, "
            "suggestions, files_reviewed, lines_changed, tokens_used, duration_ms, "
            "categories, author_avatar_url, reviewed_paths, created_at, outcome_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                pr_number,
                pr_title,
                pr_url,
                author,
                comments_posted,
                blockers,
                warnings,
                suggestions,
                files_reviewed,
                lines_changed,
                tokens_used,
                duration_ms,
                categories,
                author_avatar_url,
                reviewed_paths,
                now,
                outcome_json,
            ),
        )
        self._conn.commit()
        row_id = self._conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        return ReviewEvent(
            id=row_id,
            pr_number=pr_number,
            pr_title=pr_title,
            pr_url=pr_url,
            author=author,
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
            author_avatar_url=author_avatar_url,
            reviewed_paths=reviewed_paths,
            outcome_json=outcome_json,
        )

    @contextmanager
    def iter_review_events(self) -> Iterator[Iterator[ReviewEvent]]:
        """Stream the complete history, closing the cursor even on an early exit."""
        cursor = self._conn.cursor()
        try:
            cursor.execute(
                "SELECT id, pr_number, pr_title, pr_url, author, comments_posted, blockers, warnings, "
                "suggestions, files_reviewed, lines_changed, tokens_used, duration_ms, "
                "categories, created_at, author_avatar_url, reviewed_paths, outcome_json "
                "FROM review_events ORDER BY created_at DESC, id ASC"
            )
            yield (ReviewEvent(*row) for row in cursor)
        finally:
            cursor.close()

    def list_review_events(self, limit: int = 100) -> list[ReviewEvent]:
        rows = self._conn.execute(
            "SELECT id, pr_number, pr_title, pr_url, author, comments_posted, blockers, warnings, "
            "suggestions, files_reviewed, lines_changed, tokens_used, duration_ms, "
            "categories, created_at, author_avatar_url, reviewed_paths, outcome_json "
            "FROM review_events ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            ReviewEvent(
                id=r[0],
                pr_number=r[1],
                pr_title=r[2],
                pr_url=r[3],
                author=r[4],
                comments_posted=r[5],
                blockers=r[6],
                warnings=r[7],
                suggestions=r[8],
                files_reviewed=r[9],
                lines_changed=r[10],
                tokens_used=r[11],
                duration_ms=r[12],
                categories=r[13],
                created_at=r[14],
                author_avatar_url=r[15],
                reviewed_paths=r[16],
                outcome_json=r[17],
            )
            for r in rows
        ]

    def list_review_events_for_pr(self, pr_number: int) -> list[ReviewEvent]:
        rows = self._conn.execute(
            "SELECT id, pr_number, pr_title, pr_url, author, comments_posted, blockers, warnings, "
            "suggestions, files_reviewed, lines_changed, tokens_used, duration_ms, "
            "categories, created_at, author_avatar_url, reviewed_paths, outcome_json "
            "FROM review_events WHERE pr_number = ? ORDER BY created_at DESC",
            (pr_number,),
        ).fetchall()
        return [
            ReviewEvent(
                id=r[0],
                pr_number=r[1],
                pr_title=r[2],
                pr_url=r[3],
                author=r[4],
                comments_posted=r[5],
                blockers=r[6],
                warnings=r[7],
                suggestions=r[8],
                files_reviewed=r[9],
                lines_changed=r[10],
                tokens_used=r[11],
                duration_ms=r[12],
                categories=r[13],
                created_at=r[14],
                author_avatar_url=r[15],
                reviewed_paths=r[16],
                outcome_json=r[17],
            )
            for r in rows
        ]

    def add_review_comments(
        self, review_id: int, pr_number: int, pr_url: str, comments: list[dict]
    ) -> None:
        """Persist the individual comments Mira posted for a review pass.

        Each dict carries: path, line, severity, category, title, body, and
        optionally github_comment_id.
        """
        if not comments:
            return
        now = time.time()
        self._conn.executemany(
            "INSERT INTO review_comments "
            "(review_id, pr_number, pr_url, path, line, severity, category, "
            "title, body, github_comment_id, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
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
        self._conn.commit()

    def list_review_comments(self, pr_number: int) -> list[ReviewCommentRow]:
        rows = self._conn.execute(
            "SELECT id, review_id, pr_number, pr_url, path, line, severity, category, "
            "title, body, github_comment_id, created_at "
            "FROM review_comments WHERE pr_number = ? ORDER BY created_at",
            (pr_number,),
        ).fetchall()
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
        """Record a human reply on a PR for the conversation timeline."""
        now = created_at if created_at is not None else time.time()
        cur = self._conn.execute(
            "INSERT INTO pr_replies "
            "(pr_number, pr_url, author, author_avatar_url, body, comment_path, "
            "comment_line, github_comment_id, in_reply_to_id, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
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
        self._conn.commit()
        return ReplyRow(
            id=cur.lastrowid or 0,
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
        rows = self._conn.execute(
            "SELECT id, pr_number, pr_url, author, author_avatar_url, body, "
            "comment_path, comment_line, github_comment_id, in_reply_to_id, created_at "
            "FROM pr_replies WHERE pr_number = ? ORDER BY created_at",
            (pr_number,),
        ).fetchall()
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
        """Sum the blockers/warnings/suggestions raised on one author's PRs.

        Mira's differentiated signal: how much review attention a contributor's
        code drew. Keyed by GitHub login recorded on each review event.
        """
        where = "WHERE author = ?"
        params: list = [author]
        if since:
            where += " AND created_at >= ?"
            params.append(since)
        row = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(blockers),0), COALESCE(SUM(warnings),0), "
            "COALESCE(SUM(suggestions),0), COALESCE(SUM(comments_posted),0) "
            f"FROM review_events {where}",
            tuple(params),
        ).fetchone()
        return {
            "reviews": int(row[0] or 0),
            "blockers": int(row[1] or 0),
            "warnings": int(row[2] or 0),
            "suggestions": int(row[3] or 0),
            "comments_posted": int(row[4] or 0),
        }

    def get_feedback_quality_by_author(self, pr_author: str) -> dict:
        """Accept/reject tallies for Mira's feedback on one author's PRs."""
        rows = self._conn.execute(
            "SELECT signal, COUNT(*) FROM feedback_events WHERE pr_author = ? GROUP BY signal",
            (pr_author,),
        ).fetchall()
        counts = {signal: int(count) for signal, count in rows}
        accepted = counts.get("accepted", 0)
        rejected = counts.get("rejected", 0)
        return {
            "accepted": accepted,
            "rejected": rejected,
            "human_review": counts.get("human_review", 0),
        }

    def get_review_stats(self, since: float | None = None) -> dict:
        """Aggregate review statistics, optionally filtered to events after *since* (epoch)."""
        where = " WHERE created_at >= ?" if since else ""
        params: tuple = (since,) if since else ()

        row = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(comments_posted),0), COALESCE(SUM(blockers),0), "
            "COALESCE(SUM(warnings),0), COALESCE(SUM(suggestions),0), "
            "COALESCE(SUM(files_reviewed),0), COALESCE(SUM(lines_changed),0), "
            "COALESCE(SUM(tokens_used),0), COALESCE(AVG(duration_ms),0) "
            f"FROM review_events{where}",
            params,
        ).fetchone()

        # Aggregate categories
        cat_where = f" WHERE categories != ''{' AND created_at >= ?' if since else ''}"
        cat_params: tuple = (since,) if since else ()
        cat_rows = self._conn.execute(
            f"SELECT categories FROM review_events{cat_where}",
            cat_params,
        ).fetchall()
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

    # Fingerprints untouched this long belong to closed/abandoned PRs — prune
    # them on write so the table doesn't grow forever.
    _FINGERPRINT_TTL = 30 * 86400

    def upsert_pr_fingerprint(self, fp: PRFingerprint) -> None:
        """Insert or update the change fingerprint for a PR in this repo."""
        now = fp.updated_at or time.time()
        self._conn.execute(
            "DELETE FROM pr_fingerprints WHERE updated_at < ?",
            (now - self._FINGERPRINT_TTL,),
        )
        self._conn.execute(
            """INSERT INTO pr_fingerprints
                   (pr_number, head_sha, title, body, paths, symbols, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(pr_number) DO UPDATE SET
                 head_sha=excluded.head_sha,
                 title=excluded.title,
                 body=excluded.body,
                 paths=excluded.paths,
                 symbols=excluded.symbols,
                 updated_at=excluded.updated_at""",
            (
                fp.pr_number,
                fp.head_sha,
                fp.title,
                fp.body,
                json.dumps(fp.paths),
                json.dumps(fp.symbols),
                now,
            ),
        )
        self._conn.commit()

    def list_pr_fingerprints(self) -> list[PRFingerprint]:
        """Return every cached PR fingerprint for this repo."""
        rows = self._conn.execute(
            "SELECT pr_number, head_sha, title, body, paths, symbols, updated_at "
            "FROM pr_fingerprints"
        ).fetchall()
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

    def list_review_context(self) -> list[ReviewContext]:
        """List all review context entries."""
        rows = self._conn.execute(
            "SELECT id, title, content, created_at, updated_at FROM review_context ORDER BY updated_at DESC"
        ).fetchall()
        return [
            ReviewContext(id=r[0], title=r[1], content=r[2], created_at=r[3], updated_at=r[4])
            for r in rows
        ]

    def get_review_context(self, context_id: int) -> ReviewContext | None:
        row = self._conn.execute(
            "SELECT id, title, content, created_at, updated_at FROM review_context WHERE id = ?",
            (context_id,),
        ).fetchone()
        if row is None:
            return None
        return ReviewContext(
            id=row[0], title=row[1], content=row[2], created_at=row[3], updated_at=row[4]
        )

    def upsert_review_context(
        self, title: str, content: str, context_id: int | None = None
    ) -> ReviewContext:
        """Create or update a review context entry."""
        now = time.time()
        if context_id is not None:
            self._conn.execute(
                "UPDATE review_context SET title = ?, content = ?, updated_at = ? WHERE id = ?",
                (title, content, now, context_id),
            )
        else:
            self._conn.execute(
                "INSERT INTO review_context (title, content, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (title, content, now, now),
            )
            context_id = self._conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        self._conn.commit()
        return self.get_review_context(context_id)  # type: ignore[return-value]

    def delete_review_context(self, context_id: int) -> None:
        self._conn.execute("DELETE FROM review_context WHERE id = ?", (context_id,))
        self._conn.commit()

    def get_files_referencing(self, target: str) -> list[ExternalRef]:
        """Find all external refs whose target contains the given string."""
        rows = self._conn.execute(
            "SELECT file_path, kind, target, description FROM external_refs WHERE target LIKE ?",
            (f"%{target}%",),
        ).fetchall()
        return [ExternalRef(file_path=r[0], kind=r[1], target=r[2], description=r[3]) for r in rows]

    def get_all_external_targets(self) -> list[str]:
        """Return all unique external ref targets."""
        rows = self._conn.execute("SELECT DISTINCT target FROM external_refs").fetchall()
        return [r[0] for r in rows]

    def _load_external_refs(self, path: str) -> list[ExternalRef]:
        rows = self._conn.execute(
            "SELECT file_path, kind, target, description FROM external_refs WHERE file_path = ?",
            (path,),
        ).fetchall()
        return [ExternalRef(file_path=r[0], kind=r[1], target=r[2], description=r[3]) for r in rows]

    def _load_symbols(self, path: str) -> list[SymbolInfo]:
        rows = self._conn.execute(
            "SELECT name, kind, signature, description FROM symbols WHERE file_path = ?",
            (path,),
        ).fetchall()
        return [SymbolInfo(name=r[0], kind=r[1], signature=r[2], description=r[3]) for r in rows]

    def _load_imports(self, path: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT target_path FROM imports WHERE source_path = ?", (path,)
        ).fetchall()
        return [r[0] for r in rows]

    def _load_symbol_refs(self, path: str) -> list[tuple[str, str, str]]:
        rows = self._conn.execute(
            "SELECT source_symbol, target_path, target_symbol "
            "FROM symbol_refs WHERE source_path = ?",
            (path,),
        ).fetchall()
        return [(r[0], r[1], r[2]) for r in rows]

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
        cur = self._conn.execute(
            "INSERT INTO feedback_events "
            "(pr_number, pr_url, comment_path, comment_line, comment_category, "
            "comment_severity, comment_title, signal, actor, pr_author, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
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
        self._conn.commit()
        row_id = cur.lastrowid
        if row_id is None:
            raise RuntimeError("INSERT into feedback_events did not return a row id")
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
        self._conn.executemany(
            "INSERT INTO feedback_events "
            "(pr_number, pr_url, comment_path, comment_line, comment_category, "
            "comment_severity, comment_title, signal, actor, pr_author, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        self._conn.commit()
        return len(rows)

    def list_feedback(self, limit: int = 500) -> list[FeedbackEventRow]:
        rows = self._conn.execute(
            "SELECT id, pr_number, pr_url, comment_path, comment_line, "
            "comment_category, comment_severity, comment_title, signal, actor, pr_author, created_at "
            "FROM feedback_events ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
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
                pr_author=r[10],
                created_at=r[11],
            )
            for r in rows
        ]

    def get_feedback_stats(self) -> dict:
        """Aggregate feedback counts by signal, category, and path directory."""
        rows = self._conn.execute(
            "SELECT signal, comment_category, comment_path, COUNT(*) "
            "FROM feedback_events GROUP BY signal, comment_category, comment_path"
        ).fetchall()
        stats: dict[str, dict[str, int]] = {}
        for signal, category, _path, count in rows:
            key = f"{signal}:{category}"
            stats.setdefault(key, {"total": 0})
            stats[key]["total"] += count
        return stats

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
        existing = self._conn.execute(
            "SELECT id, status FROM learned_rules WHERE category = ? AND path_pattern = ?",
            (category, path_pattern),
        ).fetchone()
        if existing:
            # Keep the existing approval status — re-synthesis (more samples)
            # must never silently re-activate a rejected rule or auto-approve.
            if existing[1] == "rejected":
                # An admin rejected this rule: leave their decision, and the
                # text they rejected, untouched rather than re-describing it
                # under the same verdict.
                rejected = self.get_learned_rule(existing[0])
                if rejected is not None:
                    return rejected
            self._conn.execute(
                "UPDATE learned_rules SET rule_text = ?, source_signal = ?, "
                "sample_count = ?, updated_at = ? WHERE id = ?",
                (rule_text, source_signal, sample_count, now, existing[0]),
            )
            self._conn.commit()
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
        cur = self._conn.execute(
            "INSERT INTO learned_rules "
            "(rule_text, source_signal, category, path_pattern, sample_count, "
            "active, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?)",
            (rule_text, source_signal, category, path_pattern, sample_count, status, now, now),
        )
        self._conn.commit()
        row_id = cur.lastrowid
        if row_id is None:
            raise RuntimeError("INSERT into learned_rules did not return a row id")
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

    _LR_COLS = (
        "id, rule_text, source_signal, category, path_pattern, "
        "sample_count, active, status, created_by, created_at, updated_at"
    )

    def list_active_learned_rules(self) -> list[LearnedRuleRow]:
        # Only approved + enabled rules feed reviews.
        rows = self._conn.execute(
            f"SELECT {self._LR_COLS} FROM learned_rules "
            "WHERE active = 1 AND status = 'approved' ORDER BY sample_count DESC"
        ).fetchall()
        return [self._row_to_learned_rule(r) for r in rows]

    def list_learned_rules(self, status: str | None = None) -> list[LearnedRuleRow]:
        """List learned rules, optionally filtered by approval status."""
        if status:
            rows = self._conn.execute(
                f"SELECT {self._LR_COLS} FROM learned_rules WHERE status = ? "
                "ORDER BY updated_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                f"SELECT {self._LR_COLS} FROM learned_rules ORDER BY updated_at DESC"
            ).fetchall()
        return [self._row_to_learned_rule(r) for r in rows]

    def get_learned_rule(self, rule_id: int) -> LearnedRuleRow | None:
        row = self._conn.execute(
            f"SELECT {self._LR_COLS} FROM learned_rules WHERE id = ?", (rule_id,)
        ).fetchone()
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
        """Insert an admin-authored rule (not deduped against existing)."""
        now = time.time()
        cur = self._conn.execute(
            "INSERT INTO learned_rules "
            "(rule_text, source_signal, category, path_pattern, sample_count, "
            "active, status, created_by, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?)",
            (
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
        self._conn.commit()
        row_id = cur.lastrowid
        if row_id is None:
            raise RuntimeError("INSERT into learned_rules did not return a row id")
        return self.get_learned_rule(row_id)  # type: ignore[return-value]

    def update_learned_rule(
        self, rule_id: int, rule_text: str, category: str, path_pattern: str
    ) -> None:
        self._conn.execute(
            "UPDATE learned_rules SET rule_text = ?, category = ?, path_pattern = ?, "
            "updated_at = ? WHERE id = ?",
            (rule_text, category, path_pattern, time.time(), rule_id),
        )
        self._conn.commit()

    def set_learned_rule_status(self, rule_id: int, status: str) -> None:
        self._conn.execute(
            "UPDATE learned_rules SET status = ?, updated_at = ? WHERE id = ?",
            (status, time.time(), rule_id),
        )
        self._conn.commit()

    def set_learned_rule_active(self, rule_id: int, active: bool) -> None:
        self._conn.execute(
            "UPDATE learned_rules SET active = ?, updated_at = ? WHERE id = ?",
            (int(active), time.time(), rule_id),
        )
        self._conn.commit()

    def delete_learned_rule(self, rule_id: int) -> None:
        self._conn.execute("DELETE FROM learned_rules WHERE id = ?", (rule_id,))
        self._conn.commit()

    def replace_manifest_packages(
        self,
        file_path: str,
        packages: list[dict],
    ) -> int:
        """Replace all package entries for a manifest file atomically.

        Called after an indexing pass re-reads the manifest; we want the DB
        to exactly mirror the file. Returns the number of rows inserted.
        """
        now = time.time()
        rows = [
            (
                p["name"],
                p["kind"],
                p["version"],
                file_path,
                int(bool(p.get("is_dev"))),
                now,
                int(p.get("scan_eligible", True)),
            )
            for p in _manifest_packages_for_write(file_path, packages, replace_order=True)
        ]
        with nullcontext() if self._index_write_active else self._conn:
            self._conn.execute(
                "DELETE FROM package_manifests WHERE file_path = ?",
                (file_path,),
            )
            if rows:
                self._conn.executemany(
                    "INSERT INTO package_manifests "
                    "(name, kind, version, file_path, is_dev, updated_at, scan_eligible) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )
        return len(packages)

    def list_manifest_packages(self) -> list[PackageManifestRow]:
        rows = self._conn.execute(
            "SELECT id, name, kind, version, file_path, is_dev, updated_at, scan_eligible "
            "FROM package_manifests ORDER BY name COLLATE NOCASE"
        ).fetchall()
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
        """Drop entries for manifest files that no longer exist in the repo.

        Called during indexing when we've finished the manifest pass and know
        which manifest file paths are still present.
        """
        existing = {
            r[0]
            for r in self._conn.execute(
                "SELECT DISTINCT file_path FROM package_manifests"
            ).fetchall()
        }
        stale = existing - live_paths
        if not stale:
            return 0
        self._conn.executemany(
            "DELETE FROM package_manifests WHERE file_path = ?",
            [(p,) for p in stale],
        )
        self._commit_index_write()
        return len(stale)

    def replace_vulnerabilities_for_package(
        self,
        package_name: str,
        ecosystem: str,
        package_version: str,
        vulns: list[dict],
    ) -> int:
        """Atomically replace the vulnerability rows for a single (package,
        ecosystem, version). Called after each OSV poll for that combination.

        Each dict must have keys cve_id, summary, severity, advisory_url, fixed_in.
        Empty list clears all vulns for that combination (i.e. package no
        longer affected).
        """
        now = time.time()
        existing = {
            r[0]: r[1]  # cve_id → first_seen_at
            for r in self._conn.execute(
                "SELECT cve_id, first_seen_at FROM vulnerabilities "
                "WHERE package_name = ? AND ecosystem = ? AND package_version = ?",
                (package_name, ecosystem, package_version),
            ).fetchall()
        }
        self._conn.execute(
            "DELETE FROM vulnerabilities "
            "WHERE package_name = ? AND ecosystem = ? AND package_version = ?",
            (package_name, ecosystem, package_version),
        )
        if vulns:
            rows = [
                (
                    package_name,
                    ecosystem,
                    package_version,
                    v["cve_id"],
                    v.get("summary", ""),
                    v.get("severity", "unknown"),
                    v.get("advisory_url", ""),
                    v.get("fixed_in", ""),
                    existing.get(v["cve_id"], now),  # preserve first_seen_at
                    now,
                )
                for v in vulns
            ]
            self._conn.executemany(
                "INSERT INTO vulnerabilities "
                "(package_name, ecosystem, package_version, cve_id, summary, "
                "severity, advisory_url, fixed_in, first_seen_at, last_seen_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
        self._conn.commit()
        return len(vulns)

    def prune_stale_vulnerabilities(self, active_keys: set[tuple[str, str, str]]) -> int:
        """Delete vulnerability rows whose (name, ecosystem, version) tuple
        is no longer in this repo's dependency set.

        Called by the OSV poller before each scan so stale advisories from
        previous package versions (e.g. `litellm 1.30` after `uv.lock`
        resolves to `1.81.10`) don't linger.
        """
        rows = self._conn.execute(
            "SELECT DISTINCT package_name, ecosystem, package_version FROM vulnerabilities"
        ).fetchall()
        stale = [(n, e, v) for n, e, v in rows if (n, e, v) not in active_keys]
        if not stale:
            return 0
        self._conn.executemany(
            "DELETE FROM vulnerabilities WHERE package_name=? AND ecosystem=? AND package_version=?",
            stale,
        )
        self._conn.commit()
        return len(stale)

    def list_vulnerabilities(self) -> list[VulnerabilityRow]:
        rows = self._conn.execute(
            "SELECT id, package_name, ecosystem, package_version, cve_id, "
            "summary, severity, advisory_url, fixed_in, first_seen_at, last_seen_at "
            "FROM vulnerabilities "
            "ORDER BY CASE severity "
            "WHEN 'critical' THEN 0 WHEN 'high' THEN 1 "
            "WHEN 'moderate' THEN 2 WHEN 'low' THEN 3 ELSE 4 END, "
            "package_name COLLATE NOCASE"
        ).fetchall()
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
        rows = self._conn.execute(
            "SELECT severity, COUNT(*) FROM vulnerabilities GROUP BY severity"
        ).fetchall()
        return {r[0]: r[1] for r in rows}


# Org-wide aggregation over per-repo SQLite stores. Mirrors the Postgres
# helpers in pg_store.py for self-host setups where each repo is a
# separate SQLite file under MIRA_INDEX_DIR.


def _iter_repo_dbs(index_dir: str) -> list[tuple[str, str, str, str]]:
    """Yield (platform, owner, repo, db_path) for each repo SQLite file.

    GitHub repos live flat at ``{owner}/{repo}.db`` (back-compat); other
    platforms are namespaced under ``_{platform}/`` and may have nested-group
    owners, so those are walked recursively.
    """
    out: list[tuple[str, str, str, str]] = []
    if not os.path.isdir(index_dir):
        return out
    for entry in sorted(os.listdir(index_dir)):
        entry_path = os.path.join(index_dir, entry)
        if not os.path.isdir(entry_path) or entry.startswith("."):
            continue
        if entry.startswith("_"):
            platform = entry[1:]
            for root, _dirs, files in os.walk(entry_path):
                for fname in sorted(files):
                    if not fname.endswith(".db"):
                        continue
                    rel = os.path.relpath(os.path.join(root, fname), entry_path)
                    owner = os.path.dirname(rel)
                    out.append((platform, owner, fname[:-3], os.path.join(root, fname)))
            continue
        for fname in sorted(os.listdir(entry_path)):
            if fname.endswith(".db"):
                out.append(("github", entry, fname[:-3], os.path.join(entry_path, fname)))
    return out


def list_packages_org_wide_sqlite() -> list[dict]:
    """SQLite equivalent of pg_store.list_packages_org_wide."""
    index_dir = os.environ.get("MIRA_INDEX_DIR", _INDEX_DIR)
    out: list[dict] = []
    for platform, owner, repo, db_path in _iter_repo_dbs(index_dir):
        try:
            conn = sqlite3.connect(Path(db_path).absolute().as_uri() + "?mode=ro", uri=True)
            try:
                rows = conn.execute(
                    "SELECT DISTINCT kind, name, version, file_path FROM package_manifests "
                    "WHERE kind IN ('npm', 'pip', 'go', 'rust', 'composer') AND version != ''"
                ).fetchall()
            finally:
                conn.close()
        except sqlite3.Error:
            continue
        for kind, name, version, file_path in rows:
            out.append(
                {
                    "platform": platform,
                    "owner": owner,
                    "repo": repo,
                    "kind": kind,
                    "name": name,
                    "version": version,
                    "file_path": file_path,
                }
            )
    return out


def search_packages_org_wide_sqlite(
    name: str | None = None,
    version: str | None = None,
    kind: str | None = None,
    is_dev: bool | None = None,
    limit: int = 500,
) -> list[dict]:
    """SQLite equivalent of pg_store.search_packages_org_wide."""
    index_dir = os.environ.get("MIRA_INDEX_DIR", _INDEX_DIR)
    rows: list[dict] = []
    for platform, owner, repo, db_path in _iter_repo_dbs(index_dir):
        try:
            conn = sqlite3.connect(Path(db_path).absolute().as_uri() + "?mode=ro", uri=True)
            try:
                cur = conn.execute(
                    "SELECT name, kind, version, file_path, is_dev FROM package_manifests"
                )
                for r_name, r_kind, r_version, r_file, r_dev in matching_sqlite_packages(
                    cur.fetchall(), name=name, version=version, kind=kind, is_dev=is_dev
                ):
                    rows.append(
                        {
                            "platform": platform,
                            "owner": owner,
                            "repo": repo,
                            "name": r_name,
                            "kind": r_kind,
                            "version": r_version,
                            "file_path": r_file,
                            "is_dev": bool(r_dev),
                        }
                    )
            finally:
                conn.close()
        except sqlite3.Error:
            continue

    rows.sort(key=lambda r: (r["name"].lower(), r["owner"], r["repo"]))
    return rows[:limit]


def search_package_groups_org_wide_sqlite(
    name: str | None = None,
    version: str | None = None,
    kind: str | None = None,
    is_dev: bool | None = None,
    limit: int = 500,
) -> list[dict]:
    """Select final package groups while streaming each read-only SQLite store."""
    index_dir = os.environ.get("MIRA_INDEX_DIR", _INDEX_DIR)
    groups = PackageGroups(limit)
    for platform, owner, repo, db_path in _iter_repo_dbs(index_dir):
        checkpoint = groups.checkpoint()
        completed = False
        try:
            conn = sqlite3.connect(Path(db_path).absolute().as_uri() + "?mode=ro", uri=True)
            try:
                cursor = conn.cursor()
                try:
                    cursor.execute(
                        "SELECT name, kind, version, file_path, is_dev FROM package_manifests"
                    )
                    for r_name, r_kind, r_version, r_file, r_dev in matching_sqlite_packages(
                        cursor, name=name, version=version, kind=kind, is_dev=is_dev
                    ):
                        groups.add(
                            {
                                "platform": platform,
                                "owner": owner,
                                "repo": repo,
                                "name": r_name,
                                "kind": r_kind,
                                "version": r_version,
                                "file_path": r_file,
                                "is_dev": bool(r_dev),
                            }
                        )
                    completed = True
                finally:
                    cursor.close()
            finally:
                conn.close()
        except sqlite3.Error:
            # Like the raw reader, keep complete rows if only cleanup failed.
            if not completed:
                groups.restore(checkpoint)
    return groups.finish()


def count_vulnerabilities_org_wide_sqlite() -> dict[str, int]:
    """Count persisted vulnerabilities by raw severity across SQLite stores."""
    index_dir = os.environ.get("MIRA_INDEX_DIR", _INDEX_DIR)
    counts: dict[str, int] = {}
    for _platform, _owner, _repo, db_path in _iter_repo_dbs(index_dir):
        try:
            # Read-only mode also prevents recreating a DB removed after discovery.
            conn = sqlite3.connect(Path(db_path).absolute().as_uri() + "?mode=ro", uri=True)
            try:
                rows = conn.execute(
                    "SELECT severity, COUNT(*) FROM vulnerabilities GROUP BY severity"
                ).fetchall()
            finally:
                conn.close()
        except sqlite3.Error:
            continue
        for severity, count in rows:
            counts[severity] = counts.get(severity, 0) + count
    return counts


def list_vulnerabilities_org_wide_sqlite(limit: int = 1000) -> list[dict]:
    """SQLite equivalent of pg_store.list_vulnerabilities_org_wide."""
    index_dir = os.environ.get("MIRA_INDEX_DIR", _INDEX_DIR)
    severity_order = {"critical": 0, "high": 1, "moderate": 2, "low": 3}
    rows: list[dict] = []
    for platform, owner, repo, db_path in _iter_repo_dbs(index_dir):
        try:
            conn = sqlite3.connect(Path(db_path).absolute().as_uri() + "?mode=ro", uri=True)
            try:
                cur = conn.execute(
                    "SELECT package_name, ecosystem, package_version, cve_id, summary, "
                    "severity, advisory_url, fixed_in, last_seen_at FROM vulnerabilities"
                )
                for r in cur.fetchall():
                    rows.append(
                        {
                            "platform": platform,
                            "owner": owner,
                            "repo": repo,
                            "package_name": r[0],
                            "ecosystem": r[1],
                            "package_version": r[2],
                            "cve_id": r[3],
                            "summary": r[4],
                            "severity": r[5],
                            "advisory_url": r[6],
                            "fixed_in": r[7],
                            "last_seen_at": r[8],
                        }
                    )
            finally:
                conn.close()
        except sqlite3.Error:
            continue

    rows.sort(key=lambda r: (severity_order.get(r["severity"], 4), r["package_name"].lower()))
    return rows[:limit]


def _store_has_files(path: str) -> bool:
    """Whether a per-repo SQLite store holds any indexed file."""
    conn = sqlite3.connect(path)
    try:
        return conn.execute("SELECT 1 FROM files LIMIT 1").fetchone() is not None
    except sqlite3.OperationalError:  # no schema yet
        return False
    finally:
        conn.close()


def rename_repo_index(owner: str, old: str, new: str, platform: str = "github") -> None:
    """Move a renamed repo's index (and relationship overrides) to its new name.

    Mirrors ``IndexStore.open``: Postgres rows are re-keyed in place, a SQLite
    store is a per-repo file that gets moved. Never overwrites an existing store.
    """
    key_owner = owner if platform == "github" else f"_{platform}/{owner}"
    index_dir = os.environ.get("MIRA_INDEX_DIR", _INDEX_DIR)
    db_url = os.environ.get("DATABASE_URL", "")
    if db_url.startswith("postgresql://") or db_url.startswith("postgres://"):
        from mira.index.pg_store import rename_repo_pg

        rename_repo_pg(db_url, key_owner, old, new)
    else:
        src = os.path.join(index_dir, key_owner, f"{old}.db")
        dst = os.path.join(index_dir, key_owner, f"{new}.db")
        if os.path.exists(src):
            if os.path.exists(dst):
                if _store_has_files(dst):
                    raise FileExistsError(f"Index store already exists for {owner}/{new}")
                # An empty store, e.g. one created and then interrupted, is replaced.
                for suffix in ("", "-wal", "-shm"):
                    if os.path.exists(dst + suffix):
                        os.remove(dst + suffix)
            for suffix in ("", "-wal", "-shm"):
                if os.path.exists(src + suffix):
                    os.replace(src + suffix, dst + suffix)

    rel_path = os.path.join(index_dir, "_relationships.db")
    if os.path.exists(rel_path):
        old_full, new_full = f"{owner}/{old}", f"{owner}/{new}"
        conn = sqlite3.connect(rel_path)
        try:
            with conn:
                for table in ("relationship_overrides", "custom_edges"):
                    for col in ("source_repo", "target_repo"):
                        conn.execute(
                            f"UPDATE OR IGNORE {table} SET {col}=? WHERE {col}=?",
                            (new_full, old_full),
                        )
                        # A row left behind duplicates one already under the new name,
                        # which wins; dropping it keeps a reused old name clean.
                        dropped = conn.execute(
                            f"DELETE FROM {table} WHERE {col}=?", (old_full,)
                        ).rowcount
                        if dropped:
                            logger.warning(
                                "Dropped %d %s row(s) for %s that duplicate %s",
                                dropped,
                                table,
                                old_full,
                                new_full,
                            )
        finally:
            conn.close()


def list_learned_rules_org_wide_sqlite(limit: int = 500, status: str | None = None) -> list[dict]:
    """SQLite equivalent of pg_store.list_learned_rules_org_wide.

    Returns every rule with its id/active/status (optionally filtered by
    status) so the dashboard can approve/reject and CRUD specific rules.
    """
    index_dir = os.environ.get("MIRA_INDEX_DIR", _INDEX_DIR)
    rows: list[dict] = []
    for platform, owner, repo, db_path in _iter_repo_dbs(index_dir):
        try:
            conn = sqlite3.connect(Path(db_path).absolute().as_uri() + "?mode=ro", uri=True)
            try:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(learned_rules)").fetchall()}
                has_status = "status" in cols
                # Pre-migration DBs have no status column → treat all as approved.
                if status and not has_status and status != "approved":
                    continue
                status_sel = "status" if has_status else "'approved'"
                created_by_sel = "created_by" if "created_by" in cols else "''"
                where, params = "", ()
                if status and has_status:
                    where, params = " WHERE status = ?", (status,)
                cur = conn.execute(
                    "SELECT id, rule_text, source_signal, category, path_pattern, "
                    f"sample_count, active, {status_sel}, {created_by_sel}, "
                    "created_at, updated_at "
                    f"FROM learned_rules{where} ORDER BY updated_at DESC",
                    params,
                )
                for r in cur.fetchall():
                    rows.append(
                        {
                            "id": r[0],
                            "platform": platform,
                            "owner": owner,
                            "repo": repo,
                            "rule_text": r[1],
                            "source_signal": r[2],
                            "category": r[3],
                            "path_pattern": r[4],
                            "sample_count": r[5],
                            "active": bool(r[6]),
                            "status": r[7],
                            "created_by": r[8],
                            "created_at": r[9],
                            "updated_at": r[10],
                        }
                    )
            finally:
                conn.close()
        except sqlite3.Error:
            continue
    rows.sort(key=lambda r: -(r["updated_at"] or 0.0))
    return rows[:limit]


def latest_github_outcome(owner: str, repo: str, number: int) -> str:
    """Read only the newest event, without creating an index on a skipped webhook."""
    url = os.environ.get("DATABASE_URL", "")
    if url.startswith(("postgresql://", "postgres://")):
        from mira.index.pg_store import _pg_cursor

        with _pg_cursor(url) as cur:
            cur.execute(
                "SELECT outcome_json FROM review_events WHERE owner=%s AND repo=%s "
                "AND pr_number=%s ORDER BY id DESC LIMIT 1",
                (owner, repo, number),
            )
            row = cur.fetchone()
    else:
        path = Path(os.environ.get("MIRA_INDEX_DIR", _INDEX_DIR)) / owner / f"{repo}.db"
        if not path.is_file():
            return ""
        with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)) as conn:
            row = conn.execute(
                "SELECT outcome_json FROM review_events WHERE pr_number=? ORDER BY id DESC LIMIT 1",
                (number,),
            ).fetchone()
    return row[0] if row else ""


@contextmanager
def github_walkthrough_lock(owner: str, repo: str, number: int) -> Iterator[None]:
    """Serialize GitHub read/edit pairs with normal walkthrough edits across workers."""
    url = os.environ.get("DATABASE_URL", "")
    if url.startswith(("postgresql://", "postgres://")):
        from mira.index.pg_store import _index_transaction

        with _index_transaction(url) as conn:
            key = json.dumps(["walkthrough", owner.lower(), repo.lower(), number])
            conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))
            yield
        return

    # A separate lock file keeps the index writable during GitHub I/O.
    directory = Path(os.environ.get("MIRA_INDEX_DIR", _INDEX_DIR))
    if not directory.exists():
        # No local review history to reconcile (e.g. a standalone CLI run).
        yield
        return
    # GitHub repository names are case insensitive, including in manual PR URLs.
    path = directory / f".{owner.lower()}.{repo.lower()}.walkthrough.lock"
    with closing(sqlite3.connect(path, timeout=30)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        yield


def clear_pending_walkthrough(
    owner: str, repo: str, number: int, original: str, updated: str
) -> None:
    """Only acknowledge the exact run we repaired, even if another review just finished."""
    url = os.environ.get("DATABASE_URL", "")
    if url.startswith(("postgresql://", "postgres://")):
        from mira.index.pg_store import _pg_cursor

        with _pg_cursor(url) as cur:
            cur.execute(
                "UPDATE review_events SET outcome_json=%s WHERE owner=%s AND repo=%s "
                "AND pr_number=%s AND outcome_json=%s",
                (updated, owner, repo, number, original),
            )
    else:
        path = Path(os.environ.get("MIRA_INDEX_DIR", _INDEX_DIR)) / owner / f"{repo}.db"
        with (
            closing(sqlite3.connect(path.absolute().as_uri() + "?mode=rw", uri=True)) as conn,
            conn,
        ):
            conn.execute(
                "UPDATE review_events SET outcome_json=? WHERE pr_number=? AND outcome_json=?",
                (updated, number, original),
            )
