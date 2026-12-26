"""Shared fixture data: Go edges stored under a package directory.

A Go import names a directory, so the indexing model often returns that
directory as the target. Both stores must still find the callers of a file in it.
"""

from __future__ import annotations

from mira.index.store import FileSummary, SymbolInfo


def go_package_summaries() -> list[FileSummary]:
    def go(path: str, symbols: list[str], imports=(), refs=()) -> FileSummary:
        return FileSummary(
            path=path,
            language="go",
            summary=path,
            content_hash=path,
            symbols=[SymbolInfo(n, "function", f"func {n}()", "") for n in symbols],
            imports=list(imports),
            symbol_refs=list(refs),
        )

    return [
        go("internal/rules/retry.go", ["Decide"]),
        go("internal/rules/limits.go", ["Limit"]),
        go("internal/rules/deep/deep.go", ["Decide"]),
        go("root.go", ["Setup"]),
        go(
            "internal/retry/retry.go",
            ["Do"],
            ["internal/rules"],
            [("Do", "internal/rules", "Decide")],
        ),
        go(
            "cmd/app/main.go",
            ["main"],
            ["internal/rules/", "internal/rules/retry.go", "."],
            [
                ("main", "internal/rules/", "Decide"),
                ("main", "internal/rules/retry.go", "Decide"),
                ("main", ".", "Setup"),
            ],
        ),
    ]


def check_go_package_edges(store) -> None:
    for summary in go_package_summaries():
        store.upsert_summary(summary)

    # A caller stored under both the directory and the file counts once.
    assert sorted(store.get_call_graph("internal/rules/retry.go", "Decide")) == [
        ("cmd/app/main.go", "main"),
        ("internal/retry/retry.go", "Do"),
    ]
    assert store.get_call_graph("root.go", "Setup") == [("cmd/app/main.go", "main")]
    # Other symbols and other packages stay apart.
    assert store.get_call_graph("internal/rules/limits.go", "Limit") == []
    assert store.get_call_graph("internal/rules/deep/deep.go", "Decide") == []

    assert sorted(store.get_dependents("internal/rules/retry.go")) == [
        "cmd/app/main.go",
        "internal/retry/retry.go",
    ]
    assert store.get_inbound_edge_counts(["internal/rules/retry.go"]) == {
        "internal/rules/retry.go": 4
    }
    assert [e.path for e in store.get_blast_radius(["internal/rules/retry.go"])] == [
        "cmd/app/main.go",
        "internal/retry/retry.go",
    ]


def check_directory_targets_are_go_only(store) -> None:
    store.upsert_summary(
        FileSummary(
            path="app/main.py",
            language="python",
            summary="",
            content_hash="h",
            imports=["app/lib"],
            symbol_refs=[("main", "app/lib", "run")],
        )
    )
    assert store.get_call_graph("app/lib/core.py", "run") == []
    assert store.get_dependents("app/lib/core.py") == []
