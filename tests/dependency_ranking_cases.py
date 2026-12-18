"""Shared fixture data for the per-store ``get_dependency_rankings`` tests.

Both stores must rank a repo's files by inbound symbol references exactly the
way the dashboard used to compute it with one ``get_call_graph`` call per
symbol: a file's dependents are the distinct ``(caller_path, caller_symbol)``
pairs that reference one of the file's own symbols from another file, and its
reference count (the badge's metric) is the number of such reference rows.
"""

from __future__ import annotations

from mira.index.store import DependencyRanking, FileSummary, SymbolInfo


def _sym(name: str) -> SymbolInfo:
    return SymbolInfo(name, "function", f"def {name}()", "")


def ranking_summaries() -> list[FileSummary]:
    return [
        FileSummary(
            path="core.py",
            language="python",
            summary="Core.",
            content_hash="h-core",
            symbols=[_sym("run"), _sym("helper")],
            # A file calling itself is not a dependent.
            symbol_refs=[("helper", "core.py", "run")],
        ),
        FileSummary(
            path="a.py",
            language="python",
            summary="A.",
            content_hash="h-a",
            symbols=[_sym("a1")],
            # Two refs from the same caller symbol count as one dependent.
            symbol_refs=[("a1", "core.py", "run"), ("a1", "core.py", "helper")],
        ),
        FileSummary(
            path="b.py",
            language="python",
            summary="B.",
            content_hash="h-b",
            symbols=[_sym("b1"), _sym("b2")],
            symbol_refs=[
                ("b1", "core.py", "run"),
                ("b2", "core.py", "run"),
                ("b1", "a.py", "a1"),
                ("b2", "d.py", "d1"),
                # Not a symbol of core.py: ignored.
                ("b1", "core.py", "ghost"),
                # Target file is not indexed: ignored.
                ("b1", "vendor/lib.py", "x"),
            ],
        ),
        FileSummary(
            path="d.py",
            language="python",
            summary="D.",
            content_hash="h-d",
            symbols=[_sym("d1")],
        ),
    ]


EXPECTED_RANKINGS = [
    DependencyRanking(
        path="core.py",
        summary="Core.",
        referenced_symbols=["helper", "run"],
        dependent_count=3,
        # a1->run, a1->helper, b1->run, b2->run: a1 counts once as a caller
        # but twice as a reference.
        reference_count=4,
    ),
    # Ties keep path order.
    DependencyRanking(
        path="a.py", summary="A.", referenced_symbols=["a1"], dependent_count=1, reference_count=1
    ),
    DependencyRanking(
        path="d.py", summary="D.", referenced_symbols=["d1"], dependent_count=1, reference_count=1
    ),
]
