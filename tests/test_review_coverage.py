"""Validate full review coverage against synthetic Gitea responses."""

import asyncio
import base64
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import AsyncMock, patch

from mira.core.review_coverage import prepare_diff, verify_coverage, verify_tail


class CoverageTests(TestCase):
    def check(
        self,
        paths=("a",),
        required=("a",),
        reviewed=("a",),
        *,
        head="current",
        files=None,
        count=None,
        page_size=50,
        base="main",
        additions=1,
        **changes,
    ):
        pages = [
            [
                {"filename": p, "additions": additions, "deletions": 0}
                for p in paths[i : i + page_size]
            ]
            for i in range(0, len(paths), page_size)
        ] + [[]]
        metadata = {
            "head": {"sha": head},
            "base": {"repo": {"id": 1}, "ref": base},
            "merge_base": "merge",
            "changed_files": len(paths) if count is None else count,
        }
        request = AsyncMock(side_effect=[Obj(json=lambda x=x: x) for x in [*pages, metadata]])
        provider = Obj(_pr=lambda _: "pr", _request=request)
        result = Obj(
            reviewed_files=len(reviewed),
            reviewed_paths=reviewed,
            total_chunks=1,
            failed_chunks=[],
            failed_paths=[],
            skipped_reason=None,
            skipped_paths=[],
            security_failures=[],
            dependency_failures=[],
        )
        vars(result).update(changes)
        marker = asyncio.run(
            verify_coverage(
                provider,
                Obj(head_sha="current"),
                (1, "main", "merge", len(paths)),
                [
                    Obj(
                        path=p,
                        is_binary=False,
                        change_type=Obj(value="modified"),
                        added_lines=1,
                        deleted_lines=0,
                    )
                    for p in (paths if files is None else files)
                ],
                set(required),
                result,
            )
        )
        self.assertEqual(request.call_args_list[-1].args, ("GET", "pr"))
        return marker

    def test_capped_deletion_must_be_absent_at_head_even_without_api_status(self):
        rows = [{"filename": "a", "additions": 0, "deletions": 1}]
        request = AsyncMock(
            side_effect=[
                Obj(json=lambda: rows),
                Obj(json=list),
                Obj(
                    status_code=200,
                    json=lambda: {"path": "a", "mode": "120000", "target": "x", "size": 1},
                ),
            ]
        )
        provider = Obj(_repo=lambda _: "repo", _pr=lambda _: "pr", _request=request)
        with self.assertRaisesRegex(RuntimeError, "still exists"):
            asyncio.run(
                verify_coverage(
                    provider,
                    Obj(head_sha="head"),
                    (1, "main", "merge", 1),
                    [
                        Obj(
                            path="a",
                            added_lines=0,
                            deleted_lines=1,
                            is_binary=False,
                            change_type=Obj(value="deleted"),
                        )
                    ],
                    set(),
                    Obj(),
                )
            )

    def test_reordered_rows_do_not_hide_final_deletion(self):
        rows = [
            {"filename": "b", "status": "deleted", "additions": 0, "deletions": 1},
            {"filename": "a", "status": "modified", "additions": 1, "deletions": 1},
        ]
        request = AsyncMock(
            side_effect=[
                Obj(json=lambda: rows),
                Obj(json=list),
                Obj(
                    status_code=200,
                    json=lambda: {"path": "b", "mode": "120000", "target": "x", "size": 1},
                ),
            ]
        )
        provider = Obj(_repo=lambda _: "repo", _pr=lambda _: "pr", _request=request)
        files = [
            Obj(
                path="a",
                added_lines=1,
                deleted_lines=1,
                is_binary=False,
                change_type=Obj(value="modified"),
            ),
            Obj(
                path="b",
                added_lines=0,
                deleted_lines=1,
                is_binary=False,
                change_type=Obj(value="deleted"),
            ),
        ]
        with self.assertRaisesRegex(RuntimeError, "still exists"):
            asyncio.run(
                verify_coverage(
                    provider, Obj(head_sha="head"), (1, "main", "merge", 2), files, {"a"}, Obj()
                )
            )

    def test_displaced_rename(self):
        def check(data, hunks):
            def response(name, content):
                return Obj(
                    status_code=200,
                    json=lambda: {
                        "path": name,
                        "mode": "100644",
                        "size": len(content),
                        "encoding": "base64",
                        "content": base64.b64encode(content),
                    },
                )

            request = AsyncMock(
                side_effect=[
                    Obj(status_code=404),
                    Obj(status_code=404),
                    response("old", b"a\n"),
                    response("new", data),
                ]
            )
            provider = Obj(_repo=lambda _: "repo", _request=request)
            asyncio.run(
                verify_tail(
                    provider,
                    Obj(head_sha="head"),
                    (1, "main", "merge", 1),
                    Obj(path="new", old_path="old", hunks=hunks),
                    "rename from old\nrename to new\n",
                )
            )

        check(b"a\n", [])
        check(b"b\n", [Obj(content="@@ -1 +1 @@ function context\n-a\n+b\n")])
        with self.assertRaises(RuntimeError):
            check(b"b\n", [Obj(content="@@ -2 +2 @@ function context\n-a\n+b\n")])
        with self.assertRaises(RuntimeError):
            check(b"b\n", [])

    def test_parent_deleted_and_replaced_by_directory(self):
        rows = [
            {"filename": "a", "status": "deleted", "additions": 0, "deletions": 1},
            {"filename": "a/b", "status": "added", "additions": 1, "deletions": 0},
        ]
        # A preceding type change takes two of three available rows.
        rows[:0] = [
            {"filename": "0", "status": "deleted", "additions": 0, "deletions": 1},
            {"filename": "0", "status": "added", "additions": 1, "deletions": 0},
        ]
        metadata = {
            "base": {"repo": {"id": 1}, "ref": "main"},
            "head": {"sha": "head"},
            "merge_base": "merge",
            "changed_files": 3,
        }
        request = AsyncMock(
            side_effect=[
                Obj(json=lambda: rows[:3]),
                Obj(json=list),
                Obj(status_code=200, json=lambda: [{"path": "a/b"}]),
                Obj(status_code=404),
                Obj(
                    status_code=200,
                    json=lambda: {
                        "path": "a/b",
                        "mode": "100644",
                        "encoding": "base64",
                        "content": base64.b64encode(b"b\n"),
                        "size": 2,
                    },
                ),
                Obj(json=lambda: metadata),
            ]
        )
        provider = Obj(_repo=lambda _: "repo", _pr=lambda _: "pr", _request=request)
        files = [
            Obj(
                path=row["filename"],
                is_binary=False,
                change_type=Obj(value="modified"),
                added_lines=row["additions"],
                deleted_lines=row["deletions"],
            )
            for row in rows[1:]
        ]
        files[0].deleted_lines = 1
        files[-1].hunks = [Obj(content="@@ -0,0 +1 @@\n+b\n")]
        diff = (
            "".join(f"diff --git a/{f.path} b/{f.path}\n" for f in files) + "new file mode 100644\n"
        )
        result = Obj(
            reviewed_files=2,
            reviewed_paths=["0", "a/b"],
            total_chunks=1,
            failed_chunks=[],
            failed_paths=[],
            skipped_reason=None,
            skipped_paths=[],
            security_failures=[],
            dependency_failures=[],
        )
        marker = asyncio.run(
            verify_coverage(
                provider,
                Obj(head_sha="head"),
                (1, "main", "merge", 3),
                files,
                {"0", "a/b"},
                result,
                {"0"},
                diff,
            )
        )
        self.assertIn("reviewed=2 excluded=1", marker)

    def test_displaced_metadata_requires_exact_mode_and_content(self):
        def check(old, new, header, data=b""):
            def response(mode, content):
                if not mode:
                    return Obj(status_code=404)
                return Obj(
                    status_code=200,
                    json=lambda: {
                        "path": "a",
                        "mode": mode,
                        "target": "x",
                        "size": 1 if mode == "120000" else len(content),
                        "encoding": "base64",
                        "content": base64.b64encode(content),
                    },
                )

            request = AsyncMock(side_effect=[response(old, b""), response(new, data)])
            provider = Obj(_repo=lambda _: "repo", _request=request)
            asyncio.run(
                verify_tail(
                    provider,
                    Obj(head_sha="head"),
                    (1, "main", "merge", 1),
                    Obj(path="a", hunks=[]),
                    header,
                )
            )

        check("100644", "100755", "old mode 100644\nnew mode 100755\n")
        check(None, "100644", "new file mode 100644\n")
        check("100644", None, "deleted file mode 100644\n")
        with self.assertRaises(RuntimeError):
            check("100644", "100755", "")
        with self.assertRaises(RuntimeError):
            check("100644", "120000", "")
        with (
            patch.dict(
                "os.environ",
                {
                    "GIT_CONFIG_COUNT": "1",
                    "GIT_CONFIG_KEY_0": "core.bigFileThreshold",
                    "GIT_CONFIG_VALUE_0": "1",
                },
            ),
            self.assertRaises(RuntimeError),
        ):
            check("100644", "100644", "", b"missing hunk")

    def test_type_change_and_displaced_tail(self):
        path = "dir/a"
        header = "diff --git a/dir/a b/dir/a\n"
        diff = (
            header + "deleted file mode 100755\n--- a/dir/a\n+++ /dev/null\n"
            "@@ -1 +0,0 @@\n-old\n" + header + "new file mode 120000\n--- /dev/null\n+++ b/dir/a\n"
            "@@ -0,0 +1 @@\n+link\n\\ No newline at end of file\n"
            "diff --git a/b b/b\n--- a/b\n+++ b/b\n@@ -1 +1 @@\n-old\n+new\n"
        )
        raw = [
            Obj(path=path, change_type=Obj(value="deleted"), deleted_lines=1),
            Obj(path=path, change_type=Obj(value="added"), added_lines=1),
            Obj(path="b"),
        ]
        before = (1, "main", "merge", 2)
        pr = Obj(head_sha="head")
        rows = [
            {"filename": path, "status": "deleted", "additions": 0, "deletions": 1},
            {"filename": path, "status": "added", "additions": 1, "deletions": 0},
        ]
        metadata = {
            "base": {"repo": {"id": 1}, "ref": "main"},
            "head": {"sha": "head"},
            "merge_base": "merge",
            "changed_files": 2,
        }

        def request(method, url, **kwargs):
            if "/contents/" in url:
                name, ref = url.split("/contents/")[1].split("?ref=")
                if name == "dir%2Fa" and ref == "head":
                    row = {"mode": "120000", "target": "link", "size": 4, "path": path}
                else:
                    row = {
                        "mode": "100755",
                        "path": "b" if name == "b" else path,
                        "size": 4,
                        "encoding": "base64",
                        "content": base64.b64encode(b"new\n" if ref == "head" else b"old\n"),
                    }
            elif "/files?" in url:
                row = rows if url.endswith("page=1") else []
            else:
                row = metadata
            return Obj(status_code=200, json=lambda: row)

        provider = Obj(
            _repo=lambda _: "repo", _pr=lambda _: "pr", _request=AsyncMock(side_effect=request)
        )

        def prepare(text):
            return asyncio.run(prepare_diff(provider, pr, before, text, raw))

        normalized, pairs = prepare(diff)
        self.assertEqual(pairs, {path})
        self.assertEqual(normalized.count(header), 1)
        self.assertIn("@@ -1,1 +1,1 @@\n-old\n+link\n", normalized)
        for bad in (
            diff.replace("-old", "-bad"),
            diff.replace("120000", "100644"),
            diff.replace("+link", "+evil"),
        ):
            with self.assertRaises(RuntimeError):
                prepare(bad)

        files = [
            Obj(
                path=p,
                is_binary=False,
                change_type=Obj(value="modified"),
                added_lines=1,
                deleted_lines=1,
                hunks=[Obj(content="@@ -1 +1 @@\n-old\n+new\n")],
            )
            for p in (path, "b")
        ]

        def verify(required=(path, "b"), reviewed=(path, "b")):
            result = Obj(
                reviewed_files=len(reviewed),
                reviewed_paths=reviewed,
                total_chunks=1,
                failed_chunks=[],
                failed_paths=[],
                skipped_reason=None,
                skipped_paths=[],
                security_failures=[],
                dependency_failures=[],
            )
            return asyncio.run(
                verify_coverage(
                    provider, pr, before, files, set(required), result, pairs, normalized
                )
            )

        self.assertIn("reviewed=2", verify())
        with self.assertRaises(RuntimeError):
            verify(("b",), ("b",))
        with self.assertRaises(RuntimeError):
            verify(reviewed=(path,))
        files[1].hunks[0].content = "@@ -1 +1 @@\n-old\n+bad\n"
        with self.assertRaises(RuntimeError):
            verify()
        files[1].hunks[0].content = "@@ -1 +1 @@\n-old\n+new\n"
        rows[1]["status"] = "deleted"
        with self.assertRaises(RuntimeError):
            verify()
        rows.pop()
        with self.assertRaises(RuntimeError):
            verify()

    def test_full_review_paginated_and_mixed_exclusions(self):
        self.assertIn("reviewed=1 excluded=1", self.check(("a", "a.lock")))
        paths = [str(i) for i in range(51)]
        self.assertIn("reviewed=51 excluded=0", self.check(paths, paths, paths, page_size=25))

    def test_only_explicit_filter_skip_can_finish_without_any_reviewed_paths(self):
        self.assertIn(
            "reviewed=0 excluded=1",
            self.check(("a.lock",), (), (), skipped_reason="All files matched exclusion rules"),
        )

    def test_denies_empty_partial_failed_stale_and_mismatched_results(self):
        for args in (
            {"reviewed": (), "skipped_reason": "No files to review"},
            {"reviewed": (), "skipped_reason": "All files matched exclusion rules"},
            {"paths": (), "required": (), "reviewed": ()},
            {"paths": ("../a",), "required": ("../a",)},
            {"files": []},
            {"files": ["b"]},
            {"base": "other"},
            {"additions": 2},
            {"count": 2},
            {"paths": ["a", "a"]},
            {"head": "old"},
            {"paths": ["a", "b"], "required": ["a", "b"]},
            {"total_chunks": 0},
            {"reviewed_files": 0},
            {"skipped_paths": ["b"]},
            {"failed_chunks": [1]},
            {"security_failures": [1]},
            {"dependency_failures": [1]},
            {"failed_paths": ["a"]},
        ):
            with self.subTest(args=args), self.assertRaises(RuntimeError):
                self.check(**args)
