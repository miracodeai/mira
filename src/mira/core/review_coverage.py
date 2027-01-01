"""Fail Gitea reviews before publication or progress updates on missing coverage."""

from __future__ import annotations

import base64
import re
import subprocess
from collections import Counter
from collections.abc import Set
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from urllib.parse import quote

if TYPE_CHECKING:
    from mira.models import FileDiff, PRInfo, ReviewResult
    from mira.providers.forgejo import ForgejoProvider

Revision = tuple[int, str, str, int]


async def revision(provider: ForgejoProvider, pr: PRInfo) -> Revision:
    metadata = (await provider._request("GET", provider._pr(pr))).json()
    if not pr.head_sha or metadata["head"]["sha"] != pr.head_sha:
        raise RuntimeError("Gitea PR head changed during review")
    base = metadata["base"]
    # Gitea computes the PR patch from the merge base. Unrelated pushes to
    # main can move base.sha without changing that patch.
    return base["repo"]["id"], base["ref"], metadata["merge_base"], metadata["changed_files"]


def validate_path(path: str) -> None:
    if (
        not isinstance(path, str)
        or any(c in path for c in "\0\r\n")
        or any(p in ("", ".", "..") for p in path.split("/"))
    ):
        raise RuntimeError("Invalid Gitea file path")


async def snapshot(
    provider: ForgejoProvider, pr: PRInfo, path: str, sha: str
) -> tuple[str, bytes] | tuple[None, None]:
    url = f"{provider._repo(pr)}/contents/{quote(path, safe='')}?ref={quote(sha, safe='')}"
    response = await provider._request("GET", url, ok=(200, 404))
    if response.status_code == 404:
        return None, None
    row = response.json()
    # The old file may have become a directory containing new tracked paths.
    if isinstance(row, list):
        if not row or not all(
            isinstance(child, dict)
            and isinstance(child.get("path"), str)
            and child["path"].rpartition("/")[0] == path
            and child["path"].rpartition("/")[2]
            for child in row
        ):
            raise RuntimeError("Invalid Gitea directory listing")
        return None, None
    if row["path"] != path:
        raise RuntimeError("Unexpected Gitea content path")
    if row["mode"] == "120000":
        data = row["target"].encode()
    elif row["mode"] in ("100644", "100755") and row["encoding"] == "base64":
        data = base64.b64decode(row["content"], validate=True)
    else:
        raise RuntimeError("Unsupported Gitea tree entry")
    if len(data) != row["size"] or b"\0" in data:
        raise RuntimeError("Missing or binary Gitea content")
    return row["mode"], data


async def prepare_diff(
    provider: ForgejoProvider, pr: PRInfo, before: Revision, diff: str, files: list[FileDiff]
) -> tuple[str, set[str]]:
    # Mira filters deletions by default. Present both halves of a type change
    # as one full replacement so a path receipt cannot cover only the addition.
    counts = Counter(f.path for f in files)
    pairs = {path for path, count in counts.items() if count > 1}
    if not pairs:
        return diff, pairs
    if not diff.startswith("diff --git "):
        raise RuntimeError("Unexpected Gitea patch prefix")
    blocks = re.split(r"(?m)(?=^diff --git )", diff)[1:]
    if len(blocks) != len(files):
        raise RuntimeError("Ambiguous Gitea patch boundaries")
    for path in pairs:
        validate_path(path)
        i = next(j for j, f in enumerate(files) if f.path == path)
        if (
            counts[path] != 2
            or files[i + 1].path != path
            or [f.change_type.value for f in files[i : i + 2]] != ["deleted", "added"]
        ):
            raise RuntimeError("Ambiguous repeated patch path")
        old_mode, old = await snapshot(provider, pr, path, before[2])
        new_mode, new = await snapshot(provider, pr, path, pr.head_sha)
        if (
            old is None
            or new is None
            or not old_mode
            or not new_mode
            or (old_mode == "120000") == (new_mode == "120000")
        ):
            raise RuntimeError("Repeated path is not a regular file / symlink change")
        header = f"diff --git a/{path} b/{path}\n"
        body = ""
        for block, mode, action, sign, data in (
            (blocks[i], old_mode, "deleted", "-", old),
            (blocks[i + 1], new_mode, "new", "+", new),
        ):
            content = data.decode().split("\n")
            lines = "".join(sign + line + "\n" for line in content[:-1])
            if data and not data.endswith(b"\n"):
                lines += sign + content[-1] + "\n\\ No newline at end of file\n"
            parts = re.split(r"(?m)^@@ .*? @@.*?\n", block)
            if not block.startswith(header + f"{action} file mode {mode}\n") or parts[1:] != (
                [lines] if lines else []
            ):
                raise RuntimeError("Type change disagrees with pinned Git contents")
            body += lines
        blocks[i] = (
            header + f"old mode {old_mode}\nnew mode {new_mode}\n"
            f"--- a/{path}\n+++ b/{path}\n"
            f"@@ -1,{files[i].deleted_lines} +1,{files[i + 1].added_lines} @@\n" + body
        )
        blocks[i + 1] = ""
    return "".join(blocks), pairs


async def verify_tail(
    provider: ForgejoProvider, pr: PRInfo, before: Revision, file: FileDiff, block: str
) -> None:
    # Gitea caps /files at the unique path count, even when a type change
    # consumes two slots. Rebuild each displaced patch from pinned contents.
    source = getattr(file, "old_path", None)
    rename = re.findall(r"(?m)^rename (?:from|to) .*?$", block)
    if source:
        validate_path(source)
        if (
            source == file.path
            or rename != [f"rename from {source}", f"rename to {file.path}"]
            or await snapshot(provider, pr, source, pr.head_sha) != (None, None)
            or await snapshot(provider, pr, file.path, before[2]) != (None, None)
        ):
            raise RuntimeError("Invalid displaced rename")
    elif rename:
        raise RuntimeError("Missing displaced rename source")
    with TemporaryDirectory() as directory:
        args, modes = [], []
        for name, sha, path in (
            ("old", before[2], source or file.path),
            ("new", pr.head_sha, file.path),
        ):
            mode, data = await snapshot(provider, pr, path, sha)
            modes.append(mode)
            if data is None:
                args.append("/dev/null")
            else:
                target = Path(directory, name)
                target.write_bytes(data)
                target.chmod(0o700 if mode == "100755" else 0o600)
                args.append(str(target))
        diff = subprocess.run(
            ["git", "diff", "--no-index", "--no-ext-diff", "--text", *args],
            capture_output=True,
            timeout=10,
        )
    old, new = modes
    if source and not (old and new):
        raise RuntimeError("Missing displaced rename side")
    if old is None:
        expected = [f"new file mode {new}"]
    elif new is None:
        expected = [f"deleted file mode {old}"]
    elif old != new and "120000" in modes:
        raise RuntimeError("Unpaired displaced file type change")
    elif old != new:
        expected = [f"old mode {old}", f"new mode {new}"]
    else:
        expected = []
    actual = re.findall(r"(?m)^(?:new file|deleted file|old|new) mode .*?$", block)

    # Optional function labels can depend on the path's diff driver. Only
    # strip the label, preserving ranges, all body lines and EOF markers.
    def hunks(text: str) -> str:
        return re.sub(r"(?m)^(@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@).*?$", r"\1", text)

    rebuilt = diff.stdout.decode()
    start = rebuilt.find("\n@@ ")
    body = "" if start < 0 else rebuilt[start + 1 :]
    if (
        diff.returncode not in ((0, 1) if source else (1,))
        or actual != expected
        or hunks(body) != hunks("".join(h.content for h in file.hunks))
    ):
        raise RuntimeError("Displaced patch disagrees with pinned Git contents")


async def verify_coverage(
    provider: ForgejoProvider,
    pr: PRInfo,
    before: Revision,
    files: list[FileDiff],
    required: set[str],
    result: ReviewResult,
    pairs: Set[str] = frozenset(),
    diff: str = "",
) -> str:
    url = provider._pr(pr)
    paths = {f.path for f in files}
    if (
        not paths
        or len(paths) != len(files)
        or len(paths) != before[-1]
        or not pairs <= required <= paths
    ):
        raise RuntimeError("Empty, repeated, excluded type change or incomplete Gitea diff")
    expected: list[tuple[FileDiff, str | None, int, int]] = []
    for f in files:
        validate_path(f.path)
        if f.path in pairs:
            expected.extend([(f, "deleted", 0, f.deleted_lines), (f, "added", f.added_lines, 0)])
        else:
            expected.append((f, None, f.added_lines, f.deleted_lines))
    # Keep the ordinary (no type change) path order-independent.
    by_name = {row[0].path: row for row in expected}
    seen = 0
    final_deletion = None
    page = 1
    while True:
        batch = (await provider._request("GET", f"{url}/files?limit=50&page={page}")).json()
        if not isinstance(batch, list) or seen + len(batch) > len(expected):
            raise RuntimeError("Invalid Gitea file list")
        if not batch:
            break
        for row in batch:
            validate_path(row["filename"])
            if not pairs and row["filename"] not in by_name:
                raise RuntimeError("Unknown or repeated Gitea file path")
            f, status, added, deleted = expected[seen] if pairs else by_name.pop(row["filename"])
            if (
                row["filename"] != f.path
                or (status and row.get("status") != status)
                or (not f.is_binary and (row["additions"], row["deletions"]) != (added, deleted))
            ):
                raise RuntimeError("Gitea patch disagrees with the file list")
            deletion = f.change_type.value == "deleted" or row.get("status") == "deleted"
            if not status and deletion and (pairs or f.path == files[-1].path):
                final_deletion = f.path
            elif pairs:
                final_deletion = None
            seen += 1
        page += 1
    if seen not in (len(paths), len(expected)):
        raise RuntimeError("Incomplete Gitea file list")
    # The list can end on a deletion while its addition was truncated from
    # the patch. Confirm the last apparent deletion really left the tree.
    if final_deletion:
        head = await snapshot(provider, pr, final_deletion, pr.head_sha)
        if head != (None, None):
            raise RuntimeError("Apparent deletion still exists at the PR head")
    if seen < len(expected):
        blocks = dict(
            zip((f.path for f in files), re.split(r"(?m)(?=^diff --git )", diff)[1:], strict=True)
        )
    for f, status, _, _ in expected[seen:]:
        if not status:  # Both sides of type changes were verified in prepare_diff.
            await verify_tail(provider, pr, before, f, blocks[f.path])
    if await revision(provider, pr) != before:
        raise RuntimeError("Gitea PR base or file count changed during review")
    reviewed = set(result.reviewed_paths)
    if (
        reviewed != required
        or result.reviewed_files != len(reviewed)
        or result.failed_chunks
        or result.failed_paths
        or result.security_failures
        or result.dependency_failures
        or result.skipped_paths
        or (required and (not result.total_chunks or result.skipped_reason))
        or (not required and result.skipped_reason != "All files matched exclusion rules")
    ):
        raise RuntimeError("Incomplete Mira review; split oversized PRs or retry failed chunks")
    return f"<!-- mira-coverage reviewed={len(reviewed)} excluded={len(paths - required)} -->"
