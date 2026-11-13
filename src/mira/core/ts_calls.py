"""Optional TypeScript argument-count verification for a committed local diff."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from unidiff import PatchSet

from mira.core.call_verification import TYPESCRIPT_CALL_PASS
from mira.models import ReviewComment, Severity

if TYPE_CHECKING:
    from mira.core.git_snapshot import GitSnapshot

_MAX_FILES = 400
_MAX_BYTES = 5_000_000


async def check_calls(
    snapshot: GitSnapshot, diff: str, selected_paths: set[str]
) -> list[ReviewComment]:
    changed = {
        file.path: sorted(line.target_line_no for hunk in file for line in hunk if line.is_added)
        for file in PatchSet(diff)
        if file.path in selected_paths
        and file.path.endswith((".ts", ".tsx"))
        and file.is_modified_file
        and not file.is_rename
    }
    compiler = os.environ.get("MIRA_TYPESCRIPT_LIB")
    node = shutil.which("node")
    if not changed or not node or not compiler or not Path(compiler).is_absolute():
        return []

    tracked = set(snapshot.paths())
    paths = sorted(
        p
        for p in snapshot.paths()
        if p.endswith((".ts", ".tsx")) and "node_modules" not in p.split("/")
    )
    if len(paths) > _MAX_FILES:
        return []
    if any(
        any(
            (parent / "tsconfig.json").as_posix() in tracked
            for parent in Path(p).parents
            if parent != Path(".")
        )
        for p in changed
    ):
        return []
    before, head = {}, {}
    size = 0
    for path in paths:
        old, new = await asyncio.gather(snapshot.base_source(path), snapshot.fetch(path))
        if old is not None:
            before[path] = old
        if new is not None:
            head[path] = new
        size += len(old or "") + len(new or "")
        if size > _MAX_BYTES:
            return []
    configs = await asyncio.gather(
        snapshot.base_source("tsconfig.json"), snapshot.fetch("tsconfig.json")
    )
    payload = json.dumps(
        {"before": before, "head": head, "changed": changed, "configs": configs}
    ).encode()
    proc = await asyncio.create_subprocess_exec(
        node,
        str(Path(__file__).with_name("typescript_calls.cjs")),
        compiler,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={"PATH": os.defpath},
    )
    try:
        output, _ = await proc.communicate(payload)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode:
        return []
    return [
        ReviewComment(
            path=row["callee"],
            line=row["anchor"],
            end_line=None,
            severity=Severity.WARNING,
            category="bug",
            title="TypeScript call no longer matches the signature",
            body=f"The committed call at `{row['caller']}:{row['line']}` fails argument checking: "
            f"{row['problem']}",
            confidence=1.0,
            source_pass=TYPESCRIPT_CALL_PASS,
        )
        for row in json.loads(output)[:16]
    ]
