"""Optional Go argument-count verification for a committed local diff."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from unidiff import PatchSet

from mira.core.call_verification import GO_CALL_PASS
from mira.models import ReviewComment, Severity

if TYPE_CHECKING:
    from mira.core.git_snapshot import GitSnapshot

_MAX_PACKAGE_FILES = 128
_MAX_FILES = 320
_MAX_BYTES = 8_000_000
_MODULE = re.compile(r'^module[ \t]+(?:"([^"]+)"|([^\s]+))', re.MULTILINE)


async def check_calls(
    snapshot: GitSnapshot, diff: str, selected_paths: set[str]
) -> list[ReviewComment]:
    changed = {
        file.path: sorted(line.target_line_no for hunk in file for line in hunk if line.is_added)
        for file in PatchSet(diff)
        if file.path in selected_paths
        and file.path.endswith(".go")
        and file.is_modified_file
        and not file.is_rename
    }
    executable = shutil.which("go")
    if not changed or executable is None:
        return []

    tracked = set(snapshot.paths())
    if "go.mod" not in tracked or any(p.endswith("/go.mod") for p in tracked):
        return []
    old_mod, new_mod = await asyncio.gather(
        snapshot.base_source("go.mod"), snapshot.fetch("go.mod")
    )
    base = _MODULE.search(old_mod or "")
    head = _MODULE.search(new_mod or "")
    if base is None or head is None or base.groups() != head.groups():
        return []
    module = base[1] or base[2]
    packages: dict[Path, list[str]] = {Path(p).parent: [] for p in changed}
    for p in sorted(tracked):
        directory = Path(p).parent
        if p.endswith(".go") and "vendor" not in p.split("/") and directory in packages:
            packages[directory].append(p)
    paths = [p for files in packages.values() if len(files) <= _MAX_PACKAGE_FILES for p in files]
    if len(paths) > _MAX_FILES:
        return []
    before, current = {}, {}
    size = 0
    for path in paths:
        old, new = await asyncio.gather(snapshot.base_source(path), snapshot.fetch(path))
        if old is not None:
            before[path] = old
        if new is not None:
            current[path] = new
        size += len(old or "") + len(new or "")
        if size > _MAX_BYTES:
            return []
    payload = json.dumps(
        {
            "Before": before,
            "Head": current,
            "Changed": changed,
            "BaseModule": module,
            "HeadModule": module,
            "GOOS": os.environ.get("GOOS", ""),
            "GOARCH": os.environ.get("GOARCH", ""),
        }
    ).encode()
    with TemporaryDirectory(prefix="mira-go-review-") as temp:
        cache = (
            Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
            / "mira"
            / "go-build"
        )
        proc = await asyncio.create_subprocess_exec(
            executable,
            "run",
            str(Path(__file__).with_name("go_calls.go")),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=temp,
            env={
                "PATH": os.defpath,
                "GOENV": "off",
                "GOTOOLCHAIN": "local",
                "GOPROXY": "off",
                "GOSUMDB": "off",
                "GOWORK": "off",
                "GO111MODULE": "off",
                "CGO_ENABLED": "0",
                "GOCACHE": str(cache),
            },
            start_new_session=os.name == "posix",
        )
        try:
            output, _ = await proc.communicate(payload)
        finally:
            if proc.returncode is None:
                if os.name == "posix":
                    import signal

                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                await proc.wait()
    if proc.returncode:
        return []
    return [
        ReviewComment(
            path=row["Callee"],
            line=row["Anchor"],
            end_line=None,
            severity=Severity.WARNING,
            category="bug",
            title="Go call no longer matches the signature",
            body=f"The Go checker reports {row['Problem']} at `{row['Caller']}:{row['Line']}`.",
            confidence=1.0,
            source_pass=GO_CALL_PASS,
        )
        for row in json.loads(output)[:16]
    ]
