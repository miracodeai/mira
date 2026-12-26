"""Opt-in Claude-Mem (:37777) review context provider and pinned MCP helper.

Disabled by default (`ClaudeMemConfig.enabled = False`, `allow_save = False`).
Uses Python stdlib `urllib.request` with `_NoRedirectHandler` and
`ProxyHandler({})` so no extra runtime dependencies are required.
"""

from __future__ import annotations

import asyncio
import hashlib
import http.client
import ipaddress
import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_CLAUDE_MEM_WORKER_URL = "http://127.0.0.1:37777"
CLAUDE_MEM_USER_AGENT = "claude-mem-mira/0.1.0"
MAX_RESPONSE_BYTES = 1_048_576  # 1 MiB

LOCAL_MCP_COMMAND = "npx"
LOCAL_MCP_ARGS = ("-y", "claude-mem@17.18.1", "mcp")
HOSTED_MCP_URL = "https://cmem.ai/api/mcp"
HOSTED_MCP_OAUTH_REGISTER_URL = "https://cmem.ai/oauth/register"

_MAX_PRIVATE_SCRUB_PASSES = 32

_PEM_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"(?:[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----|[\s\S]*)",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(
    r"(?<![A-Za-z0-9])Bearer\s+[A-Za-z0-9._~+/=-]+",
    re.IGNORECASE,
)
_API_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:"
    r"github_pat_[A-Za-z0-9_]{10,}"
    r"|gh[pousr]_[A-Za-z0-9_]{6,}"
    r"|sk-[A-Za-z0-9_-]{6,}"
    r"|AIza[A-Za-z0-9_-]{10,}"
    r"|AKIA[A-Z0-9]{8,}"
    r"|xox[bpas]-[A-Za-z0-9-]{6,}"
    r")"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)

_USER_PROMPT_HEADING_RE = re.compile(
    r"(?im)^[^\S\r\n]*#*\s*User\s+Prompt\s*#\d+.*$",
)
_USER_PROMPT_INLINE_RE = re.compile(r"(?i)\bUser\s+Prompt\s*#\d+")
_OBS_HASH_ID_RE = re.compile(r"(?<![A-Za-z0-9])#(\d+)(?![A-Za-z0-9])")


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _validate_control_free(value: str, *, field_name: str) -> str:
    if _has_control_chars(value):
        raise ValueError(f"{field_name} must not contain control characters")
    return value


def _is_loopback_host(hostname: str) -> bool:
    normalized = hostname.strip().lower().rstrip(".")
    if normalized == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(normalized)
    except ValueError:
        return False
    if addr.is_loopback:
        return True
    return (
        isinstance(addr, ipaddress.IPv6Address)
        and addr.ipv4_mapped is not None
        and addr.ipv4_mapped.is_loopback
    )


def validate_worker_url(url: str, *, allow_remote: bool = False) -> str:
    """Validate and normalize the Claude-Mem worker URL.

    Restricts to loopback hosts by default. Non-loopback URLs require both
    ``allow_remote=True`` and ``https://``. Embedded credentials and control
    characters are always rejected.
    """
    cleaned = _validate_control_free(url.strip(), field_name="worker_url")
    if not cleaned:
        raise ValueError("worker_url must not be empty")
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"worker_url scheme must be http or https, got {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("worker_url must not contain embedded credentials")
    if not parsed.hostname:
        raise ValueError("worker_url must include a hostname")
    if parsed.query or parsed.fragment:
        raise ValueError("worker_url must not include query parameters or fragments")

    if not _is_loopback_host(parsed.hostname):
        if not allow_remote:
            raise ValueError(
                f"worker_url host {parsed.hostname!r} is not loopback "
                "(set allow_remote=True with https:// for remote workers)"
            )
        if scheme != "https":
            raise ValueError("non-loopback worker_url requires https:// when allow_remote=True")

    normalized_path = parsed.path.rstrip("/")
    return f"{scheme}://{parsed.netloc}{normalized_path}"


def resolve_project_id(
    project: str | None = None,
    *,
    workspace_dir: str | Path | None = None,
    locked_project: str | None = None,
) -> str:
    """Resolve and validate a fail-closed project identifier.

    Raises ``ValueError`` if empty, containing control chars, or conflicting
    with ``locked_project``.
    """
    locked_clean: str | None = None
    if locked_project is not None:
        _validate_control_free(locked_project, field_name="locked_project")
        locked_clean = locked_project.strip()
        if not locked_clean:
            raise ValueError("locked_project must not be empty or whitespace-only")

    if project is not None:
        _validate_control_free(project, field_name="project")
        stripped = project.strip()
        if not stripped:
            raise ValueError("project must not be empty or whitespace-only")
        if locked_clean is not None and stripped != locked_clean:
            raise ValueError(
                f"project {stripped!r} conflicts with locked CLAUDE_MEM_PROJECT {locked_clean!r}"
            )
        return stripped

    if locked_clean is not None:
        return locked_clean

    if workspace_dir is not None:
        resolved = Path(workspace_dir).resolve()
        digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:8]
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", resolved.name).strip("-") or "workspace"
        return f"{safe_name}-{digest}"

    raise ValueError("project is required (provide a non-empty project or workspace_dir)")


def _scan_tag_header(text: str, start: int) -> tuple[int, int]:
    """Scan tag attributes in linear time while respecting single/double quotes.

    Returns ``(closed_gt_index, unexpected_lt_index)``.
    """
    n = len(text)
    j = start
    quote: str | None = None
    while j < n:
        ch = text[j]
        if quote is not None:
            if ch == quote:
                quote = None
        else:
            if ch in ("'", '"'):
                quote = ch
            elif ch == ">":
                return j, -1
            elif ch == "<":
                return -1, j
        j += 1
    return -1, -1


def _scrub_private_pass(text: str) -> tuple[str, bool]:
    out: list[str] = []
    open_stack: list[int] = []
    changed = False
    pos = 0
    n = len(text)

    while pos < n:
        lt = text.find("<", pos)
        if lt == -1:
            if not open_stack:
                out.append(text[pos:])
            break
        if lt > pos and not open_stack:
            out.append(text[pos:lt])

        if text[lt : lt + 8].lower() == "<private" and (
            lt + 8 == n or text[lt + 8].isspace() or text[lt + 8] in (">", "/")
        ):
            changed = True
            closed_gt, hit_lt = _scan_tag_header(text, lt + 8)
            if closed_gt != -1:
                if closed_gt > lt + 8 and text[closed_gt - 1] == "/":
                    pos = closed_gt + 1
                else:
                    open_stack.append(len(out))
                    pos = closed_gt + 1
            elif hit_lt != -1:
                open_stack.append(len(out))
                pos = hit_lt
            else:
                open_stack.append(len(out))
                pos = n
        elif text[lt : lt + 9].lower() == "</private" and (
            lt + 9 == n or text[lt + 9].isspace() or text[lt + 9] == ">"
        ):
            changed = True
            closed_gt, hit_lt = _scan_tag_header(text, lt + 9)
            if closed_gt != -1:
                if open_stack:
                    open_stack.pop()
                pos = closed_gt + 1
            elif hit_lt != -1:
                pos = hit_lt
            else:
                pos = n
        else:
            if not open_stack:
                out.append("<")
            pos = lt + 1

    if open_stack:
        del out[open_stack[0] :]
        changed = True

    return "".join(out), changed


def redact_private_tags(text: str, *, max_passes: int = _MAX_PRIVATE_SCRUB_PASSES) -> str:
    """Strip ``<private>...</private>`` tags in linear time.

    Case-insensitive, quote-aware across tag attributes, handles nested tags,
    normalizes stray ``</private>`` closers, strips unclosed ``<private...``
    to EOF, and fails closed (returns ``""``) if pass exhaustion occurs.
    """
    if not text:
        return ""
    current = text
    for _ in range(max_passes):
        updated, changed = _scrub_private_pass(current)
        if not changed:
            return updated
        current = updated
    return ""


def redact_secrets(text: str) -> str:
    """Scrub ``<private>`` tags, PEM private keys, Bearer tokens, and API keys."""
    scrubbed = redact_private_tags(text)
    scrubbed = _PEM_KEY_RE.sub("[REDACTED_PRIVATE_KEY]", scrubbed)
    scrubbed = _BEARER_RE.sub("Bearer [REDACTED]", scrubbed)
    return _API_KEY_RE.sub("[REDACTED]", scrubbed)


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {
            (redact_secrets(k) if isinstance(k, str) else k): _redact_value(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_value(item) for item in value]
    return value


def redact_memory_payload(
    text: str,
    *,
    title: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[str, str | None, dict[str, Any] | None]:
    """Redact ``<private>`` tags and secrets across ``text``, ``title``, and ``metadata``."""
    redacted_text = redact_secrets(text)
    redacted_title = redact_secrets(title) if title is not None else None
    redacted_metadata = _redact_value(metadata) if metadata is not None else None
    return redacted_text, redacted_title, redacted_metadata


def _filter_rows_by_project(items: Any, expected_project: str) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        return []
    filtered: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        item_project = item.get("project")
        if isinstance(item_project, str) and item_project.strip() == expected_project:
            filtered.append(item)
    return filtered


def _extract_ids_from_text(text: str) -> list[int]:
    cleaned = _USER_PROMPT_HEADING_RE.sub("", text)
    cleaned = _USER_PROMPT_INLINE_RE.sub("", cleaned)
    return [int(match) for match in _OBS_HASH_ID_RE.findall(cleaned)]


def _collect_structured_ids(items: Any, *, project: str | None = None) -> list[int]:
    if not isinstance(items, list):
        return []
    ids: list[int] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if project is not None:
            item_project = item.get("project")
            if not isinstance(item_project, str) or item_project.strip() != project:
                continue
        item_type = str(item.get("type", "")).lower()
        if item_type in ("user_prompt", "prompt"):
            continue
        raw_id = item.get("id")
        if isinstance(raw_id, int) and not isinstance(raw_id, bool):
            ids.append(raw_id)
        elif isinstance(raw_id, str) and raw_id.isdigit():
            ids.append(int(raw_id))
    return ids


def extract_timeline_observation_ids(
    payload: Any,
    *,
    project: str | None = None,
) -> list[int]:
    """Extract observation IDs from ``/api/timeline`` responses safely.

    Returns an empty list on ``isError: true``, ignores ``User Prompt #<n>``
    headings, and excludes cross-project structured items when ``project`` is
    provided.
    """
    if isinstance(payload, dict) and payload.get("isError") is True:
        return []

    seen: set[int] = set()
    ordered: list[int] = []

    def _add(obs_id: int) -> None:
        if obs_id not in seen:
            seen.add(obs_id)
            ordered.append(obs_id)

    if isinstance(payload, list):
        for obs_id in _collect_structured_ids(payload, project=project):
            _add(obs_id)
        return ordered

    if not isinstance(payload, dict):
        return ordered

    for key in ("observations", "items", "results", "timeline"):
        for obs_id in _collect_structured_ids(payload.get(key), project=project):
            _add(obs_id)

    content = payload.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                for obs_id in _extract_ids_from_text(block["text"]):
                    _add(obs_id)
            elif isinstance(block, str):
                for obs_id in _extract_ids_from_text(block):
                    _add(obs_id)
    elif isinstance(content, str):
        for obs_id in _extract_ids_from_text(content):
            _add(obs_id)

    if isinstance(payload.get("text"), str):
        for obs_id in _extract_ids_from_text(payload["text"]):
            _add(obs_id)

    return ordered


def get_claude_mem_mcp_servers(*, enabled: bool = False) -> dict[str, dict[str, Any]]:
    """Return pinned disabled-by-default Claude-Mem MCP server presets."""
    return {
        "claude-mem-local": {
            "transport": "stdio",
            "command": LOCAL_MCP_COMMAND,
            "args": list(LOCAL_MCP_ARGS),
            "enabled": enabled,
            "requires_api_key": False,
        },
        "claude-mem": {
            "transport": "streamable-http",
            "url": HOSTED_MCP_URL,
            "oauth_register_url": HOSTED_MCP_OAUTH_REGISTER_URL,
            "auth": {"kind": "oauth2_pkce_dcr"},
            "enabled": enabled,
        },
    }


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"Redirects are disabled (HTTP {code})",
            headers,
            fp,
        )


class ClaudeMemClient:
    """Stdlib HTTP client for the local Claude-Mem ``:37777`` worker."""

    def __init__(
        self,
        *,
        worker_url: str = DEFAULT_CLAUDE_MEM_WORKER_URL,
        project: str | None = None,
        workspace_dir: str | Path | None = None,
        token: str | None = None,
        allow_remote: bool = False,
        allow_save: bool = False,
        timeout_seconds: float = 5.0,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> None:
        self.worker_url = validate_worker_url(worker_url, allow_remote=allow_remote)
        self.allow_remote = allow_remote
        self.allow_save = allow_save
        self.timeout_seconds = timeout_seconds
        self.max_response_bytes = max_response_bytes

        env_locked = os.environ.get("CLAUDE_MEM_PROJECT")
        self._locked_project: str | None = None
        if env_locked is not None:
            self._locked_project = resolve_project_id(env_locked)
        elif project is not None:
            self._locked_project = resolve_project_id(project)

        self.project: str | None = None
        if self._locked_project is not None or project is not None or workspace_dir is not None:
            self.project = resolve_project_id(
                project,
                workspace_dir=workspace_dir,
                locked_project=self._locked_project,
            )

        if token is not None:
            _validate_control_free(token, field_name="token")
            cleaned_token = token.strip()
            self.token: str | None = cleaned_token or None
        else:
            self.token = None

        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler(),
        )

    def _resolve_project(self, project: str | None = None) -> str:
        if project is not None:
            return resolve_project_id(project, locked_project=self._locked_project)
        if self.project is not None:
            return self.project
        raise ValueError("project is required (configure project/workspace_dir or pass project)")

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        send_auth: bool = True,
    ) -> dict[str, Any]:
        url = f"{self.worker_url}{path}"
        if params:
            filtered_params = {k: v for k, v in params.items() if v is not None}
            if filtered_params:
                url = f"{url}?{urllib.parse.urlencode(filtered_params)}"

        headers: dict[str, str] = {
            "User-Agent": CLAUDE_MEM_USER_AGENT,
            "Accept": "application/json",
        }
        if send_auth and self.token:
            headers["X-Claude-Mem-Token"] = self.token
            headers["Authorization"] = f"Bearer {self.token}"

        data_bytes: bytes | None = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data_bytes = json.dumps(body).encode("utf-8")

        req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)

        try:
            with self._opener.open(req, timeout=self.timeout_seconds) as resp:
                raw_cl = resp.headers.get("Content-Length") if resp.headers else None
                expected_length: int | None = None
                if raw_cl is not None:
                    try:
                        expected_length = int(str(raw_cl).strip())
                    except ValueError:
                        return {
                            "ok": False,
                            "offline": True,
                            "error": f"Invalid Content-Length header: {raw_cl!r}",
                        }
                    if expected_length < 0:
                        return {
                            "ok": False,
                            "offline": True,
                            "error": "Negative Content-Length header",
                        }
                    if expected_length > self.max_response_bytes:
                        return {
                            "ok": False,
                            "offline": True,
                            "error": f"Declared Content-Length exceeds {self.max_response_bytes} bytes",
                        }

                raw = resp.read(self.max_response_bytes + 1)
                if len(raw) > self.max_response_bytes:
                    return {
                        "ok": False,
                        "offline": True,
                        "error": f"Response body exceeded {self.max_response_bytes} bytes",
                    }
                if expected_length is not None and len(raw) < expected_length:
                    return {
                        "ok": False,
                        "offline": True,
                        "error": f"Incomplete response: expected {expected_length} bytes, got {len(raw)}",
                    }

                text = raw.decode("utf-8")
                parsed = json.loads(text) if text.strip() else {}
                return {"ok": True, "offline": False, "payload": parsed}
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            http.client.IncompleteRead,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            RecursionError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            ValueError,
        ) as exc:
            return {"ok": False, "offline": True, "error": str(exc)}

    def health(self) -> dict[str, Any]:
        """Check ``GET /api/health`` without sending auth headers."""
        res = self._request_json("GET", "/api/health", send_auth=False)
        if not res["ok"]:
            return res
        payload = res["payload"]
        return {
            "ok": True,
            "offline": False,
            "status": payload if isinstance(payload, dict) else {"raw": payload},
        }

    def search(
        self,
        query: str,
        *,
        project: str | None = None,
        obs_type: str | None = None,
        result_type: str | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Query ``GET /api/search?format=json`` with fail-closed project isolation."""
        proj = self._resolve_project(project)
        _validate_control_free(query, field_name="query")
        if obs_type is not None:
            _validate_control_free(obs_type, field_name="obs_type")
        if result_type is not None:
            _validate_control_free(result_type, field_name="result_type")

        params: dict[str, Any] = {
            "format": "json",
            "project": proj,
            "query": query,
            "limit": limit,
            "offset": offset,
        }
        if obs_type:
            params["obs_type"] = obs_type
        if result_type:
            params["type"] = result_type

        res = self._request_json("GET", "/api/search", params=params)
        if not res["ok"]:
            return res

        payload = res["payload"]
        if isinstance(payload, dict) and payload.get("isError") is True:
            return {
                "ok": False,
                "offline": False,
                "observations": [],
                "sessions": [],
                "prompts": [],
                "totalResults": 0,
                "error": "Worker returned isError=true",
            }

        observations: list[dict[str, Any]] = []
        sessions: list[dict[str, Any]] = []
        prompts: list[dict[str, Any]] = []
        context_text = ""
        context_ids: list[int] = []
        raw_count: int | None = None

        if isinstance(payload, list):
            observations = _filter_rows_by_project(payload, proj)
        elif isinstance(payload, dict):
            observations = _filter_rows_by_project(payload.get("observations"), proj)
            sessions = _filter_rows_by_project(payload.get("sessions"), proj)
            prompts = _filter_rows_by_project(payload.get("prompts"), proj)
            if not observations and isinstance(payload.get("results"), list):
                observations = _filter_rows_by_project(payload.get("results"), proj)
            payload_proj = payload.get("project")
            project_ok = payload_proj is None or (
                isinstance(payload_proj, str) and payload_proj.strip() == proj
            )
            if project_ok and isinstance(payload.get("context"), str):
                context_text = payload["context"]
                context_ids = _extract_ids_from_text(context_text)
            count_val = payload.get("count")
            if isinstance(count_val, int) and not isinstance(count_val, bool) and count_val >= 0:
                raw_count = count_val

        total_results = len(observations) + len(sessions) + len(prompts)
        if total_results == 0 and context_text.strip():
            if raw_count is not None:
                total_results = raw_count
            else:
                total_results = len(context_ids) if context_ids else 1

        return {
            "ok": True,
            "offline": False,
            "project": proj,
            "observations": observations,
            "sessions": sessions,
            "prompts": prompts,
            "context": context_text,
            "observation_ids": context_ids,
            "totalResults": total_results,
        }

    def semantic_search(
        self,
        query: str,
        *,
        project: str | None = None,
        limit: int = 10,
        obs_type: str | None = None,
    ) -> dict[str, Any]:
        """Query ``POST /api/context/semantic`` when query length >= 3.

        Short-circuits blank queries without network calls and falls back to
        ``GET /api/search?format=json`` for 1-2 character queries while
        propagating transport/HTTP errors as ``ok: False, offline: True``.
        """
        proj = self._resolve_project(project)
        _validate_control_free(query, field_name="query")
        stripped = query.strip()
        if not stripped:
            return {
                "ok": True,
                "offline": False,
                "project": proj,
                "observations": [],
                "sessions": [],
                "prompts": [],
                "totalResults": 0,
            }

        if len(stripped) < 3:
            return self.search(
                stripped,
                project=proj,
                obs_type=obs_type,
                limit=limit,
            )

        body: dict[str, Any] = {
            "q": stripped,
            "project": proj,
            "limit": limit,
        }
        if obs_type:
            _validate_control_free(obs_type, field_name="obs_type")
            body["obs_type"] = obs_type

        res = self._request_json("POST", "/api/context/semantic", body=body)
        if not res["ok"]:
            return res

        payload = res["payload"]
        if isinstance(payload, dict) and payload.get("isError") is True:
            return {
                "ok": False,
                "offline": False,
                "observations": [],
                "sessions": [],
                "prompts": [],
                "totalResults": 0,
                "error": "Worker returned isError=true",
            }

        observations: list[dict[str, Any]] = []
        sessions: list[dict[str, Any]] = []
        prompts: list[dict[str, Any]] = []
        context_text = ""
        context_ids: list[int] = []
        raw_count: int | None = None

        if isinstance(payload, list):
            observations = _filter_rows_by_project(payload, proj)
        elif isinstance(payload, dict):
            observations = _filter_rows_by_project(payload.get("observations"), proj)
            sessions = _filter_rows_by_project(payload.get("sessions"), proj)
            prompts = _filter_rows_by_project(payload.get("prompts"), proj)
            if not observations and isinstance(payload.get("results"), list):
                observations = _filter_rows_by_project(payload.get("results"), proj)
            payload_proj = payload.get("project")
            project_ok = payload_proj is None or (
                isinstance(payload_proj, str) and payload_proj.strip() == proj
            )
            if project_ok and isinstance(payload.get("context"), str):
                context_text = payload["context"]
                context_ids = _extract_ids_from_text(context_text)
            count_val = payload.get("count")
            if isinstance(count_val, int) and not isinstance(count_val, bool) and count_val >= 0:
                raw_count = count_val

        total_results = len(observations) + len(sessions) + len(prompts)
        if total_results == 0 and context_text.strip():
            if raw_count is not None:
                total_results = raw_count
            else:
                total_results = len(context_ids) if context_ids else 1

        return {
            "ok": True,
            "offline": False,
            "project": proj,
            "observations": observations,
            "sessions": sessions,
            "prompts": prompts,
            "context": context_text,
            "observation_ids": context_ids,
            "totalResults": total_results,
        }

    def timeline(
        self,
        *,
        project: str | None = None,
        anchor: int | str | None = None,
        query: str | None = None,
        depth_before: int = 3,
        depth_after: int = 3,
    ) -> dict[str, Any]:
        """Query ``GET /api/timeline`` enforcing ``anchor`` XOR ``query``."""
        proj = self._resolve_project(project)
        anchor_str = str(anchor).strip() if anchor is not None else ""
        query_str = query.strip() if query is not None else ""
        if bool(anchor_str) == bool(query_str):
            raise ValueError("timeline requires exactly one of anchor or query (XOR)")

        params: dict[str, Any] = {
            "project": proj,
            "depth_before": depth_before,
            "depth_after": depth_after,
        }
        if anchor_str:
            _validate_control_free(anchor_str, field_name="anchor")
            params["anchor"] = anchor_str
        else:
            _validate_control_free(query_str, field_name="query")
            params["query"] = query_str

        res = self._request_json("GET", "/api/timeline", params=params)
        if not res["ok"]:
            return res

        payload = res["payload"]
        if isinstance(payload, dict) and payload.get("isError") is True:
            return {
                "ok": False,
                "offline": False,
                "project": proj,
                "observation_ids": [],
                "items": [],
                "error": "Worker returned isError=true",
            }

        observation_ids = extract_timeline_observation_ids(payload, project=proj)
        items: list[dict[str, Any]] = []
        if isinstance(payload, list):
            items = _filter_rows_by_project(payload, proj)
        elif isinstance(payload, dict):
            for key in ("observations", "items", "results", "timeline"):
                if isinstance(payload.get(key), list):
                    items = _filter_rows_by_project(payload.get(key), proj)
                    break

        return {
            "ok": True,
            "offline": False,
            "project": proj,
            "observation_ids": observation_ids,
            "items": items,
        }

    def get_observations(
        self,
        ids: Sequence[int | str],
        *,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Fetch full observations via ``POST /api/observations/batch`` with ``countAccess: false``."""
        proj = self._resolve_project(project)
        clean_ids = [obs_id for obs_id in ids if str(obs_id).strip()]
        if not clean_ids:
            return {"ok": True, "offline": False, "project": proj, "observations": []}

        res = self._request_json(
            "POST",
            "/api/observations/batch",
            body={
                "ids": clean_ids,
                "project": proj,
                "countAccess": False,
            },
        )
        if not res["ok"]:
            return res

        payload = res["payload"]
        if isinstance(payload, dict) and payload.get("isError") is True:
            return {
                "ok": False,
                "offline": False,
                "project": proj,
                "observations": [],
                "error": "Worker returned isError=true",
            }

        raw_obs = payload.get("observations") if isinstance(payload, dict) else payload
        observations = _filter_rows_by_project(raw_obs, proj)
        return {
            "ok": True,
            "offline": False,
            "project": proj,
            "observations": observations,
        }

    def save_memory(
        self,
        text: str,
        *,
        project: str | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a redacted observation via ``POST /api/memory/save`` (opt-in only)."""
        if not self.allow_save:
            return {
                "ok": False,
                "offline": False,
                "refused": True,
                "error": "Memory saving is disabled by default (allow_save=False)",
            }

        proj = self._resolve_project(project)
        redacted_text, redacted_title, redacted_metadata = redact_memory_payload(
            text,
            title=title,
            metadata=metadata,
        )
        if not redacted_text.strip():
            return {
                "ok": False,
                "offline": False,
                "refused": True,
                "error": "Post-redaction memory text is empty",
            }

        body: dict[str, Any] = {
            "text": redacted_text,
            "project": proj,
        }
        if redacted_title is not None and redacted_title.strip():
            body["title"] = redacted_title
        if redacted_metadata is not None:
            body["metadata"] = redacted_metadata

        res = self._request_json("POST", "/api/memory/save", body=body)
        if not res["ok"]:
            return res

        payload = res["payload"]
        if isinstance(payload, dict) and (
            payload.get("success") is False
            or payload.get("saved") is False
            or payload.get("ok") is False
            or payload.get("isError") is True
        ):
            return {
                "ok": False,
                "offline": False,
                "refused": True,
                "project": proj,
                "payload": payload,
                "error": str(payload.get("error", "Worker refused save")),
            }

        return {
            "ok": True,
            "offline": False,
            "refused": False,
            "project": proj,
            "payload": payload,
        }

    def recall_review_context(
        self,
        changed_paths: Sequence[str],
        *,
        project: str | None = None,
        max_results: int = 5,
    ) -> str:
        """Run 3-step progressive disclosure recall for PR review context."""
        if not changed_paths or max_results <= 0:
            return ""
        proj = self._resolve_project(project)

        query_terms = [Path(p).stem for p in changed_paths if Path(p).stem][:5]
        query = " ".join(term for term in query_terms if term).strip()
        if not query:
            return ""

        search_res = self.semantic_search(query, project=proj, limit=max_results)
        if not search_res.get("ok"):
            return ""

        candidate_ids: list[int | str] = []
        seen_ids: set[str] = set()
        for row in search_res.get("observations", []):
            obs_id = row.get("id")
            if obs_id is not None and str(obs_id) not in seen_ids:
                seen_ids.add(str(obs_id))
                candidate_ids.append(obs_id)
        for obs_id in search_res.get("observation_ids", []):
            if str(obs_id) not in seen_ids:
                seen_ids.add(str(obs_id))
                candidate_ids.append(obs_id)

        if candidate_ids:
            tl = self.timeline(project=proj, anchor=candidate_ids[0])
            if tl.get("ok"):
                for obs_id in tl.get("observation_ids", []):
                    if str(obs_id) not in seen_ids:
                        seen_ids.add(str(obs_id))
                        candidate_ids.append(obs_id)

        observations: list[dict[str, Any]] = []
        if candidate_ids:
            batch = self.get_observations(candidate_ids[:max_results], project=proj)
            if batch.get("ok"):
                observations = batch.get("observations", [])

        if not observations:
            context_text = str(search_res.get("context") or "").strip()
            if context_text and search_res.get("totalResults", 0) > 0:
                return f"### Prior Session Memory (Claude-Mem)\n{context_text}\n"
            return ""

        lines = ["### Prior Session Memory (Claude-Mem)"]
        for obs in observations[:max_results]:
            obs_id = obs.get("id", "")
            title = str(obs.get("title") or obs.get("type") or "Observation").strip()
            body = str(obs.get("narrative") or obs.get("text") or obs.get("subtitle") or "").strip()
            body = " ".join(body.split())
            if len(body) > 280:
                body = body[:277] + "..."
            prefix = f"- **#{obs_id}** " if obs_id != "" else "- "
            lines.append(f"{prefix}{title}: {body}" if body else f"{prefix}{title}")
        lines.append("")
        return "\n".join(lines)


async def fetch_claude_mem_context(
    changed_paths: Sequence[str],
    config: Any | None,
    *,
    project: str | None = None,
) -> str:
    """Async helper for ``build_code_context``; returns ``""`` when disabled or offline."""
    if config is None or not getattr(config, "enabled", False):
        return ""

    effective_project = getattr(config, "project", None) or project
    if not effective_project and not getattr(config, "workspace_dir", None):
        return ""

    try:
        client = ClaudeMemClient(
            worker_url=getattr(config, "worker_url", DEFAULT_CLAUDE_MEM_WORKER_URL),
            project=getattr(config, "project", None) or effective_project,
            workspace_dir=getattr(config, "workspace_dir", None),
            token=getattr(config, "token", None),
            allow_remote=bool(getattr(config, "allow_remote", False)),
            allow_save=bool(getattr(config, "allow_save", False)),
            timeout_seconds=float(getattr(config, "timeout_seconds", 5.0)),
            max_response_bytes=int(getattr(config, "max_response_bytes", MAX_RESPONSE_BYTES)),
        )
        max_results = int(getattr(config, "max_results", 5))
        return await asyncio.to_thread(
            client.recall_review_context,
            changed_paths,
            project=effective_project,
            max_results=max_results,
        )
    except Exception as exc:
        logger.debug("Claude-Mem review context lookup skipped: %s", exc)
        return ""
