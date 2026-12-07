"""Parse and validate LLM JSON output."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable

from pydantic import BaseModel, Field, ValidationError

from mira.exceptions import LLMError, ResponseParseError
from mira.llm.utils import strip_code_fences, strip_think_blocks
from mira.models import (
    FileChangeType,
    FileDiff,
    ReviewComment,
    Severity,
    WalkthroughConfidenceScore,
    WalkthroughEffort,
    WalkthroughFileEntry,
    WalkthroughResult,
)

logger = logging.getLogger(__name__)


class LLMComment(BaseModel):
    path: str
    line: int
    end_line: int | None = None
    severity: str = "suggestion"
    category: str = "other"
    title: str = ""
    body: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    suggestion: str | None = None
    agent_prompt: str | None = None
    existing_code: str = ""


class LLMKeyIssue(BaseModel):
    issue: str = ""
    path: str = ""
    line: int = 0


class LLMMetadata(BaseModel):
    reviewed_files: int = 0
    skipped_reason: str | None = None


class LLMReviewResponse(BaseModel):
    comments: list[LLMComment] = Field(default_factory=list)
    key_issues: list[LLMKeyIssue] = Field(default_factory=list)
    summary: str = ""
    metadata: LLMMetadata = Field(default_factory=LLMMetadata)


# Anthropic-style tool-call XML delimiters some models leak into the JSON
# arguments string (seen on Haiku via OpenRouter), e.g. a valid object
# followed by ``</parameter></invoke>``. We cut the response at the first such
# tag, then re-balance braces.
_TOOL_XML_TAGS = ("</parameter>", "</invoke>", "</function_calls>", "<parameter", "<invoke")


def _balance_json(text: str) -> str:
    """Close any unclosed strings/brackets so a truncated object parses."""
    stack: list[str] = []
    in_string = False
    escape = False
    for ch in text:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(ch)
        elif (ch == "}" and stack and stack[-1] == "{") or (
            ch == "]" and stack and stack[-1] == "["
        ):
            stack.pop()
    out = text.rstrip().rstrip(",").rstrip()
    if in_string:
        out += '"'
    closers = {"{": "}", "[": "]"}
    return out + "".join(closers[c] for c in reversed(stack))


def _repair_json(text: str) -> str:
    """Best-effort repair: drop leaked tool-call XML, then re-balance brackets."""
    cut = min((i for i in (text.find(t) for t in _TOOL_XML_TAGS) if i != -1), default=-1)
    if cut != -1:
        text = text[:cut]
    return _balance_json(text)


def loads_lenient(text: str) -> object | None:
    """Parse JSON, repairing leaked tool-call XML / missing braces. None on failure.

    As a last resort the first complete JSON value in the text is taken: some
    hosts hand back tool arguments with reasoning or tool-call markup leaked
    *after* a well-formed object (``{...}</think> <｜DSML｜ calls>…``), which
    is a complete answer with junk behind it, not a broken one.
    """
    for candidate in (text, _repair_json(text)):
        try:
            return json.loads(candidate, strict=False)
        except (json.JSONDecodeError, TypeError):
            continue
    return _first_json_value(text)


def _first_json_value(text: str, max_starts: int = 20) -> object | None:
    """The first complete JSON object or array in ``text``, ignoring what follows."""
    if not isinstance(text, str):
        return None
    decoder = json.JSONDecoder(strict=False)
    starts = 0
    for i, ch in enumerate(text):
        if ch not in "{[":
            continue
        starts += 1
        if starts > max_starts:
            break
        try:
            value, _ = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        return value
    return None


def validate_tool_arguments(raw: str, *, provider: str, model: str) -> str:
    """Validate that a tool-call ``arguments`` payload parses as a JSON object.

    Some chat backends (observed: z.ai glm intermittently, roughly 1-in-6
    forced-tool-call responses) emit corrupted ``arguments`` — a mid-string
    quote/brace permutation that no JSON repair pass can fix. The HTTP call
    still succeeds, so without this check the corruption is invisible to the
    tiered failover layer and surfaces later as a ``ResponseParseError`` that
    can only re-roll the same model.

    Returns ``raw`` unchanged when it parses as a JSON object (the parse runs
    on a cleaned copy so ``<think>``/fence stripping can't mangle the returned
    bytes); otherwise raises ``LLMError("malformed_tool_arguments")`` — a
    request-scoped failure, so ``TieredProvider`` fails over to the next tier
    without a cooldown, and tenacity re-rolls the same tier first (the
    corruption is stochastic).
    """
    cleaned = strip_code_fences(strip_think_blocks(raw))
    data = loads_lenient(cleaned)
    if not isinstance(data, dict):
        excerpt = cleaned[:200].replace("\n", "\\n")
        raise LLMError(
            "malformed_tool_arguments",
            provider=provider,
            model=model,
            excerpt=excerpt,
        )
    return raw


def parse_llm_response(
    raw_text: str,
    *,
    salvage: bool = False,
    infer_path: Callable[[dict], str | None] | None = None,
    all_or_nothing: bool = False,
) -> LLMReviewResponse:
    """Parse raw LLM text output into a validated LLMReviewResponse.

    With ``salvage=True`` (last resort, after a fallback review also failed),
    comments that fail validation (e.g. a weaker model omitting ``path``) are
    dropped one by one instead of failing the whole chunk. If comments were
    present and none validate, it still raises ``ResponseParseError``.
    ``infer_path`` fills a comment's missing ``path`` (e.g. the chunk's only
    file) before it is validated, so such a comment is kept, not dropped.
    With ``all_or_nothing`` the salvage only succeeds when every comment
    survives (used before spending another LLM call on the chunk).
    """
    cleaned = strip_think_blocks(raw_text)
    cleaned = strip_code_fences(cleaned)

    # strict=False tolerates raw newlines from models that double-encode the
    # comments array as a pretty-printed JSON string; the repair pass salvages
    # responses with leaked tool-call XML or a missing closing brace.
    data = loads_lenient(cleaned)
    if data is None:
        raise ResponseParseError("LLM response is not valid JSON (even after repair)")

    if not isinstance(data, dict):
        raise ResponseParseError(f"Expected JSON object, got {type(data).__name__}")

    data = _unstring_nested_json(data)

    try:
        return LLMReviewResponse.model_validate(data)
    except Exception as e:
        if salvage:
            salvaged = _salvage_review_response(data, infer_path, all_or_nothing)
            if salvaged is not None:
                return salvaged
        raise ResponseParseError(f"LLM response validation failed: {e}") from e


def _salvage_review_response(
    data: dict,
    infer_path: Callable[[dict], str | None] | None = None,
    all_or_nothing: bool = False,
) -> LLMReviewResponse | None:
    """Keep the comments that validate; return None if nothing usable remains."""
    raw_comments = data.get("comments")
    if not isinstance(raw_comments, list) or not raw_comments:
        return None
    good: list[LLMComment] = []
    for item in raw_comments:
        if infer_path is not None and isinstance(item, dict) and not item.get("path"):
            try:
                inferred = infer_path(item)
            except Exception:  # noqa: BLE001 - inference is best effort
                inferred = None
            if inferred:
                item = {**item, "path": inferred}
        try:
            good.append(LLMComment.model_validate(item))
        except Exception:
            continue
    if not good or (all_or_nothing and len(good) < len(raw_comments)):
        return None
    logger.warning(
        "Salvaged %d of %d review comments; dropped %d that failed validation",
        len(good),
        len(raw_comments),
        len(raw_comments) - len(good),
    )
    rest = {k: v for k, v in data.items() if k != "comments"}
    try:
        return LLMReviewResponse.model_validate({**rest, "comments": []}).model_copy(
            update={"comments": good}
        )
    except Exception:
        return LLMReviewResponse(comments=good)


def _build_diff_line_ranges(files: list[FileDiff]) -> dict[str, list[tuple[int, int]]]:
    """Build a map of file path → list of (start, end) line ranges from diff hunks.

    These are the target-side line ranges that GitHub will accept for review
    comments. Lines outside these ranges will cause a 422 "line could not be
    resolved" error.
    """
    ranges: dict[str, list[tuple[int, int]]] = {}
    for f in files:
        file_ranges: list[tuple[int, int]] = []
        for hunk in f.hunks:
            start = hunk.target_start
            end = start + hunk.target_length - 1
            if end < start:
                end = start
            file_ranges.append((start, end))
        if file_ranges:
            ranges[f.path] = file_ranges
    return ranges


def _snap_to_diff(line: int, ranges: list[tuple[int, int]]) -> int | None:
    """Snap a line number to the nearest diff hunk range.

    Returns the closest valid line, or None if no range is within 5 lines.
    """
    best: int | None = None
    best_dist = 6  # max snap distance
    for start, end in ranges:
        for boundary in (start, end):
            dist = abs(line - boundary)
            if dist < best_dist:
                best_dist = dist
                best = boundary
    return best


_WS_RE = re.compile(r"\s+")
# A quoted line this short (after stripping) is too generic — `}`, `end`,
# `return` — to count as locating the citation on its own.
_MIN_ANCHOR_LINE_CHARS = 12


def _squash_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _hunk_views(file_diff: FileDiff) -> tuple[str, str, str]:
    """Three readings of a file's hunks: interleaved, new-file side, old-file side.

    Models quote code as it reads in the *new* file (context + added lines),
    which is not a contiguous substring of the raw hunk whenever a removed
    line sits between them; reviewers of a deletion quote the old side.
    """
    full: list[str] = []
    target: list[str] = []
    source: list[str] = []
    for hunk in file_diff.hunks:
        for line in hunk.content.splitlines():
            if line.startswith("@@"):
                continue
            marker = line[0] if line else " "
            body = line[1:] if line and marker in ("+", "-", " ") else line
            full.append(body)
            if marker != "-":
                target.append(body)
            if marker != "+":
                source.append(body)
    return "\n".join(full), "\n".join(target), "\n".join(source)


def citation_in_hunks(existing_code: str, views: tuple[str, str, str]) -> bool:
    """Whether a quoted ``existing_code`` snippet is locatable in the diff.

    Exact substring first, then whitespace-insensitive, on each view; as a
    last resort every substantive quoted line must appear verbatim (the
    quote skipped blank lines or a removed line in the middle).
    """
    quote = (existing_code or "").strip()
    if not quote:
        return True
    for view in views:
        if quote in view:
            return True
    squashed = _squash_ws(quote)
    if squashed and any(squashed in _squash_ws(view) for view in views):
        return True
    hunk_lines = {ln.strip() for ln in views[0].splitlines() if ln.strip()}
    quoted = [ln.strip() for ln in quote.splitlines() if ln.strip()]
    anchors = [ln for ln in quoted if len(ln) >= _MIN_ANCHOR_LINE_CHARS]
    return bool(anchors) and all(ln in hunk_lines for ln in anchors)


def convert_to_review_comments(
    response: LLMReviewResponse,
    valid_paths: set[str] | None = None,
    diff_files: list[FileDiff] | None = None,
) -> list[ReviewComment]:
    """Convert LLM response comments to ReviewComment models.

    Filters out comments with hallucinated file paths if valid_paths is provided.
    When diff_files is given, ensures line numbers are within diff ranges and
    checks ``existing_code`` against the hunks: a quote that cannot be located
    is cleared (along with any suggestion anchored on it) rather than taking
    the finding down with it — the line number and body are still valid, and
    self-critique grades the claim against the real hunk.
    """
    views_index: dict[str, tuple[str, str, str]] = (
        {f.path: _hunk_views(f) for f in diff_files} if diff_files else {}
    )
    diff_ranges: dict[str, list[tuple[int, int]]] = (
        _build_diff_line_ranges(diff_files) if diff_files else {}
    )
    result: list[ReviewComment] = []

    for c in response.comments:
        if valid_paths is not None and c.path not in valid_paths:
            continue

        if c.line < 1:
            continue

        if diff_ranges and c.path in diff_ranges:
            file_ranges = diff_ranges[c.path]
            if not any(start <= c.line <= end for start, end in file_ranges):
                snapped = _snap_to_diff(c.line, file_ranges)
                if snapped is not None:
                    c.line = snapped
                    c.end_line = None
                else:
                    continue

        if c.suggestion and not c.body.strip():
            continue

        existing_code = c.existing_code or ""
        suggestion = c.suggestion
        if (
            views_index
            and existing_code
            and not citation_in_hunks(existing_code, views_index.get(c.path, ("", "", "")))
        ):
            logger.debug(
                "Citation for %s:%d not found in diff; keeping comment without it",
                c.path,
                c.line,
            )
            existing_code = ""
            suggestion = None

        if suggestion and existing_code and suggestion.strip() == existing_code.strip():
            suggestion = None

        result.append(
            ReviewComment(
                path=c.path,
                line=c.line,
                end_line=c.end_line if c.end_line and c.end_line > c.line else None,
                severity=Severity.from_str(c.severity),
                category=c.category,
                title=c.title[:80] if c.title else "",
                body=c.body,
                confidence=c.confidence,
                suggestion=suggestion,
                agent_prompt=c.agent_prompt,
                existing_code=existing_code,
            )
        )

    return result


class LLMWalkthroughFileChange(BaseModel):
    path: str
    change_type: str = "modified"
    description: str = ""


class LLMWalkthroughChangeGroup(BaseModel):
    label: str
    files: list[LLMWalkthroughFileChange] = Field(default_factory=list)


class LLMWalkthroughEffort(BaseModel):
    level: int = 3
    label: str = "Moderate"
    minutes: int = 15


class LLMWalkthroughConfidenceScore(BaseModel):
    score: int = 3
    label: str = ""
    reason: str = ""


class LLMWalkthroughResponse(BaseModel):
    summary: str = ""
    change_groups: list[LLMWalkthroughChangeGroup] = Field(default_factory=list)
    effort: LLMWalkthroughEffort | None = None
    confidence_score: LLMWalkthroughConfidenceScore | None = None
    sequence_diagram: str | None = None


_CHANGE_TYPE_MAP: dict[str, FileChangeType] = {
    "added": FileChangeType.ADDED,
    "modified": FileChangeType.MODIFIED,
    "deleted": FileChangeType.DELETED,
    "renamed": FileChangeType.RENAMED,
}


def _unstring_nested_json(data: dict) -> dict:
    """Recursively parse string values that are valid JSON objects/arrays.

    Some models (via tool calling) double-encode nested objects as JSON
    strings — for example returning the ``comments`` array as
    ``"[{...}, {...}]"`` instead of a real list. We try strict JSON first,
    then ``strict=False`` to tolerate raw control chars (newlines inside
    strings).
    """
    result = {}
    for key, value in data.items():
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith(("[", "{")):
                parsed = _try_load_json(stripped)
                if isinstance(parsed, (dict, list)):
                    value = parsed
        if isinstance(value, dict):
            value = _unstring_nested_json(value)
        elif isinstance(value, list):
            value = [
                _unstring_nested_json(item) if isinstance(item, dict) else item for item in value
            ]
        result[key] = value
    return result


def _try_load_json(text: str) -> object | None:
    """Best-effort parse: strict, then lenient (control chars allowed)."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    try:
        return json.loads(text, strict=False)
    except (json.JSONDecodeError, TypeError):
        return None


_ARG_KEY_VALUE_RE = re.compile(
    r"<arg_key>\s*([^<]+?)\s*</arg_key>\s*<arg_value>\s*(.*?)\s*</arg_value>",
    re.S,
)

# Nested object fields occasionally arrive as leaked tool-arg XML fragments
# instead of objects (``"effort": "level</arg_key><arg_value>2"``). Rebuild
# what we can; drop the field otherwise — both are optional with defaults,
# so one bad field shouldn't skip the whole walkthrough (issue #162).
_WALKTHROUGH_FIELD_MODELS = {
    "effort": LLMWalkthroughEffort,
    "confidence_score": LLMWalkthroughConfidenceScore,
}


def _coerce_xml_value(raw: str) -> object:
    """Coerce an XML-argument value string to a JSON-ish scalar."""
    if raw == "null":
        return None
    if raw in ("true", "false"):
        return raw == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def _salvage_arg_xml_fragment(text: str) -> dict | None:
    """Rebuild a dict from leaked Anthropic-style tool-arg XML.

    Some models emit nested-object fields as an ``<arg_key>k</arg_key>
    <arg_value>v</arg_value>`` fragment *inside* a quoted JSON string
    (observed on ``effort``/``confidence_score`` via OpenRouter), e.g.
    ``"effort": "level</arg_key><arg_value>2"``. The transport may drop the
    opening ``<arg_key>`` / trailing ``</arg_value>`` tags, so normalize before
    matching. Returns ``None`` when the string isn't a key/value fragment.
    """
    fragment = text.strip()
    if not fragment.startswith("<arg_key>"):
        fragment = "<arg_key>" + fragment
    if not fragment.endswith("</arg_value>"):
        fragment = fragment + "</arg_value>"
    pairs = _ARG_KEY_VALUE_RE.findall(fragment)
    if not pairs:
        return None
    result: dict = {}
    for key, raw in pairs:
        key = key.strip()
        if key in result:
            return None
        result[key] = _coerce_xml_value(raw.strip())
    return result


def _validate_change_groups(raw_groups: list) -> list[LLMWalkthroughChangeGroup]:
    """Validate change groups one at a time, skipping malformed entries.

    LLMs occasionally omit a required ``path`` or ``label`` on a single
    entry in a large diff; one bad entry shouldn't drop the whole
    walkthrough (issue #162).
    """
    groups: list[LLMWalkthroughChangeGroup] = []
    for item in raw_groups:
        if not isinstance(item, dict):
            logger.warning("Skipping malformed walkthrough change group: %r", item)
            continue
        # Models sometimes capitalize keys ("Label"); field names are lowercase.
        item = {str(k).lower(): v for k, v in item.items()}
        raw_files = item.get("files")
        if isinstance(raw_files, list):
            files = []
            for f in raw_files:
                if isinstance(f, dict):
                    f = {str(k).lower(): v for k, v in f.items()}
                try:
                    files.append(LLMWalkthroughFileChange.model_validate(f))
                except Exception as exc:
                    logger.warning("Skipping malformed walkthrough file entry: %s", exc)
            try:
                group = LLMWalkthroughChangeGroup.model_validate({**item, "files": []})
                group.files = files
                groups.append(group)
            except Exception as exc:
                logger.warning("Skipping malformed walkthrough change group: %s", exc)
            continue
        try:
            groups.append(LLMWalkthroughChangeGroup.model_validate(item))
        except Exception as exc:
            logger.warning("Skipping malformed walkthrough change group: %s", exc)
    return groups


def parse_walkthrough_response(raw_text: str) -> LLMWalkthroughResponse:
    """Parse raw LLM text output into a validated LLMWalkthroughResponse."""
    cleaned = strip_think_blocks(raw_text)
    cleaned = strip_code_fences(cleaned)

    # Some models leak Anthropic-style tool-call XML around/inside the JSON
    # arguments (e.g. a trailing ``</parameter></invoke>``). Use the lenient
    # loader the review path uses so an external leak truncates cleanly instead
    # of killing the walkthrough.
    data = loads_lenient(cleaned)
    if data is None:
        raise ResponseParseError("Walkthrough response is not valid JSON")
    if not isinstance(data, dict):
        raise ResponseParseError(f"Expected JSON object, got {type(data).__name__}")

    data = _unstring_nested_json(data)

    # An empty/mis-shaped tool response otherwise validates using every field's
    # default and gets posted as a successful walkthrough with only stats.
    summary = data.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ResponseParseError("Walkthrough response must contain a non-empty summary")
    if re.search(r"</?(?:invoke|function_calls|parameter|arg_key|arg_value)\b", summary):
        raise ResponseParseError("Walkthrough summary contains leaked tool-call XML")

    # Rebuild any fields that arrived as leaked XML fragments (issue #162)
    for key, model in _WALKTHROUGH_FIELD_MODELS.items():
        value = data.get(key)
        if isinstance(value, dict):
            try:
                if hasattr(model, "model_validate"):
                    model.model_validate(value)
                elif hasattr(model, "parse_obj"):
                    model.parse_obj(value)
                else:
                    model(**value)
            except ValidationError as exc:
                logger.warning("Dropping malformed walkthrough %s field: %s", key, exc)
                data.pop(key, None)
            continue

        rebuilt = _salvage_arg_xml_fragment(value) if isinstance(value, str) else None
        if rebuilt is not None:
            try:
                if hasattr(model, "model_validate"):
                    model.model_validate(rebuilt)
                elif hasattr(model, "parse_obj"):
                    model.parse_obj(rebuilt)
                else:
                    model(**rebuilt)
            except ValidationError as exc:
                logger.warning("Dropping malformed walkthrough %s field: %s", key, exc)
                data.pop(key, None)
                continue
            data[key] = rebuilt
        elif value is not None:
            logger.warning("Dropping malformed walkthrough %s field: %r", key, value)
            data.pop(key)

    raw_groups = data.pop("change_groups", None)

    try:
        response = LLMWalkthroughResponse.model_validate(data)
    except Exception as e:
        logger.debug("Raw walkthrough response: %s", raw_text)
        raise ResponseParseError(f"Walkthrough response validation failed: {e}") from e

    if isinstance(raw_groups, list):
        response.change_groups = _validate_change_groups(raw_groups)
    return response


def convert_to_walkthrough_result(response: LLMWalkthroughResponse) -> WalkthroughResult:
    """Convert an LLM walkthrough response to a WalkthroughResult model."""
    entries: list[WalkthroughFileEntry] = []
    for group in response.change_groups:
        for fc in group.files:
            change_type = _CHANGE_TYPE_MAP.get(fc.change_type.lower(), FileChangeType.MODIFIED)
            entries.append(
                WalkthroughFileEntry(
                    path=fc.path,
                    change_type=change_type,
                    description=fc.description,
                    group=group.label,
                )
            )
    effort: WalkthroughEffort | None = None
    if response.effort:
        effort = WalkthroughEffort(
            level=response.effort.level,
            label=response.effort.label,
            minutes=response.effort.minutes,
        )
    confidence_score: WalkthroughConfidenceScore | None = None
    if response.confidence_score:
        confidence_score = WalkthroughConfidenceScore(
            score=response.confidence_score.score,
            label=response.confidence_score.label,
            reason=response.confidence_score.reason,
        )
    return WalkthroughResult(
        summary=response.summary,
        file_changes=entries,
        effort=effort,
        confidence_score=confidence_score,
        sequence_diagram=response.sequence_diagram,
    )
