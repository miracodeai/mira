"""Prompt builder for PR review."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from mira.config import MiraConfig
from mira.core.context import build_file_context_string
from mira.llm.prompt_cache import split_system_prompt
from mira.llm.prompts.footguns import get_footguns_for_files
from mira.llm.prompts.operator import with_operator_instructions
from mira.llm.prompts.verify_fixes import _extract_issue_description
from mira.models import CIStatus, FileDiff, UnresolvedThread

_TEMPLATE_DIR = Path(__file__).parent / "templates"


def _get_template_env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        trim_blocks=True,
        lstrip_blocks=True,
    )


# The chunker reserves 2,000 tokens for instructions and the response.
# Keep optional evidence small and drop it first if the prompt is full.
_CI_BYTES = 1200


def _ci_line(state: str, fields: dict[str, str]) -> str:
    # Keep each record on one line, including controls and bidi overrides.
    line = json.dumps(fields, ensure_ascii=False)
    line = "".join(c if c.isprintable() else " " for c in line)
    line = line.replace("<", r"\u003c").replace(">", r"\u003e")
    return f"{state} {line}"


def _ci_context(snapshot: CIStatus | None) -> str:
    if not snapshot or not snapshot.results:
        return ""
    counts = Counter(result.state for result in snapshot.results)
    label = "Partial results" if snapshot.partial else "Observed results"
    summary = ", ".join(f"{n} {state}" for state, n in sorted(counts.items()))
    lines = ["<ci_status>", f"{label}: {summary}"]
    end = "</ci_status>"
    omitted = "Additional results omitted."
    priority = {
        "failure": 0,
        "error": 0,
        "startup_failure": 0,
        "timed_out": 1,
        "action_required": 2,
    }
    remaining = _CI_BYTES - len("\n".join([*lines, omitted, end]).encode())
    for result in sorted(snapshot.results, key=lambda r: (priority.get(r.state, 3), r.name)):
        if result.state in {"success", "neutral", "skipped", "cancelled", "stale"}:
            continue
        fields = {"name": result.name}
        if result.detail:
            fields["detail"] = result.detail
        line = _ci_line(result.state, fields)
        if result.detail and len(line.encode()) + 1 > remaining:
            line = _ci_line(result.state, {"name": result.name, "detail": "…"})
        remaining -= len(line.encode()) + 1
        if remaining < 0:
            lines.append(omitted)
            break
        lines.append(line)
    return "\n".join([*lines, end])


def build_review_prompt(
    files: list[FileDiff],
    config: MiraConfig,
    pr_title: str = "",
    pr_description: str = "",
    existing_comments: list[UnresolvedThread] | None = None,
    code_context: str = "",
    learned_rules: list[str] | None = None,
    custom_rules: list[dict[str, str]] | None = None,
    file_history: dict | None = None,
    review_round: int = 1,
    resolved_threads: list[dict] | None = None,
    team_conventions: str = "",
    ci_status: CIStatus | None = None,
) -> list[dict[str, str]]:
    """Build the review prompt messages for the LLM.

    Returns a list of message dicts with 'role' and 'content' keys.
    """
    env = _get_template_env()
    template = env.get_template("review.jinja2")

    file_contexts = [build_file_context_string(f) for f in files]
    file_paths = [f.path for f in files]

    # Pre-clean existing comment bodies so the template gets concise descriptions
    cleaned_comments = None
    if existing_comments:
        cleaned_comments = [
            {"path": c.path, "line": c.line, "description": _extract_issue_description(c.body)}
            for c in existing_comments
        ]

    # Decision archaeology — flatten history dict into a list of (path, entries)
    history_for_template = None
    if file_history:
        history_for_template = [
            {
                "path": path,
                "commits": [
                    {
                        "sha": e.sha,
                        "message": e.message,
                        "author": e.author if config.llm.include_author_metadata else "",
                        "date": e.date,
                    }
                    for e in entries
                ],
            }
            for path, entries in file_history.items()
            if entries
        ]

    footguns = get_footguns_for_files(files)

    ci_context = _ci_context(ci_status)
    context = {
        "pr_title": pr_title,
        "pr_description": pr_description,
        "file_contexts": file_contexts,
        "file_paths": file_paths,
        "confidence_threshold": config.filter.confidence_threshold,
        "max_comments": config.filter.max_comments,
        "focus_only_on_problems": config.review.focus_only_on_problems,
        "existing_comments": cleaned_comments,
        "has_code_context": bool(code_context),
        "learned_rules": learned_rules,
        "custom_rules": custom_rules,
        "file_history": history_for_template,
        "review_round": review_round,
        "resolved_threads": resolved_threads,
        "team_conventions": team_conventions,
        "footguns": footguns,
    }

    user_parts = ([code_context] if code_context else []) + file_contexts

    def render(ci: str) -> list[dict[str, str]]:
        system_content = template.render(has_ci=bool(ci), **context)
        parts = [ci, *user_parts] if ci else user_parts
        messages = [
            *split_system_prompt(system_content),
            {"role": "user", "content": "\n\n".join(parts)},
        ]
        return with_operator_instructions(messages, config.review.custom_instructions)

    messages = render(ci_context)
    if ci_context and sum(len(m["content"]) for m in messages) > config.llm.max_context_tokens * 4:
        return render("")
    return messages


def build_security_review_prompt(
    files: list[FileDiff],
    pr_title: str = "",
    custom_instructions: str = "",
) -> list[dict[str, str]]:
    """Build the security-focused review prompt messages for the LLM.

    Runs in parallel with the main review pass. Output is merged into the
    main review's comments list and goes through the same noise filter
    (dedup against any overlap with main-pass findings).
    """
    env = _get_template_env()
    template = env.get_template("security_review.jinja2")
    file_contexts = [build_file_context_string(f) for f in files]
    file_paths = [f.path for f in files]
    system_content = template.render(pr_title=pr_title, file_paths=file_paths)
    messages = [
        *split_system_prompt(system_content),
        {"role": "user", "content": "\n\n".join(file_contexts)},
    ]
    return with_operator_instructions(messages, custom_instructions)


def build_dependency_review_prompt(
    files: list[FileDiff],
    existing_packages: list[str] | None = None,
    pr_title: str = "",
    custom_instructions: str = "",
) -> list[dict[str, str]]:
    """Build the dependency-overlap review prompt messages for the LLM.

    Runs in parallel with the main review pass over only the changed manifest
    files. ``existing_packages`` is the set of dependency names already declared
    in the repo (from the index) so the model can spot a newly-added package
    that duplicates the functionality of one already present. Output is merged
    into the main review's comments list and goes through the same noise filter.
    """
    env = _get_template_env()
    template = env.get_template("dependency_review.jinja2")
    file_contexts = [build_file_context_string(f) for f in files]
    file_paths = [f.path for f in files]
    system_content = template.render(
        pr_title=pr_title,
        file_paths=file_paths,
        existing_packages=existing_packages or [],
    )
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": "\n\n".join(file_contexts)},
    ]
    return with_operator_instructions(messages, custom_instructions)


_HUNK_HEADER_RE = re.compile(r"^@@\s.*@@", re.MULTILINE)


def _extract_hunk_headers(f: FileDiff) -> list[str]:
    """Extract @@ ... @@ header lines from a file's hunks."""
    headers: list[str] = []
    for hunk in f.hunks:
        for m in _HUNK_HEADER_RE.finditer(hunk.content):
            headers.append(m.group(0))
    return headers


def build_walkthrough_prompt(
    files: list[FileDiff],
    config: MiraConfig,
    pr_title: str = "",
    pr_description: str = "",
) -> list[dict[str, str]]:
    """Build the walkthrough prompt messages for the LLM.

    Uses only file metadata (not full diffs) to keep the prompt compact.
    Returns a list of message dicts with 'role' and 'content' keys.
    """
    env = _get_template_env()
    template = env.get_template("walkthrough.jinja2")

    files_metadata = [
        {
            "path": f.path,
            "change_type": f.change_type.value,
            "language": f.language,
            "added_lines": f.added_lines,
            "deleted_lines": f.deleted_lines,
            "hunk_headers": _extract_hunk_headers(f),
        }
        for f in files
    ]

    system_content = template.render(
        pr_title=pr_title,
        pr_description=pr_description,
        files_metadata=files_metadata,
        include_sequence_diagram=config.review.walkthrough_sequence_diagram,
    )

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": "Generate the walkthrough for this PR."},
    ]
    return with_operator_instructions(messages, config.review.custom_instructions)


def build_conversation_prompt(
    question: str,
    diff_text: str,
    pr_title: str = "",
    pr_description: str = "",
    custom_instructions: str = "",
) -> list[dict[str, str]]:
    """Build prompt messages for a conversational reply about a PR."""
    env = _get_template_env()
    template = env.get_template("conversation.jinja2")

    system_content = template.render(
        pr_title=pr_title,
        pr_description=pr_description,
    )

    user_content = f"## Diff\n\n```diff\n{diff_text}\n```\n\n## Question\n\n{question}"

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]
    return with_operator_instructions(messages, custom_instructions)
