"""Configuration loading and validation for Mira."""

from __future__ import annotations

import ipaddress
import logging
import os
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, Field, field_validator

from mira.exceptions import ConfigError

logger = logging.getLogger(__name__)

IndexingTemperature = (
    Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)] | Literal["omit"]
)

# `.mira.yaml` is the canonical per-repo override filename. `.mira.yaml`
# is accepted for backward compat with repos that committed it before the
# 0.1.1 standardization on the .yaml extension.
_DEFAULT_CONFIG_FILENAMES = (".mira.yaml", ".mira.yml")


def _is_local_host(host: str) -> bool:
    """Loopback, private/link-local IP literals, and dotless hostnames
    (docker-compose services) — where a plain-http endpoint is legitimate."""
    if host == "localhost" or "." not in host:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


class LLMConfig(BaseModel):
    model: str = "anthropic/claude-sonnet-4-6"
    fallback_model: str | None = None
    # Optional per-purpose overrides. Fall back to `model` if not set.
    indexing_model: str | None = None
    review_model: str | None = None
    # Optional dedicated model for the security review pass. Falls back to
    # `review_model`, then `model` — deliberately never to `indexing_model`:
    # the security sweep is the highest-stakes pass and must not silently
    # downgrade to the indexing tier.
    security_model: str | None = None
    # Extended-thinking effort for reviews ("off"/"low"/"medium"/"high"/"xhigh"/"max").
    # `review_reasoning_effort` is the mira.yaml-level setting; unset means the
    # product default, "medium", which is what the published benchmark ran with,
    # and "off" means no reasoning. `reasoning_effort` is the resolved value the
    # provider reads (set by `llm_config_for`, the same way `model` is resolved
    # from `review_model`); None there means no reasoning.
    review_reasoning_effort: str | None = None
    reasoning_effort: str | None = None
    temperature: float = 0.2
    indexing_temperature: IndexingTemperature = 0.0
    # Output budget per call. Thinking tokens count against it on most
    # providers, so it is sized for a medium-effort review of a large chunk;
    # an endpoint that rejects it is retried at 4096 and remembered.
    max_tokens: int = 16384
    max_context_tokens: int = 120_000
    # Provider selection. "openai" uses any OpenAI-compatible endpoint (default).
    # "bedrock" uses AWS Bedrock Converse API directly (requires boto3).
    provider: str = "openai"
    # Protocol dialect for the OpenAI-compatible endpoint: "chat"
    # (Chat Completions, default) or "responses" (OpenAI Responses API).
    # Only meaningful when `provider` is "openai" — bedrock ignores it
    # (create_llm checks provider first).
    api_style: str = "chat"
    # Endpoint configuration. Defaults to OpenRouter but any OpenAI-compatible
    # chat-completions endpoint works — vLLM, Ollama, LiteLLM proxy, LocalAI,
    # llama.cpp server, Together, Fireworks, Groq, etc. Set api_key_env to ""
    # for local endpoints that don't require auth.
    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "OPENROUTER_API_KEY"
    # AWS Bedrock settings. Auth uses the standard AWS credential chain
    # (env vars, instance profile, ECS task role, SSO).
    region: str = "us-east-1"
    aws_profile: str | None = None
    # Retry and timeout configuration for LLM calls.
    # Defaults match the previous hardcoded values to preserve existing behavior.
    max_retries: int = Field(default=3, ge=1)
    request_timeout: int = Field(default=120, ge=1)
    retry_min_wait: int = Field(default=2, ge=0)
    retry_max_wait: int = Field(default=30, ge=0)
    # Most requests in flight at once per API account (base_url + key), across
    # every review in the process. Rate-limited endpoints (z.ai answers 429
    # code 1302 to bursts) need this low; one review fires walkthrough, chunk,
    # security, overlap and thread calls together. None = no limit.
    max_concurrency: int | None = Field(default=4, ge=1)
    # Send Anthropic prompt-cache breakpoints when the endpoint's provider
    # profile supports them (OpenRouter) and the model is anthropic/*.
    prompt_caching: bool = True
    # Codex CLI provider settings. Auth is handled by Codex itself through
    # CODEX_HOME/auth.json from `codex login`; Mira does not need an OpenAI API key.
    codex_command: str = "codex"
    codex_home: str | None = None
    codex_sandbox: Literal["read-only"] = "read-only"
    codex_timeout_seconds: int = Field(default=900, gt=0)
    # Claude Code CLI provider settings. Auth is a Claude subscription OAuth token
    # (`claude setup-token`) read from `claude_oauth_token_env`; no Anthropic API key.
    claude_command: str = "claude"
    claude_oauth_token_env: str = "CLAUDE_CODE_OAUTH_TOKEN"
    claude_timeout_seconds: int = Field(default=900, gt=0)
    claude_max_concurrency: int = Field(default=2, ge=1)
    # grok CLI provider settings. Auth is a grok.com login (`grok login`) read from
    # `grok_home`/auth.json (default: $GROK_HOME or ~/.grok); no xAI API key.
    # The directory should be writable so refreshed logins can be saved back.
    grok_command: str = "grok"
    grok_home: str | None = None
    grok_timeout_seconds: int = Field(default=900, gt=0)
    grok_max_concurrency: int = Field(default=2, ge=1)
    # Cross-provider failover chain. Calls that fail here are re-issued to each
    # `failover` entry in order until one succeeds; provider-side failures (rate
    # limit, outage, auth, timeout) also skip a provider for
    # `failover_cooldown_seconds`. Retries on every tier but the last are capped
    # at `failover_primary_max_retries` so long retry loops don't delay failover.
    # A single mapping is accepted for backward compatibility.
    failover: list[LLMConfig] = Field(default_factory=list)
    failover_cooldown_seconds: int = Field(default=600, ge=0)
    failover_primary_max_retries: int = Field(default=1, ge=1)

    @field_validator("failover", mode="before")
    @classmethod
    def _coerce_failover(cls, v: Any) -> Any:
        if v is None:
            return []
        if isinstance(v, (dict, LLMConfig)):
            return [v]
        return v

    @field_validator("failover")
    @classmethod
    def _validate_failover(cls, v: list[LLMConfig]) -> list[LLMConfig]:
        if any(tier.failover for tier in v):
            raise ValueError("an llm.failover entry cannot itself define a failover")
        return v

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, v: str) -> str:
        parsed = urlparse(v)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"llm.base_url must be an http(s) URL, got {v!r}")
        if parsed.scheme == "http" and not _is_local_host(parsed.hostname):
            raise ValueError(
                f"llm.base_url {v!r} uses plain http to a public host — use https "
                "(http is allowed only for localhost, private IPs, and dotless "
                "hostnames like docker-compose services)"
            )
        return v


class FilterConfig(BaseModel):
    confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    # Per-category floors layered over confidence_threshold (the higher wins).
    # Lets noisy categories (e.g. "security" from the cheap-model pass) be
    # held to a stricter bar without raising the global floor.
    category_confidence_thresholds: dict[str, float] = Field(default_factory=dict)
    max_comments: int = Field(default=5, ge=1)
    min_severity: str = "nitpick"
    exclude_patterns: list[str] = Field(
        default_factory=lambda: [
            "*.lock",
            "*.lockb",
            "package-lock.json",
            "yarn.lock",
            "pnpm-lock.yaml",
            "Pipfile.lock",
            "poetry.lock",
            "go.sum",
            "*.min.js",
            "*.min.css",
            "*.map",
            "*.svg",
            "*.png",
            "*.jpg",
            "*.jpeg",
            "*.gif",
            "*.ico",
            "*.woff",
            "*.woff2",
            "*.ttf",
            "*.eot",
            "*.pdf",
            "*.zip",
            "*.tar.gz",
        ]
    )
    exclude_deleted: bool = True
    # Skip documentation: any `*.md` file and anything under a top-level
    # `docs/` directory. Agent-instruction files (AGENTS.md, CLAUDE.md,
    # SKILL.md, anything under .claude/, .github/, ...) are always reviewed:
    # agents act on them, so they are code. Matches the runner merge gate's
    # docs-only rule, which merges docs-only PRs without a Mira score.
    skip_docs: bool = True
    max_files: int = 50
    # Only auto-review PRs whose author (payload `sender.login` /
    # `user.username`) is in this list. Empty list = review all (default).
    # Bot-self events are always excluded regardless of this list.
    allowed_authors: list[str] = Field(default_factory=list)
    # Never auto-review PRs from these authors. Takes precedence over
    # allowed_authors. A trailing `[bot]` suffix on the payload login is
    # stripped by the dispatcher check so that `dependabot` here matches
    # `dependabot[bot]` in a webhook payload.
    blocked_authors: list[str] = Field(default_factory=list)
    # Auto-review only PRs whose destination (base/target) branch matches one
    # of these glob patterns — e.g. ["main", "release/*"] reviews PRs into
    # main and release branches only. Empty (default) = review every branch.
    # Manual `@bot review` commands are not affected.
    allowed_base_branches: list[str] = Field(default_factory=list)
    # Per-repo replacement for allowed_base_branches, keyed "owner/repo"
    # (case-insensitive). An override replaces the deployment default for
    # that repo; [] disables auto-review there.
    allowed_base_branch_overrides: dict[str, list[str]] = Field(default_factory=dict)

    @field_validator("allowed_base_branches")
    @classmethod
    def _validate_base_branches(cls, v: list[str]) -> list[str]:
        from mira.platforms.base_branch_policy import validate_patterns

        return validate_patterns(v)

    @field_validator("allowed_base_branch_overrides")
    @classmethod
    def _validate_base_branch_overrides(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        from mira.platforms.base_branch_policy import validate_patterns

        for repo_full, patterns in v.items():
            # At least two non-empty segments, none containing whitespace —
            # `owner/repo` or a nested GitLab namespace like
            # `group/subgroup/repo`. `owner/` or `/repo` can only be a typo,
            # and would silently leave that repo on the deployment default.
            parts = repo_full.split("/") if isinstance(repo_full, str) else []
            if len(parts) < 2 or any(not p or p.split() != [p] for p in parts):
                raise ValueError(
                    f"allowed_base_branch_overrides keys must be 'owner/repo' "
                    f"(or a nested namespace), got {repo_full!r}"
                )
            v[repo_full] = validate_patterns(patterns)
        return v


class CommandOverrideConfig(BaseModel):
    """Per-command allow/deny override.

    Setting ``allowed_users`` replaces the global command allowlist for this
    command only. ``blocked_users`` adds command-specific denials on top of
    the global deny list. The global ``allow_repo_write_access`` gate still
    applies to every command.
    """

    allowed_users: list[str] | None = None
    blocked_users: list[str] | None = None


class CommandsConfig(BaseModel):
    """Who may invoke interactive @-mention commands.

    The default posture is repo writers/admins only. ``allowed_users`` grants
    command access explicitly (including to read-only users), while
    ``blocked_users`` always denies. Per-command overrides replace the global
    user allowlist for that command only and may add command-specific denials;
    the write-access gate stays global.
    """

    allowed_users: list[str] = Field(default_factory=list)
    allow_repo_write_access: bool = True
    blocked_users: list[str] = Field(default_factory=list)
    review: CommandOverrideConfig | None = None
    review_rest: CommandOverrideConfig | None = None
    help: CommandOverrideConfig | None = None
    pause: CommandOverrideConfig | None = None
    resume: CommandOverrideConfig | None = None
    reject: CommandOverrideConfig | None = None
    ask: CommandOverrideConfig | None = None


class OverlapConfig(BaseModel):
    """Cross-PR overlap detection ("stepping on each other's toes").

    While reviewing a PR, Mira compares it against other open PRs in the repo
    and flags ones that touch the same code (merge-conflict risk) or pursue the
    same goal (duplicate effort). A cheap deterministic pre-filter runs first;
    only the survivors cost an LLM call.
    """

    enabled: bool = True
    # Cap on how many recently-updated open PRs to compare against, to bound
    # GitHub API calls and LLM cost on busy repos.
    max_candidates: int = Field(default=20, ge=1, le=100)
    # Verdicts below this confidence are dropped (LLM-scored, 0..1).
    confidence_floor: float = Field(default=0.6, ge=0.0, le=1.0)
    # Pre-filter keeps a candidate with no shared files/symbols only if its
    # title is at least this Jaccard-similar — the duplicate-effort lane.
    title_similarity_threshold: float = Field(default=0.4, ge=0.0, le=1.0)


class ReviewConfig(BaseModel):
    context_lines: int = Field(default=3, ge=0)
    # Total diff size cap. Above this, the diff is *not* truncated arbitrarily —
    # files are ranked by priority and the lowest-priority files are skipped
    # until the diff fits. Skipped files are listed in the walkthrough so the
    # user can invoke `@miracodeai review-rest` to review them.
    max_diff_size: int = 250_000
    # Per-file size cap. A single huge file (lockfile, generated SDK, etc.)
    # gets skipped before chunking even starts.
    max_file_size: int = 50_000
    # Hard ceiling on chunks per single review pass. If the diff would split
    # into more chunks, only the top-priority N are reviewed; the rest are
    # listed as skipped.
    max_chunks_per_review: int = Field(default=5, ge=1, le=20)
    include_summary: bool = True
    # List findings the self-critique graded "plausible" but did not post in a
    # collapsed "Worth a look (not verified)" walkthrough section (max 5).
    # Never inline, never in key issues. Off by default.
    show_unverified_findings: bool = False
    focus_only_on_problems: bool = False
    walkthrough: bool = True
    walkthrough_sequence_diagram: bool = True
    # Write an AI-generated "Summary by Mira" release-notes block into the
    # PR/MR description body. "disable" (default) = off; "append" = add/update the
    # marked block preserving the author's description; "replace" = set the entire
    # body to the summary block. Requires review.walkthrough: true (content derives
    # from the walkthrough's per-file analysis).
    pr_summary: Literal["disable", "append", "replace"] = "disable"
    code_context: bool = True
    context_token_budget: int = 8_000
    max_concurrent_chunks: int = Field(default=5, ge=1, le=20)
    # Review each chunk N times and keep only majority-vote findings.
    # 1 = off (single pass, exact current behavior). 3 is the sweet spot:
    # variance FPs flicker across runs, real findings recur. Runs fire in
    # parallel so wall clock stays ~flat, but token cost multiplies by N —
    # this is the opt-in "thorough" tier, not the default.
    ensemble_runs: int = Field(default=1, ge=1, le=5)
    # Sampling temperature for the extra ensemble runs (the first run keeps
    # the configured llm.temperature). Mild diversity makes the vote useful.
    ensemble_temperature: float = Field(default=0.3, ge=0.0, le=1.0)

    # Run a second-pass LLM critique on each draft comment before posting.
    # The critic asks "is this analysis actually correct? Cite specific
    # lines that prove it." Comments that fail the critique are dropped.
    # Disable for faster reviews where the extra wall-clock time matters
    # more than catching confident-but-wrong findings.
    self_critique: bool = True

    # Run a dedicated security review pass in parallel with the main review.
    # Uses the security tier (`llm.security_model`, falling back to the
    # review model). The main pass on the review tier still catches deeper
    # chained-inference security bugs — this pass is the focused pattern
    # sweep (XSS, injection, auth bypass, CSRF, SSRF, origin validation,
    # deserialization, crypto) on top. Findings merge into the main review's
    # comments and go through the same noise filter.
    security_pass: bool = True

    # Agentic loop (`read_file`, `grep_repo`) for the security pass on the
    # security-tier model, so it can verify cross-file claims before filing,
    # like the main pass. Falls back to the one-shot call when the loop bails
    # without a submission. Gated on `agentic_tools` plus a live source
    # fetcher — without either, the pass runs the one-shot path unchanged.
    security_agentic: bool = True

    # Deterministic CVE check on changed dependency manifests: packages added
    # or version-bumped by the PR are queried against OSV.dev at review time
    # (the background poller only re-scans the repo hourly, post-merge). No
    # LLM involved — one batch HTTP request per PR with manifest changes.
    osv_scan: bool = True

    # Deterministic regex+entropy scan of added diff lines for hardcoded
    # keys/tokens/passwords. No LLM involved — pure in-memory regex pass,
    # no network. Complements the LLM security pass (which has no key-format
    # rules).
    secrets_scan: bool = True

    # Give the reviewer LLM tools (`read_file`, `grep_repo`) to fetch
    # cross-file context on demand. On unindexed repos this closes the
    # Java/Go gaps JIT pre-fetch can't reach; on indexed repos it lets the
    # reviewer trace callers and dispatch points beyond the pre-fetched
    # index context. Disable to force single-shot reviews (cheaper, less
    # thorough).
    agentic_tools: bool = True

    # Investigation turns the reviewer gets per chunk before it is asked to
    # submit. Each turn is one model call that may issue several tool calls.
    # The submission is always forced over the full investigation transcript
    # when the budget runs out, so a low cap costs depth, never the review.
    agentic_max_hops: int = Field(default=10, ge=1, le=30)

    # After the reviewer submits, ask it once more — over the same transcript —
    # for the concrete defects it analysed but withheld as minor or uncertain,
    # and append them. One extra model call per chunk (prompt-cached by most
    # providers). On the five-PR sample it raised recall (50% → 56-59% pooled
    # over two flash models) at a precision cost that left F1 flat, and added
    # ~25 s per DeepSeek review, so it is the opt-in "thorough" setting, like
    # ensemble_runs, rather than the default.
    second_look: bool = False

    # Whether the JIT cross-file resolver should attempt Java + Go imports.
    # Resolution for those languages is heuristic (we can't see the build
    # system), and a wrong-file pick pollutes the prompt with off-topic
    # symbols. Toggle off when measuring whether Java/Go JIT is helping vs
    # hurting on a given codebase. The agentic loop still covers cross-file
    # needs for Java/Go on the unindexed path when this is False.
    jit_java_go: bool = True

    # Render the cross-repo "Blast Radius" section in the walkthrough comment.
    # Lists dependent repos that import code touched by this PR. Disable to
    # skip the relationship-store lookup and trim the walkthrough.
    blast_radius: bool = True

    # Warn when a PR adds a dependency that duplicates the functionality of one
    # already in the repo (e.g. a second table or HTTP-client library). Runs a
    # dedicated indexing-tier pass, but only when the PR changes a manifest file
    # (package.json, pyproject.toml, go.mod, …) — no LLM call otherwise.
    dependency_overlap: bool = True

    # Cross-PR overlap detection — flag other open PRs that step on this one
    # (same files = merge-conflict risk, or same goal = duplicate effort).
    overlap: OverlapConfig = Field(default_factory=OverlapConfig)

    # Automatically resolve bot review threads that the LLM verifies as fixed
    # on each review pass. Disable to leave all bot comments open until a human
    # resolves them (user-initiated reject/resolve replies still work).
    auto_resolve_conversations: bool = True

    # Auto-review on every push (`synchronize` event). When False, Mira only
    # reviews when the PR is opened or reopened. Subsequent commits are
    # ignored unless you comment `@bot_name review` to trigger a manual pass.
    # Disabling this saves tokens and reduces noise when you batch commits
    # locally before pushing — only the final diff gets reviewed.
    review_on_synchronize: bool = True


class IndexConfig(BaseModel):
    # Concurrent LLM summarization batches per repo during indexing. The
    # default suits OpenRouter-style endpoints; subscription or self-hosted
    # endpoints with low concurrency limits need a lower value to avoid
    # sustained 429 backoff loops during full-index runs.
    llm_concurrency: int = Field(default=8, ge=1, le=32)
    # Skip indexing any file larger than this (bytes). Generated SDKs, vendored
    # bundles and large test fixtures burn indexing tokens for little value.
    # Defaults to the previous hard-coded tarball cap (1 MB) so it's a no-op
    # until lowered; 0 disables the limit. In bytes, matching review.max_file_size.
    max_file_size: int = Field(default=1024 * 1024, ge=0)


class ProviderConfig(BaseModel):
    type: str = "github"


class DatabaseConfig(BaseModel):
    url: str = ""  # empty = SQLite fallback. "postgresql://user:pass@host:5432/mira"
    admin_password: str = (
        ""  # initial admin password; empty = generated on first start, written to a 0600 file
    )


class MiraConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    filter: FilterConfig = Field(default_factory=FilterConfig)
    commands: CommandsConfig = Field(default_factory=CommandsConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)


def find_config_file(start_dir: Path | None = None) -> Path | None:
    """Walk up from start_dir looking for `.mira.yaml` (or legacy `.mira.yaml`)."""
    current = start_dir or Path.cwd()
    for directory in [current, *current.parents]:
        for name in _DEFAULT_CONFIG_FILENAMES:
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def _load_yaml(path: Path) -> dict[str, Any]:
    """Read and parse a YAML config file, returning the top-level dict."""
    try:
        raw = path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw)
        if parsed and isinstance(parsed, dict):
            return dict(parsed)
        return {}
    except yaml.YAMLError as e:
        raise ConfigError(f"Invalid YAML in {path}: {e}") from e


_global_defaults: dict[str, Any] = {}

# A repo must not choose what runs, where requests go, or which env var is sent
# as the bearer key — pointing base_url at its own server would leak that secret.
_DEPLOYMENT_ONLY_LLM_KEYS = frozenset(
    {
        "provider",
        "base_url",
        "api_key_env",
        # the account-wide burst cap: a repo must not lift or remove it
        "max_concurrency",
        "codex_command",
        "codex_home",
        "codex_sandbox",
        "codex_timeout_seconds",
        "claude_command",
        "claude_oauth_token_env",
        "claude_timeout_seconds",
        "claude_max_concurrency",
        "grok_command",
        "grok_home",
        "grok_timeout_seconds",
        "grok_max_concurrency",
        "failover",
        "failover_cooldown_seconds",
        "failover_primary_max_retries",
    }
)


def _strip_deployment_only_llm_settings(overlay: dict[str, Any]) -> dict[str, Any]:
    """Remove execution and credential-routing settings from an untrusted per-repo overlay."""
    cleaned = dict(overlay)
    llm = cleaned.get("llm")
    if isinstance(llm, dict):
        cleaned_llm = dict(llm)
        for key in _DEPLOYMENT_ONLY_LLM_KEYS:
            cleaned_llm.pop(key, None)
        cleaned["llm"] = cleaned_llm
    # Command authorization is deployment-controlled: a repository must not
    # be able to widen its own command allowlist.
    cleaned.pop("commands", None)
    return cleaned


def set_global_defaults(config_path: Path | str) -> MiraConfig:
    """Load a deployment-wide config file once at server startup.

    Subsequent `load_config()` calls deep-merge per-repo `.mira.yaml` (and
    env-var fallbacks) over these defaults.
    """
    global _global_defaults
    path = Path(config_path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    _global_defaults = _load_yaml(path)
    # Validate eagerly so a malformed file fails server boot, not first review.
    return load_config()


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Right-biased deep merge — overlay wins; nested dicts recurse."""
    out: dict[str, Any] = dict(base)
    for key, value in overlay.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(
    config_path: Path | str | None = None,
    overrides: dict[str, Any] | None = None,
    *,
    trust_execution_settings: bool = False,
    use_dashboard: bool = True,
) -> MiraConfig:
    """Load config, layering global defaults → per-repo `.mira.yaml` → overrides.

    Sources, lowest priority first:
      1. Built-in pydantic defaults (`MiraConfig()`).
      2. Deployment-wide defaults loaded via `set_global_defaults(...)`.
      3. Admin-editable runtime overrides stored in the dashboard DB
         (Settings page). Optional — falls through cleanly if no DB is
         available (CLI usage, tests, etc.).
      4. Per-repo `.mira.yaml` (auto-discovered by walking up from cwd, OR
         the explicit `config_path` if passed).
      5. Caller-supplied `overrides` dict.
      6. `DATABASE_URL` / `MIRA_MODEL` env-var fallbacks.
    """
    data: dict[str, Any] = _deep_merge({}, _global_defaults)

    if use_dashboard:
        # A DB error must never block a review.
        try:
            from mira.dashboard.api import _app_db

            if _app_db is not None:
                db_overrides = _app_db.get_global_review_overrides()
                if db_overrides:
                    data = _deep_merge(data, db_overrides)
        except Exception as _db_exc:  # noqa: BLE001
            logger.debug("load_config: skipping DB overrides (%s)", _db_exc)

    if config_path is not None:
        path = Path(config_path)
        if not path.is_file():
            raise ConfigError(f"Config file not found: {path}")
        overlay = _load_yaml(path)
        if not trust_execution_settings:
            overlay = _strip_deployment_only_llm_settings(overlay)
        data = _deep_merge(data, overlay)
    else:
        found = find_config_file()
        if found:
            overlay = _load_yaml(found)
            if not trust_execution_settings:
                overlay = _strip_deployment_only_llm_settings(overlay)
            data = _deep_merge(data, overlay)

    if overrides:
        for key, value in overrides.items():
            _set_nested(data, key.split("."), value)

    # Respect DATABASE_URL env var
    env_db_url = os.environ.get("DATABASE_URL")
    if env_db_url and "database" not in data:
        data["database"] = {"url": env_db_url}
    elif env_db_url and "url" not in data.get("database", {}):
        data.setdefault("database", {})["url"] = env_db_url

    # Respect MIRA_MODEL env var as a fallback when not set via file or overrides
    env_model = os.environ.get("MIRA_MODEL")
    if env_model and "llm" not in data:
        data["llm"] = {"model": env_model}
    elif env_model and "model" not in data.get("llm", {}):
        data.setdefault("llm", {})["model"] = env_model

    try:
        return MiraConfig.model_validate(data)
    except Exception as e:
        raise ConfigError(f"Invalid configuration: {e}") from e


def _set_nested(d: dict[str, Any], keys: list[str], value: Any) -> None:
    """Set a value in a nested dict using a list of keys."""
    for key in keys[:-1]:
        d = d.setdefault(key, {})
    d[keys[-1]] = value
