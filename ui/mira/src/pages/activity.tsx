import { formatChartDate, formatSeconds, relativeTime } from "@/lib/format-review-time"
import { getLocale, plural as pluralize, t, useI18n } from "@/i18n"
import {
  Activity as ActivityIcon,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronsUpDown,
  ChevronUp,
  ExternalLink,
  RefreshCw,
  Search,
  X,
} from "lucide-react"
import { useEffect, useMemo, useState } from "react"
import { Area, AreaChart, CartesianGrid, XAxis } from "recharts"

import { SkippedWebhooks } from "@/components/dashboard/skipped-webhooks"
import { Badge } from "@/components/ui/badge"
import { ReviewDeliveryBadge, ReviewOutcomeSummary } from "@/components/dashboard/review-outcome"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { GitHubIcon } from "@/components/ui/github-icon"
import {
  type ChartConfig,
  ChartContainer,
  ChartLegend,
  ChartLegendContent,
  ChartTooltip,
  ChartTooltipContent,
} from "@/components/ui/chart"
import { Input } from "@/components/ui/input"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import {
  api,
  type ActivityDetailModel,
  type ActivityEventModel,
  type ActivityReviewModel,
  type PRReplyModel,
} from "@/lib/api"
import { filterWebhookSkips } from "@/lib/webhook-skips"
import { useAsync, useDocumentTitle } from "@/lib/hooks"
import { cn } from "@/lib/utils"

const VIEWS = ["Reviewed PRs", "Skipped webhooks"] as const
const ALL_REPOS = "__all__"
const PAGE_SIZE_OPTIONS = [10, 20, 50, 100]
const LIVE_INTERVAL_SECS = 10

// Subtle inset ring shared by every pill on the page.
const PILL_RING = "ring-1 ring-inset ring-foreground/10"

// Blue highlight applied to a filter control when it's narrowing results.
const ACTIVE_FILTER = "border-blue-500 ring-1 ring-blue-500/30"

// Per-severity color treatment (semantic, not the near-black primary).
const SEVERITY_PILL: Record<string, string> = {
  blocker:
    "border-transparent bg-destructive/10 text-destructive ring-destructive/25",
  warning:
    "border-transparent bg-amber-500/15 text-amber-700 ring-amber-500/30 dark:text-amber-400",
  suggestion:
    "border-transparent bg-sky-500/15 text-sky-700 ring-sky-500/30 dark:text-sky-400",
}

// "Last reviewed within" windows for the recency filter.
const TIME_WINDOWS = [
  { value: "any", label: "Any time", seconds: 0 },
  { value: "1h", label: "Last hour", seconds: 3600 },
  { value: "12h", label: "Last 12 hours", seconds: 12 * 3600 },
  { value: "24h", label: "Last 24 hours", seconds: 24 * 3600 },
  { value: "7d", label: "Last 7 days", seconds: 7 * 86400 },
  { value: "30d", label: "Last 30 days", seconds: 30 * 86400 },
]

// ── PR grouping ──────────────────────────────────────────────────────────
// review_events stores one row per review *pass*; a PR is typically reviewed
// several times as commits land. We collapse passes into one PR row, keeping
// the individual reviews to render as a timeline in the detail panel.

type PRGroup = {
  key: string
  owner: string
  repo: string
  pr_number: number
  pr_title: string
  pr_url: string
  author_username: string
  author_avatar_url: string
  reviews: ActivityEventModel[] // newest first
  latest: ActivityEventModel
  reviewCount: number
  firstReviewedAt: number
  lastReviewedAt: number
  categories: string // union across passes
  totalComments: number // summed across passes
  totalBlockers: number
  totalWarnings: number
  totalSuggestions: number
  totalTokens: number
  totalDurationMs: number
}

function groupByPR(events: ActivityEventModel[]): PRGroup[] {
  const map = new Map<string, ActivityEventModel[]>()
  for (const e of events) {
    // Canonical key — never key off pr_url, which can be an empty string for
    // some events and a real URL for others on the same PR (the `||` footgun
    // would split one PR's history into two groups).
    const key = `${e.owner}/${e.repo}#${e.pr_number}`
    const arr = map.get(key)
    if (arr) arr.push(e)
    else map.set(key, [e])
  }
  const groups: PRGroup[] = []
  for (const [key, evs] of map) {
    const reviews = [...evs].sort((a, b) => b.created_at - a.created_at)
    const latest = reviews[0]
    const cats = new Set<string>()
    let totalComments = 0
    let totalBlockers = 0
    let totalWarnings = 0
    let totalSuggestions = 0
    let totalTokens = 0
    let totalDurationMs = 0
    for (const r of reviews) {
      splitCategories(r.categories).forEach((c) => cats.add(c))
      totalComments += r.comments_posted
      totalBlockers += r.blockers
      totalWarnings += r.warnings
      totalSuggestions += r.suggestions
      totalTokens += r.tokens_used
      totalDurationMs += r.duration_ms
    }
    groups.push({
      key,
      owner: latest.owner,
      repo: latest.repo,
      pr_number: latest.pr_number,
      pr_title: latest.pr_title,
      pr_url: latest.pr_url,
      author_username: latest.author_username,
      author_avatar_url: latest.author_avatar_url,
      reviews,
      latest,
      reviewCount: reviews.length,
      firstReviewedAt: reviews[reviews.length - 1].created_at,
      lastReviewedAt: latest.created_at,
      categories: Array.from(cats).sort().join(", "),
      totalComments,
      totalBlockers,
      totalWarnings,
      totalSuggestions,
      totalTokens,
      totalDurationMs,
    })
  }
  return groups
}

type SortKey =
  | "repo"
  | "pr_number"
  | "reviews"
  | "last_reviewed"
  | "comments"
  | "severity"
type SortDir = "asc" | "desc"

// Rank by severity: blockers dominate, then warnings, then suggestions.
function severityWeight(c: { blockers: number; warnings: number; suggestions: number }) {
  return c.blockers * 1_000_000 + c.warnings * 1_000 + c.suggestions
}

// Table columns are PR-level aggregates (cumulative across passes), matching
// the detail panel's summary.
function prSortValue(g: PRGroup, key: SortKey): string | number {
  switch (key) {
    case "repo":
      return `${g.owner}/${g.repo}`.toLowerCase()
    case "pr_number":
      return g.pr_number
    case "reviews":
      return g.reviewCount
    case "last_reviewed":
      return g.lastReviewedAt
    case "comments":
      return g.totalComments
    case "severity":
      return severityWeight({
        blockers: g.totalBlockers,
        warnings: g.totalWarnings,
        suggestions: g.totalSuggestions,
      })
  }
}

function formatTimestamp(epochSeconds: number) {
  return new Date(epochSeconds * 1000).toLocaleString(getLocale())
}

function splitCategories(categories: string): string[] {
  return categories
    .split(",")
    .map((c) => c.trim())
    .filter(Boolean)
}

function AuthorAvatar({
  username,
  avatarUrl,
  className,
}: {
  username: string
  avatarUrl?: string
  className?: string
}) {
  const initial = (username || "?").charAt(0).toUpperCase()
  return (
    <span
      title={username || undefined}
      className={cn(
        "inline-flex h-6 w-6 shrink-0 items-center justify-center overflow-hidden rounded-full bg-muted text-[10px] font-medium text-muted-foreground ring-1 ring-foreground/10",
        className,
      )}
    >
      {avatarUrl ? (
        <img src={avatarUrl} alt={username} className="h-full w-full object-cover" />
      ) : (
        initial
      )}
    </span>
  )
}

// Mira's identity mark — mirrors AuthorAvatar so a review pass is visually
// distinct from a human reply in the timeline.
function MiraMark({ className }: { className?: string }) {
  return (
    <span
      title="Mira"
      className={cn(
        "inline-flex h-5 w-5 shrink-0 items-center justify-center overflow-hidden rounded-full bg-primary/10 ring-1 ring-primary/20",
        className,
      )}
    >
      <img src="/logo.png" alt="Mira" className="hidden h-3.5 w-3.5 dark:block" />
      <img src="/logo-light.png" alt="Mira" className="h-3.5 w-3.5 dark:hidden" />
    </span>
  )
}

function SeverityBadges({
  counts,
}: {
  counts: { blockers: number; warnings: number; suggestions: number }
}) {
  const parts: { label: string; kind: keyof typeof SEVERITY_PILL }[] = []
  if (counts.blockers > 0) parts.push({ label: pluralize("{count} blocker", "{count} blockers", counts.blockers), kind: "blocker" })
  if (counts.warnings > 0) parts.push({ label: pluralize("{count} warning", "{count} warnings", counts.warnings), kind: "warning" })
  if (counts.suggestions > 0) parts.push({ label: pluralize("{count} suggestion", "{count} suggestions", counts.suggestions), kind: "suggestion" })
  if (parts.length === 0) return <span className="text-muted-foreground">—</span>
  return (
    <div className="flex flex-wrap gap-1">
      {parts.map((p) => (
        <Badge key={p.label} className={cn(PILL_RING, SEVERITY_PILL[p.kind])}>
          {p.label}
        </Badge>
      ))}
    </div>
  )
}

export function ActivityPage() {
  useI18n()
  const chartConfig = {
    reviews: { label: t("Reviews"), color: "var(--chart-1)" },
    comments: { label: t("Issues"), color: "var(--chart-2)" },
  } satisfies ChartConfig
  useDocumentTitle(t("Activity"))

  const [view, setView] = useState<(typeof VIEWS)[number]>("Reviewed PRs")
  const skipped = view === "Skipped webhooks"
  const [period, setPeriod] = useState<"day" | "week" | "month">("day")
  const [search, setSearch] = useState("")
  const [debouncedSearch, setDebouncedSearch] = useState("")
  const [repo, setRepo] = useState<string>(ALL_REPOS)
  const [windowSel, setWindowSel] = useState<string>("any")
  const [refreshKey, setRefreshKey] = useState(0)
  const [live, setLive] = useState(false)
  const [countdown, setCountdown] = useState(LIVE_INTERVAL_SECS)
  const [wasTicking, setWasTicking] = useState(false)
  const [page, setPage] = useState(0)
  const [pageSize, setPageSize] = useState(20)
  // `selected` holds the PR being shown; `panelOpen` drives the slide
  // animation. We keep `selected` set during the close transition so the
  // content doesn't vanish before the panel finishes sliding out.
  const [selected, setSelected] = useState<PRGroup | null>(null)
  const [panelOpen, setPanelOpen] = useState(false)

  const openDetail = (g: PRGroup) => {
    setSelected(g)
    setPanelOpen(true)
  }
  const closeDetail = () => setPanelOpen(false)

  // Debounce the search input so typing doesn't refetch per keystroke.
  useEffect(() => {
    const t = setTimeout(() => setDebouncedSearch(search), 250)
    return () => clearTimeout(t)
  }, [search])

  // Close the detail panel on Escape, like a native dialog.
  useEffect(() => {
    if (!panelOpen) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeDetail()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [panelOpen])

  // Live mode: tick a 1s countdown; when it hits zero, refetch and reset.
  // Pause while a detail panel is open so the table doesn't shift underneath.
  const ticking = live && !panelOpen
  if (ticking !== wasTicking) {
    setWasTicking(ticking)
    if (ticking) setCountdown(LIVE_INTERVAL_SECS)
  }
  useEffect(() => {
    if (!ticking) return
    const id = setInterval(() => {
      setCountdown((c) => {
        if (c <= 1) {
          setRefreshKey((k) => k + 1)
          return LIVE_INTERVAL_SECS
        }
        return c - 1
      })
    }, 1000)
    return () => clearInterval(id)
  }, [ticking])

  const { data: timeseries, loading: chartLoading } = useAsync(
    () => (skipped ? Promise.resolve(null) : api.getTimeseries(period)),
    [skipped, period, refreshKey],
  )

  const reviews = useAsync(
    () => {
      if (skipped) return Promise.resolve(null)
      return api.listActivity({
        limit: 1000,
        q: debouncedSearch || undefined,
        repo: repo === ALL_REPOS ? undefined : repo,
      })
    },
    [skipped, debouncedSearch, repo, refreshKey],
  )
  const webhooks = useAsync(
    () => (skipped ? api.listSkippedWebhooks() : Promise.resolve(null)),
    [skipped, refreshKey],
  )
  const { loading, error } = skipped ? webhooks : reviews
  const activity = reviews.data

  // Full per-PR detail (reviews + comments + files + replies) for the panel.
  const { data: detail, loading: detailLoading } = useAsync(
    () =>
      selected
        ? api.getActivityDetail(selected.owner, selected.repo, selected.pr_number)
        : Promise.resolve(null),
    [selected?.owner, selected?.repo, selected?.pr_number],
  )

  const events = useMemo(() => activity?.events ?? [], [activity?.events])
  // Keep the repo list stable across searches: prefer the unfiltered list.
  const repos = useMemo(() => {
    const slugs = skipped
      ? webhooks.data?.map((row) => row.repository)
      : activity?.repos
    const options = new Set(slugs)
    if (repo !== ALL_REPOS) options.add(repo)
    return [...options].sort()
  }, [skipped, webhooks.data, activity?.repos, repo])

  const seconds = TIME_WINDOWS.find((w) => w.value === windowSel)?.seconds
  // eslint-disable-next-line react-hooks/purity -- a relative window is measured at render
  const cutoff = seconds ? Math.floor(Date.now() / 1000) - seconds : 0
  const skips = useMemo(() => {
    return filterWebhookSkips(
      webhooks.data ?? [],
      debouncedSearch,
      repo === ALL_REPOS ? "" : repo,
      cutoff,
    )
  }, [webhooks.data, debouncedSearch, repo, cutoff])

  const prs = useMemo(() => groupByPR(events), [events])

  // Recency filter on "last reviewed".
  const windowFilteredPRs = useMemo(() => {
    return cutoff ? prs.filter((g) => g.lastReviewedAt >= cutoff) : prs
  }, [prs, cutoff])

  // Client-side sort over the grouped PRs. Default: most recently reviewed.
  const [sort, setSort] = useState<{ key: SortKey; dir: SortDir }>({
    key: "last_reviewed",
    dir: "desc",
  })

  const sortedPRs = useMemo(() => {
    const dir = sort.dir === "asc" ? 1 : -1
    return [...windowFilteredPRs].sort((a, b) => {
      const av = prSortValue(a, sort.key)
      const bv = prSortValue(b, sort.key)
      if (av < bv) return -1 * dir
      if (av > bv) return 1 * dir
      return 0
    })
  }, [windowFilteredPRs, sort])

  const toggleSort = (key: SortKey) =>
    setSort((s) =>
      s.key === key
        ? { key, dir: s.dir === "asc" ? "desc" : "asc" }
        : // Text sorts ascending first; numbers/dates descending first.
          { key, dir: key === "repo" ? "asc" : "desc" },
    )

  // Pagination. Reset to the first page whenever the result set changes shape.
  const pageKey = JSON.stringify([
    skipped,
    debouncedSearch,
    repo,
    windowSel,
    sort.key,
    sort.dir,
    pageSize,
  ])
  const [prevPageKey, setPrevPageKey] = useState(pageKey)
  if (prevPageKey !== pageKey) {
    setPrevPageKey(pageKey)
    setPage(0)
  }

  const total = skipped ? skips.length : sortedPRs.length
  const totalPages = Math.max(1, Math.ceil(total / pageSize))
  const safePage = Math.min(page, totalPages - 1)
  const offset = safePage * pageSize
  const rangeStart = total === 0 ? 0 : offset + 1
  const rangeEnd = Math.min(total, offset + pageSize)
  const pagedPRs = sortedPRs.slice(offset, rangeEnd)

  const hasFilters = debouncedSearch || repo !== ALL_REPOS || windowSel !== "any"
  const emptyMessage = skipped
    ? t("No skipped webhooks recorded yet.")
    : t("Mira hasn't reviewed any PRs yet.")
  const noMatches = skipped
    ? t("No skipped webhooks match your filters.")
    : t("No PRs match your filters.")

  const refresh = () => setRefreshKey((k) => k + 1)

  return (
    // Fill the viewport below the top nav (h-12 = 3rem) and clip, so only the
    // table body scrolls rather than the whole page. h-full won't resolve here
    // because the layout's <main> height comes from flex-grow under a
    // min-h-svh wrapper (no definite height for a percentage child).
    <div className="flex h-[calc(100svh-3rem)] flex-col gap-4 overflow-hidden p-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-2xl font-semibold tracking-tight">{t("Activity")}</h1>
            <div className="flex gap-1 rounded-lg bg-muted p-1" role="group" aria-label={t("Activity view")}>
              {VIEWS.map((label) => (
                <Button
                  key={label}
                  size="sm"
                  variant={view === label ? "default" : "ghost"}
                  aria-pressed={view === label}
                  onClick={() => {
                    closeDetail()
                    setView(label)
                  }}
                >
                  {t(label)}
                </Button>
              ))}
            </div>
          </div>
          <p className="text-sm text-muted-foreground">
            {skipped
              ? t("The latest 500 skipped webhooks and the filters that stopped them.")
              : t("Every PR Mira has reviewed, across all repositories.")}
          </p>
        </div>
        <div className="flex gap-1" hidden={skipped}>
          {(["day", "week", "month"] as const).map((p) => (
            <button
              key={p}
              onClick={() => setPeriod(p)}
              className={`inline-flex h-8 items-center rounded-md border px-3 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${
                period === p
                  ? "border-primary bg-primary/10 text-primary"
                  : "border-input bg-background text-muted-foreground hover:bg-accent hover:text-accent-foreground"
              }`}
            >
              {p === "day" ? t("Daily") : p === "week" ? t("Weekly") : t("Monthly")}
            </button>
          ))}
        </div>
      </div>

      {/* Top graph: reviews + issues found over time */}
      <Card className="shrink-0" hidden={skipped}>
        <CardContent className="pt-6">
          {chartLoading ? (
            <Skeleton className="h-[160px] w-full" />
          ) : timeseries && timeseries.length > 0 ? (
            <ChartContainer config={chartConfig} className="h-[160px] w-full">
              <AreaChart data={timeseries} margin={{ left: 4, right: 4, top: 4 }}>
                <defs>
                  <linearGradient id="fillReviews" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="var(--color-reviews)" stopOpacity={0.4} />
                    <stop offset="95%" stopColor="var(--color-reviews)" stopOpacity={0.05} />
                  </linearGradient>
                  <linearGradient id="fillComments" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="var(--color-comments)" stopOpacity={0.4} />
                    <stop offset="95%" stopColor="var(--color-comments)" stopOpacity={0.05} />
                  </linearGradient>
                </defs>
                <CartesianGrid vertical={false} />
                <XAxis
                  dataKey="date"
                  tickLine={false}
                  axisLine={false}
                  tickMargin={8}
                  tickFormatter={formatChartDate}
                />
                <ChartTooltip content={<ChartTooltipContent />} />
                <Area
                  type="monotone"
                  dataKey="reviews"
                  stroke="var(--color-reviews)"
                  fill="url(#fillReviews)"
                  strokeWidth={2}
                />
                <Area
                  type="monotone"
                  dataKey="comments"
                  stroke="var(--color-comments)"
                  fill="url(#fillComments)"
                  strokeWidth={2}
                />
                <ChartLegend content={<ChartLegendContent />} />
              </AreaChart>
            </ChartContainer>
          ) : (
            <div className="flex h-[160px] items-center justify-center text-sm text-muted-foreground">
              {t("No review activity yet.")}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Controls: search, recency filter, repo filter, refresh, live */}
      <div className="flex shrink-0 flex-col gap-2 lg:flex-row lg:items-center">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
          <Input
            aria-label={t("Search activity")}
            placeholder={skipped
              ? t("Search PRs, repos, events, filters, or reasons…")
              : t("Search by PR title, number, repo, or category…")}
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className={cn("pl-8", search && ACTIVE_FILTER)}
          />
        </div>
        <Select value={windowSel} onValueChange={setWindowSel}>
          <SelectTrigger className={cn("lg:w-44", windowSel !== "any" && ACTIVE_FILTER)}>
            <SelectValue placeholder={t("Any time")} />
          </SelectTrigger>
          <SelectContent>
            {TIME_WINDOWS.map((w) => (
              <SelectItem key={w.value} value={w.value}>
                {t(w.label)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Select value={repo} onValueChange={setRepo}>
          <SelectTrigger className={cn("lg:w-56", repo !== ALL_REPOS && ACTIVE_FILTER)}>
            <SelectValue placeholder={t("All repos")} />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={ALL_REPOS}>{t("All repos")}</SelectItem>
            {repos.map((r) => (
              <SelectItem key={r} value={r}>
                {r}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Button
          variant="outline"
          size="sm"
          onClick={refresh}
          disabled={loading}
          title={t("Refresh")}
          aria-label={t("Refresh activity")}
        >
          <RefreshCw className={cn("h-4 w-4", loading && "animate-spin")} />
          {t("Refresh")}
        </Button>
        <Button
          variant={live ? "default" : "outline"}
          size="sm"
          onClick={() => setLive((v) => !v)}
          title={live ? t("Live — auto-refreshing") : t("Enable live auto-refresh")}
          aria-label={live ? t("Disable live auto-refresh") : t("Enable live auto-refresh")}
          aria-pressed={live}
        >
          <span
            className={cn(
              "h-2 w-2 rounded-full",
              live ? "animate-pulse bg-green-500" : "bg-muted-foreground",
            )}
          />
          {live ? (
            <span>
              {t("Live ·")}{" "}
              <span className="inline-block w-[2ch] text-right tabular-nums">
                {countdown}
              </span>
              {t("s")}
            </span>
          ) : (
            t("Live")
          )}
        </Button>
      </div>

      {/* Only the table scrolls; pagination stays pinned. */}
      <Card className="flex min-h-0 flex-1 flex-col overflow-hidden py-0">
        {loading ? (
          <div className="flex flex-1 items-center justify-center text-sm text-muted-foreground">
            {t("Loading…")}
          </div>
        ) : error ? (
          <div className="flex flex-1 items-center justify-center p-12 text-center text-sm text-destructive">
            {t("Couldn't load activity:")} {error}
          </div>
        ) : total === 0 ? (
          <div className="flex flex-1 flex-col items-center justify-center gap-2 p-12 text-center">
            <ActivityIcon className="h-8 w-8 text-muted-foreground" />
            <p className="text-sm text-muted-foreground">
              {hasFilters ? noMatches : emptyMessage}
            </p>
          </div>
        ) : (
          <>
            {skipped ? (
              <SkippedWebhooks rows={skips.slice(offset, rangeEnd)} />
            ) : (
              <Table containerClassName="themed-scrollbar min-h-0 flex-1 overflow-auto">
                <TableHeader className="sticky top-0 z-10 bg-background shadow-[0_1px_0_0_var(--border)]">
                  <TableRow>
                    <SortHead label={t("Repo")} sortKey="repo" sort={sort} onSort={toggleSort} />
                    <TableHead>{t("Author")}</TableHead>
                    <SortHead label="PR" sortKey="pr_number" sort={sort} onSort={toggleSort} />
                    <SortHead label={t("Reviews")} sortKey="reviews" sort={sort} onSort={toggleSort} />
                    <SortHead label={t("Last reviewed")} sortKey="last_reviewed" sort={sort} onSort={toggleSort} />
                    <SortHead label={t("Findings")} sortKey="comments" sort={sort} onSort={toggleSort} />
                    <SortHead label={t("Severity")} sortKey="severity" sort={sort} onSort={toggleSort} />
                    <TableHead>{t("Categories")}</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {pagedPRs.map((g) => (
                    <TableRow
                      key={g.key}
                      data-active={panelOpen && selected?.key === g.key}
                      className="cursor-pointer data-[active=true]:bg-muted/60"
                      onClick={() => openDetail(g)}
                    >
                      <TableCell className="whitespace-nowrap font-mono text-xs text-muted-foreground">
                        {g.owner}/{g.repo}
                      </TableCell>
                      <TableCell>
                        <div className="flex items-center gap-2">
                          <AuthorAvatar
                            username={g.author_username}
                            avatarUrl={g.author_avatar_url}
                            className="h-5 w-5"
                          />
                          <span className="truncate text-xs text-muted-foreground">
                            {g.author_username || "—"}
                          </span>
                        </div>
                      </TableCell>
                      <TableCell className="max-w-xs">
                        <div className="flex items-center gap-2">
                          <GitHubIcon className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                          <span className="font-medium">#{g.pr_number}</span>
                          <span className="truncate text-muted-foreground">
                            {g.pr_title}
                          </span>
                        </div>
                        <div className="mt-1 flex flex-wrap gap-1">
                          <ReviewDeliveryBadge outcome={g.latest.outcome} />
                          {g.latest.outcome &&
                            g.latest.outcome.coverage !== "complete" && (
                              <Badge
                                variant={
                                  g.latest.outcome.coverage === "failed"
                                    ? "destructive"
                                    : "outline"
                                }
                              >
                                {t(`Review ${g.latest.outcome.coverage}`)}
                              </Badge>
                            )}
                        </div>
                      </TableCell>
                      <TableCell className="tabular-nums">
                        {g.reviewCount}
                      </TableCell>
                      <TableCell className="whitespace-nowrap text-muted-foreground">
                        {relativeTime(g.lastReviewedAt)}
                      </TableCell>
                      <TableCell className="tabular-nums">
                        {g.totalComments}
                      </TableCell>
                      <TableCell>
                        <SeverityBadges
                          counts={{
                            blockers: g.totalBlockers,
                            warnings: g.totalWarnings,
                            suggestions: g.totalSuggestions,
                          }}
                        />
                      </TableCell>
                      <TableCell>
                        <div className="flex flex-wrap gap-1">
                          {splitCategories(g.categories).map((c) => (
                            <Badge key={c} variant="secondary" className={PILL_RING}>
                              {t(c)}
                            </Badge>
                          ))}
                        </div>
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}

            {/* Pagination, pinned under the scrolling table */}
            <div className="flex shrink-0 items-center justify-between gap-2 border-t px-4 py-2 text-xs text-muted-foreground">
              <div className="flex items-center gap-3">
                <span>
                  {t(skipped ? "{start}–{end} of {total} webhooks" : "{start}–{end} of {total} PRs", { start: rangeStart, end: rangeEnd, total })}
                </span>
                <div className="flex items-center gap-1.5">
                  <span>{t("Rows:")}</span>
                  <Select
                    value={String(pageSize)}
                    onValueChange={(v) => setPageSize(Number(v))}
                  >
                    <SelectTrigger className="h-7 w-[4.25rem] text-xs">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {PAGE_SIZE_OPTIONS.map((n) => (
                        <SelectItem key={n} value={String(n)}>
                          {n}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <span className="tabular-nums">
                  {t("Page")} {safePage + 1} / {totalPages}
                </span>
                <Button
                  variant="outline"
                  size="icon-sm"
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                  disabled={safePage === 0}
                  aria-label={t("Previous page")}
                >
                  <ChevronLeft />
                </Button>
                <Button
                  variant="outline"
                  size="icon-sm"
                  onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                  disabled={safePage >= totalPages - 1}
                  aria-label={t("Next page")}
                >
                  <ChevronRight />
                </Button>
              </div>
            </div>
          </>
        )}
      </Card>

      {/* Detail panel — a custom right-anchored drawer. No dimming/blur
          overlay; it sits below the top nav (top-12) and covers down to the
          bottom edge, leaving the rest of the screen visible and usable. */}
      <div
        aria-hidden={!panelOpen}
        className={cn(
          "fixed right-0 top-12 bottom-0 z-30 flex w-full max-w-[640px] flex-col border-l bg-background shadow-2xl transition-transform duration-300 ease-in-out",
          panelOpen ? "translate-x-0" : "pointer-events-none translate-x-full",
        )}
      >
        {selected && (
          <>
            <div className="flex items-start justify-between gap-3 border-b p-6">
              <div className="min-w-0 space-y-1">
                <div className="flex items-center gap-2">
                  <GitHubIcon className="h-4 w-4 shrink-0 text-muted-foreground" />
                  <h2 className="min-w-0 flex-1 truncate text-sm font-medium">
                    #{selected.pr_number} {selected.pr_title}
                  </h2>
                  <a
                    href={selected.pr_url}
                    target="_blank"
                    rel="noreferrer"
                    aria-label={t("Open PR on GitHub")}
                    title={t("Open PR on GitHub")}
                    className="shrink-0 text-muted-foreground transition-colors hover:text-foreground"
                  >
                    <ExternalLink className="h-4 w-4" />
                  </a>
                </div>
                <div className="flex items-center gap-2 text-xs text-muted-foreground">
                  <AuthorAvatar
                    username={selected.author_username}
                    avatarUrl={selected.author_avatar_url}
                    className="h-5 w-5"
                  />
                  {selected.author_username && (
                    <span className="font-medium text-foreground">
                      {selected.author_username}
                    </span>
                  )}
                  <span>
                    {selected.owner}/{selected.repo} ·{" "}
                    {t("{reviews} · last {time}", {
                      reviews: pluralize("{count} review", "{count} reviews", selected.reviewCount),
                      time: relativeTime(selected.lastReviewedAt),
                    })}
                  </span>
                </div>
              </div>
              <Button
                variant="ghost"
                size="icon-sm"
                onClick={closeDetail}
                aria-label={t("Close")}
              >
                <X />
              </Button>
            </div>

            <div className="themed-scrollbar flex-1 space-y-6 overflow-y-auto p-6">
              {/* Summary — findings + totals across all review passes */}
              <div>
                <h3 className="mb-2 text-xs font-medium uppercase text-muted-foreground">
                  {t("Findings")}
                </h3>
                <SeverityBadges
                  counts={{
                    blockers: selected.totalBlockers,
                    warnings: selected.totalWarnings,
                    suggestions: selected.totalSuggestions,
                  }}
                />
              </div>

              <dl className="grid grid-cols-2 gap-x-4 gap-y-3">
                <Stat label={t("Reviews")} value={selected.reviewCount} />
                <Stat label={t("Recorded findings")} value={selected.totalComments} />
                <Stat label={t("Files reviewed")} value={selected.latest.files_reviewed} />
                <Stat label={t("Lines changed")} value={selected.latest.lines_changed.toLocaleString(getLocale())} />
                <Stat label={t("Tokens used")} value={selected.totalTokens.toLocaleString(getLocale())} />
                <Stat label={t("Total time")} value={formatSeconds(selected.totalDurationMs / 1000)} />
              </dl>

              {splitCategories(selected.categories).length > 0 && (
                <div>
                  <h3 className="mb-2 text-xs font-medium uppercase text-muted-foreground">
                    {t("Categories")}
                  </h3>
                  <div className="flex flex-wrap gap-1">
                    {splitCategories(selected.categories).map((c) => (
                      <Badge key={c} variant="secondary" className={PILL_RING}>
                        {t(c)}
                      </Badge>
                    ))}
                  </div>
                </div>
              )}

              {/* Conversation timeline — review passes + human replies */}
              <div>
                <h3 className="mb-4 text-xs font-medium uppercase text-muted-foreground">
                  {t("Timeline")}
                </h3>
                {(() => {
                  const matched =
                    detail &&
                    detail.owner === selected.owner &&
                    detail.pr_number === selected.pr_number &&
                    detail.repo === selected.repo
                      ? detail
                      : null
                  if (!matched) {
                    return (
                      <div className="text-xs text-muted-foreground">
                        {detailLoading ? t("Loading timeline…") : t("No timeline recorded.")}
                      </div>
                    )
                  }
                  return <ConversationTimeline detail={matched} />
                })()}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  )
}

// Per-severity dot color for individual comments in the timeline.
const SEV_DOT: Record<string, string> = {
  blocker: "bg-destructive",
  warning: "bg-amber-500",
  suggestion: "bg-sky-500",
  nitpick: "bg-sky-500",
}

// Map of github_comment_id -> human replies to that exact Mira comment.
type RepliesByComment = Map<number, PRReplyModel[]>
type ReviewThread = {
  review: ActivityReviewModel
  repliesByComment: RepliesByComment
  looseReplies: PRReplyModel[] // replies not tied to a specific comment
}

// The timeline as threads — one node per review pass. Human replies are
// nested under the exact Mira comment they answer (matched by
// in_reply_to_id → comment.github_comment_id, GitHub-style). Replies we can't
// tie to a comment fall back to the pass they most likely belong to.
function ConversationTimeline({ detail }: { detail: ActivityDetailModel }) {
  const threads: ReviewThread[] = useMemo(() => {
    // Which review pass owns each comment id.
    const reviewIdForComment = new Map<number, number>()
    for (const r of detail.reviews) {
      for (const c of r.comments) {
        if (c.github_comment_id) reviewIdForComment.set(c.github_comment_id, r.id)
      }
    }

    const byComment: RepliesByComment = new Map()
    const looseByReview = new Map<number, PRReplyModel[]>()
    const passesAsc = [...detail.reviews].sort((a, b) => a.created_at - b.created_at)

    for (const reply of detail.replies) {
      const owns =
        reply.in_reply_to_id && reviewIdForComment.has(reply.in_reply_to_id)
      if (owns) {
        const arr = byComment.get(reply.in_reply_to_id) ?? []
        arr.push(reply)
        byComment.set(reply.in_reply_to_id, arr)
      } else if (passesAsc.length > 0) {
        // Fallback: attach to the latest pass that precedes the reply.
        let target = passesAsc[0]
        for (const p of passesAsc) {
          if (p.created_at <= reply.created_at) target = p
          else break
        }
        const arr = looseByReview.get(target.id) ?? []
        arr.push(reply)
        looseByReview.set(target.id, arr)
      }
    }

    for (const arr of byComment.values()) arr.sort((a, b) => a.created_at - b.created_at)

    return [...detail.reviews]
      .sort((a, b) => b.created_at - a.created_at)
      .map((review) => ({
        review,
        repliesByComment: byComment,
        looseReplies: (looseByReview.get(review.id) ?? []).sort(
          (a, b) => a.created_at - b.created_at,
        ),
      }))
  }, [detail])

  if (threads.length === 0) {
    return <div className="text-xs text-muted-foreground">{t("No activity recorded.")}</div>
  }

  return (
    <ol>
      {threads.map((t, i) => {
        const last = i === threads.length - 1
        return (
          <li key={t.review.id} className="flex gap-3">
            <div className="flex flex-col items-center">
              <span className="mt-1 h-2.5 w-2.5 shrink-0 rounded-full bg-primary ring-4 ring-background" />
              {!last && <span className="w-px grow bg-border" />}
            </div>
            <div className={cn("flex-1", last ? "pb-1" : "pb-8")}>
              <ReviewEntry review={t.review} repliesByComment={t.repliesByComment} />
              {t.looseReplies.length > 0 && (
                <div className="mt-3 space-y-2">
                  {t.looseReplies.map((r) => (
                    <ReplyEntry key={r.id} reply={r} />
                  ))}
                </div>
              )}
            </div>
          </li>
        )
      })}
    </ol>
  )
}

function ReviewEntry({
  review,
  repliesByComment,
}: {
  review: ActivityReviewModel
  repliesByComment?: RepliesByComment
}) {
  return (
    <>
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <MiraMark />
          <span className="truncate text-sm font-medium">
            {pluralize("Mira reviewed {count} file", "Mira reviewed {count} files", review.files_reviewed)}
          </span>
        </div>
        <span
          className="shrink-0 text-xs text-muted-foreground"
          title={formatTimestamp(review.created_at)}
        >
          {relativeTime(review.created_at)}
        </span>
      </div>

      <div className="mt-2">
        <SeverityBadges counts={review} />
      </div>

      <ReviewOutcomeSummary outcome={review.outcome} />

      {review.comments.length > 0 && (
        <ul className="mt-3 space-y-3" aria-label={t("Recorded findings")}>
          {review.comments.map((c) => (
            <li key={c.id} className="min-w-0">
              <div className="flex items-center gap-2">
                <span
                  className={cn(
                    "h-1.5 w-1.5 shrink-0 rounded-full",
                    SEV_DOT[c.severity?.toLowerCase()] ?? "bg-muted-foreground",
                  )}
                />
                <span className="min-w-0 truncate font-mono text-[11px] text-muted-foreground">
                  {c.path}
                  {c.line ? `:${c.line}` : ""}
                </span>
              </div>
              {c.title && (
                <div className="mt-0.5 pl-[0.875rem] text-xs font-medium">{c.title}</div>
              )}
              {c.body && (
                <div className="mt-0.5 pl-[0.875rem] whitespace-pre-wrap text-xs text-muted-foreground">
                  {c.body}
                </div>
              )}
              {/* Human replies threaded under this exact comment. */}
              {(() => {
                const reps = c.github_comment_id
                  ? repliesByComment?.get(c.github_comment_id)
                  : undefined
                if (!reps || reps.length === 0) return null
                return (
                  <div className="mt-2 space-y-2 pl-[0.875rem]">
                    {reps.map((r) => (
                      <ReplyEntry key={r.id} reply={r} />
                    ))}
                  </div>
                )
              })()}
            </li>
          ))}
        </ul>
      )}

      {review.reviewed_paths.length > 0 && (
        <details className="mt-2">
          <summary className="cursor-pointer text-xs text-muted-foreground">
            {pluralize("{count} file reviewed", "{count} files reviewed", review.reviewed_paths.length)}
          </summary>
          <div className="mt-1 flex flex-wrap gap-1">
            {review.reviewed_paths.map((p) => (
              <span
                key={p}
                className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground"
              >
                {p}
              </span>
            ))}
          </div>
        </details>
      )}

      <div className="mt-2 text-xs text-muted-foreground">
        {pluralize("{count} recorded finding", "{count} recorded findings", review.comments_posted)} · {pluralize("{count} line", "{count} lines", review.lines_changed)} ·{" "}
        {pluralize("{count} token", "{count} tokens", review.tokens_used)} · {formatSeconds(review.duration_ms / 1000)}
      </div>
    </>
  )
}

// A human reply, styled as a tinted message bubble so it's clearly distinct
// from Mira's review entries on the timeline.
function ReplyEntry({ reply }: { reply: PRReplyModel }) {
  return (
    <div className="rounded-lg bg-muted/60 p-2.5">
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <AuthorAvatar
            username={reply.author}
            avatarUrl={reply.author_avatar_url}
            className="h-5 w-5"
          />
          <span className="truncate text-sm font-medium">
            {reply.author || t("Someone")}
          </span>
          <span className="shrink-0 text-xs text-muted-foreground">{t("replied")}</span>
        </div>
        <span
          className="shrink-0 text-xs text-muted-foreground"
          title={formatTimestamp(reply.created_at)}
        >
          {relativeTime(reply.created_at)}
        </span>
      </div>
      {reply.comment_path && (
        <div className="mt-1 truncate font-mono text-[11px] text-muted-foreground">
          {reply.comment_path}
          {reply.comment_line ? `:${reply.comment_line}` : ""}
        </div>
      )}
      {reply.body && (
        <div className="mt-1 whitespace-pre-wrap text-xs">{reply.body}</div>
      )}
    </div>
  )
}

function SortHead({
  label,
  sortKey,
  sort,
  onSort,
  align = "left",
}: {
  label: string
  sortKey: SortKey
  sort: { key: SortKey; dir: SortDir }
  onSort: (key: SortKey) => void
  align?: "left" | "right"
}) {
  const active = sort.key === sortKey
  const Icon = active ? (sort.dir === "asc" ? ChevronUp : ChevronDown) : ChevronsUpDown
  return (
    <TableHead className={align === "right" ? "text-right" : undefined}>
      <button
        type="button"
        onClick={() => onSort(sortKey)}
        aria-label={t("Sort by {label}", { label })}
        className={cn(
          "inline-flex items-center gap-1 transition-colors hover:text-foreground",
          align === "right" && "flex-row-reverse",
          active ? "text-foreground" : "text-muted-foreground",
        )}
      >
        {label}
        <Icon
          className={cn(
            "h-3.5 w-3.5",
            active ? "text-foreground" : "text-muted-foreground/50",
          )}
        />
      </button>
    </TableHead>
  )
}

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div>
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="text-sm font-medium tabular-nums">{value}</dd>
    </div>
  )
}
