import { ArrowDown, ArrowUp, Info, RefreshCw, Search } from "lucide-react"
import { type ReactNode, useState } from "react"
import { useNavigate } from "react-router"
import { BarGauge } from "@/components/dashboard/bar-gauge"
import { Avatar, AvatarFallback, AvatarImage } from "@/components/ui/avatar"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { DataTable, DataTablePagination } from "@/components/ui/data-table"
import { Input } from "@/components/ui/input"
import { Skeleton } from "@/components/ui/skeleton"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { type Column, useDataTable } from "@/components/ui/use-data-table"
import { useAuth } from "@/lib/auth-context"
import { useI18n } from "@/i18n"
import { api, type ReviewerStat } from "@/lib/api"
import { useAsync } from "@/lib/hooks"

// ── formatting helpers ──

/** A column header with a dotted underline that reveals an explainer on hover. */
function HeaderTip({ label, tip }: { label: string; tip: string }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span className="underline decoration-dotted decoration-muted-foreground/60 underline-offset-4">
          {label}
        </span>
      </TooltipTrigger>
      <TooltipContent>{tip}</TooltipContent>
    </Tooltip>
  )
}

function fmtDuration(secs: number | null, t: ReturnType<typeof useI18n>["t"]): string {
  if (secs == null) return "—"
  if (secs < 60) return t("<1m")
  const mins = Math.floor(secs / 60)
  if (mins < 60) return t("{n}m", { n: mins })
  const hours = Math.floor(mins / 60)
  if (hours < 24) {
    const m = mins % 60
    return m ? t("{h}h {m}m", { h: hours, m }) : t("{n}h", { n: hours })
  }
  const days = Math.floor(hours / 24)
  const h = hours % 24
  return h ? t("{d}d {h}h", { d: days, h }) : t("{n}d", { n: days })
}

/** Lower duration = better, so a decrease is green. */
function DurationTrend({ current, previous }: { current: number | null; previous: number | null }) {
  const { t } = useI18n()
  if (current == null || previous == null || previous === 0) {
    return <span className="text-muted-foreground">{t("no prior data")}</span>
  }
  const delta = current - previous
  if (delta === 0) return <span className="text-muted-foreground">{t("no change vs prev 7d")}</span>
  const faster = delta < 0
  const pct = Math.round((Math.abs(delta) / previous) * 100)
  const Icon = faster ? ArrowDown : ArrowUp
  return (
    <span className="inline-flex items-center gap-1">
      <span
        className={`inline-flex items-center gap-0.5 font-medium ${
          faster ? "text-emerald-600 dark:text-emerald-500" : "text-red-600 dark:text-red-500"
        }`}
      >
        <Icon className="h-3.5 w-3.5" />
        {pct}%
      </span>
      <span className="text-muted-foreground">{t("vs prev 7d")}</span>
    </span>
  )
}

function StatCard({
  label,
  value,
  footer,
  loading,
  tip,
}: {
  label: string
  value: string | number
  footer?: ReactNode
  loading: boolean
  tip?: string
}) {
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardDescription className="flex items-center gap-1">
          {label}
          {tip && (
            <Tooltip>
              <TooltipTrigger asChild>
                <button type="button" aria-label={label} className="text-muted-foreground hover:text-foreground">
                  <Info className="h-3.5 w-3.5" />
                </button>
              </TooltipTrigger>
              <TooltipContent>{tip}</TooltipContent>
            </Tooltip>
          )}
        </CardDescription>
        <CardTitle className="text-4xl tabular-nums">
          {loading ? <Skeleton className="h-9 w-20" /> : value}
        </CardTitle>
      </CardHeader>
      <CardFooter className="text-sm text-muted-foreground">
        {loading ? <Skeleton className="h-4 w-32" /> : footer}
      </CardFooter>
    </Card>
  )
}

function ReviewerCell({ login, avatar }: { login: string; avatar: string }) {
  return (
    <div className="flex items-center gap-3">
      <Avatar className="h-8 w-8">
        {avatar && <AvatarImage src={avatar} alt={login} />}
        <AvatarFallback>{login.slice(0, 2).toUpperCase()}</AvatarFallback>
      </Avatar>
      <span className="text-sm font-medium">{login}</span>
    </div>
  )
}

// ── Reviewer responsiveness (the bottleneck) ──

function ReviewersCard() {
  const { t, plural, locale } = useI18n()
  const navigate = useNavigate()
  const [search, setSearch] = useState("")
  const { data, loading, error } = useAsync(() => api.getReviewers(30), [])

  const filtered = (data ?? []).filter((r) => r.reviewer.toLowerCase().includes(search.toLowerCase()))
  const maxPending = Math.max(1, ...(data ?? []).map((r) => r.pending))
  const maxReviews = Math.max(1, ...(data ?? []).map((r) => r.reviews))

  const columns: Column<ReviewerStat>[] = [
    {
      key: "reviewer",
      header: t("Reviewer"),
      sortable: true,
      sortValue: (r) => r.reviewer.toLowerCase(),
      cell: (r) => <ReviewerCell login={r.reviewer} avatar={r.avatar_url} />,
    },
    {
      key: "pending",
      header: t("Pending reviews"),
      align: "right",
      sortable: true,
      sortValue: (r) => r.pending,
      cell: (r) => (
        <div className="flex items-center justify-end gap-2">
          <span className="tabular-nums">{r.pending.toLocaleString(locale)}</span>
          <BarGauge
            value={r.pending}
            max={maxPending}
            tone="heat"
            label={plural("{count} PR awaiting their review", "{count} PRs awaiting their review", r.pending)}
          />
        </div>
      ),
    },
    {
      key: "median_response_secs",
      header: (
        <HeaderTip
          label={t("Median response")}
          tip={t("Approximate for backfilled PRs (request time estimated from PR creation); it sharpens as live review events come in.")}
        />
      ),
      align: "right",
      sortable: true,
      sortValue: (r) => r.median_response_secs,
      cell: (r) => (
        <span className="tabular-nums">
          {r.median_response_secs == null ? "—" : `~${fmtDuration(r.median_response_secs, t)}`}
        </span>
      ),
    },
    {
      key: "reviews",
      header: t("Reviews (30d)"),
      align: "right",
      sortable: true,
      sortValue: (r) => r.reviews,
      cell: (r) => (
        <div className="flex items-center justify-end gap-2">
          <span className="tabular-nums">{r.reviews.toLocaleString(locale)}</span>
          <BarGauge value={r.reviews} max={maxReviews} label={plural("{count} review in 30d", "{count} reviews in 30d", r.reviews)} />
        </div>
      ),
    },
    {
      key: "rubber_stamp_rate",
      header: (
        <HeaderTip
          label={t("Rubber-stamps")}
          tip={t("Approvals with no substantive review: an empty or “LGTM” body and no real inline comments.")}
        />
      ),
      align: "right",
      sortable: true,
      sortValue: (r) => r.rubber_stamp_rate,
      cell: (r) =>
        r.approvals > 0 ? (
          <div className="flex items-center justify-end gap-2">
            <span className="tabular-nums">{Math.round(r.rubber_stamp_rate)}%</span>
            <BarGauge
              value={r.rubber_stamp_rate}
              max={100}
              tone="heat"
              label={t("{stamps} of {total} approvals were rubber-stamps ({pct}%)", { stamps: r.rubber_stamps, total: r.approvals, pct: Math.round(r.rubber_stamp_rate) })}
            />
          </div>
        ) : (
          <span className="text-muted-foreground">—</span>
        ),
    },
  ]

  const table = useDataTable({
    rows: filtered,
    columns,
    initialSort: { key: "pending", dir: "desc" },
    pageSize: 10,
  })

  return (
    <Card>
      <CardHeader>
        <CardTitle>{t("Reviewer responsiveness")}</CardTitle>
        <CardDescription>
          {t("Each reviewer's current queue and how quickly they respond once asked")}
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="relative max-w-sm">
          <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
          <Input
            placeholder={t("Search reviewers...")}
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="pl-9"
          />
        </div>
        {error ? (
          <p className="text-sm text-destructive">{error}</p>
        ) : (
          <>
            <DataTable
              table={table}
              rowKey={(r) => r.reviewer}
              loading={loading}
              onRowClick={(r) => navigate(`/contributors/${encodeURIComponent(r.reviewer)}`)}
              emptyMessage={t("No review activity yet.")}
            />
            <DataTablePagination table={table} />
          </>
        )}
      </CardContent>
    </Card>
  )
}

// ── Page ──

export function ContributorsPage() {
  const { t } = useI18n()
  const { user } = useAuth()
  const [refreshing, setRefreshing] = useState(false)
  const [refreshError, setRefreshError] = useState<Error | null>(null)

  const { data: summary, loading: summaryLoading } = useAsync(
    () => api.getReviewSummary(7, 3).catch(() => null),
    [],
  )

  const onRefresh = async () => {
    setRefreshing(true)
    setRefreshError(null)
    try {
      await api.refreshContributors()
    } catch (err) {
      setRefreshError(err instanceof Error ? err : new Error())
    } finally {
      setRefreshing(false)
    }
  }

  const cur = summary?.current
  const prev = summary?.previous

  return (
    <div className="space-y-6 p-6">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">{t("Reviewers")}</h1>
          <p className="text-sm text-muted-foreground">
            {t("Who's reviewing, how responsive they are, and where approvals get rubber-stamped")}
          </p>
        </div>
        {user?.is_admin && (
          <Button variant="outline" size="sm" onClick={onRefresh} disabled={refreshing}>
            <RefreshCw className={`h-4 w-4 ${refreshing ? "animate-spin" : ""}`} />
            {t("Refresh from GitHub")}
          </Button>
        )}
      </div>

      {refreshError && <p className="text-sm text-destructive">{refreshError.message || t("Refresh failed")}</p>}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <StatCard
          label={t("Open PRs")}
          value={summary?.open_prs ?? 0}
          footer={t("{n} awaiting first review", { n: summary?.awaiting_review ?? 0 })}
          loading={summaryLoading}
        />
        <StatCard
          label={t("Stale PRs")}
          value={summary?.stale_prs ?? 0}
          footer={t("idle more than 3 days")}
          loading={summaryLoading}
        />
        <StatCard
          label={t("Approved & merged")}
          value={summary?.approved_merged ?? 0}
          footer={t("of {n} merged this week", { n: summary?.merged ?? 0 })}
          loading={summaryLoading}
        />
        <StatCard
          label={t("Rubber-stamps")}
          tip={t("Approvals with no substantive review: an empty or “LGTM” body and no real inline comments.")}
          value={summary?.rubber_stamps ?? 0}
          footer={
            summary && summary.approvals > 0
              ? t("{pct}% of {total} approvals", { pct: Math.round((summary.rubber_stamps / summary.approvals) * 100), total: summary.approvals })
              : t("approvals with no real review")
          }
          loading={summaryLoading}
        />
        <StatCard
          label={t("Median time to first review")}
          value={fmtDuration(cur?.time_to_first_review_secs ?? null, t)}
          footer={
            <DurationTrend
              current={cur?.time_to_first_review_secs ?? null}
              previous={prev?.time_to_first_review_secs ?? null}
            />
          }
          loading={summaryLoading}
        />
        <StatCard
          label={t("Median time to merge")}
          value={fmtDuration(cur?.time_to_merge_secs ?? null, t)}
          footer={
            <DurationTrend
              current={cur?.time_to_merge_secs ?? null}
              previous={prev?.time_to_merge_secs ?? null}
            />
          }
          loading={summaryLoading}
        />
      </div>

      <ReviewersCard />
    </div>
  )
}
