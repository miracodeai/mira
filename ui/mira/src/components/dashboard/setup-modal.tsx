import { useI18n } from "@/i18n"
import { Loader2 } from "lucide-react"
import { useEffect, useState } from "react"

import { Avatar, AvatarFallback } from "@/components/ui/avatar"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip"
import { api, type RepoListItem } from "@/lib/api"

function formatCost(usd: number, locale: string): string {
  const format = new Intl.NumberFormat(locale, {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: usd === 0 ? 0 : 2,
  })
  if (usd === 0) return format.format(0)
  return usd < 0.01 ? `~<${format.format(0.01)}` : `~${format.format(usd)}`
}

export function SetupModal({
  open,
  onComplete,
}: {
  open: boolean
  onComplete: () => void
}) {
  const { t, plural, locale } = useI18n()
  const [repos, setRepos] = useState<RepoListItem[]>([])
  const [indexingModel, setIndexingModel] = useState("")
  const [estimate, setEstimate] = useState<{
    estimated_usd: number
    file_count: number
    input_tokens: number
    output_tokens: number
  } | null>(null)
  const [loading, setLoading] = useState(true)
  const [submitting, setSubmitting] = useState(false)

  useEffect(() => {
    if (!open) return

    let cancelled = false
    let interval: ReturnType<typeof setInterval> | null = null

    const load = async () => {
      const [data, models, est] = await Promise.all([
        api.listRepos(),
        api.getModels(),
        api.getCostEstimate().catch(() => null),
      ])
      if (cancelled) return
      setRepos(
        data.filter((r) => r.status === "pending" && r.index_mode !== "none"),
      )
      setIndexingModel(models.indexing_model)
      if (est) setEstimate(est)
      setLoading(false)
      // The poll exists so the UI catches up when the backend's
      // file-count scan is still in flight. Once we have a definitive
      // estimate (any non-null response), there's nothing more to wait
      // for — keep polling and the UI just hammers the API forever,
      // which is what produced the stuck "Calculating" badge.
      if (est && interval) {
        clearInterval(interval)
        interval = null
      }
    }

    load()
    interval = setInterval(load, 2000)
    return () => {
      cancelled = true
      if (interval) clearInterval(interval)
    }
  }, [open])

  const handleStart = async () => {
    setSubmitting(true)
    await api.completeSetup(
      repos.map((r) => ({
        owner: r.owner,
        repo: r.repo,
        platform: r.platform,
        enabled: true,
      })),
      "full",
    )
    onComplete()
  }

  const handleSkip = () => {
    // Mark all repos as skipped in a single request — multiple parallel calls
    // would race against the backend indexer, which reads the whole repos
    // table after each call.
    api
      .completeSetup(
        repos.map((r) => ({ owner: r.owner, repo: r.repo, platform: r.platform, enabled: false })),
        "full",
      )
      .finally(() => onComplete())
  }

  const orgName = repos.length > 0 ? repos[0].owner : t("your organization")
  const totalFiles = estimate?.file_count ?? 0
  const hasFileCounts = totalFiles > 0

  const accessHelp = {
    github:
      "To change which repos Mira can access, update your GitHub App installation permissions.",
    forgejo:
      "To change which repos Mira can access, update your Forgejo access token scopes.",
    gitlab:
      "To change which repos Mira can access, update your GitLab access token scopes.",
    bitbucket:
      "To change which repos Mira can access, update your Bitbucket access token's workspace, project or repository.",
  } as const
  const platform = repos[0]?.platform ?? "github"
  const helpText =
    accessHelp[platform as keyof typeof accessHelp] ??
    "To change which repos Mira can access, update your platform token or installation permissions."

  return (
    <Dialog open={open}>
      <DialogContent className="sm:max-w-md [&>button]:hidden">
        <DialogHeader>
          <div className="flex items-center gap-3">
            <img src="/logo.png" alt="Mira" className="hidden h-8 w-8 dark:block" />
            <img src="/logo-light.png" alt="Mira" className="h-8 w-8 dark:hidden" />
            <div>
              <DialogTitle>{t("Set up {organization}", { organization: orgName })}</DialogTitle>
              <DialogDescription>
                {loading
                  ? t("Loading repositories...")
                  : plural("{count} repository ready to index", "{count} repositories ready to index", repos.length)}
              </DialogDescription>
            </div>
          </div>
        </DialogHeader>

        {loading ? (
          <div className="flex items-center justify-center py-8">
            <Loader2 className="h-5 w-5 animate-spin text-muted-foreground" />
          </div>
        ) : (
          <>
            {/* Repo list */}
            <div className="max-h-[30vh] space-y-1 overflow-y-auto">
              {repos.map((r) => {
                const initials = r.repo
                  .split("-")
                  .map((w) => w[0])
                  .join("")
                  .toUpperCase()
                  .slice(0, 2)
                return (
                  <div
                    key={`${r.owner}/${r.repo}`}
                    className="flex items-center gap-3 rounded-lg px-3 py-2"
                  >
                    <Avatar className="h-7 w-7">
                      <AvatarFallback className="text-[10px]">
                        {initials}
                      </AvatarFallback>
                    </Avatar>
                    <div className="flex-1">
                      <p className="text-sm font-medium leading-none">
                        {r.repo}
                      </p>
                      <p className="text-xs text-muted-foreground">
                        {r.owner}
                      </p>
                    </div>
                    {r.file_count_estimate > 0 && (
                      <span className="text-xs text-muted-foreground">
                        {plural("{count} file", "{count} files", r.file_count_estimate)}
                      </span>
                    )}
                  </div>
                )
              })}
            </div>

            {/* Cost + model info */}
            <div className="rounded-lg border bg-muted/30 p-3">
              <div className="flex items-center justify-between text-sm">
                <span className="text-muted-foreground">{t("Estimated cost")}</span>
                {estimate ? (
                  estimate.file_count > 0 ? (
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <Badge variant="secondary" className="cursor-help">
                          {formatCost(estimate.estimated_usd, locale)}
                        </Badge>
                      </TooltipTrigger>
                      <TooltipContent className="max-w-xs">
                        <p className="mb-1 font-medium">{t("Rough estimate")}</p>
                        <p className="text-xs">
                          {t("Based on ~800 input + 400 output tokens per file. Actual cost varies with file size, symbol density, and retries.")}
                        </p>
                        <div className="mt-2 space-y-0.5 text-xs">
                          <div>{t("Input: {count} tokens", { count: estimate.input_tokens.toLocaleString(locale) })}</div>
                          <div>{t("Output: {count} tokens", { count: estimate.output_tokens.toLocaleString(locale) })}</div>
                        </div>
                      </TooltipContent>
                    </Tooltip>
                  ) : (
                    <Badge variant="secondary">{t("No indexable files")}</Badge>
                  )
                ) : (
                  <Badge variant="secondary" className="gap-1.5">
                    <Loader2 className="h-3 w-3 animate-spin" />
                    {t("Calculating")}
                  </Badge>
                )}
              </div>
              <div className="mt-2 flex items-center justify-between text-sm">
                <span className="text-muted-foreground">{t("Model")}</span>
                <span className="font-mono text-xs">{indexingModel}</span>
              </div>
              {hasFileCounts && estimate && (
                <p className="mt-2 text-xs text-muted-foreground">
                  {plural("{count} file", "{count} files", totalFiles)} · {t("~{count}K tokens", { count: Math.round((estimate.input_tokens + estimate.output_tokens) / 1000) })}
                </p>
              )}
            </div>

            <p className="text-xs text-muted-foreground">
              {t(helpText)}
            </p>
          </>
        )}

        <DialogFooter className="gap-2">
          <Button variant="ghost" onClick={handleSkip} disabled={submitting}>
            {t("Skip for now")}
          </Button>
          <Button onClick={handleStart} disabled={submitting || repos.length === 0 || loading}>
            {submitting && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
            {t("Start Indexing")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
