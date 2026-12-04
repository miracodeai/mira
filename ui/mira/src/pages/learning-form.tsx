import { t, useI18n } from "@/i18n"
import { ChevronLeft, Loader2, Trash2 } from "lucide-react"
import { useEffect, useState } from "react"
import { useNavigate, useSearchParams } from "react-router"

import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { ConfirmButton } from "@/components/ui/confirm-button"
import { Input } from "@/components/ui/input"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Textarea } from "@/components/ui/textarea"
import { toast } from "@/components/ui/sonner"
import { useDocumentTitle } from "@/lib/hooks"
import { api } from "@/lib/api"
import { useAuth } from "@/lib/auth-context"
import { normalizeRepoOwner, splitRepoKey } from "@/lib/repo-key"

function parseDetail(e: unknown): string {
  const raw = e instanceof Error ? e.message : String(e)
  try {
    const parsed = JSON.parse(raw.replace(/^API error \d+: /, ""))
    if (parsed?.detail)
      return typeof parsed.detail === "string"
        ? parsed.detail
        : JSON.stringify(parsed.detail)
  } catch {
    /* ignore */
  }
  return raw
}

export function LearningFormPage() {
  useI18n()
  const { user } = useAuth()
  const isAdmin = !!user?.is_admin
  const username = user?.username ?? ""
  const navigate = useNavigate()
  const [params] = useSearchParams()

  // Old dashboard builds leaked the Postgres storage prefix into edit URLs.
  // Normalize it so an already-open/bookmarked form starts working after an
  // upgrade instead of requiring the user to return to the list first.
  const editOwner = normalizeRepoOwner(params.get("owner") ?? "")
  const editRepo = params.get("repo") ?? ""
  const editId = params.get("id")
  const isEdit = Boolean(editId)
  useDocumentTitle(isEdit ? t("Edit learning") : t("Add learning"))

  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // For edit: whether the current user may edit the loaded rule.
  const [canEdit, setCanEdit] = useState(true)

  const [repos, setRepos] = useState<string[]>([])
  const [repoKey, setRepoKey] = useState("")
  const [ruleText, setRuleText] = useState("")
  const [category, setCategory] = useState("other")
  const [pathPattern, setPathPattern] = useState("")

  useEffect(() => {
    const reposP = api.listRepos().catch(() => [])
    const ruleP =
      isEdit && editOwner && editRepo && editId
        ? api.getLearnedRule(editOwner, editRepo, Number(editId))
        : Promise.resolve(null)
    Promise.all([reposP, ruleP])
      .then(([list, rule]) => {
        const slugs = list.map((r) => `${r.owner}/${r.repo}`)
        setRepos(slugs)
        if (rule) {
          setRepoKey(`${rule.owner}/${rule.repo}`)
          setRuleText(rule.rule_text)
          setCategory(rule.category || "other")
          setPathPattern(rule.path_pattern || "")
          setCanEdit(
            isAdmin ||
              (rule.created_by === username && rule.status === "pending"),
          )
        } else {
          setRepoKey(slugs[0] ?? "")
        }
        setLoading(false)
      })
      .catch((e) => {
        setError(parseDetail(e))
        setLoading(false)
      })
  }, [isAdmin, username, isEdit, editOwner, editRepo, editId])

  if (isEdit && !loading && !canEdit) {
    return (
      <div className="p-6 text-sm text-muted-foreground">
        {t("You can only edit your own learnings while they're pending approval.")}
      </div>
    )
  }

  const save = async () => {
    if (!repoKey || !ruleText.trim()) {
      setError("Pick a repo and enter the rule text.")
      return
    }
    const repoParts = splitRepoKey(repoKey)
    if (!repoParts) {
      setError("Invalid repository key.")
      return
    }
    const [owner, repo] = repoParts
    const body = {
      rule_text: ruleText.trim(),
      category: category.trim() || "other",
      path_pattern: pathPattern.trim(),
    }
    setSaving(true)
    setError(null)
    try {
      if (isEdit && editId) {
        await api.updateLearnedRule(owner, repo, Number(editId), body)
      } else {
        await api.createLearnedRule(owner, repo, body)
      }
      toast.success(
        isEdit
          ? t("Learning saved")
          : isAdmin
            ? t("Learning added")
            : t("Submitted for approval"),
      )
      navigate(isEdit || isAdmin ? "/learnings" : "/learnings?tab=pending")
    } catch (e) {
      setError(parseDetail(e))
      toast.error(t("Couldn't save learning"), { description: parseDetail(e) })
    } finally {
      setSaving(false)
    }
  }

  const remove = async () => {
    if (!editId) return
    setError(null)
    try {
      await api.deleteLearnedRule(editOwner, editRepo, Number(editId))
      toast.success(t("Learning deleted"))
      navigate("/learnings")
    } catch (e) {
      setError(parseDetail(e))
      toast.error(t("Couldn't delete learning"), { description: parseDetail(e) })
    }
  }

  return (
    <div className="mx-auto max-w-2xl space-y-6 p-6">
      <button
        onClick={() => navigate("/learnings")}
        className="flex items-center gap-1 text-sm text-muted-foreground transition-colors hover:text-foreground"
      >
        <ChevronLeft className="h-4 w-4" /> {t("Learnings")}
      </button>

      <div>
        <h1 className="text-2xl font-semibold tracking-tight">
          {isEdit ? t("Edit learning") : t("Add learning")}
        </h1>
        <p className="text-sm text-muted-foreground">
          {isEdit
            ? t("Update this learned rule.")
            : isAdmin
              ? t("Author a rule directly — it's approved immediately and feeds future reviews.")
              : t("Suggest a rule — it'll be sent to the approval queue for an admin to review before it affects reviews.")}
        </p>
      </div>

      {loading ? (
        <div className="flex items-center gap-2 text-sm text-muted-foreground">
          <Loader2 className="h-4 w-4 animate-spin" /> {t("Loading…")}
        </div>
      ) : (
        <>
          <Card>
            <CardHeader>
              <CardTitle>{t("Details")}</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-2">
                <label className="text-sm font-medium">{t("Repo")}</label>
                {isEdit ? (
                  <div className="font-mono text-sm">{repoKey}</div>
                ) : (
                  <Select value={repoKey} onValueChange={setRepoKey}>
                    <SelectTrigger>
                      <SelectValue placeholder={t("Select a repo")} />
                    </SelectTrigger>
                    <SelectContent>
                      {repos.map((r) => (
                        <SelectItem key={r} value={r}>
                          {r}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                )}
              </div>

              <div className="space-y-2">
                <label className="text-sm font-medium" htmlFor="lr-text">
                  {t("Rule")}
                </label>
                <Textarea
                  id="lr-text"
                  rows={4}
                  placeholder={t("e.g. Don't flag missing docstrings on internal helpers.")}
                  value={ruleText}
                  onChange={(e) => setRuleText(e.target.value)}
                />
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-2">
                  <label className="text-sm font-medium" htmlFor="lr-category">
                    {t("Category")}
                  </label>
                  <Input
                    id="lr-category"
                    value={category}
                    onChange={(e) => setCategory(e.target.value)}
                  />
                </div>
                <div className="space-y-2">
                  <label className="text-sm font-medium" htmlFor="lr-path">
                    {t("Path pattern (optional)")}
                  </label>
                  <Input
                    id="lr-path"
                    placeholder={t("e.g. tests/")}
                    value={pathPattern}
                    onChange={(e) => setPathPattern(e.target.value)}
                  />
                </div>
              </div>
            </CardContent>
          </Card>

          {error && <p className="text-sm break-words text-destructive">{t(error)}</p>}

          <div className="flex items-center justify-between">
            <div className="flex gap-2">
              <Button onClick={save} disabled={saving || !ruleText.trim() || !repoKey}>
                {saving && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
                {isEdit ? t("Save changes") : t("Add learning")}
              </Button>
              <Button variant="ghost" onClick={() => navigate("/learnings")}>
                {t("Cancel")}
              </Button>
            </div>
            {isEdit && isAdmin && (
              <ConfirmButton
                variant="ghost"
                className="text-destructive"
                destructive
                dialogTitle={t("Delete learning?")}
                dialogDescription={t("This permanently removes the rule. This cannot be undone.")}
                confirmLabel={t("Delete")}
                onConfirm={remove}
              >
                <Trash2 className="mr-2 h-4 w-4" /> {t("Delete")}
              </ConfirmButton>
            )}
          </div>
        </>
      )}
    </div>
  )
}
