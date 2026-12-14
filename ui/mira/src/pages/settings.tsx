import { getLocale, t, useI18n } from "@/i18n"
import { Loader2 } from "lucide-react"
import { useEffect, useState } from "react"

import { ModelCombobox, type ModelOption } from "@/components/model-combobox"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Textarea } from "@/components/ui/textarea"
import { useParams } from "react-router"

import { api } from "@/lib/api"
import type { IndexingTemperature } from "@/lib/api/settings"
import { useAuth } from "@/lib/auth-context"
import { useDocumentTitle } from "@/lib/hooks"

// Keep in sync with MAX_CUSTOM_INSTRUCTIONS_CHARS in src/mira/config.py.
const CUSTOM_INSTRUCTIONS_MAX_LENGTH = 4000

function OverridesConfigBadge({
  title = "This dashboard value overrides the deployment config. A repository's own .mira.yaml still takes precedence.",
}: {
  title?: string
}) {
  return (
    <span className="text-[11px] font-semibold text-primary" title={t(title)}>
      {t("Overrides deployment")} <code className="font-mono">mira.yaml</code>
    </span>
  )
}

export function SettingsPage() {
  useI18n()
  useDocumentTitle(t("Settings"))
  const { user: currentUser } = useAuth()
  const { section = "models" } = useParams()

  // "" = inherit from deployment config; anything else is a model id.
  const [indexingModel, setIndexingModel] = useState("")
  const [reviewModel, setReviewModel] = useState("")
  const [securityModel, setSecurityModel] = useState("")
  const [configIndexingModel, setConfigIndexingModel] = useState("")
  const [configReviewModel, setConfigReviewModel] = useState("")
  const [configSecurityModel, setConfigSecurityModel] = useState("")
  const [backend, setBackend] = useState("")
  const [indexingOptions, setIndexingOptions] = useState<ModelOption[]>([])
  const [reviewOptions, setReviewOptions] = useState<ModelOption[]>([])
  const [securityOptions, setSecurityOptions] = useState<ModelOption[]>([])
  const [thinkingMode, setThinkingMode] = useState("off")
  const [thinkingOptions, setThinkingOptions] = useState<ModelOption[]>([])
  const [apiStyle, setApiStyle] = useState("chat")
  const [apiStyleOptions, setApiStyleOptions] = useState<ModelOption[]>([])
  const [savingModels, setSavingModels] = useState(false)
  const [modelsLoaded, setModelsLoaded] = useState(false)
  const [modelsSaved, setModelsSaved] = useState(false)
  const [temperatureMode, setTemperatureMode] = useState("inherit")
  const [temperatureInput, setTemperatureInput] = useState("")
  const [configTemperature, setConfigTemperature] =
    useState<IndexingTemperature>(0)
  const [temperatureSource, setTemperatureSource] = useState("config")
  const [temperatureError, setTemperatureError] = useState("")
  const [modelsError, setModelsError] = useState("")

  const [effective, setEffective] = useState<{
    filter?: Record<string, number | boolean | string | string[]>
    review?: Record<string, number | boolean | string | string[]>
  } | null>(null)
  const [overrides, setOverrides] = useState<{
    filter: Record<string, number | boolean | string | string[]>
    review: Record<string, number | boolean | string | string[]>
  }>({ filter: {}, review: {} })
  const [savingOverrides, setSavingOverrides] = useState(false)
  const [overridesSaved, setOverridesSaved] = useState(false)
  // While the user is typing in a number field we hold their literal string
  // here. Without this, controlled inputs round-trip through `String(Number())`
  // on every keystroke and partial states like `"0."` get normalized to `"0"`,
  // making backspace/decimal entry feel broken.
  const [drafts, setDrafts] = useState<Record<string, string>>({})
  // Field-keyed errors (e.g. "filter.confidence_threshold" → "must be ≤ 1")
  // render inline under the offending input. `_global` is the catch-all
  // bucket for non-field errors.
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({})
  // List fields whose override was deleted locally but not yet saved; see
  // the resetPending hint in strListField.
  const [resetFields, setResetFields] = useState<Set<string>>(new Set())

  useEffect(() => {
    if (!currentUser?.is_admin) return
    api
      .getModels()
      .then((m) => {
        setIndexingModel(m.indexing_source === "config" ? "" : m.indexing_model)
        setReviewModel(m.review_source === "config" ? "" : m.review_model)
        setSecurityModel(m.security_source === "config" ? "" : m.security_model)
        setConfigIndexingModel(m.config_indexing_model)
        setConfigReviewModel(m.config_review_model)
        setConfigSecurityModel(m.config_security_model)
        setBackend(m.backend)
        setIndexingOptions(m.indexing_options)
        setReviewOptions(m.review_options)
        setSecurityOptions(m.security_options)
        setThinkingMode(m.review_thinking_mode)
        setThinkingOptions(m.thinking_options)
        setApiStyle(m.api_style ?? "chat")
        setApiStyleOptions(m.api_style_options ?? [])
        const temperature = m.indexing_temperature
        setConfigTemperature(m.config_indexing_temperature)
        setTemperatureSource(m.indexing_temperature_source)
        setTemperatureMode(
          m.indexing_temperature_source === "config"
            ? "inherit"
            : temperature === "omit"
              ? "omit"
              : "custom"
        )
        setTemperatureInput(
          typeof temperature === "number" ? String(temperature) : ""
        )
        setModelsError("")
        setModelsLoaded(true)
      })
      .catch(() => {
        setModelsLoaded(false)
        setModelsError(
          "Could not load model settings. Reload the page to retry."
        )
      })
    api.getGlobalSettings().then((s) => {
      setEffective(
        (s.effective as {
          filter?: Record<string, number | boolean | string | string[]>
          review?: Record<string, number | boolean | string | string[]>
        }) ?? null
      )
      setOverrides({
        filter: s.overrides.filter ?? {},
        review: s.overrides.review ?? {},
      })
      setResetFields(new Set())
    })
  }, [currentUser])

  if (!currentUser?.is_admin) {
    return (
      <div className="p-6 text-sm text-muted-foreground">
        {t("Admin access required.")}
      </div>
    )
  }

  const httpBackend =
    modelsLoaded && backend !== "bedrock" && backend !== "codex-cli"

  const saveModels = async () => {
    if (!modelsLoaded) return
    let temperature: IndexingTemperature | null = null
    setTemperatureError("")
    setModelsError("")
    if (httpBackend && temperatureMode === "custom") {
      const value = Number(temperatureInput)
      if (!temperatureInput.trim() || !Number.isFinite(value) || value < 0) {
        setTemperatureError("Enter a finite, nonnegative number.")
        return
      }
      temperature = value
    } else if (temperatureMode === "omit") {
      temperature = "omit"
    }
    setSavingModels(true)
    setModelsSaved(false)
    try {
      await api.saveModels(
        indexingModel,
        reviewModel,
        securityModel,
        thinkingMode,
        apiStyle,
        httpBackend ? temperature : undefined
      )
      if (httpBackend) {
        setTemperatureSource(temperature === null ? "config" : "dashboard")
      }
      setModelsSaved(true)
      setTimeout(() => setModelsSaved(false), 2000)
    } catch (err) {
      setModelsError(err instanceof Error ? err.message : String(err))
    } finally {
      setSavingModels(false)
    }
  }

  const setOverride = (
    section: "filter" | "review",
    key: string,
    value: number | boolean | string | string[] | null
  ) => {
    setOverrides((prev) => {
      const next = { ...prev[section] }
      if (value === null || value === "") delete next[key]
      else next[key] = value
      return { ...prev, [section]: next }
    })
  }

  const saveOverrides = async () => {
    setSavingOverrides(true)
    setFieldErrors({})
    // Only this generation's pending resets are cleared by its own save;
    // a reset clicked while the PUT is in flight belongs to the next one.
    const savedResets = resetFields
    try {
      const body: Record<string, Record<string, number | boolean | string | string[]>> = {}
      if (Object.keys(overrides.filter).length > 0)
        body.filter = overrides.filter
      if (Object.keys(overrides.review).length > 0)
        body.review = overrides.review
      await api.saveGlobalSettings(body)
      setOverridesSaved(true)
      setTimeout(() => setOverridesSaved(false), 2000)
      const fresh = await api.getGlobalSettings()
      setEffective(
        (fresh.effective as {
          filter?: Record<string, number | boolean | string | string[]>
          review?: Record<string, number | boolean | string | string[]>
        }) ?? null
      )
      // Hints survive until fresh effective settings arrive, so the stale
      // persisted override is never shown bare during the refresh.
      setResetFields((prev) => {
        const next = new Set(prev)
        for (const f of savedResets) next.delete(f)
        return next
      })
    } catch (err) {
      // The API returns `{detail: {field?, message}}` for validation failures.
      // `fetchJson`/`putJson` wrap the response body in `API error NNN: <body>`,
      // so strip that prefix and JSON.parse the rest to recover the structured
      // detail. Regex-extracting the detail object choked on nested braces /
      // escaped quotes — full JSON.parse is the right tool.
      const raw = err instanceof Error ? err.message : String(err)
      // Try to parse the full error message as JSON to extract structured detail.
      let parsedError: { detail?: { field?: string; message: string } } | null =
        null
      try {
        parsedError = JSON.parse(raw.replace(/^API error \d+: /, ""))
      } catch {
        /* ignore */
      }
      const detail = parsedError?.detail
      if (detail && typeof detail === "object" && "message" in detail) {
        setFieldErrors({ [detail.field ?? "_global"]: detail.message })
      } else {
        setFieldErrors({ _global: raw })
      }
    } finally {
      setSavingOverrides(false)
    }
  }

  const numField = (
    section: "filter" | "review",
    key: string,
    label: string,
    description: string,
    step: string = "1",
    min?: number,
    max?: number
  ) => {
    const fieldKey = `${section}.${key}`
    const eff = (effective?.[section] as Record<string, unknown> | undefined)?.[
      key
    ]
    const override = overrides[section][key]
    const overridden = override !== undefined
    const committed = typeof override === "number" ? override : eff
    const draft = drafts[fieldKey]
    const display =
      draft !== undefined
        ? draft
        : committed !== undefined && committed !== null
          ? String(committed)
          : ""
    const error = fieldErrors[fieldKey]

    const commit = () => {
      const v = drafts[fieldKey]
      if (v === undefined) return
      // Drop the draft so the next render reads from `committed` again.
      setDrafts((d) => {
        const next = { ...d }
        delete next[fieldKey]
        return next
      })
      if (v === "") {
        setOverride(section, key, null)
        return
      }
      let n = Number(v)
      if (Number.isNaN(n)) return
      // Clamp to declared bounds so the user can't enter out-of-range
      // values that the server would just reject anyway.
      if (typeof min === "number" && n < min) n = min
      if (typeof max === "number" && n > max) n = max
      setOverride(section, key, n === eff ? null : n)
    }

    return (
      <div className="space-y-1">
        <div className="flex items-baseline gap-3">
          <label className="text-sm font-medium" htmlFor={fieldKey}>
            {label}
          </label>
          {overridden && <OverridesConfigBadge />}
        </div>
        <Input
          id={fieldKey}
          type="number"
          step={step}
          min={min}
          max={max}
          aria-invalid={error ? true : undefined}
          className={error ? "border-destructive" : undefined}
          value={display}
          onChange={(e) =>
            setDrafts((d) => ({ ...d, [fieldKey]: e.target.value }))
          }
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.currentTarget.blur()
            }
          }}
        />
        {error ? (
          <p className="text-xs text-destructive">
            {label} {error}
          </p>
        ) : (
          <p className="text-xs text-muted-foreground">{description}</p>
        )}
      </div>
    )
  }

  const boolField = (
    section: "filter" | "review",
    key: string,
    label: string,
    description: string
  ) => {
    const eff = (effective?.[section] as Record<string, unknown> | undefined)?.[
      key
    ]
    const override = overrides[section][key]
    const overridden = override !== undefined
    const checked = typeof override === "boolean" ? override : Boolean(eff)
    const error = fieldErrors[`${section}.${key}`]
    return (
      <div className="space-y-1">
        <div className="flex items-center gap-3">
          <label
            className="flex items-center gap-2 text-sm font-medium"
            htmlFor={`${section}.${key}`}
          >
            <input
              id={`${section}.${key}`}
              type="checkbox"
              checked={checked}
              onChange={(e) =>
                setOverride(
                  section,
                  key,
                  e.target.checked === Boolean(eff) ? null : e.target.checked
                )
              }
              className="size-4 rounded border-input accent-primary"
            />
            {label}
          </label>
          {overridden && <OverridesConfigBadge />}
        </div>
        {error ? (
          <p className="pl-6 text-xs text-destructive">
            {label} {error}
          </p>
        ) : (
          <p className="pl-6 text-xs text-muted-foreground">{description}</p>
        )}
      </div>
    )
  }

  const strListField = (
    section: "filter" | "review",
    key: string,
    label: string,
    description: string
  ) => {
    const fieldKey = `${section}.${key}`
    const eff = (effective?.[section] as Record<string, unknown> | undefined)?.[key]
    const override = overrides[section][key]
    const overridden = override !== undefined
    const committed = Array.isArray(override)
      ? override.join(", ")
      : Array.isArray(eff)
        ? (eff as unknown[]).map(String).join(", ")
        : ""
    const draft = drafts[fieldKey]
    const display = draft !== undefined ? draft : committed
    // Distinguishes "override deleted locally, not yet saved" from a value
    // that simply comes from config: only the former needs the pending hint,
    // because `effective` still contains the persisted override until Save.
    const resetPending =
      !draft && !overridden && resetFields.has(fieldKey)
    const error = fieldErrors[fieldKey]

    const commit = () => {
      const v = drafts[fieldKey]
      if (v === undefined) return
      setDrafts((d) => {
        const next = { ...d }
        delete next[fieldKey]
        return next
      })
      // An empty entry is an explicit "review every branch" ([]), not a
      // reset: deleting the override would silently restore the mira.yaml
      // restriction. "Reset to config" below is the explicit reset.
      const parts = v
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean)
      setResetFields((prev) => {
        if (!prev.has(fieldKey)) return prev
        const next = new Set(prev)
        next.delete(fieldKey)
        return next
      })
      setOverride(section, key, parts)
    }

    return (
      <div className="space-y-1">
        <div className="flex items-baseline gap-3">
          <label className="text-sm font-medium" htmlFor={fieldKey}>
            {label}
          </label>
          {overridden && <OverridesConfigBadge />}
        </div>
        <Input
          id={fieldKey}
          type="text"
          className="max-w-md font-mono text-sm"
          aria-invalid={error ? true : undefined}
          value={display}
          onChange={(e) =>
            setDrafts((d) => ({ ...d, [fieldKey]: e.target.value }))
          }
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.currentTarget.blur()
            }
          }}
        />
        {error ? (
          <p className="text-xs text-destructive">
            {label} {error}
          </p>
        ) : (
          <p className="text-xs text-muted-foreground">{description}</p>
        )}
        {overridden && (
          <Button
            size="sm"
            variant="ghost"
            className="h-6 px-2 text-xs"
            disabled={savingOverrides}
            onClick={() => {
              setOverride(section, key, null)
              setResetFields((prev) => new Set(prev).add(fieldKey))
              setDrafts((d) => {
                const next = { ...d }
                delete next[fieldKey]
                return next
              })
            }}
          >
            {t("Reset to config value")}
          </Button>
        )}
        {resetPending && (
          <p className="text-xs text-muted-foreground">
            {t("Reset pending — Save overrides to apply the configuration value.")}
          </p>
        )}
      </div>
    )
  }

  const textField = (
    section: "filter" | "review",
    key: string,
    label: string,
    description: string,
    placeholder: string,
    maxLength: number,
    badgeTitle?: string
  ) => {
    const fieldKey = `${section}.${key}`
    const eff = (effective?.[section] as Record<string, unknown> | undefined)?.[
      key
    ]
    const override = overrides[section][key]
    const overridden = override !== undefined
    const draft = drafts[fieldKey]
    const resetPending =
      draft === undefined && !overridden && resetFields.has(fieldKey)
    const committed =
      typeof override === "string"
        ? override
        : !resetPending && typeof eff === "string"
          ? eff
          : ""
    const display = draft !== undefined ? draft : committed
    const error = fieldErrors[fieldKey]

    const commit = () => {
      const v = drafts[fieldKey]
      if (v === undefined) return
      setDrafts((d) => {
        const next = { ...d }
        delete next[fieldKey]
        return next
      })
      if (v.trim() === "") {
        setOverride(section, key, null)
        if (overridden && typeof eff === "string" && eff !== "")
          setResetFields((prev) => new Set(prev).add(fieldKey))
        return
      }
      setResetFields((prev) => {
        if (!prev.has(fieldKey)) return prev
        const next = new Set(prev)
        next.delete(fieldKey)
        return next
      })
      setOverride(section, key, v)
    }

    return (
      <div className="space-y-1">
        <div className="flex items-baseline gap-3">
          <label className="text-sm font-medium" htmlFor={fieldKey}>
            {label}
          </label>
          {overridden && <OverridesConfigBadge title={badgeTitle} />}
        </div>
        <Textarea
          id={fieldKey}
          rows={4}
          maxLength={maxLength}
          placeholder={placeholder}
          className="max-h-80 min-h-24 resize-y overflow-y-auto"
          aria-invalid={error ? true : undefined}
          aria-describedby={`${fieldKey}-count`}
          value={display}
          onChange={(e) =>
            setDrafts((d) => ({ ...d, [fieldKey]: e.target.value }))
          }
          onBlur={commit}
        />
        <div className="flex items-start justify-between gap-3">
          {error ? (
            <p className="text-xs text-destructive">
              {label} {error}
            </p>
          ) : (
            <p className="text-xs text-muted-foreground">{description}</p>
          )}
          <span
            id={`${fieldKey}-count`}
            className={`shrink-0 text-xs tabular-nums ${
              display.length > maxLength
                ? "text-destructive"
                : "text-muted-foreground"
            }`}
          >
            {display.length} / {maxLength}
          </span>
        </div>
        {resetPending && (
          <p className="text-xs text-muted-foreground">
            {t("Reset pending — Save overrides to apply the configuration value.")}
          </p>
        )}
      </div>
    )
  }

  return (
    <div className="space-y-6 p-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">{t("Settings")}</h1>
        <p className="text-sm text-muted-foreground">
          {t("Configure Mira models and behavior")}
        </p>
      </div>

      {section === "models" && (
        <Card>
          <CardHeader>
            <CardTitle>{t("Models")}</CardTitle>
            <CardDescription>
              {t("Choose models for indexing and PR reviews")}
              {backend &&
                t(" — listed from {provider}", {
                  provider: { openrouter: "OpenRouter", bedrock: "AWS Bedrock" }[
                    backend
                  ] ?? t("your configured endpoint")
                })}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <label className="text-sm font-medium">{t("Indexing Model")}</label>
              <ModelCombobox
                value={indexingModel}
                onChange={setIndexingModel}
                options={indexingOptions}
                configModel={configIndexingModel}
              />
              <p className="text-xs text-muted-foreground">
                {t("Used to summarize files when building the code index. A cheaper model is recommended since it runs over every file.")}
              </p>
            </div>
            {httpBackend ? (
              <div className="space-y-2">
                <label
                  className="text-sm font-medium"
                  htmlFor="indexing-temperature-mode"
                >
                  {t("Indexing Temperature")}
                </label>
                <Select
                  value={temperatureMode}
                  onValueChange={(mode) => {
                    setTemperatureMode(mode)
                    setTemperatureError("")
                  }}
                >
                  <SelectTrigger id="indexing-temperature-mode">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="inherit">
                      {t("Inherit deployment config")}
                    </SelectItem>
                    <SelectItem value="omit">
                      {t("Provider default (omit)")}
                    </SelectItem>
                    <SelectItem value="custom">{t("Custom number")}</SelectItem>
                  </SelectContent>
                </Select>
                {temperatureMode === "custom" && (
                  <div className="space-y-1">
                    <label
                      htmlFor="indexing-temperature-value"
                      className="text-sm"
                    >
                      {t("Custom indexing temperature")}
                    </label>
                    <Input
                      id="indexing-temperature-value"
                      type="number"
                      min="0"
                      step="any"
                      value={temperatureInput}
                      onChange={(e) => setTemperatureInput(e.target.value)}
                      aria-invalid={!!temperatureError}
                      aria-describedby="indexing-temperature-error"
                    />
                  </div>
                )}
                {temperatureError && (
                  <p
                    id="indexing-temperature-error"
                    role="alert"
                    className="text-xs text-destructive"
                  >
                    {t(temperatureError)}
                  </p>
                )}
                <p className="text-xs text-muted-foreground">
                  {t("Deployment config: {temperature}. Saved source: {source}. Applies to code-index summaries only. Reasoning effort is unchanged; existing reasoning policy may omit temperature.", {
                    temperature: configTemperature === "omit" ? "omit" : configTemperature.toLocaleString(getLocale()),
                    source: temperatureSource === "config" ? t("deployment config") : t("dashboard"),
                  })}
                </p>
              </div>
            ) : modelsLoaded ? (
              <p className="text-xs text-muted-foreground">
                {t("Indexing temperature is managed by this backend.")}
              </p>
            ) : null}
            <div className="space-y-2">
              <label className="text-sm font-medium">{t("Review Model")}</label>
              <ModelCombobox
                value={reviewModel}
                onChange={setReviewModel}
                options={reviewOptions}
                configModel={configReviewModel}
              />
              <p className="text-xs text-muted-foreground">
                {t("Used to analyze PRs and post review comments. A more powerful model gives better review quality.")}
              </p>
            </div>
            <div className="space-y-2">
              <label className="text-sm font-medium">{t("Security Model")}</label>
              <ModelCombobox
                value={securityModel}
                onChange={setSecurityModel}
                options={securityOptions}
                configModel={configSecurityModel}
              />
              <p className="text-xs text-muted-foreground">
                {t("Used for the dedicated security pass. Defaults to the review model — set a cheaper one only if you accept lower security recall.")}
              </p>
            </div>
            <div className="space-y-2">
              <label className="text-sm font-medium">
                {t("Review Thinking Mode")}
              </label>
              <Select value={thinkingMode} onValueChange={setThinkingMode}>
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {thinkingOptions.map((opt) => (
                    <SelectItem key={opt.value} value={opt.value}>
                      {t(opt.label)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <p className="text-xs text-muted-foreground">
                {t("Extended reasoning budget for reviews — improves depth on capable models at the cost of latency and tokens. Works on OpenRouter and Bedrock (Claude); on other endpoints it's skipped automatically when unsupported.")}
              </p>
            </div>
            {backend !== "bedrock" && (
              <div className="space-y-2">
                <label className="text-sm font-medium">{t("API Protocol")}</label>
                <Select value={apiStyle} onValueChange={setApiStyle}>
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {apiStyleOptions.map((opt) => (
                      <SelectItem key={opt.value} value={opt.value}>
                        {t(opt.label)}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <p className="text-xs text-muted-foreground">
                  {t("Protocol used to talk to this endpoint. Responses API requires a server exposing /responses (OpenAI and compatible proxies); Chat Completions works everywhere.")}
                </p>
              </div>
            )}
            {!modelsLoaded && !modelsError && (
              <p role="status" className="text-sm text-muted-foreground">
                {t("Loading model settings…")}
              </p>
            )}
            {modelsError && (
              <p role="alert" className="text-sm text-destructive">
                {t(modelsError)}
              </p>
            )}
            <div className="flex items-center gap-3">
              <Button
                size="sm"
                onClick={saveModels}
                disabled={savingModels || !modelsLoaded}
              >
                {savingModels && (
                  <Loader2 className="mr-2 h-3 w-3 animate-spin" />
                )}
                {t("Save")}
              </Button>
              {modelsSaved && (
                <span className="text-xs text-muted-foreground">{t("Saved")}</span>
              )}
            </div>
          </CardContent>
        </Card>
      )}

      {section === "review" && (
        <Card>
          <CardHeader>
            <CardTitle>{t("Review behaviour overrides")}</CardTitle>
            <CardDescription>
              {t("Tune the noise filter and review knobs without restarting the server. These overrides deep-merge over {deploymentConfig} and apply to every repo this Mira instance reviews. Per-repo {repoConfig} files still take precedence for individual repos, except for custom instructions.", { deploymentConfig: "mira.yaml", repoConfig: ".mira.yml" })}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-6">
            <div>
              <h3 className="mb-3 text-sm font-semibold">{t("Filter")}</h3>
              <div className="space-y-4">
                {numField(
                  "filter",
                  "confidence_threshold",
                  t("Confidence threshold"),
                  t("Drop comments the LLM rated below this confidence (0.0–1.0). Lower = more comments survive."),
                  "0.1",
                  0,
                  1
                )}
                {numField(
                  "filter",
                  "max_comments",
                  t("Max comments per PR"),
                  t("Hard cap on inline comments per PR. Most severe + most confident N are kept."),
                  "1",
                  1
                )}
                {numField(
                  "filter",
                  "max_files",
                  t("Max files"),
                  t("Cap on files reviewed in a single PR. PRs above this are partially reviewed."),
                  "1",
                  1
                )}
                {strListField(
                  "filter",
                  "allowed_base_branches",
                  t("Auto-reviewed destination branches"),
                  t("Comma-separated globs of base (target) branches that get automatic reviews — e.g. 'main, dev*, release/*'. Empty means every branch is auto-reviewed. Individual repos can replace this on their Review Policy tab.")
                )}
              </div>
            </div>

            <div>
              <h3 className="mb-3 text-sm font-semibold">{t("Review")}</h3>
              <div className="space-y-4">
                {boolField(
                  "review",
                  "walkthrough",
                  t("Post walkthrough comment"),
                  t("Top-level summary comment with file coverage and per-severity stats.")
                )}
                {boolField(
                  "review",
                  "self_critique",
                  t("Self-critique pass"),
                  t("Second-pass LLM critique on each draft comment. Drops confident-but-wrong findings at the cost of latency.")
                )}
                {boolField(
                  "review",
                  "security_pass",
                  t("Security review pass"),
                  t("Dedicated security pass (XSS, injection, auth, CSRF, SSRF, deserialization, crypto) merged with the main review.")
                )}
                {boolField(
                  "review",
                  "blast_radius",
                  t("Blast radius"),
                  t("Lists dependent repositories that import code touched by this PR in the walkthrough comment.")
                )}
                {boolField(
                  "review",
                  "dependency_overlap",
                  t("Duplicate dependency check"),
                  t("Warns when a PR adds a dependency that duplicates an existing one (e.g. a second table or HTTP-client library).")
                )}
                {boolField(
                  "review",
                  "auto_resolve_conversations",
                  t("Auto-resolve conversations"),
                  t("Automatically resolve bot review threads the LLM verifies as fixed on each review. Turn off to leave comments open until a human resolves them.")
                )}
                {boolField(
                  "review",
                  "review_on_synchronize",
                  t("Review on every push"),
                  t("When enabled, Mira reviews every new commit pushed to a PR. Disable to only review on PR open or manual @bot_name review.")
                )}
                {numField(
                  "review",
                  "max_concurrent_chunks",
                  t("Max concurrent chunks"),
                  t("Parallelism for chunk reviews (1–20). Raise if your LLM provider can handle it."),
                  "1",
                  1,
                  20
                )}
                {textField(
                  "review",
                  "custom_instructions",
                  t("Custom instructions"),
                  t("Appended to every prompt whose output a person reads: reviews, security and dependency passes, the walkthrough and PR summary, review summaries, @mention answers, thread replies, overlap notes, and fix verification. Use it to set the language or tone of that text. Leave empty to use the configuration value."),
                  t("Response language settings, etc."),
                  CUSTOM_INSTRUCTIONS_MAX_LENGTH,
                  "This dashboard value overrides the deployment config. Repository .mira.yaml files cannot override this setting."
                )}
              </div>
            </div>

            <div className="space-y-2">
              <div className="flex items-center gap-3">
                <Button
                  size="sm"
                  onClick={saveOverrides}
                  disabled={savingOverrides}
                >
                  {savingOverrides && (
                    <Loader2 className="mr-2 h-3 w-3 animate-spin" />
                  )}
                  {t("Save overrides")}
                </Button>
                {overridesSaved && (
                  <span className="text-xs text-muted-foreground">{t("Saved")}</span>
                )}
              </div>
              {fieldErrors._global && (
                <p className="text-xs break-words text-destructive">
                  {fieldErrors._global}
                </p>
              )}
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
