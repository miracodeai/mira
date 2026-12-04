import { useMemo, useSyncExternalStore } from "react"

const metadata = import.meta.glob<{ name: string }>("./*/locale.json", {
  eager: true,
  import: "default",
})
export const languages = [
  { code: "en", name: "English" },
  ...Object.entries(metadata).map(([file, { name }]) => ({
    code: file.split("/")[1],
    name,
  })),
]

type Values = Record<string, string | number>
const storageKey = "mira.locale"
const catalogs: Record<string, Record<string, string>> = {}
const files = import.meta.glob<Record<string, string>>("./*/*.ts", {
  eager: true,
  import: "default",
})
for (const [file, messages] of Object.entries(files)) {
  const language = file.split("/")[1]
  Object.assign((catalogs[language] ??= Object.create(null)), messages)
}

function isLocale(value: unknown): value is string {
  return languages.some(({ code }) => code === value)
}

function initialLocale(): string {
  try {
    const saved = window.localStorage.getItem(storageKey)
    if (isLocale(saved)) return saved
  } catch {
    // The preference remains usable when browser storage is unavailable.
  }
  return "en"
}

let locale = initialLocale()
const listeners = new Set<() => void>()

export function getLocale() {
  return locale
}

export function setLocale(next: string) {
  if (!isLocale(next) || next === locale) return
  locale = next
  document.documentElement.lang = locale
  try {
    window.localStorage.setItem(storageKey, locale)
  } catch {
    // Keep the selection for this visit.
  }
  for (const listener of listeners) listener()
}

function subscribe(listener: () => void) {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

function interpolate(message: string, values?: Values) {
  if (!values) return message
  return message.replace(/\{(\w+)\}/g, (placeholder, key: string) =>
    Object.hasOwn(values, key) ? String(values[key]) : placeholder
  )
}

function translator(current: string) {
  const messages = catalogs[current] ?? {}
  const number = new Intl.NumberFormat(current)
  const rules = new Intl.PluralRules(current)
  return {
    t: (source: string, values?: Values) =>
      interpolate(
        Object.hasOwn(messages, source) ? messages[source] : source,
        values
      ),
    plural: (one: string, other: string, count: number, values?: Values) => {
      const key = `${other}::${rules.select(count)}`
      const template =
        messages[key] ??
        messages[`${other}::other`] ??
        (count === 1 ? one : other)
      return interpolate(template, { ...values, count: number.format(count) })
    },
  }
}

const translators = new Map(
  languages.map(({ code }) => [code, translator(code)])
)

export function t(source: string, values?: Values) {
  return translators.get(locale)!.t(source, values)
}

export function plural(
  one: string,
  other: string,
  count: number,
  values?: Values
) {
  return translators.get(locale)!.plural(one, other, count, values)
}

export function useI18n() {
  const current = useSyncExternalStore(subscribe, getLocale)
  return useMemo(
    () => ({ locale: current, setLocale, ...translators.get(current)! }),
    [current]
  )
}
