import { getLocale, t } from "@/i18n"

export function relativeTime(epochSeconds: number) {
  if (!epochSeconds) return "—"
  const seconds = Math.floor(Date.now() / 1000 - epochSeconds)
  if (seconds < 60) return t("just now")
  const minutes = Math.floor(seconds / 60)
  const formatter = new Intl.RelativeTimeFormat(getLocale(), { style: "short" })
  if (minutes < 60) return formatter.format(-minutes, "minute")
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return formatter.format(-hours, "hour")
  const days = Math.floor(hours / 24)
  if (days < 30) return formatter.format(-days, "day")
  return new Date(epochSeconds * 1000).toLocaleDateString(getLocale())
}

export function formatChartDate(period: string) {
  if (period.includes("W"))
    return t("Week {week}", { week: Number(period.split("W")[1]) })
  const [year, month, day] = period.split("-").map(Number)
  const date = new Date(Date.UTC(year, month - 1, day || 1))
  return date.toLocaleDateString(
    getLocale(),
    day
      ? { month: "numeric", day: "numeric", timeZone: "UTC" }
      : { month: "short", year: "numeric", timeZone: "UTC" }
  )
}

export function formatSeconds(seconds: number) {
  return seconds.toLocaleString(getLocale(), {
    style: "unit",
    unit: "second",
    unitDisplay: "narrow",
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  })
}
