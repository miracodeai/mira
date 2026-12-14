import type { WebhookSkip } from "./api/types"

export function filterWebhookSkips(
  rows: WebhookSkip[],
  query: string,
  repository: string,
  cutoff: number,
) {
  const tokens = query.toLowerCase().trim().split(/\s+/)
  return rows.filter((row) => {
    if (repository && row.repository !== repository) return false
    if (row.created_at < cutoff) return false
    const target = [
      row.platform,
      row.repository,
      row.pr_number === null ? "" : `#${row.pr_number}`,
      row.event,
      row.filter_name,
      row.reason,
    ]
      .join(" ")
      .toLowerCase()
    return tokens.every((token) => {
      const ref = token.match(/^([^#!]*)([#!])(\d+)$/)
      if (!ref) return target.includes(token)
      const [, slug, prefix, number] = ref
      return (
        (!slug || slug === row.repository.toLowerCase()) &&
        (prefix === "#" || row.platform === "gitlab") &&
        Number(number) === row.pr_number
      )
    })
  })
}
