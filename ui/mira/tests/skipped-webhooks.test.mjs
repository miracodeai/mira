import assert from "node:assert/strict"
import { after, test } from "node:test"
import { createElement } from "react"
import { renderToStaticMarkup } from "react-dom/server"
import { createServer } from "vite"

const vite = await createServer({
  server: { middlewareMode: true, ws: false, watch: null },
})
after(() => vite.close())

const { filterWebhookSkips } = await vite.ssrLoadModule(
  "/src/lib/webhook-skips.ts",
)
const { SkippedWebhooks } = await vite.ssrLoadModule(
  "/src/components/dashboard/skipped-webhooks.tsx",
)
const pr = {
  created_at: 1700000000,
  repository: "team/sub/app",
  platform: "gitlab",
  pr_number: 42,
  event: "Merge Request Hook",
  filter_name: "filter.allowed_authors",
  reason: "The account did not match the case-sensitive allowlist.",
}
const push = {
  ...pr,
  created_at: pr.created_at - 60,
  pr_number: null,
  event: "Push Hook",
}

test("searches skipped events across fields and respects repo and time filters", () => {
  const rows = [pr, push]
  const search = (q, repo = "", cutoff = 0) =>
    filterWebhookSkips(rows, q, repo, cutoff)
  assert.deepEqual(search("GitLab #42 ALLOWED_AUTHORS match"), [pr])
  assert.deepEqual(search("push", "team/sub/app"), [push])
  assert.deepEqual(search("", "", pr.created_at), [pr])
  assert.deepEqual(search("", "another/app"), [])
  assert.deepEqual(search("null"), [])
})

test("shows the decision and timestamp without inventing a PR for a push", () => {
  const html = renderToStaticMarkup(
    createElement(SkippedWebhooks, { rows: [pr, push] }),
  )
  for (const text of [
    new Date(pr.created_at * 1000).toLocaleString("en"),
    pr.repository,
    pr.platform,
    "#42",
    pr.event,
    pr.filter_name,
    pr.reason,
    push.event,
    "—",
  ]) {
    assert.ok(html.includes(text), text)
  }
  assert.doesNotMatch(html, /#null|#0/)
})

test("matches exact PR and MR references, including nested repositories", () => {
  const rows = [
    pr,
    { ...pr, pr_number: 420 },
    { ...pr, repository: "another/app", platform: "github" },
    push,
  ]
  const search = (query) => filterWebhookSkips(rows, query, "", 0)
  assert.deepEqual(search("#42"), [pr, rows[2]])
  assert.deepEqual(search("TEAM/sub/app!42 allowed_authors"), [pr])
  assert.deepEqual(search("another/app#42"), [rows[2]])
  assert.deepEqual(search("!42"), [pr])
  assert.deepEqual(search("app#42"), [])
})
