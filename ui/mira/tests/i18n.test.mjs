import assert from "node:assert/strict"
import { readdir } from "node:fs/promises"
import { after, before, test } from "node:test"
import { createServer } from "vite"

let vite

before(async () => {
  vite = await createServer({
    configFile: false,
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, hmr: false, watch: null, ws: false },
  })
})
after(() => vite.close())

test("the dashboard restores supported languages and falls back to English", async (context) => {
  const values = new Map([["mira.locale", "unsupported"]])
  globalThis.window = {
    localStorage: {
      getItem: (key) => values.get(key),
      setItem: (key, value) => values.set(key, value),
    },
  }
  globalThis.document = { documentElement: { lang: "en" } }
  context.after(() => {
    delete globalThis.window
    delete globalThis.document
  })
  const i18n = await vite.ssrLoadModule("/src/i18n/index.ts")
  assert.equal(i18n.getLocale(), "en")
  assert.equal(i18n.t("Language"), "Language")
  i18n.setLocale("ru")
  assert.equal(i18n.t("Language"), "Язык")
  assert.equal(i18n.t("Custom instructions"), "Дополнительные инструкции")
  assert.equal(i18n.t("Skipped webhooks"), "Пропущенные вебхуки")
  assert.equal(
    i18n.plural("{count} recorded finding", "{count} recorded findings", 2),
    "2 зафиксированных замечания"
  )
  assert.equal(globalThis.document.documentElement.lang, "ru")
  assert.equal(values.get("mira.locale"), "ru")
  assert.equal(i18n.t("Fallback {repo}", { repo: "users" }), "Fallback users")
  for (const [count, expected] of [
    [1, "1 файл"],
    [2, "2 файла"],
    [5, "5 файлов"],
    [21, "21 файл"],
  ]) {
    assert.equal(i18n.plural("{count} file", "{count} files", count), expected)
  }
  i18n.setLocale("unsupported")
  assert.equal(i18n.getLocale(), "ru")

  // Read the same saved preference during a fresh app initialization.
  const reopened = await vite.ssrLoadModule("/src/i18n/index.ts?reopened")
  assert.equal(reopened.getLocale(), "ru")
  globalThis.window.localStorage.setItem = () => {
    throw new Error("storage disabled")
  }
  reopened.setLocale("en")
  assert.equal(reopened.t("Language"), "Language")
  assert.equal(reopened.plural("{count} item", "{count} items", 2), "2 items")
})

test("catalogs have unique keys and preserve source placeholders and plural forms", async () => {
  const { languages } = await vite.ssrLoadModule("/src/i18n/index.ts")
  const folders = (await readdir("src/i18n", { withFileTypes: true }))
    .filter((entry) => entry.isDirectory())
    .map((entry) => entry.name)
  const codes = languages.map(({ code }) => code)
  assert.equal(
    new Set(codes).size,
    codes.length,
    "Language codes must be unique"
  )
  assert.deepEqual(codes.sort(), ["en", ...folders].sort())
  for (const { code, name } of languages) {
    assert.equal(Intl.getCanonicalLocales(code)[0], code)
    assert.ok(name.trim(), `Missing native language name for ${code}`)
  }
  const placeholders = (message) => new Set(message.match(/\{\w+\}/g) ?? [])
  for (const { code } of languages) {
    if (code === "en") continue
    const keys = new Set()
    const plurals = new Map()
    const directory = `src/i18n/${code}`
    for (const file of await readdir(directory)) {
      if (!file.endsWith(".ts")) continue
      const { default: catalog } = await vite.ssrLoadModule(
        `/${directory}/${file}`
      )
      for (const [key, text] of Object.entries(catalog)) {
        const location = `${directory}/${file}: ${key}`
        assert.ok(!keys.has(key), `Duplicate translation: ${location}`)
        keys.add(key)
        assert.deepEqual(placeholders(key), placeholders(text), location)
        const plural = /^(.*)::(\w+)$/.exec(key)
        if (!plural) continue
        if (!plurals.has(plural[1])) plurals.set(plural[1], new Set())
        plurals.get(plural[1]).add(plural[2])
      }
    }
    const forms = new Set(
      new Intl.PluralRules(code).resolvedOptions().pluralCategories
    )
    for (const [key, categories] of plurals)
      assert.deepEqual(categories, forms, key)
  }
})
