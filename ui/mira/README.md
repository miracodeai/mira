# React + TypeScript + Vite + shadcn/ui

This is a template for a new Vite project with React, TypeScript, and shadcn/ui.

## Adding components

To add components to your app, run the following command:

```bash
npx shadcn@latest add button
```

This will place the ui components in the `src/components` directory.

## Using components

To use the components in your app, import them as follows:

```tsx
import { Button } from "@/components/ui/button"
```

## Dashboard translations

The language switcher on the sign-in page and dashboard remembers the choice in
the current browser. English is the default and supplies fallback text.

To add a language, create `src/i18n/<BCP-47-code>/`. Add a `locale.json` with
its native name (for example, `{"name": "Français"}` in `fr/`) and one or
more TypeScript modules exporting maps from English source strings to their
translations. The switcher and catalogs discover this directory automatically.
See `src/i18n/ru/` for a complete example.

In a component, call `const { t, plural, locale } = useI18n()`. Pass complete
messages to `t` and interpolate runtime values using named placeholders, as in
`t("Page {page} of {total}", { page, total })`. Keep user content and API
identifiers in their original form. For counts, use
`plural("{count} file", "{count} files", count)`; catalog entries use the
English plural string with an `::one`, `::few`, `::many`, or other
`Intl.PluralRules` category suffix. Pass `locale` when formatting dates and
numbers. Run `npm test` to check language selection and message formatting.
