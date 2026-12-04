import { Languages } from "lucide-react"

import { languages, useI18n } from "@/i18n"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"

export function LanguageSwitcher() {
  const { t, locale, setLocale } = useI18n()
  return (
    <Select value={locale} onValueChange={setLocale}>
      <SelectTrigger aria-label={t("Language")} size="sm">
        <Languages aria-hidden="true" />
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        {languages.map(({ code, name }) => (
          <SelectItem key={code} value={code}>
            <span lang={code}>{name}</span>
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}
