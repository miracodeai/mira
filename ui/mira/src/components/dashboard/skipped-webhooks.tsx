import { getLocale, t } from "@/i18n"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import type { WebhookSkip } from "@/lib/api"

export function SkippedWebhooks({ rows }: { rows: WebhookSkip[] }) {
  return (
    <Table
      className="max-lg:block"
      containerClassName="themed-scrollbar min-h-0 flex-1 overflow-auto"
    >
      <TableHeader className="sticky top-0 z-10 bg-background shadow-[0_1px_0_0_var(--border)] max-lg:sr-only">
        <TableRow>
          <TableHead className="pl-4">{t("Skipped at")}</TableHead>
          <TableHead>{t("Repository")}</TableHead>
          <TableHead>PR / MR</TableHead>
          <TableHead>{t("Event")}</TableHead>
          <TableHead>{t("Filter")}</TableHead>
          <TableHead>{t("Reason")}</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody className="max-lg:block">
        {rows.map((row, index) => (
          <TableRow
            key={index}
            className="max-lg:grid max-lg:grid-cols-[1fr_auto] max-lg:gap-1.5 max-lg:p-3 max-lg:[&>td]:p-0"
          >
            <TableCell className="pl-4 text-muted-foreground tabular-nums max-lg:col-span-2">
              {new Date(row.created_at * 1000).toLocaleString(getLocale())}
            </TableCell>
            <TableCell>
              <div className="max-w-64 font-medium wrap-anywhere whitespace-normal">
                {row.repository}
              </div>
              <span className="text-muted-foreground">{row.platform}</span>
            </TableCell>
            <TableCell>
              {row.pr_number === null ? "—" : `#${row.pr_number}`}
            </TableCell>
            <TableCell className="wrap-anywhere whitespace-normal max-lg:col-span-2">
              {row.event}
            </TableCell>
            <TableCell className="max-lg:col-span-2">
              <code className="rounded bg-muted px-1.5 py-1 text-[11px]">
                {row.filter_name}
              </code>
            </TableCell>
            <TableCell className="min-w-52 pr-4 whitespace-normal max-lg:col-span-2">
              {row.reason}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}
