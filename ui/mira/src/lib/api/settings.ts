import { fetchJson, putJson } from "./http"

export type IndexingTemperature = number | "omit"

// Model selection, cost estimate, and admin review-config overrides.
export const settingsApi = {
  getModels: () =>
    fetchJson<{
      indexing_model: string
      indexing_temperature: IndexingTemperature
      indexing_temperature_source: "dashboard" | "config"
      config_indexing_temperature: IndexingTemperature
      indexing_max_concurrent_requests: number
      indexing_max_concurrent_requests_source: "dashboard" | "config"
      config_indexing_max_concurrent_requests: number
      review_model: string
      security_model: string
      backend: string
      indexing_source: "dashboard" | "config"
      review_source: "dashboard" | "config"
      security_source: "dashboard" | "config"
      config_indexing_model: string
      config_review_model: string
      config_security_model: string
      indexing_options: {
        value: string
        label: string
        recommended?: boolean
      }[]
      review_options: { value: string; label: string; recommended?: boolean }[]
      security_options: {
        value: string
        label: string
        recommended?: boolean
      }[]
      review_thinking_mode: string
      thinking_options: {
        value: string
        label: string
        recommended?: boolean
      }[]
      api_style: string
      api_style_options: {
        value: string
        label: string
        recommended?: boolean
      }[]
    }>("/api/settings/models"),

  saveModels: (
    indexing_model: string,
    review_model: string,
    security_model: string,
    review_thinking_mode: string = "off",
    api_style: string = "chat",
    indexing_temperature?: IndexingTemperature | null,
    indexing_max_concurrent_requests?: number | null
  ) =>
    putJson<{ ok: boolean }>("/api/settings/models", {
      indexing_model,
      review_model,
      security_model,
      review_thinking_mode,
      api_style,
      indexing_temperature,
      indexing_max_concurrent_requests,
    }),

  getCostEstimate: () =>
    fetchJson<{
      estimated_usd: number
      input_tokens: number
      output_tokens: number
      model: string
      file_count: number
    }>("/api/indexing/estimate"),

  getGlobalSettings: () =>
    fetchJson<{
      overrides: {
        filter?: Record<string, number | boolean | string | string[]>
        review?: Record<string, number | boolean | string | string[]>
      }
      effective: Record<string, unknown>
    }>("/api/admin/settings"),

  saveGlobalSettings: (
    overrides: Record<string, Record<string, number | boolean | string | string[]>>
  ) => putJson<{ ok: boolean }>("/api/admin/settings", { overrides }),
}
