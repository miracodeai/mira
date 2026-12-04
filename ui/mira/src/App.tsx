import { useEffect, useState } from "react"
import { BrowserRouter, Navigate, Route, Routes } from "react-router"

import { DashboardLayout } from "@/components/dashboard/layout"
import { SetupModal } from "@/components/dashboard/setup-modal"
import { Toaster } from "@/components/ui/sonner"
import { UninstallModal } from "@/components/dashboard/uninstall-modal"
import { useI18n } from "@/i18n"
import { api } from "@/lib/api"
import { useAuth } from "@/lib/auth-context"
import { ActivityPage } from "@/pages/activity"
import { ContributorDetailPage } from "@/pages/contributor-detail"
import { ContributorsPage } from "@/pages/contributors"
import { DashboardPage } from "@/pages/dashboard"
import { LearnedRulesPage } from "@/pages/learned-rules"
import { LearningFormPage } from "@/pages/learning-form"
import { LoginPage } from "@/pages/login"
import { PackagesPage } from "@/pages/packages"
import { RepoDetailPage } from "@/pages/repo-detail"
import { RelationshipsPage } from "@/pages/relationships"
import { ReposPage } from "@/pages/repos"
import { SettingsPage } from "@/pages/settings"
import { SetupPage } from "@/pages/setup"
import { RulesPage } from "@/pages/rules"
import { ChangePasswordPage } from "@/pages/change-password"
import { ResetUserPasswordPage } from "@/pages/reset-user-password"
import { UserFormPage } from "@/pages/user-form"
import { UsersPage } from "@/pages/users"
import { VulnerabilitiesPage } from "@/pages/vulnerabilities"
import { WebhookFormPage } from "@/pages/webhook-form"
import { WebhooksPage } from "@/pages/webhooks"

const API_BASE = import.meta.env.VITE_API_URL || ""

function ProtectedRoute({ children }: { children: React.ReactNode }) {
  const { t } = useI18n()
  const { user, loading } = useAuth()

  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <p className="text-sm text-muted-foreground">{t("Loading...")}</p>
      </div>
    )
  }

  if (!user) {
    return <Navigate to="/login" replace />
  }

  return <>{children}</>
}

function SetupGuard({ children }: { children: React.ReactNode }) {
  const { t } = useI18n()
  const { user } = useAuth()
  const [checking, setChecking] = useState(true)
  const [needsSetup, setNeedsSetup] = useState(false)

  useEffect(() => {
    if (!user?.is_admin) return
    let cancelled = false
    api
      .getSetupStatus()
      .then((s) => {
        if (!cancelled) setNeedsSetup(!s.setup_complete)
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setChecking(false)
      })
    return () => {
      cancelled = true
    }
  }, [user])

  if (checking && user?.is_admin) {
    return (
      <div className="flex min-h-screen items-center justify-center">
        <p className="text-sm text-muted-foreground">{t("Loading...")}</p>
      </div>
    )
  }

  if (needsSetup) {
    return <Navigate to="/setup" replace />
  }

  return <>{children}</>
}

function AppShell() {
  const { user } = useAuth()
  const [showInstallPopup, setShowInstallPopup] = useState(false)
  const [pendingUninstall, setPendingUninstall] = useState<{
    installation_id: number
    owner: string
  } | null>(null)

  // Check initial state + subscribe to SSE
  useEffect(() => {
    if (!user?.is_admin) return

    let eventSource: EventSource | null = null
    let cancelled = false

    const checkInitial = async () => {
      try {
        // Sync DB with GitHub installations (catches missed webhooks)
        await api.syncRepos().catch(() => {})

        if (cancelled) return

        // Show install popup if there are pending repos that haven't been
        // explicitly skipped. `Skip for now` sets index_mode='none' but leaves
        // status='pending' — without the second clause the modal would re-fire
        // on every reload.
        const repos = await api.listRepos()
        if (
          !cancelled &&
          repos.some((r) => r.status === "pending" && r.index_mode !== "none")
        ) {
          setShowInstallPopup(true)
        }

        // Show uninstall popup if any pending uninstalls
        const uninstalls = await api.listPendingUninstalls()
        if (!cancelled && uninstalls.length > 0) {
          setPendingUninstall(uninstalls[0])
        }
      } catch {
        // ignore
      }
    }

    checkInitial()

    // Subscribe to SSE for real-time events
    eventSource = new EventSource(`${API_BASE}/api/events`, {
      withCredentials: true,
    })

    eventSource.addEventListener("install_created", () => {
      setShowInstallPopup(true)
    })

    eventSource.addEventListener("repos_added", () => {
      setShowInstallPopup(true)
    })

    eventSource.addEventListener("uninstall_pending", (e) => {
      try {
        const data = JSON.parse((e as MessageEvent).data)
        setPendingUninstall({
          installation_id: data.installation_id,
          owner: data.owner,
        })
      } catch {
        // ignore
      }
    })

    return () => {
      cancelled = true
      eventSource?.close()
    }
  }, [user])

  return (
    <>
      {/* Uninstall popup takes priority */}
      {pendingUninstall && (
        <UninstallModal
          installationId={pendingUninstall.installation_id}
          owner={pendingUninstall.owner}
          onDone={() => setPendingUninstall(null)}
        />
      )}
      <SetupModal
        open={showInstallPopup && !pendingUninstall}
        onComplete={() => setShowInstallPopup(false)}
      />
      <DashboardLayout />
    </>
  )
}

export function App() {
  return (
    <BrowserRouter>
      <Toaster />
      <Routes>
        <Route path="/login" element={<LoginPage />} />
        <Route
          path="/setup"
          element={
            <ProtectedRoute>
              <SetupPage />
            </ProtectedRoute>
          }
        />
        <Route
          element={
            <ProtectedRoute>
              <SetupGuard>
                <AppShell />
              </SetupGuard>
            </ProtectedRoute>
          }
        >
          <Route index element={<DashboardPage />} />
          <Route path="activity" element={<ActivityPage />} />
          <Route path="repos" element={<ReposPage />} />
          <Route path="repos/*" element={<RepoDetailPage />} />
          <Route path="contributors" element={<ContributorsPage />} />
          <Route path="contributors/:login" element={<ContributorDetailPage />} />
          <Route path="packages" element={<PackagesPage />} />
          <Route path="relationships" element={<RelationshipsPage />} />
          <Route path="rules" element={<RulesPage />} />
          <Route path="learnings" element={<LearnedRulesPage />} />
          <Route path="learnings/new" element={<LearningFormPage />} />
          <Route path="learnings/edit" element={<LearningFormPage />} />
          <Route path="vulnerabilities" element={<VulnerabilitiesPage />} />
          <Route path="users" element={<UsersPage />} />
          <Route path="users/new" element={<UserFormPage />} />
          <Route
            path="users/:id/password"
            element={<ResetUserPasswordPage />}
          />
          <Route path="account/password" element={<ChangePasswordPage />} />
          <Route
            path="settings"
            element={<Navigate to="/settings/models" replace />}
          />
          <Route path="settings/webhooks" element={<WebhooksPage />} />
          <Route path="settings/webhooks/new" element={<WebhookFormPage />} />
          <Route path="settings/webhooks/:id" element={<WebhookFormPage />} />
          <Route path="settings/:section" element={<SettingsPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}

export default App
