const configuredApiBaseUrl = (import.meta.env.VITE_API_BASE_URL ?? '').trim()
const apiBaseUrl = (() => {
  if (!configuredApiBaseUrl) return ''
  if (/^https?:\/\//i.test(configuredApiBaseUrl)) return configuredApiBaseUrl.replace(/\/+$/, '')
  const hostname = configuredApiBaseUrl.includes('.')
    ? configuredApiBaseUrl
    : `${configuredApiBaseUrl}.onrender.com`
  return `https://${hostname}`.replace(/\/+$/, '')
})()

export function apiUrl(path: string): string {
  return `${apiBaseUrl}${path.startsWith('/') ? path : `/${path}`}`
}

let workspaceId: string | undefined

function getWorkspaceId() {
  if (workspaceId) return workspaceId
  try {
    const saved = window.sessionStorage.getItem('catboost-workspace')
    if (saved && /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(saved)) {
      workspaceId = saved
      return saved
    }
  } catch {
    // The current page still gets an isolated workspace when storage is blocked.
  }
  workspaceId = crypto.randomUUID()
  try { window.sessionStorage.setItem('catboost-workspace', workspaceId) } catch { /* use the page ID */ }
  return workspaceId
}

export function apiFetch(path: string, init?: RequestInit) {
  const headers = new Headers(init?.headers)
  headers.set('X-Lab-Workspace', getWorkspaceId())
  return fetch(apiUrl(path), { ...init, headers })
}
