import { useEffect, useState } from 'react'
import { apiFetch } from './api'

export const axis = (title: string): Record<string, unknown> => ({ title: { text: title }, gridcolor: '#dce4ed', zerolinecolor: '#97a9bd', automargin: true })
export const scene = (x: string, y: string, z: string) => ({ xaxis: axis(x), yaxis: axis(y), zaxis: axis(z), aspectmode: 'cube' })
export const seq = (count: number, start = 0) => Array.from({ length: count }, (_, index) => start + index)
export const mean = (values: number[]) => values.reduce((total, n) => total + n, 0) / values.length
export const display = (value: unknown) => value == null ? 'Missing' : String(value)
export const numeric = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)

export function useLab<T>(path: string, version?: unknown): { data?: T; error?: string } {
  const [state, setState] = useState<{ path: string; version: unknown; data?: T; error?: string }>()
  useEffect(() => {
    if (!path) return
    const controller = new AbortController()
    apiFetch(path, { signal: controller.signal }).then(async (response) => {
      const result = await response.json()
      if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'The server rejected these settings.')
      setState({ path, version, data: result as T })
    }).catch((error: Error) => {
      if (!controller.signal.aborted) setState({ path, version, error: error.message })
    })
    return () => controller.abort()
  }, [path, version])
  return state?.path === path && state.version === version ? state : {}
}

export function Select({ label, value, options, set }: {
  label: string; value: string; options: string[]; set: (value: string) => void
}) {
  return <label className="lab-field">{label}<select aria-label={label} value={value} onChange={(event) => set(event.target.value)}>
    {options.map((option) => <option key={option}>{option}</option>)}
  </select></label>
}

export function Loading({ error }: { error?: string }) {
  return <div className="lab-notice" role={error ? 'alert' : 'status'}>{error ?? 'Computing this view…'}</div>
}
