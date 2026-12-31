import { useState } from 'react'
import { Download } from 'lucide-react'
import { apiFetch } from './api'
import type { DatasetProfile } from './visualizationTypes'

export type FillMethod = 'recommended' | 'mean' | 'median' | 'mode'
type Change = { column: string; method: Exclude<FillMethod, 'recommended'>; value: string | number | boolean; count: number }
export type FillSummary = { changes: Change[]; filled: number }
const policies: Record<FillMethod, string> = {
  recommended: 'Median for numeric columns and mode for categorical columns.',
  mean: 'The average of observed values. Use on numeric columns.',
  median: 'The middle observed value. Less sensitive to outliers than mean.',
  mode: 'The most frequent observed value. Works with both categories and numbers.',
}

type Props = {
  data: DatasetProfile
  target: string
  task: DatasetProfile['task']
  busy: boolean
  apply: (method: FillMethod, columns: string[]) => Promise<void>
}

export function MissingValues({ data, target, task, busy, apply }: Props) {
  const [method, setMethod] = useState<FillMethod>('recommended')
  const [excluded, setExcluded] = useState<string[]>([])
  const [preview, setPreview] = useState<{ data: DatasetProfile; key: string; result: FillSummary }>()
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const affected = data.features.filter((column) => column.missing > 0)
  const reason = (column: DatasetProfile['features'][number]) => {
    if (column.name === target) return 'Target stays blank'
    if (column.missing === data.rows) return 'No observed values'
    if ((method === 'mean' || method === 'median') && column.type !== 'Numerical') return 'Choose mode or recommended'
    return ''
  }
  const eligible = affected.filter((column) => !reason(column))
  const selected = eligible.filter((column) => !excluded.includes(column.name))
  const columns = selected.map((column) => column.name)
  const count = selected.reduce((total, column) => total + column.missing, 0)
  const key = JSON.stringify({ method, columns, target, task })
  const values = preview?.data === data && preview.key === key
    ? new Map(preview.result.changes.map((change) => [change.column, change.value])) : null

  async function loadPreview() {
    setLoading(true)
    setError('')
    try {
      const response = await apiFetch('/api/dataset/impute/preview', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: key,
      })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Could not preview the fill.')
      setPreview({ data, key, result })
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not preview the fill.')
    } finally {
      setLoading(false)
    }
  }

  async function downloadCsv() {
    setError('')
    try {
      const response = await apiFetch('/api/dataset/csv')
      if (!response.ok) throw new Error('Could not download the current CSV.')
      const url = URL.createObjectURL(await response.blob())
      const link = document.createElement('a')
      link.href = url
      link.download = 'current-dataset.csv'
      link.click()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not download the current CSV.')
    }
  }

  if (!affected.length) return <section className="workspace-card fill-card">
    <div className="fill-heading"><div><h2>No missing values</h2><p>You can train with this CSV or download the current version.</p></div>
      <button className="button-secondary" onClick={() => void downloadCsv()}><Download size={16} /> Download current CSV</button></div>
    {error && <p className="fill-error" role="alert">{error}</p>}
  </section>

  return <section className="workspace-card fill-card" aria-labelledby="fill-heading">
    <div className="fill-heading"><div><h2 id="fill-heading">Fill missing values</h2>
      <p>{data.missing.toLocaleString()} blank {data.missing === 1 ? 'cell' : 'cells'} across {affected.length} {affected.length === 1 ? 'column' : 'columns'}.</p></div>
      <button className="button-secondary" onClick={() => void downloadCsv()}><Download size={16} /> Download current CSV</button></div>
    <fieldset className="fill-controls" disabled={busy || loading}>
      <label className="lab-field">Fill method<select aria-label="Fill method" value={method} onChange={(event) => { setMethod(event.target.value as FillMethod); setError('') }}>
        <option value="recommended">Recommended</option><option value="mean">Mean</option><option value="median">Median</option><option value="mode">Mode</option>
      </select></label>
      <p>{policies[method]}</p>
    </fieldset>
    <div className="fill-table">
      <table>
        <thead><tr>
          <th scope="col"><input aria-label="Select all eligible columns" type="checkbox"
            checked={eligible.length > 0 && eligible.length === selected.length}
            disabled={!eligible.length || busy || loading}
            onChange={(event) => {
              const checked = event.target.checked
              const allowed = new Set(eligible.map((column) => column.name))
              setExcluded((previous) => checked ? previous.filter((name) => !allowed.has(name)) : [...new Set([...previous, ...allowed])])
            }} /></th>
          <th scope="col">Column</th><th scope="col">Missing</th><th scope="col">Method</th>{values && <th scope="col">Fill value</th>}
        </tr></thead>
        <tbody>{affected.map((column) => {
          const blocked = reason(column)
          const chosen = !blocked && !excluded.includes(column.name)
          const strategy = method === 'recommended' ? column.type === 'Numerical' ? 'median' : 'mode' : method
          const replacement = values?.get(column.name)
          return <tr key={column.name}>
            <td><input type="checkbox" aria-label={`Fill ${column.name}`} checked={chosen} disabled={Boolean(blocked) || busy || loading}
              onChange={(event) => {
                const checked = event.target.checked
                setExcluded((previous) => checked ? previous.filter((name) => name !== column.name) : [...previous, column.name])
              }} /></td>
            <th scope="row">{column.name}<small>{column.type}</small></th>
            <td>{column.missing.toLocaleString()} <span className="fill-percent">({column.missing_percent.toFixed(1)}%)</span></td>
            <td>{blocked || (chosen ? strategy[0].toUpperCase() + strategy.slice(1) : 'Unselected')}</td>
            {values && <td>{replacement === undefined ? '—' : String(replacement)}</td>}
          </tr>
        })}</tbody>
      </table>
    </div>
    <div className="fill-actions">
      <p>Fills use observed values in this CSV. Missing target labels stay blank.</p>
      <button className="button-secondary" disabled={!count || busy || loading} onClick={() => void loadPreview()}>{loading ? 'Calculating…' : 'Preview fill'}</button>
      <button className="button-primary" disabled={!count || busy || loading} onClick={() => { setError(''); void apply(method, columns) }}>
        {busy ? 'Filling…' : `Fill ${count.toLocaleString()} ${count === 1 ? 'cell' : 'cells'}`}
      </button>
    </div>
    {error && <p className="fill-error" role="alert">{error}</p>}
  </section>
}
