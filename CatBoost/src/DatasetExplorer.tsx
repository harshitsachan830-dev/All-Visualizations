import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { DatasetProfile, FeatureDistribution } from './visualizationTypes'

const EMPTY_FEATURES: DatasetProfile['features'] = []

function DistributionChart({ distribution }: { distribution: FeatureDistribution }) {
  if (distribution.kind === 'histogram') {
    const bins = distribution.bins ?? []
    return <div className="distribution-chart">
      <ResponsiveContainer width="100%" height={480}>
        <BarChart data={bins} margin={{ top: 14, right: 18, bottom: 12, left: 0 }}>
          <CartesianGrid strokeDasharray="3 4" vertical={false} />
          <XAxis dataKey="lower" tickFormatter={(value: number) => Number(value).toPrecision(3)} minTickGap={24} />
          <YAxis allowDecimals={false} />
          <Tooltip labelFormatter={(_, payload) => {
            const bin = payload?.[0]?.payload as { lower: number; upper: number } | undefined
            return bin ? `${bin.lower.toPrecision(4)} to ${bin.upper.toPrecision(4)}` : ''
          }} />
          <Bar dataKey="count" name="Rows" fill="var(--chart-blue)" radius={[4, 4, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
      <p className="chart-explainer">Histogram of observed values. Median {distribution.median?.toPrecision(4)} · mean {distribution.mean?.toPrecision(4)} · range {distribution.minimum?.toPrecision(4)}–{distribution.maximum?.toPrecision(4)}.</p>
    </div>
  }
  const values = distribution.values ?? []
  return <div className="distribution-chart">
    <ResponsiveContainer width="100%" height={Math.max(460, values.length * 38)}>
      <BarChart data={values} layout="vertical" margin={{ top: 8, right: 25, bottom: 8, left: 12 }}>
        <CartesianGrid strokeDasharray="3 4" horizontal={false} />
        <XAxis type="number" allowDecimals={false} />
        <YAxis type="category" dataKey="value" width={150} tick={{ fontSize: 12 }} />
        <Tooltip />
        <Bar dataKey="count" name="Rows" fill="var(--chart-blue)" radius={[0, 4, 4, 0]} />
      </BarChart>
    </ResponsiveContainer>
    <p className="chart-explainer">{distribution.other_count
      ? `Top ${values.length} categories shown. ${distribution.other_count.toLocaleString()} rows belong to other categories.`
      : 'Observed count for each category; missing values are excluded from this chart.'}</p>
  </div>
}

export function DatasetExplorer({ data, target, task, selectedFeature, setSelectedFeature, busy, loadSample, upload }: {
  data: DatasetProfile | null
  target: string
  task: 'classification' | 'regression'
  selectedFeature: string
  setSelectedFeature: (feature: string) => void
  busy: boolean
  loadSample: (path: string) => void
  upload: (file?: File) => void
}) {
  const [view, setView] = useState('Target distribution')
  const features = data?.features ?? EMPTY_FEATURES
  const selected = features.find((feature) => feature.name === selectedFeature) ?? features[0]
  if (!data) return <div className="empty-state">
    <span className="empty-icon">01</span>
    <h2>Start with a dataset</h2>
    <p>Upload a CSV or open a small sample. Dataset profiles and plots use your data, not demo values.</p>
    <div className="empty-actions">
      <label className="button-primary">Upload CSV<input type="file" accept=".csv,text/csv" onChange={(event) => upload(event.target.files?.[0])} disabled={busy} /></label>
      <select aria-label="Load sample CSV" defaultValue="" onChange={(event) => loadSample(event.target.value)} disabled={busy}>
        <option value="" disabled>Choose a sample</option>
        <option value="/samples/customer-lab.csv">Customer Lab · pre-trained</option>
        <option value="/samples/customer-churn.csv">Customer churn</option>
        <option value="/samples/house-prices.csv">House prices</option>
        <option value="/samples/flower-species.csv">Flower species</option>
      </select>
    </div>
  </div>
  return <div className="dataset-page">
    <div className="lab-controls"><label className="lab-field">Data view<select aria-label="Data view" value={view} onChange={(e) => setView(e.target.value)}>
      <option>Target distribution</option><option>Feature distribution</option><option>Data preview</option>
    </select></label>
    {view === 'Feature distribution' && <label className="lab-field">Feature<select aria-label="Profile feature" value={selected?.name ?? ''} onChange={(e) => setSelectedFeature(e.target.value)}>{features.map(({ name }) => <option key={name}>{name}</option>)}</select></label>}
    </div>
    {view === 'Target distribution' && <section className="chart-card data-target-card">
      <div className="chart-title"><b>Target distribution · {target}</b><span>{task === 'classification' ? 'Count per class' : 'Observed target values'}</span></div>
      <DistributionChart distribution={data.target_distribution} />
    </section>}
    {view === 'Feature distribution' &&       <section className="chart-card feature-profile-card">
        {selected ? <>
          <div className="chart-title"><b>{selected.name}</b><span>{selected.type} · {selected.unique.toLocaleString()} unique · {selected.missing.toLocaleString()} missing ({selected.missing_percent.toFixed(1)}%)</span></div>
          <DistributionChart distribution={selected.distribution} />
          {selected.missing === data.rows && <p className="chart-explainer">This column is entirely empty, so there is no value to calculate. Add observed values before imputing it.</p>}
        </> : <p className="empty-copy">No columns match that search.</p>}
      </section>}
    {view === 'Data preview' && <section className="chart-card preview-card">
      <div className="section-inline-heading"><div><h3>First rows</h3><p>Current values from the active dataset.</p></div><label className="button-secondary">Replace CSV<input type="file" accept=".csv,text/csv" onChange={(event) => upload(event.target.files?.[0])} disabled={busy} /></label></div>
      <div className="table-scroll"><table><thead><tr>{features.map((feature) => <th key={feature.name}>{feature.name}</th>)}</tr></thead>
        <tbody>{data.preview.slice(0, 8).map((row, index) => <tr key={index}>{features.map((feature) => <td key={feature.name}>{String(row[feature.name] ?? '—')}</td>)}</tr>)}</tbody>
      </table></div>
    </section>}
  </div>
}
