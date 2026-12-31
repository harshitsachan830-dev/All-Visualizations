import { useState } from 'react'
import { apiFetch } from './api'
import { LabPlot, blue, orange, scale, type Trace } from './LabPlot'
import { Select, Loading, axis, scene, useLab } from './labControls'
import type { DatasetProfile, PredictionResult, TrainingResult } from './visualizationTypes'

type Explained = {
  rows: number[]; features: Record<string, (number | string | null)[]>; shap: number[];
  pairs: { first: string; second: string; strength: number }[];
  scores: { name: string; mean: number; sd: number }[]; metric: string; count: number;
}
type Props = { result: TrainingResult; profile: DatasetProfile; sample: number; setSample: (row: number) => void; prediction: PredictionResult | null }
const modes = ['SHAP dependence', '3D SHAP point cloud', 'Native feature interactions', 'Permutation importance', 'What-if prediction']

export function LabExplain({ result, profile, sample, setSample, prediction }: Props) {
  const [mode, setMode] = useState(modes[0])
  const [feature, setFeature] = useState('')
  const [color, setColor] = useState('')
  const [index, setIndex] = useState(0)
  const names = result.importance.map((item) => item.feature)
  const numeric = profile.features.filter((item) => item.type === 'Numerical' && names.includes(item.name)).map((item) => item.name)
  const eligible = mode === modes[1] ? numeric : names
  const selected = eligible.includes(feature) ? feature : eligible[0]
  const colorField = numeric.includes(color) && color !== selected ? color : numeric.find((name) => name !== selected)
  const labels = result.evaluation.labels?.map(String) ?? []
  const classIndex = labels.length === 2 ? 1 : labels[index] ? index : 0
  const method = mode === modes[2] ? 'interaction' : mode === modes[3] ? 'permutation' : 'dependence'
  const available = mode !== modes[1] || numeric.length >= 2
  const { data, error } = useLab<Explained>(available && selected && mode !== modes[4]
    ? '/api/lab/explain?' + new URLSearchParams({ method, feature: selected, class_index: String(classIndex) }) : '', result)
  const controls = <div className="lab-controls"><Select label="Explanation view" value={mode} options={modes} set={setMode} />
    {method === 'dependence' && mode !== modes[4] && <><Select label="SHAP feature" value={selected} options={eligible} set={setFeature} />
      <Select label={mode === modes[1] ? 'Second spatial feature' : 'Color by'} value={colorField ?? ''} options={numeric.filter((name) => name !== selected)} set={setColor} />
      {labels.length > 2 && <Select label="Raw score class" value={labels[classIndex]} options={labels} set={(name) => setIndex(labels.indexOf(name))} />}</>}
  </div>
  if (mode === modes[4]) return <div className="lab-stack">{controls}{prediction
    ? <WhatIf key={JSON.stringify([sample, prediction.input])} prediction={prediction} profile={profile} />
    : <Loading error="Open the row explanation to load the selected row first." />}</div>
  if (!data) return <div className="lab-stack">{controls}<Loading error={!available ? 'This plot needs two numeric input features.' : error} /></div>
  const traces: Trace[] = []
  let layout: Trace = {}
  let note = ''
  if (method === 'interaction') {
    const features = [...new Set(data.pairs.flatMap(({ first, second }) => [first, second]))].slice(0, 20)
    const pairs = new Map(data.pairs.flatMap(({ first, second, strength }) => [[JSON.stringify([first, second]), strength], [JSON.stringify([second, first]), strength]]))
    if (features.length) traces.push({ type: 'heatmap', x: features, y: features, z: features.map((a) => features.map((b) => pairs.get(JSON.stringify([a, b])) ?? null)), colorscale: scale, hoverongaps: false })
    note = 'CatBoost native global interaction strength. Empty cells are outside the displayed pairs.'
  } else if (method === 'permutation') {
    const ordered = [...data.scores].reverse()
    traces.push({ type: 'bar', orientation: 'h', y: ordered.map((v) => v.name), x: ordered.map((v) => v.mean), error_x: { type: 'data', array: ordered.map((v) => v.sd) }, marker: { color: ordered.map((v) => v.mean >= 0 ? blue : orange) } })
    layout = { xaxis: axis(`Increase in held-out ${data.metric}`), yaxis: axis('Feature') }
    note = `Five shuffles per feature on ${data.count} held-out rows. Error bars show standard deviation. Correlated features can share predictive information.`
  } else {
    const three = mode === modes[1]
    const colorValues = colorField ? data.features[colorField] : undefined
    traces.push({ type: three ? 'scatter3d' : 'scatter', mode: 'markers', x: data.features[selected], y: three ? colorValues : data.shap, z: three ? data.shap : undefined,
      customdata: data.rows, marker: { color: three ? data.shap : colorValues ?? blue, size: three ? 5 : 9, opacity: .76, showscale: Boolean(colorValues) || three, colorscale: three ? 'RdBu' : scale, cmid: three ? 0 : undefined, colorbar: { title: { text: three ? 'Signed SHAP' : colorField } } } })
    layout = { xaxis: axis(selected), yaxis: axis('Signed SHAP value'), scene: scene(selected, colorField ?? '', 'Signed SHAP value') }
    note = `${data.rows.length} sampled held-out rows. Contributions are in raw model units${labels.length ? ` for class ${labels[classIndex]}` : ''}. Select a point to explain that row.`
  }
  return <div className="lab-stack">{controls}{traces.length ? <LabPlot title={mode} note={note} traces={traces} layout={layout} onPoint={setSample} /> : <Loading error="The fitted model did not return interactions for this view." />}</div>
}

function WhatIf({ prediction, profile }: { prediction: PredictionResult; profile: DatasetProfile }) {
  const [edits, setEdits] = useState<Record<string, string>>({})
  const [updated, setUpdated] = useState<PredictionResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const features = profile.features.filter((field) => Object.hasOwn(prediction.input, field.name))
  async function apply() {
    setError('')
    setBusy(true)
    try {
      const row = { ...prediction.input }
      for (const field of features) {
        if (!Object.hasOwn(edits, field.name)) continue
        row[field.name] = edits[field.name] === '' ? null : field.type === 'Numerical' ? Number(edits[field.name]) : edits[field.name]
      }
      const response = await apiFetch('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ row }) })
      if (!response.ok) throw new Error('Could not score this edited row.')
      setUpdated(await response.json() as PredictionResult)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not score this edited row.')
    } finally { setBusy(false) }
  }
  const comparable = updated && updated.raw_output_class === prediction.raw_output_class
  const baseline = new Map(prediction.contributions.map((item) => [item.feature, item.shap_value]))
  return <><form className="lab-controls" onSubmit={(e) => { e.preventDefault(); void apply() }}>
    {features.map((field) => <label className="lab-field" key={field.name}>{field.name}<input type={field.type === 'Numerical' ? 'number' : 'text'} step="any" value={edits[field.name] ?? String(prediction.input[field.name] ?? '')}
       onChange={(e) => { setUpdated(null); setEdits({ ...edits, [field.name]: e.target.value }) }} /></label>)}
    <button className="button-primary" disabled={busy}>{busy ? 'Scoring…' : 'Score edited row'}</button>
    {error && <p role="alert">{error}</p>}
  </form><div className="lab-notice"><strong>Original prediction {String(prediction.prediction)}</strong>{updated && <p>Edited prediction {String(updated.prediction)}. {Object.entries(updated.probabilities ?? {}).map(([label, v]) => `P(${label}) ${v.toFixed(3)}`).join(' · ')}</p>}</div>
    {updated?.leaf_ids && prediction.leaf_ids && <details className="lab-notice"><summary>Leaf paths for the first {updated.leaf_ids.length} trees</summary>
      <table><thead><tr><th>Tree</th><th>Original leaf</th><th>Edited leaf</th></tr></thead>
        <tbody>{updated.leaf_ids.map((leaf, i) => <tr key={i}><th>{i + 1}</th><td>{prediction.leaf_ids?.[i]}</td><td>{leaf}</td></tr>)}</tbody></table></details>}
    {comparable && <LabPlot title="How the edit changed the explanation" note="Change in signed SHAP contribution for the same raw model output." traces={[{ type: 'bar', x: updated.contributions.map((item) => item.feature), y: updated.contributions.map((item) => item.shap_value - (baseline.get(item.feature) ?? 0)) }]} layout={{ xaxis: axis('Feature'), yaxis: axis('SHAP change') }} />}</>
}
