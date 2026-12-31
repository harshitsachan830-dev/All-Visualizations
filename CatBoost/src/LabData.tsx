import { useState } from 'react'
import { LabPlot, blue, orange, scale, type Trace } from './LabPlot'
import { Select, Loading, axis, display, mean, numeric, seq, useLab } from './labControls'
import type { DatasetProfile } from './visualizationTypes'

type Value = string | number | boolean | null
type Rows = { rows: number[]; columns: Record<string, Value[]>; total: number }
const modes = ['Distribution', 'Group distributions', 'Scatter and density', 'Scatter matrix', 'Associations', 'Missingness', 'Category combinations', 'Parallel coordinates', 'Parallel categories']
const quantile = (sorted: number[], p: number) => sorted[Math.floor((sorted.length - 1) * p)]

export function LabData({ profile, target, setSample }: { profile: DatasetProfile; target: string; setSample: (row: number) => void }) {
  const [mode, setMode] = useState(modes[0])
  const [primary, setPrimary] = useState('')
  const [secondary, setSecondary] = useState('')
  const [style, setStyle] = useState('')
  const [bins, setBins] = useState(20)
  const { data, error } = useLab<Rows>('/api/lab/rows?' + new URLSearchParams({ target }), profile)
  const fields = profile.features.map(({ name }) => name)
  const numbers = profile.features.filter(({ type }) => type === 'Numerical').map(({ name }) => name)
  const categories = fields.filter((name) => !numbers.includes(name))
  const eligible = mode === modes[6] ? categories : [modes[1], modes[2]].includes(mode) ? numbers : fields
  const x = eligible.includes(primary) ? primary : eligible[0]
  const y = eligible.includes(secondary) && secondary !== x ? secondary : eligible.find((name) => name !== x)
  const styles = mode === modes[0] ? ['Histogram', 'Density estimate', 'Cumulative proportion']
    : mode === modes[1] ? ['Box', 'Violin', 'Strip'] : mode === modes[2] ? ['Points', 'Density'] : mode === modes[4] ? ['Pearson', 'Spearman', 'Cramér V'] : []
  const variant = styles.includes(style) ? style : styles[0]
  const controls = <div className="lab-controls">
    <Select label="View" value={mode} options={modes} set={setMode} />
    {[modes[0], modes[1], modes[2], modes[6]].includes(mode) && <Select label="Feature" value={x ?? ''} options={eligible} set={setPrimary} />}
    {[modes[2], modes[6]].includes(mode) && <Select label="Second feature" value={y ?? ''} options={eligible.filter((name) => name !== x)} set={setSecondary} />}
    {!!styles.length && <Select label="Display" value={variant} options={styles} set={setStyle} />}
    {mode === modes[0] && variant === 'Histogram' && <label className="lab-field">Bins · {bins}<input type="range" min="5" max="60" value={bins} onChange={(e) => setBins(+e.target.value)} /></label>}
  </div>
  if (!data) return <>{controls}<Loading error={error} /></>
  const values = data.columns
  const sampleNote = `${data.rows.length.toLocaleString()} of ${data.total.toLocaleString()} CSV rows. `
  const traces: Trace[] = []
  const layout: Trace = {}
  const labels = values[target].map(display)
  const groups = [...new Set(labels)].slice(0, 12)
  let note = sampleNote
  if (mode === modes[0] && x) {
    const observed = values[x].filter(numeric).sort((a, b) => a - b)
    layout.xaxis = axis(x)
    if (!numbers.includes(x)) {
      const counts = Object.entries(tally(values[x])).sort((a, b) => b[1] - a[1])
      const top = counts.slice(0, 15)
      if (counts.length > 15) top.push(['Other levels', counts.slice(15).reduce((sum, entry) => sum + entry[1], 0)])
      traces.push({ type: 'bar', x: top.map(([label]) => label), y: top.map(([, count]) => count) })
      layout.yaxis = axis('Rows')
      note += 'The 15 most frequent levels are shown separately.'
    } else if (observed.length && variant === 'Cumulative proportion') {
      traces.push({ x: observed, y: seq(observed.length, 1).map((n) => n / observed.length), line: { shape: 'hv', width: 3 } })
      layout.yaxis = axis('Fraction at or below value')
      note += 'Read upward from any value to see its percentile.'
    } else if (observed.length && variant === 'Density estimate') {
      const min = observed[0], max = observed.at(-1)!
      const spread = Math.sqrt(mean(observed.map((v) => (v - mean(observed)) ** 2)))
      const h = Math.max(spread * observed.length ** -.2, Math.abs(min) * .00001, .00001)
      const grid = seq(120).map((i) => min - 3 * h + (max - min + 6 * h) * i / 119)
      traces.push({ x: grid, y: grid.map((v) => mean(observed.map((n) => Math.exp(-.5 * ((v - n) / h) ** 2))) / (h * Math.sqrt(2 * Math.PI))), fill: 'tozeroy' })
      layout.yaxis = axis('Gaussian density estimate')
    } else if (observed.length) {
      traces.push({ type: 'histogram', x: observed, nbinsx: bins })
      layout.yaxis = axis('Rows')
      note += `Middle half: ${quantile(observed, .25)?.toPrecision(4)} to ${quantile(observed, .75)?.toPrecision(4)}.`
    }
  } else if (mode === modes[1] && x) {
    const grouped = groups.length > 10 ? ['All rows'] : groups
    for (const name of grouped) {
      const indices = data.rows.flatMap((_, i) => (name === 'All rows' || labels[i] === name) && numeric(values[x][i]) ? [i] : [])
      const series = indices.map((i) => values[x][i])
      traces.push(variant === 'Strip' ? { type: 'scatter', mode: 'markers', x: series, y: indices.map(() => name), name, customdata: indices.map((i) => data.rows[i]) }
        : { type: variant.toLowerCase(), x: series, name, boxpoints: 'outliers', points: 'outliers', orientation: 'h' })
    }
    layout.xaxis = axis(x)
    note += grouped.length === 1 ? 'All rows are pooled for a target with many distinct values.' : 'Compare the spread and center across target groups.'
  } else if (mode === modes[2] && x && y) {
    if (variant === 'Density') traces.push({ type: 'histogram2d', x: values[x], y: values[y], colorscale: scale, colorbar: { title: { text: 'Rows' } } })
    else if (groups.length <= 10) for (const name of groups) {
      const indices = data.rows.flatMap((_, i) => labels[i] === name ? [i] : [])
      traces.push({ type: 'scattergl', mode: 'markers', name, x: indices.map((i) => values[x][i]), y: indices.map((i) => values[y][i]), customdata: indices.map((i) => data.rows[i]) })
    } else traces.push({ type: 'scattergl', mode: 'markers', x: values[x], y: values[y], customdata: data.rows, marker: { color: values[target], colorscale: scale, showscale: true, colorbar: { title: { text: target } } } })
    Object.assign(layout, { xaxis: axis(x), yaxis: axis(y), dragmode: 'lasso' })
    note += 'Select a point to make its CSV row the active row in the lab.'
  } else if (mode === modes[3] && numbers.length >= 2) {
    traces.push({ type: 'splom', dimensions: numbers.slice(0, 6).map((name) => ({ label: name, values: values[name] })), marker: { color: blue, opacity: .6 }, diagonal: { visible: false } })
    note += 'Compare pairwise relationships for the first six numeric columns.'
  } else if (mode === modes[4]) {
    const names = (variant === 'Cramér V' ? categories : numbers).slice(0, 16)
    if (names.length) traces.push({ type: 'heatmap', x: names, y: names, z: names.map((a) => names.map((b) => association(values[a], values[b], variant))), zmin: variant === 'Cramér V' ? 0 : -1, zmax: 1, colorscale: variant === 'Cramér V' ? scale : 'RdBu', hoverongaps: false })
    note += 'Pairwise complete rows, up to 16 features. Constant or insufficient pairs are blank.'
  } else if (mode === modes[5]) {
    const names = fields.filter((name) => profile.features.find((f) => f.name === name)?.missing).slice(0, 28)
    const sorted = seq(data.rows.length).sort((a, b) => names.filter((name) => values[name][b] == null).length - names.filter((name) => values[name][a] == null).length)
    if (names.length) traces.push({ type: 'heatmap', x: sorted.map((i) => String(data.rows[i])), y: names, z: names.map((name) => sorted.map((i) => Number(values[name][i] == null))), colorscale: [[0, '#eef4fb'], [1, orange]], showscale: false, hovertemplate: 'CSV row %{x}<br>%{y}<br>Missing flag %{z}<extra></extra>' })
    layout.xaxis = { ...axis('Rows sorted by missing fields'), type: 'category', showticklabels: false }
    note += 'Orange cells are missing. Up to 28 affected columns are shown.'
  } else if (mode === modes[6] && x && y) {
    const levels = (name: string) => {
      const counts = tally(values[name])
      return Object.keys(counts).sort((a, b) => counts[b] - counts[a]).slice(0, 12)
    }
    const a = levels(x), b = levels(y)
    const table = b.map((v) => a.map((u) => values[x].filter((value, i) => display(value) === u && display(values[y][i]) === v).length))
    traces.push({ type: 'heatmap', x: a, y: b, z: table, colorscale: scale, texttemplate: '%{z}' })
    Object.assign(layout, { xaxis: axis(x), yaxis: axis(y) })
    note += 'Counts for the 12 most frequent levels of each feature.'
  } else if (mode === modes[7] && numbers.length >= 2) {
    const names = numbers.slice(0, 8)
    const complete = data.rows.flatMap((_, i) => names.every((name) => numeric(values[name][i])) ? [i] : [])
    if (complete.length) traces.push({ type: 'parcoords', dimensions: names.map((name) => ({ label: name, values: complete.map((i) => values[name][i]) })), line: { color: complete.map((i) => numeric(values[target][i]) ? values[target][i] : groups.indexOf(labels[i])), colorscale: scale } })
    note += 'Drag on an axis to brush a range. Lines use up to eight numeric fields with complete values.'
  } else if (mode === modes[8] && categories.length >= 2) {
    traces.push({ type: 'parcats', dimensions: categories.slice(0, 5).map((name) => {
      const counts = tally(values[name])
      const top = Object.keys(counts).sort((a, b) => counts[b] - counts[a]).slice(0, 8)
      return { label: name, values: values[name].map((v) => top.includes(display(v)) ? display(v) : 'Other levels') }
    }), line: { color: labels.map((label) => groups.indexOf(label)), colorscale: scale } })
    note += 'Band width shows row count. Rare levels are grouped.'
  }
  return <div className="lab-stack">{controls}{traces.length ? <LabPlot title={mode} note={note} traces={traces} layout={layout} onPoint={setSample} />
    : <Loading error="This dataset has no usable values or does not contain enough features for this view." />}</div>
}

function tally(values: unknown[]) {
  const counts: Record<string, number> = Object.create(null)
  for (const value of values) { const key = display(value); counts[key] = (counts[key] ?? 0) + 1 }
  return counts
}

function rank(values: number[]) {
  const sorted = values.map((value, index) => ({ value, index })).sort((a, b) => a.value - b.value)
  const result = Array<number>(values.length)
  for (let low = 0; low < sorted.length;) {
    let high = low + 1
    while (sorted[high]?.value === sorted[low].value) high++
    for (let i = low; i < high; i++) result[sorted[i].index] = (low + high - 1) / 2
    low = high
  }
  return result
}

function association(a: Value[], b: Value[], mode: string) {
  const pairs = a.flatMap((v, i) => v != null && b[i] != null ? [[v, b[i]]] : [])
  if (pairs.length < 3) return null
  if (mode === 'Cramér V') {
    const ca = tally(pairs.map((p) => p[0])), cb = tally(pairs.map((p) => p[1]))
    const dimensions = Math.min(Object.keys(ca).length - 1, Object.keys(cb).length - 1)
    if (dimensions < 1 || Object.keys(ca).length * Object.keys(cb).length > 2500) return null
    const joint = tally(pairs.map((p) => JSON.stringify(p.map(display))))
    let chi = 0
    for (const x of Object.keys(ca)) for (const y of Object.keys(cb)) {
      const expected = ca[x] * cb[y] / pairs.length
      chi += ((joint[JSON.stringify([x, y])] ?? 0) - expected) ** 2 / expected
    }
    return Math.sqrt(chi / (pairs.length * dimensions))
  }
  const x = pairs.map((p) => Number(p[0])), y = pairs.map((p) => Number(p[1]))
  const rx = mode === 'Spearman' ? rank(x) : x, ry = mode === 'Spearman' ? rank(y) : y
  const mx = mean(rx), my = mean(ry)
  const denominator = Math.sqrt(mean(rx.map((v) => (v - mx) ** 2)) * mean(ry.map((v) => (v - my) ** 2)))
  return denominator ? mean(rx.map((v, i) => (v - mx) * (ry[i] - my))) / denominator : null
}
