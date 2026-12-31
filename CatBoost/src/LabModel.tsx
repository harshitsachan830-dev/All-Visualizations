import { useEffect, useState } from 'react'
import { LabPlot, blue, orange, teal, scale, type Trace } from './LabPlot'
import { Select, Loading, axis, scene, seq, useLab } from './labControls'
import type { DatasetProfile, TrainingResult } from './visualizationTypes'

type ModelProps = { result: TrainingResult; sample: number; setSample: (n: number) => void; profile: DatasetProfile }
type Geometry = { support?: { x?: number[]; y?: number[]; rows?: number[]; actual?: unknown[]; scores?: number[] }; stage: number; axes: number[][]; coordinates: number[][]; values: number[]; lines: number[][]; error: number[]; actual: unknown[]; rows: number[]; reference_count: number; fixed: Record<string, unknown>; class: unknown }
type Projection = { axes: number[][]; rows: number[]; values: unknown[]; variance: number[]; features: string[]; loadings: number[][] }

export function GeometryLab({ result, sample, setSample, profile, openOverlays }: ModelProps & { openOverlays: () => void }) {
  const views = ['2D decision slice', '3D response surface', '3D response volume', '4D/5D held-out scatter', 'ICE and PDP', '2D partial dependence', 'PCA projection', 't-SNE projection']
  const [viewIndex, setView] = useState(result.task === 'regression' ? 1 : 0)
  const [choices, setChoices] = useState<string[]>([])
  const [classIndex, setClass] = useState(result.evaluation.labels?.length === 2 ? 1 : 0)
  const [stage, setStage] = useState(result.iterations)
  const [anchor, setAnchor] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(650)
  const [dimension, setDimension] = useState('3D')
  const [threshold, setThreshold] = useState(.5)
  const [volumeLevel, setVolumeLevel] = useState(50)
  const [overlay, setOverlay] = useState(true)
  const [regionMode, setRegionMode] = useState('Class regions')
  const [encoding, setEncoding] = useState('Prediction')
  const fields = profile.features.filter((f) => f.name !== result.target && f.type === 'Numerical' && f.unique > 1 && (!result.settings?.features || result.settings.features.includes(f.name))).map((f) => f.name)
  const names: string[] = []
  for (let i = 0; i < 3; i++) names.push(fields.includes(choices[i]) && !names.includes(choices[i]) ? choices[i] : fields.find((name) => !names.includes(name)) ?? '')
  const [x, y, z] = names
  const labels = result.evaluation.labels?.map(String) ?? []
  const index = labels[classIndex] ? classIndex : 0
  const mode = ['slice', 'slice', 'volume', 'points', 'ice', 'pdp'][viewIndex]
  const projection = viewIndex > 5
  const treeCount = Math.min(stage, result.iterations)
  const query = new URLSearchParams({ x, y, z, mode: mode ?? '', class_index: String(index), stage: String(treeCount), anchor: String(anchor ? sample : 0) })
  const required = mode === 'ice' ? 1 : ['volume', 'points'].includes(mode) ? 3 : 2
  const shape = useLab<Geometry>(!projection && fields.length >= required ? '/api/lab/geometry?' + query : '', result)
  const projected = useLab<Projection>(projection ? '/api/lab/projection?method=' + encodeURIComponent(viewIndex === 6 ? 'PCA' : 't-SNE') : '', result)
  const canReplay = viewIndex <= 2
  useEffect(() => {
    if (!playing || !canReplay) return
    const timer = window.setInterval(() => setStage((value) => value >= result.iterations ? 1 : Math.min(result.iterations, value + Math.max(1, Math.ceil(result.iterations / 30)))), speed)
    return () => window.clearInterval(timer)
  }, [playing, speed, canReplay, result.iterations])
  const controls = <div className="lab-controls">
    <Select label="View" value={views[viewIndex]} options={views} set={(value) => { setView(views.indexOf(value)); setPlaying(false) }} />
    {!projection && seq(required).map((i) => <Select key={i} label={['X axis', 'Y axis', 'Z axis'][i]} value={names[i]} options={fields.filter((f) => f === names[i] || !names.slice(0, required).includes(f))} set={(value) => setChoices(names.map((name, position) => i === position ? value : name))} />)}
    {viewIndex <= 1 && <div className="geometry-dimension" role="group" aria-label="Plot dimension">
      <button type="button" aria-pressed={viewIndex === 0} onClick={() => { setView(0); setPlaying(false) }}>2D</button>
      <button type="button" aria-pressed={viewIndex === 1} onClick={() => { setView(1); setPlaying(false) }}>3D</button>
    </div>}
    {labels.length > 0 && !projection && <Select label="Probability for" value={labels[index]} options={labels} set={(value) => setClass(labels.indexOf(value))} />}
    {(projection || viewIndex === 3) && <Select label="Spatial axes" value={dimension} options={['3D', '2D']} set={setDimension} />}
    {viewIndex === 3 && <Select label="Marker color" value={encoding} options={['Prediction', 'Signed error']} set={setEncoding} />}
    {canReplay && <>
      <label className="lab-field">Trees used · {treeCount}<input type="range" min="1" max={result.iterations} value={treeCount} onChange={(e) => setStage(+e.target.value)} /></label>
      <button className="button-secondary" onClick={() => setPlaying(!playing)}>{playing ? 'Pause replay' : 'Play replay'}</button>
      <details className="geometry-options">
        <summary>Display options</summary>
        <div className="geometry-option-panel">
          <Select label="Fixed inputs" value={anchor ? 'Selected CSV row' : 'Training median / mode'} options={['Training median / mode', 'Selected CSV row']} set={(value) => setAnchor(value === 'Selected CSV row')} />
          <Select label="Replay speed" value={speed === 350 ? 'Fast' : speed === 1200 ? 'Slow' : 'Normal'} options={['Normal', 'Fast', 'Slow']} set={(value) => setSpeed(value === 'Fast' ? 350 : value === 'Slow' ? 1200 : 650)} />
          {viewIndex === 0 && <label className="geometry-checkbox"><input type="checkbox" checked={overlay} onChange={(event) => setOverlay(event.target.checked)} /> Show held-out rows</label>}
          {viewIndex === 0 && labels.length === 2 && <Select label="Shading" value={regionMode} options={['Class regions', 'Probability']} set={setRegionMode} />}
          {viewIndex === 0 && !!labels.length && <label className="lab-field">Decision threshold · {threshold.toFixed(2)}<input type="range" min=".01" max=".99" step=".01" value={threshold} onChange={(e) => setThreshold(+e.target.value)} /></label>}
          <button className="button-secondary" onClick={openOverlays}>Open surface overlays</button>
        </div>
      </details>
    </>}
    {viewIndex === 2 && <label className="lab-field">Iso level · {volumeLevel}% of scale<input type="range" min="1" max="99" value={volumeLevel} onChange={(e) => setVolumeLevel(+e.target.value)} /></label>}
  </div>
  const [previousFrame, setPreviousFrame] = useState<{ view: number; fields: string; result: TrainingResult; data: Geometry }>()
  const frameKey = [x, y, z, index, anchor, anchor ? sample : 0].join('|')
  useEffect(() => {
    if (shape.data) setPreviousFrame({ view: viewIndex, fields: frameKey, result, data: shape.data })
  }, [shape.data, frameKey, result, viewIndex])
  const data = shape.data ?? (!shape.error && previousFrame?.view === viewIndex && previousFrame.fields === frameKey && previousFrame.result === result ? previousFrame.data : undefined)
  const output = labels.length ? `Chance of ${labels[index]}` : result.target
  const tip = [
    'Hover over the background for a prediction, or click a validation dot to select that row.',
    'Drag to rotate. Compare a high and a low region to see which inputs change the prediction.',
    'Adjust the level to see where predictions reach a different value.',
    'Click a point, then open Feature importance → Row explanation for that row.',
    'Compare the thin lines. If they diverge, the same change affects rows differently.',
    'Change either axis to see the average prediction over another pair of inputs.',
    'Rotate or switch to 2D. Look for groups, then check the loadings to see which inputs contributed.',
    'Look for nearby rows with the same label. Distances between far-apart groups can be misleading.',
  ][viewIndex]
  let content
  if (projection) {
    const p = projected.data
    const components = seq(3, 1).map((i) => `${viewIndex === 6 ? 'PC' : 't-SNE '}${i}${p?.variance.length ? ` (${(100 * p.variance[i - 1]).toFixed(1)}%)` : ''}`)
    if (p) {
      const groups = labels.length ? labels : ['Held-out rows']
      content = <><LabPlot title={views[viewIndex]} tip={tip} note={viewIndex === 6 ? 'PCA and standardization were fitted on complete training rows. Points are held-out rows.' : 'Exploratory t-SNE fitted to the displayed held-out sample. Nearby points can indicate local similarity.'}
        traces={groups.map((name) => {
          const indices = seq(p.rows.length).filter((i) => !labels.length || String(p.values[i]) === name)
          return { type: dimension === '3D' ? 'scatter3d' : 'scattergl', mode: 'markers', name, x: indices.map((i) => p.axes[0][i]), y: indices.map((i) => p.axes[1][i]), z: indices.map((i) => p.axes[2][i]), customdata: indices.map((i) => p.rows[i]), marker: { size: 5, opacity: .85, ...(!labels.length ? { color: indices.map((i) => p.values[i]), colorscale: scale, showscale: true } : {}) } }
        })} layout={{ scene: scene(components[0], components[1], components[2]), xaxis: axis(components[0]), yaxis: axis(components[1]) }} onPoint={setSample} />
        {!!p.loadings.length && <details className="lab-notice"><summary>PCA feature loadings</summary><table><thead><tr><th>Feature</th>{components.map((v) => <th key={v}>{v}</th>)}</tr></thead><tbody>{p.features.map((name, i) => <tr key={name}><th>{name}</th>{p.loadings.map((row, j) => <td key={j}>{row[i].toFixed(3)}</td>)}</tr>)}</tbody></table></details>}</>
    } else content = <Loading error={projected.error} />
  } else if (!data) content = <Loading error={fields.length < required ? `Choose a dataset with at least ${required} varying numeric inputs for this view.` : shape.error} />
  else {
    const chartAxes = { xaxis: axis(x), yaxis: axis(y), scene: scene(x, y, viewIndex === 2 || viewIndex === 3 ? z : output) }
    const low = labels.length ? 0 : Math.min(...data.values), high = labels.length ? 1 : Math.max(...data.values)
    const probabilityScale = { zmin: low, zmax: high, cmin: low, cmax: high, colorscale: scale, colorbar: { title: { text: output } } }
    const rows = data.axes[1]?.map((_, i) => data.values.slice(i * data.axes[0].length, (i + 1) * data.axes[0].length))
    const traces: Trace[] = []
    let note = `Fitted model · ${data.stage} trees · ${output}. `
    if (viewIndex === 0 || viewIndex === 5) {
      const regions = viewIndex === 0 && labels.length === 2 && regionMode === 'Class regions'
      const palette = ['#174fc9', '#c74b03', '#0b8075', '#6b3ac2']
      const fills = ['#dce9ff', '#ffecd9']
      const other = index === 0 ? 1 : 0
      traces.push(regions
        ? { type: 'heatmap', x: data.axes[0], y: data.axes[1], z: rows?.map((row) => row.map((v) => Number(v >= threshold))),
            customdata: rows, zmin: 0, zmax: 1, colorscale: [[0, fills[other]], [.4999, fills[other]], [.5, fills[index]], [1, fills[index]]], showscale: false, zsmooth: false,
            hovertemplate: `${x}: %{x}<br>${y}: %{y}<br>${output}: %{customdata:.3f}<extra></extra>` }
        : { type: 'heatmap', x: data.axes[0], y: data.axes[1], z: rows, ...probabilityScale, zsmooth: false })
      if (viewIndex === 0 && labels.length && !regions) traces.push({ type: 'contour', x: data.axes[0], y: data.axes[1], z: rows, contours: { start: threshold, end: threshold, size: .01, coloring: 'none' }, line: { color: '#a94810', width: 2 }, showscale: false, hoverinfo: 'skip' })
      const support = data.support
      if (viewIndex === 0 && overlay && support?.x && support.actual && support.scores) {
        const actual = support.actual
        const scores = support.scores
        const groups = labels.length ? labels : ['Held-out rows']
        for (const [group, name] of groups.entries()) {
          const selectedRows = actual.flatMap((value, i) => !labels.length || String(value) === name ? [i] : [])
          traces.push({ type: 'scatter', mode: 'markers', name: labels.length ? `Class ${name}` : name,
            x: selectedRows.map((i) => support.x?.[i]), y: selectedRows.map((i) => support.y?.[i]), customdata: selectedRows.map((i) => support.rows?.[i]),
            text: selectedRows.map((i) => `Actual ${String(actual[i])} · Row score ${scores[i].toPrecision(4)}`),
            marker: { size: 9, color: palette[group % palette.length], line: { color: '#fff', width: 1.25 },
              symbol: selectedRows.map((i) => labels.length && (name === labels[index]) !== (scores[i] >= threshold) ? 'x' : 'circle') } })
        }
        note += 'Dots show actual labels from rows reserved for evaluation. Crosses mark errors at the selected threshold. '
      }
      if (regions) note += `Blue shading predicts ${labels[0]}; orange shading predicts ${labels[1]}. `
      note += viewIndex === 5 ? `The surface averages responses over ${data.reference_count} held-out reference rows. Correlated features can create unrealistic combinations.` : 'The chart varies two inputs and keeps the others fixed.'
    } else if (viewIndex === 1) {
      traces.push({ type: 'surface', x: data.axes[0], y: data.axes[1], z: rows, ...probabilityScale, contours: { z: { show: true, usecolormap: true, project: { z: true } } } })
      note += 'Height and color encode the same prediction. Rotate or use the 2D slice to see exact grid cells.'
    } else if (viewIndex === 2) {
      const level = low + (high - low) * volumeLevel / 100
      const minObserved = Math.min(...data.values), maxObserved = Math.max(...data.values)
      if (level > minObserved && level < maxObserved) traces.push({ type: 'isosurface', x: data.coordinates[0], y: data.coordinates[1], z: data.coordinates[2], value: data.values, isomin: level, isomax: level, surface: { count: 1 }, caps: { x: { show: false }, y: { show: false }, z: { show: false } }, ...probabilityScale })
      else traces.push({ type: 'scatter3d', mode: 'markers', x: data.coordinates[0], y: data.coordinates[1], z: data.coordinates[2], marker: { color: data.values, size: 2, opacity: .45, showscale: true, ...probabilityScale } })
      note += `Level ${level.toPrecision(3)}. A colored grid is shown when the sampled response does not cross that level.`
    } else if (viewIndex === 3) {
      const maxError = Math.max(...data.error.map(Math.abs), .000001)
      const color = encoding === 'Prediction' ? data.values : data.error
      traces.push({ type: dimension === '3D' ? 'scatter3d' : 'scattergl', mode: 'markers', x: data.axes[0], y: data.axes[1], z: data.axes[2], customdata: data.rows,
        text: data.rows.map((row, i) => `CSV row ${row}<br>Actual: ${String(data.actual[i])}<br>${output}: ${data.values[i].toPrecision(4)}<br>Signed error: ${data.error[i].toPrecision(4)}`),
        marker: { size: data.error.map((value) => 4 + 12 * Math.abs(value) / maxError), color, showscale: true, opacity: .85,
          ...(encoding === 'Prediction' ? probabilityScale : { colorscale: 'RdBu', cmin: -maxError, cmax: maxError, colorbar: { title: { text: 'Actual − predicted' } } }) } })
      note += 'Color is the prediction or signed error. Marker size shows absolute error. Click a point to select that row.'
    } else {
      for (const line of data.lines) traces.push({ x: data.axes[0], y: line, line: { color: '#95a9c4', width: 1 }, showlegend: false, hoverinfo: 'skip' })
      traces.push({ x: data.axes[0], y: data.values, name: 'Mean response', line: { color: blue, width: 4 } })
      chartAxes.yaxis = axis(output)
      note += `Each thin line changes one feature for one of ${data.reference_count} held-out rows. The heavy line is their mean.`
    }
    if (labels.length && viewIndex === 1) chartAxes.scene.zaxis = { ...axis(output), range: [0, 1] }
    content = <><LabPlot title={views[viewIndex]} tip={tip} note={note} traces={traces} layout={chartAxes} onPoint={setSample} />
        {data.fixed && Object.keys(data.fixed).length > 0 && <details className="lab-notice"><summary>Values held fixed</summary><dl>{Object.entries(data.fixed).map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{String(value ?? 'Missing')}</dd></div>)}</dl></details>}</>
  }
  return <div className="lab-stack">{controls}{content}</div>
}

type Tree = { splits: string[]; leaf: number; values: number[][]; counts: number[]; rows: number; forest: string[][]; borders: Record<string, number[]> }
export function TreeLab({ result, sample }: ModelProps) {
  const [tree, setTree] = useState(1)
  const [mode, setMode] = useState('2D tree')
  const [component, setComponent] = useState(0)
  const [feature, setFeature] = useState('')
  const current = Math.min(result.iterations, tree)
  const { data, error } = useLab<Tree>(`/api/lab/tree?tree=${current}&row=${sample}`, result)
  const views = ['2D tree', '3D tree', 'Leaf counts and outputs', 'Forest map', 'Numeric borders']
  const controls = <div className="lab-controls">
    <Select label="View" value={mode} options={views} set={setMode} />
    <label className="lab-field">Tree (1–{result.iterations})<input type="number" min="1" max={result.iterations} value={current} onChange={(e) => setTree(Math.max(1, +e.target.value))} /></label>
    {data && data.values[0].length > 1 && <Select label="Raw output class" value={String(component)} options={seq(data.values[0].length).map(String)} set={(v) => setComponent(+v)} />}
    {mode === 'Numeric borders' && data && <Select label="Feature" value={Object.hasOwn(data.borders, feature) ? feature : Object.keys(data.borders)[0] ?? ''} options={Object.keys(data.borders)} set={setFeature} />}
  </div>
  if (!data) return <>{controls}<Loading error={error} /></>
  const { splits, leaf, values, counts, rows, forest, borders } = data
  const output = values.map((value) => value[component] ?? value[0])
  const traces: Trace[] = []
  let layout: Trace = {}
  let note = `CSV row ${sample} reaches leaf ${leaf} in tree ${current}. `
  if (mode === 'Leaf counts and outputs') {
    const ids = seq(values.length)
    traces.push({ type: 'bar', name: 'Held-out rows', x: ids, y: counts, marker: { color: ids.map((i) => i === leaf ? orange : blue) } },
      { type: 'scatter', mode: 'markers', name: 'Raw leaf output', x: ids, y: output, yaxis: 'y2', marker: { color: teal, size: 9 } })
    layout = { xaxis: axis('Leaf ID'), yaxis: axis('Held-out rows'), yaxis2: { ...axis('Raw leaf output'), overlaying: 'y', side: 'right', showgrid: false } }
    note += `Membership uses ${rows} held-out rows, including leaves with zero observed visits.`
  } else if (mode === 'Forest map') {
    const kinds = ['FloatFeature', 'OneHotFeature', 'OnlineCtr']
    const depths = seq(Math.max(...forest.map((row) => row.length)), 1)
    traces.push({ type: 'heatmap', x: seq(forest.length, 1), y: depths, z: depths.map((d) => forest.map((row) => row[d - 1] ? kinds.indexOf(row[d - 1]) : null)), text: depths.map((d) => forest.map((row) => row[d - 1])), hovertemplate: 'Tree %{x}<br>Depth %{y}<br>%{text}<extra></extra>', colorscale: [[0, blue], [.5, orange], [1, teal]], zmin: 0, zmax: 2, colorbar: { tickvals: [0, 1, 2], ticktext: ['Numeric', 'One-hot', 'CTR'] } })
    layout = { xaxis: axis('Tree'), yaxis: axis('Split depth') }
    note += 'Split types describe the fitted structure.'
  } else if (mode === 'Numeric borders') {
    const name = Object.hasOwn(borders, feature) ? feature : Object.keys(borders)[0]
    const thresholds = borders[name] ?? []
    traces.push({ type: 'scatter', mode: 'markers', x: thresholds, y: seq(thresholds.length, 1), marker: { size: 9, color: blue } })
    layout = { xaxis: axis(name ?? 'Numeric value'), yaxis: axis('Sorted border index') }
    note = 'These native numeric borders separate the fitted model’s quantization bins.'
  } else {
    const depth = Math.min(splits.length, 5)
    const is3d = mode === '3D tree'
    const type = is3d ? 'scatter3d' : 'scatter'
    const cloud = { x: [] as number[], y: [] as number[], z: [] as number[], text: [] as string[], colors: [] as string[], symbols: [] as string[] }
    const edges = { x: [] as (number | null)[], y: [] as (number | null)[], z: [] as (number | null)[] }
    const pos = (level: number, node: number) => [(node + .5) / (2 ** level), -level, level === 0 ? 0 : node % 2 ? .22 : -.22]
    for (let level = 0; level <= depth; level++) for (let node = 0; node < 2 ** level; node++) {
      const [a, b, c] = pos(level, node)
      let decoded = 0
      for (let bit = 0; bit < level; bit++) decoded |= ((node >> (level - bit - 1)) & 1) << bit
      cloud.x.push(a); cloud.y.push(b); cloud.z.push(c)
      cloud.colors.push(decoded === (leaf & ((1 << level) - 1)) ? orange : blue)
      cloud.symbols.push(level === splits.length ? 'diamond' : 'circle')
      cloud.text.push(level < depth ? splits[level] : depth < splits.length ? `Subtree at depth ${depth}` : `Leaf ${decoded} · output ${output[decoded]?.toPrecision(4)}`)
      if (level > 0) {
        const parent = pos(level - 1, node >> 1)
        edges.x.push(parent[0], a, null); edges.y.push(parent[1], b, null); edges.z.push(parent[2], c, null)
      }
    }
    traces.push({ ...edges, type, mode: 'lines', line: { color: '#889db6', width: 2 }, hoverinfo: 'skip', showlegend: false },
      { x: cloud.x, y: cloud.y, z: cloud.z, type, mode: 'markers', marker: { color: cloud.colors, symbol: cloud.symbols, size: is3d ? 5 : 13 }, text: cloud.text, hovertemplate: '%{text}<extra></extra>', showlegend: false })
    layout = { scene: scene('Branch position', 'Depth', 'Branch offset'), xaxis: { visible: false }, yaxis: { ...axis('Depth'), tickvals: seq(depth + 1).map((n) => -n), ticktext: seq(depth + 1).map(String) } }
    note += 'Orange nodes mark its path. Left is false and right is true. The graph shows the first five split levels.'
  }
  return <div className="lab-stack">{controls}<LabPlot title={mode} tip="Change the CSV row or tree number and see which leaf is reached." note={note} traces={traces} layout={layout} />
    <details className="lab-notice"><summary>Split conditions and selected leaf</summary><ol>{splits.map((split, i) => <li key={i}>{split}</li>)}</ol><p>Leaf {leaf} · raw exported output {output[leaf]?.toPrecision(6)} · {counts[leaf]} held-out rows</p></details></div>
}

type Replay = { scores: number[]; contributions: number[] }
export function ReplayLab({ result, sample }: { result: TrainingResult; sample: number }) {
  const [component, setComponent] = useState(0)
  const labels = result.evaluation.labels?.map(String) ?? []
  const { data, error } = useLab<Replay>(`/api/lab/replay?row=${sample}&class_index=${component}`, result)
  return <div className="lab-stack">
    {labels.length > 2 && <div className="lab-controls"><Select label="Raw score class" value={labels[component]} options={labels} set={(value) => setComponent(labels.indexOf(value))} /></div>}
    {data ? <LabPlot title="How one prediction changes with each tree" note={`CSV row ${sample}. The line starts at the baseline. Each bar shows how much the next tree adds to the score. ${labels.length > 0 ? 'The line is in raw score units.' : ''}`} traces={[
      { type: 'bar', name: 'Tree contribution', x: seq(data.contributions.length, 1), y: data.contributions, marker: { color: data.contributions.map((v) => v < 0 ? orange : teal) } },
      { type: 'scatter', name: 'Cumulative raw score', x: seq(data.scores.length), y: data.scores, yaxis: 'y2', line: { color: blue, width: 3 } },
    ]} layout={{ xaxis: axis('Tree prefix'), yaxis: axis('Contribution'), yaxis2: { ...axis('Raw score'), overlaying: 'y', side: 'right', showgrid: false } }} /> : <Loading error={error} />}
  </div>
}
