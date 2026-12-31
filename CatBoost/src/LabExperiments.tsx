import { useState } from 'react'
import { LabPlot, blue, orange, scale, type Trace } from './LabPlot'
import { Select, axis, mean, scene } from './labControls'

export type LabRun = {
  run_id: number
  configuration: { iterations: number; depth: number; learning_rate: number; random_seed?: number; validation_fraction?: number; features?: string[] | null; target?: string; task?: string; l2_leaf_reg?: number }
  metrics: Record<string, number>
  training_time: number
  train_history?: { iteration: number; validation: number }[]
  history_metric?: string
  cv_scores?: number[]
}
const views = ['Validation heatmap', '3D score landscape', 'Pareto frontier', 'Parallel coordinates', 'Learning curve comparison', 'Cross-validation fold scores']

export default function LabExperiments({ runs }: { runs: LabRun[] }) {
  const [view, setView] = useState(views[0])
  if (!runs.length) return null
  const regression = runs[0].configuration.task === 'regression'
  const metric = regression ? 'RMSE' : 'Log loss'
  const observed = runs.flatMap((run) => {
    const score = run.metrics[regression ? 'rmse' : 'log_loss']
    return Number.isFinite(score) ? [{ run, score }] : []
  })
  const depths = [...new Set(observed.map(({ run }) => run.configuration.depth))].sort((a, b) => a - b)
  const rates = [...new Set(observed.map(({ run }) => run.configuration.learning_rate))].sort((a, b) => a - b)
  const traces: Trace[] = []
  let layout: Trace = {}
  let note = `Measured held-out ${metric}. Lower values are better. Compare runs with the same split and objective.`
  if (view === views[0]) {
    const cells = rates.map((rate) => depths.map((depth) => observed.filter(({ run }) => run.configuration.depth === depth && run.configuration.learning_rate === rate)))
    traces.push({ type: 'heatmap', x: depths.map(String), y: rates.map(String), z: cells.map((row) => row.map((cell) => cell.length ? mean(cell.map(({ score }) => score)) : null)), text: cells.map((row) => row.map((cell) => cell.length ? `${cell.length} run(s)` : 'Untried')), hovertemplate: 'Depth %{x}<br>Rate %{y}<br>Mean %{z:.4f}<br>%{text}<extra></extra>', hoverongaps: false, colorscale: scale, reversescale: true })
    layout = { xaxis: { ...axis('Depth'), type: 'category' }, yaxis: { ...axis('Learning rate'), type: 'category' } }
    note += 'Cells average observed runs at that depth and rate. Untried combinations are blank.'
  } else if (view === views[1]) {
    traces.push({ type: 'scatter3d', mode: 'markers', x: observed.map(({ run }) => run.configuration.depth), y: observed.map(({ run }) => Math.log10(run.configuration.learning_rate)), z: observed.map(({ score }) => score), text: observed.map(({ run }) => `Run ${run.run_id}`), marker: { size: 8, color: observed.map(({ score }) => score), colorscale: scale } })
    layout = { scene: scene('Tree depth', 'Log10 learning rate', metric) }
    note += 'Each point is one measured run.'
  } else if (view === views[2]) {
    const best = observed.filter((point) => !observed.some((other) => other !== point && other.run.training_time <= point.run.training_time && other.score <= point.score && (other.run.training_time < point.run.training_time || other.score < point.score))).sort((a, b) => a.run.training_time - b.run.training_time)
    traces.push({ mode: 'markers', x: observed.map(({ run }) => run.training_time), y: observed.map(({ score }) => score), text: observed.map(({ run }) => `Run ${run.run_id}`), name: 'Runs', marker: { color: blue, size: 11 } },
      { mode: 'lines+markers', x: best.map(({ run }) => run.training_time), y: best.map(({ score }) => score), name: 'Measured frontier', line: { color: orange, dash: 'dot' } })
    layout = { xaxis: axis('Training time (s)'), yaxis: axis(metric) }
  } else if (view === views[3]) {
    traces.push({ type: 'parcoords', dimensions: [
      { label: 'Depth', values: observed.map(({ run }) => run.configuration.depth) },
      { label: 'Learning rate', values: observed.map(({ run }) => run.configuration.learning_rate) },
      { label: 'L2', values: observed.map(({ run }) => run.configuration.l2_leaf_reg ?? 3) },
      { label: 'Requested trees', values: observed.map(({ run }) => run.configuration.iterations) },
      { label: metric, values: observed.map(({ score }) => score) },
    ], line: { color: observed.map(({ score }) => score), colorscale: scale } })
  } else if (view === views[5]) {
    for (const run of runs.filter((item) => item.cv_scores?.length).slice(-12)) {
      traces.push({ type: 'box', name: `Run ${run.run_id}`, y: run.cv_scores, boxpoints: 'all', boxmean: 'sd' })
    }
    layout = { xaxis: axis('Experiment'), yaxis: axis(metric) }
    note = 'Fold scores come from subdivisions of the training split. The held-out validation rows are reserved for separate evaluation.'
  } else {
    const metricName = runs.at(-1)?.history_metric
    for (const run of runs.filter((item) => item.history_metric === metricName && item.train_history?.length).slice(-12)) {
      traces.push({ name: `Run ${run.run_id}`, x: run.train_history!.map((p) => p.iteration), y: run.train_history!.map((p) => p.validation), line: { width: 3 } })
    }
    layout = { xaxis: axis('Training iteration'), yaxis: axis(metricName ?? 'Validation metric') }
    note = 'Up to 12 runs with the latest run’s metric are shown. History can extend past the retained tree count.'
  }
  return <div className="lab-stack"><div className="lab-controls"><Select label="Compare recorded runs" value={view} options={views} set={setView} /></div>
    {(observed.length || view === views[4] || view === views[5]) && traces.length ? <LabPlot title={view} note={note} traces={traces} layout={layout} /> : <p className="lab-notice">This view needs runs with recorded values for the selected metric.</p>}</div>
}
