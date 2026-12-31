import { useState } from 'react'
import { LabPlot, blue, orange, teal, scale, type Trace } from './LabPlot'
import { Select, axis, mean, seq } from './labControls'
import type { TrainingResult } from './visualizationTypes'

type Props = { result: TrainingResult; setSample: (row: number) => void }
const ratio = (n: number, d: number) => d ? n / d : null
const metric = (value: number | null) => value === null ? 'Undefined' : value.toFixed(3)
export function LabMetrics({ result, setSample }: Props) {
  const [mode, setMode] = useState('')
  const [index, setIndex] = useState(1)
  const [threshold, setThreshold] = useState(.5)
  const [onlyErrors, setOnlyErrors] = useState(true)
  const [query, setQuery] = useState('')
  const evaluation = result.evaluation
  const rows = result.validation_rows ?? []
  const regression = result.task === 'regression'
  const labels = evaluation.labels?.map(String) ?? []
  const selected = labels[index] ? index : 0
  const positive = labels[selected]
  const actual = evaluation.actual ?? [], predicted = evaluation.predicted ?? []
  const scores = (evaluation.probabilities ?? []).map((item) => item[selected])
  const truth = actual.map((value) => String(value) === positive)
  const options = regression ? ['Actual vs. predicted', 'Residual scatter', 'Residual distribution', 'Residual Q–Q', 'Rows']
    : ['Threshold trade-offs', 'ROC curve', 'Precision–recall', 'Confusion matrix', 'Score distribution', 'Calibration', 'Gains and lift', 'Per-class metrics', ...(labels.length === 3 ? ['Class probability ternary'] : []), 'Rows']
  const view = options.includes(mode) ? mode : options[0]
  const number = actual.length
  const positiveCount = truth.filter(Boolean).length
  const negativeCount = number - positiveCount
  function at(cutoff: number) {
    let tp = 0, fp = 0
    scores.forEach((score, i) => { if (score >= cutoff) { if (truth[i]) tp++; else fp++ } })
    const fn = positiveCount - tp, tn = negativeCount - fp
    return { tp, fp, fn, tn, precision: ratio(tp, tp + fp), recall: ratio(tp, positiveCount), specificity: ratio(tn, negativeCount), f1: ratio(2 * tp, 2 * tp + fp + fn) }
  }
  const current = at(threshold)
  const controls = <div className="lab-controls">
    <Select label="Diagnostic" value={view} options={options} set={setMode} />
    {!regression && <><Select label="Positive class for one-vs-rest" value={positive} options={labels} set={(v) => setIndex(labels.indexOf(v))} />
      <label className="lab-field">Decision threshold · {threshold.toFixed(2)}<input type="range" min="0" max="1" step=".01" value={threshold} onChange={(e) => setThreshold(+e.target.value)} /></label></>}
  </div>
  if (!number || (!regression && scores.length !== number)) return <>{controls}<p className="lab-notice">The held-out rows are unavailable for this diagnostic.</p></>
  const traces: Trace[] = []
  let layout: Trace = {}
  let extra
  let note = `${number.toLocaleString()} held-out rows shown. `
  const sort = seq(number).sort((a, b) => scores[b] - scores[a])
  if (view === 'Rows') {
    const indices = seq(number).filter((i) => (!onlyErrors || regression || String(actual[i]) !== String(predicted[i]))
      && [rows[i], actual[i], predicted[i]].some((v) => String(v).toLowerCase().includes(query.toLowerCase())))
    extra = <div className="lab-notice lab-table"><div className="lab-controls"><label className="lab-field">Search rows<input value={query} onChange={(e) => setQuery(e.target.value)} /></label>
      {!regression && <label><input type="checkbox" checked={onlyErrors} onChange={(e) => setOnlyErrors(e.target.checked)} /> Mistakes only</label>}</div>
      <p>{indices.length} matching rows. Showing up to 150.</p>
      <table><thead><tr><th>CSV row</th><th>Actual</th><th>Model prediction</th><th>{regression ? 'Residual' : `P(${positive})`}</th></tr></thead>
        <tbody>{indices.slice(0, 150).map((i) => <tr key={i}><td>{rows[i] ? <button className="button-secondary" onClick={() => setSample(rows[i])}>{rows[i]}</button> : i + 1}</td><td>{String(actual[i])}</td><td>{String(predicted[i])}</td><td>{metric(regression ? Number(actual[i]) - Number(predicted[i]) : scores[i])}</td></tr>)}</tbody></table></div>
  } else if (regression) {
    const residuals = actual.map((value, i) => Number(value) - Number(predicted[i]))
    const cloud = { type: 'scattergl', mode: 'markers', customdata: rows, marker: { color: residuals.map(Math.abs), colorscale: scale, showscale: true, size: 8 } }
    if (view === 'Actual vs. predicted') {
      const ends = [Math.min(...actual.map(Number), ...predicted.map(Number)), Math.max(...actual.map(Number), ...predicted.map(Number))]
      traces.push({ ...cloud, x: actual, y: predicted, name: 'Held-out rows' }, { x: ends, y: ends, name: 'Ideal prediction', line: { color: orange, dash: 'dash' } })
      layout = { xaxis: axis('Actual target'), yaxis: axis('Predicted target') }
    } else if (view === 'Residual scatter') {
      traces.push({ ...cloud, x: predicted, y: residuals })
      layout = { xaxis: axis('Predicted target'), yaxis: axis('Actual − predicted') }
    } else if (view === 'Residual distribution') {
      traces.push({ type: 'histogram', x: residuals, nbinsx: 25 })
      layout = { xaxis: axis('Actual − predicted'), yaxis: axis('Rows') }
    } else {
      // Tukey's approximation to normal plotting positions via inverse erf.
      const normal = (p: number) => {
        const x = 2 * p - 1, l = Math.log(1 - x * x), a = .147
        return Math.sign(x) * Math.SQRT2 * Math.sqrt(Math.sqrt((2 / (Math.PI * a) + l / 2) ** 2 - l / a) - (2 / (Math.PI * a) + l / 2))
      }
      const ordered = [...residuals].sort((a, b) => a - b)
      const quantiles = seq(number).map((i) => normal((i + .5) / number))
      const center = mean(residuals), sd = Math.sqrt(mean(residuals.map((v) => (v - center) ** 2)))
      traces.push({ type: 'scatter', mode: 'markers', x: quantiles, y: ordered, name: 'Observed residuals' },
        { x: [quantiles[0], quantiles.at(-1)], y: [center + sd * quantiles[0], center + sd * quantiles.at(-1)!], name: 'Normal reference', line: { dash: 'dash', color: orange } })
      layout = { xaxis: axis('Theoretical normal quantiles'), yaxis: axis('Observed residual quantiles') }
    }
    note += 'Residuals are actual minus predicted. On scatter plots, select a point to inspect the source row.'
  } else {
    note += `Positive class is ${positive}. `
    if (view === 'Threshold trade-offs') {
      const thresholds = seq(101).map((i) => i / 100)
      const decisions = thresholds.map(at)
      for (const name of ['precision', 'recall', 'f1', 'specificity'] as const) traces.push({ x: thresholds, y: decisions.map((d) => d[name]), name, line: { width: 3 } })
      layout = { xaxis: axis('Threshold'), yaxis: { ...axis('Metric'), range: [0, 1.03] }, shapes: [{ type: 'line', x0: threshold, x1: threshold, y0: 0, y1: 1, line: { color: '#12243a', dash: 'dot' } }] }
      const balanced = current.recall === null || current.specificity === null ? null : (current.recall + current.specificity) / 2
      extra = <div className="lab-notice lab-table"><h3>Confusion at {threshold.toFixed(2)}</h3><p>Balanced accuracy on displayed rows {metric(balanced)}</p>
        <table><thead><tr><th>Actual class</th><th>Predicted other</th><th>Predicted {positive}</th></tr></thead><tbody>
          <tr><th>Other</th><td>{current.tn}</td><td>{current.fp}</td></tr><tr><th>{positive}</th><td>{current.fn}</td><td>{current.tp}</td></tr>
        </tbody></table></div>
    } else if (view === 'ROC curve' || view === 'Precision–recall') {
      if (!positiveCount || !negativeCount) return <div className="lab-stack">{controls}<p className="lab-notice">Both positive and negative examples are required to draw these curves.</p></div>
      let tp = 0, fp = 0
      const rocX = [0], recall = [0], precision = [1]
      for (let i = 0; i < sort.length; i++) {
        if (truth[sort[i]]) tp++; else fp++
        if (i === sort.length - 1 || scores[sort[i]] !== scores[sort[i + 1]]) { rocX.push(fp / negativeCount); recall.push(tp / positiveCount); precision.push(tp / (tp + fp)) }
      }
      const auc = rocX.slice(1).reduce((sum, v, i) => sum + (v - rocX[i]) * (recall[i] + recall[i + 1]) / 2, 0)
      const ap = recall.slice(1).reduce((sum, v, i) => sum + (v - recall[i]) * precision[i + 1], 0)
      if (view === 'ROC curve') {
        traces.push({ x: rocX, y: recall, name: `ROC AUC ${auc.toFixed(3)}`, line: { color: blue, width: 3 } },
          { x: [0, 1], y: [0, 1], name: 'Random classifier', line: { dash: 'dash', color: '#566679' } },
          { x: [1 - (current.specificity ?? 0)], y: [current.recall], mode: 'markers', name: 'Selected threshold', marker: { color: orange, size: 12 } })
        layout = { xaxis: axis('False positive rate'), yaxis: axis('True positive rate') }
      } else {
        traces.push({ x: recall, y: precision, name: `Average precision ${ap.toFixed(3)}`, line: { color: teal, width: 3 } },
          { x: [0, 1], y: [positiveCount / number, positiveCount / number], name: 'Prevalence', line: { dash: 'dash', color: orange } })
        layout = { xaxis: axis('Recall'), yaxis: axis('Precision') }
      }
    } else if (view === 'Confusion matrix') {
      traces.push({ type: 'heatmap', x: labels, y: labels, z: evaluation.confusion_matrix, colorscale: 'Blues', showscale: false, texttemplate: '%{z}', textfont: { size: 18 } })
      layout = { xaxis: axis('Predicted class'), yaxis: { ...axis('Actual class'), autorange: 'reversed' } }
      note = 'Counts across all held-out rows at the fitted model’s default class decisions.'
    } else if (view === 'Score distribution') {
      for (const label of labels) traces.push({ type: 'histogram', name: label, x: scores.filter((_, i) => String(actual[i]) === label), xbins: { start: 0, end: 1, size: .05 }, opacity: .67 })
      layout = { barmode: 'overlay', xaxis: axis(`P(${positive})`), yaxis: axis('Held-out rows'), shapes: [{ type: 'line', x0: threshold, x1: threshold, yref: 'paper', y0: 0, y1: 1, line: { dash: 'dot', color: '#12243a' } }] }
    } else if (view === 'Calibration') {
      const bins = seq(10).map((i) => seq(number).filter((j) => Math.min(9, Math.floor(scores[j] * 10)) === i)).filter((bin) => bin.length)
      traces.push({ x: bins.map((bin) => mean(bin.map((i) => scores[i]))), y: bins.map((bin) => mean(bin.map((i) => Number(truth[i])))), text: bins.map((bin) => `${bin.length} rows`), mode: 'lines+markers', name: 'Observed', marker: { size: 10 } },
        { x: [0, 1], y: [0, 1], name: 'Perfect calibration', line: { dash: 'dash', color: orange } })
      layout = { xaxis: axis('Mean predicted probability'), yaxis: axis('Observed positive fraction') }
      note += `Brier score ${mean(scores.map((score, i) => (score - Number(truth[i])) ** 2)).toFixed(4)}. Empty bins are skipped.`
    } else if (view === 'Gains and lift') {
      if (!positiveCount) return <div className="lab-stack">{controls}<p className="lab-notice">Gains require at least one positive validation example.</p></div>
      let found = 0
      const coverage: number[] = [], gains: number[] = []
      for (let position = 0; position < sort.length; position++) {
        if (truth[sort[position]]) found++
        if (position + 1 === sort.length || scores[sort[position]] !== scores[sort[position + 1]]) {
          coverage.push((position + 1) / sort.length); gains.push(found / positiveCount)
        }
      }
      traces.push({ x: [0, ...coverage], y: [0, ...gains], name: 'Cumulative gain' }, { x: [0, 1], y: [0, 1], name: 'Random ranking', line: { dash: 'dash', color: orange } },
        { x: coverage, y: gains.map((gain, i) => gain / coverage[i]), name: 'Lift', yaxis: 'y2' })
      layout = { xaxis: axis('Fraction of highest scores reviewed'), yaxis: axis('Fraction of positives found'), yaxis2: { ...axis('Lift over random'), side: 'right', overlaying: 'y', showgrid: false } }
    } else if (view === 'Per-class metrics') {
      const counts = evaluation.confusion_matrix ?? []
      for (const name of ['Precision', 'Recall', 'F1']) traces.push({ type: 'bar', x: labels, name, y: labels.map((_, i) => {
        const tp = counts[i][i], totalTruth = counts[i].reduce((a, b) => a + b, 0), totalPredicted = counts.reduce((sum, row) => sum + row[i], 0)
        return name === 'Precision' ? ratio(tp, totalPredicted) : name === 'Recall' ? ratio(tp, totalTruth) : ratio(2 * tp, totalTruth + totalPredicted)
      }) })
      layout = { barmode: 'group', xaxis: axis('Class'), yaxis: { ...axis('Metric'), range: [0, 1.03] } }
      note = 'Per-class metrics use the full held-out confusion matrix and the model’s default decisions.'
    } else {
      labels.forEach((label) => {
        const selectedRows = seq(number).filter((i) => String(actual[i]) === label)
        const probabilities = evaluation.probabilities!
        traces.push({ type: 'scatterternary', mode: 'markers', a: selectedRows.map((i) => probabilities[i][0]), b: selectedRows.map((i) => probabilities[i][1]), c: selectedRows.map((i) => probabilities[i][2]), customdata: selectedRows.map((i) => rows[i]), name: label, marker: { size: 8, opacity: .78 } })
      })
      layout = { ternary: { sum: 1, aaxis: axis(labels[0]), baxis: axis(labels[1]), caxis: axis(labels[2]) } }
      note = 'The three probabilities sum to one. Marker colors show true classes.'
    }
  }
  const diagnosticTip: Record<string, string> = {
    'Threshold trade-offs': 'Move the threshold slider and check how false alarms and missed positives change.',
    'Actual vs. predicted': 'Look for points far from the diagonal. Click one, then open Row explanation.',
    'Residual scatter': 'Look for a pattern above or below zero. That can reveal when the model tends to underpredict or overpredict.',
    'Confusion matrix': 'Look off the diagonal to see which classes the model mixes up.',
    'Calibration': 'At 0.8 on the horizontal axis, about 8 in 10 rows should be positive if the probabilities are well calibrated.',
  }
  return <div className="lab-stack">{controls}
    {!!traces.length && <LabPlot title={view} tip={diagnosticTip[view]} note={note} traces={traces} layout={layout} onPoint={setSample} />}
    {extra}
  </div>
}
