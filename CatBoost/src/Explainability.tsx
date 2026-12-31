import { useState } from 'react'
import { LabPlot, blue, orange, teal, type Trace } from './LabPlot'
import { axis, display, numeric, Select } from './labControls'
import type { PredictionResult, ShapResult, TrainingResult } from './visualizationTypes'

export function FeatureImportanceView({ result, shap }: { result: TrainingResult; shap: ShapResult | null }) {
  const [method, setMethod] = useState('Prediction change')
  const usingShap = method === 'Mean |SHAP|' && !!shap?.global_importance.length
  const values = usingShap
    ? shap.global_importance.map(({ feature, mean_abs_shap }) => ({ feature, score: mean_abs_shap }))
    : result.importance
  const ordered = [...values].sort((a, b) => b.score - a.score).slice(0, 16).reverse()
  return <div className="lab-stack">
    <div className="lab-controls"><Select label="Importance measure" value={usingShap ? method : 'Prediction change'} options={shap?.global_importance.length ? ['Prediction change', 'Mean |SHAP|'] : ['Prediction change']} set={setMethod} /></div>
    <LabPlot title="Feature importance" tip="Pick a top input, then open Row explanation to see whether it increased or decreased a specific prediction." note={usingShap ? 'Mean absolute contribution to the raw model score, measured across held-out rows.' : 'CatBoost’s PredictionValuesChange score measures how strongly the fitted model relies on each input. Up to 16 features are shown.'}
      traces={[{ type: 'bar', orientation: 'h', x: ordered.map(({ score }) => score), y: ordered.map(({ feature }) => feature), marker: { color: ordered.map((_, i) => i === ordered.length - 1 ? '#4328d1' : '#087f72') }, text: ordered.map(({ score }) => score.toFixed(2)), textposition: 'auto', hovertemplate: '%{y}<br>Importance %{x:.3f}<extra></extra>' }]}
      layout={{ xaxis: axis(usingShap ? 'Mean absolute SHAP' : 'Prediction change score'), yaxis: axis('Input feature'), bargap: .32 }} />
  </div>
}

export function ExplainabilityView({ result, prediction, sample, setSample, rowCount, classLabels, view }: {
  result: ShapResult | null
  prediction: PredictionResult | null
  sample: number
  setSample: (value: number) => void
  rowCount: number
  classLabels: Array<string | number>
  view: 'summary' | 'local'
}) {
  if (!result || !prediction) return <p className="lab-notice" role="status">Calculating SHAP values for the selected row…</p>
  const unit = result.output === 'regression' ? 'Target units' : classLabels.length === 2
    ? `Log-odds for class ${String(classLabels[1])}` : `Raw model score for class ${String(prediction.raw_output_class ?? prediction.prediction)}`
  if (view === 'summary') {
    const rows = result.summary.slice(0, 12).reverse()
    const traces: Trace[] = rows.map((row, i) => {
      const values = row.points.map((point) => point.feature_value)
      const numbers = values.filter(numeric)
      const low = Math.min(...numbers), high = Math.max(...numbers)
      return {
        type: 'scatter', mode: 'markers', name: row.feature, showlegend: false,
        x: row.points.map((point) => point.shap_value),
        y: row.points.map((_, j) => i + (((j * 17 + i * 11) % 31) - 15) / 75),
        text: values.map(display),
        marker: {
          size: 7, opacity: .74,
          color: row.feature_type === 'Numerical' && numbers.length ? values.map((v) => numeric(v) ? (v - low) / (high - low || 1) : .5) : '#087f72',
          colorscale: [[0, '#2048b7'], [1, '#b54516']], cmin: 0, cmax: 1,
          showscale: false,
        },
        hovertemplate: `${row.feature}: %{text}<br>SHAP %{x:.4f}<extra></extra>`,
      }
    })
    return <LabPlot title="SHAP summary" note="Each point is one held-out row. Its horizontal position shows how much the feature moved the raw prediction. Blue to orange indicates low to high numeric values. Teal marks categorical values."
      traces={traces} layout={{ xaxis: axis('Signed SHAP contribution'), yaxis: { ...axis('Input feature'), tickvals: rows.map((_, i) => i), ticktext: rows.map(({ feature }) => feature), range: [-.55, rows.length - .45] } }} />
  }
  const contributions = [...prediction.contributions].sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value))
  const top = contributions.slice(0, 8)
  const remainder = contributions.slice(8)
  const labels = ['Baseline', ...top.map(({ feature }) => feature), ...(remainder.length ? ['Other features'] : []), 'Model output']
  const changes = [prediction.base_value, ...top.map(({ shap_value }) => shap_value), ...(remainder.length ? [remainder.reduce((sum, item) => sum + item.shap_value, 0)] : []), 0]
  return <div className="lab-stack">
    <div className="lab-controls"><label className="lab-field workspace-row">CSV row<input type="number" aria-label="CSV row" min={1} max={rowCount} value={sample} onChange={(e) => setSample(Math.min(rowCount, Math.max(1, Math.trunc(e.target.valueAsNumber) || 1)))} /></label></div>
    <LabPlot title="Local SHAP waterfall" tip="Compare the largest bars to see what moved this prediction up or down from the baseline." note={`CSV row ${sample} · prediction ${display(prediction.prediction)}. The baseline and feature contributions add up to the raw model score.`}
      traces={[{ type: 'waterfall', x: labels, y: changes, measure: ['absolute', ...changes.slice(1, -1).map(() => 'relative'), 'total'], increasing: { marker: { color: teal } }, decreasing: { marker: { color: orange } }, totals: { marker: { color: blue } }, connector: { line: { color: '#5d6177', dash: 'dot' } } }]}
      layout={{ xaxis: axis('Contribution'), yaxis: axis(unit) }} />
  </div>
}
