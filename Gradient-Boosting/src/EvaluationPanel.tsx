import { useMemo, useState } from 'react'
import { Activity, BarChart2, Grid3X3, LineChart, Percent, Table2, TrendingUp } from 'lucide-react'
import type { Data } from 'plotly.js-dist-min'
import PlotlyChart from './PlotlyChart'
import type { TrainingResult } from './types'

interface EvaluationPanelProps {
  result: TrainingResult
}

type ClsTab = 'confusion' | 'roc' | 'pr' | 'calibration' | 'learning' | 'per_class' | 'distributions' | 'correlation'
type RegTab = 'actual_pred' | 'residuals' | 'residual_hist' | 'learning' | 'distributions' | 'correlation'

export default function EvaluationPanel({ result }: EvaluationPanelProps) {
  const { evaluation, dataset_profile } = result
  const [clsTab, setClsTab] = useState<ClsTab>('confusion')
  const [regTab, setRegTab] = useState<RegTab>('actual_pred')
  const [normalizedCm, setNormalizedCm] = useState(true)
  const [threshold, setThreshold] = useState(0.5)
  const [selectedDistFeature, setSelectedDistFeature] = useState(
    dataset_profile.features[0]?.name ?? ''
  )

  const distStat = dataset_profile.features.find((f) => f.name === selectedDistFeature) ?? dataset_profile.features[0]

  const binaryCm = useMemo(() => {
    if (evaluation.task !== 'classification' || !evaluation.binary_threshold_data) return null
    const { y_true, probs, neg_label, pos_label } = evaluation.binary_threshold_data
    let tn = 0, fp = 0, fn = 0, tp = 0
    for (let i = 0; i < y_true.length; i++) {
      const pred = probs[i] >= threshold ? 1 : 0
      if (y_true[i] === 0 && pred === 0) tn++
      else if (y_true[i] === 0 && pred === 1) fp++
      else if (y_true[i] === 1 && pred === 0) fn++
      else tp++
    }
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0
    const acc = y_true.length > 0 ? (tp + tn) / y_true.length : 0
    const r0 = tn + fp || 1
    const r1 = fn + tp || 1
    return {
      labels: [neg_label, pos_label],
      counts: [[tn, fp], [fn, tp]],
      norm: [[tn / r0, fp / r0], [fn / r1, tp / r1]],
      precision: prec,
      recall: rec,
      f1,
      accuracy: acc,
    }
  }, [evaluation, threshold])

  const renderLearningCurve = () => {
    const lc = evaluation.learning_curve
    if (!lc || !lc.sizes.length) {
      return <div className="empty-chart">Learning curve unavailable for this dataset split.</div>
    }
    return (
      <section className="panel explorer-card separated-card">
        <div className="panel-title-row">
          <div>
            <h3>Learning curve ({lc.metric_label} vs. training-set size)</h3>
            <p>Shows whether collecting more training rows is likely to improve validation performance</p>
          </div>
          <span className="round-pill">{lc.sizes.length} SAMPLE SIZES</span>
        </div>
        <PlotlyChart
          data={[
            {
              x: lc.sizes,
              y: lc.train_scores,
              type: 'scatter',
              mode: 'lines+markers',
              name: `Train ${lc.metric_label}`,
              line: { color: '#ffad42', width: 2.6 },
              marker: { size: 9 },
            },
            {
              x: lc.sizes,
              y: lc.valid_scores,
              type: 'scatter',
              mode: 'lines+markers',
              name: `Validation ${lc.metric_label}`,
              line: { color: '#65e781', width: 2.8 },
              marker: { size: 9 },
            },
          ]}
          height={460}
          layout={{
            xaxis: { title: { text: 'Training rows used' } },
            yaxis: { title: { text: lc.metric_label } },
          }}
        />
      </section>
    )
  }

  const renderCorrelation = () => {
    const corr = dataset_profile.correlation
    if (!corr) return <div className="empty-chart">Need at least 2 numeric features for a correlation matrix.</div>
    const data: Data[] = [
      {
        z: corr.values,
        x: corr.features,
        y: corr.features,
        type: 'heatmap',
        zmin: -1,
        zmax: 1,
        colorscale: [
          [0, '#51d1d0'],
          [0.5, '#101819'],
          [1, '#fa4e91'],
        ],
        text: corr.values.map((row) => row.map((v) => v.toFixed(2))) as unknown as string[],
        texttemplate: '%{text}',
        textfont: { color: '#f0f5f2', size: 11 },
        hovertemplate: '%{x} × %{y}: %{z:.2f}<extra></extra>',
      },
    ]
    return (
      <section className="panel explorer-card separated-card">
        <div className="panel-title-row">
          <div>
            <h3>Feature correlation heatmap</h3>
            <p>Pearson correlation across numeric inputs (correlation ≠ importance)</p>
          </div>
          <span className="round-pill">{corr.features.length} FEATURES</span>
        </div>
        <PlotlyChart
          data={data}
          height={480}
          layout={{
            margin: { t: 28, r: 24, b: 96, l: 110 },
            xaxis: { tickangle: -30, tickfont: { size: 10 } },
            yaxis: { tickfont: { size: 10 }, autorange: 'reversed' },
          }}
        />
      </section>
    )
  }

  const renderDistributions = () => {
    const td = dataset_profile.target_distribution
    const targetData: Data[] = td.type === 'categorical'
      ? [{ x: td.labels, y: td.counts, type: 'bar', marker: { color: '#65e781' }, name: 'Count' }]
      : [{
          x: td.edges.slice(0, -1).map((e, i) => ((e + td.edges[i + 1]) / 2).toFixed(2)),
          y: td.counts,
          type: 'bar',
          marker: { color: '#65e781' },
          name: 'Frequency',
        }]

    const featData: Data[] = distStat?.histogram
      ? [{
          x: distStat.histogram.edges.slice(0, -1).map((e, i) => ((e + distStat.histogram!.edges[i + 1]) / 2).toFixed(2)),
          y: distStat.histogram.counts,
          type: 'bar',
          marker: { color: '#ffad42' },
          name: distStat.name,
        }]
      : distStat?.top_values
        ? [{
            x: distStat.top_values.map((v) => v.label),
            y: distStat.top_values.map((v) => v.count),
            type: 'bar',
            marker: { color: '#ffad42' },
          }]
        : []

    return (
      <div className="explorer-grid">
        <section className="panel explorer-card separated-card">
          <div className="panel-title-row">
            <div>
              <h3>Target distribution</h3>
              <p>{dataset_profile.rows} rows · target: <b>{result.summary.target}</b></p>
            </div>
          </div>
          <PlotlyChart data={targetData} height={420} layout={{ xaxis: { title: { text: result.summary.target } }, yaxis: { title: { text: 'Count' } } }} />
        </section>

        <section className="panel explorer-card separated-card">
          <div className="panel-title-row">
            <div>
              <h3>Feature distribution</h3>
              <p>{distStat ? `${distStat.dtype} · ${distStat.unique} unique · ${distStat.missing} missing` : ''}</p>
            </div>
            <select className="inline-select" value={selectedDistFeature} onChange={(e) => setSelectedDistFeature(e.target.value)}>
              {dataset_profile.features.map((f) => <option key={f.name} value={f.name}>{f.name}</option>)}
            </select>
          </div>
          <PlotlyChart data={featData} height={420} layout={{ xaxis: { title: { text: distStat?.name } }, yaxis: { title: { text: 'Count' } } }} />
        </section>
      </div>
    )
  }

  if (evaluation.task === 'regression') {
    const m = evaluation.metrics
    const ap = evaluation.actual_vs_predicted
    const minVal = Math.min(...ap.map((d) => Math.min(d.actual, d.predicted)))
    const maxVal = Math.max(...ap.map((d) => Math.max(d.actual, d.predicted)))

    return (
      <div className="module-stack">
        <div className="subtab-bar panel">
          <span className="subtab-title">Evaluation Suite</span>
          <div className="subtab-pills" role="tablist">
            <button className={regTab === 'actual_pred' ? 'active' : ''} onClick={() => setRegTab('actual_pred')}><TrendingUp size={13} /> Actual vs Predicted</button>
            <button className={regTab === 'residuals' ? 'active' : ''} onClick={() => setRegTab('residuals')}><LineChart size={13} /> Residuals vs Predicted</button>
            <button className={regTab === 'residual_hist' ? 'active' : ''} onClick={() => setRegTab('residual_hist')}><BarChart2 size={13} /> Residual Distribution</button>
            <button className={regTab === 'learning' ? 'active' : ''} onClick={() => setRegTab('learning')}><Activity size={13} /> Learning Curve</button>
            <button className={regTab === 'distributions' ? 'active' : ''} onClick={() => setRegTab('distributions')}><BarChart2 size={13} /> Distributions</button>
            <button className={regTab === 'correlation' ? 'active' : ''} onClick={() => setRegTab('correlation')}><Grid3X3 size={13} /> Correlation</button>
          </div>
        </div>

        <section className="eval-metric-strip">
          <div><span>MAE</span><strong>{m.mae.toFixed(4)}</strong><small>Lower is better</small></div>
          <div><span>RMSE</span><strong>{m.rmse.toFixed(4)}</strong><small>Target units</small></div>
          <div><span>MSE</span><strong>{m.mse.toFixed(4)}</strong><small>Squared error</small></div>
          <div><span>R²</span><strong className="good-text">{m.r2.toFixed(4)}</strong><small>Variance explained</small></div>
          <div><span>Median AE</span><strong>{m.median_ae.toFixed(4)}</strong><small>Robust error</small></div>
          <div><span>Res Mean ± Std</span><strong>{m.residual_mean.toFixed(2)} ± {m.residual_std.toFixed(2)}</strong><small>Bias & spread</small></div>
        </section>

        {regTab === 'actual_pred' && (
          <section className="panel explorer-card separated-card">
            <div className="panel-title-row">
              <div>
                <h3>Actual vs. predicted</h3>
                <p>Dashed green line is ideal prediction (y = x)</p>
              </div>
            </div>
            <PlotlyChart
              data={[
                {
                  x: ap.map((d) => d.actual),
                  y: ap.map((d) => d.predicted),
                  type: 'scatter',
                  mode: 'markers',
                  name: 'Validation rows',
                  marker: { color: '#fa4e91', size: 8, opacity: 0.85 },
                },
                {
                  x: [minVal, maxVal],
                  y: [minVal, maxVal],
                  type: 'scatter',
                  mode: 'lines',
                  name: 'y = x',
                  line: { color: '#65e781', width: 2.2, dash: 'dash' },
                },
              ]}
              height={460}
              layout={{ xaxis: { title: { text: 'Actual' } }, yaxis: { title: { text: 'Predicted' } } }}
            />
          </section>
        )}

        {regTab === 'residuals' && (
          <section className="panel explorer-card separated-card">
            <div className="panel-title-row">
              <div>
                <h3>Residuals vs. predicted</h3>
                <p>Look for funnel patterns (heteroscedasticity) or systematic bias</p>
              </div>
            </div>
            <PlotlyChart
              data={[
                {
                  x: ap.map((d) => d.predicted),
                  y: ap.map((d) => d.residual),
                  type: 'scatter',
                  mode: 'markers',
                  name: 'Residual',
                  marker: { color: ap.map((d) => (d.residual >= 0 ? '#ffad42' : '#51d1d0')), size: 8, opacity: 0.88 },
                },
                {
                  x: [minVal, maxVal],
                  y: [0, 0],
                  type: 'scatter',
                  mode: 'lines',
                  name: 'Zero line',
                  line: { color: '#65e781', width: 1.8, dash: 'dot' },
                },
              ]}
              height={460}
              layout={{ xaxis: { title: { text: 'Predicted' } }, yaxis: { title: { text: 'Residual (y − ŷ)' } } }}
            />
          </section>
        )}

        {regTab === 'residual_hist' && (
          <section className="panel explorer-card separated-card">
            <div className="panel-title-row">
              <div>
                <h3>Residual distribution</h3>
                <p>Histogram of validation prediction errors</p>
              </div>
            </div>
            <PlotlyChart
              data={[{
                x: evaluation.residual_histogram.edges.slice(0, -1).map((e, i) => ((e + evaluation.residual_histogram.edges[i + 1]) / 2).toFixed(2)),
                y: evaluation.residual_histogram.counts,
                type: 'bar',
                marker: { color: '#fa4e91' },
                name: 'Frequency',
              }]}
              height={460}
              layout={{ xaxis: { title: { text: 'Residual bin' } }, yaxis: { title: { text: 'Count' } } }}
            />
          </section>
        )}

        {regTab === 'learning' && renderLearningCurve()}
        {regTab === 'distributions' && renderDistributions()}
        {regTab === 'correlation' && renderCorrelation()}
      </div>
    )
  }

  // Classification evaluation suite (separated crisp views)
  const m = evaluation.metrics
  const cmValues = normalizedCm ? evaluation.confusion_matrix_normalized : evaluation.confusion_matrix
  const cmText = cmValues.map((row) => row.map((v) => (normalizedCm ? `${(v * 100).toFixed(0)}%` : String(v))))

  return (
    <div className="module-stack">
      <div className="subtab-bar panel">
        <span className="subtab-title">Evaluation Suite</span>
        <div className="subtab-pills" role="tablist">
          <button className={clsTab === 'confusion' ? 'active' : ''} onClick={() => setClsTab('confusion')}><Grid3X3 size={13} /> Confusion Matrix</button>
          <button className={clsTab === 'roc' ? 'active' : ''} onClick={() => setClsTab('roc')}><TrendingUp size={13} /> ROC Curve</button>
          <button className={clsTab === 'pr' ? 'active' : ''} onClick={() => setClsTab('pr')}><LineChart size={13} /> Precision–Recall</button>
          <button className={clsTab === 'calibration' ? 'active' : ''} onClick={() => setClsTab('calibration')}><Percent size={13} /> Calibration</button>
          <button className={clsTab === 'learning' ? 'active' : ''} onClick={() => setClsTab('learning')}><Activity size={13} /> Learning Curve</button>
          <button className={clsTab === 'per_class' ? 'active' : ''} onClick={() => setClsTab('per_class')}><Table2 size={13} /> Per-Class Metrics</button>
          <button className={clsTab === 'correlation' ? 'active' : ''} onClick={() => setClsTab('correlation')}><Grid3X3 size={13} /> Correlation</button>
          <button className={clsTab === 'distributions' ? 'active' : ''} onClick={() => setClsTab('distributions')}><BarChart2 size={13} /> Distributions</button>
        </div>
      </div>

      <section className="eval-metric-strip">
        <div><span>Accuracy</span><strong className="good-text">{(m.accuracy * 100).toFixed(1)}%</strong><small>Overall correct</small></div>
        <div><span>Precision (macro)</span><strong>{(m.precision_macro * 100).toFixed(1)}%</strong><small>Class avg</small></div>
        <div><span>Recall (macro)</span><strong>{(m.recall_macro * 100).toFixed(1)}%</strong><small>Class avg</small></div>
        <div><span>F1 (macro)</span><strong>{(m.f1_macro * 100).toFixed(1)}%</strong><small>Harmonic mean</small></div>
        <div><span>Log loss</span><strong>{m.log_loss.toFixed(4)}</strong><small>Lower is better</small></div>
        <div><span>ROC-AUC / PR-AUC</span><strong>{m.roc_auc?.toFixed(3) ?? '—'} / {m.pr_auc?.toFixed(3) ?? '—'}</strong><small>One-vs-rest avg</small></div>
      </section>

      {clsTab === 'confusion' && (
        <section className="panel explorer-card separated-card">
          <div className="panel-title-row">
            <div>
              <h3>Confusion matrix</h3>
              <p>
                {binaryCm
                  ? `Binary threshold τ = ${threshold.toFixed(2)} · Acc ${(binaryCm.accuracy * 100).toFixed(1)}% · Prec ${(binaryCm.precision * 100).toFixed(1)}% · Rec ${(binaryCm.recall * 100).toFixed(1)}% · F1 ${(binaryCm.f1 * 100).toFixed(1)}%`
                  : 'Rows: actual class · Columns: predicted class'}
              </p>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              {binaryCm && (
                <label className="threshold-control">
                  <span>Threshold <b>{threshold.toFixed(2)}</b></span>
                  <input type="range" min={0.05} max={0.95} step={0.01} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
                </label>
              )}
              <div className="segmented-pills">
                <button className={!normalizedCm ? 'active' : ''} onClick={() => setNormalizedCm(false)}>Counts</button>
                <button className={normalizedCm ? 'active' : ''} onClick={() => setNormalizedCm(true)}>Normalized</button>
              </div>
            </div>
          </div>
          <PlotlyChart
            data={[{
              z: binaryCm ? (normalizedCm ? binaryCm.norm : binaryCm.counts) : cmValues,
              x: binaryCm ? binaryCm.labels : evaluation.classes,
              y: binaryCm ? binaryCm.labels : evaluation.classes,
              type: 'heatmap',
              colorscale: [[0, '#101819'], [0.5, '#6d2a49'], [1, '#65e781']],
              text: (binaryCm
                ? (normalizedCm ? binaryCm.norm : binaryCm.counts).map((row) => row.map((v) => (normalizedCm ? `${(v * 100).toFixed(0)}%` : String(v))))
                : cmText) as unknown as string[],
              texttemplate: '%{text}',
              textfont: { color: '#fff', size: 15 },
              hovertemplate: 'Actual %{y} → Pred %{x}: %{text}<extra></extra>',
            }]}
            height={460}
            layout={{
              margin: { t: 28, r: 24, b: 56, l: 70 },
              xaxis: { title: { text: 'Predicted class' } },
              yaxis: { title: { text: 'Actual class' }, autorange: 'reversed' },
            }}
          />
        </section>
      )}

      {clsTab === 'roc' && (
        <section className="panel explorer-card separated-card">
          <div className="panel-title-row">
            <div>
              <h3>ROC curve (one-vs-rest)</h3>
              <p>Ranking quality across all classification thresholds</p>
            </div>
            <span className="round-pill">MEAN AUC {m.roc_auc?.toFixed(3) ?? '—'}</span>
          </div>
          <PlotlyChart
            data={[
              ...evaluation.roc_curves.map((c) => ({
                x: c.fpr,
                y: c.tpr,
                type: 'scatter' as const,
                mode: 'lines' as const,
                name: `Class ${c.label} (AUC ${c.auc.toFixed(3)})`,
                line: { width: 2.8 },
              })),
              { x: [0, 1], y: [0, 1], type: 'scatter', mode: 'lines', name: 'Random baseline', line: { color: '#63716f', dash: 'dot', width: 1.8 } },
            ]}
            height={460}
            layout={{ xaxis: { title: { text: 'False positive rate' } }, yaxis: { title: { text: 'True positive rate' } } }}
          />
        </section>
      )}

      {clsTab === 'pr' && (
        <section className="panel explorer-card separated-card">
          <div className="panel-title-row">
            <div>
              <h3>Precision–Recall curve</h3>
              <p>Precision trade-off across recall thresholds</p>
            </div>
            <span className="round-pill">MEAN AP {m.pr_auc?.toFixed(3) ?? '—'}</span>
          </div>
          <PlotlyChart
            data={evaluation.pr_curves.map((c) => ({
              x: c.recall,
              y: c.precision,
              type: 'scatter' as const,
              mode: 'lines' as const,
              name: `Class ${c.label} (AP ${c.ap.toFixed(3)})`,
              line: { width: 2.8 },
            }))}
            height={460}
            layout={{ xaxis: { title: { text: 'Recall' } }, yaxis: { title: { text: 'Precision' } } }}
          />
        </section>
      )}

      {clsTab === 'calibration' && (
        <section className="panel explorer-card separated-card">
          <div className="panel-title-row">
            <div>
              <h3>Probability calibration curve</h3>
              <p>Do predicted probabilities match observed positive frequencies?</p>
            </div>
          </div>
          <PlotlyChart
            data={[
              ...evaluation.calibration_curves.map((c) => ({
                x: c.prob_pred,
                y: c.prob_true,
                type: 'scatter' as const,
                mode: 'lines+markers' as const,
                name: `Class ${c.label}`,
                line: { width: 2.4 },
                marker: { size: 9 },
              })),
              { x: [0, 1], y: [0, 1], type: 'scatter', mode: 'lines', name: 'Perfect calibration', line: { color: '#65e781', dash: 'dash', width: 2 } },
            ]}
            height={460}
            layout={{ xaxis: { title: { text: 'Mean predicted probability' } }, yaxis: { title: { text: 'Observed fraction' } } }}
          />
        </section>
      )}

      {clsTab === 'per_class' && (
        <section className="panel explorer-card separated-card">
          <div className="panel-title-row">
            <div>
              <h3>Per-class metrics</h3>
              <p>Precision, recall, F1 score, and validation support for every class</p>
            </div>
          </div>
          <div className="table-scroll">
            <table className="data-table large-table">
              <thead>
                <tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1 score</th><th>Support</th></tr>
              </thead>
              <tbody>
                {evaluation.per_class.map((row) => (
                  <tr key={row.label}>
                    <td><strong>Class {row.label}</strong></td>
                    <td>{(row.precision * 100).toFixed(1)}%</td>
                    <td>{(row.recall * 100).toFixed(1)}%</td>
                    <td className="good-text">{(row.f1 * 100).toFixed(1)}%</td>
                    <td>{row.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {clsTab === 'learning' && renderLearningCurve()}
      {clsTab === 'correlation' && renderCorrelation()}
      {clsTab === 'distributions' && renderDistributions()}
    </div>
  )
}
