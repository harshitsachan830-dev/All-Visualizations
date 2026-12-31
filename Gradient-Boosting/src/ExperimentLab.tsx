import { useState } from 'react'
import { CheckCircle2, FlaskConical, GitCompareArrows, Play, RefreshCw, ShieldAlert } from 'lucide-react'
import type { Data } from 'plotly.js-dist-min'
import PlotlyChart from './PlotlyChart'
import type { CompareResult, DatasetInput, ExperimentResult, ModelParameters, Task } from './types'

const apiBaseUrl = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

interface ExperimentLabProps {
  mode: 'hyperparams' | 'compare'
  datasetId: string
  task: Task
  parameters: ModelParameters
  customDataset: DatasetInput | null
}

export default function ExperimentLab({ mode, datasetId, task, parameters, customDataset }: ExperimentLabProps) {
  const tab = mode
  const [experiment, setExperiment] = useState<'one_factor' | 'lr_estimators' | 'depth_leaf' | 'seeds'>('lr_estimators')
  const [factor, setFactor] = useState<'n_estimators' | 'learning_rate' | 'max_depth' | 'min_samples_leaf' | 'subsample'>('max_depth')
  const [expResult, setExpResult] = useState<ExperimentResult | null>(null)
  const [compareResult, setCompareResult] = useState<CompareResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const runExperiment = async () => {
    setBusy(true)
    setError('')
    try {
      const resp = await fetch(`${apiBaseUrl}/api/experiment`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset: datasetId,
          task,
          target: customDataset?.target,
          rows: customDataset?.rows,
          imputation: customDataset?.imputation ?? {},
          experiment,
          factor,
          n_estimators: Math.min(parameters.n_estimators, 200),
          learning_rate: parameters.learning_rate,
          max_depth: parameters.max_depth,
          min_samples_leaf: parameters.min_samples_leaf,
          subsample: parameters.subsample,
          random_state: parameters.random_state,
        }),
      })
      if (!resp.ok) throw new Error((await resp.json()).detail ?? 'Experiment failed.')
      setExpResult(await resp.json() as ExperimentResult)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Experiment failed.')
    } finally {
      setBusy(false)
    }
  }

  const runComparison = async () => {
    setBusy(true)
    setError('')
    try {
      const resp = await fetch(`${apiBaseUrl}/api/compare`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset: datasetId,
          task,
          target: customDataset?.target,
          rows: customDataset?.rows,
          imputation: customDataset?.imputation ?? {},
          n_estimators: Math.min(parameters.n_estimators, 200),
          learning_rate: parameters.learning_rate,
          max_depth: parameters.max_depth,
          subsample: parameters.subsample,
          random_state: parameters.random_state,
        }),
      })
      if (!resp.ok) throw new Error((await resp.json()).detail ?? 'Model comparison failed.')
      setCompareResult(await resp.json() as CompareResult)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Model comparison failed.')
    } finally {
      setBusy(false)
    }
  }

  const renderExperimentChart = () => {
    if (!expResult) {
      return (
        <div className="empty-chart">
          Choose an experiment above and click <b>Run experiment</b> to evaluate real validation metrics across hyperparameter combinations.
        </div>
      )
    }

    if ((expResult.experiment === 'lr_estimators' || expResult.experiment === 'depth_leaf') && expResult.scores) {
      const scoreMap: Data[] = [{
        z: expResult.scores,
        x: expResult.x_values?.map(String),
        y: expResult.y_values?.map(String),
        type: 'heatmap',
        colorscale: [[0, '#182428'], [0.45, '#6d2a49'], [0.75, '#ffad42'], [1, '#65e781']],
        text: expResult.scores.map((row) => row.map((v) => v.toFixed(3))) as unknown as string[],
        texttemplate: '%{text}',
        textfont: { color: '#fff', size: 10 },
        hovertemplate: `${expResult.x_label}: %{x}<br>${expResult.y_label}: %{y}<br>${expResult.score_label}: %{z:.4f}<extra></extra>`,
      }]
      const lossMap: Data[] = [{
        z: expResult.losses,
        x: expResult.x_values?.map(String),
        y: expResult.y_values?.map(String),
        type: 'heatmap',
        colorscale: [[0, '#65e781'], [0.5, '#ffad42'], [1, '#fa4e91']],
        text: expResult.losses?.map((row) => row.map((v) => v.toFixed(3))) as unknown as string[],
        texttemplate: '%{text}',
        textfont: { color: '#0a1011', size: 10 },
      }]
      return (
        <div className="explorer-grid">
          <section className="panel explorer-card">
            <div className="panel-title-row"><div><h3>Validation {expResult.score_label} grid</h3><p>{expResult.y_label} × {expResult.x_label} (higher is better)</p></div></div>
            <PlotlyChart data={scoreMap} height={310} layout={{ xaxis: { title: { text: expResult.x_label } }, yaxis: { title: { text: expResult.y_label } } }} />
          </section>
          <section className="panel explorer-card">
            <div className="panel-title-row"><div><h3>Validation {expResult.loss_label} grid</h3><p>{expResult.y_label} × {expResult.x_label} (lower is better)</p></div></div>
            <PlotlyChart data={lossMap} height={310} layout={{ xaxis: { title: { text: expResult.x_label } }, yaxis: { title: { text: expResult.y_label } } }} />
          </section>
        </div>
      )
    }

    if (expResult.experiment === 'seeds' && expResult.results) {
      return (
        <section className="panel explorer-card">
          <div className="panel-title-row">
            <div>
              <h3>Random-seed repeatability ({expResult.results.length} splits)</h3>
              <p>Mean {expResult.score_label}: <b className="good-text">{expResult.mean_score?.toFixed(4)}</b> ± {expResult.std_score?.toFixed(4)}</p>
            </div>
          </div>
          <PlotlyChart
            data={[
              {
                x: expResult.results.map((r) => `Seed ${r.seed}`),
                y: expResult.results.map((r) => r.score),
                type: 'bar',
                name: expResult.score_label,
                marker: { color: '#65e781' },
              },
              {
                x: expResult.results.map((r) => `Seed ${r.seed}`),
                y: expResult.results.map((r) => r.loss),
                type: 'scatter',
                mode: 'lines+markers',
                name: expResult.loss_label,
                yaxis: 'y2',
                line: { color: '#fa4e91', width: 2.2 },
              },
            ]}
            height={330}
            layout={{
              yaxis: { title: { text: expResult.score_label } },
              yaxis2: { title: { text: expResult.loss_label }, overlaying: 'y', side: 'right', gridcolor: 'transparent', tickfont: { size: 9, color: '#fa4e91' } },
            }}
          />
        </section>
      )
    }

    if (expResult.experiment === 'one_factor' && expResult.points) {
      return (
        <section className="panel explorer-card">
          <div className="panel-title-row">
            <div>
              <h3>One-factor sweep: {expResult.factor}</h3>
              <p>All other parameters held constant at your current settings</p>
            </div>
          </div>
          <PlotlyChart
            data={[
              {
                x: expResult.points.map((p) => p.value),
                y: expResult.points.map((p) => p.score),
                type: 'scatter',
                mode: 'lines+markers',
                name: `Validation ${expResult.score_label}`,
                line: { color: '#65e781', width: 2.5 },
              },
              {
                x: expResult.points.map((p) => p.value),
                y: expResult.points.map((p) => p.loss),
                type: 'scatter',
                mode: 'lines+markers',
                name: `Validation ${expResult.loss_label}`,
                yaxis: 'y2',
                line: { color: '#fa4e91', width: 2.2, dash: 'dash' },
              },
            ]}
            height={330}
            layout={{
              xaxis: { title: { text: expResult.factor } },
              yaxis: { title: { text: expResult.score_label } },
              yaxis2: { title: { text: expResult.loss_label }, overlaying: 'y', side: 'right', gridcolor: 'transparent', tickfont: { size: 9, color: '#fa4e91' } },
            }}
          />
        </section>
      )
    }
    return null
  }

  return (
    <div className="module-stack">
      <div className="explorer-toolbar panel">
        <span className="subtab-title">
          {tab === 'hyperparams' ? <><FlaskConical size={14} /> Hyperparameter Lab</> : <><GitCompareArrows size={14} /> Model Comparison</>}
        </span>

        {tab === 'hyperparams' && (
          <>
            <label className="toolbar-select">
              <span>Experiment</span>
              <select value={experiment} onChange={(e) => setExperiment(e.target.value as typeof experiment)}>
                <option value="lr_estimators">Learning rate × Estimators grid</option>
                <option value="depth_leaf">Max depth × Min leaf size grid</option>
                <option value="one_factor">One-factor sweep</option>
                <option value="seeds">Random-seed repeatability</option>
              </select>
            </label>
            {experiment === 'one_factor' && (
              <label className="toolbar-select">
                <span>Factor</span>
                <select value={factor} onChange={(e) => setFactor(e.target.value as typeof factor)}>
                  <option value="max_depth">max_depth</option>
                  <option value="learning_rate">learning_rate</option>
                  <option value="n_estimators">n_estimators</option>
                  <option value="min_samples_leaf">min_samples_leaf</option>
                  <option value="subsample">subsample</option>
                </select>
              </label>
            )}
            <button className="primary-button" onClick={() => void runExperiment()} disabled={busy}>
              {busy ? <RefreshCw size={14} className="spin" /> : <Play size={14} />}
              {busy ? 'Running…' : 'Run experiment'}
            </button>
          </>
        )}

        {tab === 'compare' && (
          <button className="primary-button" onClick={() => void runComparison()} disabled={busy}>
            {busy ? <RefreshCw size={14} className="spin" /> : <GitCompareArrows size={14} />}
            {busy ? 'Comparing…' : 'Compare estimators'}
          </button>
        )}
      </div>

      {error && <div className="error-banner">{error}</div>}

      {tab === 'hyperparams' && renderExperimentChart()}

      {tab === 'compare' && (
        <div className="module-stack">
          {!compareResult ? (
            <section className="panel">
              <div className="empty-chart">
                Click <b>Compare estimators</b> to run a fair, same-split benchmark comparing classical <b>GradientBoosting</b> vs. <b>HistGradientBoosting</b> (plus capability checks for XGBoost, LightGBM, and CatBoost).
              </div>
            </section>
          ) : (
            <>
              <section className="panel explorer-card">
                <div className="panel-title-row">
                  <div>
                    <h3>Fair comparison protocol</h3>
                    <p>
                      Same train/validation split ({compareResult.train_rows} / {compareResult.validation_rows} rows) · Seed {compareResult.random_state} · Metric: <b>{compareResult.score_label}</b> / <b>{compareResult.loss_label}</b>
                    </p>
                  </div>
                </div>
                <div className="table-scroll">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Estimator</th>
                        <th>Status</th>
                        <th>Strategy</th>
                        <th>{compareResult.score_label}</th>
                        <th>{compareResult.loss_label}</th>
                        <th>Extra metric</th>
                        <th>Train time</th>
                      </tr>
                    </thead>
                    <tbody>
                      {compareResult.models.map((m) => (
                        <tr key={m.name}>
                          <td><strong>{m.name}</strong>{m.version && <small className="muted-tag"> v{m.version}</small>}</td>
                          <td>
                            {m.available ? (
                              <span className="status-pill ok"><CheckCircle2 size={12} /> Ready</span>
                            ) : (
                              <span className="status-pill na"><ShieldAlert size={12} /> Not installed</span>
                            )}
                          </td>
                          <td>{m.strategy}</td>
                          <td className="good-text">{m.score !== null ? m.score.toFixed(4) : '—'}</td>
                          <td>{m.loss !== null ? m.loss.toFixed(4) : '—'}</td>
                          <td>{m.extra_metric !== null ? `${m.extra_metric_label}: ${m.extra_metric.toFixed(4)}` : (m.note ?? '—')}</td>
                          <td>{m.training_time !== null ? `${m.training_time.toFixed(4)}s` : '—'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="panel explorer-card">
                <div className="panel-title-row">
                  <div>
                    <h3>Benchmark chart (installed estimators)</h3>
                    <p>Validation {compareResult.score_label} and training time</p>
                  </div>
                </div>
                <PlotlyChart
                  data={[
                    {
                      x: compareResult.models.filter((m) => m.available).map((m) => m.name),
                      y: compareResult.models.filter((m) => m.available).map((m) => m.score),
                      type: 'bar',
                      name: compareResult.score_label,
                      marker: { color: '#65e781' },
                    },
                    {
                      x: compareResult.models.filter((m) => m.available).map((m) => m.name),
                      y: compareResult.models.filter((m) => m.available).map((m) => m.training_time),
                      type: 'bar',
                      name: 'Training time (s)',
                      yaxis: 'y2',
                      marker: { color: '#ffad42' },
                    },
                  ]}
                  height={280}
                  layout={{
                    barmode: 'group',
                    yaxis: { title: { text: compareResult.score_label } },
                    yaxis2: { title: { text: 'Time (s)' }, overlaying: 'y', side: 'right', gridcolor: 'transparent', tickfont: { size: 9, color: '#ffad42' } },
                  }}
                />
              </section>
            </>
          )}
        </div>
      )}
    </div>
  )
}
