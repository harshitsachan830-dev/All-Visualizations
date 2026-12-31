import { lazy, Suspense, useEffect, useState } from 'react'
import { FlaskConical } from 'lucide-react'
import { apiFetch } from './api'
import type { TrainingResult } from './visualizationTypes'
import './ExperimentRunner.css'

import type { LabRun } from './LabExperiments'

const LabExperiments = lazy(() => import('./LabExperiments'))
type Experiment = LabRun & { iterations: number; training_result?: TrainingResult }

export function ExperimentRunner({ preTrained = false, target, task, depth, setDepth, rate, setRate, features, validation, openSavedRuns, onTrainingComplete }: { preTrained?: boolean; target: string; task: string; depth: number; setDepth: (value: number) => void; rate: number; setRate: (value: number) => void; features: string[]; validation: number; openSavedRuns: () => void; onTrainingComplete: (result: TrainingResult) => void }) {
  const [iterations, setIterations] = useState(200)
  const [l2, setL2] = useState(3)
  const [randomStrength, setRandomStrength] = useState(1)
  const [runs, setRuns] = useState<Experiment[]>([])
  const [loadingRuns, setLoadingRuns] = useState(true)
  const [loss, setLoss] = useState(task === 'regression' ? 'RMSE' : 'Auto')
  const [boosting, setBoosting] = useState('Plain')
  const [borderCount, setBorderCount] = useState(128)
  const [oneHot, setOneHot] = useState(2)
  const [patience, setPatience] = useState(30)
  const [cvFolds, setCvFolds] = useState(0)
  const [seed, setSeed] = useState(42)
  const [retainBest, setRetainBest] = useState(true)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')

  useEffect(() => {
    const controller = new AbortController()
    apiFetch('/api/experiments', { signal: controller.signal })
      .then(async (response) => {
        const result = await response.json()
        if (!response.ok) throw new Error(result.detail || 'Could not load experiment history.')
        return result as { experiments: Experiment[] }
      })
      .then((result) => setRuns(result.experiments))
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setMessage(error instanceof Error ? error.message : 'Could not load experiment history.')
      })
      .finally(() => { if (!controller.signal.aborted) setLoadingRuns(false) })
    return () => controller.abort()
  }, [])

  async function runExperiment() {
    setBusy(true)
    setMessage('')
    try {
      const response = await apiFetch('/api/experiments', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ target, task, iterations, depth, learning_rate: rate, l2_leaf_reg: l2, random_strength: randomStrength, loss_function: task === 'regression' ? loss : 'Auto', boosting_type: boosting, border_count: borderCount, one_hot_max_size: oneHot, patience, use_best_model: retainBest, cv_folds: cvFolds, random_seed: seed, features, validation_fraction: validation / 100 }) })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Experiment failed')
      setRuns((current) => [...current, result])
      if (result.training_result) onTrainingComplete(result.training_result)
      setMessage(`Run ${result.run_id} completed in ${result.training_time.toFixed(2)} seconds.`)
    } catch (error) { setMessage(error instanceof Error ? error.message : 'Experiment failed') }
    finally { setBusy(false) }
  }

  const matching = runs.filter((run) => run.configuration.task === task && run.configuration.target === target)
  const comparable = matching.filter((run) =>
    (run.configuration.random_seed ?? 42) === seed &&
    (run.configuration.validation_fraction ?? .2) === validation / 100 &&
    (!run.configuration.features || JSON.stringify(run.configuration.features) === JSON.stringify(features))
  )
  return <div className="lab-stack">
    {preTrained ? <p className="lab-notice">Compare four saved runs on the same validation split, including their three-fold validation scores.</p> : <details className="lab-notice tuning-settings" open={!comparable.length || undefined}><summary>Experiment configuration</summary><p>Charts compare runs with the same split, seed and input features.</p><div className="setting-fields">
    <label>Iterations <input type="number" min="10" max="1000" step="10" value={iterations} onChange={(event) => setIterations(Math.max(10, Math.min(1000, Number(event.target.value))))} /></label>
    <label>Tree depth · {depth}<input type="range" min="2" max="10" value={depth} onChange={(event) => setDepth(Number(event.target.value))} /></label>
    <label>Learning rate · {rate.toFixed(2)}<input type="range" min=".01" max=".3" step=".01" value={rate} onChange={(event) => setRate(Number(event.target.value))} /></label>
    <label>L2 regularization<input type="number" min="0" max="100" value={l2} onChange={(event) => setL2(Number(event.target.value))} /></label>
    <label>Random strength<input type="number" min="0" max="100" value={randomStrength} onChange={(event) => setRandomStrength(Number(event.target.value))} /></label>
    <label>Loss function<select value={task === 'regression' ? loss : 'Auto'} onChange={(e) => setLoss(e.target.value)}>{(task === 'regression' ? ['RMSE', 'MAE'] : ['Auto']).map((name) => <option key={name}>{name}</option>)}</select></label>
    <label>Boosting<select value={boosting} onChange={(e) => setBoosting(e.target.value)}><option>Plain</option><option>Ordered</option></select></label>
    <label>Training split seed<input type="number" min="0" max="2147483647" step="1" value={seed} onChange={(e) => setSeed(+e.target.value)} /></label>
    <label>Cross-validation<select value={cvFolds} onChange={(e) => setCvFolds(+e.target.value)}><option value={0}>Off</option><option value={3}>3 folds</option><option value={5}>5 folds</option></select></label>
    <details><summary>Quantization and stopping</summary>
      <label>Numeric border count<input type="number" min="2" max="254" value={borderCount} onChange={(e) => setBorderCount(+e.target.value)} /></label>
      <label>One-hot limit<input type="number" min="1" max="30" value={oneHot} onChange={(e) => setOneHot(+e.target.value)} /></label>
      <label>Early stopping patience<input type="number" min="1" max="200" value={patience} onChange={(e) => setPatience(+e.target.value)} /></label>
      <label><input type="checkbox" checked={retainBest} onChange={(e) => setRetainBest(e.target.checked)} /> Retain best model prefix</label>
    </details>
    <button className="primary-button" onClick={runExperiment} disabled={busy}><FlaskConical size={14} />{busy ? 'Training…' : 'Run experiment'}</button>
  </div></details>}
    {message && <p className="lab-notice" role="status">{message}</p>}
    {!loadingRuns && !comparable.length && <section className="lab-notice">
      <h3>{matching.length ? 'No runs match these settings' : 'No experiments for this target yet'}</h3>
      <p>{matching.length ? 'Use the same seed, validation split, and input columns as a previous run to compare it here.' : 'Run an experiment to create a comparison. The saved demo already has four runs to explore.'}</p>
      {!preTrained && <button className="button-secondary" disabled={busy} onClick={openSavedRuns}>Open saved comparisons</button>}
    </section>}
    {!!comparable.length && <Suspense fallback={<p className="lab-notice">Loading comparison charts…</p>}><LabExperiments runs={comparable} /></Suspense>}
    <details className="lab-notice experiment-history"><summary>Experiment history · {matching.length} runs</summary><div className="table-scroll"><table><thead><tr><th>RUN</th><th>DEPTH</th><th>RATE</th><th>ITERATIONS</th><th>VALIDATION</th><th>TIME</th></tr></thead><tbody>{matching.map((run) => <tr key={run.run_id}><td>Experiment {run.run_id}</td><td>{run.configuration.depth}</td><td>{run.configuration.learning_rate.toFixed(2)}</td><td>{run.iterations}</td><td>{(run.metrics.accuracy ?? run.metrics.r2 ?? run.metrics.rmse)?.toFixed(3) ?? '—'}</td><td>{run.training_time.toFixed(2)}s</td></tr>)}</tbody></table>{!matching.length && <p className="experiment-empty">Run an experiment to add model results to this history.</p>}</div></details></div>
}