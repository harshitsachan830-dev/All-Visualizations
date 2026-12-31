import { useEffect, useState } from 'react'
import {
  Activity, AlertCircle, BarChart3, BookOpen, Box, BrainCircuit, Check, ChevronDown,
  ClipboardCheck, Clock3, Database, Download, FileSpreadsheet, FlaskConical, Gauge,
  GitBranch, GitCompareArrows, LayoutDashboard, Layers3, Settings2, Sparkles, Trees, Upload,
} from 'lucide-react'
import DatasetStudio from './DatasetStudio'
import EvaluationPanel from './EvaluationPanel'
import ExperimentLab from './ExperimentLab'
import ExplainabilityPanel from './ExplainabilityPanel'
import Explorer3D from './Explorer3D'
import GradientBoostingLab from './GradientBoostingLab'
import TreeDiagramPanel from './TreeDiagramPanel'
import {
  BoostingPanel, DecisionBoundaryPanel, FeaturePanel,
  ResidualPanel, SampleList, TrainingCharts,
} from './Visuals'
import type { DatasetInput, ModelParameters, Task, TrainingResult } from './types'
import './App.css'

type View =
  | 'overview'
  | 'rounds'
  | 'explorer'
  | 'trees'
  | 'evaluation'
  | 'residuals'
  | 'explainability'
  | 'hyperparams'
  | 'compare'
  | 'datasets'
  | 'lab'
  | 'settings'

const BUILTIN_DATASETS: { id: string; label: string; task: Task }[] = [
  { id: 'iris', label: 'Iris (3-class)', task: 'classification' },
  { id: 'wine', label: 'Wine (3-class)', task: 'classification' },
  { id: 'breast_cancer', label: 'Breast Cancer (binary)', task: 'classification' },
  { id: 'diabetes', label: 'Diabetes (regression)', task: 'regression' },
  { id: 'synthetic_1d', label: 'Synthetic 1D Wave', task: 'regression' },
  { id: 'synthetic_2d', label: 'Synthetic 2D Surface', task: 'regression' },
  { id: 'synthetic_3d', label: 'Synthetic 3D Clusters', task: 'classification' },
]

const navGroups: { caption: string; items: { id: View; label: string; icon: typeof LayoutDashboard }[] }[] = [
  {
    caption: 'WORKSPACE',
    items: [
      { id: 'overview', label: 'Overview', icon: LayoutDashboard },
      { id: 'rounds', label: 'Boosting Rounds', icon: GitBranch },
      { id: 'explorer', label: '1D / 2D / 3D Explorer', icon: Box },
    ],
  },
  {
    caption: 'DIAGNOSTICS',
    items: [
      { id: 'trees', label: 'Tree Inspector', icon: Trees },
      { id: 'evaluation', label: 'Evaluation Suite', icon: ClipboardCheck },
      { id: 'residuals', label: 'Residual Focus', icon: BarChart3 },
      { id: 'explainability', label: 'Explainability', icon: Sparkles },
    ],
  },
  {
    caption: 'EXPERIMENTS',
    items: [
      { id: 'hyperparams', label: 'Hyperparameter Lab', icon: FlaskConical },
      { id: 'compare', label: 'Model Comparison', icon: GitCompareArrows },
      { id: 'datasets', label: 'Dataset Explorer', icon: Database },
      { id: 'lab', label: 'Theory Guide', icon: BookOpen },
    ],
  },
]

const defaultParameters: ModelParameters = {
  n_estimators: 80,
  learning_rate: 0.08,
  max_depth: 2,
  min_samples_split: 2,
  min_samples_leaf: 1,
  subsample: 0.85,
  max_features: 'all',
  loss: 'log_loss',
  criterion: 'friedman_mse',
  ccp_alpha: 0,
  early_stopping: false,
  validation_fraction: 0.15,
  n_iter_no_change: 10,
  random_state: 42,
}

const apiBaseUrl = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

function App() {
  const [view, setView] = useState<View>('explorer')
  const [datasetId, setDatasetId] = useState('iris')
  const [datasetLabel, setDatasetLabel] = useState('Iris (3-class)')
  const [task, setTask] = useState<Task>('classification')
  const [customDataset, setCustomDataset] = useState<DatasetInput | null>(null)
  const [parameters, setParameters] = useState<ModelParameters>(defaultParameters)
  const [result, setResult] = useState<TrainingResult | null>(null)
  const [round, setRound] = useState(1)
  const [selectedSample, setSelectedSample] = useState('')
  const [playing, setPlaying] = useState(false)
  const [busy, setBusy] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    const controller = new AbortController()
    const loadDefault = async () => {
      setBusy(true)
      try {
        const response = await fetch(`${apiBaseUrl}/api/pretrained`, {
          method: 'GET',
          signal: controller.signal,
        })
        if (!response.ok) throw new Error((await response.json()).detail ?? 'Could not load pretrained model.')
        const data = await response.json() as TrainingResult
        setResult(data)
        setRound(data.rounds.length)
        setSelectedSample(data.samples[0]?.sample_id ?? '')
        setError('')
      } catch (cause) {
        if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : 'Could not reach the training API.')
      } finally {
        if (!controller.signal.aborted) setBusy(false)
      }
    }
    void loadDefault()
    return () => controller.abort()
  }, [])

  const runTraining = async (datasetInput?: DatasetInput, overrideDatasetId?: string, overrideTask?: Task) => {
    setBusy(true)
    setPlaying(false)
    setError('')
    const activeTask = datasetInput?.task ?? overrideTask ?? task
    const activeDataset = datasetInput ? 'custom' : (overrideDatasetId ?? datasetId)
    const payload = {
      dataset: activeDataset,
      task: activeTask,
      target: datasetInput?.target ?? customDataset?.target,
      rows: datasetInput?.rows ?? customDataset?.rows,
      imputation: datasetInput?.imputation ?? customDataset?.imputation,
      ...parameters,
      loss: activeTask === 'classification' && !['log_loss', 'exponential'].includes(parameters.loss)
        ? 'log_loss'
        : activeTask === 'regression' && !['squared_error', 'absolute_error', 'huber', 'quantile'].includes(parameters.loss)
          ? 'squared_error'
          : parameters.loss,
    }
    try {
      const response = await fetch(`${apiBaseUrl}/api/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      if (!response.ok) {
        const body = await response.json()
        throw new Error(body.detail ?? 'Training failed. Check the dataset and model settings.')
      }
      const data = await response.json() as TrainingResult
      setResult(data)
      setRound(data.rounds.length)
      setSelectedSample(data.samples[0]?.sample_id ?? '')
      if (datasetInput) {
        setCustomDataset(datasetInput)
        setDatasetId('custom')
        setDatasetLabel('Custom CSV')
        setTask(datasetInput.task)
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not reach the local training API.')
    } finally {
      setBusy(false)
    }
  }

  const maxRound = result?.rounds.length ?? 1
  useEffect(() => {
    if (!playing || !result) return
    const timer = window.setInterval(() => {
      setRound((current) => {
        if (current >= maxRound) {
          setPlaying(false)
          return maxRound
        }
        return current + 1
      })
    }, 600)
    return () => window.clearInterval(timer)
  }, [playing, maxRound, result])

  const setViewFromNav = (nextView: View) => {
    setPlaying(false)
    setView(nextView)
  }

  const exportReport = () => {
    if (!result) return
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = `gb-lab-${result.summary.dataset}-seed${parameters.random_state}.json`
    anchor.click()
    URL.revokeObjectURL(url)
  }

  const metadata = result?.rounds[Math.max(0, round - 1)]
  const scoreValue = result?.summary.task === 'classification'
    ? `${((metadata?.valid_score ?? 0) * 100).toFixed(1)}%`
    : (metadata?.valid_score ?? 0).toFixed(3)
  const sampleHistory = result?.sample_history ?? []

  const handleDatasetChange = (value: string) => {
    if (value === 'custom') {
      setDatasetId('custom')
      setDatasetLabel('Custom CSV')
      return
    }
    const found = BUILTIN_DATASETS.find((d) => d.id === value)
    if (!found) return
    setDatasetId(found.id)
    setDatasetLabel(found.label)
    setTask(found.task)
    setParameters((current) => ({
      ...current,
      loss: found.task === 'regression' ? 'squared_error' : 'log_loss',
    }))
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <button className="brand" onClick={() => setViewFromNav('overview')} aria-label="Gradient Boosting Visualizer home">
          <span className="brand-mark"><BrainCircuit size={26} strokeWidth={2.2} /></span>
          <span><strong>Gradient</strong><small>BOOST LAB v2</small></span>
        </button>

        <nav className="main-nav" aria-label="Main navigation">
          {navGroups.map((group) => (
            <div key={group.caption} className="nav-group">
              <div className="nav-caption">{group.caption}</div>
              {group.items.map(({ id, label, icon: Icon }) => (
                <button key={id} className={`nav-item ${view === id ? 'active' : ''}`} onClick={() => setViewFromNav(id)}>
                  <Icon size={15} strokeWidth={2.1} />
                  <span>{label}</span>
                  {id === 'datasets' && datasetId === 'custom' && <i className="nav-dot" />}
                </button>
              ))}
            </div>
          ))}
        </nav>

        <div className="sidebar-bottom">
          {result && (
            <div className="sidebar-run-state">
              <span className="status-led" />
              <span>
                <small>{datasetLabel.toUpperCase()}</small>
                <strong>Best R{result.summary.best_round ?? result.rounds.length} · {result.summary.n_estimators} trees</strong>
              </span>
            </div>
          )}
          <button className={`nav-item settings-nav ${view === 'settings' ? 'active' : ''}`} onClick={() => setViewFromNav('settings')}>
            <Settings2 size={15} />
            <span>Model settings</span>
          </button>
          <div className="sidebar-credit">
            <span>GB</span>
            <span>Plotly + sklearn<small>{result?.summary.sklearn_version ? `v${result.summary.sklearn_version}` : 'Local engine'}</small></span>
          </div>
        </div>
      </aside>

      <main className={`main-area ${view === 'overview' ? 'is-overview' : 'is-focused'}`}>
        {view === 'overview' && (
          <>
            <header className="top-header">
              <div className="heading-copy">
                <div className="eyebrow">MODEL EXPLORER <span>/</span> OVERVIEW</div>
                <h1>Gradient Boosting</h1>
                <p>Watch weak learners correct the errors left by the ensemble.</p>
              </div>
              <div className="header-controls">
                <label className="select-control dataset-select">
                  <span>DATASET</span>
                  <span className="select-icon"><FileSpreadsheet size={14} /></span>
                  <select value={datasetId} onChange={(e) => handleDatasetChange(e.target.value)}>
                    {BUILTIN_DATASETS.map((d) => <option key={d.id} value={d.id}>{d.label}</option>)}
                    {customDataset && <option value="custom">Custom CSV</option>}
                  </select>
                  <ChevronDown size={13} className="select-chevron" />
                </label>
                <label className="select-control task-select">
                  <span>MODEL TYPE</span>
                  <span className="select-icon warm"><Layers3 size={14} /></span>
                  <select value={task} onChange={(e) => {
                    const t = e.target.value as Task
                    setTask(t)
                    setParameters((c) => ({ ...c, loss: t === 'regression' ? 'squared_error' : 'log_loss' }))
                  }}>
                    <option value="classification">Classifier</option>
                    <option value="regression">Regressor</option>
                  </select>
                  <ChevronDown size={13} className="select-chevron" />
                </label>
                {result && (
                  <button className="icon-button export-button" onClick={exportReport} aria-label="Export model report" title="Export experiment JSON">
                    <Download size={16} />
                  </button>
                )}
                <button className="primary-button train-button" onClick={() => void runTraining()} disabled={busy}>
                  <Sparkles size={15} />{busy ? 'Training…' : 'Train model'}
                </button>
              </div>
            </header>

            <div className="parameter-strip">
              <span className="strip-label"><Settings2 size={13} /> MODEL PARAMETERS</span>
              <label><span>Estimators</span><select value={parameters.n_estimators} onChange={(e) => setParameters((c) => ({ ...c, n_estimators: Number(e.target.value) }))}>{[20, 40, 80, 120, 200, 300, 500].map((v) => <option key={v}>{v}</option>)}</select></label>
              <label className="range-control"><span>Learning rate <b>{parameters.learning_rate.toFixed(2)}</b></span><input aria-label="Learning rate" type="range" min="0.01" max="0.4" step="0.01" value={parameters.learning_rate} onChange={(e) => setParameters((c) => ({ ...c, learning_rate: Number(e.target.value) }))} /></label>
              <label><span>Max depth</span><select value={parameters.max_depth} onChange={(e) => setParameters((c) => ({ ...c, max_depth: Number(e.target.value) }))}>{[1, 2, 3, 4, 5, 6].map((v) => <option key={v}>{v}</option>)}</select></label>
              <label><span>Subsample</span><select value={parameters.subsample} onChange={(e) => setParameters((c) => ({ ...c, subsample: Number(e.target.value) }))}>{[0.5, 0.65, 0.8, 0.85, 1].map((v) => <option key={v} value={v}>{v.toFixed(2)}</option>)}</select></label>
              <label><span>Loss</span><select value={parameters.loss} onChange={(e) => setParameters((c) => ({ ...c, loss: e.target.value }))}>{task === 'classification' ? <><option value="log_loss">Log loss</option><option value="exponential">Exponential</option></> : <><option value="squared_error">Squared error</option><option value="absolute_error">Absolute error</option><option value="huber">Huber</option><option value="quantile">Quantile</option></>}</select></label>
              <button className="reset-control" onClick={() => { setParameters(defaultParameters); setRound(1); setPlaying(false) }}>Reset <span>↺</span></button>
            </div>
          </>
        )}

        {error && <div className="error-banner"><AlertCircle size={16} /><span>{error}</span>{!result && <button onClick={() => void runTraining()}>Retry</button>}</div>}

        {busy && !result ? (
          <div className="loading-state"><span className="loading-mark"><Trees size={23} /></span><strong>Growing the first ensemble</strong><span>Preparing the dataset and staging model rounds…</span></div>
        ) : result ? (
          <>
            {view === 'overview' && (
              <>
                <section className="metric-grid">
                  <Metric icon={Gauge} label={result.summary.score_label} value={scoreValue} note={`Validation · round ${round}`} tone="green" />
                  <Metric icon={Activity} label={`${result.summary.loss_label} · current`} value={(metadata?.valid_loss ?? result.summary.final_loss).toFixed(4)} note={`Train ${(metadata?.train_loss ?? 0).toFixed(4)} · Best R${result.summary.best_round ?? round}`} tone="pink" />
                  <Metric icon={Trees} label="Estimators" value={String(round)} note={`of ${result.summary.n_estimators} trees${result.summary.early_stopped ? ' (early stop)' : ''}`} tone="amber" />
                  <Metric icon={Clock3} label="Training time" value={`${result.summary.training_time.toFixed(2)}s`} note={`${result.summary.train_rows} train · ${result.summary.validation_rows} valid`} tone="red" />
                </section>
                <div className="dashboard-top-grid">
                  <BoostingPanel result={result} round={round} onRoundChange={setRound} playing={playing} onTogglePlay={() => setPlaying((c) => !c)} />
                  <TrainingCharts rounds={result.rounds} activeRound={round} scoreLabel={result.summary.score_label} />
                </div>
                <div className="dashboard-bottom-grid">
                  <DecisionBoundaryPanel boundary={result.boundary} round={round} selectedSample={selectedSample} onSelectSample={setSelectedSample} />
                  <ResidualPanel history={sampleHistory} round={round} task={task} selectedSample={selectedSample} />
                  <FeaturePanel result={result} />
                </div>
                <div className="overview-foot">
                  <span><Check size={13} /> {datasetLabel} · target <b>{result.summary.target}</b></span>
                  <span>{result.summary.model_type} · seed {parameters.random_state} · best round {result.summary.best_round ?? result.rounds.length}</span>
                  <button onClick={() => setViewFromNav('explorer')}>Open 1D / 2D / 3D Explorer <ChevronDown size={13} /></button>
                </div>
              </>
            )}

            {view === 'rounds' && (
              <div className="module-stack">
                <div className="focus-layout">
                  <div>
                    <BoostingPanel result={result} round={round} onRoundChange={setRound} playing={playing} onTogglePlay={() => setPlaying((c) => !c)} />
                    <TrainingCharts rounds={result.rounds} activeRound={round} scoreLabel={result.summary.score_label} />
                  </div>
                  <ResidualPanel history={sampleHistory} round={round} task={task} selectedSample={selectedSample} />
                </div>
                <TreeDiagramPanel result={result} round={round} onRoundChange={setRound} selectedSample={selectedSample} sampleHistory={sampleHistory} />
              </div>
            )}

            {view === 'explorer' && (
              <Explorer3D
                result={result}
                round={round}
                onRoundChange={setRound}
                playing={playing}
                onTogglePlay={() => setPlaying((c) => !c)}
                selectedSample={selectedSample}
                onSelectSample={setSelectedSample}
                datasetId={datasetId}
                datasets={BUILTIN_DATASETS}
                onDatasetChange={(nextId) => {
                  const found = BUILTIN_DATASETS.find((d) => d.id === nextId)
                  handleDatasetChange(nextId)
                  if (found) void runTraining(undefined, found.id, found.task)
                }}
                task={task}
                busy={busy}
                onTaskChange={(nextTask) => {
                  setTask(nextTask)
                  setParameters((c) => ({ ...c, loss: nextTask === 'regression' ? 'squared_error' : 'log_loss' }))
                  void runTraining(undefined, undefined, nextTask)
                }}
              />
            )}

            {view === 'trees' && (
              <TreeDiagramPanel result={result} round={round} onRoundChange={setRound} selectedSample={selectedSample} sampleHistory={sampleHistory} />
            )}

            {view === 'evaluation' && <EvaluationPanel result={result} />}

            {view === 'residuals' && (
              <div className="focus-layout wide-focus">
                <ResidualPanel history={sampleHistory} round={round} task={task} selectedSample={selectedSample} />
                <div>
                  <DecisionBoundaryPanel boundary={result.boundary} round={round} selectedSample={selectedSample} onSelectSample={setSelectedSample} />
                  <SampleList samples={result.samples} selectedId={selectedSample} onSelect={setSelectedSample} />
                </div>
              </div>
            )}

            {view === 'explainability' && (
              <ExplainabilityPanel result={result} selectedSample={selectedSample} onSelectSample={setSelectedSample} />
            )}

            {view === 'hyperparams' && (
              <ExperimentLab mode="hyperparams" datasetId={datasetId} task={task} parameters={parameters} customDataset={customDataset} />
            )}

            {view === 'compare' && (
              <ExperimentLab mode="compare" datasetId={datasetId} task={task} parameters={parameters} customDataset={customDataset} />
            )}

            {view === 'datasets' && (
              <DatasetStudio onUseDataset={(dataset) => { setViewFromNav('overview'); void runTraining(dataset) }} />
            )}

            {view === 'lab' && <GradientBoostingLab />}

            {view === 'settings' && (
              <div className="settings-view">
                <section className="panel settings-summary">
                  <div className="eyebrow">ADVANCED HYPERPARAMETERS</div>
                  <h3>Tree constraints & regularization</h3>
                  <p>Changes apply the next time you click Train model.</p>
                  <div className="settings-form-grid">
                    <label className="field-control">
                      <span>Min samples split</span>
                      <input type="number" min={2} max={40} value={parameters.min_samples_split} onChange={(e) => setParameters((c) => ({ ...c, min_samples_split: Number(e.target.value) || 2 }))} />
                    </label>
                    <label className="field-control">
                      <span>Min samples leaf</span>
                      <input type="number" min={1} max={40} value={parameters.min_samples_leaf} onChange={(e) => setParameters((c) => ({ ...c, min_samples_leaf: Number(e.target.value) || 1 }))} />
                    </label>
                    <label className="field-control">
                      <span>Max features</span>
                      <select value={parameters.max_features} onChange={(e) => setParameters((c) => ({ ...c, max_features: e.target.value }))}>
                        <option value="all">All features</option>
                        <option value="sqrt">sqrt(p)</option>
                        <option value="log2">log2(p)</option>
                        <option value="0.7">70%</option>
                        <option value="0.5">50%</option>
                      </select>
                    </label>
                    <label className="field-control">
                      <span>Split criterion</span>
                      <select value={parameters.criterion} onChange={(e) => setParameters((c) => ({ ...c, criterion: e.target.value as 'friedman_mse' | 'squared_error' }))}>
                        <option value="friedman_mse">Friedman MSE</option>
                        <option value="squared_error">Squared Error</option>
                      </select>
                    </label>
                    <label className="field-control">
                      <span>Pruning (ccp_alpha)</span>
                      <input type="number" min={0} max={1} step={0.01} value={parameters.ccp_alpha} onChange={(e) => setParameters((c) => ({ ...c, ccp_alpha: Math.max(0, Number(e.target.value) || 0) }))} />
                    </label>
                    <label className="field-control">
                      <span>Random seed</span>
                      <input type="number" value={parameters.random_state} onChange={(e) => setParameters((c) => ({ ...c, random_state: Number(e.target.value) || 42 }))} />
                    </label>
                  </div>
                  <div className="early-stop-row">
                    <label className="checkbox-control">
                      <input type="checkbox" checked={parameters.early_stopping} onChange={(e) => setParameters((c) => ({ ...c, early_stopping: e.target.checked }))} />
                      <span>Enable early stopping (patience: {parameters.n_iter_no_change} rounds)</span>
                    </label>
                  </div>
                  <div className="settings-actions">
                    <button className="primary-button" onClick={() => { setViewFromNav('overview'); void runTraining() }}>
                      <Sparkles size={14} /> Train with these settings
                    </button>
                    <button className="quiet-button" onClick={exportReport}><Download size={15} /> Export run JSON</button>
                  </div>
                </section>

                <section className="panel settings-note">
                  <div className="eyebrow">ACTIVE EXPERIMENT</div>
                  <h2>{result.summary.model_type}</h2>
                  <p>Current run · {datasetLabel} · target {result.summary.target}</p>
                  <div className="settings-detail-grid">
                    <span>Training rows<strong>{result.summary.train_rows}</strong></span>
                    <span>Validation rows<strong>{result.summary.validation_rows}</strong></span>
                    <span>Features<strong>{result.summary.feature_names.length}</strong></span>
                    <span>Best round<strong>{result.summary.best_round ?? result.rounds.length}</strong></span>
                    <span>Early stopped<strong>{result.summary.early_stopped ? 'Yes' : 'No'}</strong></span>
                    <span>sklearn<strong>{result.summary.sklearn_version ?? '1.8.0'}</strong></span>
                  </div>
                </section>
              </div>
            )}
          </>
        ) : view === 'datasets' ? (
          <DatasetStudio onUseDataset={(dataset) => { setViewFromNav('overview'); void runTraining(dataset) }} />
        ) : (
          <div className="loading-state"><span className="loading-mark"><Upload size={23} /></span><strong>Training service unavailable</strong><span>Start the local FastAPI service and retry the experiment.</span></div>
        )}

        <footer className="page-footer">
          <span><span className="footer-led" /> Gradient Boosting Visualization Lab</span>
          <span>Model session cached · 1D/2D/3D Explorer never retrains</span>
          <span>Plotly + scikit-learn <b>·</b> v2</span>
        </footer>
      </main>
    </div>
  )
}

function Metric({ icon: Icon, label, value, note, tone }: { icon: typeof Gauge; label: string; value: string; note: string; tone: string }) {
  return (
    <div className={`metric-card metric-${tone}`}>
      <span className="metric-icon"><Icon size={19} strokeWidth={2.2} /></span>
      <div className="metric-copy"><span>{label}</span><strong>{value}</strong><small>{note}</small></div>
      <div className="metric-spark" aria-hidden="true"><i /><i /><i /><i /><i /><i /><i /></div>
    </div>
  )
}

export default App
