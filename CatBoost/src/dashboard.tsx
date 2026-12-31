import { lazy, Suspense, useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { BookOpen, ChevronRight, Layers3, Maximize2, Minimize2, PanelLeftClose, PanelLeftOpen, Route, X } from 'lucide-react'
import { apiFetch } from './api'
import { DatasetExplorer } from './DatasetExplorer'
import { MissingValues, type FillMethod, type FillSummary } from './MissingValues'
import { CatBoostGuide } from './CatBoostGuide'
import { GuidedTour, tourSteps } from './GuidedTour'
import { WorkspaceSetup } from './WorkspaceSetup'
import { demoCsv, type DemoProfile } from './demo'
import { BoundaryExplorer } from './BoundaryExplorer'
import { ExperimentRunner } from './ExperimentRunner'
import type { DatasetProfile, PredictionResult, ShapResult, TrainingResult } from './visualizationTypes'
import './state.css'
import './dashboard-v2.css'
import './lab.css'
import './workspace.css'

const FeatureImportanceView = lazy(() => import('./Explainability').then((m) => ({ default: m.FeatureImportanceView })))
const ExplainabilityView = lazy(() => import('./Explainability').then((m) => ({ default: m.ExplainabilityView })))
const LearningPlot = lazy(() => import('./LearningPlot'))
const LabData = lazy(() => import('./LabData').then((m) => ({ default: m.LabData })))
const LabMetrics = lazy(() => import('./LabMetrics').then((m) => ({ default: m.LabMetrics })))
const GeometryLab = lazy(() => import('./LabModel').then((m) => ({ default: m.GeometryLab })))
const TreeLab = lazy(() => import('./LabModel').then((m) => ({ default: m.TreeLab })))
const ReplayLab = lazy(() => import('./LabModel').then((m) => ({ default: m.ReplayLab })))
const LabExplain = lazy(() => import('./LabExplain').then((m) => ({ default: m.LabExplain })))
const LabAlgorithm = lazy(() => import('./LabAlgorithm').then((m) => ({ default: m.LabAlgorithm })))


const ModelSurface3D = lazy(() => import('./ModelSurface3D').then((module) => ({ default: module.ModelSurface3D })))

const pages = [
  ['3D Explorer', 'Decision view'],
  ['Training', 'Learning process'],
  ['Trees', 'Trees'],
  ['Explain AI', 'Feature importance'],
  ['Evaluation', 'Evaluation'],
  ['Dataset', 'Data'],
  ['Algorithm', 'Theory'],
  ['Tuning', 'Tuning'],
  ['CatBoost Guide', 'Documentation'],
] as const
type Page = typeof pages[number][0]
type Health = { status: string; catboost_available: boolean; dataset_loaded: boolean; workspace_instance?: string }


function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

function isDistribution(value: unknown): boolean {
  return isRecord(value) && (value.kind === 'histogram' || value.kind === 'categories')
}

function isDatasetProfile(value: unknown): value is DatasetProfile {
  if (!isRecord(value)
    || typeof value.name !== 'string'
    || typeof value.rows !== 'number'
    || typeof value.columns !== 'number'
    || typeof value.target !== 'string'
    || (value.task !== 'classification' && value.task !== 'regression')
    || typeof value.missing !== 'number'
    || !isDistribution(value.target_distribution)
    || !Array.isArray(value.preview)
    || !Array.isArray(value.features)) return false

  return value.features.every((feature: unknown) =>
    isRecord(feature)
    && typeof feature.name === 'string'
    && (feature.type === 'Numerical' || feature.type === 'Categorical')
    && typeof feature.missing === 'number'
    && typeof feature.missing_percent === 'number'
    && typeof feature.unique === 'number'
    && isDistribution(feature.distribution),
  )
}

function requireDatasetProfile(value: unknown): DatasetProfile {
  if (!isDatasetProfile(value)) {
    throw new Error('The connected API is outdated and returned an incomplete dataset profile. Redeploy the catboost-api service from the latest GitHub commit.')
  }
  return value
}

const narrowLayout = '(max-width: 930px)'
function subscribeToLayout(update: () => void) {
  const query = window.matchMedia(narrowLayout)
  query.addEventListener('change', update)
  return () => query.removeEventListener('change', update)
}
const isNarrowLayout = () => window.matchMedia(narrowLayout).matches

export default function Dashboard() {
  const [page, setPage] = useState<Page>(() => pages.find(([name]) => name === window.sessionStorage.getItem('catboost-page'))?.[0] ?? '3D Explorer')
  const [navOpen, setNavOpen] = useState(false)
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const narrow = useSyncExternalStore(subscribeToLayout, isNarrowLayout)
  const settingsToggle = useRef<HTMLButtonElement>(null)
  const [dataView, setDataView] = useState('Dataset setup')
  const [explainView, setExplainView] = useState('Importance')
  const [tourStep, setTourStep] = useState<number | null>(null)
  const [trainingView, setTrainingView] = useState('Learning curve')
  const [legacySurface, setLegacySurface] = useState(false)
  const [data, setData] = useState<DatasetProfile | null>(null)
  const [target, setTarget] = useState('')
  const [task, setTask] = useState<'classification' | 'regression'>('classification')
  const [selectedFeature, setSelectedFeature] = useState('')
  const [uploadRevision, setUploadRevision] = useState(0)
  const [sample, setSample] = useState(1)
  const [iteration, setIteration] = useState(1)
  const [iterations, setIterations] = useState(200)
  const [depth, setDepth] = useState(6)
  const [rate, setRate] = useState(.05)
  const [trained, setTrained] = useState<TrainingResult | null>(null)
  const [prediction, setPrediction] = useState<PredictionResult | null>(null)
  const [shap, setShap] = useState<ShapResult | null>(null)
  const [health, setHealth] = useState<Health | null>(null)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [surfaceView, setSurfaceView] = useState<'2d' | '3d'>('3d')
  const [focus, setFocus] = useState(false)
  const [validation, setValidation] = useState(20)
  const [seed, setSeed] = useState(42)
  const [excluded, setExcluded] = useState<string[]>([])

  useEffect(() => {
    window.sessionStorage.setItem('catboost-page', page)
  }, [page])

  const applyWorkspace = useCallback((profile: DatasetProfile, run: TrainingResult | null) => {
    const firstMissing = profile.features.find((feature) => feature.missing > 0 && feature.type === 'Numerical')
      ?? profile.features.find((feature) => feature.missing > 0)
    const nextTarget = run?.target ?? profile.target
    setData(profile)
    setTarget(nextTarget)
    setTask(run?.task ?? profile.task)
    setSelectedFeature(firstMissing?.name ?? profile.features.find((feature) => feature.type === 'Numerical')?.name ?? profile.features[0]?.name ?? '')
    setSample(1)
    setShap(null)
    setPrediction(null)
    setTrained(run)
    setIteration(run?.best_iteration ?? run?.iterations ?? 1)
    const settings = run?.settings
    const inputs = settings?.features
    setExcluded(inputs ? profile.features.filter(({ name }) => name !== nextTarget && !inputs.includes(name)).map(({ name }) => name) : [])
    if (settings) {
      setIterations(settings.iterations)
      setDepth(settings.depth)
      setRate(settings.learning_rate)
      setSeed(settings.random_seed ?? 42)
      setValidation(Math.round((settings.validation_fraction ?? .2) * 100))
    }
  }, [])

  useEffect(() => {
    let active = true
    let loaded = false
    let instance: string | undefined
    async function refresh() {
      try {
        const response = await apiFetch('/api/health')
        if (!response.ok) throw new Error('Could not check the API health.')
        const status = await response.json() as Health
        if (!active) return
        setHealth(status)
        if (status.workspace_instance !== instance) {
          if (instance !== undefined) {
            setTourStep(null)
            setMessage('Your saved session ended. The lab reopened with the bundled demo.')
          }
          loaded = false
          instance = status.workspace_instance
        }
        if (status.dataset_loaded && !loaded) {
          const [datasetResponse, runResponse] = await Promise.all([apiFetch('/api/dataset'), apiFetch('/api/lab/active-run')])
          if (!datasetResponse.ok) throw new Error('Could not restore the active dataset.')
          const payload: unknown = await datasetResponse.json()
          if (!isDatasetProfile(payload)) {
            loaded = true
            setData(null)
            setTrained(null)
            setMessage('The connected API is outdated and returned an incomplete dataset profile. Redeploy the catboost-api service from the latest GitHub commit.')
            return
          }
          const restored = payload
          if (!active) return
          loaded = true
          const run = runResponse.ok ? await runResponse.json() as { result: TrainingResult | null } : null
          if (active) applyWorkspace(restored, run?.result ?? null)
        } else if (!status.dataset_loaded) {
          loaded = false
          if (active) { setData(null); setTrained(null) }
        }
      } catch {
        if (active) setHealth(null)
      }
    }
    void refresh()
    const timer = window.setInterval(() => void refresh(), 3000)
    return () => { active = false; window.clearInterval(timer) }
  }, [applyWorkspace])

  useEffect(() => {
    if (page !== 'Explain AI' || !trained || trained.target !== target || trained.task !== task || !data || !health?.dataset_loaded) return
    let active = true
    const controller = new AbortController()
    const sampleIndex = Math.min(Math.max(sample - 1, 0), data.rows - 1)
    async function refreshExplanation() {
      try {
        const [shapResponse, predictionResponse] = await Promise.all([
          apiFetch(`/api/shap?sample=${sampleIndex}`, { signal: controller.signal }),
          apiFetch(`/api/lab/predict-row?row=${sampleIndex + 1}`, { signal: controller.signal }),
        ])
        const shapPayload = await shapResponse.json()
        const predictionPayload = await predictionResponse.json()
        if (!shapResponse.ok) throw new Error(shapPayload.detail || 'Could not calculate SHAP values.')
        if (!predictionResponse.ok) throw new Error(predictionPayload.detail || 'Could not calculate the prediction.')
        if (active) {
          setShap(shapPayload as ShapResult)
          setPrediction(predictionPayload as PredictionResult)
          setMessage('')
        }
      } catch (error) {
        if (!controller.signal.aborted && active) setMessage(error instanceof Error ? error.message : 'Could not calculate the explanation.')
      }
    }
    void refreshExplanation()
    return () => { active = false; controller.abort() }
  }, [data, health?.dataset_loaded, page, sample, target, task, trained])

  async function upload(file?: File) {
    if (!file) return
    setBusy(true)
    setMessage('')
    try {
      const form = new FormData()
      form.append('file', file)
      const response = await apiFetch('/api/dataset/upload', { method: 'POST', body: form })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Upload failed.')
      const profile = requireDatasetProfile(result)
      const firstMissing = profile.features.find((feature) => feature.missing > 0 && feature.type === 'Numerical')
        ?? profile.features.find((feature) => feature.missing > 0)
      setData(profile)
      setTarget(profile.target)
      setTask(profile.task)
      setSelectedFeature(firstMissing?.name ?? profile.features.find((feature) => feature.type === 'Numerical')?.name ?? profile.features[0]?.name ?? '')
      setUploadRevision((revision) => revision + 1)
      setSample(1)
      setExcluded([])
      setTrained(null)
      setShap(null)
      setPrediction(null)
      setTourStep(null)
      setPage('Dataset')
      setNavOpen(false)
      setDataView('Dataset setup')
      window.scrollTo(0, 0)
      setMessage(`${file.name} loaded · ${profile.rows.toLocaleString()} rows`)
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Could not upload the CSV.')
    } finally {
      setBusy(false)
    }
  }

  async function openDemo(profile: DemoProfile, goToDecision = false) {
    setBusy(true)
    setMessage('')
    try {
      const response = await apiFetch(`/api/lab/demo/${profile}`, { method: 'POST' })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || 'Could not open the bundled model.')
      applyWorkspace(requireDatasetProfile(payload.dataset), payload.result as TrainingResult)
      setTourStep(null)
      setNavOpen(false)
      if (goToDecision) { setLegacySurface(false); setPage('3D Explorer') }
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Could not open the bundled model.')
    } finally {
      setBusy(false)
    }
  }

  function restoreDemo(goToDecision = true) {
    if (data && !trained?.demo_profile && !window.confirm(
      'Replace the current workspace with the saved demo? Download your current CSV first to keep any edits.'
    )) return
    void openDemo('renewal', goToDecision)
  }

  async function loadSample(path: string) {
    if (!path) return
    if (path === `/samples/${demoCsv}`) { restoreDemo(); return }
    try {
      const response = await fetch(path)
      if (!response.ok) throw new Error(`Could not load sample CSV: ${path}`)
      const name = path.split('/').pop() ?? 'sample.csv'
      await upload(new File([await response.blob()], name, { type: 'text/csv' }))
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Could not load sample CSV.')
    }
  }

  async function impute(method: FillMethod, columns: string[]) {
    if (!data || !columns.length) return
    const hadModel = Boolean(trained)
    setBusy(true)
    setMessage('')
    try {
      const response = await apiFetch('/api/dataset/impute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ method, columns, target, task }),
      })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Imputation failed.')
      const profile = requireDatasetProfile(result)
      const { filled } = (result as DatasetProfile & { imputation: FillSummary }).imputation
      setData(profile)
      setTrained(null)
      setShap(null)
      setPrediction(null)
      const remaining = profile.missing ? ` ${profile.missing.toLocaleString()} still missing.` : ' No missing values remain.'
      setMessage(`Filled ${filled.toLocaleString()} ${filled === 1 ? 'cell' : 'cells'}.${remaining}${hadModel ? ' Train again to update the model charts.' : ''}`)
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Could not fill missing values.')
    } finally {
      setBusy(false)
    }
  }

  async function chooseTarget(value: string) {
    if (!value || !data) return
    setTarget(value)
    setTrained(null)
    setShap(null)
    setPrediction(null)
    try {
      const response = await apiFetch(`/api/dataset?target=${encodeURIComponent(value)}&task=${task}`)
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Could not profile the selected target.')
      const profile = requireDatasetProfile(result)
      setData(profile)
      setTask(profile.task)
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Could not profile the selected target.')
    }
  }

  async function chooseTask(value: 'classification' | 'regression') {
    setTask(value)
    setTrained(null)
    setShap(null)
    setPrediction(null)
    if (!data) return
    try {
      const response = await apiFetch(`/api/dataset?target=${encodeURIComponent(target)}&task=${value}`)
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Could not profile the selected task.')
      setData(requireDatasetProfile(result))
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Could not profile the selected task.')
    }
  }

  async function train(destination: Page = '3D Explorer') {
    if (!data) {
      setPage('Dataset')
      setMessage('Load a CSV dataset before training.')
      return
    }
    setBusy(true)
    setMessage('')
    try {
      const response = await apiFetch('/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target, task, iterations, depth, learning_rate: rate, random_seed: seed, validation_fraction: validation / 100, features: selectedInputs }),
      })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Training failed.')
      const model = result as TrainingResult
      setTrained(model)
      setShap(null)
      setPrediction(null)
      setIteration(model.best_iteration ?? model.iterations)
      setMessage(`Model trained in ${model.training_time.toFixed(2)} seconds.`)
      setPage(destination)
      setNavOpen(false)
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Could not train the model.')
    } finally {
      setBusy(false)
    }
  }

  const selectedInputs = data?.features.filter(({ name }) => name !== target && !excluded.includes(name)).map(({ name }) => name) ?? []
  const fitted = Boolean(trained && trained.target === target && trained.task === task && data)
  const modelProps = fitted && trained && data ? { result: trained, profile: data, sample, setSample } : null
  const activePage = page
  const isGuide = activePage === 'CatBoost Guide'
  const current = modelProps?.result
  const lastLearn = current?.train_history.find((point) => point.iteration === current.iterations)?.train
  const cards = current?.task === 'regression'
    ? [['R²', current.metrics.r2?.toFixed(3)], ['Mean abs. error', current.metrics.mae?.toLocaleString(undefined, { maximumFractionDigits: 2 })], ['RMSE', current.metrics.rmse?.toLocaleString(undefined, { maximumFractionDigits: 2 })], ['Trees', current.iterations.toLocaleString()]]
    : [['Accuracy', current?.metrics.accuracy === undefined ? undefined : `${(100 * current.metrics.accuracy).toFixed(1)}%`], ['F1 score', current?.metrics.f1?.toFixed(3)], ['Train loss', lastLearn?.toFixed(3)], ['Trees', current?.iterations.toLocaleString()]]
  const setupChanged = Boolean(current?.settings && (
    iterations !== current.settings.iterations || depth !== current.settings.depth || rate !== current.settings.learning_rate
    || seed !== (current.settings.random_seed ?? 42) || validation !== Math.round((current.settings.validation_fraction ?? .2) * 100)
    || JSON.stringify(selectedInputs) !== JSON.stringify(current.settings.features ?? data?.features.filter((feature) => feature.name !== target).map(({ name }) => name))
  ))
  const reset = () => {
    setIterations(200); setDepth(6); setRate(.05); setValidation(20); setSeed(42); setExcluded([])
    setMessage('Training settings reset to defaults.')
  }
  const needsModel = <section className="workspace-empty">
    <span className="workspace-empty-icon"><Layers3 size={25} /></span>
    <h2>{data ? 'Train CatBoost to open this view' : 'Explore the Customer Lab'}</h2>
    <p>{data ? 'Use the training controls to fit a model on your selected inputs.' : 'Open the pre-trained demo to explore predictions, model behavior, and data quality.'}</p>
    <button className="button-primary" disabled={busy || !health?.catboost_available} onClick={() => data ? train(activePage) : openDemo('renewal', true)}>
      {busy ? 'Working…' : data ? 'Train model' : 'Open pre-trained demo'}
    </button>
  </section>

  function navigate(next: Page) {
    setTourStep(null)
    setPage(next)
    window.scrollTo(0, 0)
  }

  function goToTourStep(step: number) {
    if (!modelProps) return
    setTourStep(step)
    setLegacySurface(false)
    if (step === 1) setExplainView('Row explanation')
    setPage(tourSteps[step].page)
    window.scrollTo(0, 0)
  }

  const settingsVisible = !focus && (narrow ? navOpen : !sidebarCollapsed)
  const settingsLabel = settingsVisible ? 'Hide model settings' : 'Show model settings'

  function closeSettings() {
    if (narrow) setNavOpen(false)
    else setSidebarCollapsed(true)
    settingsToggle.current?.focus()
  }

  function toggleSettings() {
    if (settingsVisible) {
      closeSettings()
      return
    }
    setFocus(false)
    if (narrow) setNavOpen(true)
    else setSidebarCollapsed(false)
  }

  return <div className="studio-shell model-workspace" data-theme="light" data-focus={focus} data-setup-visible={settingsVisible}
    onKeyDown={(e) => { if (e.key === 'Escape') { if (narrow && settingsVisible) closeSettings(); setFocus(false) } }}>
    <header className="workspace-header">
      <button className="workspace-icon workspace-sidebar-toggle" ref={settingsToggle} type="button" aria-label={settingsLabel}
        title={settingsLabel} aria-controls="workspace-settings" aria-expanded={settingsVisible} onClick={toggleSettings}>
        {settingsVisible ? <PanelLeftClose size={21} /> : <PanelLeftOpen size={21} />}
      </button>
      <button className="workspace-brand" onClick={() => navigate('3D Explorer')} aria-label="ModelMind home">
        <span className="workspace-mark" aria-hidden="true"><i /><i /><i /><i /></span><strong>ModelMind</strong>
      </button>
      <div className="workspace-crumb"><span>Labs</span><ChevronRight size={15} /><b>CatBoost</b></div>
      <div className="workspace-header-actions">
        <button className="button-secondary workspace-docs" aria-label="Documentation" aria-pressed={isGuide} onClick={() => navigate(isGuide ? '3D Explorer' : 'CatBoost Guide')}><BookOpen size={17} /><span>Documentation</span></button>
        <button className="workspace-icon" aria-label={focus ? 'Exit focus mode' : 'Focus on graph'} title={focus ? 'Exit focus mode' : 'Focus on graph'} aria-pressed={focus} onClick={() => { setNavOpen(false); setFocus(!focus) }}>{focus ? <Minimize2 size={20} /> : <Maximize2 size={20} />}</button>
      </div>
    </header>
    {narrow && settingsVisible && <button className="workspace-backdrop" aria-label="Close settings panel" onClick={closeSettings} />}
    <WorkspaceSetup data={data} target={target} task={task} features={selectedInputs} exclude={(name) => setExcluded((values) => [...values, name])} restore={(name) => setExcluded((values) => values.filter((value) => value !== name))}
      chooseTarget={chooseTarget} chooseTask={chooseTask} upload={upload} load={loadSample} demoProfile={current?.demo_profile} openDemo={openDemo} reviewMissing={() => {
        navigate('Dataset'); setDataView('Dataset setup'); setNavOpen(false)
      }}
      iterations={iterations} setIterations={setIterations} rate={rate} setRate={setRate}
      depth={depth} setDepth={setDepth} validation={validation} setValidation={setValidation} seed={seed} setSeed={setSeed}
      train={() => train()} reset={reset} ready={Boolean(health?.catboost_available)} busy={busy} fitted={fitted} visible={settingsVisible} close={closeSettings} />
    <main className="workspace-main" aria-label="CatBoost visualization workspace">
      <div className="workspace-status">
        <span className="workspace-dataset-name">{data?.name ?? 'No dataset selected'}</span>
        <span className="workspace-run-state" data-ready={Boolean(current)}><i />{busy ? 'Working…' : setupChanged ? 'Settings changed' : current?.demo_profile ? 'Pre-trained model' : current ? 'Model fitted' : health?.status === 'ok' ? 'Ready to train' : 'API offline'}</span>
      </div>
      {current && !isGuide && <div className="workspace-metrics" aria-label="Model metrics">
        {cards.map(([label, value]) => <article key={label}><span>{label}</span><strong>{value ?? '—'}</strong></article>)}
      </div>}
      {narrow ? <div className="workspace-mobile-view">
        <label>View<select aria-label="Visualization page" value={activePage} onChange={(event) => navigate(event.target.value as Page)}>
          {pages.map(([name, label]) => <option key={name} value={name}>{label}</option>)}
        </select></label>
      </div> : <nav className="workspace-tabs" aria-label="Visualization pages">
        {pages.filter(([name]) => name !== 'CatBoost Guide').map(([name, label]) => <button key={name} aria-current={activePage === name ? 'page' : undefined} onClick={() => navigate(name)}>{label}</button>)}
      </nav>}
      <div className="workspace-visual">
        {message && <div className="workspace-message" role="status"><span>{message}</span><button aria-label="Dismiss status" onClick={() => setMessage('')}><X size={16} /></button></div>}
        {tourStep !== null && modelProps ? <GuidedTour step={tourStep} sample={sample} regression={task === 'regression'} go={goToTourStep} close={() => setTourStep(null)} /> :
          <div className="workspace-learning-actions">
            {modelProps && <button className="button-secondary" disabled={busy} onClick={() => goToTourStep(0)}><Route size={16} /> Start guided tour</button>}
            {data && !current?.demo_profile && <button className="button-secondary" disabled={busy} onClick={() => restoreDemo()}>Restore saved demo</button>}
          </div>}
        <Suspense fallback={<p className="lab-notice" role="status">Loading visualization…</p>}>
          {activePage === '3D Explorer' && modelProps && !legacySurface &&
            <GeometryLab key={`${target}:${task}:${tourStep === 0}`} {...modelProps} openOverlays={() => setLegacySurface(true)} />}
          {activePage === '3D Explorer' && modelProps && legacySurface &&
            <div className="workspace-subtabs"><button onClick={() => setLegacySurface(false)}>Back to prediction geometry</button></div>}
          {activePage === '3D Explorer' && !modelProps && needsModel}
        {activePage === '3D Explorer' && (legacySurface || !fitted) && (fitted
          ? <div className="surface-page">
            <p className="chart-explainer">{task === 'regression'
              ? 'Choose one of four CatBoost regression views below. Polynomial-style describes the surface appearance, not a separate algorithm. Select two numeric features; other inputs stay at the training reference profile.'
              : 'The four screenshot-inspired views are for regression. To see them, choose a numeric target and Regression task in Training, retrain, then return here. Classification continues to show its probability response surface.'}</p>
            <div className="surface-mode-tabs view-mode-tabs" role="tablist" aria-label="Response surface dimension">
              <button className={surfaceView === '2d' ? 'selected' : ''} role="tab" aria-selected={surfaceView === '2d'} onClick={() => setSurfaceView('2d')}>2D heatmap</button>
              <button className={surfaceView === '3d' ? 'selected' : ''} role="tab" aria-selected={surfaceView === '3d'} onClick={() => setSurfaceView('3d')}>3D surface + data</button>
            </div>
            {surfaceView === '2d'
              ? <section className="chart-card"><div className="chart-title"><b>Model response heatmap</b><span>Color encodes predicted probability or target value.</span></div><BoundaryExplorer features={data?.features.filter(({ name }) => !current?.settings?.features || current.settings.features.includes(name)) ?? []} target={target} iteration={iteration} setIteration={setIteration} task={task} maxIteration={trained?.iterations ?? 1} /></section>
              : <Suspense fallback={<div className="empty-state compact"><h2>Loading the 3D surface</h2><p>Preparing the interactive model response view.</p></div>}><ModelSurface3D features={data?.features.filter(({ name }) => !current?.settings?.features || current.settings.features.includes(name)) ?? []} target={target} task={task} iteration={iteration} setIteration={setIteration} trainedIterations={trained?.iterations ?? 0} darkMode={false} /></Suspense>}
          </div>
          : null)}
          {activePage === 'Dataset' && <>
            {data && <LabTabs values={['Dataset setup', 'Data visualizations']} value={dataView} set={setDataView} />}
            {data && dataView === 'Dataset setup' && !current?.demo_profile &&
              <MissingValues key={uploadRevision} data={data} target={target} task={task} busy={busy} apply={impute} />}
            {data && dataView === 'Data visualizations' ? <LabData profile={data} target={target} setSample={setSample} /> :
              <DatasetExplorer data={data} target={target} task={task} selectedFeature={selectedFeature} setSelectedFeature={setSelectedFeature}
                busy={busy} loadSample={loadSample} upload={upload} />}
          </>}
          {activePage === 'Training' && (modelProps ? <>
            <LabTabs values={['Learning curve', 'Row replay']} value={trainingView} set={setTrainingView} />
            {trainingView === 'Learning curve' ? <LearningPlot result={modelProps.result} iteration={iteration} setIteration={setIteration} /> :
              <div className="lab-stack"><RowSelect sample={sample} count={modelProps.profile.rows} set={setSample} />
                <ReplayLab result={modelProps.result} sample={sample} /></div>}
          </> : needsModel)}
          {activePage === 'Trees' && (modelProps ? <div className="lab-stack"><RowSelect sample={sample} count={modelProps.profile.rows} set={setSample} /><TreeLab {...modelProps} /></div> : needsModel)}
          {activePage === 'Evaluation' && (modelProps ? <LabMetrics result={modelProps.result} setSample={setSample} /> : needsModel)}
          {activePage === 'Explain AI' && (modelProps ? <>
            <LabTabs values={['Importance', 'SHAP summary', 'Row explanation', 'Advanced']} value={explainView} set={setExplainView} />
            {explainView === 'Importance' && <FeatureImportanceView result={modelProps.result} shap={shap} />}
            {(explainView === 'SHAP summary' || explainView === 'Row explanation') &&
              <ExplainabilityView result={shap} prediction={prediction} sample={sample} setSample={setSample} rowCount={modelProps.profile.rows}
                classLabels={modelProps.result.evaluation.labels ?? []} view={explainView === 'SHAP summary' ? 'summary' : 'local'} />}
            {explainView === 'Advanced' && <div className="lab-stack"><RowSelect sample={sample} count={modelProps.profile.rows} set={setSample} /><LabExplain {...modelProps} prediction={prediction} /></div>}
          </> : needsModel)}
          {activePage === 'Tuning' && (data ? <ExperimentRunner key={current?.demo_profile ?? target} preTrained={Boolean(current?.demo_profile)} target={target} task={task} depth={depth} setDepth={setDepth} rate={rate} setRate={setRate} features={selectedInputs} validation={validation} openSavedRuns={() => restoreDemo(false)} onTrainingComplete={(result) => { setTrained(result); setIteration(result.best_iteration ?? result.iterations); setShap(null); setPrediction(null) }} /> : needsModel)}
          {activePage === 'Algorithm' && <LabAlgorithm />}
          {activePage === 'CatBoost Guide' && <CatBoostGuide navigate={navigate} />}
        </Suspense>
      </div>
    </main>
  </div>
}

function LabTabs({ values, value, set }: { values: string[]; value: string; set: (choice: string) => void }) {
  return <div className="workspace-subtabs" role="group" aria-label="Workspace view">
    {values.map((choice) => <button type="button" key={choice} aria-pressed={value === choice} onClick={() => set(choice)}>{choice}</button>)}
  </div>
}

function RowSelect({ sample, count, set }: { sample: number; count: number; set: (row: number) => void }) {
  return <label className="lab-field workspace-row">CSV row <input aria-label="CSV row" type="number" min={1} max={count} value={sample} onChange={(e) => set(Math.min(count, Math.max(1, Math.trunc(e.target.valueAsNumber) || 1)))} /></label>
}
