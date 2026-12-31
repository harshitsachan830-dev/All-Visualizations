import { Download, Play, RotateCcw, Upload, X } from 'lucide-react'
import { demoCsv, demoProfiles, type DemoProfile } from './demo'
import type { DatasetProfile } from './visualizationTypes'

export const datasets = [
  [demoCsv, 'Customer Lab'],
  ['two-moons.csv', 'Two moons'],
  ['customer-churn.csv', 'Customer churn'],
  ['house-prices.csv', 'House prices'],
  ['flower-species.csv', 'Flower species'],
] as const

type SliderProps = {
  label: string; value: number; min: number; max: number; step: number; set: (value: number) => void; suffix?: string
}

function Slider({ label, value, min, max, step, set, suffix = '' }: SliderProps) {
  return <div className="setup-slider">
    <label>{label}<input aria-label={label} type="range" min={min} max={max} step={step} value={value} onChange={(e) => set(Number(e.target.value))} style={{ accentColor: 'var(--workspace-accent)' }} /></label>
    <output aria-label={`${label} value`}>{value}{suffix}</output>
  </div>
}

type Props = {
  data: DatasetProfile | null
  target: string
  task: 'classification' | 'regression'
  features: string[]
  exclude: (name: string) => void
  restore: (name: string) => void
  chooseTarget: (value: string) => void
  chooseTask: (task: Props['task']) => void
  upload: (file?: File) => void
  load: (path: string, demo?: boolean) => void
  iterations: number
  setIterations: (n: number) => void
  rate: number
  setRate: (n: number) => void
  depth: number
  setDepth: (n: number) => void
  validation: number
  setValidation: (n: number) => void
  seed: number
  setSeed: (n: number) => void
  train: () => void
  reset: () => void
  busy: boolean
  ready: boolean
  fitted: boolean
  visible: boolean
  close: () => void
  demoProfile?: DemoProfile
  openDemo: (profile: DemoProfile) => void
  reviewMissing: () => void
}

export function WorkspaceSetup(p: Props) {
  const omitted = p.data?.features.filter(({ name }) => name !== p.target && !p.features.includes(name)) ?? []
  const current = datasets.some(([name]) => name === p.data?.name) ? p.data?.name : p.data ? 'upload' : ''
  return <aside className="workspace-setup" id="workspace-settings" inert={!p.visible} aria-label="Model settings">
    <div className="setup-scroll">
      <div className="setup-heading"><div><h1>CatBoost Lab</h1><p>Explore how boosted trees learn from data.</p></div><button className="setup-close workspace-icon" aria-label="Close model settings" onClick={p.close}><X size={20} /></button></div>
      <fieldset disabled={p.busy}>
        <legend>Dataset</legend>
        <div className="setup-dataset">
          <select aria-label="Dataset" value={current} onChange={(e) => p.load(`/samples/${e.target.value}`)}>
            <option value="" disabled>Choose a dataset</option>
            {datasets.map(([file, label]) => <option key={file} value={file}>{label}</option>)}
            {current === 'upload' && <option value="upload" disabled>{p.data?.name}</option>}
          </select>
          <label className="setup-upload"><Upload size={16} /> Upload CSV<input aria-label="Upload CSV" type="file" accept=".csv,text/csv" onChange={(e) => { p.upload(e.target.files?.[0]); e.target.value = '' }} /></label>
        </div>
        {p.data && <p className="setup-caption">{p.data.rows.toLocaleString()} rows · {p.data.columns} columns</p>}
        {p.data && p.data.missing > 0 && !p.demoProfile &&
          <button type="button" className="setup-missing" onClick={p.reviewMissing}>
            Review {p.data.missing.toLocaleString()} missing {p.data.missing === 1 ? 'cell' : 'cells'}
          </button>}
        {p.demoProfile ? <div className="setup-demo">
          <label className="setup-field">Pre-trained model<select aria-label="Pre-trained model" value={p.demoProfile} onChange={(event) => p.openDemo(event.target.value as DemoProfile)}>
            {Object.entries(demoProfiles).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
          </select></label>
          <p className="setup-caption">Three saved models share this synthetic dataset. Switch outcomes to see different charts.</p>
          <dl className="setup-demo-facts">
            <div><dt>Input columns</dt><dd>{p.features.length}</dd></div>
            <div><dt>Held-out rows</dt><dd>{p.validation}%</dd></div>
            <div><dt>Requested trees</dt><dd>{p.iterations}</dd></div>
          </dl>
          <details><summary>Model inputs</summary><ul>{p.features.map((name) => <li key={name}>{name.replaceAll('_', ' ')}</li>)}</ul></details>
        </div> : <>
        <label className="setup-field">Target<select value={p.target} aria-label="Target" disabled={!p.data} onChange={(e) => p.chooseTarget(e.target.value)}>
          {!p.data && <option value="">Choose a dataset first</option>}
          {p.data?.features.map(({ name }) => <option key={name}>{name}</option>)}
        </select></label>
        <label className="setup-field">Task<select value={p.task} aria-label="Task" disabled={!p.data} onChange={(e) => p.chooseTask(e.target.value as Props['task'])}><option value="classification">Classification</option><option value="regression">Regression</option></select></label>
        <div className="setup-field"><span>Input features</span>
          <div className="setup-features" aria-label="Selected features">
            {p.features.slice(0, 8).map((name) => <button key={name} type="button" disabled={p.features.length === 1} onClick={() => p.exclude(name)} aria-label={`Exclude ${name}`} title={name}>{name}<X size={12} /></button>)}
            {p.features.length > 8 && <span>+{p.features.length - 8} more</span>}
            {!p.features.length && <span>Choose a dataset first</span>}
          </div>
          {omitted.length > 0 && <select aria-label="Add an input feature" value="" onChange={(e) => p.restore(e.target.value)}><option value="" disabled>Add excluded feature</option>{omitted.map(({ name }) => <option key={name}>{name}</option>)}</select>}
          {p.features.length > 8 && <details><summary>All input features</summary><div className="setup-feature-list">{p.features.map((name) => <label key={name}><input type="checkbox" checked onChange={() => p.exclude(name)} /> {name}</label>)}</div></details>}
        </div>
        <Slider label="Validation split" value={p.validation} min={10} max={40} step={5} set={p.setValidation} suffix="%" />
        </>}
      </fieldset>
      {!p.demoProfile && <fieldset disabled={p.busy} className="setup-hyper" aria-label="Hyperparameters">
        <h2>Hyperparameters</h2>
        <Slider label="Trees" value={p.iterations} min={10} max={1000} step={10} set={p.setIterations} />
        <Slider label="Learning rate" value={p.rate} min={.01} max={.3} step={.01} set={p.setRate} />
        <Slider label="Max depth" value={p.depth} min={2} max={12} step={1} set={p.setDepth} />
        <label className="setup-field setup-seed">Random seed<input aria-label="Random seed" type="number" min={0} max={2147483647} step={1} value={p.seed} onChange={(e) => { const n = e.target.valueAsNumber; p.setSeed(Number.isInteger(n) ? Math.max(0, Math.min(2147483647, n)) : 42) }} /></label>
      </fieldset>}
    </div>
    <div className="setup-footer" data-demo={Boolean(p.demoProfile)}>
      {p.demoProfile ? <a className="button-secondary" href={`/samples/${demoCsv}`} download><Download size={17} /> Download demo CSV</a> : <>
      <button className="button-primary" disabled={!p.ready || !p.data || p.busy} onClick={p.train}><Play size={17} fill="currentColor" />{p.busy ? 'Working…' : p.fitted ? 'Retrain model' : 'Train model'}</button>
      <button className="button-secondary" disabled={p.busy} onClick={p.reset}><RotateCcw size={17} /> Reset</button>
      </>}
    </div>
  </aside>
}
