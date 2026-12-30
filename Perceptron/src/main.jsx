import React, { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Activity, ArrowDownToLine, ArrowRight, ArrowUpFromLine, ChartNoAxesCombined, ChevronDown,
  ChevronLeft, ChevronRight, CircleHelp, Clipboard, Crosshair, Database, FileUp, FlaskConical, Grid2X2, Layers3,
  ListChecks, Menu, Moon, Pause, Play, RotateCcw, ScanLine, Settings2, Share2, Sun, Table2, X } from 'lucide-react';
import { BoundaryPlot, colors, extent, fmt, pct, SeriesPlot, sliceValues, SurfacePlot } from './graphs.jsx';
import { decide, evaluate, frameAt, gap, rawScores, train, variants } from './model.js';
import { Card, Curves, DataLab, Diagnostics, Distribution, Evaluation, Field, Inspection, Parameters,
  RangeField, Sandbox, Select, splitNames, Training } from './panels.jsx';
import { configOf, decode, download, encode, loadSession, storageKey } from './session.js';
import { generate } from './data.js';
import { starter } from './demo.js';
import './styles.css';

const Experiments = lazy(() => import('./experiments.jsx').then(module => ({ default: module.Experiments })));
const Guide = lazy(() => import('./guide.jsx').then(module => ({ default: module.Guide })));
const TrainingDepth = lazy(() => import('./depth.jsx').then(module => ({ default: module.TrainingDepth })));
const NetworkDepth = lazy(() => import('./depth.jsx').then(module => ({ default: module.NetworkDepth })));
const MlpStudio = lazy(() => import('./mlp-view.jsx').then(module => ({ default: module.MlpStudio })));

const navigation = [
  ['Explore', [
    ['boundary','2D decision map',Grid2X2], ['slice','1D response',Activity], ['surface','3D explorer',Layers3],
    ['mlp','3D MLP architecture',Crosshair],
  ]],
  ['Learn', [
    ['training','Training settings',Settings2], ['curves','Learning curves',ChartNoAxesCombined],
    ['parameters','Parameter charts',ScanLine], ['inspector','Prediction inspector',Crosshair],
  ]],
  ['Experiment', [
    ['data','Dataset and splits',Database], ['distribution','Distributions',ChartNoAxesCombined], ['sandbox','Point sandbox',FlaskConical],
    ['evaluation','Confusion matrix',Table2], ['diagnostics','Class diagnostics',ListChecks], ['trials','Tuning trials',FlaskConical],
  ]],
  ['Reference', [['guide','Perceptron guide',CircleHelp]]],
];
const titleByView = Object.fromEntries(navigation.flatMap(([, items]) => items.map(([view, title]) => [view, title])));
const subtitleByView = {
  boundary: 'See where the model switches classes at the current replay step.',
  slice: 'Change one input and hold the others fixed.',
  surface: 'Explore measured inputs, signal paths, and how model scores change during training.',
  mlp: 'Train a multilayer network, then inspect its predictions, training steps and hidden layers.',
  training: 'Set the update rule, learning rate and stopping budget.',
  curves: 'Compare training and validation at the same checkpoints.',
  parameters: 'Follow the weights, rates and size of each correction.',
  inspector: 'Trace a prediction and see the numbers behind an update.',
  data: 'Generate examples, map CSV columns and prepare the training data.',
  distribution: 'See the spread of features and the balance of classes.',
  sandbox: 'Try changes in a separate copy of the data.',
  evaluation: 'Find which classes the model confuses and inspect the rows.',
  diagnostics: 'See how the operating threshold changes per-class performance.',
  trials: 'Compare repeatable experiments with a fixed validation rule.',
  guide: 'Understand the math, read each graph, and run your own experiments in the studio.',
};

function Replay({ model, step, seek, playing, play, speed, setSpeed }) {
  const epoch = step ? Math.ceil(step / model.splitRows.train.length) : 0;
  const adjacentEpoch = direction => {
    const checkpoints = model.history;
    const next = direction > 0 ? checkpoints.find(c => c.step > step)
      : checkpoints.findLast(c => c.step < step);
    if (next) seek(next.step);
  };
  return <section className="replay" aria-label="Training replay">
    <div className="replay-controls">
      <button className="icon-button" title="Reset to initial weights" aria-label="Reset to step 0" onClick={() => seek(0)}><RotateCcw size={17}/></button>
      <button className="icon-button" title="Previous sample" aria-label="Previous sample" disabled={!step} onClick={() => seek(step - 1)}><ChevronLeft size={19}/></button>
      <button className="primary play" onClick={play}>{playing ? <Pause size={17}/> : <Play size={17}/>} {playing ? 'Pause' : 'Play'}</button>
      <button className="icon-button" title="Next sample" aria-label="Next sample" disabled={step === model.last.step} onClick={() => seek(step + 1)}><ChevronRight size={19}/></button>
      <label className="speed"><span className="sr-only">Replay speed</span><Select value={speed} set={value => setSpeed(+value)} options={[.25,.5,1,2,4].map(rate => [rate, rate + '×'])}/></label>
    </div>
    <div className="replay-track">
      <label><span>Step <strong>{step}</strong> / {model.last.step}</span><span>Epoch <strong>{epoch}</strong> / {model.last.epoch}</span>
        <input type="range" aria-label="Replay step" min="0" max={model.last.step} value={step} onChange={e => seek(+e.target.value)}/></label>
    </div>
    <div className="replay-jump">
      <button disabled={!step} onClick={() => adjacentEpoch(-1)}>Previous epoch</button>
      <button disabled={step === model.last.step} onClick={() => adjacentEpoch(1)}>Next epoch</button>
      <button disabled={!model.best} onClick={() => seek(model.best.step)}>Best checkpoint</button>
    </div>
  </section>;
}

function Probe({ dataset, values, setValues, focus }) {
  return <div className="probe-grid">
    {dataset.features.map((name, i) => <Field label={name} key={i}>
      <input type="number" step="any" min="-1000000000" max="1000000000" value={Number(values[i].toFixed(6))}
        className={focus.includes(i) ? 'probe-varied' : ''}
        onChange={e => {
          const next = +e.target.value;
          if (Number.isFinite(next) && Math.abs(next) <= 1e9) setValues(values.map((v, index) => index === i ? next : v));
        }}/>
    </Field>)}
  </div>;
}

function ChartWorkspace({ children, inspector }) {
  return <div className="chart-workspace">
    <div className="chart-stage">{children}</div>
    {inspector && <aside className="chart-inspector" aria-label="View controls and prediction">{inspector}</aside>}
  </div>;
}

function PerceptronMark() {
  return <svg width="25" height="25" viewBox="0 0 32 32" fill="none" aria-hidden="true">
    <path d="M7 7.5 14 15M7 16h6m-6 8.5 7-7M19 16h6" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"/>
    <path d="m16 11 5 5-5 5-5-5 5-5Z" fill="var(--accent-soft)" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round"/>
    {[7.5,16,24.5].map(y => <circle key={y} cx="5.5" cy={y} r="1.8" fill="currentColor"/>)}
    <circle cx="26.5" cy="16" r="2.3" fill="currentColor"/>
  </svg>;
}

function Share({ lab, step, save, close }) {
  const [copied, setCopied] = useState(false);
  const [failed, setFailed] = useState(false);
  const value = location.origin + location.pathname + '#lab=' + encodeURIComponent(encode({ ...lab, step, history: [], pins: [] }));
  const large = value.length > 28000;
  const dlg = useRef(null);
  useEffect(() => {
    const previous = document.activeElement;
    dlg.current.showModal();
    return () => { if (dlg.current?.open) dlg.current.close(); previous?.focus(); };
  }, []);
  return <dialog ref={dlg} className="share-dialog" onCancel={e => { e.preventDefault(); close(); }}>
    <header className="card-head"><div><h2>Share this replay</h2><p>This link contains the dataset, settings, probe and replay step. Share it only with people who can see the data.</p></div>
      <button className="icon-button" onClick={close} aria-label="Close share dialog"><X size={19}/></button></header>
    <p className="help">{location.hostname === 'localhost' || location.hostname === '127.0.0.1'
      ? 'This address opens on this device. Use an experiment file to move the run to another device.' : 'Anyone with the full link and access to this site can open the same replay.'}</p>
    {large ? <p className="help">This dataset makes the URL too long for a reliable share link. Download an experiment file to carry the full run.</p>
      : <Field label="Replay URL"><textarea readOnly rows="3" value={value} onFocus={e => e.target.select()}/></Field>}
    <div className="actions">
      {!large && <button className="primary" onClick={async () => {
        try { await navigator.clipboard.writeText(value); setCopied(true); }
        catch { setFailed(true); }
      }}><Clipboard size={16}/>{copied ? 'Copied' : 'Copy link'}</button>}
      <button onClick={save}><ArrowDownToLine size={16}/> Download experiment</button>
    </div>
    {failed && <p className="error">Select and copy the URL from the field.</p>}
  </dialog>;
}

function App() {
  const [lab, setLab] = useState(loadSession);
  const [mlpOpened, setMlpOpened] = useState(false);
  useEffect(() => { if (lab.view === 'mlp') setMlpOpened(true); }, [lab.view]);
  const [playing, setPlaying] = useState(false), [speed, setSpeed] = useState(1);
  const [menu, setMenu] = useState(false), [files, setFiles] = useState(false), [share, setShare] = useState(false);
  const [message, setMessage] = useState(''), [error, setError] = useState('');
  const [incomingCsv, setIncomingCsv] = useState(null);
  const [rowsOn, setRowsOn] = useState('all'), [filter, setFilter] = useState('all');
  const [mapMode, setMapMode] = useState('decision');
  const [sliceAxis, setSliceAxis] = useState(null);
  const [cloudSlice, setCloudSlice] = useState(false), [slicePosition, setSlicePosition] = useState(50);
  const [sliceWidth, setSliceWidth] = useState(35), [pathFeature, setPathFeature] = useState(0);
  const [dark, setDark] = useState(false);
  const main = useRef(null);
  const sandbox = useRef(null);
  const { dataset, cfg, view, history, positive, selected, threshold, depth } = lab;
  const model = useMemo(() => train(dataset, cfg), [dataset, cfg]);
  const step = Math.min(lab.step, model.last.step);
  const frame = useMemo(() => {
    const current = frameAt(model, step);
    if (dataset === starter.dataset && step === starter.checkpoint.step &&
        Object.keys(starter.config).every(key => cfg[key] === starter.config[key])) {
      return { ...current, weights: starter.checkpoint.weights };
    }
    return current;
  }, [model, step, dataset, cfg]);
  const visibleRows = useMemo(() => [...model.splitRows.train, ...model.splitRows.validation], [model]);
  const row = visibleRows.find(item => item.id === selected);
  const reference = useMemo(() => row ? row.values.map((v,i) => v ?? model.prep[i].fill) : model.prep.map(p => p.fill), [row,model]);
  const base = lab.probe ?? reference;
  const score = rawScores(frame.weights, base, model.prep);
  const prediction = decide(score, positive, threshold);
  const rawGap = gap(score, positive);
  const axis = sliceAxis === null || sliceAxis >= dataset.features.length ? lab.axes[0] : sliceAxis;
  const split = model.splitRows.validation.length ? 'validation' : 'train';
  const visible = rowsOn === 'all' ? visibleRows : model.splitRows[rowsOn] ?? visibleRows;
  const activeMetrics = useMemo(() => evaluate(frame.weights, model.splitRows[split], positive, threshold), [frame, model, split, positive, threshold]);
  const checkpoint = model.best;
  const thresholdBound = useMemo(() => {
    const range = visibleRows.map(row => Math.abs(gap(rawScores(frame.weights, row.values, model.prep), positive)));
    return Math.max(1, Math.ceil(Math.max(Math.abs(rawGap), ...range) * 10) / 10, Math.abs(threshold));
  }, [visibleRows, frame.weights, model, positive, rawGap, threshold]);
  const domains = useMemo(() => lab.axes.filter(i => i < dataset.features.length).map(i =>
    extent([...visibleRows.map(row => row.values[i]), base[i]])),
  [lab.axes, visibleRows, dataset.features.length, base]);

  const test = useMemo(() => {
    if (!lab.test) return null;
    const old = lab.test.cfg;
    const frozenModel = JSON.stringify(old) === JSON.stringify(cfg) ? model : train(dataset, old);
    const frozen = frameAt(frozenModel, lab.test.step);
    return { ...lab.test, metrics: evaluate(frozen.weights, frozenModel.splitRows.test, lab.test.positive, lab.test.threshold) };
  }, [lab.test, dataset, cfg, model]);

  useEffect(() => {
    const timeout = setTimeout(() => {
      try { sessionStorage.setItem(storageKey, encode(lab)); } catch { /* Large runs can still be saved as files. */ }
    }, 260);
    return () => clearTimeout(timeout);
  }, [lab]);

  useEffect(() => {
    if (!location.hash) return;
    window.history.replaceState(null, '', location.pathname + location.search);
  }, []);

  useEffect(() => {
    if (!playing) return;
    if (step >= model.last.step) { setPlaying(false); return; }
    const id = setTimeout(() => setLab(state => ({ ...state, step: Math.min(state.step + 1, model.last.step) })), 360 / speed);
    return () => clearTimeout(id);
  }, [playing, step, model.last.step, speed]);

  useEffect(() => {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  }, [dark]);

  const navigate = target => {
    if (target === 'mlp') setPlaying(false);
    setLab(state => ({ ...state, view: target }));
    setMenu(false);
    main.current?.scrollTo({ top: 0 });
  };
  const seek = next => { setPlaying(false); setLab(state => ({ ...state, step: Math.min(model.last.step, Math.max(0, next)) })); };
  const setCfg = partial => {
    setPlaying(false);
    const changesData = ['split','splitSeed','validation','test','scaling','impute'].some(key => key in partial);
    setLab(state => ({ ...state, cfg: configOf({ ...state.cfg, ...partial }), step: changesData ? 0 : state.step }));
  };
  const setDataset = (next, nextCfg = cfg, nextStep = 0, nextView = view) => {
    setPlaying(false); setRowsOn('all'); setCloudSlice(false); setFilter('all'); setSliceAxis(null); setPathFeature(0);
    sandbox.current = null;
    setLab(state => ({ ...state, dataset: next, cfg: configOf(nextCfg), step: nextStep, threshold: 0,
      positive: 1, axes: Array.from({ length: Math.min(3, next.features.length) }, (_, i) => i),
      probe: null, selected: '', history: [], pins: [], test: null, view: nextView, depth: 'score' }));
    setMessage(next.name + ' loaded.'); setError('');
    if (nextView !== view) main.current?.scrollTo({ top: 0 });
  };
  const select = id => setLab(state => ({ ...state, selected: id, probe: null }));
  const updateProbe = probe => setLab(state => ({ ...state, probe, selected: '' }));
  const setThreshold = value => setLab(state => ({ ...state, threshold: value }));
  const setPositive = value => setLab(state => state.positive === +value ? state : { ...state, positive: +value, threshold: 0 });
  const setDepth = value => setLab(state => ({ ...state, depth: value }));
  const setAxis = (index, value) => setLab(state => {
    const axes = [...state.axes], previous = axes[index], place = axes.indexOf(value);
    axes[index] = value;
    if (place >= 0 && place !== index) axes[place] = previous;
    return { ...state, axes };
  });
  const fields = dataset.features.map((name, i) => [i,name]);
  const classFields = dataset.classes.map((name, i) => [i,name]);
  const restore = async file => {
    if (!file) return;
    try {
      if (file.size > 6_000_000) throw Error('This experiment file is too large.');
      const saved = decode(await file.text());
      setPlaying(false); setFiles(false); setCloudSlice(false); setRowsOn('all'); setFilter('all'); setSliceAxis(null); setPathFeature(0);
      sandbox.current = null;
      setLab(saved); setError(''); setMessage('Experiment restored.');
      main.current?.scrollTo({ top: 0 });
    } catch (e) { setError(e instanceof SyntaxError ? 'This file is not valid experiment JSON.' : e.message); }
  };
  const save = () => download(encode({
    ...lab, step, fitted: {
      preprocessing: model.prep,
      splitIds: Object.fromEntries(Object.entries(model.splitRows).map(([name, rows]) => [name, rows.map(row => row.id)])),
      checkpoints: model.history.map(({ epoch, step, weights, rate }) => ({ epoch, step, weights, rate })),
    },
  }), 'perceptron-experiment.json', 'application/json');

  function exportReport() {
    const report = [
      'Perceptron Studio', dataset.name, 'Features: ' + dataset.features.join(', '), 'Classes: ' + dataset.classes.join(', '),
      'Split sizes: ' + Object.entries(model.splitRows).map(([key, rows]) => key + ' ' + rows.length).join(', '),
      'Step ' + step + ' · epoch ' + frame.epoch, 'Training outcome: ' + model.reason,
      splitNames[split] + ' accuracy: ' + pct(activeMetrics.accuracy), 'Macro F1: ' + pct(activeMetrics.f1),
      'Decision threshold: ' + fmt(threshold), 'Focus class: ' + dataset.classes[positive],
      'Best validation epoch: ' + (checkpoint?.epoch ?? 'Unavailable'), '',
      'Configuration', JSON.stringify(cfg, null, 2), '',
      'Active weights, bias last', ...frame.weights.map((row, i) => dataset.classes[i] + ': ' + row.map(fmt).join(', ')),
      '', 'Epoch,training accuracy,validation accuracy,online mistakes',
      ...model.history.map(row => [row.epoch,pct(row.train.accuracy),pct(row.validation.accuracy),row.mistakes].join(',')),
    ].join('\n');
    download(report,'perceptron-report.txt');
  }

  const replayToggle = () => {
    if (playing) { setPlaying(false); return; }
    if (step === model.last.step) setLab(state => ({ ...state, step: 0 }));
    setPlaying(true);
  };
  const selectors = count => Array.from({ length: count }, (_, i) =>
    <Field key={i} label={['X axis','Y axis','Height axis'][i]}>
      <Select value={lab.axes[i]} set={value => setAxis(i, +value)} options={fields}/>
    </Field>);
  const probeCard = focus => <Card className="probe-card" title="Prediction probe">
    <div className="probe-result">
      <span className="class-dot" style={{background:colors[prediction]}}/>
      <div><small>Predicted class</small><strong>{dataset.classes[prediction]}</strong></div>
    </div>
    {row && <p className="help">Row {row.id} · actual {dataset.classes[row.label]}</p>}
    <dl className="probe-metrics"><div><dt>Score gap</dt><dd>{fmt(rawGap)}</dd></div>
      <div><dt>Threshold</dt><dd>{fmt(threshold)}</dd></div></dl>
    <details className="probe-editor"><summary>Edit probe coordinates</summary>
      <Probe dataset={dataset} values={base} setValues={updateProbe} focus={focus}/>
    </details>
    <button className="inspect-link" onClick={() => navigate('inspector')}>Inspect calculation <ArrowRight size={15}/></button>
  </Card>;

  const fixed = axes => dataset.features.flatMap((name,i) => axes.includes(i) ? [] : [name + ' = ' + fmt(base[i])]);
  const focusSettings = <>
    <Field label="Focus class"><Select value={positive} set={setPositive} options={classFields}/></Field>
    <RangeField label="Decision threshold" value={threshold} min={-thresholdBound} max={thresholdBound}
      step="any" set={setThreshold}/>
    <button disabled={threshold === 0} onClick={() => setThreshold(0)}>Reset threshold</button>
  </>;
  const samplePicker = <Field label="Selected row"><Select value={selected} set={select}
    options={[[ '', 'No row selected' ], ...visibleRows.map(row => [row.id, row.id + ' · ' + dataset.classes[row.label]])]}/></Field>;
  const viewSettings = (children, decision = true) => <Card title="View controls" className="view-settings">
    <div className="rail-controls">{decision && focusSettings}{children}</div>
  </Card>;
  const axisName = dataset.features[axis];
  const sliceDomain = extent([...visibleRows.map(row => row.values[axis]),base[axis]]);
  const selectedPath = Math.min(pathFeature, dataset.features.length);
  const chartViews = ['boundary','slice','surface'].includes(view);

  function page() {
    switch (view) {
      case 'boundary':
        return <ChartWorkspace inspector={<>
          {mapMode === 'decision' && probeCard(lab.axes.slice(0,2))}
          {viewSettings(<>
            <div className="axis-fields">{selectors(2)}</div>
            <Field label="Visible rows"><Select value={rowsOn} set={setRowsOn}
              options={[[ 'all','Training and validation'],['train','Training only'],['validation','Validation only']]}/></Field>
            {samplePicker}
          </>, mapMode === 'decision')}
          <Card title="Quick tuning" className="view-settings"><div className="rail-controls">
            <RangeField label="Learning rate" value={cfg.rate} min={.001} max={2} step={.001} set={rate=>setCfg({rate})}/>
            <RangeField label="Epoch limit" value={cfg.epochs} min={1} max={100} set={epochs=>setCfg({epochs})}/>
            <button className="inspect-link" onClick={() => navigate('training')}>All training settings <ArrowRight size={15}/></button>
          </div></Card>
        </>}>
          <Card className="chart-card" title={mapMode === 'decision' ? 'Decision regions' : 'Input scatter'} actions={
            <div className="segmented"><button aria-pressed={mapMode === 'decision'} onClick={() => setMapMode('decision')}>Decision map</button>
              <button aria-pressed={mapMode === 'scatter'} onClick={() => setMapMode('scatter')}>Input scatter</button></div>}>
            <p className="chart-status"><span/>{step === 0 ? 'Initial weights · play or step to see the first correction'
              : 'Training row ' + frame.event?.row.id + (frame.event?.missed ? ' · mistake corrected' : ' · no update')}</p>
            <BoundaryPlot frame={frame} model={model} axes={lab.axes.slice(0,2)} domains={domains} base={base}
              rows={visible} selected={selected || frame.event?.row.id} probe={base} select={select}
              setProbe={p => updateProbe(sliceValues(base, lab.axes.slice(0,2), p))} positive={positive} threshold={threshold}
              featureNames={dataset.features} classes={dataset.classes} showRegions={mapMode === 'decision'}/>
            <p className="plot-hint">{mapMode === 'decision' ? 'Select a point to inspect it, or click the background to move the probe.' : 'Point shapes identify their true classes.'}</p>
            {fixed(lab.axes.slice(0,2)).length > 0 && <p className="help">Fixed on this slice: {fixed(lab.axes.slice(0,2)).join(', ')}. Error rings use all measured features.</p>}
          </Card>
        </ChartWorkspace>;
      case 'slice': {
        const domain = sliceDomain;
        const line = Array.from({ length: 81 }, (_, i) => {
          const x = domain[0] + i * (domain[1]-domain[0])/80;
          const v = sliceValues(base, [axis], [x]);
          return [x, gap(rawScores(frame.weights,v,model.prep),positive)];
        });
        return <ChartWorkspace inspector={<>{probeCard([axis])}{viewSettings(<>
          <Field label="Vary feature"><Select value={axis} set={value => setSliceAxis(+value)} options={fields}/></Field>{samplePicker}
        </>)}</>}>
          <Card className="chart-card" title="One-feature response" note={fixed([axis]).length ? 'Held fixed: ' + fixed([axis]).join(', ') : undefined}>
            <SeriesPlot xLabel={axisName} yLabel="Raw score gap" domainX={domain} markerX={base[axis]}
              markerPoints={[{ x:base[axis], y:rawGap, label:'Current probe' }]}
              onPick={value => updateProbe(sliceValues(base,[axis],[value]))}
              series={[{ label:dataset.classes[positive] + ' vs strongest alternative', color:colors[positive], data:line },
                { label:'Decision threshold', color:'var(--threshold-color)', dash:true, data:[[domain[0],threshold],[domain[1],threshold]] }]}/>
            <p className="plot-hint">A gap above the threshold favors the focus class. Click along the curve to move the probe.</p>
          </Card>
        </ChartWorkspace>;
      }
      case 'surface': {
        const showCloud = depth === 'cloud', hasCloud = dataset.features.length > 2;
        const showHistory = depth === 'history', showNetwork = depth === 'network';
        const [minimum, maximum] = domains[2] ?? [0,1], span = maximum - minimum;
        const center = minimum + span * slicePosition / 100, half = span * sliceWidth / 200;
        const sliceBand = showCloud && cloudSlice ? [Math.max(minimum,center-half), Math.min(maximum,center+half)] : null;
        const depthViews = [['score','Score surface'],['cloud','Input cloud'],['network','Signal paths'],['history','Training surface']];
        const depthTitle = { score:'Raw score surface', cloud:'Three measured features', network:'Perceptron signal paths', history:'Score across training' };
        const rewindField = <Field label="Epoch checkpoint"><Select value={model.history.findLast(c=>c.step<=step).epoch}
          set={value => seek(model.history[+value].step)} options={model.history.map(c=>[c.epoch,'Epoch '+c.epoch])}/></Field>;
        const controls = showNetwork ? <Field label="Trace input"><Select value={selectedPath} set={v=>setPathFeature(+v)}
          options={[...fields,[dataset.features.length,'Bias']]}/></Field>
          : showHistory ? <><Field label="Vary feature"><Select value={axis} set={v=>setSliceAxis(+v)} options={fields}/></Field>{rewindField}</>
          : (!showCloud || hasCloud) && <>
            <div className="axis-fields">{selectors(showCloud ? 3 : 2)}</div>
            <Field label="Filter points"><Select value={filter} set={setFilter} options={[['all','All points'],['errors','Errors only'], ...classFields]}/></Field>
            {showCloud && <>
              <label className="check"><input type="checkbox" checked={cloudSlice} onChange={e=>setCloudSlice(e.target.checked)}/> Slice by height</label>
              {cloudSlice && <>
                <RangeField label="Slice center" value={slicePosition} min={0} max={100} set={setSlicePosition} display={()=>fmt(center)}/>
                <RangeField label="Slice width" value={sliceWidth} min={5} max={100} set={setSliceWidth} display={v=>v+'%'}/>
                <p className="help">{dataset.features[lab.axes[2]]}: {fmt(sliceBand[0])} to {fmt(sliceBand[1])}</p>
              </>}
            </>}
          </>;
        return <ChartWorkspace inspector={<>
          {probeCard(showHistory ? [axis] : lab.axes.slice(0,showCloud ? 3 : 2))}
          {viewSettings(<>{controls}{samplePicker}</>)}
        </>}>
          <Card className="chart-card" title={depthTitle[depth]} actions={<div className="segmented depth-tabs" role="group" aria-label="3D visualization">
            {depthViews.map(([key,name])=><button key={key} aria-pressed={depth===key} onClick={()=>setDepth(key)}>{name}</button>)}
          </div>}>
            {showCloud && !hasCloud ? <div className="cloud-placeholder">
              <Layers3 size={35}/><h3>Choose a dataset with three features</h3>
              <p>A cloud uses three numeric measurements from the same row.</p>
              <button className="primary" onClick={()=>{setDataset(generate('spatial'),cfg,0,'surface');setDepth('cloud');}}>Load three-feature demo</button>
            </div> : showNetwork ? <>
              <NetworkDepth dataset={dataset} model={model} frame={frame} values={base} positive={positive} prediction={prediction}
                feature={selectedPath} setFeature={setPathFeature} setPositive={setPositive}/>
              <p className="help">Select a node or edge to trace its contribution from the prepared input to a class score.</p>
            </> : showHistory ? <>
              <TrainingDepth dataset={dataset} model={model} frame={frame} axis={axis} domain={sliceDomain} base={base}
                positive={positive} threshold={threshold} seek={seek}/>
              <p className="help">One input varies over training. Fixed inputs: {fixed([axis]).join(', ')}.</p>
            </> : <>
              <SurfacePlot key={depth} frame={frame} model={model} axes={lab.axes} domains={domains} base={base} positive={positive} threshold={threshold}
                rows={visibleRows} probe={base} selected={selected} select={select} features={dataset.features} classes={dataset.classes}
                cloud={showCloud} filter={filter} sliceBand={sliceBand}/>
              <p className="help">{showCloud ? 'Shape shows the true class. Fill shows the predicted class. Use the height slice to reveal points through the cloud.'
                : 'Height shows the gap between the focus class and its strongest competitor. The gold plane marks the threshold.'}</p>
              {!showCloud && fixed(lab.axes.slice(0,2)).length > 0 && <p className="help">Fixed on this slice: {fixed(lab.axes.slice(0,2)).join(', ')}.</p>}
            </>}
          </Card>
        </ChartWorkspace>;
      }
      case 'training': return <Training cfg={cfg} set={setCfg} model={model}/>;
      case 'curves': return <Curves key={cfg.objective} model={model} step={step} seek={seek}/>;
      case 'parameters': return <Parameters model={model} dataset={dataset} frame={frame} selectedClass={positive} threshold={threshold} seek={seek}/>;
      case 'inspector': return <Inspection model={model} dataset={dataset} frame={frame} row={row} base={base} selectedClass={positive} threshold={threshold}/>;
      case 'data': return <DataLab dataset={dataset} cfg={cfg} model={model} setCfg={setCfg} setDataset={setDataset} select={select}
        selected={selected} navigate={navigate} incomingCsv={incomingCsv} clearIncoming={()=>setIncomingCsv(null)}
        trainCsv={data=>{
          const trained = train(data,cfg);
          setDataset(data,cfg,trained.best?.step ?? trained.last.step,'boundary');
        }}/>;
      case 'distribution': return <Distribution dataset={dataset} model={model}/>;
      case 'sandbox': return <Sandbox key={dataset.name + ':' + dataset.rows.length} dataset={dataset} cfg={cfg} axes={lab.axes} cache={sandbox}/>;
      case 'evaluation': return <Evaluation model={model} dataset={dataset} frame={frame} selectedClass={positive} threshold={threshold}
        select={select} navigate={navigate} test={test} reveal={() => setLab(state => ({ ...state, test: { step, threshold, positive, cfg } }))}/>;
      case 'diagnostics': return <Diagnostics model={model} dataset={dataset} frame={frame} threshold={threshold} setThreshold={setThreshold} selectedClass={positive}/>;
      case 'trials': return <Experiments key={dataset.name + ':' + dataset.rows.length} dataset={dataset} cfg={cfg} model={model} history={history}
        append={item => setLab(state => ({ ...state, history: [...state.history.slice(-149), item] }))}
        pins={lab.pins} pin={id => setLab(state => ({ ...state, pins: state.pins.includes(id) ? state.pins.filter(x => x !== id) : [...state.pins.slice(-1), id] }))}
        apply={row => {
          setPlaying(false);
          const next = train(dataset,row.cfg);
          setLab(state => ({ ...state, cfg: row.cfg, step: next.best?.step ?? next.last.step, view:'curves' }));
          main.current?.scrollTo({ top: 0 });
        }}/>;
      default: return <Guide navigate={navigate} openDepth={value => { setDepth(value); navigate('surface'); }}
        openDataset={kind => setDataset(generate(kind, 100, .04, 17), cfg, 0, 'boundary')}/>;
    }
  }

  const showQuick = ['diagnostics','evaluation','parameters','inspector'].includes(view);
  const showReplay = !['data','distribution','sandbox','guide','mlp'].includes(view);
  return <div className="app">
    <a className="skip" href="#main-content">Skip to workspace</a>
    {menu && <button className="scrim" aria-label="Close navigation" onClick={() => setMenu(false)}/>}
    <aside className={'sidebar' + (menu ? ' open' : '')}>
      <button className="brand" onClick={() => navigate('boundary')}><span className="brand-icon"><PerceptronMark/></span>
        <span><strong>Perceptron</strong><small>Learning studio</small></span></button>
      <nav aria-label="Studio pages">{navigation.map(([group, records]) => <div className="nav-group" key={group}>
        <p>{group}</p>
        {records.map(([key,label,Icon]) => <button key={key} aria-current={view === key ? 'page' : undefined}
          onClick={() => navigate(key)}><Icon size={17}/>{label}</button>)}
      </div>)}</nav>
      <button className="theme-toggle" onClick={() => setDark(value => !value)}>{dark ? <Sun size={16}/> : <Moon size={16}/>} {dark ? 'Light mode' : 'Dark mode'}</button>
    </aside>
    <main id="main-content" ref={main}>
      <div className="workspace">
        <header className="workspace-top">
          <button className="icon-button mobile-menu" onClick={() => setMenu(value => !value)} aria-label="Open navigation"><Menu size={21}/></button>
          {view !== 'mlp' && <button className="dataset-link" onClick={() => navigate('data')}><Database size={16}/><span>{dataset.name}</span><ChevronDown size={15}/></button>}
          <div className="actions top-actions">
            <button onClick={()=>setDataset(starter.dataset,starter.config,starter.checkpoint.step,'boundary')}>Load starter demo</button>
            <label className="button primary file-button toolbar-upload"><FileUp size={16}/> Upload CSV
              <input type="file" aria-label="Upload CSV" accept=".csv,text/csv" onChange={e=>{
                const file=e.target.files[0];
                if (file) { navigate('data'); setIncomingCsv(file); }
                e.target.value='';
              }}/></label>
            {view !== 'mlp' && <><button onClick={() => { setFiles(value => !value); setError(''); }} aria-expanded={files}>Experiment files</button>
            <button onClick={() => setShare(true)}><Share2 size={16}/> Share replay</button></>}
          </div>
        </header>
        {files && view !== 'mlp' && <Card title="Experiment files" note="A JSON experiment restores the dataset, settings, replay, selected point and trial history."
          actions={<button className="icon-button" aria-label="Close experiment files" onClick={() => setFiles(false)}><X size={18}/></button>}>
          <div className="actions">
            <button className="primary" onClick={save}><ArrowDownToLine size={16}/> Save experiment</button>
            <label className="button file-button"><ArrowUpFromLine size={16}/> Restore experiment
              <input type="file" aria-label="Restore experiment" accept=".json,application/json"
                onChange={e => { restore(e.target.files[0]); e.target.value = ''; }}/></label>
            <button onClick={exportReport}><ArrowDownToLine size={16}/> Export report</button>
          </div>
        </Card>}
        {!!error && <p role="alert" className="error banner">{error}</p>}
        {!!message && <p role="status" className="notice">{message}<button className="icon-button" aria-label="Dismiss status" onClick={() => setMessage('')}><X size={15}/></button></p>}
        <header className="page-title"><div>
          <h1>{titleByView[view]}</h1><p>{subtitleByView[view]}{dataset.teachingDemo && view === 'data' && ' The starter has 150 synthetic seed records for learning.'}</p>
        </div>{showReplay && <div className="score-summary">
          <span>{splitNames[split]} accuracy · {activeMetrics.n} rows</span><strong>{pct(activeMetrics.accuracy)}</strong>
          <button className="link-button" onClick={() => navigate('training')}>{variants[cfg.variant]} · η {fmt(cfg.rate)}</button>
        </div>}</header>
        {showReplay && <Replay model={model} step={step} seek={seek} playing={playing} play={replayToggle} speed={speed} setSpeed={setSpeed}/>}
        {chartViews && <div className="view-switcher" role="group" aria-label="Visualization views">
          {[[ 'boundary','2D map',Grid2X2 ],['slice','1D response',Activity],['surface','3D explorer',Layers3]].map(([key,label,Icon])=>
            <button key={key} aria-pressed={view===key} onClick={()=>navigate(key)}><Icon size={16}/>{label}</button>)}
        </div>}
        {showQuick && <div className="quick-controls inline-controls">{focusSettings}</div>}
        <div className="page-content"><Suspense fallback={<Card><p className="help" role="status">Loading workspace…</p></Card>}>
          {view !== 'mlp' && page()}
        </Suspense>
          {(view === 'mlp' || mlpOpened) && <div hidden={view !== 'mlp'}>
            <Suspense fallback={<Card><p className="help" role="status">Loading MLP…</p></Card>}>
              <MlpStudio dataset={dataset} cfg={cfg} active={view === 'mlp'}/>
            </Suspense>
          </div>}
        </div>
      </div>
    </main>
    {share && <Share step={step} lab={lab} save={save} close={() => setShare(false)}/>}
  </div>;
}

createRoot(document.getElementById('root')).render(<App/>);
