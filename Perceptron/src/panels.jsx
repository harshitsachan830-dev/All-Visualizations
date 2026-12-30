import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Download, FileUp, Plus, RotateCcw, Undo2 } from 'lucide-react';
import { cleanCsv, generate, importCsv, parseCsv, shapes, transform } from './data.js';
import { decide, evaluate, gap, objectives, ranking, rawScores, rateAt, train, variants } from './model.js';
import { BoundaryPlot, ClassLegend, colors, extent, fmt, pct, SeriesPlot } from './graphs.jsx';
import { download } from './session.js';

export function Field({ label, children, hint }) {
  return <label className="field"><span>{label}</span>{children}{hint && <small>{hint}</small>}</label>;
}

export function RangeField({ label, value, min, max, step = 1, set, display = fmt }) {
  return <label className="field range-field"><span>{label} <output>{display(value)}</output></span>
    <input aria-label={label} type="range" min={min} max={max} step={step} value={value} onChange={e => set(+e.target.value)}/>
  </label>;
}

export function Select({ value, set, options }) {
  return <select value={value} onChange={e => set(e.target.value)}>
    {options.map(option => { const [value, label] = Array.isArray(option) ? option : [option, option]; return <option key={value} value={value}>{label}</option>; })}
  </select>;
}

export function Card({ title, note, actions, children, className = '' }) {
  return <section className={'card ' + className}>
    {(title || note || actions) && <header className="card-head">
      <div>{title && <h2>{title}</h2>}{note && <p>{note}</p>}</div>{actions && <div className="actions">{actions}</div>}
    </header>}
    {children}
  </section>;
}

export const Empty = ({ children }) => <p className="empty">{children}</p>;
export const splitNames = { train: 'Training', validation: 'Validation', test: 'Test' };
export const signal = selected => selected === 'loss' ? fmt : pct;

export function Training({ cfg, set, model }) {
  const change = key => value => set({ [key]: value });
  const seed = key => <input type="number" min="0" max="999999" value={cfg[key]} onChange={e => change(key)(+e.target.value)}/>;
  return <>
    <Card title="Model and training order">
      <div className="form-grid">
        <Field label="Perceptron variant"><Select options={Object.entries(variants)} value={cfg.variant} set={change('variant')}/></Field>
        <Field label="Initial weights"><Select options={[['zero','Zero'],['seeded','Seeded random']]} value={cfg.initialization} set={change('initialization')}/></Field>
        <Field label="Training seed">{seed('seed')}</Field>
        <Field label="Sample order"><Select options={[[true,'Shuffle each epoch'],[false,'Fixed order']]} value={String(cfg.shuffle)} set={v => change('shuffle')(v === 'true')}/></Field>
        <RangeField label="Learning rate" min={.001} max={2} step={.001} value={cfg.rate} set={change('rate')}/>
        <RangeField label="Epoch limit" min={1} max={100} value={cfg.epochs} set={change('epochs')}/>
      </div>
      <p className="help">{{
        classic: 'Classic uses the current weights after every mistake.',
        averaged: 'Averaged trains the classic weights and predicts with their running average.',
        pocket: 'Pocket trains the classic weights and keeps the epoch weights with the best training accuracy.',
      }[cfg.variant]}</p>
    </Card>
    <Card title="Rate schedule and early stopping" note="One update uses one example. Validation selects a checkpoint and can stop training early.">
      <div className="form-grid">
        <Field label="Rate schedule"><Select options={[['constant','Constant'],['inverse','Inverse decay'],['cosine','Cosine decay']]} value={cfg.schedule} set={change('schedule')}/></Field>
        {cfg.schedule === 'inverse' && <RangeField label="Decay" value={cfg.decay} min={.01} max={2} step={.01} set={change('decay')}/>}
        <Field label="Validation objective"><Select options={Object.entries(objectives)} value={cfg.objective}
          set={v => set({ objective: v, direction: v === 'loss' ? 'min' : 'max' })}/></Field>
        <Field label="Direction"><Select options={[['max','Higher is better'],['min','Lower is better']]} value={cfg.direction} set={change('direction')}/></Field>
        <RangeField label="Patience (epochs)" min={0} max={30} value={cfg.patience} set={change('patience')} display={v => v || 'Off'}/>
        <RangeField label="Minimum improvement" min={0} max={.5} step={.001} value={cfg.minDelta} set={change('minDelta')}/>
      </div>
      <p className="help">{model.reason}. {model.splitRows.validation.length ? 'The first epoch that reaches the best validation score wins ties.' : 'Enable a split with validation rows to compare or stop on validation.'}</p>
    </Card>
  </>;
}

export function DataLab({ dataset, cfg, setCfg, model, setDataset, select, selected, navigate, incomingCsv, clearIncoming, trainCsv }) {
  const [gen, setGen] = useState({ kind: 'separable', count: 72, noise: .12, seed: 7, ...(dataset.source ?? {}) });
  const [draft, setDraft] = useState(null);
  const [error, setError] = useState('');
  const [split, setSplit] = useState('train');
  const [showScaled, setShowScaled] = useState(false);
  const [rowPage, setRowPage] = useState(0);
  const importSection = useRef(null);
  const change = key => value => setGen(v => ({ ...v, [key]: value }));
  const prepareFile = async file => {
    if (!file) return;
    setError('');
    try {
      if (file.size > 3_000_000) throw Error('Choose a CSV smaller than 3 MB.');
      const csv = parseCsv(await file.text());
      const features = csv.numericColumns.filter(name => name !== csv.target && name !== csv.id).slice(0, 2);
      setDraft({ csv, name: file.name, target: csv.target, id: csv.id, features, task: 'auto' });
    } catch (e) { setDraft(null); setError(e.message); }
  };
  useEffect(() => {
    if (!incomingCsv) return;
    prepareFile(incomingCsv);
    clearIncoming();
    importSection.current?.scrollIntoView({ block: 'start' });
  }, [incomingCsv]);
  const importDraft = e => {
    e.preventDefault();
    try {
      const { csv, name, target, features, id, task } = draft;
      trainCsv(importCsv(csv, name, target, features, id, task));
      setDraft(null); setError(''); setRowPage(0); setSplit('train');
    } catch (e) { setError(e.message); }
  };
  const rows = model.splitRows[split], visible = rows.slice(rowPage * 20, rowPage * 20 + 20);
  return <>
    <div className="two-panel">
      <Card title="Dataset generator" note="Same pattern, noise and seed produce exactly the same rows.">
        <div className="form-grid">
          <Field label="Pattern"><Select options={Object.entries(shapes)} value={gen.kind} set={change('kind')}/></Field>
          <Field label="Data seed"><input type="number" min="0" max="999999" value={gen.seed} onChange={e => change('seed')(+e.target.value)}/></Field>
          <RangeField label="Samples" value={gen.count} min={24} max={450} set={change('count')}/>
          <RangeField label="Noise" value={gen.noise} min={0} max={.8} step={.01} set={change('noise')}/>
        </div>
        <button className="primary" onClick={() => { setDataset(generate(gen.kind, gen.count, gen.noise, Math.max(0, Math.min(999999, Math.trunc(gen.seed))))); setRowPage(0); setSplit('train'); }}>Generate dataset</button>
      </Card>
      <Card title="Train, validate, test" note="A stratified split keeps each class represented where the class has enough rows.">
        <div className="form-grid">
          <Field label="Split mode"><Select options={[['stratified','Stratified holdout'],['all','Use all rows for training']]} value={cfg.split} set={split => setCfg({ split })}/></Field>
          <Field label="Split seed"><input type="number" min="0" max="999999" value={cfg.splitSeed} onChange={e => setCfg({ splitSeed: +e.target.value })}/></Field>
          <RangeField label="Validation target" value={cfg.validation} min={5} max={30} set={validation => setCfg({ validation })} display={v => v + '%'}/>
          <RangeField label="Test target" value={cfg.test} min={0} max={30} set={test => setCfg({ test })} display={v => v + '%'}/>
        </div>
        <div className="pill-row">{Object.entries(model.splitRows).map(([key, rows]) => <span key={key}>{splitNames[key]} <strong>{rows.length}</strong></span>)}</div>
      </Card>
    </div>
    <div ref={importSection}><Card title="Train on your CSV" note="Map 2–12 numeric features and a class label. Training runs in this browser."
      actions={<label className="button file-button"><FileUp size={16}/> Choose CSV<input aria-label="Choose CSV" type="file"
        accept=".csv,text/csv" onChange={e => { prepareFile(e.target.files[0]); e.target.value = ''; }}/></label>}>
      {draft && <form onSubmit={importDraft}>
        <p><strong>{draft.name}</strong> · {draft.csv.rows.length} rows</p>
        <div className="form-grid">
          <Field label="Target column"><Select options={draft.csv.headers} value={draft.target} set={target =>
            setDraft(d => ({ ...d, target, features: d.features.filter(feature => feature !== target) }))}/></Field>
          <Field label="Classification task"><Select options={[['auto','Infer from label count'],['binary','Binary'],['multiclass','Multiclass']]}
            value={draft.task} set={task => setDraft(d => ({ ...d, task }))}/></Field>
          <Field label="Unique ID column"><Select options={[[ '', 'Generate IDs' ], ...draft.csv.headers.filter(h => h !== draft.target)]} value={draft.id}
            set={id => setDraft(d => ({ ...d, id, features: d.features.filter(feature => feature !== id) }))}/></Field>
        </div>
        <fieldset className="feature-choices"><legend>Numeric features · {draft.features.length} selected</legend>
          {draft.csv.numericColumns.filter(name => name !== draft.target && name !== draft.id).map(name =>
            <label key={name}><input type="checkbox" checked={draft.features.includes(name)}
              onChange={e => setDraft(d => ({ ...d, features: e.target.checked ? [...d.features, name] : d.features.filter(f => f !== name) }))}/>{name}</label>)}
        </fieldset>
        <div className="table-wrap preview"><table><thead><tr>{draft.csv.headers.map(h => <th key={h}>{h}</th>)}</tr></thead>
          <tbody>{draft.csv.rows.slice(0, 5).map((row, i) => <tr key={i}>{row.map((v, j) => <td key={j}>{v || '—'}</td>)}</tr>)}</tbody></table></div>
        <button className="primary" type="submit">Train on this CSV</button>
      </form>}
      {error && <p className="error" role="alert">{error}</p>}
    </Card></div>
    <Card title="Feature preparation" note="Missing values and standardization are fitted on training rows. Raw geometry stays in the original units.">
      <div className="form-grid">
        <Field label="Missing values"><Select options={['mean','median','mode']} value={cfg.impute} set={impute => setCfg({ impute })}/></Field>
        <Field label="Scaling"><Select options={[[true,'Standardize'],[false,'Off']]} value={String(cfg.scaling)} set={v => setCfg({ scaling: v === 'true' })}/></Field>
      </div>
      <div className="table-wrap"><table><thead><tr><th>Feature</th><th>Fill value</th><th>Center</th><th>Scale</th><th>Observed in training</th></tr></thead>
        <tbody>{model.prep.map((p, i) => <tr key={i}><th scope="row">{dataset.features[i]}</th><td>{fmt(p.fill)}</td><td>{fmt(p.center)}</td>
          <td>{fmt(p.scale)}</td><td>{p.observed}/{model.splitRows.train.length}{!p.observed && ' · default fill 0'}</td></tr>)}</tbody>
      </table></div>
    </Card>
    <Card title="Dataset rows" note={dataset.name + ' · ' + dataset.features.length + ' inputs · ' + dataset.classes.length + ' classes'}
      actions={<button onClick={() => download(cleanCsv(dataset, model.prep, rows), 'perceptron-cleaned.csv', 'text/csv')}><Download size={16}/> Clean CSV</button>}>
      <div className="inline-controls">
        <Field label="Rows shown"><Select options={[['train','Training'],['validation','Validation']]} value={split}
          set={next => { setSplit(next); setRowPage(0); }}/></Field>
        <Field label="Values"><Select options={[[false,'Raw values'],[true,'Prepared values']]} value={String(showScaled)} set={v => setShowScaled(v === 'true')}/></Field>
        <button onClick={() => navigate('distribution')}>View distributions</button>
      </div>
      <ClassLegend classes={dataset.classes} extras={dataset.classes.map((name, i) => name + ': ' + rows.filter(r => r.label === i).length)}/>
      {!rows.length ? <Empty>No rows in this split.</Empty> : <>
        <div className="table-wrap"><table><thead><tr><th>Row</th><th>Label</th>{dataset.features.map(name => <th key={name}>{name}</th>)}</tr></thead>
          <tbody>{visible.map(row => <tr key={row.id} className={row.id === selected ? 'selected-row' : ''}>
            <td><button className="link-button" onClick={() => select(row.id)}>{row.id}</button></td><td>{dataset.classes[row.label]}</td>
            {(showScaled ? row.x : row.values).map((v, i) => <td key={i}>{fmt(v)}</td>)}</tr>)}</tbody></table></div>
        <div className="pagination"><button disabled={rowPage === 0} onClick={() => setRowPage(p => p - 1)}>Previous</button>
          <span>{rowPage * 20 + 1}–{Math.min((rowPage + 1) * 20, rows.length)} of {rows.length}</span>
          <button disabled={(rowPage + 1) * 20 >= rows.length} onClick={() => setRowPage(p => p + 1)}>Next</button></div>
      </>}
    </Card>
  </>;
}

export function Distribution({ dataset, model }) {
  const [chart, setChart] = useState('feature'), [feature, setFeature] = useState(0), [prepared, setPrepared] = useState(false);
  const featureIndex = Math.min(feature, dataset.features.length - 1);
  const series = ['train', 'validation'].map((key, i) => ({ label: splitNames[key], color: colors[i],
    values: model.splitRows[key].map(row => prepared ? row.x[featureIndex] : row.values[featureIndex]).filter(Number.isFinite) }));
  const domain = extent(series.flatMap(x => x.values), 0), width = (domain[1] - domain[0]) / 12;
  const columns = series.map(entry => ({ ...entry, data: Array.from({ length: 12 }, (_, i) => {
    const low = domain[0] + i * width;
    return [low + width / 2 + (entry.label === 'Training' ? -.16 : .16) * width,
      entry.values.filter(v => v >= low && (i === 11 ? v <= domain[1] : v < low + width)).length];
  }) }));
  const classSeries = ['train', 'validation'].map((key, i) => ({ label: splitNames[key], color: colors[i],
    data: dataset.classes.map((_, c) => [c + (i ? .19 : -.19), model.splitRows[key].filter(row => row.label === c).length]) }));
  return <Card title={chart === 'feature' ? 'Feature distribution' : 'Class distribution'}>
    <div className="inline-controls">
      <Field label="Chart"><Select options={[['feature','Feature histogram'],['class','Class counts']]} value={chart} set={setChart}/></Field>
      {chart === 'feature' && <>
        <Field label="Feature"><Select options={dataset.features.map((value, index) => [index, value])} value={featureIndex} set={v => setFeature(+v)}/></Field>
        <Field label="Values"><Select options={[[false,'Raw'],[true,'Prepared']]} value={String(prepared)} set={v => setPrepared(v === 'true')}/></Field>
      </>}
    </div>
    {chart === 'class' && <p className="help">{dataset.classes.map((name, i) => i + ' = ' + name).join(' · ')}</p>}
    <SeriesPlot series={chart === 'feature' ? columns : classSeries} domainX={chart === 'feature' ? domain : [-.6, dataset.classes.length - .4]}
      xLabel={chart === 'feature' ? dataset.features[featureIndex] : 'Class index'} yLabel="Rows" bars/>
  </Card>;
}

export function Curves({ model, step, seek }) {
  const [metric, setMetric] = useState(model.cfg.objective);
  const selected = model.history.findLast(checkpoint => checkpoint.step <= step);
  const format = signal(metric);
  const series = ['train', 'validation'].filter(key => model.splitRows[key].length > 0).map((key, i) => ({
    label: splitNames[key] + ' · n=' + model.splitRows[key].length, color: colors[i], dash: i > 0,
    data: model.history.map(epoch => [epoch.epoch, epoch[key][metric]]),
  }));
  return <Card title="Learning curves" note="Click an epoch to move the shared replay. Epoch 0 shows the initialized weights."
    actions={<>
      <button disabled={!model.best} onClick={() => seek(model.best.step)}>Best validation</button>
      <button onClick={() => seek(model.last.step)}>Last epoch</button>
    </>}>
    <div className="inline-controls">
      <Field label="Metric"><Select value={metric} set={setMetric} options={Object.entries(objectives)}/></Field>
      <span className="pill">Checkpoint {selected.epoch} · {objectives[metric]} {format(selected.validation[metric])} validation</span>
    </div>
    <SeriesPlot series={series} xLabel="Epoch" yLabel={objectives[metric]} yTick={format}
      domainY={metric === 'loss' ? undefined : [0, 1]} markerX={selected.epoch}
      markerPoints={model.best && Number.isFinite(model.best.validation[metric]) ? [{
        x: model.best.epoch, y: model.best.validation[metric], label: 'Best by ' + objectives[model.cfg.objective],
      }] : []} onPick={epoch => seek(model.history[epoch].step)}/>
    <p className="help">{metric === 'loss'
      ? 'Margin loss is max(0, 1 − true class score + strongest other score). It is a diagnostic, and its scale changes with weight magnitude.'
      : 'Training and validation use the same checkpoints with the default decision threshold. The test set is reserved for final evaluation.'}</p>
    {model.best && <div className="pill-row"><span>Best epoch <strong>{model.best.epoch}</strong> · {format(model.best.validation[metric])}</span>
      <span>Last epoch <strong>{model.last.epoch}</strong> · {format(model.last.validation[metric])}</span>
      <span>Selection metric <strong>{objectives[model.cfg.objective]}</strong></span></div>}
  </Card>;
}

const parameterCharts = { weights: 'Weights and bias', rate: 'Learning rate schedule', norm: 'Update magnitude',
  ratio: 'Relative update size', mistakes: 'Online mistakes', distribution: 'Weight distribution', scores: 'Score distribution', activation: 'Decision step' };

export function Parameters({ model, dataset, frame, selectedClass, threshold, seek }) {
  const [chart, setChart] = useState('weights');
  const { history, cfg } = model;
  let series, xLabel = 'Epoch', yLabel = parameterCharts[chart], markerX = frame.epoch, domainX, bars = false;
  const labels = [...dataset.features, 'Bias'];
  if (chart === 'weights') series = labels.map((label, i) => ({ label, color: colors[i % colors.length], dash: i >= 8,
    data: history.map(c => [c.epoch, c.weights[selectedClass][i]]) }));
  else if (chart === 'rate') series = [
    { label: 'Planned', color: '#64708c', dash: true, data: Array.from({ length: cfg.epochs }, (_, i) => [i + 1, rateAt(cfg, i + 1)]) },
    { label: 'Used', color: colors[1], dots: true, data: history.slice(1).map(c => [c.epoch, c.rate]) },
  ];
  else if (['distribution','scores'].includes(chart)) {
    const values = chart === 'scores' ? model.splitRows.train.map(row => gap(rawScores(frame.weights, row.values, model.prep), selectedClass))
      : frame.weights[selectedClass];
    [domainX, series] = histogram(values, chart === 'scores' ? 'Training rows' : 'Current parameters');
    if (chart === 'distribution') {
      const initial = history[0].weights[selectedClass];
      domainX = extent([...values, ...initial], .04);
      series = [histogram(values, 'Current parameters', domainX, 0)[1][0],
        histogram(initial, 'Initial parameters', domainX, 1)[1][0]];
    }
    xLabel = chart === 'scores' ? 'Raw score gap' : 'Parameter value'; yLabel = 'Count'; bars = true;
    markerX = chart === 'scores' ? threshold : undefined;
  } else if (chart === 'activation') {
    domainX = [threshold - 2, threshold + 2]; xLabel = 'Raw score gap'; yLabel = 'Positive class decision';
    series = [{ label: 'Gap exceeds threshold', color: colors[1], data: [[domainX[0],0],[threshold,0],[threshold,1],[domainX[1],1]] }];
    markerX = threshold;
  } else series = [{ label: parameterCharts[chart], color: colors[1], data: history.map(c => [c.epoch, c[chart]]) }];
  return <Card title={parameterCharts[chart]}>
    <div className="inline-controls"><Field label="Chart"><Select options={Object.entries(parameterCharts)} value={chart} set={setChart}/></Field>
      <span className="pill">Focus class <strong>{dataset.classes[selectedClass]}</strong></span></div>
    <SeriesPlot series={series} xLabel={xLabel} yLabel={yLabel} bars={bars} domainX={domainX} markerX={markerX}
      onPick={xLabel === 'Epoch' ? e => { if (history[e]) seek(history[e].step); } : undefined}/>
    <p className="help">{{ weights: 'The chart tracks the active prediction weights at the end of each epoch.',
      rate: 'The used series ends when the run stops. With zero initialization, changing a positive constant rate often rescales scores without changing the classic decision path.',
      norm: 'Mean Euclidean size of the actual Perceptron updates per example, including zeros on correct predictions.',
      ratio: 'Mean update norm divided by the prior weight norm plus 10⁻⁹. The first update from zero can produce a large ratio.',
      mistakes: 'Count of wrong predictions encountered before the online updates in each epoch.',
      distribution: 'Includes the weights and bias for the selected class, before training and now.',
      scores: 'Raw score gaps on training rows at the current replay step. The dashed line is the decision threshold.',
      activation: 'A hard decision switches when the selected class score clears the strongest alternative by the threshold. Exact ties are resolved by class order.',
    }[chart]}</p>
  </Card>;
}

function histogram(values, label, domain = extent(values, 0), group = null) {
  const width = (domain[1] - domain[0]) / 12;
  return [domain, [{ label, color: group === 1 ? colors[0] : colors[1], data: Array.from({ length: 12 }, (_, i) => {
    const low = domain[0] + i * width;
    return [low + width * (.5 + (group === null ? 0 : group ? .16 : -.16)),
      values.filter(v => v >= low && (i === 11 ? v <= domain[1] : v < low + width)).length];
  }) }]];
}

export function Sandbox({ dataset, cfg, axes, cache }) {
  const previous = cache.current?.dataset === dataset ? cache.current : null;
  const [rows, setRows] = useState(previous?.rows ?? dataset.rows);
  const [undo, setUndo] = useState(previous?.undo ?? []);
  const [label, setLabel] = useState(previous?.label ?? 0);
  const [selected, setSelected] = useState(previous?.selected ?? '');
  const [pinDomain, setPinDomain] = useState(previous?.pinDomain ?? false);
  useEffect(() => { cache.current = { dataset, rows, undo, label, selected, pinDomain }; }, [cache, dataset, rows, undo, label, selected, pinDomain]);
  const local = useMemo(() => train({ ...dataset, rows }, { ...cfg, split: 'all' }), [dataset, rows, cfg]);
  const replace = next => {
    setUndo(history => [...history.slice(-29), rows]);
    setRows(next);
  };
  const [a, b] = axes;
  const reference = local.prep.map(p => p.fill);
  const domains = [a,b].map(axis => extent((pinDomain ? dataset.rows : rows).map(row => row.values[axis])));
  const alter = (row, p) => {
    const values = [...row.values]; values[a] = p[0]; values[b] = p[1]; return { ...row, values };
  };
  const add = p => {
    if (rows.length >= 1500) return;
    const row = alter({ id: 'local-' + crypto.randomUUID(), label, values: reference }, p);
    replace([...rows, row]); setSelected(row.id);
  };
  const move = (id, p) => { replace(rows.map(row => row.id === id ? alter(row, p) : row)); setSelected(id); };
  const info = selected && rows.find(row => row.id === selected);
  return <Card title="Sandbox" note={'Local copy of ' + dataset.name + '. Click to add a point or drag an existing point. Each edit retrains the sandbox model.'}
    actions={<>
      <button disabled={!undo.length} onClick={() => { setRows(undo.at(-1)); setUndo(undo.slice(0,-1)); setSelected(''); }}><Undo2 size={16}/> Undo edit</button>
      <button onClick={() => { replace(dataset.rows); setSelected(''); }}><RotateCcw size={16}/> Reset copy</button>
    </>}>
    <div className="inline-controls">
      <Field label="Class to add"><Select options={dataset.classes.map((v, i) => [i,v])} value={label} set={value => setLabel(+value)}/></Field>
      <label className="check"><input type="checkbox" checked={pinDomain} onChange={e => setPinDomain(e.target.checked)}/> Keep original axis ranges</label>
      <span className="pill">{rows.length} samples · {pct(local.last.train.accuracy)} training accuracy</span>
    </div>
    <BoundaryPlot frame={local.last} model={local} axes={axes.slice(0,2)} domains={domains} base={reference} positive={1} threshold={0}
      rows={rows} selected={selected} select={setSelected} sandbox add={add} move={move} featureNames={dataset.features} classes={dataset.classes}/>
    <form className="inline-controls" onSubmit={e => { e.preventDefault(); const v = new FormData(e.currentTarget); add([+v.get('x'),+v.get('y')]); }}>
      <Field label={dataset.features[a]}><input name="x" type="number" step="any" min="-1000000000" max="1000000000" defaultValue="0" required/></Field>
      <Field label={dataset.features[b]}><input name="y" type="number" step="any" min="-1000000000" max="1000000000" defaultValue="0" required/></Field>
      <button type="submit" disabled={rows.length >= 1500}><Plus size={16}/> Add point</button>
      {info && <span className="help">Selected {info.id.startsWith('local-') ? 'sandbox point' : info.id} · {fmt(info.values[a])}, {fmt(info.values[b])}</span>}
    </form>
  </Card>;
}

export function Inspection({ model, dataset, frame, row, base, selectedClass, threshold }) {
  const [matrix, setMatrix] = useState('weights'), [feature, setFeature] = useState(0);
  const event = frame.event;
  const raw = row?.values ?? base;
  const prepared = transform(raw, model.prep);
  const scoring = rawScores(frame.weights, raw, model.prep);
  const pred = decide(scoring, selectedClass, threshold);
  const params = [...dataset.features, 'Bias'];
  const active = Math.min(feature, params.length - 1);
  const before = event?.before ?? frame.raw;
  const after = event?.after ?? frame.raw;
  const delta = after.map((row,c) => row.map((value,i) => value - before[c][i]));
  const beforeScore = event?.beforeScores ?? scoring;
  const quantities = {
    weights: { values: frame.weights, rows: dataset.classes, columns: params, description: 'Active model weights by output class. The final column is the bias.' },
    inputs: { values: [prepared], rows: [row ? row.id : 'Probe'], columns: dataset.features, description: 'Prepared input values for the selected example.' },
    scores: { values: [scoring, beforeScore], rows: ['Selected prediction', 'Before update'], columns: dataset.classes, description: 'Weighted sums with bias before the hard decision.' },
    activation: { values: [scoring.map((_, c) => c === pred ? 1 : 0)], rows: ['Predicted output'], columns: dataset.classes, description: 'The selected output receives 1 and the other outputs receive 0.' },
    error: { values: [dataset.classes.map((_, c) => event ? Number(c === event.row.label) - Number(c === event.predicted) : 0)],
      rows: ['Target − prediction'], columns: dataset.classes, description: 'This integer correction signal determines the sign of each class update.' },
    direction: { values: delta.map(row => row.map(value => event ? value / event.rate : 0)), rows: dataset.classes, columns: params,
      description: 'The update direction before multiplication by the learning rate.' },
    delta: { values: delta, rows: dataset.classes, columns: params, description: 'New online weights minus old online weights for the replay sample.' },
  };
  const details = quantities[matrix], terms = frame.weights[selectedClass];
  const updateClass = event?.missed && selectedClass !== event.row.label && selectedClass !== event.predicted ? event.row.label : selectedClass;
  return <>
    <Card title="Prediction trace" note={row ? 'Selected row ' + row.id + ' · actual ' + dataset.classes[row.label] : 'Probe prediction at the current replay step'}>
      <div className="pill-row"><span>Prediction <strong>{dataset.classes[pred]}</strong></span>
        <span>Focus score <strong>{fmt(scoring[selectedClass])}</strong></span>
        <span>Raw gap <strong>{fmt(gap(scoring, selectedClass))}</strong></span></div>
      <div className="table-wrap"><table><thead><tr><th>Term for {dataset.classes[selectedClass]}</th><th>Raw value</th><th>Prepared value</th><th>Weight</th><th>Contribution</th></tr></thead>
        <tbody>{params.map((name, i) => <tr key={name} className={i === active ? 'selected-row' : ''}>
          <th scope="row"><button className="link-button" onClick={() => setFeature(i)}>{name}</button></th>
          <td>{i === prepared.length ? '—' : fmt(raw[i])}</td><td>{fmt(prepared[i] ?? 1)}</td>
          <td>{fmt(terms[i])}</td><td>{fmt(terms[i] * (prepared[i] ?? 1))}</td>
        </tr>)}</tbody></table></div>
      <p className="help">The model adds these contributions, subtracts the threshold from the focus class score, then picks the highest adjusted score.</p>
    </Card>
    <Card title="Online update" note={event ? 'Replay row ' + event.row.id + ' · actual ' + dataset.classes[event.row.label] +
      ' · guessed ' + dataset.classes[event.predicted] + ' · ' + (event.missed ? 'mistake corrected' : 'no update') : 'Step 0 shows parameters before the first training example.'}>
      {event && <>
        <div className="pill-row"><span>{dataset.classes[updateClass]} parameters</span><span>Rate <strong>{fmt(event.rate)}</strong></span>
          <span>Update norm <strong>{fmt(event.updateNorm)}</strong></span><span>Relative change <strong>{fmt(event.ratio)}</strong></span></div>
        <div className="table-wrap"><table><thead><tr><th>Parameter</th><th>Before</th><th>Direction</th><th>Change</th><th>After</th></tr></thead>
          <tbody>{params.map((name, i) => <tr key={name} className={active === i ? 'selected-row' : ''}>
            <th scope="row">{name}</th><td>{fmt(before[updateClass][i])}</td><td>{fmt(delta[updateClass][i] / event.rate)}</td>
            <td>{fmt(delta[updateClass][i])}</td><td>{fmt(after[updateClass][i])}</td></tr>)}</tbody></table></div>
      </>}
    </Card>
    <Card title="Matrix inspector" note={details.description}>
      <div className="inline-controls"><Field label="Matrix"><Select options={[['inputs','Input X'],['weights','Weights W and bias'],['scores','Scores Z'],
        ['activation','Decisions A'],['error','Error signal'],['direction','Update direction'],['delta','Parameter change']]} value={matrix} set={setMatrix}/></Field>
        <span className="pill">{details.rows.length} × {details.columns.length}</span></div>
      <div className="table-wrap"><table><thead><tr><th scope="col">Row</th>{details.columns.map((name,i) => <th scope="col" key={i}>{name}</th>)}</tr></thead>
        <tbody>{details.values.map((row,c) => <tr key={c}><th scope="row">{details.rows[c]}</th>{row.map((value,i) =>
          <td key={i}><button className={'matrix-cell ' + (value < 0 ? 'negative-cell' : value > 0 ? 'positive-cell' : '')}
            aria-pressed={['inputs','weights','direction','delta'].includes(matrix) && i === active} onClick={() => setFeature(i)}
            style={{ '--cell-alpha': Math.min(.21, Math.abs(value) * .13) }}>{fmt(value)}</button></td>)}</tr>)}</tbody></table></div>
    </Card>
  </>;
}

export function Evaluation({ model, dataset, frame, selectedClass, threshold, select, navigate, test, reveal }) {
  const [split, setSplit] = useState(model.splitRows.validation.length ? 'validation' : 'train');
  const [normalized, setNormalized] = useState(false);
  const [cell, setCell] = useState(null);
  const [page, setPage] = useState(0);
  const key = split === 'validation' && !model.splitRows.validation.length ? 'train' : split;
  const rows = model.splitRows[key], evaluation = evaluate(frame.weights, rows, selectedClass, threshold);
  const details = evaluation.details.filter(r => cell ? r.label === cell[0] && r.predicted === cell[1] : r.label !== r.predicted);
  const baseline = rows.filter(row => row.label === model.baselineClass).length / Math.max(1, rows.length);
  const report = test?.metrics;
  return <>
    <Card title="Confusion matrix" note="Select a cell to find the corresponding rows, then open an example in the prediction inspector."
      actions={<button onClick={() => navigate('diagnostics')}>Ranking and thresholds</button>}>
      <div className="inline-controls">
        <Field label="Split"><Select options={[['train','Training'], ...(model.splitRows.validation.length ? [['validation','Validation']] : [])]}
          value={key} set={value => { setSplit(value); setCell(null); setPage(0); }}/></Field>
        <Field label="Display"><Select options={[[false,'Counts'],[true,'Percent of actual class']]} value={String(normalized)} set={value => setNormalized(value === 'true')}/></Field>
        <span className="pill">{evaluation.n} rows · accuracy <strong>{pct(evaluation.accuracy)}</strong></span>
      </div>
      <div className="table-wrap"><table className="confusion"><thead><tr><th>Actual ↓ / predicted →</th>{dataset.classes.map(c => <th scope="col" key={c}>{c}</th>)}</tr></thead>
        <tbody>{evaluation.matrix.map((row, i) => <tr key={i}><th scope="row">{dataset.classes[i]}</th>
          {row.map((value,j) => <td key={j}><button className={i === j ? 'correct-cell' : 'error-cell'}
            aria-pressed={cell?.[0] === i && cell?.[1] === j} aria-label={dataset.classes[i] + ' predicted ' + dataset.classes[j] + ', ' + value + ' rows'}
            onClick={() => { setCell([i,j]); setPage(0); }} style={{ '--cell-alpha': Math.min(.31, .07 + value / (evaluation.byClass[i].support || 1) * .24) }}>
            {normalized ? pct(evaluation.byClass[i].support ? value / evaluation.byClass[i].support : null) : value}
          </button></td>)}</tr>)}</tbody></table></div>
      <div className="pill-row"><span>Balanced accuracy <strong>{pct(evaluation.balanced)}</strong></span>
        <span>Macro F1 <strong>{pct(evaluation.f1)}</strong></span><span>Majority baseline <strong>{pct(baseline)}</strong></span></div>
    </Card>
    <Card title={cell ? dataset.classes[cell[0]] + ' → ' + dataset.classes[cell[1]] : 'Misclassified rows'}
      actions={cell && <button onClick={() => { setCell(null); setPage(0); }}>Show all errors</button>} note={details.length + ' matching rows'}>
      {details.length ? <>
        <div className="table-wrap"><table><thead><tr><th>Row</th><th>Actual</th><th>Prediction</th><th>Focus score gap</th></tr></thead>
          <tbody>{details.slice(page * 12, page * 12 + 12).map(row => <tr key={row.id}><td><button className="link-button" onClick={() => {
            select(row.id); navigate('inspector');
          }}>{row.id}</button></td><td>{dataset.classes[row.label]}</td><td>{dataset.classes[row.predicted]}</td><td>{fmt(row.score)}</td></tr>)}</tbody></table></div>
        <div className="pagination"><button disabled={!page} onClick={() => setPage(p => p-1)}>Previous</button>
          <button disabled={(page+1)*12 >= details.length} onClick={() => setPage(p => p+1)}>Next</button></div>
      </> : <Empty>No rows match this selection.</Empty>}
    </Card>
    <Card title="Final test" note={report ? 'Frozen result for the checkpoint and threshold selected when the test was opened.'
      : 'Freeze the current checkpoint and threshold to open the held-out test result.'}>
      {report ? <div className="pill-row"><span>Frozen step <strong>{test.step}</strong></span><span>Threshold <strong>{fmt(test.threshold)}</strong></span>
        <span>Rows <strong>{report.n}</strong></span><span>Accuracy <strong>{pct(report.accuracy)}</strong></span>
        <span>Macro F1 <strong>{pct(report.f1)}</strong></span></div>
        : <button disabled={!model.splitRows.test.length} onClick={reveal}>Freeze and evaluate test</button>}
    </Card>
  </>;
}

export function Diagnostics({ model, dataset, frame, threshold, setThreshold, selectedClass }) {
  const [chart, setChart] = useState('roc');
  const key = model.splitRows.validation.length ? 'validation' : 'train';
  const result = evaluate(frame.weights, model.splitRows[key], selectedClass, threshold);
  const rank = ranking(result.details, selectedClass, threshold);
  const operating = result.byClass[selectedClass];
  let props;
  if (rank && chart === 'threshold') {
    const [lo, hi] = extent(result.details.map(r => r.score), 0);
    const ticks = Array.from({ length: 49 }, (_, i) => lo + (hi - lo) * i / 48);
    const values = ticks.map(t => evaluate(frame.weights, model.splitRows[key], selectedClass, t).byClass[selectedClass]);
    props = { series: ['precision','recall','f1'].map((metric,i) => ({ label: metric, color: colors[i],
      data: ticks.map((t,j) => [t, values[j][metric]]) })),
      xLabel: 'Raw score gap threshold', yLabel: 'Metric', markerX: threshold, onPick: setThreshold };
  } else if (rank && chart === 'roc') props = {
    series: [{ label: 'ROC', color: colors[1], data: rank.curve.map(p => [p.fpr,p.recall]) },
      { label: 'Chance baseline', color: '#646f88', dash: true, data: [[0,0],[1,1]] }],
    xLabel: 'False positive rate', yLabel: 'True positive rate', domainX: [0,1],
    markerPoints: [{ x: 1 - operating.specificity, y: operating.recall, label: 'Current threshold' }],
  };
  else if (rank) props = {
    series: [{ label: 'Precision–recall', color: colors[1], data: rank.curve.map(p => [p.recall,p.precision]) },
      { label: 'Positive prevalence', color: '#646f88', dash: true, data: [[0,rank.prevalence],[1,rank.prevalence]] }],
    xLabel: 'Recall', yLabel: 'Precision', domainX: [0,1],
    markerPoints: [{ x: operating.recall, y: operating.precision ?? 1, label: 'Current threshold' }],
  };
  return <>
    <Card title="Class diagnostics" note={splitNames[key] + ' · ' + result.n + ' rows · ' + dataset.classes[selectedClass] + ' versus the other classes'}>
      <div className="inline-controls"><Field label="Chart"><Select options={[['roc','ROC curve'],['pr','Precision–recall'],['threshold','Threshold sweep']]}
        value={chart} set={setChart}/></Field>
        {rank && <div className="pill-row"><span>ROC AUC <strong>{fmt(rank.auc)}</strong></span><span>Average precision <strong>{fmt(rank.ap)}</strong></span></div>}
      </div>
      {!rank ? <Empty>Ranking needs both positive and negative examples in this split.</Empty> : <SeriesPlot {...props} yTick={pct} domainY={[0,1]}/>}
      <p className="help">Rankings use raw scores from the current weights. Changing the threshold changes the predicted class without training again.</p>
    </Card>
    <Card title="Per-class scores">
      <div className="table-wrap"><table><thead><tr><th>Class</th><th>Support</th><th>Precision</th><th>Recall</th><th>Specificity</th><th>F1</th></tr></thead>
        <tbody>{result.byClass.map((c,i) => <tr key={i} className={i === selectedClass ? 'selected-row' : ''}>
          <th scope="row">{dataset.classes[i]}</th><td>{c.support}</td><td>{pct(c.precision)}</td><td>{pct(c.recall)}</td><td>{pct(c.specificity)}</td><td>{pct(c.f1)}</td>
        </tr>)}</tbody></table></div>
      <p className="help">A dash means the metric has no defined denominator. The Perceptron provides scores rather than calibrated probabilities.</p>
    </Card>
  </>;
}
