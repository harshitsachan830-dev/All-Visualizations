import React, { useRef, useState } from 'react';
import { parseCsv } from './data.js';
import { activations, importRegression } from './mlp.js';
import { Card, Field, RangeField, Select } from './panels.jsx';

export const presets = { compact: [6], layered: [8, 6], deep: [8, 7, 5], bottleneck: [8, 3, 8], residual: [8, 8, 8] };
const percent = value => Math.round(value * 100) + '%';

function RegressionImport({ setDataset }) {
  const [input, setInput] = useState(null), [target, setTarget] = useState('');
  const [features, setFeatures] = useState([]), [error, setError] = useState('');
  const request = useRef(0);
  const file = async item => {
    if (!item) return;
    const id = ++request.current;
    setError(''); setInput(null);
    try {
      if (item.size > 4_000_000) throw new Error('Choose a CSV under 4 MB.');
      const csv = parseCsv(await item.text(), 2);
      if (id !== request.current) return;
      const columns = csv.numericColumns.filter(name => name !== csv.id);
      if (columns.length < 2) throw new Error('Use at least two numeric columns for an input and target.');
      const nextTarget = columns.includes(csv.target) ? csv.target : columns.at(-1);
      setInput({ csv, columns, name: item.name });
      setTarget(nextTarget);
      setFeatures(columns.filter(name => name !== nextTarget).slice(0, 12));
    } catch (e) { if (id === request.current) setError(e.message); }
  };
  const apply = () => {
    try { setDataset(importRegression(input.csv, input.name, target, features)); setError(''); }
    catch (e) { setError(e.message); }
  };
  return <>
    <label className="button file-button">Choose regression CSV<input type="file" accept=".csv,text/csv" aria-label="Choose regression CSV"
      onChange={e => { file(e.target.files[0]); e.target.value = ''; }}/></label>
    {input && <>
      <Field label="Numeric target"><Select value={target} options={input.columns} set={value => {
        setTarget(value); setFeatures(current => current.filter(name => name !== value));
      }}/></Field>
      <fieldset><legend>Numeric inputs</legend>{input.columns.filter(name => name !== target).map(name =>
        <label className="check" key={name}><input type="checkbox" checked={features.includes(name)}
          disabled={features.length >= 12 && !features.includes(name)}
          onChange={e => setFeatures(current => e.target.checked ? [...current, name] : current.filter(item => item !== name))}/>{name}</label>)}</fieldset>
      <button onClick={apply}>Use {input.name}</button>
    </>}
    {error && <p className="error" role="alert">{error}</p>}
  </>;
}

export function MlpSettings({ draft, setDraft, pending, apply, setRegression, regression, error, progress, cancel }) {
  const set = key => value => setDraft(previous => ({ ...previous, [key]: value }));
  const range = (key, label, min, max, step, display) =>
    <RangeField value={draft[key]} set={set(key)} {...{ label, min, max, step, display }}/>;
  const choose = (key, label, options) => <Field label={label}><Select value={draft[key]} set={set(key)} options={options}/></Field>;
  const check = (key, label) => <label className="check"><input type="checkbox" checked={draft[key]}
    onChange={event => set(key)(event.target.checked)}/>{label}</label>;
  const usePreset = key => setDraft(previous => ({ ...previous, hidden: [...presets[key]], layerActivations: [],
    residual: key === 'residual' ? true : previous.residual }));
  const sources = [['xor','XOR teaching demo'], ['studio','Current studio dataset'], ['sine','Noisy sine regression'],
    ...(regression ? [['regression',regression.name]] : [])];
  return <Card title="Train a network">
    <div className="rail-controls">
      {choose('source', 'Dataset', sources)}
      {draft.source === 'studio' && <p className="help">Use the studio’s main Upload CSV button to configure a classification dataset.</p>}
      <details className="probe-editor"><summary>Import a regression CSV</summary><div className="rail-controls">
        <RegressionImport setDataset={value => { setRegression(value); set('source')('regression'); }}/>
      </div></details>
      {range('rate', 'Learning rate', .001, .15, .001)}
      {range('epochs', 'Epoch limit', 1, 100)}
      <details className="probe-editor"><summary>Layers and activations</summary><div className="rail-controls">
        <Field label="Architecture preset"><Select value={Object.keys(presets).find(key => presets[key].join() === draft.hidden.join()) ?? ''}
          options={[[ '', 'Custom width' ], ...Object.entries(presets).map(([key, widths]) =>
            [key, key[0].toUpperCase() + key.slice(1) + ' · ' + widths.join(' → ')])]} set={key => { if (key) usePreset(key); }}/></Field>
        {choose('activation', 'Default hidden activation', Object.entries(activations))}
        {draft.hidden.map((width, index) => <fieldset className="mlp-layer-fields" key={index}>
          <legend>Hidden {index + 1}</legend>
          <RangeField label="Units" min={1} max={16} value={width} set={value => set('hidden')(draft.hidden.map((w, i) => i === index ? value : w))}/>
          <Field label="Activation"><Select value={draft.layerActivations[index] || ''} options={[[ '', 'Use default' ], ...Object.entries(activations)]}
            set={value => set('layerActivations')(Array.from({ length: draft.hidden.length }, (_, i) => i === index ? value : draft.layerActivations[i] || ''))}/></Field>
          <button disabled={draft.hidden.length <= 1} onClick={() => setDraft(previous => ({
            ...previous, hidden: previous.hidden.filter((_, i) => i !== index),
            layerActivations: Array.from({ length: previous.hidden.length }, (_, i) => previous.layerActivations[i] || '').filter((_, i) => i !== index),
          }))}>Remove hidden {index + 1}</button>
        </fieldset>)}
        <button disabled={draft.hidden.length >= 4} onClick={() => set('hidden')([...draft.hidden, 6])}>Add hidden layer</button>
        {check('residual', 'Skip connections between same-width hidden layers')}
        {check('normalize', 'Normalize hidden preactivations')}
      </div></details>
      <details className="probe-editor"><summary>Optimizer, batch size and schedule</summary><div className="rail-controls">
        {choose('optimizer', 'Optimizer', [['sgd','SGD'], ['momentum','Momentum SGD'], ['adam','Adam']])}
        {draft.optimizer === 'momentum' && range('momentum','Momentum', .1, .99, .01)}
        {range('batchSize', 'Batch size', 1, 128)}
        {choose('initialization', 'Weight initialization', [['glorot','Glorot uniform'], ['he','He uniform'], ['small','Small uniform']])}
        {check('shuffle', 'Shuffle rows each epoch')}
        <Field label="Training seed"><input type="number" min="0" max="999999" value={draft.seed}
          onChange={event => set('seed')(Math.max(0, Math.min(999999, Math.trunc(+event.target.value))))}/></Field>
        {choose('schedule', 'Learning rate schedule', [['constant','Constant'], ['inverse','Inverse decay'], ['cosine','Cosine decay']])}
        {draft.schedule === 'inverse' && range('decay', 'Decay', .01, 2, .01)}
      </div></details>
      <details className="probe-editor"><summary>Regularization and early stopping</summary><div className="rail-controls">
        {range('dropout', 'Training dropout', 0, .6, .01, percent)}
        <p className="help">Dropout is enabled during training. The graphs show inference with every unit enabled.</p>
        {range('l1', 'L1 penalty', 0, .05, .001)}
        {range('l2', 'L2 penalty', 0, .1, .001)}
        {range('clip', 'Gradient clip norm', 0, 10, .1, v => v || 'Off')}
        {draft.source !== 'sine' && draft.source !== 'regression' &&
          choose('monitor', 'Validation monitor', [['loss','Minimize loss'], ['accuracy','Maximize accuracy']])}
        {range('patience', 'Patience', 0, 30, 1, v => v || 'Off')}
        {range('minDelta', 'Minimum improvement', 0, .2, .001)}
      </div></details>
      <button className="primary" disabled={Boolean(progress)} onClick={apply}>Train and replay</button>
      {progress && <div className="mlp-progress">
        <p className="help" role="status">Training · epoch {progress.epoch} of {progress.total}</p>
        <progress aria-label="Training progress" value={progress.epoch} max={progress.total}/>
        <button onClick={cancel}>Cancel training</button>
      </div>}
      {pending && !progress && <p className="help">Settings ready to apply.</p>}
      {error && <p className="error" role="alert">{error}</p>}
    </div>
  </Card>;
}
