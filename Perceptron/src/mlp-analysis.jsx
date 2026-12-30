import React, { useMemo, useState } from 'react';
import { CameraTools, projector, useCamera } from './camera.jsx';
import { transform } from './data.js';
import { colors, extent, fmt, pct, SeriesPlot } from './graphs.jsx';
import { activate, activations, forwardMLP, inspectBatch, layerActivation, predictValue, slope, traceMLP } from './mlp.js';
import { rateAt } from './model.js';
import { Field, Select } from './panels.jsx';

const steps = (low, high, count) => Array.from({ length: count }, (_, i) => low + (high - low) * i / (count - 1));
const line = (label, data, index = 0, extra = {}) => ({ label, data, color: colors[index % colors.length], ...extra });
const dot = (a, b) => a.reduce((value, v, i) => value + v * b[i], 0);

function principalProjection(rows, width) {
  const mean = Array.from({ length: width }, (_, i) => rows.reduce((total, row) => total + row[i], 0) / rows.length);
  const centered = rows.map(row => row.map((value, i) => value - mean[i]));
  const covariance = mean.map((_, i) => mean.map((__, j) =>
    centered.reduce((total, row) => total + row[i] * row[j], 0) / rows.length));
  const principal = (prior = []) => {
    const orthogonal = value => prior.reduce((v, axis) => {
      const projection = dot(v, axis);
      return v.map((element, i) => element - projection * axis[i]);
    }, value);
    const initial = covariance.map((row, i) => ({ i, variance: dot(row, row) })).sort((a, b) => b.variance - a.variance)
      .map(({ i }) => orthogonal(mean.map((_, j) => Number(i === j)))).find(v => Math.hypot(...v) > 1e-8);
    let direction = initial ?? mean.map(() => 0);
    for (let i = 0; i < 60; i++) {
      const next = orthogonal(covariance.map(row => dot(row, direction)));
      const norm = Math.hypot(...next);
      if (norm < 1e-10) return mean.map(() => 0);
      direction = next.map(v => v / norm);
    }
    return direction;
  };
  const first = principal(), second = principal([first]);
  return { project: point => { const v = point.map((x, i) => x - mean[i]); return [dot(v, first), dot(v, second)]; } };
}

function Projection({ dataset, model, frame, row }) {
  const [layer, setLayer] = useState(1), [comparison, setComparison] = useState('initial');
  const index = Math.min(layer, model.sizes.length - 2);
  const probes = model.validationCount ? model.rows.slice(0, model.validationCount) : model.trainRows.slice(0, 160);
  const reference = model.history[comparison === 'best' ? model.best.epoch : 0];
  const getValues = weights => probes.map(probe => forwardMLP(weights, probe.input, model.config).values[index]);
  const active = getValues(frame.weights), other = getValues(reference.weights);
  const { project } = principalProjection([...active, ...other], model.sizes[index]);
  const series = dataset.classes.flatMap((label, j) => [line(label + ' · current', active.flatMap((v, i) =>
    probes[i].label === j ? [project(v)] : []), j, { scatter: true }),
  line(label + ' · reference', other.flatMap((v, i) => probes[i].label === j ? [project(v)] : []), j, { scatter: true, faded: true })]);
  const [x, y] = project(forwardMLP(frame.weights, row.input, model.config).values[index]);
  return <>
    <div className="inline-controls">
      <Field label="Hidden layer"><Select value={index} set={v => setLayer(+v)}
        options={model.sizes.slice(1, -1).map((_, i) => [i + 1, 'Hidden ' + (i + 1)])}/></Field>
      <Field label="Compare against"><Select value={comparison} set={setComparison} options={[['initial', 'Initial epoch'], ['best', 'Best epoch']]}/></Field>
    </div>
    <SeriesPlot series={series} xLabel="Principal component 1" yLabel="Principal component 2" markerPoints={[{ x, y, label: 'Selected example' }]}/>
    <p className="help">Both checkpoints use the same PCA axes and the same {probes.length} probe rows. Faded dots mark the reference.</p>
  </>;
}

function PredictionSurface({ dataset, model, frame, row, active }) {
  const [x, setX] = useState(0), [y, setY] = useState(1), [target, setTarget] = useState(0);
  const camera = useCamera(undefined, active);
  const { config } = model;
  const fields = dataset.features.map((name, index) => [index, name]);
  const [xi, yi] = [Math.min(x, fields.length - 1), Math.min(y, fields.length - 1)];
  const zName = config.regression ? dataset.classes[0] : dataset.classes[target] + ' probability';
  const getValue = raw => {
    const out = forwardMLP(frame.weights, transform(raw, model.prep), config).values.at(-1);
    return config.regression ? predictValue(out[0], model.target) : out[target];
  };
  const domain = i => extent(model.trainRows.map(r => r.values[i]), .025);
  const dx = domain(xi), dy = domain(yi);
  const sample = (a, b) => {
    const input = [...row.values];
    input[xi] = a;
    if (xi !== yi) input[yi] = b;
    return getValue(input);
  };
  if (fields.length === 1) {
    const data = steps(...dx, 90).map(value => [value, sample(value)]);
    return <SeriesPlot series={[line(zName, data)]} xLabel={dataset.features[0]} yLabel={zName}
      markerX={row.values[0]}/>;
  }
  const grid = steps(...dx, 21).map(a => steps(...dy, 21).map(b => [a, b, sample(a, b)]));
  const dz = config.regression ? extent(grid.flat().map(p => p[2])) : [0, 1];
  const project = projector(camera.camera, [dx, dy, dz]);
  const facets = grid.slice(1).flatMap((column, i) => column.slice(1).map((point, j) =>
    [grid[i][j], grid[i][j + 1], point, column[j]]));
  const depth = face => face.reduce((n, p) => n + project(p)[2], 0);
  facets.sort((a, b) => depth(a) - depth(b));
  const origin = [dx[0], dy[0], dz[0]];
  const tips = [[dx[1], dy[0], dz[0]], [dx[0], dy[1], dz[0]], [dx[0], dy[0], dz[1]]];
  const [px, py] = project([row.values[xi] ?? model.prep[xi].fill, row.values[yi] ?? model.prep[yi].fill, getValue(row.values)]);
  return <>
    <div className="inline-controls">
      <Field label="X feature"><Select value={xi} set={v => { if (+v === yi) setY(xi); setX(+v); }} options={fields}/></Field>
      <Field label="Y feature"><Select value={yi} set={v => { if (+v === xi) setX(yi); setY(+v); }} options={fields}/></Field>
      {!config.regression && <Field label="Class"><Select value={target} set={v => setTarget(+v)} options={dataset.classes.map((name, i) => [i, name])}/></Field>}
    </div>
    <div className="plot-wrap">
      <div className="chart-tools"><CameraTools controls={camera}/></div>
      <svg className="plot surface" viewBox="0 0 810 452" role="img" aria-label="3D MLP prediction surface" {...camera.bindings}>
        {tips.map((tip, i) => {
          const [x1, y1] = project(origin), [x2, y2] = project(tip);
          return <g key={i}>
            <line x1={x1} y1={y1} x2={x2} y2={y2} className="surface-axis"/>
            {steps(origin[i], tip[i], 5).map(value => {
              const at = [...origin]; at[i] = value;
              const [tx, ty] = project(at);
              return <text key={value} x={tx - 4} y={ty + 13} textAnchor="end" className="surface-tick">{fmt(value)}</text>;
            })}
            <text x={x2 + 6} y={y2 - 7} className="surface-label">{[dataset.features[xi], dataset.features[yi], zName][i].slice(0, 28)}</text>
          </g>;
        })}
        {facets.map((face, i) => {
          const height = (face.reduce((n, p) => n + p[2], 0) / 4 - dz[0]) / (dz[1] - dz[0]);
          return <polygon key={i} points={face.map(v => project(v).slice(0, 2).join(',')).join(' ')}
            fill={height >= .5 ? 'var(--mesh-high)' : 'var(--mesh-low)'} fillOpacity={.52 + .42 * Math.abs(2 * height - 1)}
            stroke="var(--mesh)" strokeWidth=".75"/>;
        })}
        <circle cx={px} cy={py} r="6" className="chart-marker"><title>Selected example · {fmt(getValue(row.values))}</title></circle>
      </svg>
    </div>
    <p className="help">Other inputs stay fixed at the selected example. Drag the surface to rotate it.</p>
  </>;
}

function GradientTrace({ model, frame, row, layer, node }) {
  const trace = traceMLP(frame.weights, row, model.config);
  const j = Math.max(0, layer - 1), k = layer ? node : 0;
  const gradient = trace.gradients[j][k];
  const hidden = j < frame.weights.length - 1;
  return <>
    <p className="help">One selected example in inference mode. A weight gradient equals its input value times the receiving unit’s preactivation gradient.</p>
    <dl className="probe-metrics">
      {hidden && <><div><dt>Incoming gradient</dt><dd>{fmt(trace.incoming[j][k])}</dd></div>
      <div><dt>Activation derivative</dt><dd>{fmt(trace.derivatives[j][k])}</dd></div></>}
      <div><dt>Preactivation gradient</dt><dd>{fmt(trace.deltas[j][k])}</dd></div>
    </dl>
    {model.config.normalize && hidden && <p className="help">Layer normalization also passes gradients between units in the same layer.</p>}
    <SeriesPlot series={[line('Gradient by incoming weight', gradient.map((v, i) => [i + 1, v]))]}
      xLabel={'Incoming weight · ' + gradient.length + ' = bias'} yLabel="Gradient" bars/>
  </>;
}

function BatchUpdate({ model, epoch, batch, layer, node, setSelected }) {
  const update = useMemo(() => inspectBatch(model, epoch, batch), [model, epoch, batch]);
  if (!update) return <p className="empty">Choose an epoch after initialization to inspect an actual batch update.</p>;
  const j = Math.max(0, layer - 1), k = layer ? node : 0;
  return <>
    <p className="help">Epoch {epoch} · batch {batch} · {update.rows.length} rows · rate {fmt(update.rate)} · clipping multiplier {fmt(update.factor)}</p>
    <div className="table-wrap"><table><thead><tr><th>Incoming weight</th><th>Before</th><th>Data gradient</th><th>Clipped gradient</th>
      <th>Optimizer step</th><th>After</th></tr></thead><tbody>{update.before[j][k].map((w, i, weights) => <tr key={i}>
      <td>{i === weights.length - 1 ? 'Bias' : <button onClick={() => setSelected({ layer: j, node: i })}>Unit {i + 1}</button>}</td>
      <td>{fmt(w)}</td><td>{fmt(update.gradients[j][k][i])}</td><td>{fmt(update.raw[j][k][i] * update.factor)}</td>
      <td>{fmt(update.after[j][k][i] - w)}</td><td>{fmt(update.after[j][k][i])}</td>
    </tr>)}</tbody></table></div>
  </>;
}

function WeightMatrix({ frame, layer, node, setSelected, setEdge }) {
  const j = Math.max(0, layer - 1), matrix = frame.weights[j];
  return <div className="table-wrap"><table>
    <thead><tr><th>Receiving unit</th>{matrix[0].map((_, i, weights) => <th key={i}>{i === weights.length - 1 ? 'Bias' : 'From ' + (i + 1)}</th>)}</tr></thead>
    <tbody>{matrix.map((weights, k) => <tr key={k}><th>{k + 1}</th>{weights.map((w, i) =>
      <td key={i}><button aria-pressed={j + 1 === layer && k === node} onClick={() => {
        setSelected({ layer: j + 1, node: k }); setEdge(i < weights.length - 1 ? { index: j, source: i, target: k } : null);
      }} aria-label={'Weight from ' + (i === weights.length - 1 ? 'bias' : 'unit ' + (i + 1)) +
          ' to unit ' + (k + 1) + ', ' + fmt(w)}>{fmt(w)}</button></td>)}</tr>)}</tbody>
  </table></div>;
}

const regressionCharts = [['fit','Predicted vs actual'], ['residual','Residuals']];
function RegressionPlots({ model, frame, setRowId, view }) {
  const [split, setSplit] = useState(model.validationCount ? 'validation' : 'train');
  const shownSplit = split === 'validation' && !model.validationCount ? 'train' : split;
  const probes = model.rows.filter(row => row.split === shownSplit).map(row => {
    const value = forwardMLP(frame.weights, row.input, model.config).values.at(-1)[0];
    return { ...row, prediction: predictValue(value, model.target) };
  });
  const fits = view === 'fit';
  const domain = extent(probes.flatMap(row => [row.actual, row.prediction]));
  const data = probes.map(row => [fits ? row.actual : row.prediction, fits ? row.prediction : row.actual - row.prediction]);
  const splitLabel = { validation: 'Validation', train: 'Training' };
  const strongest = [...probes].sort((a, b) => Math.abs(b.actual - b.prediction) - Math.abs(a.actual - a.prediction)).slice(0, 5);
  const rmse = probes.length ? Math.sqrt(probes.reduce((total, row) => total + (row.actual - row.prediction) ** 2, 0) / probes.length) : NaN;
  return <>
    <div className="inline-controls">
      <Field label="Dataset split"><Select value={shownSplit} set={setSplit} options={Object.entries(splitLabel)
        .filter(([key]) => key === 'train' || model.validationCount)}/></Field>
      <span className="help">RMSE {fmt(rmse)} · {probes.length} rows</span>
    </div>
    <SeriesPlot series={[line(fits ? 'Perfect prediction' : 'Zero residual', domain.map(v => [v, fits ? v : 0]), 1, { dash: true }),
      line(splitLabel[shownSplit], data, 0, { scatter: true })]}
      xLabel={fits ? 'Actual value' : 'Predicted value'} yLabel={fits ? 'Predicted value' : 'Actual minus predicted'} domainX={domain}/>
    <p className="help">Largest absolute errors in this split</p>
    <div className="actions">{strongest.map(row => <button key={row.id} onClick={() => setRowId(row.id)}>Row {row.id} · {fmt(row.actual - row.prediction)}</button>)}</div>
  </>;
}

function Sensitivity({ dataset, model, frame, row }) {
  const [feature, setFeature] = useState(0);
  const index = Math.min(feature, dataset.features.length - 1);
  const base = row.values[index] ?? model.prep[index].fill;
  const label = model.config.regression ? 'Predicted value' : 'Class probability';
  const domain = extent([...model.trainRows.map(r => r.values[index]), base], .04);
  const samples = steps(...domain, 91).map(x => {
    const values = [...row.values]; values[index] = x;
    return [x, forwardMLP(frame.weights, transform(values, model.prep), model.config).values.at(-1)];
  });
  const series = dataset.classes.map((name, c) => line(name, samples.map(([x, outputs]) =>
    [x, model.config.regression ? predictValue(outputs[c], model.target) : outputs[c]]), c));
  return <>
    <Field label="Vary one input"><Select value={index} set={v => setFeature(+v)} options={dataset.features.map((name, i) => [i, name])}/></Field>
    <SeriesPlot series={series} xLabel={dataset.features[index]} yLabel={label} markerX={base}
      domainY={model.config.regression ? undefined : [0, 1]} yTick={model.config.regression ? undefined : pct}/>
    <p className="help">The vertical marker is the selected example. All other inputs stay at that example’s values.</p>
  </>;
}

export const analysisViews = [
  ['learning','Learning curves'], ['rates','Rate schedule'], ['activation', 'Activation & derivative'],
  ['health','Activation monitor'], ['gradient','Backpropagation'], ['norms','Gradient norms'], ['updates','Batch update'],
  ['matrix','Weight matrix'], ['projection','Hidden projection'], ['sensitivity','Feature sensitivity'], ['surface','Prediction surface'],
];
export { regressionCharts };

export function MlpAnalysis({ view, active, dataset, model, frame, row, layer, node, batch, seek, setRowId, setSelected, setEdge }) {
  const [metric, setMetric] = useState('loss'), [derivative, setDerivative] = useState(false);
  const j = Math.max(0, Math.min(layer - 1, model.sizes.length - 3));
  const hiddenKind = layerActivation(model.config, j);
  const selectedSignal = forwardMLP(frame.weights, row.input, model.config).stages[j].normalized[
    layer === j + 1 ? node : 0
  ];
  const chart = (series, yLabel, xLabel = 'Epoch') => <SeriesPlot series={series} xLabel={xLabel}
    yLabel={yLabel} markerX={frame.epoch} onPick={seek} yTick={yLabel === 'Accuracy' ? pct : undefined}/>;
  switch (view) {
    case 'learning': {
      const selected = model.config.regression && metric === 'accuracy' ? 'loss' : metric;
      return <>
        <Field label="Metric"><Select value={selected} set={setMetric} options={model.config.regression ?
          [['loss','Mean squared error'], ['rmse','RMSE'], ['mae','MAE']] : [['loss','Cross-entropy loss'], ['accuracy','Accuracy']]}/></Field>
        {chart([line('Training', model.history.map(f => [f.epoch, f.train[selected]])),
          ...(model.validationCount ? [line('Validation', model.history.map(f => [f.epoch, f.val[selected]]), 1, { dash: true })] : [])],
        selected === 'accuracy' ? 'Accuracy' : selected === 'loss' ? 'Loss' : selected.toUpperCase())}
      </>;
    }
    case 'rates': return chart([
      line('Planned', steps(1, model.config.epochs, Math.max(2, model.config.epochs)).map(epoch => [epoch, rateAt(model.config, epoch)]), 1),
      line('Used', model.history.slice(1).map(f => [f.epoch, f.gradients.rate]), 0, { dash: true }),
    ], 'Learning rate');
    case 'activation': return <>
      <div className="inline-controls"><label className="check"><input type="checkbox" checked={derivative}
        onChange={e => setDerivative(e.target.checked)}/> Show derivative</label></div>
      <SeriesPlot series={[line(activations[hiddenKind], steps(-6, 6, 121).map(v => [v, derivative ? slope(v, hiddenKind) : activate(v, hiddenKind)]))]}
        xLabel="Input to activation" yLabel={derivative ? 'Derivative' : 'Activation'}
        markerX={Math.abs(selectedSignal) <= 6 ? selectedSignal : undefined}/>
    </>;
    case 'health': {
      const fixed = (model.validationCount ? model.rows.slice(0, model.validationCount) : model.trainRows).slice(0, 150);
      const stages = fixed.map(probe => forwardMLP(frame.weights, probe.input, model.config).stages[j]);
      const inactive = k => stages.filter(s => hiddenKind === 'relu' ? s.normalized[k] <= 0 : Math.abs(slope(s.normalized[k], hiddenKind)) < .02).length / stages.length;
      const label = hiddenKind === 'relu' ? 'Inactive share' : 'Share with slope below 0.02';
      return <><p className="help">{activations[hiddenKind]} · hidden layer {j + 1} · {fixed.length} fixed probes · inference mode</p>
        <SeriesPlot series={[line(label, stages[0].activation.map((_, k) => [k + 1, inactive(k)]))]}
          xLabel="Hidden unit" yLabel={label} yTick={pct} domainY={[0,1]} bars/></>;
    }
    case 'gradient': return <GradientTrace model={model} frame={frame} row={row} layer={layer} node={node}/>;
    case 'norms': {
      const index = Math.max(0, layer - 1);
      return <><p className="help">Layer {index + 1} · mean L2 norm across the batches of each epoch.</p>
        {chart(['before','after'].map((key, i) => line(key === 'before' ? 'Before clipping' : 'After clipping',
          model.history.slice(1).map(f => [f.epoch, f.gradients[key][index]]), i, { dash: Boolean(i) })), 'Gradient norm')}</>;
    }
    case 'updates': return <BatchUpdate model={model} epoch={frame.epoch} batch={batch} layer={layer} node={node} setSelected={setSelected}/>;
    case 'matrix': return <WeightMatrix frame={frame} layer={layer} node={node} setSelected={setSelected} setEdge={setEdge}/>;
    case 'projection': return <Projection dataset={dataset} model={model} frame={frame} row={row}/>;
    case 'sensitivity': return <Sensitivity dataset={dataset} model={model} frame={frame} row={row}/>;
    case 'surface': return <PredictionSurface key={dataset.name} dataset={dataset} model={model} frame={frame} row={row} active={active}/>;
    default: return <RegressionPlots model={model} frame={frame} setRowId={setRowId} view={view}/>;
  }
}
