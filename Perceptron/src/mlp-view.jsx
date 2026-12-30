import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Boxes, PanelTop, Pause, Play, RotateCcw } from 'lucide-react';
import { CameraTools, projector, useCamera } from './camera.jsx';
import { generate } from './data.js';
import { fmt, pct } from './graphs.jsx';
import { evaluateMlpTest, forwardMLP, inspectBatch, mlpDefaults, predictValue, regressionDemo } from './mlp.js';
import { analysisViews, MlpAnalysis, regressionCharts } from './mlp-analysis.jsx';
import { MlpSettings, presets } from './mlp-settings.jsx';
import { Card, Field, RangeField, Select } from './panels.jsx';
import { defaults } from './model.js';
import { useMlpTraining } from './use-mlp-training.js';

const xor = generate('xor', 120, .06, 18);
const start = { yaw: -.27, pitch: .35, zoom: 1 };
const sine = regressionDemo();
const initial = { ...mlpDefaults, hidden: presets.layered, layerActivations: [],
  rate: .035, epochs: 65, activation: 'tanh', seed: 17, source: 'xor' };
const colors = ['var(--network-input)','var(--network-first)','var(--network-second)','var(--network-third)','var(--network-output)'];
const nameFor = (layers, index) => index === 0 ? 'Inputs' : index === layers.length - 1 ? 'Outputs' : 'Hidden ' + index;
const labelFor = (dataset, sizes, layer, node) => layer === 0 ? dataset.features[node] : layer === sizes.length - 1
  ? dataset.classes[node] : 'Neuron ' + (node+1);

function NetworkScene({ sizes, weights, activations, selected, select, threshold, flat, camera, predicted, pinned, pin, residual }) {
  const ends = sizes.length-1;
  const layerColor = layer => colors[layer === ends ? 4 : layer === 0 ? 0 : 1 + (layer - 1) % 3];
  const space = projector(camera.camera,[[-1,1],[-1,1],[-1,1]],{ x:450,y:217,width:641,height:305 });
  const spread = (layer, i) => {
    const count = sizes[layer], cols = count > 4 ? 2 : 1, rowCount = Math.ceil(count/cols);
    return [1.72*layer/ends-.86, cols === 1 ? 0 : i%2 ? .42 : -.42,
      rowCount === 1 ? 0 : .81-1.62*Math.floor(i/cols)/(rowCount-1)];
  };
  const project = (layer,i) => flat
    ? [112 + layer*676/ends, 70 + (308*(i+1))/(sizes[layer]+1),0]
    : space(spread(layer,i));
  const layerX = layer => 1.72*layer/ends-.86;
  const panel = layer => [[layerX(layer),-.62,1],[layerX(layer),.62,1],[layerX(layer),.62,-1],[layerX(layer),-.62,-1]]
    .map(p=>space(p).slice(0,2).join(',')).join(' ');
  const edges = weights.flatMap((layer,index)=> layer.flatMap((row,target)=>row.slice(0,-1).map((weight,source)=> ({
    index,source,target,weight,
    active: (selected.layer===index && selected.node===source) || (selected.layer===index+1 && selected.node===target),
  }))));
  const maximum = Math.max(.000001,...edges.map(e=>Math.abs(e.weight)));
  const isPinned = edge => pinned?.index === edge.index && pinned.source === edge.source && pinned.target === edge.target;
  const skips = residual ? sizes.flatMap((size, layer) => layer > 1 && layer < ends && size === sizes[layer - 1]
    ? Array.from({ length: size }, (_, node) => ({ layer, node })) : []) : [];
  const visible = edges.filter(e=>isPinned(e) || e.active || Math.abs(e.weight)/maximum*100>=threshold)
    .sort((a,b)=>Number(a.active) - Number(b.active) + 2 * (Number(isPinned(a)) - Number(isPinned(b))));
  const nodes = sizes.flatMap((size, layer)=>Array.from({length:size},(_,node)=>({layer,node,p:project(layer,node)})))
    .sort((a,b)=>a.p[2]-b.p[2]);
  return <>
    <svg className={'mlp-scene'+(flat?'':' surface')} viewBox="0 0 900 445" role="img"
      aria-label={flat?'Flat multi-layer perceptron with inputs, hidden layers and outputs':'Interactive 3D multi-layer perceptron with inputs, hidden layers and outputs'}
      {...(!flat ? camera.bindings : {})}>
      {sizes.map((_,i)=>flat
        ? <line key={i} x1={112+i*676/ends} x2={112+i*676/ends} y1="70" y2="388" stroke="var(--plot-grid)" strokeDasharray="4 5"/>
        : <polygon key={i} points={panel(i)} fill={layerColor(i)} fillOpacity=".075" stroke={layerColor(i)} strokeOpacity=".65" strokeWidth="1.3"/>)}
      {skips.map(({ layer, node }) => {
        const [x1, y1] = project(layer - 1, node), [x2, y2] = project(layer, node);
        return <path key={layer + ':' + node} d={`M${x1},${y1} Q${(x1+x2)/2},${(y1+y2)/2 - 24} ${x2},${y2}`}
          fill="none" stroke="var(--plot-ink)" strokeWidth="1.3" strokeDasharray="2 5" pointerEvents="none"/>;
      })}
      {visible.map(({index,source,target,weight,active})=>{
        const [x1,y1]=project(index,source),[x2,y2]=project(index+1,target);
        const strength=Math.abs(weight)/maximum, picked = isPinned({ index, source, target });
        return <line key={index+':'+source+':'+target} x1={x1} y1={y1} x2={x2} y2={y2}
          stroke={weight>=0?'var(--network-positive)':'var(--network-negative)'}
          strokeOpacity={active || picked ? 1 : .36+.35*strength} strokeDasharray={weight<0?'5 4':undefined}
          strokeWidth={(picked ? 5 : active ? 2.25 : .9) + 2.6 * strength}
          data-plot-hit className="network-edge" onClick={()=>pin({ index, source, target })}>
          <title>Weight {fmt(weight)} · click to pin</title>
        </line>;
      })}
      {nodes.map(({layer,node,p:[x,y]})=>{
        const value=activations[layer][node], focus=selected.layer===layer&&selected.node===node;
        const output=layer===ends, radius=Math.min(11, 108 / sizes[layer])+Math.min(1,Math.abs(value))*(output?6:3);
        const color=layerColor(layer);
        return <g key={layer+':'+node} data-plot-hit className="svg-point" onClick={()=>select({layer,node})}>
          <circle cx={x} cy={y} r={radius+4} fill="transparent"/>
          {(focus || (output&&node===predicted)) && <circle cx={x} cy={y} r={radius+4} fill="none" stroke="var(--plot-ink)" strokeWidth={focus?2.5:1.6}
            strokeDasharray={focus?undefined:'3 3'}/>}
          <circle cx={x} cy={y} r={radius} fill="var(--plot-bg)" stroke={color} strokeWidth="2.2"/>
          <circle cx={x} cy={y} r={radius-1} fill={color} fillOpacity={.24+.76*Math.min(1,Math.abs(value))}/>
          <circle cx={x} cy={y} r={Math.min(8.5, radius - 1)} fill="var(--plot-bg)"/>
          <text x={x} y={y+4.3} textAnchor="middle" className="mlp-node-index" pointerEvents="none">{node+1}</text>
          <title>{nameFor(sizes,layer)} · unit {node+1} · {fmt(value)}</title>
        </g>;
      })}
    </svg>
    <div className="mlp-key"><span><i/> Positive weight</span><span><i className="negative"/> Negative weight</span><span>Colored ring = activation magnitude</span>
      {skips.length > 0 && <span>Dotted arcs = skip connections</span>}
      <span>{visible.length} of {edges.length} links</span></div>
  </>;
}

export function MlpStudio({ dataset: studioDataset, cfg, active }) {
  const [draft, setDraft] = useState(initial);
  const [customRegression, setRegression] = useState(null);
  const [epoch, setEpoch] = useState(null), [rowId, setRowId] = useState('');
  const [selected, setSelected] = useState({ layer: 1, node: 0 }), [edge, setEdge] = useState(null);
  const [cutoff, setCutoff] = useState(42), [flat, setFlat] = useState(false);
  const [playing, setPlaying] = useState(false), [view, setView] = useState('network');
  const [batch, setBatch] = useState(1), [batchReplay, setBatchReplay] = useState(false);
  const [testReports, setTestReports] = useState([]);
  const camera = useCamera(start, active && view === 'network');
  const request = useRef({ dataset: xor, split: defaults, settings: initial });
  const { result, error, progress, train, cancel } = useMlpTraining(request);
  const { model, dataset, settings: run } = result ?? {};
  const last = model?.history.length - 1;
  const frame = model?.history[Math.min(epoch ?? model.best.epoch, last)];
  const seek = value => { setPlaying(false); setEpoch(Math.min(value, last)); setBatch(1); setBatchReplay(false); };
  const batchIndex = Math.min(batch, model?.batches ?? 1);
  const update = useMemo(() => batchReplay && frame?.epoch > 0 ? inspectBatch(model, frame.epoch, batchIndex) : null,
    [batchReplay, model, frame, batchIndex]);
  useEffect(() => {
    if (!active) { setPlaying(false); return; }
    if (!playing || !frame) return;
    if (frame.epoch >= last) { setPlaying(false); return; }
    const timer = setTimeout(() => setEpoch(frame.epoch + 1), 205);
    return () => clearTimeout(timer);
  }, [active, playing, frame, last]);
  useEffect(() => {
    if (!result) return;
    setEpoch(null); setRowId(''); setBatch(1); setBatchReplay(false);
    setEdge(null); setSelected({ layer: 1, node: 0 });
  }, [result]);
  const nextData = draft.source === 'xor' ? xor : draft.source === 'sine' ? sine :
    draft.source === 'regression' ? customRegression : studioDataset;
  const split = draft.source === 'studio' ? cfg : defaults;
  const splitKeys = ['split', 'splitSeed', 'validation', 'test', 'scaling', 'impute'];
  const pending = Boolean(result && (run !== draft || dataset !== nextData ||
    splitKeys.some(key => split[key] !== result.split[key])));
  const apply = () => {
    setPlaying(false);
    train({ dataset: nextData, split, settings: draft });
  };
  const settings = <MlpSettings {...{ draft, setDraft, pending, apply, error, setRegression, progress, cancel }}
    regression={customRegression}/>;
  if (!model) return settings;
  const row = model.rows.find(record => record.id === rowId) ?? model.rows[0];
  const frameWeights = update?.after ?? frame.weights;
  const { values, signals } = forwardMLP(frameWeights, row.input, model.config);
  const output = values.at(-1), predicted = dataset.regression ? null : output.indexOf(Math.max(...output));
  const layer = Math.min(selected.layer, values.length - 1), node = Math.min(selected.node, values[layer].length - 1);
  const weights = layer ? frameWeights[layer - 1][node] : [];
  const options = [['network', 'Network architecture'], ...analysisViews, ...(dataset.regression ? regressionCharts : [])];
  const shown = options.some(([key]) => key === view) ? view : 'network';
  const pinnedWeight = edge && frameWeights[edge.index]?.[edge.target]?.[edge.source];
  const title = options.find(([key]) => key === shown)[1];
  const pin = item => { setEdge(item); setSelected({ layer: item.index + 1, node: item.target }); };
  const replayBatch = direction => {
    let nextEpoch = frame.epoch, nextBatch = batchReplay ? batchIndex + direction : direction > 0 ? 1 : model.batches;
    if (!nextEpoch) nextEpoch = 1;
    if (nextBatch > model.batches && nextEpoch < last) { nextEpoch++; nextBatch = 1; }
    if (nextBatch < 1 && nextEpoch > 1) { nextEpoch--; nextBatch = model.batches; }
    setPlaying(false); setEpoch(nextEpoch); setBatch(Math.max(1, Math.min(model.batches, nextBatch))); setBatchReplay(true);
  };
  const frozenTest = testReports.find(report => report.dataset === dataset &&
    ['split', 'splitSeed', 'validation', 'test'].every(key => report.split[key] === result.split[key]));
  const outputValue = v => dataset.regression ? fmt(predictValue(v, model.target)) : pct(v);
  const activeMetrics = model.validationCount ? frame.val : frame.train;
  return <div className="mlp-workspace">
    <Card className="mlp-card" title={title}
      note={shown === 'network' ? 'Select a node to inspect it, or click a connection to pin its weight.' : undefined}
      actions={<Field label="MLP visualization"><Select value={shown} set={value => { setView(value); setBatchReplay(false); }} options={options}/></Field>}>
      <div className="mlp-layers" aria-label="Network layers">
        {model.sizes.map((size, i) => <button type="button" key={i} aria-pressed={layer === i}
          onClick={() => setSelected({ layer: i, node: 0 })}
          style={{ '--layer-color': colors[i === model.sizes.length - 1 ? 4 : i ? 1 + (i - 1) % 3 : 0] }}>
          <i/>{nameFor(model.sizes, i)} <strong>{size}</strong></button>)}
      </div>
      <div className="mlp-scrub">
        <RangeField label="Training epoch" value={frame.epoch} min={0} max={last} set={seek}/>
        <div className="actions">
          <button onClick={() => {
            if (!playing && frame.epoch === last) setEpoch(0);
            setBatchReplay(false); setPlaying(!playing);
          }}>{playing ? <Pause size={15}/> : <Play size={15}/>} {playing ? 'Pause replay' : 'Play replay'}</button>
          <button onClick={() => seek(model.best.epoch)}><RotateCcw size={15}/> Best epoch</button>
        </div>
        {shown === 'network' && <RangeField label="Hide weak links below" value={cutoff} min={0} max={100} set={setCutoff} display={v => v + '%'}/>}
      </div>
      {shown === 'network' ? <>
        <div className="mlp-stage">
          <div className="mlp-stage-bar">
            <div className="segmented" role="group" aria-label="Network projection">
              <button aria-pressed={!flat} onClick={() => setFlat(false)}><Boxes size={15}/> 3D orbit</button>
              <button aria-pressed={flat} onClick={() => { setFlat(true); camera.reset(); }}><PanelTop size={15}/> Flat view</button>
            </div>
            {!flat && <CameraTools controls={camera}/>}
          </div>
          <NetworkScene sizes={model.sizes} weights={frameWeights} activations={values} selected={{ layer, node }} select={setSelected}
            threshold={cutoff} flat={flat} camera={camera} predicted={predicted} pinned={edge} pin={pin} residual={run.residual}/>
        </div>
        <div className="actions mlp-batch-controls">
          <button onClick={() => seek(0)}>Reset replay</button>
          <button onClick={() => seek(last)}>Last epoch</button>
          <button disabled={frame.epoch === 0 || (frame.epoch === 1 && batchReplay && batchIndex === 1)}
            onClick={() => replayBatch(-1)}>Previous batch</button>
          <button disabled={!last || (frame.epoch === last && batchReplay && batchIndex === model.batches)}
            onClick={() => replayBatch(1)}>Next batch</button>
          <span className="help">{update ? 'After batch ' + batchIndex + ' of ' + model.batches : 'Epoch checkpoint'} · {frame.epoch}</span>
        </div>
      </> : <>
        {shown === 'updates' && frame.epoch > 0 && <RangeField label="Batch within epoch" min={1} max={model.batches}
          value={batchIndex} set={v => { setBatch(v); setBatchReplay(false); }}/>}
        <MlpAnalysis active={active} view={shown} dataset={dataset} model={model} frame={frame} row={row} layer={layer} node={node}
          batch={batchIndex} {...{ seek, setRowId, setSelected, setEdge }}/>
      </>}
    </Card>
    <aside className="mlp-rail">
      <Card title="Sample outcome">
        <Field label="Example"><Select value={row.id} set={setRowId}
          options={model.rows.map(r => [r.id, r.id + ' · ' + r.split + ' · ' + (dataset.regression ? fmt(r.actual) : dataset.classes[r.label])])}/></Field>
        <div className="mlp-prediction"><small>Predicted</small>
          <strong>{dataset.regression ? outputValue(output[0]) : dataset.classes[predicted]}</strong>
          <span>{dataset.regression ? 'Actual ' + fmt(row.actual) : pct(output[predicted]) + ' softmax · actual ' + dataset.classes[row.label]}</span>
        </div>
        <p className="help">{model.validationCount ? 'Validation' : 'Training'} {dataset.regression ? 'RMSE ' + fmt(activeMetrics.rmse) :
          'accuracy ' + pct(activeMetrics.accuracy)} · {model.validationCount || model.trainingCount} rows{update ? ' · epoch checkpoint metric' : ''}</p>
        <p className="help">{model.reason}. {frame.weights.reduce((n, group) => n + group.length * group[0].length, 0)} trainable parameters.</p>
      </Card>
      <Card title="Node details">
        <div className="rail-controls">
          <Field label="Layer"><Select value={layer} set={v => setSelected({ layer: +v, node: 0 })}
            options={model.sizes.map((_, i) => [i, nameFor(model.sizes, i)])}/></Field>
          <Field label="Unit"><Select value={node} set={v => setSelected({ layer, node: +v })}
            options={values[layer].map((_, i) => [i, labelFor(dataset, model.sizes, layer, i)])}/></Field>
        </div>
        <dl className="probe-metrics"><div><dt>{layer === 0 ? 'Prepared value' : layer === values.length - 1 ? 'Output' : 'Activation'}</dt>
          <dd>{layer === values.length - 1 ? outputValue(values[layer][node]) : fmt(values[layer][node])}</dd></div>
          <div><dt>{layer ? 'Weighted sum' : 'Raw value'}</dt><dd>{fmt(layer ? signals[layer - 1][node] : row.values[node])}</dd></div></dl>
        {Number.isFinite(pinnedWeight) && <div className="actions">
          <span className="help">Pinned weight {fmt(pinnedWeight)} · layer {edge.index + 1}, {edge.source + 1} → {edge.target + 1}</span>
          <button onClick={() => setEdge(null)}>Unpin</button>
        </div>}
        {layer > 0 && <details className="probe-editor"><summary>Incoming weights</summary>
          <div className="table-wrap"><table><thead><tr><th>From</th><th>Weight</th><th>Contribution</th></tr></thead>
            <tbody>{weights.map((w, i) => <tr key={i}><td>{i === weights.length - 1 ? 'Bias' :
              <button onClick={() => pin({ index: layer - 1, source: i, target: node })}>{labelFor(dataset, model.sizes, layer - 1, i)}</button>}</td>
              <td>{fmt(w)}</td><td>{fmt(w * (values[layer - 1][i] ?? 1))}</td></tr>)}</tbody></table></div>
        </details>}
      </Card>
      <Card title="Final test" note={frozenTest ? 'Frozen report from the selected checkpoint.' :
        'Finish tuning on validation, then evaluate the selected epoch once on held-out rows.'}>
        {frozenTest ? <p role="status" className="help">Epoch {frozenTest.epoch} · {frozenTest.count} rows ·
          {dataset.regression ? ' RMSE ' + fmt(frozenTest.metric) : ' accuracy ' + pct(frozenTest.metric)}</p> :
          <button disabled={!model.test.length || Boolean(update || progress)}
            onClick={() => {
              setPlaying(false);
              const metrics = evaluateMlpTest(model, frame);
              setTestReports(current => [...current, { dataset, split: result.split, epoch: frame.epoch, count: model.test.length,
                metric: dataset.regression ? metrics.rmse : metrics.accuracy }]);
            }}>Freeze epoch and evaluate test</button>}
        {!model.test.length && <p className="help">This dataset split has no held-out test rows.</p>}
        {update && !frozenTest && <p className="help">Select an epoch checkpoint to evaluate the test.</p>}
      </Card>
      {settings}
    </aside>
  </div>;
}
