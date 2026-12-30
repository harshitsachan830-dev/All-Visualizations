import React, { useMemo, useState } from 'react';
import { CameraTools, projector, useCamera } from './camera.jsx';
import { transform } from './data.js';
import { gap, scores } from './model.js';
import { colors, extent, fmt, Legend, sliceValues } from './graphs.jsx';

const view = '0 0 810 452';
const sequence = (from, to, count) => Array.from({ length: count }, (_, i) => from + (to - from) * i / Math.max(1, count - 1));
const short = label => label.length > 23 ? label.slice(0, 21) + '…' : label;

function line(project, a, b, props) {
  const [x1,y1] = project(a), [x2,y2] = project(b);
  return <line x1={x1} y1={y1} x2={x2} y2={y2} {...props}/>;
}
const points = (project, array) => array.map(p => project(p).slice(0, 2).join(',')).join(' ');
const path = (project, array) => points(project, array).split(' ').map((pair, i) => (i ? 'L' : 'M') + pair).join(' ');

export function TrainingDepth({ model, frame, dataset, axis, domain, base, positive, threshold, seek }) {
  const camera = useCamera();
  const xs = useMemo(() => sequence(...domain, 31), [domain]);
  const e = frame.step / model.splitRows.train.length;
  const epochMax = model.last.epoch;
  const epochs = useMemo(() => model.history.filter((record, i) =>
    i % Math.ceil(epochMax / 21) === 0 || record.epoch === epochMax || record.epoch === model.best?.epoch), [model, epochMax]);
  const fixedContext = useMemo(() => xs.map(x => transform(sliceValues(base, [axis], [x]), model.prep)), [xs, axis, base, model.prep]);
  const samplesAt = (weights, epoch) => fixedContext.map((v, i) => [xs[i], epoch, gap(scores(weights, v), positive)]);
  const grid = epochs.map(record => samplesAt(record.weights, record.epoch));
  const current = samplesAt(frame.weights, e);
  const z = extent([...grid.flat().map(p => p[2]), ...current.map(p => p[2]), threshold], .08);
  const project = projector(camera.camera, [domain, [0, epochMax], z]);
  const [x0,x1] = domain;
  const [z0,z1] = z;
  const atProbe = [base[axis], e, gap(scores(frame.weights, transform(base, model.prep)), positive)];
  const facets = grid.slice(1).flatMap((section, i) => section.slice(1).map((point, j) =>
    [grid[i][j], grid[i][j + 1], point, section[j]]));
  facets.sort((a,b) => a.reduce((s,p) => s + project(p)[2], 0) - b.reduce((s,p) => s + project(p)[2], 0));
  const axes = [
    { tip: [x1,0,z0], label: dataset.features[axis], ticks: sequence(x0,x1,5).map(value => [value,0,z0]) },
    { tip: [x0,epochMax,z0], label: 'Training pass', ticks: [...new Set(sequence(0,epochMax,5).map(Math.round))].map(value => [x0,value,z0]) },
    { tip: [x0,0,z1], label: 'Raw score gap', ticks: sequence(z0,z1,5).map(value => [x0,0,value]) },
  ];
  const [px,py] = project(atProbe);
  return <div className="plot-wrap">
    <div className="chart-tools"><Legend items={[
      { label: 'Below threshold', color: 'var(--mesh-low)' }, { label: 'Above threshold', color: 'var(--mesh-high)' },
      { label: 'Current replay slice', color: 'var(--ink)' },
    ]}/><CameraTools controls={camera}/></div>
    <svg className="plot surface" viewBox={view} role="img" aria-label="3D training history surface" {...camera.bindings}>
      <polygon points={points(project,[[x0,0,threshold],[x1,0,threshold],[x1,epochMax,threshold],[x0,epochMax,threshold]])}
        fill="var(--threshold-color)" fillOpacity=".16" stroke="var(--threshold-color)" strokeOpacity=".5"/>
      {axes.map(({ tip, label, ticks }, i) => {
        const [x,y] = project(tip);
        return <g key={label}>{line(project,[x0,0,z0],tip,{ className:'surface-axis' })}
          <text className="surface-label" x={x+7} y={y-9}>{short(label)}</text>
          {ticks.map((tick,j) => {
            const [tx,ty] = project(tick);
            return <g key={j}><circle cx={tx} cy={ty} r="1.9" fill="var(--muted)"/>
              <text className="surface-tick" x={tx-6} y={ty+(i===2?3:12)} textAnchor="end">{fmt(tick[i])}</text></g>;
          })}
        </g>;
      })}
      {facets.map((facet,i) => <polygon key={i} points={points(project,facet)} fill={facet.reduce((s,p) => s+p[2],0)/4 > threshold
        ? 'var(--mesh-high)' : 'var(--mesh-low)'} fillOpacity=".83" stroke="var(--mesh)" strokeWidth=".65"/>)}
      {grid.map((section,i) => <path key={epochs[i].epoch} d={path(project,section)} data-plot-hit className="epoch-ribbon"
        fill="none" stroke="var(--plot-ink)" strokeOpacity=".64" strokeWidth="1.7"
        onClick={() => seek(epochs[i].step)}><title>Jump to epoch {epochs[i].epoch}</title></path>)}
      <path d={path(project,current)} fill="none" stroke="var(--paper)" strokeWidth="5" pointerEvents="none"/>
      <path d={path(project,current)} fill="none" stroke="var(--ink)" strokeWidth="2.7" pointerEvents="none"/>
      <circle className="chart-marker" cx={px} cy={py} r="6"><title>Probe gap {fmt(atProbe[2])} at training pass {fmt(e)}</title></circle>
    </svg>
    <p className="plot-hint">Click an epoch line to replay it. The surface connects saved checkpoints. The bold slice uses the exact current step.</p>
  </div>;
}

const networkStart = { yaw: -.28, pitch: .31, zoom: 1 };

export function NetworkDepth({ dataset, model, frame, values, positive, prediction, feature, setFeature, setPositive }) {
  const camera = useCamera(networkStart);
  const [expanded, setExpanded] = useState(false);
  const inputs = [...transform(values,model.prep),1];
  const labels = [...dataset.features,'Bias'];
  const output = scores(frame.weights,inputs.slice(0,-1));
  const project = projector(camera.camera, [[-1,1],[-1,1],[-1,1]], { x:405, y:213, width:580, height:320 });
  const selectedInputs = [...labels.keys()].sort((a,b) => {
    if (a === feature) return -1;
    if (b === feature) return 1;
    return Math.abs(frame.weights[positive][b]) - Math.abs(frame.weights[positive][a]);
  }).slice(0,expanded ? labels.length : 6).sort((a,b) => a-b);
  const inputNodes = selectedInputs.map((index,i) => ({
    index, p: [-.74, i%2 ? .2 : -.2, selectedInputs.length===1 ? 0 : .86 - 1.72*i/(selectedInputs.length-1)],
  }));
  const outputNodes = dataset.classes.map((_,index) => ({
    index, p:[.75,index%2 ? .26 : -.26,.74 - 1.48*index/Math.max(1,dataset.classes.length-1)],
  }));
  const max = Math.max(1e-8, ...frame.weights.flat().map(Math.abs));
  const edges = inputNodes.flatMap(node => outputNodes.map(other => ({ node, other,
    weight: frame.weights[other.index][node.index], picked: node.index === feature && other.index === positive,
  }))).sort((a,b) => Number(a.picked)-Number(b.picked));
  const activeIndex = Math.min(feature,labels.length-1);
  return <div className="plot-wrap">
    <div className="chart-tools"><Legend items={[
      { label:'Positive weight',color:'var(--mesh-high)' }, { label:'Negative weight',color:'var(--threshold-color)',dash:true },
      { label:'Thicker = larger weight',color:'var(--ink)' },
    ]}/><CameraTools controls={camera}/></div>
    <svg className="plot surface network-plot" viewBox={view} role="img" aria-label="3D Perceptron signal paths" {...camera.bindings}>
      {[-.74,.75].map((x,i) => <polygon key={i} points={points(project,[[x,-.43,-1],[x,.43,-1],[x,.43,1],[x,-.43,1]])}
        fill="var(--mesh-high)" fillOpacity=".05" stroke="var(--grid)"/>)}
      <text className="network-heading" x={project([-.74,0,1])[0]} y="36" textAnchor="middle">Prepared inputs</text>
      <text className="network-heading" x={project([.75,0,1])[0]} y="36" textAnchor="middle">Class scores</text>
      {edges.map(({ node, other, weight, picked }) => line(project,node.p,other.p,{
        key:node.index+':'+other.index, 'data-plot-hit':'', className:'network-edge',
        stroke:weight===0 ? 'var(--muted)' : weight>0 ? 'var(--mesh-high)' : 'var(--threshold-color)',
        strokeWidth:(picked ? 2.4 : 1.1)+4*Math.abs(weight)/max,
        strokeOpacity:picked ? 1 : other.index===positive ? .68 : .35,
        strokeDasharray:weight<=0 ? '5 5' : undefined, onClick:() => { setFeature(node.index); setPositive(other.index); },
      }))}
      {inputNodes.map(({ p,index }) => {
        const [x,y] = project(p);
        return <g key={index} data-plot-hit className="svg-point" onClick={() => setFeature(index)}>
          <circle cx={x} cy={y} r={index===feature ? 10 : 7} fill={index===feature ? 'var(--accent)' : 'var(--paper)'} stroke="var(--accent)" strokeWidth="2"/>
          <text className="surface-label" x={x-15} y={y+4} textAnchor="end">{short(labels[index])} · {fmt(inputs[index])}</text>
          <title>{labels[index]}: {fmt(inputs[index])}</title></g>;
      })}
      {outputNodes.map(({ p,index }) => {
        const [x,y] = project(p);
        return <g key={index} data-plot-hit className="svg-point" onClick={() => setPositive(index)}>
          {index===positive && <circle cx={x} cy={y} r="13" fill="none" stroke="var(--ink)" strokeWidth="1.5"/>}
          <circle cx={x} cy={y} r="8" fill={index===prediction ? colors[index] : 'var(--paper)'} stroke={colors[index]} strokeWidth="2"/>
          <text className="surface-label" x={x+17} y={y+4}>{short(dataset.classes[index])} · {fmt(output[index])}</text>
          <title>{dataset.classes[index]}: {fmt(output[index])}{index===prediction ? ' · predicted class' : ''}</title></g>;
      })}
    </svg>
    <div className="plot-hint network-footer"><span>{labels[activeIndex]} → {dataset.classes[positive]} · weight {fmt(frame.weights[positive][activeIndex])}
      {' · contribution '}{fmt(frame.weights[positive][activeIndex]*inputs[activeIndex])}</span>
      {labels.length > 6 && <button type="button" aria-pressed={expanded} onClick={() => setExpanded(v=>!v)}>{expanded ? 'Show six inputs' : 'Show all inputs'}</button>}</div>
  </div>;
}
