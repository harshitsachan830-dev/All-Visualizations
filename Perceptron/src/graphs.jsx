import React, { useId, useMemo, useRef, useState } from 'react';
import { decide, decisionWeights, gap, rawScores } from './model.js';
import { CameraTools, projector, useCamera } from './camera.jsx';

export const colors = Array.from({ length: 8 }, (_, index) => 'var(--class-' + index + ')');
export const pct = v => Number.isFinite(v) ? (v * 100).toFixed(1) + '%' : '—';
export const fmt = v => Number.isFinite(v) ? (Math.abs(v) >= 10000 || (v !== 0 && Math.abs(v) < .001))
  ? v.toExponential(2) : Number(v.toFixed(3)).toString() : '—';

export function extent(values, padding = .08) {
  const valid = values.filter(Number.isFinite);
  if (!valid.length) return [-1, 1];
  const [min, max] = valid.reduce(([lo, hi], v) => [Math.min(lo, v), Math.max(hi, v)], [Infinity, -Infinity]);
  const pad = min === max ? Math.max(1, Math.abs(min) * .08) : (max - min) * padding;
  return [min - pad, max + pad];
}

const ticks = ([min, max]) => Array.from({ length: 6 }, (_, i) => min + i * (max - min) / 5);
const range = ([min, max], count) => Array.from({ length: count }, (_, i) => min + i * (max - min) / (count - 1));
const rect = { left: 76, top: 22, right: 786, bottom: 385 };
const view = '0 0 810 452';
const projectX = (value, domain) => rect.left + (value - domain[0]) / (domain[1] - domain[0]) * (rect.right - rect.left);
const projectY = (value, domain) => rect.bottom - (value - domain[0]) / (domain[1] - domain[0]) * (rect.bottom - rect.top);

function Axes({ x, y, xLabel, yLabel, yTick = fmt }) {
  return <g className="axes" aria-hidden="true">
    {ticks(x).map((v, i) => <g key={i}>
      <line x1={projectX(v, x)} x2={projectX(v, x)} y1={rect.top} y2={rect.bottom}/>
      <text x={projectX(v, x)} y={rect.bottom + 20} textAnchor="middle">{fmt(v)}</text>
    </g>)}
    {ticks(y).map((v, i) => <g key={i}>
      <line x1={rect.left} x2={rect.right} y1={projectY(v, y)} y2={projectY(v, y)}/>
      <text x={rect.left - 9} y={projectY(v, y) + 4} textAnchor="end">{yTick(v)}</text>
    </g>)}
    <text className="axis-title" x={(rect.left + rect.right) / 2} y={439} textAnchor="middle">{xLabel}</text>
    <text className="axis-title" x={17} y={204} transform="rotate(-90 17 204)" textAnchor="middle">{yLabel}</text>
  </g>;
}

export function Legend({ items }) {
  return <div className="legend">{items.map(({ label, color, dash }, i) => <span key={i}>
    <i style={{ borderColor: color, borderTopStyle: dash ? 'dashed' : 'solid' }}/>{label}
  </span>)}</div>;
}

export function SeriesPlot({ series, xLabel, yLabel, domainX, domainY, markerX, markerPoints = [],
  onPick, yTick, label, bars = false }) {
  const id = useId();
  const all = series.flatMap(series => series.data.flatMap(point => Number.isFinite(point[1]) ? [point] : []));
  const x = domainX ?? extent(all.map(point => point[0]), 0);
  const y = domainY ?? extent([...all.map(point => point[1]), ...(bars ? [0] : [])]);
  const xp = v => projectX(v, x), yp = v => projectY(v, y);
  const positions = bars ? [...new Set(all.map(point => point[0]))].sort((a,b) => a-b) : [];
  const barWidth = positions.length > 1 ? Math.min(54, .8 * positions.slice(1)
    .reduce((best, value, i) => Math.min(best, xp(value) - xp(positions[i])), Infinity)) : 42;
  const handlePick = e => {
    const svg = e.currentTarget, p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
    if (p.x < rect.left || p.x > rect.right || p.y < rect.top || p.y > rect.bottom) return;
    const value = x[0] + (p.x - rect.left) / (rect.right - rect.left) * (x[1] - x[0]);
    if (all.length) onPick(all.reduce((a, b) => Math.abs(b[0] - value) < Math.abs(a[0] - value) ? b : a)[0]);
  };
  return <div className="plot-wrap">
    <Legend items={series.map((s, i) => ({ ...s, color: s.color ?? colors[i % colors.length] }))}/>
    <svg className={'plot' + (onPick ? ' clickable' : '')} viewBox={view} role="img" aria-label={label ?? yLabel + ' by ' + xLabel}
      onClick={onPick ? handlePick : undefined}>
      <defs><clipPath id={id}><rect x={rect.left} y={rect.top} width={rect.right - rect.left} height={rect.bottom - rect.top}/></clipPath></defs>
      <Axes x={x} y={y} xLabel={xLabel} yLabel={yLabel} yTick={yTick}/>
      <g clipPath={'url(#' + id + ')'}>
        {series.map(({ data, color = colors[0], label, dash, dots, scatter, faded }, j) => {
          let continuous = false;
          const paths = data.map(([a, b]) => {
            if (!Number.isFinite(b)) { continuous = false; return ''; }
            const command = continuous ? 'L' : 'M';
            continuous = true;
            return command + xp(a) + ',' + yp(b);
          }).join(' ');
          return <g key={j}>
            {bars ? data.filter(point => Number.isFinite(point[1])).map(([a, b], i) =>
              <rect key={i} x={xp(a) - barWidth / 2} y={Math.min(yp(b), yp(0))} width={barWidth}
                height={Math.abs(yp(b) - yp(0))} fill={color} fillOpacity={.88}><title>{label}: {fmt(a)} · {fmt(b)}</title></rect>)
              : !scatter && <path d={paths} fill="none" stroke={color} strokeWidth="3.1" strokeDasharray={dash ? '7 5' : undefined}/>}
            {!bars && (scatter || dots || data.length < 4) && data.filter(point => Number.isFinite(point[1])).map(([a, b], i) =>
              <circle key={i} cx={xp(a)} cy={yp(b)} r="3.6" fill={color} fillOpacity={faded ? .3 : 1}><title>{label}: {fmt(a)} · {fmt(b)}</title></circle>)}
          </g>;
        })}
        {Number.isFinite(markerX) && <line x1={xp(markerX)} x2={xp(markerX)} y1={rect.top} y2={rect.bottom}
          stroke="var(--ink)" strokeWidth="1.5" strokeDasharray="4 5"/>}
        {markerPoints.map(({ x, y, label }, i) => <circle key={i} cx={xp(x)} cy={yp(y)} r="5.4"
          className="chart-marker"><title>{label}</title></circle>)}
      </g>
    </svg>
  </div>;
}

function clip(polygon, signed) {
  const result = [];
  polygon.forEach((point, i) => {
    const prev = polygon[(i + polygon.length - 1) % polygon.length];
    const a = signed(prev), b = signed(point);
    if ((a >= 0) !== (b >= 0)) {
      const ratio = a / (a - b);
      result.push(prev.map((value, axis) => value + (point[axis] - value) * ratio));
    }
    if (b >= 0) result.push(point);
  });
  return result;
}

export function sliceValues(base, axes, coords) {
  const values = [...base];
  axes.forEach((axis, i) => { values[axis] = coords[i]; });
  return values;
}

// Each class wins where its affine score exceeds every competitor. Clip those half-planes exactly.
export function regions(weights, prep, positive, threshold, base, axes, domains) {
  const [a, b] = axes;
  const [[x0, x1], [y0, y1]] = domains;
  const raw = decisionWeights(weights, prep, positive, threshold);
  const coefficients = raw.map(row => [row[a], row[b], row.at(-1) +
    base.reduce((sum, value, i) => i === a || i === b ? sum : sum + value * row[i], 0)]);
  const differences = (one, two) => one.map((value, i) => value - two[i]);
  const score = ([a, b, c], [x, y]) => a * x + b * y + c;
  const initial = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  const polygons = coefficients.map((row, c) => coefficients.reduce((polygon, other, k) => {
    if (k === c) return polygon;
    const delta = differences(row, other);
    if (delta[0] === 0 && delta[1] === 0) return delta[2] > 0 || (delta[2] === 0 && c < k) ? polygon : [];
    return clip(polygon, p => score(delta, p));
  }, initial));
  const edges = [];
  polygons.forEach((poly, c) => {
    poly.forEach((point, i) => {
      const next = poly[(i + 1) % poly.length];
      if (Math.hypot(point[0] - next[0], point[1] - next[1]) < 1e-9) return;
      const sharesCompetitor = coefficients.some((other, k) => {
        if (k === c || !polygons[k].length) return false;
        const delta = differences(coefficients[c], other);
        const norm = Math.hypot(delta[0], delta[1]);
        return norm > 0 && Math.abs(score(delta, point)) / norm < 1e-7 && Math.abs(score(delta, next)) / norm < 1e-7;
      });
      if (sharesCompetitor) edges.push([point, next]);
    });
  });
  return { polygons, edges };
}

export function glyph(label, x, y, props = {}, size = 5) {
  const shape = label % 4;
  if (shape === 0) return <circle cx={x} cy={y} r={size} {...props}/>;
  if (shape === 1) return <path d={'M' + x + ',' + (y - size - 1) + ' l' + size + ',' + (size * 2) + ' h-' + (size * 2) + ' Z'} {...props}/>;
  if (shape === 2) return <rect x={x - size} y={y - size} width={size * 2} height={size * 2} rx="1" {...props}/>;
  return <path d={'M' + x + ',' + (y - size - 1) + ' l' + (size + 1) + ',' + (size + 1) + ' l-' + (size + 1) + ',' +
    (size + 1) + ' l-' + (size + 1) + ',-' + (size + 1) + ' Z'} {...props}/>;
}

export function ClassLegend({ classes, extras = [] }) {
  return <div className="legend">{classes.map((label, i) => <span key={label}>
    <svg width="17" height="17" viewBox="0 0 17 17" aria-hidden="true">{glyph(i, 8.5, 8.5, { fill: colors[i] })}</svg>{label}
  </span>)}{extras.map(label => <span key={label} className="legend-note">{label}</span>)}</div>;
}

export function BoundaryPlot({ frame, model, axes, domains, base, positive, threshold, rows,
  selected, probe, select, setProbe, sandbox, add, move, featureNames, classes, showRegions = true }) {
  const id = useId(), drag = useRef(null);
  const [dragging, setDragging] = useState(null);
  const [a, b] = axes, [x, y] = domains;
  const xp = value => projectX(value, x), yp = value => projectY(value, y);
  const current = regions(frame.weights, model.prep, positive, threshold, base, axes, domains);
  const previous = frame.previous && regions(frame.previous, model.prep, positive, threshold, base, axes, domains);
  const toData = e => {
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(e.currentTarget.getScreenCTM().inverse());
    if (p.x < rect.left || p.x > rect.right || p.y < rect.top || p.y > rect.bottom) return null;
    return [x[0] + (p.x - rect.left) / (rect.right - rect.left) * (x[1] - x[0]),
      y[0] + (rect.bottom - p.y) / (rect.bottom - rect.top) * (y[1] - y[0])];
  };
  const segment = ([[ax, ay], [bx, by]], props) => <line x1={xp(ax)} y1={yp(ay)} x2={xp(bx)} y2={yp(by)} {...props}/>;
  const pointerDown = e => {
    const p = toData(e);
    if (!p) return;
    const row = e.target.closest('[data-sample]')?.getAttribute('data-sample');
    drag.current = { row, origin: [e.clientX, e.clientY], moved: false };
    if (sandbox) e.currentTarget.setPointerCapture(e.pointerId);
  };
  const pointerMove = e => {
    if (!sandbox || !drag.current?.row || Math.hypot(e.clientX - drag.current.origin[0], e.clientY - drag.current.origin[1]) < 5) return;
    const p = toData(e);
    if (p) { drag.current.moved = true; setDragging({ id: drag.current.row, p }); }
  };
  const pointerUp = e => {
    if (!drag.current) return;
    const { row, moved } = drag.current, p = toData(e);
    drag.current = null;
    setDragging(null);
    if (row && moved && p) move?.(row, p);
    else if (row) select(row);
    else if (p) sandbox ? add(p) : setProbe(p);
  };
  return <div className="plot-wrap">
    <ClassLegend classes={classes} extras={['Ring = selected or incorrect', 'Dashed = previous boundary']}/>
    <svg className={'plot clickable' + (sandbox ? ' sandbox-plot' : '')} viewBox={view} role="img" aria-label="2D decision regions and data points"
      onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={pointerUp} onPointerCancel={() => { drag.current = null; setDragging(null); }}>
      <defs><clipPath id={id}><rect x={rect.left} y={rect.top} width={rect.right - rect.left} height={rect.bottom - rect.top}/></clipPath></defs>
      <g clipPath={'url(#' + id + ')'}>{showRegions && current.polygons.map((poly, i) =>
        <polygon key={i} points={poly.map(([x, y]) => xp(x) + ',' + yp(y)).join(' ')} fill={colors[i]} opacity=".11"/>)}</g>
      <Axes x={x} y={y} xLabel={featureNames[a]} yLabel={featureNames[b]}/>
      <g clipPath={'url(#' + id + ')'}>
        {showRegions && previous?.edges.map((edge, i) => segment(edge, { key: i, stroke: 'var(--previous-boundary)', strokeDasharray: '6 6', strokeWidth: 2.2 }))}
        {showRegions && current.edges.map((edge, i) => segment(edge, { key: i, stroke: 'var(--plot-ink)', strokeWidth: 2.9 }))}
        {rows.map(row => {
          const values = row.values.map((v, i) => v ?? model.prep[i].fill);
          const [xV, yV] = dragging?.id === row.id ? dragging.p : [values[a], values[b]];
          const px = xp(xV), py = yp(yV), chosen = selected === row.id;
          const pred = decide(rawScores(frame.weights, values, model.prep), positive, threshold);
          return <g key={row.id} data-sample={row.id}>
            {(chosen || pred !== row.label) && showRegions && <circle cx={px} cy={py} r={chosen ? 10 : 8}
              fill="none" stroke={chosen ? 'var(--plot-ink)' : 'var(--error-ring)'} strokeWidth="2" strokeDasharray={chosen ? undefined : '3 2'}/>}
            {glyph(row.label, px, py, { fill: colors[row.label], stroke: 'var(--plot-bg)', strokeWidth: 1.25 }, chosen ? 6 : 4.8)}
            <title>{row.id} · actual {classes[row.label]} · predicted {classes[pred]}</title>
          </g>;
        })}
        {showRegions && probe && <circle cx={xp(probe[a])} cy={yp(probe[b])} r="6" className="chart-marker"><title>Prediction probe</title></circle>}
      </g>
    </svg>
  </div>;
}

export function SurfacePlot({ frame, model, axes, domains, base, positive, threshold, rows, probe,
  selected, select, features, classes, cloud = false, filter = 'all', sliceBand = null }) {
  const camera = useCamera();
  const [a, b, c] = axes, [xd, yd, cd] = domains;
  const raw = useMemo(() => {
    const rawGap = (x, y) => gap(rawScores(frame.weights, sliceValues(base, [a, b], [x, y]), model.prep), positive);
    const xs = range(xd, 19), ys = range(yd, 19);
    const points = xs.flatMap(x => ys.map(y => [x, y, rawGap(x, y)]));
    const grid = points.map((point, index) => (index % ys.length === ys.length - 1 || index >= points.length - ys.length)
      ? null : [point, points[index + ys.length], points[index + ys.length + 1], points[index + 1]]).filter(Boolean);
    const probeScore = probe && rawGap(probe[a], probe[b]);
    return { rawGap, grid, domain: extent([...points.map(p => p[2]), probeScore, threshold], .07) };
  }, [frame.weights, model.prep, base, a, b, xd, yd, positive, probe, threshold]);
  const zd = cloud && cd ? cd : raw.domain;
  const project = projector(camera.camera, [xd, yd, zd]);
  const vertices = (x, y, z) => [x, y, z];
  const [x0, x1] = xd, [y0, y1] = yd, [z0, z1] = zd;
  const floorZ = cloud ? z0 : threshold;
  const polygon = array => array.map(point => project(point).slice(0, 2).join(',')).join(' ');
  const line = (p, q, props) => {
    const [x1, y1] = project(p), [x2, y2] = project(q);
    return <line x1={x1} y1={y1} x2={x2} y2={y2} {...props}/>;
  };
  const axisLabels = [
    { point: [x1, y0, z0], label: features[a] },
    { point: [x0, y1, z0], label: features[b] },
    { point: [x0, y0, z1], label: cloud ? features[c] : 'Raw score gap' },
  ];
  const marks = rows.map(row => {
    const values = row.values.map((v, i) => v ?? model.prep[i].fill);
    const s = rawScores(frame.weights, values, model.prep);
    const pred = decide(s, positive, threshold);
    return { row, pred, height: values[c], p: project([values[a], values[b], cloud ? values[c] : raw.rawGap(values[a], values[b])]) };
  }).filter(({ row, pred, height }) => (!sliceBand || (height >= sliceBand[0] && height <= sliceBand[1])) &&
    (filter === 'all' || (filter === 'errors' ? row.label !== pred : row.label === Number(filter))))
    .sort((a, b) => a.p[2] - b.p[2]);
  const ordered = cloud ? [] : [...raw.grid].sort((a, b) =>
    a.reduce((sum, p) => sum + project(p)[2], 0) - b.reduce((sum, p) => sum + project(p)[2], 0));
  const activeRegion = cloud ? null : regions(frame.weights, model.prep, positive, threshold, base, [a, b], [xd, yd]).polygons[positive];
  const touchedEdges = (activeRegion ?? []).flatMap((p, i) => {
    const q = activeRegion[(i + 1) % activeRegion.length];
    return Math.abs(raw.rawGap(...p) - threshold) < 1e-6 && Math.abs(raw.rawGap(...q) - threshold) < 1e-6 ? [[p, q]] : [];
  });
  return <div className="plot-wrap">
    <div className="chart-tools"><ClassLegend classes={classes} extras={cloud ? ['Shape = true class · fill = prediction'] : ['Gold plane = threshold']}/>
      <CameraTools controls={camera}/>
    </div>
    <svg className="plot surface" viewBox={view} role="img" aria-label={cloud ? 'Three feature data cloud' : 'Interactive 3D score surface'}
      {...camera.bindings}>
      <polygon points={polygon([[x0, y0, floorZ], [x1, y0, floorZ], [x1, y1, floorZ], [x0, y1, floorZ]])}
        fill={cloud ? 'var(--mesh-low)' : 'var(--threshold-color)'} fillOpacity=".16"/>
      {sliceBand && sliceBand.map((z, i) => <polygon key={i} points={polygon([[x0,y0,z],[x1,y0,z],[x1,y1,z],[x0,y1,z]])}
        fill="var(--accent)" fillOpacity=".09" stroke="var(--accent)" strokeWidth="1" strokeDasharray="5 4"/>)}
      {range(xd, 7).map((x, i) => line(vertices(x, y0, floorZ), vertices(x, y1, floorZ), { key: 'x' + i, className: 'surface-grid' }))}
      {range(yd, 7).map((y, i) => line(vertices(x0, y, floorZ), vertices(x1, y, floorZ), { key: 'y' + i, className: 'surface-grid' }))}
      {axisLabels.map(({ point, label }) => {
        const [x, y] = project(point);
        return <g key={label}>{line([x0, y0, z0], point, { className: 'surface-axis' })}
          <text className="surface-label" x={x + 7} y={y + 5}>{label}</text></g>;
      })}
      {[xd, yd, zd].flatMap((domain, index) => range(domain, 4).map((value, i) => {
        const point = [x0, y0, z0]; point[index] = value;
        const [x, y] = project(point);
        return <g key={index + ':' + i}><circle cx={x} cy={y} r="2" fill="var(--muted)"/>
          <text x={x + (index === 2 ? -8 : 3)} y={y + (index === 2 ? 4 : 14)} textAnchor={index === 2 ? 'end' : 'start'} className="surface-tick">{fmt(value)}</text></g>;
      }))}
      {ordered.map((quad, i) => <polygon key={i} points={polygon(quad)} fill={quad.reduce((sum, p) => sum + p[2], 0) / 4 > threshold
        ? 'var(--mesh-high)' : 'var(--mesh-low)'} fillOpacity=".84" stroke="var(--mesh)" strokeWidth=".68"/>)}
      {touchedEdges.map(([p, q], i) => line([...p, threshold], [...q, threshold], { key: i, stroke: 'var(--threshold-color)', strokeWidth: 3 }))}
      {marks.map(({ row, pred, p: [x, y] }) => <g key={row.id} data-plot-hit className="svg-point" onClick={() => select(row.id)}>
        {(row.id === selected || row.label !== pred) && <circle cx={x} cy={y} r="8" fill="none" stroke="var(--ink)" strokeWidth="1.6"/>}
        {glyph(row.label, x, y, { fill: colors[cloud ? pred : row.label], stroke: 'var(--plot-bg)', strokeWidth: 1.45 })}
        <title>{row.id} · actual {classes[row.label]} · predicted {classes[pred]}</title>
      </g>)}
      {!cloud && probe && (() => {
        const probePoint = [probe[a], probe[b], raw.rawGap(probe[a], probe[b])];
        const [x, y] = project(probePoint);
        return <g>{line([probe[a], probe[b], threshold], probePoint, { stroke: 'var(--ink)', strokeDasharray: '3 3' })}
          <circle cx={x} cy={y} r="5.5" className="chart-marker"><title>Probe: {fmt(probePoint[2])}</title></circle></g>;
      })()}
    </svg>
    <p className="plot-hint">{marks.length} visible points · Drag the plot to rotate</p>
  </div>;
}
