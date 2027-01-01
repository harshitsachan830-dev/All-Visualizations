import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import Visualization3D from "./Visualization3D.jsx";
import { API_BASE_URL } from "./api.js";

import { CLASS_COLORS, continuousColor, TargetScale, PredictionLab, RegressionDiagnostics, DepthComparison, ThresholdCurves } from "./Diagnostics.jsx";

const NAV_GROUPS = [
  ["Data", [["dataset", "Dataset", "▤"]]],
  ["Explore", [
    ["tree", "3D Tree Visualization", "♧"], ["surface", "3D Surface", "▧"],
    ["scatter", "3D Scatter", "◇"], ["boundary", "2D Decision Boundary", "⌗"],
    ["structure", "Tree Structure", "⑂"], ["importance", "Feature Importance", "↗"],
  ]],
  ["Evaluate", [
    ["performance", "Performance", "▥"], ["learning", "Learning Curve", "⌁"],
    ["confusion", "Confusion Matrix", "▦"], ["regression", "Regression Diagnostics", "▦"],
  ]],
  ["Explain & tune", [
    ["prediction", "What-if Prediction", "➜"], ["hyperparameters", "Hyperparameters", "⚙"],
    ["guide", "Decision Tree Guide", "✦"],
  ]],
];
const SECTIONS = NAV_GROUPS.flatMap(([, links]) => links);

function parseCsvRecords(text) {
  const records = [];
  let record = [];
  let value = "";
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (character === '"' && quoted && text[index + 1] === '"') {
      value += '"';
      index += 1;
    } else if (character === '"') quoted = !quoted;
    else if (character === "," && !quoted) {
      record.push(value.trim()); value = "";
    } else if ((character === "\n" || character === "\r") && !quoted) {
      if (character === "\r" && text[index + 1] === "\n") index += 1;
      record.push(value.trim());
      if (record.some((cell) => cell !== "")) records.push(record);
      record = []; value = "";
    } else value += character;
  }
  record.push(value.trim());
  if (record.some((cell) => cell !== "")) records.push(record);
  if (!records.length) return { headers: [], rows: [] };
  const headers = records[0].map((header) => header.replace(/^\uFEFF/, ""));
  return { headers, rows: records.slice(1).map((cells) => Object.fromEntries(headers.map((header, index) => [header, cells[index] ?? ""]))) };
}

function isMissingCsvCell(value) {
  return ["", "na", "n/a", "null", "nan"].includes(String(value ?? "").trim().toLowerCase());
}

function percent(value) {
  return value == null ? "n/a" : `${(Number(value) * 100).toFixed(1)}%`;
}

function MetricCard({ title, value, detail, icon, tone = "green", time = false, numeric = false }) {
  return (
    <article className="metric-card">
      <span className={`metric-icon ${tone}`} aria-hidden="true">{icon}</span>
      <div className="metric-copy">
        <span>{title}</span>
        <strong>{time ? `${Number(value || 0).toFixed(1)} ms` : numeric ? (value == null ? "n/a" : Number(value).toFixed(3)) : percent(value)}</strong>
        {detail && <small>{detail}</small>}
      </div>
    </article>
  );
}

function SectionHeading({ eyebrow, title, detail, action }) {
  return (
    <div className="section-heading">
      <div>
        {eyebrow && <span className="section-eyebrow">{eyebrow}</span>}
        <h2>{title}</h2>
        {detail && <p>{detail}</p>}
      </div>
      {action}
    </div>
  );
}

function TreeDiagram({ nodes, maxDepth = Infinity, onSelect, selectedNode }) {
  const viewportRef = useRef(null);
  const zoomAnchorRef = useRef(null);
  const [viewportWidth, setViewportWidth] = useState(900);
  const [viewportHeight, setViewportHeight] = useState(700);
  const [zoom, setZoom] = useState(0);
  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport) return undefined;
    const measure = () => {
      setViewportWidth(Math.max(320, viewport.clientWidth));
      setViewportHeight(Math.max(420, viewport.clientHeight));
    };
    const observer = new ResizeObserver(measure);
    observer.observe(viewport);
    measure();
    return () => observer.disconnect();
  }, []);
  const visibleNodes = nodes.filter((node) => node.depth <= maxDepth);
  const visibleIds = new Set(visibleNodes.map((node) => node.id));
  const byId = new Map(visibleNodes.map((node) => [node.id, node]));
  const positions = new Map();
  let leafIndex = 0;

  function layout(id) {
    const node = byId.get(id);
    if (!node) return null;
    const left = visibleIds.has(node.left) ? layout(node.left) : null;
    const right = visibleIds.has(node.right) ? layout(node.right) : null;
    const x = left && right
      ? (left.x + right.x) / 2
      : left?.x ?? right?.x ?? leafIndex++ * 148 + 68;
    positions.set(id, { x, y: 35 + node.depth * 90 });
    return { x };
  }

  if (byId.has(0)) layout(0);
  const diagramWidth = Math.max(600, leafIndex * 148);
  const visibleDepth = Math.min(maxDepth, Math.max(0, ...visibleNodes.map((node) => node.depth)));
  const height = Math.max(210, (visibleDepth + 1) * 90 + 52);
  const fitScale = Math.min(1, viewportWidth / diagramWidth, viewportHeight / height);
  const displayScale = Math.min(3, Math.max(fitScale, zoom));
  const stageWidth = Math.max(viewportWidth, diagramWidth * displayScale);
  const stageHeight = Math.max(viewportHeight, height * displayScale);

  const zoomTo = (requestedScale, clientX, clientY) => {
    const viewport = viewportRef.current;
    if (!viewport) return;
    const nextScale = Math.min(3, Math.max(fitScale, requestedScale));
    if (Math.abs(nextScale - displayScale) < 0.001) return;
    const bounds = viewport.getBoundingClientRect();
    const pointerX = Math.min(viewport.clientWidth, Math.max(0, clientX - bounds.left));
    const pointerY = Math.min(viewport.clientHeight, Math.max(0, clientY - bounds.top));
    zoomAnchorRef.current = {
      scale: displayScale,
      pointerX,
      pointerY,
      scrollLeft: viewport.scrollLeft,
      scrollTop: viewport.scrollTop,
      topOffset: Math.max(0, (stageHeight - height * displayScale) / 2),
    };
    setZoom(nextScale);
  };

  useLayoutEffect(() => {
    const viewport = viewportRef.current;
    const anchor = zoomAnchorRef.current;
    if (!viewport || !anchor) return;
    const nextTopOffset = Math.max(0, (stageHeight - height * displayScale) / 2);
    const contentX = (anchor.scrollLeft + anchor.pointerX) / anchor.scale;
    const contentY = (anchor.scrollTop + anchor.pointerY - anchor.topOffset) / anchor.scale;
    viewport.scrollLeft = contentX * displayScale - anchor.pointerX;
    viewport.scrollTop = contentY * displayScale + nextTopOffset - anchor.pointerY;
    zoomAnchorRef.current = null;
  }, [displayScale, height, stageHeight]);

  useEffect(() => {
    const viewport = viewportRef.current;
    if (viewport) viewport.scrollLeft = Math.max(0, (viewport.scrollWidth - viewport.clientWidth) / 2);
  }, [diagramWidth]);

  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport) return undefined;
    const handleTrackpadZoom = (event) => {
      if (!event.ctrlKey) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      const currentScale = Math.min(3, Math.max(fitScale, zoom));
      const nextScale = currentScale * Math.exp(-event.deltaY * 0.002);
      zoomTo(nextScale, event.clientX, event.clientY);
    };
    viewport.addEventListener("wheel", handleTrackpadZoom, { passive: false, capture: true });
    return () => viewport.removeEventListener("wheel", handleTrackpadZoom, true);
  }, [fitScale, zoom, displayScale, stageHeight, height]);

  return (
    <div className="tree-diagram-container">
      <div className="tree-zoom-toolbar" aria-label="Tree diagram zoom controls">
        <span className="tree-zoom-hint">Pinch to zoom · two-finger swipe to pan</span>
        <span>Zoom <strong>{Math.round(displayScale * 100)}%</strong></span>
        <button type="button" aria-label="Zoom out" title="Zoom out" onClick={() => zoomTo(displayScale - 0.2, viewportRef.current?.getBoundingClientRect().left + viewportWidth / 2, viewportRef.current?.getBoundingClientRect().top + viewportHeight / 2)} disabled={displayScale <= fitScale}>−</button>
        <button type="button" aria-label="Zoom in" title="Zoom in" onClick={() => zoomTo(displayScale + 0.2, viewportRef.current?.getBoundingClientRect().left + viewportWidth / 2, viewportRef.current?.getBoundingClientRect().top + viewportHeight / 2)} disabled={displayScale >= 3}>+</button>
        <button type="button" onClick={() => { setZoom(fitScale); if (viewportRef.current) { viewportRef.current.scrollLeft = 0; viewportRef.current.scrollTop = 0; } }}>Fit</button>
      </div>
      <div className="tree-diagram-scroll" ref={viewportRef}>
        <div className="tree-diagram-stage" style={{ width: `${stageWidth}px`, height: `${stageHeight}px` }}>
      <svg className="tree-diagram" style={{ width: `${diagramWidth}px`, height: `${height}px`, top: `${Math.max(0, (stageHeight - height * displayScale) / 2)}px`, transform: `scale(${displayScale})` }} viewBox={`0 0 ${diagramWidth} ${height}`} role="img" aria-label="Decision tree structure">
        {visibleNodes.map((node) => {
          const point = positions.get(node.id);
          if (!point) return null;
          return [node.left, node.right].map((childId, index) => {
            if (!visibleIds.has(childId)) return null;
            const child = positions.get(childId);
            return (
              <g key={`${node.id}-${childId}`}>
                <line x1={point.x} y1={point.y + 24} x2={child.x} y2={child.y - 22} className={index === 0 ? "tree-edge-left" : "tree-edge-right"} />
                <text x={(point.x + child.x) / 2} y={(point.y + child.y) / 2} className="tree-edge-label">{index === 0 ? "True" : "False"}</text>
              </g>
            );
          });
        })}
        {visibleNodes.map((node) => {
          const point = positions.get(node.id);
          if (!point) return null;
          const title = node.is_leaf ? node.prediction_name : `${node.feature} ≤ ${Number(node.threshold).toPrecision(4)}`;
          return (
            <g
              className={`tree-diagram-node ${node.is_leaf ? "leaf" : ""} ${selectedNode?.id === node.id ? "selected" : ""}`}
              key={node.id}
              transform={`translate(${point.x - 61} ${point.y - 22})`}
              onClick={() => onSelect?.(node)}
              role={onSelect ? "button" : undefined}
              tabIndex={onSelect ? 0 : undefined}
              onKeyDown={(event) => {
                if (onSelect && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); onSelect(node); }
              }}
            >
              <rect width="122" height="48" rx="9" />
              <text x="61" y="19" className="tree-node-title">{title.slice(0, 22)}</text>
              <text x="61" y="35" className="tree-node-detail">
                {node.is_leaf ? `${node.samples} samples` : `Impurity ${node.gini} · ${node.samples} rows`}
              </text>
            </g>
          );
        })}
      </svg>
        </div>
      </div>
    </div>
  );
}

function DraggableNodeInformation({ node, classes, task, criterion }) {
  const workspaceRef = useRef(null);
  const cardRef = useRef(null);
  const dragRef = useRef(null);
  const [position, setPosition] = useState({ x: null, y: 14 });

  const beginDrag = (event) => {
    if (event.button !== 0) return;
    const workspace = workspaceRef.current;
    const card = cardRef.current;
    if (!workspace || !card) return;
    const bounds = workspace.getBoundingClientRect();
    const cardBounds = card.getBoundingClientRect();
    const x = position.x ?? bounds.width - cardBounds.width - 14;
    dragRef.current = { pointerId: event.pointerId, startX: event.clientX, startY: event.clientY, x, y: position.y };
    event.currentTarget.setPointerCapture(event.pointerId);
    setPosition({ x, y: position.y });
    event.preventDefault();
  };

  const moveDrag = (event) => {
    const drag = dragRef.current;
    const workspace = workspaceRef.current;
    const card = cardRef.current;
    if (!drag || drag.pointerId !== event.pointerId || !workspace || !card) return;
    const maxX = Math.max(0, workspace.clientWidth - card.offsetWidth);
    const maxY = Math.max(0, workspace.clientHeight - 96);
    setPosition({
      x: Math.min(maxX, Math.max(0, drag.x + event.clientX - drag.startX)),
      y: Math.min(maxY, Math.max(0, drag.y + event.clientY - drag.startY)),
    });
  };

  const endDrag = (event) => {
    if (dragRef.current?.pointerId === event.pointerId) dragRef.current = null;
  };

  return (
    <div className="tree-inspector-workspace" ref={workspaceRef}>
      <div
        className="draggable-node-information"
        ref={cardRef}
        style={{ left: position.x == null ? "auto" : `${position.x}px`, right: position.x == null ? "14px" : "auto", top: `${position.y}px` }}
      >
        <div className="inspector-drag-header">
          <h3>Node Information</h3>
          <button type="button" className="inspector-drag-handle" onPointerDown={beginDrag} onPointerMove={moveDrag} onPointerUp={endDrag} onPointerCancel={endDrag} aria-label="Drag node information panel" title="Drag to move node information">⠿ <span>Move</span></button>
          <button type="button" className="inspector-reset-button" onClick={() => setPosition({ x: null, y: 14 })} aria-label="Reset node information position" title="Reset position">↺</button>
        </div>
        <NodeInformation node={node} classes={classes} task={task} criterion={criterion} showTitle={false} />
      </div>
    </div>
  );
}

function FeatureBars({ items, compact = false }) {
  const maxImportance = Math.max(...items.map((item) => item.importance), 0.001);
  return (
    <div className={`feature-bars ${compact ? "compact" : ""}`}>
      {items.map((item, index) => (
        <div className="feature-bar-row" key={item.feature}>
          <span className="feature-bar-name" title={item.feature}>{item.feature}</span>
          <div className="feature-bar-track">
            <div
              className="feature-bar-fill"
              style={{
                width: `${Math.max(1, (item.importance / maxImportance) * 100)}%`,
                background: ["#7657f6", "#3188ee", "#16a765", "#f59e0b"][index % 4],
              }}
            />
          </div>
          <strong>{(item.importance * 100).toFixed(1)}%</strong>
        </div>
      ))}
    </div>
  );
}

function ConfusionMatrix({ result, onInspect }) {
  const { class_names: classes, confusion_matrix: matrix } = result;
  const [normalize, setNormalize] = useState(false);
  const [cell, setCell] = useState(null);
  const total = matrix.flat().reduce((sum, value) => sum + value, 0);
  const correct = matrix.reduce((sum, values, index) => sum + (values[index] ?? 0), 0);
  const matching = cell ? result.confusion_rows.filter((row) => row.actual === cell[0] && row.predicted === cell[1]) : [];
  const maxValue = Math.max(1, ...matrix.flat());
  return (
    <>
    <div className="diagnostic-switch">
      <strong>{correct} of {total} held-out predictions correct</strong>
      <button className="mode-button" aria-pressed={!normalize} onClick={() => setNormalize(false)}>Counts</button>
      <button className="mode-button" aria-pressed={normalize} onClick={() => setNormalize(true)}>Row percentages</button>
    </div>
    <div className="confusion-chart" role="region" aria-label="Confusion matrix" tabIndex={0}>
      <table aria-label="Actual and predicted class counts">
        <thead>
          <tr><th /><th colSpan={classes.length} scope="colgroup">Predicted class</th></tr>
          <tr><th>Actual class</th>{classes.map((name) => <th key={name} scope="col">{name}</th>)}</tr>
        </thead>
        <tbody>
          {matrix.map((row, rowIndex) => {
            const rowTotal = row.reduce((sum, count) => sum + count, 0) || 1;
            const colorScale = normalize ? rowTotal : maxValue;
            return <tr key={classes[rowIndex]}>
              <th scope="row">{classes[rowIndex]}</th>
              {row.map((value, columnIndex) => (
                <td
                  key={`${rowIndex}-${columnIndex}`}
                  title={`Actual ${classes[rowIndex]}, predicted ${classes[columnIndex]}: ${value}`}
                  style={{
                    background: rowIndex === columnIndex
                      ? `rgba(38, 112, 220, ${0.13 + (value / colorScale) * 0.72})`
                      : `rgba(111, 145, 196, ${0.04 + (value / colorScale) * 0.25})`,
                  }}
                >
                  <button type="button" className="matrix-cell" aria-pressed={cell?.[0] === rowIndex && cell?.[1] === columnIndex}
                    aria-label={`Actual ${classes[rowIndex]}, predicted ${classes[columnIndex]}: ${value} rows`}
                    onClick={() => setCell([rowIndex, columnIndex])}>
                    {normalize ? percent(value / rowTotal) : value}
                  </button>
                </td>
              ))}
            </tr>;
          })}
        </tbody>
      </table>
    </div>
    {cell && <div className="matrix-rows">
      <h3>Actual {classes[cell[0]]} → predicted {classes[cell[1]]}</h3>
      {matching.length ? (
        <ul>{matching.map((row) => <li key={row.row_index}><button className="subtle-link" onClick={() => onInspect(row.row_index)}>Inspect row {row.row_index + 1}</button></li>)}</ul>
      ) : <p>No held-out rows in this cell.</p>}
    </div>}
    </>
  );
}

function LearningCurve({ points, task = "classification" }) {
  const plotRef = useRef(null);
  const [size, setSize] = useState({ width: 900, height: 450 });
  const hasPoints = Boolean(points?.length);

  useLayoutEffect(() => {
    const plot = plotRef.current;
    if (!plot || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) => {
      const width = Math.round(entry.contentRect.width);
      const height = Math.round(entry.contentRect.height);
      if (width > 0 && height > 0) setSize({ width, height });
    });
    observer.observe(plot);
    return () => observer.disconnect();
  }, [hasPoints]);

  if (!hasPoints) return <div className="chart-empty">Train a tree to calculate its learning curve.</div>;
  const { width, height } = size;
  const left = 54;
  const right = 26;
  const top = 24;
  const bottom = 64;
  const plotWidth = width - left - right;
  const plotHeight = height - top - bottom;
  const rowCounts = [...new Set(points.map((point) => point.training_rows))];
  const minRows = Math.min(...rowCounts);
  const maxRows = Math.max(...rowCounts);
  const tickInterval = Math.max(1, Math.ceil(rowCounts.length / Math.max(1, Math.floor(plotWidth / 48))));
  const x = (value) => left + (maxRows === minRows ? 0.5 : (value - minRows) / (maxRows - minRows)) * plotWidth;
  const scoreValues = points.flatMap((point) => [Number(point.training_score), Number(point.validation_score)]).filter(Number.isFinite);
  const scoreMin = task === "regression" ? Math.min(-1, Math.floor(Math.min(...scoreValues, 0) * 10) / 10) : Math.min(0.5, Math.floor(Math.min(...scoreValues, 1) * 10) / 10);
  const scoreMax = Math.max(1, Math.ceil(Math.max(...scoreValues, 1) * 10) / 10);
  const y = (value) => top + ((scoreMax - Number(value)) / (scoreMax - scoreMin || 1)) * plotHeight;
  const path = (key) => points.map((point, index) => `${index ? "L" : "M"} ${x(point.training_rows)} ${y(point[key])}`).join(" ");
  return (
    <div className="learning-chart">
      <svg ref={plotRef} viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Training and validation learning curve">
        {Array.from({ length: 6 }, (_, index) => scoreMin + ((scoreMax - scoreMin) * index) / 5).map((score) => (
          <g key={score}>
            <line className="chart-grid-line" x1={left} x2={width - right} y1={y(score)} y2={y(score)} />
            <text className="chart-tick" x={left - 7} y={y(score) + 4} textAnchor="end">{score.toFixed(1)}</text>
          </g>
        ))}
        {rowCounts.filter((_, index) => index % tickInterval === 0).map((count) => (
          <text key={count} className="chart-tick" x={x(count)} y={height - bottom + 23} textAnchor="middle">{count}</text>
        ))}
        <path d={path("training_score")} className="learning-line train" />
        <path d={path("validation_score")} className="learning-line validation" />
        {points.map((point) => (
          <g key={point.training_rows}>
            <circle className="learning-dot train" cx={x(point.training_rows)} cy={y(point.training_score)} r="5"><title>{point.training_rows} rows · training {point.training_score} · held-out {point.validation_score}</title></circle>
            <circle className="learning-dot validation" cx={x(point.training_rows)} cy={y(point.validation_score)} r="5"><title>{point.training_rows} rows · training {point.training_score} · held-out {point.validation_score}</title></circle>
          </g>
        ))}
        <text className="chart-axis-title" x={left + plotWidth / 2} y={height - 8} textAnchor="middle">Training size (rows) · {task === "regression" ? "R²" : "accuracy"}</text>
      </svg>
      <div className="chart-legend">
        <span><i className="train" />Training score</span>
        <span><i className="validation" />Validation score</span>
      </div>
    </div>
  );
}

function ProjectionSettings({ dataset, features }) {
  const fixed = Object.entries(dataset.feature_defaults_display ?? {}).filter(([name]) => !features.includes(name));
  if (!fixed.length) return null;
  return (
    <details className="projection-settings">
      <summary>Other features held fixed</summary>
      <p>Regions use these training-set defaults. Points retain their observed values.</p>
      <dl>{fixed.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{typeof value === "number" ? Number(value.toPrecision(4)) : value}</dd></div>)}</dl>
    </details>
  );
}

function BoundaryPlot({ result, features }) {
  if (!features[0] || !features[1]) return <div className="chart-empty">Select two numeric features in Hyperparameters.</div>;
  const rows = result.dataset.rows_data.filter((row) =>
    Number.isFinite(Number(row[features[0]])) &&
    Number.isFinite(Number(row[features[1]])),
  );
  if (!rows.length) return <div className="chart-empty">No numeric rows are available for this projection.</div>;

  const width = 600;
  const height = 360;
  const pad = { left: 55, right: 14, top: 14, bottom: 44 };
  const xs = rows.map((row) => Number(row[features[0]]));
  const ys = rows.map((row) => Number(row[features[1]]));
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const yMin = Math.min(...ys);
  const yMax = Math.max(...ys);
  const sx = (value) => pad.left + ((Number(value) - xMin) / (xMax - xMin || 1)) * (width - pad.left - pad.right);
  const sy = (value) => height - pad.bottom - ((Number(value) - yMin) / (yMax - yMin || 1)) * (height - pad.top - pad.bottom);
  const colors = Object.fromEntries(result.class_names.map((name, index) => [name, CLASS_COLORS[index % CLASS_COLORS.length]]));
  const defaults = result.dataset.feature_defaults;
  const regression = result.task === "regression";
  const targets = regression ? result.dataset.rows_data.map((row) => Number(row[result.dataset.target])) : [];
  const targetMin = regression ? Math.min(...targets) : 0;
  const targetMax = regression ? Math.max(...targets) : 1;
  const nodeMap = new Map(result.tree.map((node) => [node.id, node]));
  const cells = [];
  const columns = 24;
  const rowCount = 15;
  for (let iy = 0; iy < rowCount; iy += 1) {
    for (let ix = 0; ix < columns; ix += 1) {
      const sample = {
        ...defaults,
        [features[0]]: xMin + ((ix + 0.5) / columns) * (xMax - xMin),
        [features[1]]: yMin + (1 - (iy + 0.5) / rowCount) * (yMax - yMin),
      };
      let node = nodeMap.get(0);
      while (node && !node.is_leaf) {
        const value = Number(sample[node.feature]);
        node = nodeMap.get(value <= node.threshold ? node.left : node.right);
      }
      cells.push({
        x: pad.left + (ix / columns) * (width - pad.left - pad.right),
        y: pad.top + (iy / rowCount) * (height - pad.top - pad.bottom),
        color: regression ? continuousColor(node?.prediction ?? targetMin, targetMin, targetMax) : colors[node?.prediction_name] || "#94a3b8",
        key: `${ix}-${iy}`,
      });
    }
  }
  return (
    <div className="boundary-chart">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`Decision boundary for ${features[0]} and ${features[1]}`}>
        <rect className="plot-background" x={pad.left} y={pad.top} width={width - pad.left - pad.right} height={height - pad.top - pad.bottom} />
        {cells.map((cell) => <rect key={cell.key} x={cell.x} y={cell.y} width={(width - pad.left - pad.right) / columns + 0.3} height={(height - pad.top - pad.bottom) / rowCount + 0.3} fill={cell.color} fillOpacity="0.17" />)}
        {rows.map((row, index) => <circle key={index} cx={sx(row[features[0]])} cy={sy(row[features[1]])} r="2.5" fill={regression ? continuousColor(row[result.dataset.target], targetMin, targetMax) : colors[String(row[result.dataset.target])] || "#64748b"} fillOpacity="0.8" />)}
        <text className="chart-axis-title" x={(pad.left + width - pad.right) / 2} y={height - 11} textAnchor="middle">{features[0]}</text>
        <text className="chart-axis-title" transform={`translate(15 ${(pad.top + height - pad.bottom) / 2}) rotate(-90)`} textAnchor="middle">{features[1]}</text>
      </svg>
      {regression ? <TargetScale min={targetMin} max={targetMax} label={result.dataset.target} /> :
        <div className="chart-legend">{result.class_names.map((name) => <span key={name}><i style={{ background: colors[name] }} />{name}</span>)}</div>}
      <ProjectionSettings dataset={result.dataset} features={features.slice(0, 2)} />
    </div>
  );
}

function App() {
  const [section, setSection] = useState("tree");
  const [theme, setTheme] = useState(() => window.localStorage.getItem("modelmind-theme") || "light");
  const [file, setFile] = useState(null);
  const [selectedDataset, setSelectedDataset] = useState("iris");
  const [csvPreview, setCsvPreview] = useState({ headers: [], rows: [] });
  const [imputationStrategy, setImputationStrategy] = useState("mean");
  const [target, setTarget] = useState("target");
  const [modelType, setModelType] = useState("auto");
  const [maxDepth, setMaxDepth] = useState(4);
  const [criterion, setCriterion] = useState("gini");
  const [splitter, setSplitter] = useState("best");
  const [minSamplesSplit, setMinSamplesSplit] = useState(2);
  const [minSamplesLeaf, setMinSamplesLeaf] = useState(1);
  const [maxLeafNodes, setMaxLeafNodes] = useState(0);
  const [maxFeatures, setMaxFeatures] = useState("all");
  const [classWeight, setClassWeight] = useState("none");
  const [minImpurityDecrease, setMinImpurityDecrease] = useState(0);
  const [ccpAlpha, setCcpAlpha] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [plotFeatures, setPlotFeatures] = useState([]);
  const [selectedNode, setSelectedNode] = useState(null);
  const [predictionRowIndex, setPredictionRowIndex] = useState(0);

  useEffect(() => {
    window.localStorage.setItem("modelmind-theme", theme);
  }, [theme]);

  const numericFeatures = useMemo(() => {
    if (!result) return [];
    return result.dataset.features.filter((feature) =>
      result.dataset.rows_data.some((row) => row[feature] !== "" && row[feature] != null && Number.isFinite(Number(row[feature]))),
    );
  }, [result]);

  const updatePlotFeature = (axis, feature) => {
    setPlotFeatures((current) => {
      const next = [...current];
      next[axis] = feature;
      return next;
    });
  };

  const handleFile = async (event) => {
    const selected = event.target.files?.[0];
    if (!selected) return;
    setFile(selected);
    setSelectedDataset("custom");
    setResult(null);
    setPredictionRowIndex(0);
    setSection("dataset");
    setError("");
    try {
      const parsed = parseCsvRecords(await selected.text());
      const columns = parsed.headers;
      if (!columns.length) throw new Error("The CSV file does not have a readable header row.");
      setCsvPreview({ headers: columns, rows: parsed.rows });
      setTarget((current) => columns.includes(current) ? current : columns.at(-1));
    } catch (readError) {
      setError(`Could not read the CSV header: ${readError.message}`);
    }
  };

  const loadSampleDataset = async (name) => {
    setError("");
    setLoading(true);
    try {
      const response = await fetch(`${API_BASE_URL}/sample-dataset?name=${encodeURIComponent(name)}`);
      if (!response.ok) throw new Error("Could not load the selected sample dataset.");
      const blob = await response.blob();
      const filename = name === "house-prices" ? "house_prices.csv" : "iris.csv";
      const sampleFile = new File([blob], filename, { type: "text/csv" });
      const parsed = parseCsvRecords(await sampleFile.text());
      const sampleTarget = name === "house-prices" ? "price_lakhs" : "target";
      setSelectedDataset(name);
      setResult(null);
      setFile(sampleFile);
      setCsvPreview({ headers: parsed.headers, rows: parsed.rows });
      setTarget(sampleTarget);
      setModelType("auto");
      await train(sampleFile, sampleTarget, "auto");
    } catch (loadError) {
      setError(loadError.message);
    } finally {
      setLoading(false);
    }
  };

  const train = async (datasetFile = file, datasetTarget = target, datasetModelType = modelType) => {
    setError("");
    if (!datasetFile) {
      setError("Choose a CSV dataset first.");
      return;
    }
    if (!datasetTarget.trim()) {
      setError("Choose the target column.");
      return;
    }
    setLoading(true);
    try {
      const body = new FormData();
      body.append("file", datasetFile);
      const query = new URLSearchParams({
        target: datasetTarget,
        model_type: datasetModelType,
        max_depth: String(maxDepth),
        criterion,
        splitter,
        min_samples_split: String(minSamplesSplit),
        min_samples_leaf: String(minSamplesLeaf),
        max_leaf_nodes: String(maxLeafNodes),
        max_features: maxFeatures,
        class_weight: classWeight,
        min_impurity_decrease: String(minImpurityDecrease),
        ccp_alpha: String(ccpAlpha),
        imputation_strategy: imputationStrategy,
      });
      const response = await fetch(`${API_BASE_URL}/train?${query}`, { method: "POST", body });
      const data = await response.json();
      if (!response.ok) {
        const detail = data.detail;
        const message = Array.isArray(detail)
          ? detail.map((item) => `${item.loc?.at(-1) || "Input"}: ${item.msg}`).join(" · ")
          : typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : "Training failed.";
        throw new Error(message);
      }
      setResult(data);
      if (data.complexity?.requested_criterion) setCriterion(data.complexity.requested_criterion);
      if (data.task === "regression") setClassWeight("none");
      setSection("tree");
      setSelectedNode(data.tree.find((node) => node.id === 0) || null);
      setPredictionRowIndex(0);
      const numeric = data.dataset.features.filter((feature) =>
        data.dataset.rows_data.some((row) => row[feature] !== "" && row[feature] != null && Number.isFinite(Number(row[feature]))),
      );
      setPlotFeatures((current) => numeric.slice(0, 3).map((feature, axis) =>
        datasetFile === file && numeric.includes(current[axis]) ? current[axis] : feature,
      ));
    } catch (trainError) {
      setError(trainError.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let cancelled = false;
    async function loadDemo() {
      setLoading(true);
      try {
        const response = await fetch(`${API_BASE_URL}/sample-dataset?name=iris`);
        if (!response.ok) throw new Error("The Iris sample could not load.");
        const blob = await response.blob();
        const demoFile = new File([blob], "iris.csv", { type: "text/csv" });
        if (cancelled) return;
        setSelectedDataset("iris");
        setFile(demoFile);
        const parsed = parseCsvRecords(await demoFile.text());
        setCsvPreview({ headers: parsed.headers, rows: parsed.rows });
        setTarget("target");
        await train(demoFile, "target");
      } catch (failure) {
        if (!cancelled) setError(failure.message + " Use Load Iris demo to try again.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    loadDemo();
    return () => { cancelled = true; };
  // The demo should load once when the workspace opens.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const selectNode = useCallback((node) => setSelectedNode(node), []);

  const inspectRow = (index) => {
    setPredictionRowIndex(index);
    setSection("prediction");
  };

  const downloadReport = () => {
    if (!result) return;
    const report = {
      dataset: result.dataset.filename,
      task: result.task,
      target: result.dataset.target,
      rows: result.dataset.rows,
      features: result.dataset.features,
      classes: result.class_names,
      metrics: result.metrics,
      model: result.complexity,
      feature_importance: result.feature_importance,
      confusion_matrix: result.confusion_matrix,
    };
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
    link.download = result.dataset.filename.replace(/\.csv$/i, "") + "-report.json";
    link.click();
    URL.revokeObjectURL(link.href);
  };

  const isRegression = result?.task === "regression";
  const sectionTitle = SECTIONS.find(([id]) => id === section)?.[1] || "Decision Tree";


  return (
    <div className={`dashboard-shell ${theme === "dark" ? "theme-dark" : ""}`}>
      <aside className="sidebar">
        <div className="brand-lockup">
          <span className="brand-mark">M</span>
          <span className="brand-name">ModelMind</span>
        </div>

        <nav className="sidebar-navigation" aria-label="Model visualization sections">
          {NAV_GROUPS.map(([group, links]) => (
            <div className="nav-group" key={group}>
              <span className="nav-group-label">{group}</span>
              {links.filter(([id]) => id === "confusion" ? !isRegression : id === "regression" ? isRegression : true).map(([id, label, icon]) => (
                <button key={id} type="button" className={`nav-item ${section === id ? "active" : ""}`}
                  aria-label={label} title={label} aria-current={section === id ? "page" : undefined} onClick={() => setSection(id)}>
                  <span className="nav-icon" aria-hidden="true">{icon}</span><span>{label}</span>
                </button>
              ))}
            </div>
          ))}
        </nav>

      </aside>

      <main className="dashboard-main">
        <header className="topbar">
          <div className="page-brand">
            <span className="page-brand-icon">♧</span>
            <div>
              <h1>{sectionTitle}</h1>
              <p>Explore how your Decision Tree learns, splits the feature space, and makes predictions.</p>
            </div>
          </div>
          <div className="topbar-actions">
            <button className="theme-toggle" type="button" onClick={() => setTheme((current) => current === "dark" ? "light" : "dark")} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`} title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}>
              <span aria-hidden="true">{theme === "dark" ? "☀" : "☾"}</span><span>{theme === "dark" ? "Light" : "Dark"}</span>
            </button>
            {["tree", "surface", "scatter"].map((mode) => (
              <button key={mode} type="button" className={`mode-button ${section === mode ? "active" : ""}`} aria-pressed={section === mode} onClick={() => setSection(mode)}>
                {mode === "tree" ? "♧  3D Tree" : mode === "surface" ? "▧  3D Surface" : "◇  3D Scatter"}
              </button>
            ))}
            <button className="download-button" type="button" onClick={downloadReport} disabled={!result}>↓ <span>Download Report</span></button>
          </div>
        </header>

        {error && <div className="error-banner" role="alert">{error}</div>}
        {loading && <p className="model-progress" role="status">Loading data and fitting the decision tree…</p>}
        {result && <div className="active-model-bar">
          <span><strong>{result.dataset.filename}</strong> · {isRegression ? "Regression" : "Classification"} · target: {result.dataset.target}</span>
          <span>{result.dataset.train_rows} training rows · {result.dataset.test_rows} held-out rows</span>
          {section === "tree" && <button className="subtle-link" onClick={() => inspectRow(result.confusion_rows[0]?.row_index ?? result.evaluation_rows?.[0]?.row_index ?? 0)}>Trace a prediction</button>}
        </div>}

        {!result && !["dataset", "guide"].includes(section) ? (
          <section className="welcome-panel">
            <div className="welcome-icon">◇</div>
            <span className="section-eyebrow">INTERACTIVE MODEL EXPLORER</span>
            <h2>Your Decision Tree workspace</h2>
            <p>Open Dataset to choose a sample or upload a CSV, then train a tree to explore its predictions.</p>
            <div className="diagnostic-switch">
              <button type="button" className="primary-button" onClick={() => setSection("dataset")}>Choose a dataset</button>
              <button type="button" className="secondary-button" disabled={loading} onClick={() => loadSampleDataset("iris")}>Load Iris demo</button>
            </div>
          </section>
        ) : (
          <>
            {section === "guide" && <DecisionTreeGuide maxDepth={maxDepth} setMaxDepth={setMaxDepth} result={result} file={file} loading={loading} onTrain={train} />}
            {section === "dataset" && (
              <DataPreparation
                file={file}
                selectedDataset={selectedDataset}
                onSelectDataset={loadSampleDataset}
                onUpload={handleFile}
                modelType={modelType}
                onModelTypeChange={(next) => {
                  setModelType(next);
                  setCriterion(next === "regression" ? "squared_error" : "gini");
                }}
                preview={csvPreview}
                target={target}
                setTarget={setTarget}
                strategy={imputationStrategy}
                setStrategy={setImputationStrategy}
                onTrain={() => train()}
                loading={loading}
                existingResult={result}
              />
            )}
            {result && <>
            {section === "tree" && (
              <section className="panel focused-panel tree-visualization-panel">
                <div className="panel-heading"><div><h2>3D Decision Tree</h2><p>Drag to orbit · scroll to zoom · double-click a node to inspect it.</p></div><span className="model-pill">{result.complexity.actual_depth} levels · {result.complexity.node_count} nodes</span></div>
                <Visualization3D fallbackLabel="Open 2D tree structure" onFallback={() => setSection("structure")} mode="tree" task={result.task} dark={theme === "dark"} nodes={result.tree} classNames={result.class_names} selectedNode={selectedNode?.id} onSelectNode={selectNode} />
                {selectedNode && <NodeInformation node={selectedNode} classes={result.class_names} task={result.task} criterion={result.complexity.requested_criterion} />}
              </section>
            )}

            {(section === "surface" || section === "scatter") && (
              <section className="panel focused-panel feature-space-panel">
                <SectionHeading title={section === "scatter" ? "3D Scatter Plot" : "3D Decision Regions"}
                  detail={section === "scatter" ? "Points show observed rows. Drag to rotate or scroll to zoom." : "Colored volumes show model predictions. Points show observed rows."}
                  action={<button className="subtle-link" onClick={() => setSection("hyperparameters")}>Change plot features</button>} />
                {plotFeatures.slice(0, 3).filter(Boolean).length < 3 ? <p className="chart-empty">Choose three numeric plot features in Hyperparameters or open the 2D feature view.</p> : (
                  <Visualization3D mode={section} dark={theme === "dark"} nodes={result.tree} rows={result.dataset.rows_data}
                    features={plotFeatures} featureDefaults={result.dataset.feature_defaults}
                    target={result.dataset.target} task={result.task} classNames={result.class_names}
                    fallbackLabel="Open 2D feature view" onFallback={() => setSection("boundary")} />
                )}
                {isRegression ? <TargetScale min={Math.min(...result.dataset.rows_data.map((row) => Number(row[result.dataset.target])))}
                  max={Math.max(...result.dataset.rows_data.map((row) => Number(row[result.dataset.target])))} label={result.dataset.target} /> :
                  <div className="surface-class-legend">{result.class_names.map((name, index) => <span key={name}><i style={{ background: CLASS_COLORS[index % CLASS_COLORS.length] }} />{name}</span>)}</div>}
                {section === "surface" && <ProjectionSettings dataset={result.dataset} features={plotFeatures.slice(0, 3)} />}
              </section>
            )}

            {section === "boundary" && (
              <section className="panel focused-panel"><SectionHeading eyebrow="FEATURE SPACE" title={isRegression ? "2D Prediction Regions" : "2D Decision Boundary"} detail="Region colors show model predictions. Points show observed outcomes." /><button className="subtle-link" type="button" onClick={() => setSection("hyperparameters")}>Change plot features</button><BoundaryPlot result={result} features={plotFeatures} /></section>
            )}

            {section === "structure" && (
              <section className="panel focused-panel structure-view-panel"><SectionHeading eyebrow="MODEL RULES" title="Tree Structure" detail="Select any node to inspect its rule and class distribution. Drag the node information card out of the way to reveal more of the tree." /><div className="structure-view-grid"><TreeDiagram nodes={result.tree} onSelect={setSelectedNode} selectedNode={selectedNode} /><DraggableNodeInformation node={selectedNode || result.tree[0]} classes={result.class_names} task={result.task} criterion={result.complexity.requested_criterion} /></div></section>
            )}

            {section === "importance" && (
              <section className="panel focused-panel"><SectionHeading eyebrow="MODEL EXPLANATION" title="Feature Importance" detail="Impurity-based importance measures how much each feature contributes to reducing split impurity." /><FeatureBars items={result.feature_importance} /></section>
            )}

            {section === "performance" && (
              <>
                <PerformanceSummary result={result} />
                {isRegression ? <RegressionPerformance result={result} /> : <><PerformanceReport result={result} /><ThresholdCurves curves={result.threshold_curves} /></>}
              </>
            )}
            {section === "learning" && <section className="panel focused-panel learning-panel"><SectionHeading eyebrow="MODEL DIAGNOSTICS" title="Learning Curve" detail={`Training and held-out validation ${result.task === "regression" ? "R²" : "accuracy"} as the training set grows.`} /><LearningCurve points={result.learning_curve} task={result.task} /><DepthComparison key={result.model_id} result={result} TreeDiagram={TreeDiagram} /></section>}
            {section === "confusion" && !isRegression && (
              <section className="panel focused-panel">
                <SectionHeading eyebrow="CLASSIFICATION" title="Confusion Matrix" detail="Rows are actual classes. Columns are model predictions. Select a cell to inspect its held-out rows." />
                <ConfusionMatrix key={result.model_id} result={result} onInspect={inspectRow} />
              </section>
            )}
            {section === "regression" && isRegression && <RegressionDiagnostics key={result.model_id} result={result} onInspect={inspectRow} />}
            {section === "prediction" && <PredictionLab key={result.model_id + "-" + predictionRowIndex} result={result} rowIndex={predictionRowIndex} onRowChange={setPredictionRowIndex} />}

            {section === "dataset" && <DatasetReport result={result} />}
            {section === "hyperparameters" && <HyperparameterReport
              result={result} file={file} loading={loading} onTrain={train}
              maxDepth={maxDepth} setMaxDepth={setMaxDepth}
              criterion={criterion} setCriterion={setCriterion} splitter={splitter} setSplitter={setSplitter}
              minSamplesSplit={minSamplesSplit} setMinSamplesSplit={setMinSamplesSplit}
              minSamplesLeaf={minSamplesLeaf} setMinSamplesLeaf={setMinSamplesLeaf}
              maxLeafNodes={maxLeafNodes} setMaxLeafNodes={setMaxLeafNodes}
              maxFeatures={maxFeatures} setMaxFeatures={setMaxFeatures}
              classWeight={classWeight} setClassWeight={setClassWeight}
              minImpurityDecrease={minImpurityDecrease} setMinImpurityDecrease={setMinImpurityDecrease}
              ccpAlpha={ccpAlpha} setCcpAlpha={setCcpAlpha}
              features={plotFeatures} numericFeatures={numericFeatures} onFeatureChange={updatePlotFeature}
            />}
            </>}
          </>
        )}
      </main>
    </div>
  );
}

function DataPreparation({
  file, selectedDataset, onSelectDataset, onUpload, modelType, onModelTypeChange,
  preview, target, setTarget, strategy, setStrategy, onTrain, loading, existingResult,
}) {
  const uploadInput = useRef(null);
  const missingByColumn = preview.headers.map((column) => ({
    column,
    missing: preview.rows.filter((row) => isMissingCsvCell(row[column])).length,
    numeric: preview.rows.map((row) => String(row[column] ?? "").trim()).filter((value) => !isMissingCsvCell(value)).every((value) => Number.isFinite(Number(value))),
  }));
  const missingCells = missingByColumn.reduce((sum, column) => sum + column.missing, 0);
  return (
    <section className="panel focused-panel preparation-page">
      <SectionHeading title="Choose and prepare a dataset" detail="Load a sample or upload a CSV, then review the target and missing values." />
      <div className="imputation-controls dataset-source-controls">
        <label>Built-in dataset
          <select value={selectedDataset} disabled={loading} onChange={(event) => onSelectDataset(event.target.value)}>
            <option value="iris">Iris · classification</option>
            <option value="house-prices">House prices · regression</option>
            {selectedDataset === "custom" && <option value="custom" disabled>Uploaded CSV</option>}
          </select>
        </label>
        <label>Tree task
          <select value={modelType} onChange={(event) => onModelTypeChange(event.target.value)}>
            <option value="auto">Auto-detect</option>
            <option value="classification">Classification</option>
            <option value="regression">Regression</option>
          </select>
        </label>
      </div>
      <div className="preparation-upload-row">
        <div><strong>{file?.name || "No CSV selected"}</strong><p>{preview.rows.length ? `${preview.rows.length} rows · ${preview.headers.length} columns` : "Upload a CSV file to inspect its missing values."}</p></div>
        <input ref={uploadInput} hidden type="file" accept=".csv,text/csv" onChange={onUpload} />
        <button className="secondary-button" type="button" onClick={() => uploadInput.current?.click()} disabled={loading}>Upload CSV</button>
      </div>
      {preview.headers.length > 0 && <>
        <div className="preparation-summary-grid">
          <article><span>Missing cells</span><strong>{missingCells}</strong></article>
          <article><span>Columns with gaps</span><strong>{missingByColumn.filter((column) => column.missing > 0).length}</strong></article>
          <article><span>Rows without target</span><strong>{missingByColumn.find((column) => column.column === target)?.missing ?? 0}</strong></article>
        </div>
        <section className="preparation-section">
          <div className="panel-heading"><div><h2>Missing values by column</h2><p>Target rows without a class label are skipped during training.</p></div></div>
          <div className="table-scroll"><table className="report-table missing-table"><thead><tr><th>Column</th><th>Type</th><th>Missing</th><th>Handling</th></tr></thead><tbody>{missingByColumn.map(({ column, missing, numeric }) => <tr key={column}><th>{column}</th><td>{numeric ? "Numeric" : "Category"}</td><td>{missing}</td><td>{missing === 0 ? "No changes" : column === target ? "Drop unlabeled rows" : numeric ? `${strategy} imputation` : "Mode imputation"}</td></tr>)}</tbody></table></div>
        </section>
        <section className="preparation-section">
          <div className="panel-heading"><div><h2>Fill missing feature values</h2><p>Numeric features use your chosen method. Categorical features use the most frequent value.</p></div></div>
          <div className="imputation-controls">
            <label>Numeric imputation method<select value={strategy} onChange={(event) => setStrategy(event.target.value)}><option value="mean">Mean</option><option value="median">Median</option><option value="mode">Mode</option></select></label>
            <label>Target column<select value={target} onChange={(event) => setTarget(event.target.value)}>{preview.headers.map((column) => <option key={column} value={column}>{column}</option>)}</select></label>
          </div>
        </section>
        <section className="preparation-section preview-section">
          <div className="panel-heading"><div><h2>Data preview</h2><p>Blank cells are marked as missing. Showing up to 12 rows.</p></div></div>
          <div className="table-scroll"><table className="report-table dataset-table"><thead><tr>{preview.headers.map((column) => <th key={column}>{column}{column === target ? " · target" : ""}</th>)}</tr></thead><tbody>{preview.rows.slice(0, 12).map((row, rowIndex) => <tr key={rowIndex}>{preview.headers.map((column) => <td className={isMissingCsvCell(row[column]) ? "missing-cell" : ""} key={column}>{isMissingCsvCell(row[column]) ? "Missing" : row[column]}</td>)}</tr>)}</tbody></table></div>
        </section>
        {existingResult?.dataset?.imputation && <p className="imputation-result">Last training filled {existingResult.dataset.imputation.imputed_cells} feature cells with {existingResult.dataset.imputation.strategy} (categorical columns use mode).</p>}
        <div className="preparation-actions"><button className="primary-button" type="button" onClick={onTrain} disabled={!file || loading}>{loading ? "Preparing and training…" : "Apply and train tree"}</button></div>
      </>}
    </section>
  );
}

function NodeInformation({ node, classes, task, criterion = "gini", showTitle = true }) {
  if (!node) return null;
  return (
    <aside className="node-information">
      {showTitle && <h3>Node Information</h3>}
      <div className="node-rule"><span>Selected node · {node.id}</span><strong>{node.is_leaf ? node.prediction_name : `${node.feature} ≤ ${Number(node.threshold).toPrecision(4)}`}</strong></div>
      <dl><div><dt>{criterion.replaceAll("_", " ")} impurity</dt><dd>{Number(node.gini).toFixed(3)}</dd></div><div><dt>Samples</dt><dd>{node.samples}</dd></div><div><dt>Prediction</dt><dd>{node.prediction_name}</dd></div></dl>
      {task !== "regression" && <>
      <h4>Class distribution</h4>
      {node.class_distribution.map((count, index) => <div className="distribution-row" key={classes[index]}><span>{classes[index]}</span><div><i style={{ width: `${node.samples ? (count / node.samples) * 100 : 0}%`, background: CLASS_COLORS[index % CLASS_COLORS.length] }} /></div><strong>{count}</strong></div>)}
      </>}
    </aside>
  );
}

function RegressionPerformance({ result }) {
  const metrics = result.metrics;
  const items = [["R² score", metrics.r2], ["Mean absolute error", metrics.mae], ["Root mean squared error", metrics.rmse], ["Training R²", metrics.train_r2], ["Validation R²", metrics.validation_r2]];
  return <section className="panel focused-panel"><SectionHeading eyebrow="REGRESSION METRICS" title="Numeric target performance" detail="R² explains variance captured; MAE and RMSE are in the target's original units." /><div className="metric-detail-grid">{items.map(([name, value]) => <article className="metric-detail-card" key={name}><span>{name}</span><strong>{Number(value).toFixed(3)}</strong></article>)}</div><p className="table-footnote">Lower MAE/RMSE is better. Compare validation R² with training R² to check for overfitting.</p></section>;
}

function PerformanceSummary({ result }) {
  return (
    <section className="metric-strip" aria-label="Model performance summary">
      {result.task === "regression" ? <>
        <MetricCard numeric title="R² score" value={result.metrics.r2} icon="✦" tone="green" />
        <MetricCard numeric title="MAE" detail="Target units" value={result.metrics.mae} icon="↔" tone="blue" />
        <MetricCard numeric title="RMSE" detail="Target units" value={result.metrics.rmse} icon="⌁" tone="purple" />
        <MetricCard numeric title="Validation R²" value={result.metrics.validation_r2} icon="↗" tone="orange" />
      </> : <>
        <MetricCard title="Accuracy" value={result.metrics.accuracy} icon="✦" tone="green" />
        <MetricCard title="Precision" value={result.metrics.precision} icon="▥" tone="blue" />
        <MetricCard title="Recall" value={result.metrics.recall} icon="↗" tone="purple" />
        <MetricCard title="F1 Score" value={result.metrics.f1} icon="↗" tone="orange" />
      </>}
      <MetricCard title="Training Time" value={result.metrics.training_time_ms} icon="◷" tone="red" time />
    </section>
  );
}

function PerformanceReport({ result }) {
  const metrics = result.metrics;
  const summary = [
    ["Accuracy", metrics.accuracy],
    ["Weighted precision", metrics.precision],
    ["Weighted recall", metrics.recall],
    ["Weighted F1", metrics.f1],
    ["Balanced accuracy", metrics.balanced_accuracy],
    ["Macro precision", metrics.macro_precision],
    ["Macro recall", metrics.macro_recall],
    ["Macro F1", metrics.macro_f1],
    ["Specificity", metrics.specificity],
    ["Negative predictive value", metrics.negative_predictive_value],
    ["False positive rate", metrics.false_positive_rate],
    ["ROC AUC (weighted)", metrics.roc_auc],
    ["Matthews correlation", metrics.matthews_correlation],
    ["Cohen's kappa", metrics.cohen_kappa],
    ["Generalization gap", result.complexity.generalization_gap],
  ];
  return (
    <>
      <section className="metric-detail-grid">{summary.map(([name, value]) => <article className="metric-detail-card" key={name}><span>{name}</span><strong>{value == null ? "n/a" : Number(value).toFixed(3)}</strong></article>)}</section>
      <section className="panel report-panel"><SectionHeading eyebrow="PER-CLASS REPORT" title="Classification Metrics" detail="One-vs-rest statistics for each target class." /><div className="table-scroll"><table className="report-table"><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>Specificity</th><th>NPV</th><th>FPR</th><th>ROC AUC</th><th>F1 score</th><th>Support</th></tr></thead><tbody>{metrics.per_class.map((item) => <tr key={item.class_name}><th>{item.class_name}</th><td>{percent(item.precision)}</td><td>{percent(item.recall)}</td><td>{percent(item.specificity)}</td><td>{percent(item.negative_predictive_value)}</td><td>{percent(item.false_positive_rate)}</td><td>{percent(item.roc_auc)}</td><td>{percent(item.f1)}</td><td>{item.support}</td></tr>)}</tbody></table></div></section>
    </>
  );
}

function DatasetReport({ result }) {
  return (
    <section className="panel focused-panel"><SectionHeading eyebrow="DATASET OVERVIEW" title={result.dataset.filename} detail={`${result.dataset.rows} rows · ${result.dataset.columns} columns · target: ${result.dataset.target}`} /><div className="feature-chip-list dataset-feature-list">{result.dataset.features.map((feature) => <span key={feature}>{feature}</span>)}</div><div className="table-scroll dataset-table-scroll"><table className="report-table dataset-table"><thead><tr><th>#</th>{result.dataset.features.map((feature) => <th key={feature}>{feature}</th>)}<th>{result.dataset.target}</th></tr></thead><tbody>{result.dataset.rows_data.slice(0, 100).map((row, index) => <tr key={index}><td>{index + 1}</td>{result.dataset.features.map((feature) => <td key={feature}>{String(row[feature])}</td>)}<td>{String(row[result.dataset.target])}</td></tr>)}</tbody></table></div>{result.dataset.rows > 100 && <p className="table-footnote">Showing the first 100 of {result.dataset.rows} rows.</p>}</section>
  );
}

function TreeControls({
  result, file, loading, onTrain, maxDepth, setMaxDepth,
  criterion, setCriterion, splitter, setSplitter,
  minSamplesSplit, setMinSamplesSplit, minSamplesLeaf, setMinSamplesLeaf,
  maxLeafNodes, setMaxLeafNodes, maxFeatures, setMaxFeatures,
  classWeight, setClassWeight, minImpurityDecrease, setMinImpurityDecrease,
  ccpAlpha, setCcpAlpha, features = [],
}) {
  const sampleLimit = Math.max(2, Math.min(100, result.dataset.train_rows));
  const changed = maxDepth !== result.complexity.requested_max_depth
    || criterion !== result.complexity.requested_criterion
    || splitter !== result.complexity.requested_splitter
    || minSamplesSplit !== result.complexity.requested_min_samples_split
    || minSamplesLeaf !== result.complexity.requested_min_samples_leaf
    || maxLeafNodes !== result.complexity.requested_max_leaf_nodes
    || maxFeatures !== result.complexity.requested_max_features
    || classWeight !== result.complexity.requested_class_weight
    || minImpurityDecrease !== result.complexity.requested_min_impurity_decrease
    || ccpAlpha !== result.complexity.requested_ccp_alpha;
  const ranges = [
    ["Maximum tree depth", "max-depth-range", maxDepth, 1, 20, 1, setMaxDepth, String(maxDepth)],
    ["Minimum samples to split", "min-split-range", minSamplesSplit, 2, Math.max(sampleLimit, minSamplesSplit), 1, setMinSamplesSplit, String(minSamplesSplit)],
    ["Minimum samples per leaf", "min-leaf-range", minSamplesLeaf, 1, Math.max(sampleLimit, minSamplesLeaf), 1, setMinSamplesLeaf, String(minSamplesLeaf)],
    ["Maximum leaf nodes", "max-leaf-range", maxLeafNodes, 0, Math.max(sampleLimit, maxLeafNodes), 1, setMaxLeafNodes, maxLeafNodes === 0 ? "Unlimited" : String(maxLeafNodes)],
    ["Minimum impurity decrease", "min-impurity-range", minImpurityDecrease, 0, Math.max(0.2, minImpurityDecrease), 0.001, setMinImpurityDecrease, Number(minImpurityDecrease).toFixed(3)],
    ["Pruning alpha", "pruning-alpha-range", ccpAlpha, 0, Math.max(0.1, ccpAlpha), 0.001, setCcpAlpha, Number(ccpAlpha).toFixed(3)],
  ];
  return (
    <section className="panel rail-panel tree-tuning-panel">
      <div className="tree-tuning-heading"><div><h3>Tree Controls</h3><p>Adjust values with the sliders or arrow keys, then retrain.</p></div><span className="actual-depth-badge">Actual depth {result.complexity.actual_depth}</span></div>
      <div className="tree-range-list">
        {ranges.map(([label, id, value, min, max, step, update, display]) => (
          <label className="tree-range-control" htmlFor={id} key={id}>
            <span className="tree-range-label"><span>{label}</span><strong>{display}</strong></span>
            <input id={id} type="range" min={min} max={max} step={step} value={value} onChange={(event) => update(Number(event.target.value))} />
            <span className="tree-range-ends"><small>{min === 0 && id === "max-leaf-range" ? "Unlimited" : min}</small><small>{max}</small></span>
          </label>
        ))}
      </div>
      <details className="tree-advanced-controls" open>
        <summary>More parameters</summary>
        <div className="tree-advanced-fields">
          <label>Split criterion<select value={criterion} onChange={(event) => setCriterion(event.target.value)}>{result.task === "regression" ? <><option value="squared_error">Squared error</option><option value="friedman_mse">Friedman MSE</option><option value="absolute_error">Absolute error</option><option value="poisson">Poisson</option></> : <><option value="gini">Gini</option><option value="entropy">Entropy</option><option value="log_loss">Log loss</option></>}</select></label>
          <label>Split strategy<select value={splitter} onChange={(event) => setSplitter(event.target.value)}><option value="best">Best</option><option value="random">Random</option></select></label>
          <label>Features per split<select value={maxFeatures} onChange={(event) => setMaxFeatures(event.target.value)}><option value="all">All features</option><option value="sqrt">Square root</option><option value="log2">Log₂</option></select></label>
          {result.task !== "regression" && <label>Class weighting<select value={classWeight} onChange={(event) => setClassWeight(event.target.value)}><option value="none">None</option><option value="balanced">Balanced</option></select></label>}
        </div>
      </details>
      <button className="primary-button tree-apply-button" type="button" onClick={() => onTrain()} disabled={!file || loading}>{loading ? "Training…" : changed ? "Apply settings & retrain" : "Retrain model"}</button>
      {features.length > 0 && <p className="tree-control-features">Selected features: {features.slice(0, 3).join(", ")}</p>}
    </section>
  );
}

function HyperparameterReport({ result, numericFeatures, onFeatureChange, ...controlProps }) {
  const config = result.complexity;
  const items = [
    ["Maximum depth (configured)", config.requested_max_depth], ["Tree depth (actual)", config.actual_depth],
    ["Split criterion", config.requested_criterion], ["Split strategy", config.requested_splitter],
    ["Minimum samples to split", config.requested_min_samples_split], ["Minimum samples per leaf", config.requested_min_samples_leaf],
    ["Maximum leaf nodes", config.requested_max_leaf_nodes || "Unlimited"], ["Features per split", config.requested_max_features],
    ["Class weighting", config.requested_class_weight], ["Minimum impurity decrease", config.requested_min_impurity_decrease],
    ["Cost-complexity pruning alpha", config.requested_ccp_alpha], ["Fixed random seed", config.random_state],
    ["Node count", config.node_count], ["Leaf count", config.leaf_count],
    ...(result.task === "regression" ? [["Training R²", Number(config.train_r2).toFixed(3)], ["Validation R²", Number(config.validation_r2).toFixed(3)]] : [["Training accuracy", percent(config.train_accuracy)], ["Validation accuracy", percent(config.validation_accuracy)]]),
  ];
  const descriptions = {
    "Maximum depth (configured)": "Limits the number of sequential decisions along a path.",
    "Split criterion": result.task === "regression" ? "Controls the regression loss: squared error, Friedman MSE, absolute error, or Poisson deviance." : "Scores class purity after a split; Gini is the default, entropy and log loss use information gain.",
    "Split strategy": "Best selects the strongest candidate; random samples a candidate threshold.",
    "Minimum samples to split": "A node needs at least this many rows before it can create children.",
    "Minimum samples per leaf": "Keeps each terminal group from becoming too small and fragile.",
    "Maximum leaf nodes": "Caps the number of terminal rules; unlimited leaves are allowed when set to zero.",
    "Features per split": "Restricts the candidate feature set. Fewer features can add variety but may miss a strong split.",
    "Class weighting": "Balanced weighting gives greater influence to underrepresented classes.",
    "Minimum impurity decrease": "Requires a split to improve purity by at least this amount.",
    "Cost-complexity pruning alpha": "A larger alpha penalizes complexity and prunes more branches.",
  };
  return <section className="panel focused-panel"><SectionHeading eyebrow="TREE CONTROLS" title="Hyperparameters" detail="Customize numeric settings with sliders and fine-tune split options. Apply changes to train a new tree." /><section className="hyperparameter-features">
      <h3>Plot features</h3>
      {numericFeatures.length ? (
        <div className="surface-control-strip">
          {["X axis", "Y axis", "Z axis"].map((label, axis) => (
            <label key={label}>{label}
              <select value={controlProps.features[axis] || ""} onChange={(event) => onFeatureChange(axis, event.target.value)}>
                {!controlProps.features[axis] && <option value="" disabled>Select a feature</option>}
                {numericFeatures.map((feature) => <option key={feature}>{feature}</option>)}
              </select>
            </label>
          ))}
        </div>
      ) : <p className="table-footnote">This dataset has no numeric features to plot.</p>}
    </section><TreeControls result={result} {...controlProps} /><div className="hyperparameter-grid">{items.map(([name, value]) => <article className="hyperparameter-card" key={name}><span>{name}</span><strong>{value ?? "—"}</strong>{descriptions[name] && <small>{descriptions[name]}</small>}</article>)}</div><p className="table-footnote">The random seed is fixed at 42 for reproducible comparisons. {result.task === "regression" ? "R² is higher-is-better; MAE and RMSE are lower-is-better." : "Validation accuracy is a held-out estimate, not a guarantee of future performance."}</p></section>;
}

function DecisionTreeGuide({ maxDepth, setMaxDepth, result, file, loading, onTrain }) {
  const requestedDepth = result?.complexity?.requested_max_depth;
  const depthPending = result && Number(requestedDepth) !== Number(maxDepth);
  const depthDescription = maxDepth <= 2
    ? "A shallow tree is easier to explain and less likely to memorize noise, but it may miss useful patterns."
    : maxDepth <= 5
      ? "This is a moderate depth: enough room for several useful rules while keeping the tree reasonably readable."
      : "A deeper tree can capture fine-grained patterns, but it can become hard to read and may overfit the training data.";
  return (
    <section className="panel focused-panel guide-page">
      <SectionHeading eyebrow="LEARN · EXPLORE · APPLY" title="Decision Tree Guide" detail="A practical, detailed guide to the model, the controls in this workspace, and how to read every visualization." />
      <div className="guide-intro">
        <div className="guide-intro-icon" aria-hidden="true">⑂</div>
        <div><h3>What is a decision tree?</h3><p>A decision tree is a sequence of if–then questions. Starting at the root, it checks one feature at a time, follows a branch for the answer, and ends at a leaf that gives a prediction. The same structure can be read as a flowchart or as a set of human-readable rules.</p></div>
      </div>

      <section className="guide-depth-lab">
        <div className="guide-depth-heading"><div><span className="section-eyebrow">INTERACTIVE DEPTH LAB</span><h3>What changes when tree depth increases?</h3><p>Choose a maximum depth, then train/update the tree to see the actual structure and validation results change.</p></div><strong className="depth-value">{maxDepth}<small> max levels</small></strong></div>
        <label className="guide-depth-slider" htmlFor="guide-max-depth"><span>Shallower · simpler</span><input id="guide-max-depth" type="range" min="1" max="20" value={maxDepth} onChange={(event) => setMaxDepth(Number(event.target.value))} /><span>Deeper · more detailed</span></label>
        <p className="guide-depth-explanation">{depthDescription}</p>
        <div className="guide-depth-footer">
          <span>{result ? `Current trained tree: depth ${result.complexity.actual_depth}, ${result.complexity.node_count} nodes, ${result.complexity.leaf_count} leaves.` : "Train a model to see its measured depth, node count, and leaf count here."}</span>
          <button className="primary-button" type="button" onClick={() => onTrain()} disabled={!file || loading}>{loading ? "Training…" : depthPending ? `Apply depth ${maxDepth} and retrain` : result ? "Update visualization" : "Train decision tree"}</button>
        </div>
        {depthPending && <p className="guide-pending-note">The selected depth is a pending setting. The displayed tree and scores still belong to the last trained model until you update it.</p>}
      </section>

      {result && <div className="guide-model-snapshot">
        <article><span>{result.task === "regression" ? "Training R²" : "Training accuracy"}</span><strong>{result.task === "regression" ? result.metrics.train_r2.toFixed(3) : percent(result.complexity.train_accuracy)}</strong></article>
        <article><span>{result.task === "regression" ? "Held-out R²" : "Held-out accuracy"}</span><strong>{result.task === "regression" ? result.metrics.validation_r2.toFixed(3) : percent(result.complexity.validation_accuracy)}</strong></article>
        <article><span>Generalization gap</span><strong>{result.task === "regression" ? (result.metrics.train_r2 - result.metrics.validation_r2).toFixed(3) : percent(result.complexity.generalization_gap)}</strong></article>
        <article><span>Current leaves</span><strong>{result.complexity.leaf_count}</strong></article>
      </div>}

      <div className="guide-section-grid">
        <article className="guide-card">
          <span className="guide-card-number">01</span><h3>Read the tree from top to bottom</h3>
          <p><b>Root:</b> the first question, applied to every row. <b>Split node:</b> a feature test that divides the rows. <b>Branch:</b> the outcome of that test—True/False for numeric thresholds. <b>Leaf:</b> the final prediction for rows that arrive there.</p>
          <p>Each node also reports sample count and impurity. A node with many samples represents a broad portion of the data; a leaf with very few samples may describe a narrow, fragile rule. Select a node to inspect its class distribution and predicted class in the information card.</p>
        </article>
        <article className="guide-card">
          <span className="guide-card-number">02</span><h3>How a split is chosen</h3>
          <p>During training, the algorithm considers candidate features and thresholds. It chooses the split that most reduces the mixedness of the child groups, subject to the configured constraints. This is a greedy process: each split is chosen using the rows currently at that node.</p>
          <p>For classification with Gini impurity, <code>Gini = 1 − Σ(pᵢ²)</code>, where <code>pᵢ</code> is the fraction of rows in class <code>i</code>. Gini is 0 when a node contains only one class; it is larger when classes are more evenly mixed. The split score is the parent impurity minus the sample-weighted impurity of its children.</p>
          <p>For regression trees, the same idea is applied to numeric targets, typically by reducing the within-node squared error/variance rather than class impurity.</p>
        </article>
        <article className="guide-card">
          <span className="guide-card-number">03</span><h3>How a prediction is made</h3>
          <p>A row starts at the root. For a rule such as <code>Study_Hours ≤ 3.85</code>, the row’s value is compared with 3.85. It follows the True or False edge and repeats until it reaches a leaf. In classification, the leaf predicts its most common training class; in regression, it predicts a numeric summary of the leaf’s training targets.</p>
          <p>Use <b>What-if Prediction</b> to trace a row, change inputs, and see which branch changes. A model prediction is not a causal explanation: the path describes how this fitted tree reached its answer, not why the feature caused that outcome.</p>
        </article>
        <article className="guide-card">
          <span className="guide-card-number">04</span><h3>Depth, overfitting, and generalization</h3>
          <p>Increasing maximum depth allows more sequential questions. It can reduce training error because the model can form narrower regions and more specific leaves. But a very deep tree may learn quirks or noise in the training sample and perform worse on new rows.</p>
          <p>Compare training and held-out validation scores, not just training accuracy. A high training score with a noticeably lower validation score is a warning sign of overfitting. A shallow tree with both scores low may be underfitting. Validation results vary with the data split, so compare changes on the same dataset and treat small differences cautiously.</p>
          <p>Depth is not the only control: <b>minimum samples per leaf</b> prevents tiny leaves; <b>pruning alpha</b> penalizes a tree for extra complexity. These controls trade detail against stability and readability.</p>
        </article>
        <article className="guide-card">
          <span className="guide-card-number">05</span><h3>Use each visualization for a different question</h3>
          <ul>
            <li><b>Performance:</b> held-out scores. Use the individual Explore and Evaluate pages for the charts.</li>
            <li><b>3D Tree:</b> orbit the fitted tree, zoom, and double-click nodes for inspection.</li>
            <li><b>3D Surface:</b> explore predicted regions in three selected numeric features; observed samples are shown over the regions.</li>
            <li><b>3D Scatter:</b> examine the same selected feature axes, colored by the observed target class.</li>
            <li><b>2D Decision Boundary:</b> see predicted classes across two features while points show observed rows. Other features are held at representative values for the projection.</li>
            <li><b>Feature Importance:</b> compare each feature’s accumulated contribution to impurity reduction. It is model-specific and does not prove causation.</li>
            <li><b>Confusion Matrix:</b> rows are actual classes and columns are predictions; diagonal cells are correct, off-diagonal cells show which classes are confused.</li>
            <li><b>Regression Diagnostics:</b> compare actual versus predicted values and inspect unusually large residuals.</li>
            <li><b>Learning Curve / Performance:</b> review training-vs-validation behavior and class-level metrics. Scores describe the evaluation split, not a guarantee of future performance.</li>
          </ul>
        </article>
        <article className="guide-card">
          <span className="guide-card-number">06</span><h3>A reliable workflow in this app</h3>
          <ol>
            <li>Open <b>Dataset</b>, upload a CSV, confirm the target, and inspect missing cells. Choose mean, median, or mode imputation for numeric feature gaps; categorical gaps use mode.</li>
            <li>Train the selected dataset, then open Hyperparameters to adjust depth, minimum samples per leaf, and pruning alpha.</li>
            <li>Choose <b>Apply settings &amp; retrain</b> to fit the model. The page’s tree and scores update only after training finishes.</li>
            <li>Start with a shallow tree and inspect its rules. Increase depth in small increments, retrain, then compare validation performance and tree size.</li>
            <li>Use the confusion matrix to identify class-specific errors and the prediction trace to understand individual row paths.</li>
            <li>Check that the evaluation is appropriate for the problem. Avoid leakage from future information, IDs, or features that encode the answer.</li>
          </ol>
        </article>
        <article className="guide-card guide-card-wide">
          <span className="guide-card-number">07</span><h3>Strengths, limitations, and interpretation cautions</h3>
          <p><b>Strengths:</b> a single tree can express nonlinear thresholds and feature interactions, needs little feature scaling, and can be explained as a path of rules. It handles mixed decision logic naturally and provides a useful baseline.</p>
          <p><b>Limitations:</b> small data changes can produce a different tree; greedy splits do not guarantee a globally optimal tree; deep trees can overfit; and one tree may be less accurate than an ensemble. Feature importance can favor features with many possible split points and should be interpreted alongside domain knowledge and validation results.</p>
          <p><b>Before trusting a result:</b> verify the target and feature columns, check class balance and missing-value handling, use a representative holdout or cross-validation, compare relevant metrics, and keep the model’s intended use and costs of errors in mind. This visualizer is an educational and exploratory aid, not a substitute for domain review.</p>
        </article>
      </div>
    </section>
  );
}

export default App;
