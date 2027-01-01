import { useEffect, useState } from "react";
import { API_BASE_URL } from "./api.js";

export const CLASS_COLORS = ["#16a765", "#2583f5", "#ef4444", "#8b5cf6", "#d97706"];

const COLORS = ["#267ce7", "#ed4b52"];
const number = (value) => new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 }).format(value);

export function continuousColor(value, min, max) {
  const fraction = Math.max(0, Math.min(1, (Number(value) - min) / (max - min || 1)));
  return `hsl(${220 - 188 * fraction}, 72%, 49%)`;
}

export function TargetScale({ min, max, label }) {
  return (
    <div className="target-scale" aria-label={`${label}: ${number(min)} to ${number(max)}`}>
      <strong>{label}</strong>
      <span>{number(min)}</span>
      <i aria-hidden="true" />
      <span>{number(max)}</span>
    </div>
  );
}

function Axes({ title, xLabel, yLabel, xRange, yRange, children }) {
  const width = 760, height = 390;
  const area = { left: 78, top: 24, right: 728, bottom: 328 };
  const position = (value, range) => (value - range[0]) / (range[1] - range[0] || 1);
  const x = (value) => area.left + position(value, xRange) * (area.right - area.left);
  const y = (value) => area.bottom - position(value, yRange) * (area.bottom - area.top);
  const ticks = (range) => Array.from({ length: 5 }, (_, i) => range[0] + i * (range[1] - range[0]) / 4);
  return (
    <svg className="diagnostic-chart" viewBox={`0 0 ${width} ${height}`} role="group" aria-label={title}>
      {ticks(yRange).map((value) => (
        <g key={value}>
          <line className="chart-grid-line" x1={area.left} x2={area.right} y1={y(value)} y2={y(value)} />
          <text className="chart-tick" x={area.left - 8} y={y(value) + 4} textAnchor="end">{number(value)}</text>
        </g>
      ))}
      {ticks(xRange).map((value) => <text key={value} className="chart-tick" x={x(value)} y={area.bottom + 20} textAnchor="middle">{number(value)}</text>)}
      <text className="chart-axis-title" x={(area.left + area.right) / 2} y={height - 14} textAnchor="middle">{xLabel}</text>
      <text className="chart-axis-title" transform="translate(18 175) rotate(-90)" textAnchor="middle">{yLabel}</text>
      {children({ x, y })}
    </svg>
  );
}

export function RegressionDiagnostics({ result, onInspect }) {
  const [view, setView] = useState("fit");
  const rows = result.evaluation_rows ?? [];
  if (!rows.length) return <p className="chart-empty">Train a regression tree to see held-out errors.</p>;
  const low = Math.min(...rows.flatMap(({ actual, predicted }) => [actual, predicted]));
  const high = Math.max(...rows.flatMap(({ actual, predicted }) => [actual, predicted]));
  const padding = (high - low || 1) * 0.04;
  const limits = [low - padding, high + padding];
  const residualLimit = Math.max(...rows.map(({ actual, predicted }) => Math.abs(actual - predicted)), 1e-8) * 1.05;
  const fit = view === "fit";
  const largestErrors = [...rows].sort((a, b) => Math.abs(b.actual - b.predicted) - Math.abs(a.actual - a.predicted)).slice(0, 5);
  return (
    <section className="panel focused-panel">
      <div className="section-heading">
        <div><h2>Regression Diagnostics</h2><p>{rows.length} held-out rows. Select a point to inspect the tree’s prediction.</p></div>
      </div>
      <div className="diagnostic-switch">
        <button type="button" className="mode-button" aria-pressed={fit} onClick={() => setView("fit")}>Actual vs. predicted</button>
        <button type="button" className="mode-button" aria-pressed={!fit} onClick={() => setView("residual")}>Residuals</button>
      </div>
      <Axes title={fit ? "Actual versus predicted values" : "Residuals versus predicted values"}
        xLabel={fit ? `Actual ${result.dataset.target}` : `Predicted ${result.dataset.target}`}
        yLabel={fit ? `Predicted ${result.dataset.target}` : "Residual (actual − predicted)"}
        xRange={limits} yRange={fit ? limits : [-residualLimit, residualLimit]}>
        {({ x, y }) => (
          <>
            <line className="diagnostic-reference" x1={x(limits[0])} x2={x(limits[1])} y1={y(fit ? limits[0] : 0)} y2={y(fit ? limits[1] : 0)} />
            {rows.map(({ row_index, actual, predicted }) => {
              const label = `Row ${row_index + 1}: actual ${number(actual)}, predicted ${number(predicted)}, error ${number(actual - predicted)}`;
              return (
                <circle key={row_index} className="diagnostic-point" cx={x(fit ? actual : predicted)} cy={y(fit ? predicted : actual - predicted)}
                  r="5" role="button" tabIndex={0} aria-label={label} onClick={() => onInspect(row_index)}
                  onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onInspect(row_index); } }}>
                  <title>{label}</title>
                </circle>
              );
            })}
          </>
        )}
      </Axes>
      <div className="table-scroll">
        <table className="report-table">
          <caption>Largest held-out errors</caption>
          <thead><tr><th scope="col">Row</th><th scope="col">Actual</th><th scope="col">Predicted</th><th scope="col">Residual</th></tr></thead>
          <tbody>{largestErrors.map(({ row_index, actual, predicted }) => (
            <tr key={row_index}>
              <th scope="row"><button className="subtle-link" onClick={() => onInspect(row_index)}>Inspect row {row_index + 1}</button></th>
              <td>{number(actual)}</td><td>{number(predicted)}</td><td>{number(actual - predicted)}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
    </section>
  );
}

export function DepthComparison({ result, TreeDiagram }) {
  const points = result.depth_curve ?? [];
  const [first, setFirst] = useState(1);
  const [second, setSecond] = useState(result.complexity.requested_max_depth);
  if (!points.length) return null;
  const scoreLabel = result.task === "regression" ? "R²" : "Accuracy";
  const minimum = Math.min(0, ...points.flatMap(({ training_score, validation_score }) => [training_score, validation_score]));
  return (
    <section className="panel depth-comparison">
      <div className="section-heading"><div><h2>Depth comparison</h2><p>Same data split, different maximum depths. Compare held-out scores and the number of leaves.</p></div></div>
      <Axes title="Training and held-out scores by maximum tree depth" xLabel="Maximum depth" yLabel={scoreLabel}
        xRange={[points[0].depth, points.at(-1).depth]} yRange={[minimum, 1]}>
        {({ x, y }) => ["training_score", "validation_score"].map((key, i) => (
          <g key={key} stroke={COLORS[i]}>
            <polyline fill="none" strokeWidth="3" points={points.map((point) => `${x(point.depth)},${y(point[key])}`).join(" ")} />
            {points.map((point) => <circle key={point.depth} cx={x(point.depth)} cy={y(point[key])} r="4" fill={COLORS[i]}><title>Depth {point.depth}: {number(point[key])}</title></circle>)}
          </g>
        ))}
      </Axes>
      <div className="chart-legend"><span><i className="train" />Training score</span><span><i className="validation" />Held-out score</span></div>
      <div className="imputation-controls depth-choices">
        {[[first, setFirst], [second, setSecond]].map(([value, change], index) => {
          const point = points.find(({ depth }) => depth === value) ?? points[0];
          return (
            <div key={index} className="depth-preview">
              <label>Tree {index + 1} maximum depth
                <select value={point.depth} onChange={(event) => change(Number(event.target.value))}>
                  {points.map(({ depth }) => <option key={depth}>{depth}</option>)}
                </select>
              </label>
              <p className="table-footnote">{point.leaves} leaves · Training {number(point.training_score)} · Held-out {number(point.validation_score)}. Preview shows up to three levels.</p>
              {point.preview && <TreeDiagram key={point.depth} nodes={point.preview} maxDepth={2} />}
            </div>
          );
        })}
      </div>
    </section>
  );
}

export function ThresholdCurves({ curves = [] }) {
  const [kind, setKind] = useState("roc");
  if (!curves.length) return null;
  const roc = kind === "roc";
  return (
    <section className="panel">
      <div className="section-heading"><div><h2>Classification threshold curves</h2><p>Each line compares one class against all the others on the held-out rows.</p></div></div>
      <div className="diagnostic-switch">
        <button className="mode-button" aria-pressed={roc} onClick={() => setKind("roc")}>ROC</button>
        <button className="mode-button" aria-pressed={!roc} onClick={() => setKind("precision_recall")}>Precision–recall</button>
      </div>
      <Axes title={roc ? "ROC curves" : "Precision–recall curves"} xLabel={roc ? "False positive rate" : "Recall"}
        yLabel={roc ? "True positive rate" : "Precision"} xRange={[0, 1]} yRange={[0, 1]}>
        {({ x, y }) => (
          <>
            {roc && <line className="diagnostic-reference" x1={x(0)} x2={x(1)} y1={y(0)} y2={y(1)} />}
            {curves.map((curve, index) => (
              <polyline key={curve.label} fill="none" strokeWidth="3" stroke={CLASS_COLORS[index % CLASS_COLORS.length]}
                points={curve[kind].map(([horizontal, vertical]) => `${x(horizontal)},${y(vertical)}`).join(" ")} />
            ))}
          </>
        )}
      </Axes>
      <div className="chart-legend">{curves.map(({ label }, index) => <span key={label}><i style={{ background: CLASS_COLORS[index % CLASS_COLORS.length] }} />{label}</span>)}</div>
    </section>
  );
}

export function PredictionLab({ result, rowIndex, onRowChange }) {
  const { features, rows_data: rows, target, feature_categories: categories = {} } = result.dataset;
  const row = rows[rowIndex] ?? rows[0];
  const [draft, setDraft] = useState({});
  const [baseline, setBaseline] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const regression = result.task === "regression";

  async function predict(values, signal) {
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: "POST", signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: result.model_id, features: values }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Prediction could not be calculated.");
    return data;
  }

  useEffect(() => {
    const controller = new AbortController();
    setError("");
    predict(Object.fromEntries(features.map((feature) => [feature, row[feature]])), controller.signal)
      .then(setBaseline)
      .catch((failure) => { if (!controller.signal.aborted) setError(failure.message); });
    return () => controller.abort();
  }, [result, row, features]);

  async function compare(event) {
    event.preventDefault();
    setPending(true);
    setError("");
    try {
      const values = Object.fromEntries(features.map((feature) => [feature, draft[feature] ?? row[feature]]));
      setComparison(await predict(values));
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }

  const displayed = comparison ?? baseline;
  const describeRule = (step) => {
    const options = categories[step.feature];
    if (!options) return `${step.feature} ≤ ${number(step.threshold)}`;
    const left = options.filter((_, index) => index <= step.threshold);
    return `${step.feature} is one of: ${left.join(", ")} (or unseen)`;
  };
  const edited = features.some((feature) => draft[feature] !== undefined && String(draft[feature]) !== String(row[feature]));
  const changedStep = comparison && baseline ? baseline.path.findIndex((step, index) =>
    step.type === "split" && comparison.path[index]?.branch !== step.branch) : -1;

  return (
    <section className="panel focused-panel prediction-lab">
      <div className="section-heading"><div><h2>What-if Prediction</h2><p>Pick a row, change a feature, and follow the tree to see which rule changes.</p></div></div>
      <div className="prediction-controls">
        <label>Dataset row
          <select value={rowIndex} onChange={(event) => onRowChange(Number(event.target.value))}>
            {rows.map((item, index) => <option value={index} key={index}>Row {index + 1} · {String(item[target])}</option>)}
          </select>
        </label>
      </div>
      {error && <p className="error-banner" role="alert">{error}</p>}
      <div className="prediction-compare" aria-live="polite">
        <div><span>Observed {target}</span><strong>{String(row[target])}</strong></div>
        <div><span>Original prediction</span><strong>{baseline?.prediction_name ?? (error ? "Unavailable" : "Tracing…")}</strong></div>
        {comparison && <div><span>What-if prediction</span><strong>{comparison.prediction_name}</strong>
          {regression && <small>Change: {number(comparison.prediction - baseline.prediction)}</small>}</div>}
      </div>
      <form onSubmit={compare}>
        <div className="feature-edit-grid">
          {features.map((feature) => {
            const value = draft[feature] ?? row[feature];
            const change = (event) => {
              setDraft((current) => ({ ...current, [feature]: event.target.value }));
              setComparison(null);
            };
            return (
              <label key={feature}>{feature}
                {categories[feature] ? (
                  <select value={value} onChange={change} disabled={pending}>
                    {!categories[feature].includes(String(row[feature])) && <option value={row[feature]}>{row[feature]} (unseen in training)</option>}
                    {categories[feature].map((option) => <option key={option}>{option}</option>)}
                  </select>
                ) : <input type="number" step="any" required value={value} onChange={change} disabled={pending} />}
              </label>
            );
          })}
        </div>
        <div className="diagnostic-switch">
          <button className="primary-button" disabled={!baseline || !edited || pending}>{pending ? "Comparing…" : "Compare what-if prediction"}</button>
          <button type="button" className="secondary-button" disabled={pending || (!edited && !comparison)} onClick={() => { setDraft({}); setComparison(null); }}>Reset to original</button>
        </div>
      </form>
      {comparison && <p className="table-footnote">{changedStep < 0 ? "The tree followed the original path." : `The first changed branch is step ${changedStep + 1}.`}</p>}
      {displayed?.class_shares?.length > 0 && <p className="table-footnote">Leaf class shares: {displayed.class_shares.map(({ label, share }) => `${label} ${number(share * 100)}%`).join(" · ")}</p>}
      <div className="prediction-path">
        {displayed?.path.map((step, index) => (
          <article className={`path-step ${index === changedStep ? "changed-step" : ""}`} key={step.node_id}>
            <span className="path-step-number">{index + 1}</span>
            <div><strong>{step.type === "leaf" ? `Leaf prediction: ${step.prediction_name}` : describeRule(step)}</strong>
              {step.type === "split" && <p>{categories[step.feature] ? `Category: ${(comparison ? draft[step.feature] : undefined) ?? row[step.feature]}` : `Value: ${number(step.value)}`} → <b>{step.branch}</b>{index === changedStep && " · First changed branch"}</p>}
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}
