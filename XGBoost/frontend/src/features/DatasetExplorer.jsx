import { useState, useMemo } from "react";
import { fetchSampleCsv } from "../services/api";
import { parseCsvContent } from "../services/csvParser";

export default function DatasetExplorer({
  file,
  setFile,
  preview,
  setPreview,
  target,
  setTarget,
  task,
  setTask,
  imputationStrategy = "median",
  setImputationStrategy,
  error,
  setError,
  onProceedToTraining,
  onOpenStudio,
  sampleDatasets = [],
}) {
  const [loadingSample, setLoadingSample] = useState(false);
  const [tableSearch, setTableSearch] = useState("");
  const [page, setPage] = useState(0);
  const pageSize = 8;


  async function handleFileInput(e) {
    const selected = e.target.files?.[0];
    if (!selected) return;
    setError("");

    if (selected.size > 30 * 1024 * 1024) {
      setError("Choose a CSV smaller than 30 MB.");
      return;
    }
    if (!selected.name.toLowerCase().endsWith(".csv")) {
      setError("Please select a standard CSV file.");
      return;
    }

    try {
      const text = await selected.text();
      const parsed = parseCsvContent(text, selected.name);
      setFile(selected);
      setPreview(parsed);
      setPage(0);
      setTableSearch("");
      setTarget(parsed.defaultTarget);
      setTask(parsed.suggestedTask);
    } catch (err) {
      setError(err.message || "Failed to parse CSV file.");
    }
  }

  async function handleLoadSample(sampleId) {
    setError("");
    setLoadingSample(true);
    try {
      const csvText = await fetchSampleCsv(sampleId);
      const parsed = parseCsvContent(csvText, `${sampleId}.csv`);
      const blob = new Blob([csvText], { type: "text/csv" });
      const syntheticFile = new File([blob], `${sampleId}.csv`, { type: "text/csv" });

      setFile(syntheticFile);
      setPreview(parsed);
      setPage(0);
      setTableSearch("");
      setTarget(parsed.defaultTarget);
      setTask(parsed.suggestedTask);
    } catch (err) {
      setError(`Failed to load sample dataset: ${err.message}`);
    } finally {
      setLoadingSample(false);
    }
  }

  // Filtered preview rows
  const filteredRows = useMemo(() => {
    if (!preview?.rows) return [];
    if (!tableSearch.trim()) return preview.rows;
    const term = tableSearch.toLowerCase();
    return preview.rows.filter((r) => r.some((cell) => cell.toLowerCase().includes(term)));
  }, [preview, tableSearch]);

  const totalPages = Math.ceil((filteredRows.length || 1) / pageSize);
  const currentRows = filteredRows.slice(page * pageSize, (page + 1) * pageSize);

  return (
    <div className="section-container dataset-workspace">
      <div className="dataset-hero">
        <div>
          <span className="dataset-kicker">Data workspace</span>
          <h2>Dataset explorer</h2>
          <p>Inspect your data, choose what to predict, and explore the fitted model.</p>
        </div>
        {preview && <div className="dataset-hero-actions">
          {onOpenStudio && <button type="button" className="primary-button" onClick={onOpenStudio}>Explore 3D model →</button>}
          <button type="button" className={onOpenStudio ? "studio-secondary" : "primary-button"} onClick={onProceedToTraining}>
            {onOpenStudio ? "Training settings" : "Configure training →"}
          </button>
        </div>}
      </div>

      <div className="data-config-grid">
        <section className="dataset-source" aria-labelledby="dataset-source-title">
          <div><h3 id="dataset-source-title">Data source</h3><p>Use a sample or upload a CSV up to 30 MB.</p></div>
          <label className="dataset-sample">
            Sample dataset
            <select aria-label="Sample dataset" value="" disabled={loadingSample || !sampleDatasets.length}
              onChange={(event) => { if (event.target.value) void handleLoadSample(event.target.value); }}>
              <option value="" disabled>{loadingSample ? "Loading sample…" : "Choose a sample"}</option>
              {sampleDatasets.map((sample) => <option key={sample.id} value={sample.id}>{sample.name}</option>)}
            </select>
          </label>
          <div className="dataset-file">
            <div><span>{file ? "Active file" : "Your data"}</span><strong>{file?.name || "No CSV selected"}</strong></div>
            <label className="studio-secondary dataset-upload">
              Upload CSV
              <input type="file" aria-label="Upload CSV" accept=".csv,text/csv" onChange={(event) => { void handleFileInput(event); event.target.value = ""; }} />
            </label>
          </div>
          {preview && <div className="dataset-summary">
            <div><span>Rows</span><strong>{preview.rowCount.toLocaleString()}</strong></div>
            <div><span>Columns</span><strong>{preview.columns.length}</strong></div>
            <div><span>Missing cells</span><strong>{preview.missingCells.toLocaleString()}</strong></div>
          </div>}
        </section>

        {preview && (
          <div className="target-config-card">
            <h3>Prediction setup</h3>
            <p>Choose the column the model should predict.</p>

            <div className="control-row">
              <label>Target Column (Y)</label>
              <select
                value={target}
                onChange={(e) => {
                  const newTarget = e.target.value;
                  setTarget(newTarget);
                  const p = preview.profiles.find((x) => x.column === newTarget);
                  if (p?.type === "Categorical" || (p?.unique && p.unique <= 10)) {
                    setTask("classification");
                  } else {
                    setTask("regression");
                  }
                }}
              >
                {preview.columns.map((c) => (
                  <option key={c} value={c}>
                    {c} ({preview.profiles.find((x) => x.column === c)?.type})
                  </option>
                ))}
              </select>
            </div>

            <div className="control-row">
              <label>Task Type</label>
              <div className="task-toggle-group">
                <button
                  type="button"
                  className={`task-btn ${task === "regression" ? "active" : ""}`}
                  onClick={() => setTask("regression")}
                >
                  ◈ Regression (Continuous)
                </button>
                <button
                  type="button"
                  className={`task-btn ${task === "classification" ? "active" : ""}`}
                  onClick={() => setTask("classification")}
                >
                  ◉ Classification (Discrete)
                </button>
              </div>
            </div>

            <div className="control-row">
              <label>Missing Value Imputation</label>
              <div className="task-toggle-group">
                <button
                  type="button"
                  className={`task-btn ${imputationStrategy === "median" ? "active" : ""}`}
                  onClick={() => setImputationStrategy && setImputationStrategy("median")}
                  title="Fills missing numeric values with column median (robust to outliers)"
                >
                  Median (Default)
                </button>
                <button
                  type="button"
                  className={`task-btn ${imputationStrategy === "mean" ? "active" : ""}`}
                  onClick={() => setImputationStrategy && setImputationStrategy("mean")}
                  title="Fills missing numeric values with column average"
                >
                  Mean (Average)
                </button>
                <button
                  type="button"
                  className={`task-btn ${imputationStrategy === "mode" ? "active" : ""}`}
                  onClick={() => setImputationStrategy && setImputationStrategy("mode")}
                  title="Fills missing values with most frequent occurrence"
                >
                  Mode (Frequent)
                </button>
                <button
                  type="button"
                  className={`task-btn ${imputationStrategy === "zero" ? "active" : ""}`}
                  onClick={() => setImputationStrategy && setImputationStrategy("zero")}
                  title="Fills missing values with zero"
                >
                  Zero (0.0)
                </button>
              </div>
            </div>

          </div>
        )}
      </div>

      {preview && (
        <>
          <div className="table-card">
            <div className="table-card-header">
              <div>
                <h3>Feature Schema & Distribution Metrics</h3>
                <p>Auditing column types, variance, and null rates across the dataset</p>
              </div>
            </div>
            <div className="table-wrapper">
              <table className="custom-table">
                <thead>
                  <tr>
                    <th>Column Name</th>
                    <th>Inferred Type</th>
                    <th>Missing Count</th>
                    <th>Missing %</th>
                    <th>Unique Values</th>
                    <th>Min</th>
                    <th>Max</th>
                    <th>Mean</th>
                  </tr>
                </thead>
                <tbody>
                  {preview.profiles.map((p) => (
                    <tr key={p.column} className={p.column === target ? "target-row" : ""}>
                      <td>
                        <strong>{p.column}</strong>
                        {p.column === target && <span className="target-tag">Target</span>}
                      </td>
                      <td>
                        <span className={`type-badge ${p.type.toLowerCase()}`}>{p.type}</span>
                      </td>
                      <td>{p.missing}</td>
                      <td>
                        <span className={Number(p.missingPct) > 10 ? "missing-pct missing-high" : "missing-pct missing-ok"}>
                          {p.missingPct}%
                        </span>
                      </td>
                      <td>{p.unique}</td>
                      <td>{p.min}</td>
                      <td>{p.max}</td>
                      <td>{p.mean}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Interactive Data Preview */}
          <div className="table-card">
            <div className="table-card-header">
              <div>
                <h3>Interactive Data Preview ({filteredRows.length} rows)</h3>
                <p>Inspect sample row values across all features</p>
              </div>
              <div className="table-search-box">
                <input
                  type="text"
                  placeholder="Filter rows by keyword..."
                  value={tableSearch}
                  onChange={(e) => {
                    setTableSearch(e.target.value);
                    setPage(0);
                  }}
                />
              </div>
            </div>

            <div className="table-wrapper">
              <table className="custom-table preview-table">
                <thead>
                  <tr>
                    <th>#</th>
                    {preview.columns.map((c) => (
                      <th key={c} className={c === target ? "target-col-head" : ""}>
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {currentRows.map((r, rIdx) => (
                    <tr key={rIdx}>
                      <td className="row-num">{page * pageSize + rIdx + 1}</td>
                      {preview.columns.map((_, cIdx) => (
                        <td key={cIdx} className={preview.columns[cIdx] === target ? "target-col-cell" : ""}>
                          {r[cIdx] !== undefined && r[cIdx] !== "" ? r[cIdx] : <i className="null-text">null</i>}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Pagination Controls */}
            <div className="table-pagination">
              <span>
                Showing page {page + 1} of {Math.max(1, totalPages)}
              </span>
              <div className="page-buttons">
                <button
                  disabled={page === 0}
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                >
                  ← Previous
                </button>
                <button
                  disabled={page >= totalPages - 1}
                  onClick={() => setPage((p) => p + 1)}
                >
                  Next →
                </button>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
