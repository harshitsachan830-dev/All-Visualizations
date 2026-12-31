import { useState, useEffect, useRef } from "react";
import "./App.css";
import "./studio.css";
import { PanelLeft, Sun, Moon } from "lucide-react";
import { parseCsvContent } from "./services/csvParser";

import {
  checkBackendHealth,
  fetchSampleDatasets,
  fetchSampleCsv,
  fetchPretrainedResult,
  trainModelApi,
  getActivePort,
  setActivePort,
  getApiBase,
  setApiBase,
} from "./services/api";

import DatasetExplorer from "./features/DatasetExplorer";
import TrainingSection from "./features/TrainingSection";
import Studio3D from "./features/Studio3D";
import Studio2D from "./features/Studio2D";
import ExplainabilityStudio from "./features/ExplainabilityStudio";
import WhatIfPredictor from "./features/WhatIfPredictor";
import ModelBenchmark from "./features/ModelBenchmark";
import ReportsSection from "./features/ReportsSection";
import TheorySection from "./features/TheorySection";

export default function App() {
  // Theme State with localStorage persistence
  const [theme, setTheme] = useState(() => {
    return localStorage.getItem("modelmind_theme") || "light";
  });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("modelmind_theme", theme);
  }, [theme]);

  function toggleTheme() {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  }

  // Navigation State — open directly into 3D Studio
  const [activeTab, setActiveTab] = useState("studio3d");
  const [sidebarHidden, setSidebarHidden] = useState(false);
  const datasetEdited = useRef(false);

  function navigate(id) {
    setActiveTab(id);
    window.scrollTo(0, 0);
  }

  function changeSetup(setter, value) {
    datasetEdited.current = true;
    setter(value);
    setResult(null);
    setPredictionHistory([]);
  }

  // Dataset State
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [target, setTarget] = useState("");
  const [task, setTask] = useState("regression");
  const [imputationStrategy, setImputationStrategy] = useState("median");
  const [sampleDatasets, setSampleDatasets] = useState([]);

  // Model & Training State
  const [training, setTraining] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [hyperparams, setHyperparams] = useState({
    n_estimators: 150,
    max_depth: 5,
    learning_rate: 0.05,
    subsample: 1.0,
    colsample_bytree: 1.0,
  });

  // History State
  const [predictionHistory, setPredictionHistory] = useState([]);

  // Backend Health & Port State
  const [backendHealth, setBackendHealth] = useState({ connected: false, port: getActivePort() });

  // Initial check on mount — auto-loads default demo dataset + pre-trained model
  useEffect(() => {
    async function init() {
      const health = await checkBackendHealth();
      setBackendHealth(health);

      const samples = await fetchSampleDatasets();
      setSampleDatasets(samples);

      // Auto-load default demo dataset
      try {
        const csvText = await fetchSampleCsv("employee_attrition");
        const parsed = parseCsvContent(csvText, "employee_attrition_demo.csv");
        const blob = new Blob([csvText], { type: "text/csv" });
        const syntheticFile = new File([blob], "employee_attrition_demo.csv", { type: "text/csv" });
        if (datasetEdited.current) return;
        setFile(syntheticFile);
        setPreview(parsed);
        setTarget("attrition");
        setTask("classification");
      } catch {
        // Silently skip if backend not ready yet
      }

      // Auto-load pre-trained model result so all visualizations work immediately
      try {
        const pretrained = await fetchPretrainedResult();
        if (datasetEdited.current) return;
        setResult(pretrained);
        if (pretrained.task) setTask(pretrained.task);
        if (pretrained.target) setTarget(pretrained.target);
      } catch {
        // Silently skip — user can still train manually
      }
    }
    init();
  }, []);

  // Train action
  async function handleTrain() {
    if (!file || !target) {
      setError("Please select a dataset and target feature first.");
      setActiveTab("dataset");
      return;
    }

    setTraining(true);
    setError("");
    try {
      const data = await trainModelApi({
        file,
        target,
        task,
        imputation_strategy: imputationStrategy,
        ...hyperparams,
      });
      setResult(data);
    } catch (err) {
      setError(err.message || "Model training failed.");
    } finally {
      setTraining(false);
    }
  }

  // Configure or toggle active backend URL
  async function handleApiConfigure() {
    const isLocal =
      typeof window !== "undefined" &&
      (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1");

    if (isLocal) {
      const nextPort = backendHealth.port === "8000" ? "8001" : "8000";
      setActivePort(nextPort);
      const health = await checkBackendHealth();
      setBackendHealth(health);
    } else {
      const current = getApiBase();
      const input = window.prompt(
        "ModelMind Backend API URL:\n(Enter your Render Web Service URL, e.g. https://xgboostapi.onrender.com)",
        current
      );
      if (input !== null) {
        setApiBase(input);
        const health = await checkBackendHealth();
        setBackendHealth(health);
      }
    }
  }

  const navItems = [
    { id: "dataset", label: "Dataset", icon: "▤" },
    { id: "training", label: "Training", icon: "⚙" },
    { id: "studio3d", label: "3D studio", icon: "◇" },
    { id: "studio2d", label: "2D studio", icon: "▦" },
    { id: "explain", label: "Explain predictions", icon: "◉" },
    { id: "whatif", label: "What-if analysis", icon: "↘" },
    { id: "benchmark", label: "Compare models", icon: "⇄" },
    { id: "reports", label: "Reports & export", icon: "▣" },
    { id: "theory", label: "XGBoost guide", icon: "≡" },
  ];

  return (
    <div className={`app-shell xgb-studio ${sidebarHidden ? "rail-hidden" : ""}`}>
      <aside className="sidebar" id="studio-navigation">
        <div className="brand">
          <div className="brand-icon" aria-hidden="true">M</div>
          <div><h2>ModelMind</h2><span>XGBoost Studio</span></div>
        </div>

        <nav className="nav-list" aria-label="Studio views">
          {navItems.map((item, index) => (
            <div key={item.id} className="studio-nav-group">
              {[0, 2, 7].includes(index) && <div className="nav-label">{index === 0 ? "Build" : index === 2 ? "Analyze" : "Resources"}</div>}
              <button className={`nav-item ${activeTab === item.id ? "selected" : ""}`}
                aria-current={activeTab === item.id ? "page" : undefined} onClick={() => navigate(item.id)}>
                <span className="nav-symbol" aria-hidden="true">{item.icon}</span>
                <span>{item.label}</span>
              </button>
            </div>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className={`status-dot ${result ? "dot-trained" : "dot-idle"}`} />
          <div className="sidebar-status-meta">
            <strong>{result ? "XGBoost Model Fitted" : preview ? "Dataset Loaded" : "System Ready"}</strong>
            <span>
              {result
                ? `${result.hyperparameters?.n_estimators || 150} Trees · Depth ${result.hyperparameters?.max_depth || 5}`
                : preview
                ? `${preview.rowCount} rows · ${preview.columns.length} cols`
                : "Select or upload a dataset"}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="main-area">
        {/* Top Header Bar */}
        <header className="topbar">
          <div className="studio-location">
            <button className="studio-icon-button rail-toggle" aria-label={sidebarHidden ? "Show navigation" : "Hide navigation"}
              aria-expanded={!sidebarHidden} aria-controls="studio-navigation"
              onClick={() => setSidebarHidden((hidden) => !hidden)}><PanelLeft size={18} /></button>
            <div className="breadcrumb">XGBoost <span>/</span> <strong>{navItems.find((n) => n.id === activeTab)?.label}</strong></div>
            <select className="studio-mobile-nav" aria-label="Studio view" value={activeTab} onChange={(event) => navigate(event.target.value)}>
              {navItems.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
            </select>
          </div>

          <div className="top-actions">
            {result && (
              <div className="top-task-badge">
                <span className={`tag-pill ${result.task}`}>{result.task.toUpperCase()}</span>
                <span className="top-target-text">Target: <strong>{result.target}</strong></span>
              </div>
            )}

            {/* Backend Health & API Configure */}
            <button
              className="status-pill-btn"
              onClick={handleApiConfigure}
              title={`API: ${backendHealth.url || "http://127.0.0.1:8000"} — Click to configure/switch`}
            >
              <i className={backendHealth.connected ? "dot-active" : "dot-inactive"} />
              API: {backendHealth.connected ? "Connected" : "Offline"}
            </button>

            <button className="studio-icon-button" onClick={toggleTheme}
              aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}>
              {theme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
            </button>
          </div>
        </header>

        {/* Global Error Banner */}
        {error && (
          <div className="global-error-banner">
            <span>⚠ {error}</span>
            <button onClick={() => setError("")}>✕</button>
          </div>
        )}

        {/* Section Router */}
        <div className="content-view">
          {activeTab === "dataset" && (
            <DatasetExplorer
              file={file}
              setFile={(value) => changeSetup(setFile, value)}
              preview={preview}
              setPreview={setPreview}
              target={target}
              setTarget={(value) => changeSetup(setTarget, value)}
              task={task}
              setTask={(value) => changeSetup(setTask, value)}
              imputationStrategy={imputationStrategy}
              setImputationStrategy={(value) => changeSetup(setImputationStrategy, value)}
              error={error}
              setError={setError}
              sampleDatasets={sampleDatasets}
              onProceedToTraining={() => navigate("training")}
              onOpenStudio={result ? () => navigate("studio3d") : undefined}
            />
          )}

          {activeTab === "training" && (
            <TrainingSection
              file={file}
              target={target}
              task={task}
              imputationStrategy={imputationStrategy}
              setImputationStrategy={setImputationStrategy}
              training={training}
              onTrain={handleTrain}
              result={result}
              error={error}
              hyperparams={hyperparams}
              setHyperparams={setHyperparams}
              onOpen3D={() => setActiveTab("studio3d")}
              onOpen2D={() => setActiveTab("studio2d")}
            />
          )}

          {activeTab === "studio3d" && (
            <Studio3D result={result} task={task} theme={theme} />
          )}

          {activeTab === "studio2d" && (
            <Studio2D result={result} task={task} theme={theme} />
          )}

          {activeTab === "explain" && (
            <ExplainabilityStudio result={result} theme={theme} />
          )}

          {activeTab === "whatif" && (
            <WhatIfPredictor
              result={result}
              task={task}
              onAddPredictionToHistory={(entry) =>
                setPredictionHistory((prev) => [entry, ...prev.slice(0, 49)])
              }
            />
          )}

          {activeTab === "benchmark" && (
            <ModelBenchmark
              currentFile={file}
              currentTarget={target}
              currentTask={task}
              theme={theme}
            />
          )}

          {activeTab === "reports" && (
            <ReportsSection
              result={result}
              task={task}
              predictionHistory={predictionHistory}
            />
          )}

          {activeTab === "theory" && (
            <TheorySection theme={theme} />
          )}
        </div>


      </main>
    </div>
  );
}
