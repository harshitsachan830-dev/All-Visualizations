# Model Mind · CatBoost Lab

A React dashboard and FastAPI service for exploring CatBoost training, evaluation, feature importance, SHAP explanations, and dataset quality. Visualizations are generated from an uploaded CSV and fitted model; unavailable results are shown as clear empty states instead of fabricated example charts.

The workspace is organized into separate **Dataset**, **Training**, **Evaluation**, **Explain AI**, **3D Explorer**, **Tuning**, and **CatBoost Guide** sections. It has white light mode and near-black dark mode, with blue/cyan accents, responsive layouts, and high-resolution interactive charts.

## Requirements

- Node.js 20.19+ or 22.12+
- Python 3.10–3.13 (CatBoost wheels may not be available for every newer Python release)

## Run locally

In one terminal, create a virtual environment and start the API:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

In another terminal, install and start the frontend:

```sh
npm install
npm run dev
```

Open the Vite URL printed in the terminal (normally `http://localhost:5173`). The Vite development server proxies `/api` requests to FastAPI on port 8000. Health and interactive OpenAPI docs are available at `http://localhost:8000/api/health` and `http://localhost:8000/docs`.

Run backend workflow tests with `python -m pip install -r requirements-dev.txt` followed by `python -m unittest discover -s tests -v`.

## Deploy on Render

The repository includes a Blueprint at `CatBoost/render.yaml` that defines a static frontend and a Python API service. In Render, choose **New + → Blueprint**, connect `harshitsachan830-dev/All-Visualizations`, and set the Blueprint file path to `CatBoost/render.yaml`. Render builds both services and wires the frontend API URL and backend CORS origin automatically. When deployment finishes, open the `catboost-frontend` static-site URL.

Uploads, trained models, and experiment history are held in API process memory; they are cleared whenever the API restarts or its free instance spins down. Use a paid Render web-service instance for a more reliable training experience. Do not treat the service's temporary filesystem as permanent dataset storage.

## CSV upload and missing values

Open **Dataset** and choose a `.csv` file (maximum 20 MB, 500,000 rows, and 500 columns). The API returns column types, unique counts, missing counts and percentages, numeric histograms and quartiles, categorical counts, target distribution, and the first 100 records. The final CSV column is selected as the initial target; change it before training if needed.

When missing values are found, **Data → Dataset setup** shows the affected columns. Choose **Mean** or **Median** for numeric columns, **Mode** for numeric or categorical columns, or **Recommended** for median on numeric columns and mode on categorical columns. Select one or more columns and use **Preview fill** to see the replacement values before applying them. Target labels and entirely empty columns are excluded. **Download current CSV** saves the updated data, and the lab uses the same data for subsequent training.

The Dataset page also has three built-in examples: customer churn (binary classification), house prices (regression), and flower species (multiclass classification). Selecting a sample loads it through the same API flow as a user-uploaded CSV. Feature summaries and charts always reflect the active dataset.

## Visualization workspace

**Customer Lab** opens automatically when the API starts. Its [CSV](public/samples/customer-lab.csv) has 780 synthetic rows, six numeric predictors, three categorical predictors, and a small number of intentionally missing inputs. The sidebar **Pre-trained model** selector switches between renewal classification, three-class account outcome, and next-month spend regression. All three use the same CSV and exclude the other outcome columns from their inputs.

The demo ships with native CatBoost model files, validation row assignments, metrics, and four saved tuning runs per outcome with three-fold cross-validation. The API loads these artifacts at startup and computes each requested chart from the saved model. Upload a different CSV or choose another sample to use manual training. To regenerate the demo artifacts intentionally, run `python -m scripts.build_demo` from the CatBoost directory in the Python environment.

| Workspace | Available views |
| --- | --- |
| Dataset | Histogram, density, cumulative proportion, box/violin/strip, scatter, density, scatter matrix, Pearson/Spearman and Cramér V, missingness, category combinations, parallel coordinates and parallel categories |
| Algorithm | Illustrated inference pipeline, ordered versus naive category rates, numeric borders and one-hot examples, log loss and gradient, and a staged boosting exercise |
| Training and Trees | Train/validation curves, exact per-row prefix scores, 2D and 3D symmetric trees, leaf counts and outputs, path highlighting, native numeric borders and a forest map |
| 3D Explorer | 2D slices and contours, held-out overlays, 3D surfaces and volumes, ICE/PDP, PCA, t-SNE and held-out 4D/5D scatter with color and size |
| Evaluation | Confusion counts, ROC/PR, classification thresholds, score histograms, calibration, lift and gains, ternary class probabilities, regression residual diagnostics and selectable rows |
| Explain AI | Native importance, SHAP overview and waterfall, 2D/3D dependence, global interactions, held-out permutation importance and what-if edits |
| Tuning | Run history, measured heatmap and 3D landscape, Pareto plot, parallel coordinates, learning curve overlays and optional fold distributions |

The default light theme uses larger chart canvases and high contrast labels. Charts in the lab include fullscreen, Plotly PNG export, JSON, and CSV where series expose coordinates. Many views include a readable value table. The extra dimensions in 4D/5D scatter use marker color and size. Conceptual lessons are marked separately from native model outputs.

Numeric missing values remain native CatBoost NaNs. Missing categories receive a dataset-specific sentinel. Reference medians and modes come from the training partition; explicitly selected anchor rows use their own feature values. Evaluation and tuning use validation data and should be followed by an independent test for final performance estimates.

The browser keeps a workspace identifier in tab storage. Visitors use separate workspaces and can reload their work while the same API process is running. Workspaces expire after one hour without API activity. This setup uses a single server process and temporary memory. This version supports symmetric trees, CPU training, binary/multiclass classification and regression. UMAP, ranking, uncertainty, and background training jobs remain outside this implementation.

## API

All application routes are under `/api`:

| Route | Purpose |
| --- | --- |
| `GET /health` | Service and CatBoost availability |
| `GET /dataset?target=...&task=...` | Dataset schema, target profile, missingness, feature distributions, and preview |
| `POST /dataset/upload` | Parse and inspect a CSV multipart upload |
| `POST /dataset/impute/preview` | Preview replacements for selected columns |
| `POST /dataset/impute` | Apply mean, median, mode, or recommended fills |
| `GET /dataset/csv` | Download the current CSV |
| `POST /train` | Train CatBoost and return task-specific validation metrics, evaluation data, history, and importance |
| `GET /ordered-step` | Permutation and ordered target-statistic details for one row |
| `GET /boundary` | 41 × 41 prediction grid and sampled observations for two numeric model features |
| `GET /importance` | Model feature-importance scores |
| `GET /shap` | Per-row SHAP values, baseline, and global SHAP ranking |
| `POST /predict` | Prediction, probabilities, and SHAP contributions for one row |
| `GET /experiments`, `POST /experiments` | Experiment history and model runs |

Training request example:

```json
{
  "target": "Churn",
  "task": "classification",
  "iterations": 200,
  "depth": 6,
  "learning_rate": 0.05
}
```

The browser sends its private workspace identifier in the `X-Lab-Workspace` request header. To isolate API calls made outside the browser, send a UUID v4 in the same header. Headerless requests use the default local API workspace. Restarting the API clears all active workspaces. Uploaded files are parsed in memory and are not persisted.

## Project layout

```text
backend/main.py           FastAPI routes and CatBoost lifecycle
src/dashboard.tsx         Section navigation and model workflow
src/DatasetExplorer.tsx   Dataset profiles, distributions, and missingness
src/ModelEvaluation.tsx   Task-aware held-out evaluation plots
src/Explainability.tsx    Feature ranking, SHAP summary, and waterfall
src/BoundaryExplorer.tsx  2D model response heatmap
src/ModelSurface3D.tsx    Lazy-loaded Three.js response surface
src/CatBoostGuide.tsx     In-app CatBoost usage and parameter guide
src/ExperimentRunner.tsx  CatBoost experiment runner/history
src/dashboard-v2.css      Responsive light/dark design system
tests/test_api.py         Upload, imputation, and model workflow tests
context.md                Product scope and API contracts
```