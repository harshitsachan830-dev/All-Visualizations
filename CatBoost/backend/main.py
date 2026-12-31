from __future__ import annotations

import io
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from .workspace import WorkspaceMiddleware, active_workspace

try:
    from catboost import CatBoostClassifier, CatBoostError, CatBoostRegressor, Pool
except ImportError:
    CatBoostClassifier = CatBoostRegressor = Pool = None  # type: ignore[assignment,misc]
    CatBoostError = Exception


MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_ROWS = 500_000
MAX_COLUMNS = 500
DEMO_DIR = Path(__file__).resolve().parent / "demo_models"
DEMO_CSV = DEMO_DIR.parent.parent / "public" / "samples" / "customer-lab.csv"
DEMO_PROFILES = {
    "renewal": ("renewal", "classification"),
    "outcome": ("account_outcome", "classification"),
    "spend": ("next_month_spend", "regression"),
}


def initialize_workspace() -> None:
    if active_workspace.get().frame is None and CatBoostClassifier is not None:
        try:
            load_demo("renewal")
        except (OSError, ValueError, KeyError, CatBoostError):
            logging.getLogger(__name__).exception("Could not open the bundled Customer Lab demo")


app = FastAPI(title="CatBoost Visualizer API", version="1.0.0")
app.add_middleware(WorkspaceMiddleware, initialize=initialize_workspace)
frontend_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv("FRONTEND_ORIGINS", "").split(",")
    if origin.strip()
]
frontend_origins = [
    origin if origin.startswith(("http://", "https://")) else f"https://{origin}"
    for origin in frontend_origins
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        *frontend_origins,
    ],
    allow_origin_regex=r"https://catboost-frontend\.onrender\.com",
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

class ImputeRequest(BaseModel):
    method: Literal["recommended", "mean", "median", "mode"]
    columns: list[str] | None = None
    target: str | None = None
    task: Literal["classification", "regression"] | None = None


class TrainRequest(BaseModel):
    target: str | None = None
    task: Literal["classification", "regression"] = "classification"
    iterations: int = Field(default=200, ge=10, le=1000)
    depth: int = Field(default=6, ge=2, le=12)
    learning_rate: float = Field(default=0.05, gt=0, le=1)
    l2_leaf_reg: float = Field(default=3.0, ge=0, le=100)
    random_strength: float = Field(default=1.0, ge=0, le=100)
    random_seed: int = Field(default=42, ge=0, le=2_147_483_647)
    loss_function: Literal["Auto", "RMSE", "MAE"] = "Auto"
    boosting_type: Literal["Plain", "Ordered"] = "Plain"
    border_count: int = Field(default=128, ge=2, le=254)
    one_hot_max_size: int = Field(default=2, ge=1, le=30)
    patience: int = Field(default=30, ge=1, le=200)
    use_best_model: bool = True
    cv_folds: Literal[0, 3, 5] = 0
    validation_fraction: float = Field(default=0.2, ge=0.1, le=0.4)
    features: list[str] | None = None


class OrderedStepRequest(BaseModel):
    iteration: int = Field(default=1, ge=1)
    selected_row: int = Field(default=0, ge=0)
    feature: str | None = None


class PredictionRequest(BaseModel):
    row: dict[str, Any]


def require_dataset() -> pd.DataFrame:
    state = active_workspace.get()
    if state.frame is None:
        raise HTTPException(status_code=409, detail="Upload a CSV dataset first")
    return state.frame


def require_model() -> Any:
    state = active_workspace.get()
    if state.model is None:
        raise HTTPException(status_code=409, detail="Train a model first")
    return state.model


def json_value(value: Any) -> Any:
    if value is None or pd.isna(value) or (isinstance(value, (float, np.floating)) and not math.isfinite(value)):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value.item() if isinstance(value, np.generic) else value


def dataset_payload(
    data: pd.DataFrame,
    selected_target: str | None = None,
    selected_task: Literal["classification", "regression"] | None = None,
) -> dict[str, Any]:
    state = active_workspace.get()
    def category_profile(series: pd.Series) -> dict[str, Any]:
        counts = series.dropna().astype(str).value_counts()
        top_values = counts.head(10)
        return {
            "kind": "categories",
            "values": [
                {"value": str(value), "count": int(count)}
                for value, count in top_values.items()
            ],
            "other_count": int(counts.iloc[10:].sum()),
        }

    features = []
    for name in data.columns:
        column = data[name]
        numeric = pd.api.types.is_numeric_dtype(column)
        observed = column.dropna()
        if numeric and not observed.empty:
            counts, edges = np.histogram(observed.to_numpy(dtype=float), bins=min(20, max(1, observed.nunique())))
            distribution = {
                "kind": "histogram",
                "bins": [
                    {
                        "lower": float(edges[index]),
                        "upper": float(edges[index + 1]),
                        "count": int(count),
                    }
                    for index, count in enumerate(counts)
                ],
                "minimum": float(observed.min()),
                "maximum": float(observed.max()),
                "mean": float(observed.mean()),
                "median": float(observed.median()),
                "q1": float(observed.quantile(0.25)),
                "q3": float(observed.quantile(0.75)),
            }
        else:
            distribution = category_profile(column)
        features.append(
            {
                "name": str(name),
                "type": "Numerical" if numeric else "Categorical",
                "missing": int(column.isna().sum()),
                "missing_percent": float(column.isna().mean() * 100),
                "unique": int(column.nunique(dropna=True)),
                "distribution": distribution,
            }
        )
    preview = [
        {str(key): json_value(value) for key, value in record.items()}
        for record in data.head(100).astype(object).to_dict(orient="records")
    ]
    target = selected_target if selected_target in data.columns else (
        state.target_name if state.target_name in data.columns else str(data.columns[-1])
    )
    target_values = data[target].dropna()
    inferred_task = (
        "regression"
        if pd.api.types.is_numeric_dtype(target_values)
        and target_values.nunique() > 20
        else "classification"
    )
    task = selected_task or inferred_task
    target_profile = category_profile(data[target]) if task == "classification" else next(
        item["distribution"] for item in features if item["name"] == target
    )
    return {
        "name": state.dataset_name,
        "rows": len(data),
        "columns": len(data.columns),
        "target": target,
        "task": task,
        "missing": int(data.isna().sum().sum()),
        "target_distribution": target_profile,
        "features": features,
        "preview": preview,
    }


def make_pool(data: pd.DataFrame, labels: pd.Series | None = None) -> Any:
    state = active_workspace.get()
    if Pool is None:
        raise HTTPException(
            status_code=503,
            detail="CatBoost is not installed. Use Python 3.10–3.13 and install requirements.txt.",
        )
    return Pool(data, label=labels, cat_features=state.categorical_names)


def history_payload(metric_history: dict[str, dict[str, list[float]]], iterations: int) -> list[dict[str, float]]:
    learn = metric_history.get("learn", {})
    validation = metric_history.get("validation", {})
    metric_name = next(iter(learn), None)
    validation_name = next(iter(validation), metric_name)
    if metric_name is None:
        return []
    train_values = learn[metric_name]
    valid_values = validation.get(validation_name, train_values)
    indices = np.linspace(0, min(len(train_values), len(valid_values)) - 1, min(100, len(train_values))).astype(int)
    return [
        {
            "iteration": int(index + 1),
            "train": float(train_values[index]),
            "validation": float(valid_values[index]),
        }
        for index in indices
    ]


def train(request: TrainRequest) -> dict[str, Any]:
    state = active_workspace.get()
    data = require_dataset()
    if CatBoostClassifier is None:
        raise HTTPException(
            status_code=503,
            detail="CatBoost is not installed. Use Python 3.10–3.13 and install requirements.txt.",
        )
    selected_target = request.target or str(data.columns[-1])
    if selected_target not in data.columns:
        raise HTTPException(status_code=422, detail=f"Unknown target column: {selected_target}")
    valid = data.loc[data[selected_target].notna()].copy()
    if len(valid) < 10:
        raise HTTPException(status_code=422, detail="At least 10 rows with a target value are required")
    labels = valid[selected_target]
    if request.task == "classification" and labels.nunique() < 2:
        raise HTTPException(status_code=422, detail="Classification requires at least two target classes")
    if request.task == "regression" and not pd.api.types.is_numeric_dtype(labels):
        raise HTTPException(
            status_code=422,
            detail="Regression requires a numeric target column. Choose a numeric target or switch to classification.",
        )
    selected_inputs = request.features
    if selected_inputs is not None and (
        not selected_inputs or len(set(selected_inputs)) != len(selected_inputs)
        or selected_target in selected_inputs or any(name not in valid for name in selected_inputs)
    ):
        raise HTTPException(422, "Choose at least one unique input column and exclude the target")
    features = valid[selected_inputs] if selected_inputs is not None else valid.drop(columns=[selected_target])
    if features.empty:
        raise HTTPException(status_code=422, detail="The dataset needs at least one feature besides the target")
    categories = [name for name in features if not pd.api.types.is_numeric_dtype(features[name])]
    stratify = labels if request.task == "classification" and labels.value_counts().min() >= 2 else None
    try:
        x_train, x_valid, y_train, y_valid = train_test_split(
            features, labels, test_size=request.validation_fraction, random_state=request.random_seed, stratify=stratify
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=f"Could not make a validation split: {error}") from error

    # Derive the reference profile from training rows only. CatBoost handles numeric NaN natively.
    sentinels = {}
    x_train = x_train.copy()
    x_valid = x_valid.copy()
    defaults = {}
    for name in features:
        if name in categories:
            observed = set(features[name].dropna().astype(str))
            sentinel = "(missing)"
            while sentinel in observed:
                sentinel += "_"
            sentinels[name] = sentinel
            x_train[name] = x_train[name].astype("string").fillna(sentinel).astype(str)
            x_valid[name] = x_valid[name].astype("string").fillna(sentinel).astype(str)
            defaults[name] = str(x_train[name].mode().iloc[0])
        else:
            median = x_train[name].median()
            defaults[name] = float(median) if pd.notna(median) else 0.0

    loss = "RMSE" if request.task == "regression" else ("Logloss" if labels.nunique() == 2 else "MultiClass")
    if request.loss_function != "Auto":
        if request.task != "regression":
            raise HTTPException(422, "Choose Auto loss for classification")
        loss = request.loss_function
    estimator = CatBoostRegressor if request.task == "regression" else CatBoostClassifier
    candidate = estimator(
        iterations=request.iterations,
        depth=request.depth,
        learning_rate=request.learning_rate,
        l2_leaf_reg=request.l2_leaf_reg,
        random_strength=request.random_strength,
        loss_function=loss,
        random_seed=request.random_seed,
        boosting_type=request.boosting_type,
        border_count=request.border_count,
        one_hot_max_size=request.one_hot_max_size,
        thread_count=min(6, os.cpu_count() or 1),
        verbose=False,
        allow_writing_files=False,
    )
    cv_scores: list[float] = []
    if request.cv_folds:
        if len(x_train) > 5000 or request.iterations > 300:
            raise HTTPException(422, "Cross-validation allows up to 5,000 training rows and 300 requested iterations")
        if request.task == "classification" and y_train.value_counts().min() < request.cv_folds:
            raise HTTPException(422, "Each class needs at least as many training rows as cross-validation folds")
        splitter = (StratifiedKFold if request.task == "classification" else KFold)(
            n_splits=request.cv_folds, shuffle=True, random_state=request.random_seed
        )
        try:
            for learning, checking in splitter.split(x_train, y_train):
                fold_model = estimator(**candidate.get_params())
                fold_model.fit(x_train.iloc[learning], y_train.iloc[learning], cat_features=categories)
                test = x_train.iloc[checking]
                actual = y_train.iloc[checking]
                score = (
                    log_loss(actual, fold_model.predict_proba(test), labels=fold_model.classes_)
                    if request.task == "classification" else
                    mean_squared_error(actual, fold_model.predict(test)) ** .5
                )
                cv_scores.append(float(score))
        except (CatBoostError, ValueError) as error:
            raise HTTPException(422, f"Cross-validation failed: {error}") from error
    start = time.perf_counter()
    try:
        candidate.fit(
            x_train,
            y_train,
            cat_features=categories,
            eval_set=(x_valid, y_valid),
            early_stopping_rounds=request.patience,
            use_best_model=request.use_best_model,
            verbose=False,
        )
    except CatBoostError as error:
        raise HTTPException(status_code=422, detail=f"CatBoost could not train this dataset: {error}") from error
    elapsed = time.perf_counter() - start
    prediction = candidate.predict(x_valid).reshape(-1)
    evaluation: dict[str, Any]
    if request.task == "regression":
        metrics = {
            "rmse": float(math.sqrt(mean_squared_error(y_valid, prediction))),
            "mae": float(mean_absolute_error(y_valid, prediction)),
            "r2": float(r2_score(y_valid, prediction)),
        }
        evaluation = {
            "actual": [float(value) for value in y_valid.iloc[:500]],
            "predicted": [float(value) for value in prediction[:500]],
        }
    else:
        evaluation_notes: dict[str, str] = {}
        probabilities = candidate.predict_proba(x_valid)
        metrics = {
            "accuracy": float(accuracy_score(y_valid, prediction)),
            "precision": float(precision_score(y_valid, prediction, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_valid, prediction, average="weighted", zero_division=0)),
            "f1": float(f1_score(y_valid, prediction, average="weighted", zero_division=0)),
        }
        try:
            metrics["log_loss"] = float(log_loss(y_valid, probabilities, labels=candidate.classes_))
        except ValueError as error:
            evaluation_notes["log_loss_unavailable_reason"] = str(error)
        try:
            if len(candidate.classes_) == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_valid, probabilities[:, 1]))
            else:
                metrics["roc_auc"] = float(
                    roc_auc_score(
                        y_valid,
                        probabilities,
                        labels=candidate.classes_,
                        multi_class="ovr",
                        average="weighted",
                    )
                )
        except ValueError as error:
            evaluation_notes["roc_auc_unavailable_reason"] = str(error)
        evaluation = {
            **evaluation_notes,
            "labels": [json_value(label) for label in candidate.classes_],
            "confusion_matrix": confusion_matrix(y_valid, prediction, labels=candidate.classes_).tolist(),
            "actual": [json_value(value) for value in y_valid.iloc[:1000]],
            "predicted": [json_value(value) for value in prediction[:1000]],
            "probabilities": probabilities[:1000].tolist(),
        }

    state.feature_names = list(features.columns)
    state.categorical_names = categories
    state.training_defaults = defaults
    state.category_sentinels = sentinels
    state.model = candidate
    state.model_task = request.task
    state.target_name = selected_target
    state.validation_pool = make_pool(x_valid)
    state.validation_features = x_valid.copy()
    state.validation_targets = y_valid.copy()
    scores = candidate.get_feature_importance(type="PredictionValuesChange")
    ranked = sorted(
        ({"feature": name, "score": float(score)} for name, score in zip(state.feature_names, scores)),
        key=lambda item: item["score"],
        reverse=True,
    )
    history = history_payload(candidate.get_evals_result(), request.iterations)
    history_metrics = candidate.get_evals_result()
    history_metric = next(iter(history_metrics.get("learn", {})), loss)
    best_iteration = candidate.get_best_iteration()
    state.active_result = {
        "task": request.task,
        "target": selected_target,
        "metrics": metrics,
        "iterations": int(candidate.tree_count_),
        "train_history": history,
        "history_metric": history_metric,
        "best_iteration": int(best_iteration + 1) if best_iteration >= 0 else None,
        "training_time": elapsed,
        "importance": ranked,
        "evaluation": evaluation,
        "feature_metadata": dataset_payload(data)["features"],
        "settings": request.model_dump(),
        "cv_scores": cv_scores,
        "validation_rows": (x_valid.index.to_numpy() + 1).tolist()[:len(evaluation["actual"])],
    }
    return state.active_result


def load_demo(profile: Literal["renewal", "outcome", "spend"]) -> dict[str, Any]:
    """Restore bundled artifacts without fitting a model or changing the CSV."""

    state = active_workspace.get()
    if CatBoostClassifier is None:
        raise HTTPException(503, "CatBoost is required to open the pre-trained demo")
    target, task = DEMO_PROFILES[profile]
    data = pd.read_csv(DEMO_CSV)
    bundle = json.loads((DEMO_DIR / f"{profile}.json").read_text(encoding="utf-8"))
    candidate = CatBoostRegressor() if task == "regression" else CatBoostClassifier()
    candidate.load_model(str(DEMO_DIR / f"{profile}.cbm"))
    fields = list(candidate.feature_names_)
    result = bundle["result"]
    if result["target"] != target or result["task"] != task or fields != result["settings"]["features"]:
        raise ValueError("Demo model does not match its stored run")
    if candidate.tree_count_ != result["iterations"]:
        raise ValueError("Demo model tree count does not match the stored run")
    index = bundle["validation_index"]
    valid = data.loc[index, fields].copy()
    sentinels = bundle["sentinels"]
    for name, sentinel in sentinels.items():
        valid[name] = valid[name].astype("string").fillna(sentinel).astype(str)
    pool = Pool(valid, cat_features=list(sentinels))
    targets = data.loc[index, target].copy()

    state.frame, state.dataset_name = data, DEMO_CSV.name
    state.model, state.model_task, state.target_name = candidate, task, target
    state.feature_names, state.categorical_names = fields, list(sentinels)
    state.training_defaults, state.category_sentinels = bundle["defaults"], sentinels
    state.validation_features, state.validation_targets, state.validation_pool = valid, targets, pool
    state.active_result = {**result, "demo_profile": profile}
    state.experiments = bundle["experiments"]
    return {"dataset": dataset_payload(data, target, task), "result": state.active_result}


@app.post("/api/lab/demo/{profile}")
def select_demo(profile: Literal["renewal", "outcome", "spend"]) -> dict[str, Any]:
    try:
        return load_demo(profile)
    except (OSError, ValueError, KeyError, CatBoostError) as error:
        logging.getLogger(__name__).exception("Could not open Customer Lab model %s", profile)
        raise HTTPException(503, "The bundled demo files are unavailable. Try again after the API is restarted.") from error


@app.get("/api/lab/active-run")
def active_run() -> dict[str, Any]:
    state = active_workspace.get()
    return {"result": state.active_result if state.model is not None else None}


@app.get("/api/health")
def health() -> dict[str, Any]:
    state = active_workspace.get()
    return {
        "status": "ok",
        "catboost_available": CatBoostClassifier is not None,
        "dataset_loaded": state.frame is not None,
        "workspace_instance": state.instance_id,
    }


@app.get("/api/dataset")
def get_dataset(
    target: str | None = None,
    task: Literal["classification", "regression"] | None = None,
) -> dict[str, Any]:
    return dataset_payload(require_dataset(), target, task)


@app.post("/api/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    state = active_workspace.get()
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Upload a .csv file")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV files must be 20 MB or smaller")
    try:
        data = pd.read_csv(
            io.BytesIO(content),
            encoding="utf-8-sig",
            na_values=["", " ", "NA", "N/A", "null", "NULL", "None", "?"],
            keep_default_na=True,
            low_memory=False,
        )
        data.replace(r"^\s*$", np.nan, regex=True, inplace=True)
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        raise HTTPException(status_code=422, detail=f"Could not parse CSV: {error}") from error
    if data.empty or len(data.columns) < 2:
        raise HTTPException(status_code=422, detail="CSV must contain data rows and at least two columns")
    if len(data) > MAX_ROWS or len(data.columns) > MAX_COLUMNS:
        raise HTTPException(status_code=413, detail="CSV exceeds the limit of 500,000 rows or 500 columns")
    data.columns = [str(column).strip() for column in data.columns]
    if any(not column for column in data.columns) or len(set(data.columns)) != len(data.columns):
        raise HTTPException(status_code=422, detail="CSV column names must be non-empty and unique")
    data = data.replace([np.inf, -np.inf], np.nan)
    state.frame = data
    state.dataset_name = file.filename
    state.target_name = str(data.columns[-1])
    state.model = state.model_task = state.active_result = None
    state.feature_names = state.categorical_names = []
    state.validation_pool = state.validation_features = state.validation_targets = None
    state.experiments = []
    return dataset_payload(data)


def imputation_plan(data: pd.DataFrame, request: ImputeRequest) -> list[dict[str, Any]]:
    state = active_workspace.get()
    target = request.target if request.target is not None else state.target_name
    if target is not None and target not in data:
        raise HTTPException(422, "Choose a target column from the current CSV")
    columns = request.columns
    if columns is None:
        columns = [
            name for name in data
            if name != target and 0 < data[name].isna().sum() < len(data)
            and (request.method in {"recommended", "mode"} or pd.api.types.is_numeric_dtype(data[name]))
        ]
    if target in columns:
        raise HTTPException(422, "Missing target values cannot be filled. Training skips rows without a target.")
    changes = []
    for name in dict.fromkeys(columns):
        if name not in data:
            raise HTTPException(422, f"Unknown column: {name}")
        series = data[name]
        count = int(series.isna().sum())
        if not count:
            continue
        if count == len(data):
            raise HTTPException(422, f"Cannot fill {name}: the column has no observed values")
        numeric = pd.api.types.is_numeric_dtype(series)
        method = request.method
        if method == "recommended":
            method = "median" if numeric else "mode"
        if method in {"mean", "median"}:
            if not numeric:
                raise HTTPException(422, f"{method.title()} requires a numeric column: {name}")
            fill_value = series.mean() if method == "mean" else series.median()
        else:
            fill_value = series.dropna().mode().iloc[0]
        value = json_value(fill_value)
        if value is None:
            raise HTTPException(422, f"Could not calculate a finite replacement for {name}")
        changes.append({"column": name, "method": method, "value": value, "count": count})
    if not changes:
        raise HTTPException(422, "Select at least one eligible column with missing values")
    return changes


@app.post("/api/dataset/impute/preview")
def preview_imputation(request: ImputeRequest) -> dict[str, Any]:
    changes = imputation_plan(require_dataset(), request)
    return {"changes": changes, "filled": sum(change["count"] for change in changes)}


@app.post("/api/dataset/impute")
def impute_dataset(request: ImputeRequest) -> dict[str, Any]:
    state = active_workspace.get()
    data = require_dataset()
    changes = imputation_plan(data, request)
    updated = data.copy()
    for change in changes:
        name = change["column"]
        updated[name] = updated[name].fillna(change["value"])
    result = dataset_payload(updated, request.target, request.task)
    if state.frame is not data:
        raise HTTPException(409, "The dataset changed. Review the current data before applying a fill.")
    state.frame = updated
    state.experiments = []
    state.model = state.active_result = None
    state.model_task = None
    state.validation_pool = state.validation_features = state.validation_targets = None
    return {**result, "imputation": {"changes": changes, "filled": sum(change["count"] for change in changes)}}


@app.get("/api/dataset/csv")
def download_dataset() -> StreamingResponse:
    data = require_dataset()

    def csv_chunks():
        for start in range(0, len(data), 1000):
            yield data.iloc[start:start + 1000].to_csv(index=False, header=start == 0)

    return StreamingResponse(
        csv_chunks(), media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="current-dataset.csv"', "Cache-Control": "no-store"},
    )


@app.post("/api/train")
def train_model(request: TrainRequest) -> dict[str, Any]:
    return train(request)


@app.get("/api/importance")
def get_importance() -> dict[str, Any]:
    state = active_workspace.get()
    fitted = require_model()
    scores = fitted.get_feature_importance(type="PredictionValuesChange")
    result = sorted(
        ({"feature": name, "score": float(score)} for name, score in zip(state.feature_names, scores)),
        key=lambda item: item["score"],
        reverse=True,
    )
    return {"importance_type": "PredictionValuesChange", "features": result}


@app.get("/api/ordered-step")
def ordered_step(
    iteration: int = 1, selected_row: int = 0, feature: str | None = None
) -> dict[str, Any]:
    state = active_workspace.get()
    data = require_dataset()
    if iteration < 1 or selected_row < 0 or selected_row >= len(data):
        raise HTTPException(status_code=422, detail="Iteration or selected row is out of range")
    selected_feature = feature or next((name for name in data if not pd.api.types.is_numeric_dtype(data[name])), str(data.columns[0]))
    if selected_feature not in data:
        raise HTTPException(status_code=422, detail=f"Unknown feature: {selected_feature}")
    order = np.random.default_rng(42 + iteration).permutation(len(data))
    position = int(np.where(order == selected_row)[0][0])
    category = data.iloc[selected_row][selected_feature]
    earlier = data.iloc[order[:position]][selected_feature]
    matches = earlier.isna() if pd.isna(category) else earlier.eq(category).fillna(False)
    prior_rows = earlier.index[matches].tolist()
    positives = 0
    if state.target_name in data and state.model_task != "regression":
        targets = data[state.target_name].dropna()
        positive_class = state.model.classes_[-1] if state.model is not None else (targets.astype(str).sort_values().iloc[-1] if not targets.empty else None)
        positives = sum(
            str(data.iloc[row][state.target_name]) == str(positive_class)
            for row in prior_rows
            if pd.notna(data.iloc[row][state.target_name])
        )
    statistic = (positives + 0.5) / (len(prior_rows) + 1)
    return {
        "iteration": iteration,
        "permutation": [int(row) for row in order[: min(len(order), 50)]],
        "selected_row": selected_row,
        "current_row": {str(key): json_value(value) for key, value in data.iloc[selected_row].items()},
        "feature": selected_feature,
        "category": json_value(category),
        "prior_count": len(prior_rows),
        "prior_target_sum": positives,
        "statistic": statistic,
    }


@app.get("/api/boundary")
def get_boundary(feature_x: str, feature_y: str, iteration: int | None = None) -> dict[str, Any]:
    state = active_workspace.get()
    fitted = require_model()
    data = require_dataset()
    if feature_x not in state.feature_names or feature_y not in state.feature_names or feature_x == feature_y:
        raise HTTPException(status_code=422, detail="Choose two distinct model features")
    if feature_x in state.categorical_names or feature_y in state.categorical_names:
        raise HTTPException(status_code=422, detail="Decision boundaries require two numeric features")
    x_values = data[feature_x].dropna()
    y_values = data[feature_y].dropna()
    if x_values.empty or y_values.empty:
        raise HTTPException(status_code=422, detail="Selected features do not have numeric values")
    x_axis = np.linspace(float(x_values.quantile(0.02)), float(x_values.quantile(0.98)), 41)
    y_axis = np.linspace(float(y_values.quantile(0.02)), float(y_values.quantile(0.98)), 41)
    base = {name: state.training_defaults[name] for name in state.feature_names}
    points = pd.DataFrame([{**base, feature_x: x, feature_y: y} for y in y_axis for x in x_axis], columns=state.feature_names)
    tree_limit = max(1, min(iteration or fitted.tree_count_, fitted.tree_count_))
    boundary_pool = make_pool(points)
    if state.model_task == "classification":
        probabilities = fitted.predict_proba(boundary_pool, ntree_end=tree_limit)
        response_values = probabilities[:, 1] if probabilities.shape[1] == 2 else probabilities.max(axis=1)
        predictions = response_values.tolist()
    else:
        predictions = [
            json_value(value)
            for value in fitted.predict(boundary_pool, ntree_end=tree_limit).reshape(-1)
        ]
    sample_columns = [*state.feature_names]
    if state.target_name in data.columns:
        sample_columns.append(state.target_name)
    sample_indices = np.linspace(0, len(data) - 1, min(len(data), 500), dtype=int)
    sampled_data = data.iloc[sample_indices]
    sampled_features = model_input(sampled_data)
    sampled_predictions = fitted.predict(make_pool(sampled_features), ntree_end=tree_limit).reshape(-1)
    samples = [
        {
            **{feature_x: json_value(row[feature_x]), feature_y: json_value(row[feature_y])},
            "target": json_value(row[state.target_name]) if state.target_name in data.columns else None,
            "prediction": json_value(sampled_predictions[position]),
            "row": int(index),
        }
        for position, (index, row) in enumerate(sampled_data[sample_columns].iterrows())
    ]
    classes = [json_value(label) for label in fitted.classes_] if state.model_task == "classification" else []
    return {
        "feature_x": feature_x,
        "feature_y": feature_y,
        "iteration": tree_limit,
        "x": x_axis.tolist(),
        "y": y_axis.tolist(),
        "predictions": predictions,
        "samples": samples,
        "classes": classes,
    }


@app.get("/api/shap")
def get_shap(sample: int = 0, limit: int = 200) -> dict[str, Any]:
    state = active_workspace.get()
    fitted = require_model()
    data = require_dataset()
    if sample < 0 or sample >= len(data):
        raise HTTPException(status_code=422, detail="Sample index is out of range")
    summary_count = max(1, min(limit, 500, len(state.validation_features)))
    summary_rows = state.validation_features.sample(summary_count, random_state=42)
    sample_indices = summary_rows.index.tolist()
    if sample not in sample_indices:
        sample_indices.append(sample)
    features = model_input(data.iloc[sample_indices])
    values = np.asarray(fitted.get_feature_importance(make_pool(features), type="ShapValues"))
    local = values[sample_indices.index(sample)]
    if local.ndim > 1:
        sample_row = features.iloc[[sample_indices.index(sample)]]
        sample_prediction = fitted.predict(make_pool(sample_row)).reshape(-1)[0]
        class_index = int(np.where(fitted.classes_ == sample_prediction)[0][0])
        local = local[class_index]
    global_values = np.abs(values[:summary_count])
    summary_values = values[:summary_count]
    if global_values.ndim == 3:
        global_values = global_values[:, class_index, :]
        summary_values = summary_values[:, class_index, :]
    mean_abs = global_values[:, :-1].mean(axis=0)
    ranked_indices = np.argsort(mean_abs)[::-1][: min(12, len(state.feature_names))]
    summary = [
        {
            "feature": state.feature_names[index],
            "feature_type": "Categorical" if state.feature_names[index] in state.categorical_names else "Numerical",
            "mean_abs_shap": float(mean_abs[index]),
            "points": [
                {
                    "feature_value": json_value(data.iloc[sample_indices[row]][state.feature_names[index]]),
                    "shap_value": float(summary_values[row, index]),
                }
                for row in range(len(summary_values))
            ],
        }
        for index in ranked_indices
    ]
    return {
        "feature_names": state.feature_names,
        "feature_values": [json_value(data.iloc[sample][name]) for name in state.feature_names],
        "shap_values": [float(value) for value in local[:-1]],
        "base_value": float(local[-1]),
        "global_importance": [
            {"feature": name, "mean_abs_shap": float(value)}
            for name, value in zip(state.feature_names, mean_abs)
        ],
        "summary": summary,
        "output": state.model_task,
        "summary_row_count": summary_count,
        "raw_output_class": json_value(fitted.classes_[class_index if len(fitted.classes_) > 2 else 1])
        if state.model_task == "classification" else None,
    }


@app.get("/api/lab/predict-row")
def predict_saved_row(row: int) -> dict[str, Any]:
    state = active_workspace.get()
    data = require_dataset()
    if not 1 <= row <= len(data):
        raise HTTPException(422, "Row is out of range")
    return predict(PredictionRequest(row={
        name: json_value(data.iloc[row - 1][name]) for name in state.feature_names
    }))


@app.post("/api/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    state = active_workspace.get()
    fitted = require_model()
    values = {name: request.row.get(name, state.training_defaults[name]) for name in state.feature_names}
    row = pd.DataFrame([values], columns=state.feature_names)
    for name in state.categorical_names:
        row[name] = row[name].astype("string").fillna(state.category_sentinels[name]).astype(str)
    for name in state.feature_names:
        if name not in state.categorical_names:
            row[name] = pd.to_numeric(row[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
    pool = make_pool(row)
    prediction = fitted.predict(pool).reshape(-1)[0]
    explanation = np.asarray(fitted.get_feature_importance(pool, type="ShapValues"))
    local = explanation[0]
    if local.ndim > 1:
        class_index = int(np.where(fitted.classes_ == prediction)[0][0])
        local = local[class_index]
    contributions = sorted(
        ({"feature": name, "value": json_value(values[name]), "shap_value": float(value)} for name, value in zip(state.feature_names, local[:-1])),
        key=lambda item: abs(item["shap_value"]),
        reverse=True,
    )
    result: dict[str, Any] = {
        "input": values,
        "prediction": json_value(prediction),
        "contributions": contributions,
        "base_value": float(local[-1]),
        "leaf_ids": fitted.calc_leaf_indexes(pool, ntree_end=min(12, fitted.tree_count_), thread_count=2)[0].tolist(),
    }
    if state.model_task == "classification":
        result["raw_output_class"] = json_value(fitted.classes_[1] if len(fitted.classes_) == 2 else prediction)
        result["probabilities"] = {str(label): float(probability) for label, probability in zip(fitted.classes_, fitted.predict_proba(pool)[0])}
    return result


@app.get("/api/experiments")
def list_experiments() -> dict[str, Any]:
    state = active_workspace.get()
    return {"experiments": state.experiments}


@app.post("/api/experiments")
def run_experiment(request: TrainRequest) -> dict[str, Any]:
    state = active_workspace.get()
    result = train(request)
    record = {"run_id": len(state.experiments) + 1, "configuration": request.model_dump(), "metrics": result["metrics"], "training_time": result["training_time"], "iterations": result["iterations"]}
    record.update(train_history=result["train_history"], history_metric=result["history_metric"], cv_scores=result["cv_scores"])
    state.experiments.append(record)
    return {**record, "training_result": result}

@app.get("/api/lab/rows")
def lab_rows(target: str, limit: int = 800) -> dict[str, Any]:
    data = require_dataset()
    if target not in data:
        raise HTTPException(422, "Unknown target")
    count = max(1, min(800, limit, 100_000 // len(data.columns), len(data)))
    indices = np.linspace(0, len(data) - 1, count, dtype=int)
    sampled = data.iloc[indices]
    return {
        "rows": (indices + 1).tolist(),
        "columns": {name: [json_value(value) for value in sampled[name]] for name in data},
        "total": len(data),
    }


@app.get("/api/lab/replay")
def lab_replay(row: int, class_index: int = 0) -> dict[str, Any]:
    fitted = require_model()
    data = require_dataset()
    if not 1 <= row <= len(data):
        raise HTTPException(422, "Row is out of range")
    _, bias = fitted.get_scale_and_bias()
    baselines = np.asarray(bias).reshape(-1)
    if not 0 <= class_index < len(baselines):
        raise HTTPException(422, "Raw score index is out of range")
    points = model_input(data.iloc[[row - 1]])
    pool = make_pool(points)
    raw = [float(np.asarray(value).reshape(-1)[class_index])
           for value in fitted.staged_predict(pool, prediction_type="RawFormulaVal", thread_count=2)]
    values = [float(baselines[class_index]), *raw]
    return {"scores": values, "contributions": np.diff(values).tolist()}


def model_input(data: pd.DataFrame) -> pd.DataFrame:
    state = active_workspace.get()
    result = data[state.feature_names].copy()
    for name in state.categorical_names:
        result[name] = result[name].astype("string").fillna(state.category_sentinels[name]).astype(str)
    return result


@app.get("/api/lab/tree")
def lab_tree(tree: int, row: int) -> dict[str, Any]:
    state = active_workspace.get()
    from tempfile import TemporaryDirectory

    fitted = require_model()
    data = require_dataset()
    if not 1 <= tree <= fitted.tree_count_ or not 1 <= row <= len(data):
        raise HTTPException(422, "Tree or row is out of range")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "model.json"
        fitted.save_model(str(path), format="json")
        document = json.loads(path.read_text())
    trees = document.get("oblivious_trees")
    if trees is None:
        raise HTTPException(422, "This inspector requires symmetric trees")
    selected = trees[tree - 1]
    raw_splits = selected.get("splits") or []
    info = document["features_info"]
    floats = {item["feature_index"]: item["flat_feature_index"] for item in info.get("float_features", [])}
    cats = {item["feature_index"]: item["flat_feature_index"] for item in info.get("categorical_features", [])}
    splits = []
    for split in raw_splits:
        kind = split["split_type"]
        if kind == "FloatFeature":
            description = f'{state.feature_names[floats[split["float_feature_index"]]]} > {split["border"]:.5g}'
        elif kind == "OneHotFeature":
            description = f'{state.feature_names[cats[split["cat_feature_index"]]]} equals category hash {split["value"]}'
        else:
            description = f'CTR split #{split["split_index"]} > {split.get("border", 0):.5g} (encoded scale)'
        splits.append(description)
    pool = make_pool(model_input(data.iloc[[row - 1]]))
    leaf = int(fitted.calc_leaf_indexes(pool, tree - 1, tree, thread_count=2)[0, 0])
    held_out = state.validation_features.iloc[:2000]
    reached = fitted.calc_leaf_indexes(make_pool(held_out), tree - 1, tree, thread_count=2).reshape(-1)
    count = 2 ** len(splits)
    return {
        "splits": splits, "leaf": leaf,
        "values": np.asarray(selected["leaf_values"]).reshape(count, -1).tolist(),
        "counts": np.bincount(reached, minlength=count).tolist(),
        "rows": len(held_out),
        "forest": [[split["split_type"] for split in (item.get("splits") or [])] for item in trees],
        "borders": {state.feature_names[index]: borders for index, borders in fitted.get_borders().items()},
    }


@app.get("/api/lab/geometry")
def lab_geometry(x: str, y: str = "", z: str = "", mode: Literal["slice", "volume", "ice", "pdp", "points"] = "slice",
                 class_index: int = 0, stage: int = 0, anchor: int = 0) -> dict[str, Any]:
    state = active_workspace.get()
    fitted = require_model()
    data = require_dataset()
    dimensions = {"slice": [x, y], "volume": [x, y, z], "ice": [x], "pdp": [x, y], "points": [x, y, z]}[mode]
    if len(set(dimensions)) != len(dimensions) or any(
        name not in state.feature_names or name in state.categorical_names or data[name].nunique() < 2 for name in dimensions
    ):
        raise HTTPException(422, "Choose distinct numeric model features with at least two values")
    if not 0 <= anchor <= len(data) or not 0 <= stage <= fitted.tree_count_:
        raise HTTPException(422, "Anchor or tree count is out of range")
    labels = [json_value(label) for label in fitted.classes_] if state.model_task == "classification" else []
    if labels and not 0 <= class_index < len(labels):
        raise HTTPException(422, "Class index is out of range")

    def output(points: pd.DataFrame) -> np.ndarray:
        pool = make_pool(points)
        if labels:
            return fitted.predict_proba(pool, ntree_end=stage, thread_count=2)[:, class_index]
        return fitted.predict(pool, ntree_end=stage, thread_count=2).reshape(-1)

    if mode == "points":
        available = state.validation_features.dropna(subset=dimensions)
        if available.empty:
            raise HTTPException(422, "No held-out rows have all selected features")
        rows = available.sample(min(800, len(available)), random_state=42)
        actual = state.validation_targets.loc[rows.index].to_numpy()
        scores = output(rows)
        residual = ((actual == labels[class_index]).astype(float) if labels else actual.astype(float)) - scores
        return {"axes": [rows[name].tolist() for name in dimensions], "values": scores.tolist(),
                "actual": [json_value(value) for value in actual], "error": residual.tolist(),
                "rows": (rows.index.to_numpy() + 1).tolist(), "stage": stage or int(fitted.tree_count_), "class": labels[class_index] if labels else None}

    resolution = {"slice": 41, "volume": 15, "ice": 36, "pdp": 21}[mode]
    axes = []
    for name in dimensions:
        column = data[name].dropna()
        low, high = column.quantile([.02, .98])
        if low == high:
            low, high = column.min(), column.max()
        axes.append(np.linspace(float(low), float(high), resolution))
    flattened = [axis.ravel() for axis in np.meshgrid(*axes, indexing="xy")]
    grid_count = len(flattened[0])
    if mode in {"ice", "pdp"}:
        size = min(len(state.validation_features), 35 if mode == "pdp" else 24)
        reference = state.validation_features.sample(size, random_state=42)
    elif anchor:
        reference = model_input(data.iloc[[anchor - 1]])
    else:
        reference = pd.DataFrame([state.training_defaults], columns=state.feature_names)
    points = reference.iloc[np.repeat(np.arange(len(reference)), grid_count)].reset_index(drop=True)
    for name, values in zip(dimensions, flattened):
        points[name] = np.tile(values, len(reference))
    scores = output(points).reshape(len(reference), grid_count)
    support = {}
    if mode == "slice":
        held_out = state.validation_features.dropna(subset=dimensions)
        sampled = held_out.sample(min(350, len(held_out)), random_state=42)
        if len(sampled):
            truth = state.validation_targets.loc[sampled.index]
            overlays = output(sampled)
            support = {
                "x": sampled[x].tolist(), "y": sampled[y].tolist(),
                "rows": (sampled.index.to_numpy() + 1).tolist(),
                "actual": [json_value(value) for value in truth],
                "scores": overlays.tolist(),
            }
    return {"support": support, "axes": [axis.tolist() for axis in axes], "coordinates": [axis.tolist() for axis in flattened],
            "values": scores.mean(axis=0).tolist(), "lines": scores.tolist() if mode == "ice" else [],
            "stage": stage or int(fitted.tree_count_), "reference_count": len(reference), "fixed": {name: json_value(reference.iloc[0][name])
            for name in state.feature_names if name not in dimensions} if mode in {"slice", "volume"} else {},
            "class": labels[class_index] if labels else None}


@app.get("/api/lab/projection")
def lab_projection(method: Literal["PCA", "t-SNE"] = "PCA") -> dict[str, Any]:
    state = active_workspace.get()
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    require_model()
    data = require_dataset()
    fields = [name for name in state.feature_names if name not in state.categorical_names]
    reference = data.loc[data[state.target_name].notna()].drop(index=state.validation_features.index).loc[:, fields].dropna()
    if len(fields) < 3 or len(reference) < 3:
        raise HTTPException(422, "Projection requires three numeric features and at least three complete training rows")
    rows = state.validation_features.dropna(subset=fields)
    if len(rows) < 4:
        raise HTTPException(422, "Projection requires at least four complete held-out rows")
    rows = rows.sample(min(600, len(rows)), random_state=42)
    scaler = StandardScaler().fit(reference)
    values = scaler.transform(rows[fields])
    variance = []
    loadings = []
    if method == "PCA":
        pca = PCA(n_components=3).fit(scaler.transform(reference))
        projected = pca.transform(values)
        variance = pca.explained_variance_ratio_.tolist()
        loadings = pca.components_.tolist()
    else:
        projected = TSNE(n_components=3, perplexity=min(30, len(rows) - 1), random_state=42, n_jobs=2).fit_transform(values)
    return {"axes": projected.T.tolist(), "values": [json_value(v) for v in state.validation_targets.loc[rows.index]],
            "rows": (rows.index.to_numpy() + 1).tolist(), "variance": variance, "loadings": loadings, "features": fields}


@app.get("/api/lab/explain")
def lab_explain(method: Literal["dependence", "interaction", "permutation"] = "dependence",
                feature: str = "", class_index: int = 0) -> dict[str, Any]:
    state = active_workspace.get()
    fitted = require_model()
    classification = state.model_task == "classification"
    class_count = len(fitted.classes_) if classification else 1
    if not 0 <= class_index < class_count or (class_count == 2 and class_index != 1):
        raise HTTPException(422, "Choose a supported raw output class")
    rows = state.validation_features.sample(min(300, len(state.validation_features)), random_state=42)
    if method == "interaction":
        interactions = fitted.get_feature_importance(type="Interaction", thread_count=2)
        largest = interactions[:40].tolist()
        return {"pairs": [{"first": state.feature_names[int(a)], "second": state.feature_names[int(b)], "strength": value}
                          for a, b, value in largest]}
    if method == "permutation":
        target = state.validation_targets.loc[rows.index]
        rng = np.random.default_rng(42)
        def loss(data: pd.DataFrame) -> float:
            pool = make_pool(data)
            if classification:
                return float(log_loss(target, fitted.predict_proba(pool, thread_count=2), labels=fitted.classes_))
            return float(mean_squared_error(target, fitted.predict(pool, thread_count=2)) ** .5)
        baseline = loss(rows)
        scores = []
        ranks = fitted.get_feature_importance(type="PredictionValuesChange", thread_count=2)
        fields = [state.feature_names[index] for index in np.argsort(ranks)[::-1][:20]]
        for name in fields:
            shuffled = rows.copy()
            deltas = []
            for _ in range(5):
                shuffled[name] = rng.permutation(rows[name].to_numpy())
                deltas.append(loss(shuffled) - baseline)
            scores.append({"name": name, "mean": float(np.mean(deltas)), "sd": float(np.std(deltas))})
        scores.sort(key=lambda item: item["mean"], reverse=True)
        return {"scores": scores, "metric": "Log loss" if classification else "RMSE", "count": len(rows)}
    if feature not in state.feature_names:
        raise HTTPException(422, "Choose a fitted feature")
    shap_values = np.asarray(fitted.get_feature_importance(make_pool(rows), type="ShapValues", thread_count=2))
    if shap_values.ndim == 3:
        shap_values = shap_values[:, class_index, :]
    numbers = [name for name in state.feature_names if name not in state.categorical_names]
    return {
        "rows": (rows.index.to_numpy() + 1).tolist(),
        "features": {name: [json_value(value) for value in rows[name]] for name in {*numbers, feature}},
        "shap": shap_values[:, state.feature_names.index(feature)].tolist(),
    }
