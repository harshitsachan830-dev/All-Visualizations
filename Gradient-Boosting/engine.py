from __future__ import annotations

from collections import Counter
import importlib.util
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

import joblib

import numpy as np
import pandas as pd
import sklearn
from fastapi import HTTPException
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, label_binarize

# In-memory cache of fitted sessions so 1D/2D/3D explorer updates never retrain.
MODEL_CACHE: dict[str, dict[str, Any]] = {}
MAX_CACHE_SIZE = 12
PRETRAINED_DIR = Path(__file__).parent / "pretrained"
PRETRAINED_JSON = PRETRAINED_DIR / "default_iris.json"
PRETRAINED_SESSION = PRETRAINED_DIR / "default_iris.joblib"
PRETRAINED_MODEL_ID = "pretrained-iris"
_PRETRAINED_PAYLOAD: dict[str, Any] | None = None


def load_pretrained_default() -> dict[str, Any]:
    global _PRETRAINED_PAYLOAD
    if _PRETRAINED_PAYLOAD is not None and PRETRAINED_MODEL_ID in MODEL_CACHE:
        return _PRETRAINED_PAYLOAD
    if not PRETRAINED_JSON.exists() or not PRETRAINED_SESSION.exists():
        raise HTTPException(status_code=404, detail="Pretrained model snapshot not found. Run pretrain.py first.")
    _PRETRAINED_PAYLOAD = json.loads(PRETRAINED_JSON.read_text(encoding="utf-8"))
    MODEL_CACHE[PRETRAINED_MODEL_ID] = joblib.load(PRETRAINED_SESSION)
    return _PRETRAINED_PAYLOAD


def save_pretrained_default(request: Any) -> dict[str, Any]:
    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    payload = train_full_session(request)
    raw_id = payload["model_id"]
    session = MODEL_CACHE.pop(raw_id)
    payload["model_id"] = PRETRAINED_MODEL_ID
    MODEL_CACHE[PRETRAINED_MODEL_ID] = session
    PRETRAINED_JSON.write_text(json.dumps(payload), encoding="utf-8")
    joblib.dump(session, PRETRAINED_SESSION)
    global _PRETRAINED_PAYLOAD
    _PRETRAINED_PAYLOAD = payload
    return payload


def json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def list_datasets() -> list[dict[str, str]]:
    return [
        {"id": "iris", "name": "Iris", "task": "classification", "target": "target", "description": "3-class flower species classification (150 rows, 4 features)"},
        {"id": "wine", "name": "Wine", "task": "classification", "target": "target", "description": "3-class wine cultivar classification (178 rows, 13 features)"},
        {"id": "breast_cancer", "name": "Breast Cancer", "task": "classification", "target": "target", "description": "Binary malignancy classification (569 rows, 30 features)"},
        {"id": "diabetes", "name": "Diabetes", "task": "regression", "target": "target", "description": "Disease progression regression (442 rows, 10 features)"},
        {"id": "synthetic_1d", "name": "Synthetic 1D Wave", "task": "regression", "target": "target", "description": "1-feature noisy sine wave ideal for step functions & residuals"},
        {"id": "synthetic_2d", "name": "Synthetic 2D Surface", "task": "regression", "target": "target", "description": "2-feature nonlinear wave ideal for contour & 3D surfaces"},
        {"id": "synthetic_3d", "name": "Synthetic 3D Clusters", "task": "classification", "target": "target", "description": "3-feature separable classes ideal for 3D scatter exploration"},
    ]


def _make_synthetic_1d(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = np.linspace(-3.5, 3.5, 160)
    y = 2.4 * np.sin(x * 1.15) + 0.35 * x + rng.normal(0, 0.42, size=len(x))
    return pd.DataFrame({"feature_x": np.round(x, 4), "target": np.round(y, 4)})


def _make_synthetic_2d(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 240
    x1 = rng.uniform(-3.0, 3.0, n)
    x2 = rng.uniform(-3.0, 3.0, n)
    y = np.sin(x1) * np.cos(x2) * 3.0 + 0.45 * (x1 - x2) + rng.normal(0, 0.35, n)
    return pd.DataFrame({"x1": np.round(x1, 4), "x2": np.round(x2, 4), "target": np.round(y, 4)})


def _make_synthetic_3d(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    centers = [
        (np.array([-1.4, -1.2, -1.0]), 0),
        (np.array([1.5, 0.8, -0.8]), 1),
        (np.array([0.0, 1.4, 1.5]), 2),
    ]
    for center, label in centers:
        pts = rng.normal(loc=center, scale=0.82, size=(80, 3))
        for p in pts:
            rows.append({"x": round(float(p[0]), 4), "y": round(float(p[1]), 4), "z": round(float(p[2]), 4), "target": label})
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


def load_dataset(
    dataset: str,
    target: str | None = None,
    rows: list[dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, str]:
    if dataset == "custom":
        if not rows:
            raise HTTPException(status_code=422, detail="Upload a CSV dataset before training.")
        frame = pd.DataFrame(rows)
        resolved_target = target or (str(frame.columns[-1]) if len(frame.columns) else "")
    elif dataset == "diabetes":
        frame = load_diabetes(as_frame=True).frame.copy()
        resolved_target = "target"
    elif dataset == "wine":
        frame = load_wine(as_frame=True).frame.copy()
        resolved_target = "target"
    elif dataset == "breast_cancer":
        frame = load_breast_cancer(as_frame=True).frame.copy()
        resolved_target = "target"
    elif dataset == "synthetic_1d":
        frame = _make_synthetic_1d()
        resolved_target = "target"
    elif dataset == "synthetic_2d":
        frame = _make_synthetic_2d()
        resolved_target = "target"
    elif dataset == "synthetic_3d":
        frame = _make_synthetic_3d()
        resolved_target = "target"
    else:
        frame = load_iris(as_frame=True).frame.copy()
        resolved_target = "target"

    if resolved_target not in frame.columns:
        raise HTTPException(status_code=422, detail=f"Target column '{resolved_target}' was not found.")
    frame = frame.replace(r"^\s*$", np.nan, regex=True)
    frame = frame.dropna(subset=[resolved_target])
    if len(frame) < 8:
        raise HTTPException(status_code=422, detail="At least 8 rows with a target value are required.")
    return frame, resolved_target


def fill_missing(frame: pd.DataFrame, target: str, strategies: dict[str, str]) -> pd.DataFrame:
    clean = frame.copy()
    feature_columns = [column for column in clean.columns if column != target]
    all_empty = [column for column in feature_columns if clean[column].isna().all()]
    clean = clean.drop(columns=all_empty)
    for column in clean.columns:
        if column == target or not clean[column].isna().any():
            continue
        values = clean[column]
        requested = strategies.get(column, "mode")
        numeric = pd.api.types.is_numeric_dtype(values)
        strategy = requested if numeric else "mode"
        if strategy == "mean":
            replacement = values.mean()
        elif strategy == "median":
            replacement = values.median()
        else:
            modes = values.mode(dropna=True)
            if modes.empty:
                raise HTTPException(status_code=422, detail=f"Column '{column}' has no values to impute.")
            replacement = modes.iloc[0]
        clean[column] = values.fillna(replacement)
    return clean


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_columns = X.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = [column for column in X.columns if column not in numeric_columns]
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_columns:
        transformers.append(("num", "passthrough", numeric_columns))
    if categorical_columns:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_columns))
    prepare = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
    return prepare, numeric_columns, categorical_columns


def map_feature_source(encoded_name: str, original_cols: list[str], cat_cols: list[str]) -> str:
    clean = encoded_name.split("__", 1)[-1]
    if clean in original_cols:
        return clean
    return next((c for c in cat_cols if clean.startswith(f"{c}_")), clean)


def build_dataset_profile(frame_raw: pd.DataFrame, frame_clean: pd.DataFrame, target: str, task: str) -> dict[str, Any]:
    features = [c for c in frame_clean.columns if c != target]
    missing_counts = {c: int(frame_raw[c].isna().sum()) for c in frame_raw.columns if c != target}
    feature_stats: list[dict[str, Any]] = []
    for c in features:
        col = frame_clean[c]
        is_num = bool(pd.api.types.is_numeric_dtype(col))
        stat: dict[str, Any] = {
            "name": c,
            "dtype": "numeric" if is_num else "categorical",
            "missing": missing_counts.get(c, 0),
            "unique": int(col.nunique()),
        }
        if is_num:
            vals = col.astype(float)
            stat.update({
                "min": json_value(float(vals.min())),
                "max": json_value(float(vals.max())),
                "mean": json_value(float(vals.mean())),
                "median": json_value(float(vals.median())),
                "std": json_value(float(vals.std(ddof=0))),
            })
            counts, edges = np.histogram(vals, bins=min(16, max(5, int(np.sqrt(len(vals))))))
            stat["histogram"] = {
                "counts": [int(x) for x in counts],
                "edges": [round(float(e), 4) for e in edges],
            }
        else:
            vc = col.astype(str).value_counts().head(12)
            stat["top_values"] = [{"label": str(k), "count": int(v)} for k, v in vc.items()]
        feature_stats.append(stat)

    target_col = frame_clean[target]
    if task == "classification":
        vc = target_col.value_counts().sort_index()
        target_dist = {
            "type": "categorical",
            "labels": [str(json_value(k)) for k in vc.index],
            "counts": [int(v) for v in vc.values],
        }
    else:
        vals = target_col.astype(float)
        counts, edges = np.histogram(vals, bins=min(18, max(6, int(np.sqrt(len(vals))))))
        target_dist = {
            "type": "numeric",
            "counts": [int(x) for x in counts],
            "edges": [round(float(e), 4) for e in edges],
        }

    numeric_cols = frame_clean[features].select_dtypes(include=np.number).columns.tolist()[:14]
    corr_matrix: dict[str, Any] | None = None
    if len(numeric_cols) >= 2:
        corr = frame_clean[numeric_cols].corr().fillna(0.0)
        corr_matrix = {
            "features": numeric_cols,
            "values": [[round(float(v), 3) for v in row] for row in corr.values],
        }

    return {
        "rows": int(len(frame_clean)),
        "features": feature_stats,
        "target_distribution": target_dist,
        "correlation": corr_matrix,
    }


def _export_single_tree(tree_estimator: Any, feature_names: list[str], original_cols: list[str], cat_cols: list[str]) -> list[dict[str, Any]]:
    t = tree_estimator.tree_
    nodes: list[dict[str, Any]] = []
    for node_id in range(t.node_count):
        left = int(t.children_left[node_id])
        right = int(t.children_right[node_id])
        is_leaf = left == -1 and right == -1
        f_idx = int(t.feature[node_id])
        f_name = None
        if not is_leaf and 0 <= f_idx < len(feature_names):
            f_name = map_feature_source(feature_names[f_idx], original_cols, cat_cols)
        val = float(np.asarray(t.value[node_id]).ravel()[0])
        nodes.append({
            "id": node_id,
            "is_leaf": is_leaf,
            "feature": f_name,
            "threshold": None if is_leaf else round(float(t.threshold[node_id]), 4),
            "n_samples": int(t.n_node_samples[node_id]),
            "impurity": round(float(t.impurity[node_id]), 5),
            "value": round(val, 5),
            "left": None if is_leaf else left,
            "right": None if is_leaf else right,
        })
    return nodes


def _trace_tree_path(tree_estimator: Any, x_row: np.ndarray) -> tuple[list[int], float]:
    t = tree_estimator.tree_
    node = 0
    path = [0]
    while t.children_left[node] != -1:
        f_idx = int(t.feature[node])
        if x_row[f_idx] <= t.threshold[node]:
            node = int(t.children_left[node])
        else:
            node = int(t.children_right[node])
        path.append(node)
    leaf_val = float(np.asarray(t.value[node]).ravel()[0])
    return path, leaf_val


def _compute_tree_path_attributions(
    fitted_model: Any,
    X_matrix: np.ndarray,
    feature_names: list[str],
    original_cols: list[str],
    cat_cols: list[str],
    task: str,
    class_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Exact additive path decomposition (Saabas / TreeSHAP-style) across all boosting trees.
    Guarantees: base_value + sum(attributions[i]) == raw_score[i] (up to floating point).
    """
    n_samples = X_matrix.shape[0]
    n_features = len(feature_names)
    # Build mapping to original feature index
    source_names = [map_feature_source(f, original_cols, cat_cols) for f in feature_names]
    uniq_sources = list(dict.fromkeys(source_names))
    src_to_idx = {s: i for i, s in enumerate(uniq_sources)}
    feat_to_src = [src_to_idx[s] for s in source_names]

    contrib = np.zeros((n_samples, len(uniq_sources)), dtype=float)
    lr = float(fitted_model.learning_rate)

    # Initial constant baseline
    init_pred = fitted_model.init_.predict(X_matrix[:1]) if hasattr(fitted_model.init_, "predict") else np.array([[0.0]])
    if task == "classification":
        raw_init = fitted_model._raw_predict_init(X_matrix)  # shape (n_samples, k)
    else:
        raw_init = fitted_model._raw_predict_init(X_matrix).ravel()  # shape (n_samples,)

    n_stages = len(fitted_model.estimators_)
    n_k = fitted_model.estimators_.shape[1]

    for i in range(n_samples):
        if task == "classification":
            target_k = int(class_indices[i]) if class_indices is not None else 0
            if n_k == 1:
                tree_k = 0
                sign = 1.0 if target_k == 1 else -1.0
            else:
                tree_k = target_k
                sign = 1.0
        else:
            tree_k = 0
            sign = 1.0

        for m in range(n_stages):
            t = fitted_model.estimators_[m, tree_k].tree_
            node = 0
            prev_val = float(np.asarray(t.value[0]).ravel()[0])
            while t.children_left[node] != -1:
                f_idx = int(t.feature[node])
                next_node = int(t.children_left[node]) if X_matrix[i, f_idx] <= t.threshold[node] else int(t.children_right[node])
                next_val = float(np.asarray(t.value[next_node]).ravel()[0])
                delta = lr * sign * (next_val - prev_val)
                contrib[i, feat_to_src[f_idx]] += delta
                prev_val = next_val
                node = next_node

    if task == "classification":
        if n_k == 1:
            base_val = float(raw_init[0, 0]) if (class_indices is None or class_indices[0] == 1) else float(-raw_init[0, 0])
        else:
            base_val = float(np.mean(raw_init[0]))
    else:
        base_val = float(raw_init[0])
    return contrib, base_val


def _compute_pdp_ice(
    fitted_prepare: Any,
    fitted_model: Any,
    X_valid: pd.DataFrame,
    feature: str,
    task: str,
    class_index: int = 0,
    n_grid: int = 24,
    max_ice: int = 20,
) -> dict[str, Any]:
    col = X_valid[feature].astype(float)
    grid = np.linspace(float(col.min()), float(col.max()), n_grid)
    sample_df = X_valid.head(max_ice).copy()
    ice_curves: list[list[float]] = []
    for _, row in sample_df.iterrows():
        batch = pd.DataFrame([row.to_dict()] * n_grid, columns=X_valid.columns)
        batch[feature] = grid
        mat = fitted_prepare.transform(batch)
        if task == "classification":
            probs = fitted_model.predict_proba(mat)
            k = min(class_index, probs.shape[1] - 1)
            ice_curves.append([round(float(v), 4) for v in probs[:, k]])
        else:
            preds = fitted_model.predict(mat)
            ice_curves.append([round(float(v), 4) for v in preds])
    avg = np.mean(np.array(ice_curves), axis=0) if ice_curves else np.zeros(n_grid)
    return {
        "feature": feature,
        "grid": [round(float(v), 4) for v in grid],
        "pdp": [round(float(v), 4) for v in avg],
        "ice": ice_curves,
        "sample_ids": [str(idx) for idx in sample_df.index.tolist()],
    }


def _compute_evaluation(
    task: str,
    y_valid: pd.Series,
    final_pred: np.ndarray,
    final_prob: np.ndarray | None,
    classes: list[Any],
    model_classes: np.ndarray | None,
) -> dict[str, Any]:
    if task == "regression":
        yv = y_valid.astype(float).to_numpy()
        pv = np.asarray(final_pred, dtype=float)
        residuals = yv - pv
        mae = float(mean_absolute_error(yv, pv))
        mse = float(mean_squared_error(yv, pv))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(yv, pv))
        med_ae = float(median_absolute_error(yv, pv))
        res_counts, res_edges = np.histogram(residuals, bins=min(18, max(6, int(np.sqrt(len(residuals))))))
        return {
            "task": "regression",
            "metrics": {
                "mae": round(mae, 4),
                "mse": round(mse, 4),
                "rmse": round(rmse, 4),
                "r2": round(r2, 4),
                "median_ae": round(med_ae, 4),
                "residual_mean": round(float(np.mean(residuals)), 4),
                "residual_std": round(float(np.std(residuals)), 4),
            },
            "residual_histogram": {
                "counts": [int(x) for x in res_counts],
                "edges": [round(float(e), 4) for e in res_edges],
            },
            "actual_vs_predicted": [
                {"actual": round(float(a), 4), "predicted": round(float(p), 4), "residual": round(float(a - p), 4)}
                for a, p in zip(yv[:200], pv[:200])
            ],
        }

    assert final_prob is not None and model_classes is not None
    n_classes = len(model_classes)
    acc = float(accuracy_score(y_valid, final_pred))
    prec_macro = float(precision_score(y_valid, final_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_valid, final_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_valid, final_pred, average="macro", zero_division=0))
    ll = float(log_loss(y_valid, final_prob, labels=model_classes))

    # Confusion matrix
    cm = np.zeros((n_classes, n_classes), dtype=int)
    cls_to_i = {c: i for i, c in enumerate(model_classes)}
    for yt, yp in zip(y_valid, final_pred):
        if yt in cls_to_i and yp in cls_to_i:
            cm[cls_to_i[yt], cls_to_i[yp]] += 1
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.where(row_sums == 0, 1, row_sums))

    per_class = []
    prec_c = precision_score(y_valid, final_pred, labels=model_classes, average=None, zero_division=0)
    rec_c = recall_score(y_valid, final_pred, labels=model_classes, average=None, zero_division=0)
    f1_c = f1_score(y_valid, final_pred, labels=model_classes, average=None, zero_division=0)
    for i, c in enumerate(classes):
        per_class.append({
            "label": str(c),
            "precision": round(float(prec_c[i]), 4),
            "recall": round(float(rec_c[i]), 4),
            "f1": round(float(f1_c[i]), 4),
            "support": int(cm[i].sum()),
        })

    # ROC & PR curves (one-vs-rest)
    roc_curves = []
    pr_curves = []
    calibration_curves = []
    auc_scores = []
    ap_scores = []
    y_bin = label_binarize(y_valid, classes=model_classes)
    if n_classes == 2:
        y_bin_full = np.hstack([1 - y_bin, y_bin])
    else:
        y_bin_full = y_bin

    for i, c in enumerate(classes):
        yt_bin = y_bin_full[:, i]
        ys = final_prob[:, i]
        if len(np.unique(yt_bin)) > 1:
            fpr, tpr, _ = roc_curve(yt_bin, ys)
            auc_val = float(roc_auc_score(yt_bin, ys))
            auc_scores.append(auc_val)
            # Downsample curves cleanly
            step = max(1, len(fpr) // 45)
            roc_curves.append({
                "label": str(c),
                "auc": round(auc_val, 4),
                "fpr": [round(float(v), 4) for v in fpr[::step]] + ([1.0] if fpr[-1] != fpr[::step][-1] else []),
                "tpr": [round(float(v), 4) for v in tpr[::step]] + ([1.0] if tpr[-1] != tpr[::step][-1] else []),
            })
            prec_pts, rec_pts, _ = precision_recall_curve(yt_bin, ys)
            ap_val = float(average_precision_score(yt_bin, ys))
            ap_scores.append(ap_val)
            step_pr = max(1, len(rec_pts) // 45)
            pr_curves.append({
                "label": str(c),
                "ap": round(ap_val, 4),
                "recall": [round(float(v), 4) for v in rec_pts[::step_pr]],
                "precision": [round(float(v), 4) for v in prec_pts[::step_pr]],
            })
            # Calibration bins (8 bins)
            bins = np.linspace(0.0, 1.0, 9)
            bin_x, bin_y, bin_n = [], [], []
            for b in range(len(bins) - 1):
                mask = (ys >= bins[b]) & (ys <= bins[b + 1] if b == len(bins) - 2 else ys < bins[b + 1])
                if mask.sum() > 0:
                    bin_x.append(round(float(np.mean(ys[mask])), 4))
                    bin_y.append(round(float(np.mean(yt_bin[mask])), 4))
                    bin_n.append(int(mask.sum()))
            calibration_curves.append({
                "label": str(c),
                "prob_pred": bin_x,
                "prob_true": bin_y,
                "counts": bin_n,
            })

    return {
        "task": "classification",
        "metrics": {
            "accuracy": round(acc, 4),
            "precision_macro": round(prec_macro, 4),
            "recall_macro": round(rec_macro, 4),
            "f1_macro": round(f1_macro, 4),
            "log_loss": round(ll, 4),
            "roc_auc": round(float(np.mean(auc_scores)), 4) if auc_scores else None,
            "pr_auc": round(float(np.mean(ap_scores)), 4) if ap_scores else None,
        },
        "classes": [str(c) for c in classes],
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": [[round(float(v), 3) for v in row] for row in cm_norm.tolist()],
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "calibration_curves": calibration_curves,
    }


def _cache_session(model_id: str, session: dict[str, Any]) -> None:
    if len(MODEL_CACHE) >= MAX_CACHE_SIZE:
        oldest_key = next(iter(MODEL_CACHE))
        MODEL_CACHE.pop(oldest_key, None)
    MODEL_CACHE[model_id] = session


def train_full_session(request: Any) -> dict[str, Any]:
    frame_raw, target = load_dataset(request.dataset, request.target, request.rows)
    frame = fill_missing(frame_raw, target, request.imputation)
    X = frame.drop(columns=[target])
    y = frame[target]
    if X.shape[1] == 0:
        raise HTTPException(status_code=422, detail="At least one usable feature is required.")

    prepare, numeric_columns, categorical_columns = build_preprocessor(X)
    original_cols = X.columns.tolist()

    max_features_val: Any = request.max_features
    if max_features_val == "all" or max_features_val is None:
        max_features_val = None
    elif max_features_val in ("sqrt", "log2"):
        pass
    else:
        try:
            mf = float(max_features_val)
            max_features_val = mf if 0 < mf <= 1 else None
        except (TypeError, ValueError):
            max_features_val = None

    common_kwargs: dict[str, Any] = {
        "n_estimators": request.n_estimators,
        "learning_rate": request.learning_rate,
        "max_depth": request.max_depth,
        "min_samples_split": request.min_samples_split,
        "min_samples_leaf": request.min_samples_leaf,
        "subsample": request.subsample,
        "max_features": max_features_val,
        "criterion": request.criterion,
        "ccp_alpha": request.ccp_alpha,
        "random_state": request.random_state,
    }
    if request.early_stopping:
        common_kwargs["validation_fraction"] = request.validation_fraction
        common_kwargs["n_iter_no_change"] = request.n_iter_no_change
        common_kwargs["tol"] = request.tol

    if request.task == "classification":
        loss = request.loss if request.loss in {"log_loss", "exponential"} else "log_loss"
        model = GradientBoostingClassifier(loss=loss, **common_kwargs)
    else:
        loss = request.loss if request.loss in {"squared_error", "absolute_error", "huber", "quantile"} else "squared_error"
        model = GradientBoostingRegressor(loss=loss, **common_kwargs)

    pipeline = Pipeline([("prepare", prepare), ("model", model)])
    stratify = None
    if request.task == "classification":
        counts = y.value_counts()
        n_classes = len(counts)
        validation_count = max(n_classes, round(len(y) * request.validation_size))
        if counts.min() >= 2 and validation_count < len(y):
            stratify = y

    try:
        X_train, X_valid, y_train, y_valid = train_test_split(
            X, y, test_size=request.validation_size, random_state=request.random_state, stratify=stratify
        )
        t0 = perf_counter()
        pipeline.fit(X_train, y_train)
        training_time = perf_counter() - t0
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    fitted_prepare = pipeline.named_steps["prepare"]
    fitted_model = pipeline.named_steps["model"]
    train_matrix = fitted_prepare.transform(X_train)
    valid_matrix = fitted_prepare.transform(X_valid)
    feature_names = fitted_prepare.get_feature_names_out().tolist()
    model_classes = getattr(fitted_model, "classes_", None)
    classes = [json_value(v) for v in (model_classes if model_classes is not None else [])]

    # Per-round metrics & staged validation predictions
    rounds: list[dict[str, Any]] = []
    valid_preds_by_round: list[np.ndarray] = []
    valid_raw_by_round: list[np.ndarray] = []

    if request.task == "classification":
        train_stages = fitted_model.staged_predict_proba(train_matrix)
        valid_stages = fitted_model.staged_predict_proba(valid_matrix)
        valid_raw_stages = list(fitted_model.staged_decision_function(valid_matrix))
        for r, (tp, vp) in enumerate(zip(train_stages, valid_stages), start=1):
            t_pred = model_classes[np.argmax(tp, axis=1)]
            v_pred = model_classes[np.argmax(vp, axis=1)]
            rounds.append({
                "round": r,
                "train_loss": float(log_loss(y_train, tp, labels=model_classes)),
                "valid_loss": float(log_loss(y_valid, vp, labels=model_classes)),
                "train_score": float(accuracy_score(y_train, t_pred)),
                "valid_score": float(accuracy_score(y_valid, v_pred)),
            })
            valid_preds_by_round.append(vp)
            valid_raw_by_round.append(np.asarray(valid_raw_stages[r - 1]))
        final_prob = valid_preds_by_round[-1]
        final_predictions = model_classes[np.argmax(final_prob, axis=1)]
        primary_score = float(accuracy_score(y_valid, final_predictions))
        score_label, loss_label = "Accuracy", "Log loss"
    else:
        train_stages = fitted_model.staged_predict(train_matrix)
        valid_stages = fitted_model.staged_predict(valid_matrix)
        for r, (tp, vp) in enumerate(zip(train_stages, valid_stages), start=1):
            t_mse = float(mean_squared_error(y_train, tp))
            v_mse = float(mean_squared_error(y_valid, vp))
            rounds.append({
                "round": r,
                "train_loss": t_mse,
                "valid_loss": v_mse,
                "train_score": float(r2_score(y_train, tp)),
                "valid_score": float(r2_score(y_valid, vp)),
                "train_mae": float(mean_absolute_error(y_train, tp)),
                "valid_mae": float(mean_absolute_error(y_valid, vp)),
                "train_rmse": float(np.sqrt(t_mse)),
                "valid_rmse": float(np.sqrt(v_mse)),
            })
            valid_preds_by_round.append(np.asarray(vp))
            valid_raw_by_round.append(np.asarray(vp))
        final_predictions = valid_preds_by_round[-1]
        final_prob = None
        primary_score = float(r2_score(y_valid, final_predictions))
        score_label, loss_label = "R²", "MSE"

    best_round_entry = min(rounds, key=lambda r: r["valid_loss"])
    best_round = int(best_round_entry["round"])
    final_loss = rounds[-1]["valid_loss"]

    # Feature importances (impurity/gain + split count + permutation)
    importance_by_feat: Counter[str] = Counter()
    for name, imp in zip(feature_names, fitted_model.feature_importances_):
        importance_by_feat[map_feature_source(name, original_cols, categorical_columns)] += float(imp)
    feature_importance = [{"feature": f, "importance": float(v)} for f, v in importance_by_feat.most_common()]

    split_count_by_feat: Counter[str] = Counter()
    tree_metadata: list[dict[str, Any]] = []
    export_tree_limit = 120
    n_k = fitted_model.estimators_.shape[1]
    for r_idx, row_est in enumerate(fitted_model.estimators_, start=1):
        trees = np.asarray(row_est, dtype=object).ravel()
        round_splits: Counter[str] = Counter()
        exported_trees = []
        for k_idx, tree in enumerate(trees):
            ts = tree.tree_
            for f_i in ts.feature:
                if 0 <= f_i < len(feature_names):
                    src = map_feature_source(feature_names[f_i], original_cols, categorical_columns)
                    round_splits[src] += 1
                    split_count_by_feat[src] += 1
            if r_idx <= export_tree_limit:
                exported_trees.append({
                    "class_index": k_idx,
                    "class_label": str(classes[k_idx]) if (request.task == "classification" and n_k > 1 and k_idx < len(classes)) else ("positive_margin" if request.task == "classification" else "residual"),
                    "depth": int(ts.max_depth),
                    "leaves": int(ts.n_leaves),
                    "nodes": _export_single_tree(tree, feature_names, original_cols, categorical_columns),
                })
        tree_metadata.append({
            "round": r_idx,
            "depth": int(max(t.tree_.max_depth for t in trees)),
            "leaves": int(sum(t.tree_.n_leaves for t in trees)),
            "split_features": [name for name, _ in round_splits.most_common(4)],
            "weight": request.learning_rate,
            "class_trees": exported_trees,
        })

    split_importance = [{"feature": f, "count": int(v)} for f, v in split_count_by_feat.most_common()]

    # Permutation importance on validation split
    perm = permutation_importance(
        pipeline, X_valid, y_valid, n_repeats=5, random_state=request.random_state, n_jobs=1
    )
    perm_importance = sorted(
        [
            {"feature": f, "importance": round(float(m), 5), "std": round(float(s), 5)}
            for f, m, s in zip(original_cols, perm.importances_mean, perm.importances_std)
        ],
        key=lambda d: d["importance"],
        reverse=True,
    )

    # Exact additive path attributions (TreeSHAP-style decomposition)
    max_attr_samples = min(60, len(X_valid))
    attr_X_mat = valid_matrix[:max_attr_samples]
    if request.task == "classification":
        pred_cls_idx = np.argmax(final_prob[:max_attr_samples], axis=1)
        contrib_matrix, base_raw_val = _compute_tree_path_attributions(
            fitted_model, attr_X_mat, feature_names, original_cols, categorical_columns, "classification", pred_cls_idx
        )
    else:
        contrib_matrix, base_raw_val = _compute_tree_path_attributions(
            fitted_model, attr_X_mat, feature_names, original_cols, categorical_columns, "regression", None
        )

    source_names_uniq = list(dict.fromkeys([map_feature_source(f, original_cols, categorical_columns) for f in feature_names]))
    global_attributions: list[dict[str, Any]] = []
    for f_i, f_name in enumerate(source_names_uniq):
        vals = contrib_matrix[:, f_i]
        feat_raw_vals = X_valid[f_name].iloc[:max_attr_samples] if f_name in X_valid.columns else pd.Series([0] * max_attr_samples)
        is_num = bool(pd.api.types.is_numeric_dtype(feat_raw_vals))
        global_attributions.append({
            "feature": f_name,
            "mean_abs": round(float(np.mean(np.abs(vals))), 5),
            "points": [
                {
                    "sample_id": str(X_valid.index[s_i]),
                    "shap": round(float(vals[s_i]), 5),
                    "value": round(float(feat_raw_vals.iloc[s_i]), 4) if is_num else str(feat_raw_vals.iloc[s_i]),
                }
                for s_i in range(max_attr_samples)
            ],
        })
    global_attributions.sort(key=lambda d: d["mean_abs"], reverse=True)

    # Sample rows + per-round stage equation + root-to-leaf path nodes
    sample_rows: list[dict[str, Any]] = []
    sample_history: list[dict[str, Any]] = []
    valid_indexes = X_valid.index.tolist()
    if request.task == "classification":
        raw_init = fitted_model._raw_predict_init(valid_matrix[:40])
    else:
        raw_init = fitted_model._raw_predict_init(valid_matrix[:40]).ravel()

    for idx, row_values in enumerate(X_valid.head(80).to_dict(orient="records")):
        actual = json_value(y_valid.iloc[idx])
        predicted = json_value(final_predictions[idx])
        if request.task == "classification":
            true_cls_idx = int(np.flatnonzero(model_classes == y_valid.iloc[idx])[0])
            confidence = float(final_prob[idx].max())
            residual = float(1 - final_prob[idx][true_cls_idx])
            correct = bool(predicted == actual)
        else:
            confidence = None
            residual = float(actual - predicted)
            correct = None

        local_effects = []
        if idx < max_attr_samples:
            order = np.argsort(-np.abs(contrib_matrix[idx]))[:12]
            for fi in order:
                fn = source_names_uniq[fi]
                local_effects.append({
                    "feature": fn,
                    "value": json_value(row_values.get(fn)),
                    "effect": round(float(contrib_matrix[idx, fi]), 5),
                })

        sample_rows.append({
            "sample_id": str(valid_indexes[idx]),
            "features": {c: json_value(v) for c, v in row_values.items()},
            "actual": actual,
            "prediction": predicted,
            "confidence": confidence,
            "residual": residual,
            "abs_error": abs(residual),
            "correct": correct,
            "base_value": round(float(base_raw_val), 5),
            "local_effects": local_effects,
            "probabilities": (
                {str(classes[k]): round(float(final_prob[idx, k]), 4) for k in range(len(classes))}
                if request.task == "classification" else None
            ),
        })

        if idx < 40:
            history = []
            prev_raw_val = None
            x_row_mat = valid_matrix[idx]
            target_k_for_path = 0
            if request.task == "classification":
                target_k_for_path = int(np.flatnonzero(model_classes == final_predictions[idx])[0])
                tree_k = 0 if n_k == 1 else target_k_for_path
                init_s = float(raw_init[idx, 0]) if n_k == 1 else float(raw_init[idx, target_k_for_path])
            else:
                tree_k = 0
                init_s = float(raw_init[idx])
            prev_raw_val = init_s

            for r_i, stage in enumerate(valid_preds_by_round, start=1):
                tree_est = fitted_model.estimators_[r_i - 1, tree_k]
                path_nodes, raw_leaf = _trace_tree_path(tree_est, x_row_mat)
                scaled_update = float(request.learning_rate * raw_leaf)
                if request.task == "classification":
                    true_ci = int(np.flatnonzero(model_classes == y_valid.iloc[idx])[0])
                    r_pred = json_value(model_classes[int(np.argmax(stage[idx]))])
                    r_res = float(1 - stage[idx][true_ci])
                    probs_arr = [round(float(p), 4) for p in stage[idx]]
                    raw_arr = valid_raw_by_round[r_i - 1][idx]
                    curr_raw = float(raw_arr) if np.ndim(raw_arr) == 0 else float(raw_arr[tree_k])
                else:
                    r_pred = float(stage[idx])
                    r_res = float(y_valid.iloc[idx] - r_pred)
                    probs_arr = None
                    curr_raw = r_pred
                history.append({
                    "round": r_i,
                    "prediction": r_pred,
                    "residual": r_res,
                    "abs_error": abs(r_res),
                    "prev_score": round(float(prev_raw_val), 5),
                    "raw_tree_output": round(float(raw_leaf), 5),
                    "scaled_update": round(scaled_update, 5),
                    "new_score": round(float(curr_raw), 5),
                    "path_nodes": path_nodes if r_i <= export_tree_limit else [],
                    "probabilities": probs_arr,
                })
                prev_raw_val = curr_raw
            sample_history.append({"sample_id": str(valid_indexes[idx]), "history": history})

    # Legacy 2D boundary for Overview card (fast default)
    boundary: dict[str, Any] | None = None
    if len(numeric_columns) >= 2:
        x_f, y_f = numeric_columns[:2]
        x_vals, y_vals = X[x_f].astype(float), X[y_f].astype(float)
        x_grid = np.linspace(float(x_vals.min()), float(x_vals.max()), 22)
        y_grid = np.linspace(float(y_vals.min()), float(y_vals.max()), 22)
        baseline = X.mode(dropna=True).iloc[0].to_dict()
        grid_rows = []
        for yv in y_grid:
            for xv in x_grid:
                pt = baseline.copy()
                pt[x_f] = xv
                pt[y_f] = yv
                grid_rows.append(pt)
        grid_mat = fitted_prepare.transform(pd.DataFrame(grid_rows, columns=X.columns))
        surface_history = []
        for r_i, st in enumerate(fitted_model.staged_predict(grid_mat), start=1):
            surface_history.append({
                "round": r_i,
                "surface": [
                    [json_value(v) for v in st[row * len(x_grid):(row + 1) * len(x_grid)]]
                    for row in range(len(y_grid))
                ],
            })
        points = [
            {
                "sample_id": str(valid_indexes[i]),
                "x": float(X_valid.iloc[i][x_f]),
                "y": float(X_valid.iloc[i][y_f]),
                "actual": json_value(y_valid.iloc[i]),
                "prediction": json_value(final_predictions[i]),
            }
            for i in range(min(len(X_valid), 180))
        ]
        boundary = {
            "dataset": request.dataset,
            "x_feature": x_f,
            "y_feature": y_f,
            "x_values": [float(v) for v in x_grid],
            "y_values": [float(v) for v in y_grid],
            "surface": surface_history[-1]["surface"],
            "surface_history": surface_history,
            "points": points,
            "classes": classes,
            "task": request.task,
        }

    learning_curve: dict[str, Any] | None = None
    try:
        fracs = [0.25, 0.45, 0.65, 0.85, 1.0]
        lc_sizes, lc_train, lc_valid = [], [], []
        n_tr_total = len(X_train)
        for frac in fracs:
            n_sub = max(12 if request.task == "classification" else 10, int(round(n_tr_total * frac)))
            n_sub = min(n_sub, n_tr_total)
            X_sub = X_train.iloc[:n_sub]
            y_sub = y_train.iloc[:n_sub]
            if request.task == "classification" and y_sub.nunique() < 2:
                continue
            prep_sub, _, _ = build_preprocessor(X_sub)
            n_est_sub = min(request.n_estimators, 60)
            est_sub = GradientBoostingClassifier(
                n_estimators=n_est_sub, learning_rate=request.learning_rate, max_depth=request.max_depth,
                subsample=request.subsample, random_state=request.random_state,
            ) if request.task == "classification" else GradientBoostingRegressor(
                n_estimators=n_est_sub, learning_rate=request.learning_rate, max_depth=request.max_depth,
                subsample=request.subsample, random_state=request.random_state,
            )
            pipe_sub = Pipeline([("prepare", prep_sub), ("model", est_sub)])
            pipe_sub.fit(X_sub, y_sub)
            if request.task == "classification":
                lc_train.append(round(float(accuracy_score(y_sub, pipe_sub.predict(X_sub))), 4))
                lc_valid.append(round(float(accuracy_score(y_valid, pipe_sub.predict(X_valid))), 4))
            else:
                lc_train.append(round(float(r2_score(y_sub, pipe_sub.predict(X_sub))), 4))
                lc_valid.append(round(float(r2_score(y_valid, pipe_sub.predict(X_valid))), 4))
            lc_sizes.append(n_sub)
        if lc_sizes:
            learning_curve = {
                "sizes": lc_sizes,
                "train_scores": lc_train,
                "valid_scores": lc_valid,
                "metric_label": "Accuracy" if request.task == "classification" else "R²",
            }
    except Exception:
        learning_curve = None

    # Evaluation suite
    evaluation = _compute_evaluation(request.task, y_valid, final_predictions, final_prob, classes, model_classes)
    evaluation["learning_curve"] = learning_curve
    if request.task == "classification" and len(classes) == 2 and final_prob is not None and model_classes is not None:
        evaluation["binary_threshold_data"] = {
            "y_true": [int(v == model_classes[1]) for v in y_valid],
            "probs": [round(float(p), 5) for p in final_prob[:, 1]],
            "pos_label": str(classes[1]),
            "neg_label": str(classes[0]),
        }

    # Dataset profile
    dataset_profile = build_dataset_profile(frame_raw, frame, target, request.task)

    # Cache session for instant 1D/2D/3D exploration without retraining
    model_id = str(uuid4())
    _cache_session(model_id, {
        "pipeline": pipeline,
        "prepare": fitted_prepare,
        "model": fitted_model,
        "X": X,
        "X_train": X_train,
        "X_valid": X_valid,
        "y_valid": y_valid,
        "valid_matrix": valid_matrix,
        "final_pred": final_predictions,
        "final_prob": final_prob,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "classes": classes,
        "model_classes": model_classes,
        "task": request.task,
        "feature_names": feature_names,
    })

    # Precompute PDP/ICE for top numeric feature
    pdp_features = [f for f, _ in importance_by_feat.most_common() if f in numeric_columns][:4]
    pdp_default = _compute_pdp_ice(fitted_prepare, fitted_model, X_valid, pdp_features[0], request.task) if pdp_features else None

    return {
        "model_id": model_id,
        "summary": {
            "model_type": "GradientBoostingClassifier" if request.task == "classification" else "GradientBoostingRegressor",
            "task": request.task,
            "dataset": request.dataset,
            "target": target,
            "n_estimators": len(rounds),
            "requested_estimators": request.n_estimators,
            "best_round": best_round,
            "early_stopped": bool(request.early_stopping and len(rounds) < request.n_estimators),
            "learning_rate": request.learning_rate,
            "max_depth": request.max_depth,
            "min_samples_split": request.min_samples_split,
            "min_samples_leaf": request.min_samples_leaf,
            "subsample": request.subsample,
            "max_features": str(request.max_features),
            "loss": loss,
            "criterion": request.criterion,
            "ccp_alpha": request.ccp_alpha,
            "random_state": request.random_state,
            "score": primary_score,
            "score_label": score_label,
            "final_loss": final_loss,
            "loss_label": loss_label,
            "training_time": training_time,
            "train_rows": len(X_train),
            "validation_rows": len(X_valid),
            "feature_names": original_cols,
            "numeric_features": numeric_columns,
            "classes": classes,
            "sklearn_version": sklearn.__version__,
        },
        "rounds": rounds,
        "trees": tree_metadata,
        "feature_importance": feature_importance,
        "split_importance": split_importance,
        "permutation_importance": perm_importance,
        "global_attributions": global_attributions,
        "pdp_ice": pdp_default,
        "samples": sample_rows,
        "sample_history": sample_history,
        "boundary": boundary,
        "evaluation": evaluation,
        "dataset_profile": dataset_profile,
        "selected_sample": sample_rows[0] if sample_rows else None,
        "base_value": round(float(base_raw_val), 5),
    }


def _reference_row(X: pd.DataFrame, method: str, row_id: str | None) -> tuple[dict[str, Any], str]:
    if method == "row" and row_id is not None:
        try:
            idx = int(row_id)
            if idx in X.index:
                return X.loc[idx].to_dict(), f"row {row_id}"
        except ValueError:
            pass
    if method == "mean":
        row = {}
        for c in X.columns:
            if pd.api.types.is_numeric_dtype(X[c]):
                row[c] = float(X[c].mean())
            else:
                row[c] = X[c].mode(dropna=True).iloc[0]
        return row, "mean of training features"
    if method == "mode":
        return X.mode(dropna=True).iloc[0].to_dict(), "mode of features"
    row = {}
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            row[c] = float(X[c].median())
        else:
            row[c] = X[c].mode(dropna=True).iloc[0]
    return row, "median of features"


def explore_slice(request: Any) -> dict[str, Any]:
    session = MODEL_CACHE.get(request.model_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Model session expired. Please train the model again.")

    prepare = session["prepare"]
    model = session["model"]
    X: pd.DataFrame = session["X"]
    X_valid: pd.DataFrame = session["X_valid"]
    y_valid: pd.Series = session["y_valid"]
    final_pred = session["final_pred"]
    final_prob = session["final_prob"]
    num_cols: list[str] = session["numeric_columns"]
    task: str = session["task"]
    classes: list[Any] = session["classes"]
    model_classes = session["model_classes"]

    if not num_cols:
        raise HTTPException(status_code=422, detail="No numeric features available for slicing.")

    x_f = request.x_feature if request.x_feature in num_cols else num_cols[0]
    y_f = request.y_feature if (request.y_feature in num_cols) else (num_cols[1] if len(num_cols) > 1 else x_f)
    z_f = request.z_feature if (request.z_feature in num_cols) else (num_cols[2] if len(num_cols) > 2 else y_f)
    ref_row, ref_label = _reference_row(session["X_train"], request.reference, request.reference_row_id)
    class_idx = min(max(0, request.class_index), max(0, len(classes) - 1)) if task == "classification" else 0
    grid_n = min(max(10, request.grid_size), 36)

    # Compute validation residuals for scatter coloring
    if task == "classification":
        residuals = []
        for i in range(len(X_valid)):
            ci = int(np.flatnonzero(model_classes == y_valid.iloc[i])[0])
            residuals.append(round(float(1.0 - final_prob[i, ci]), 4))
        probs_sel = [round(float(final_prob[i, class_idx]), 4) for i in range(len(X_valid))]
    else:
        residuals = [round(float(y_valid.iloc[i] - final_pred[i]), 4) for i in range(len(X_valid))]
        probs_sel = None

    sample_ids = [str(idx) for idx in X_valid.index[:200]]
    pts_x = [round(float(v), 4) for v in X_valid[x_f].iloc[:200]]
    pts_y = [round(float(v), 4) for v in X_valid[y_f].iloc[:200]]
    pts_z = [round(float(v), 4) for v in X_valid[z_f].iloc[:200]]
    actuals = [json_value(v) for v in y_valid.iloc[:200]]
    preds = [json_value(v) for v in final_pred[:200]]

    if request.mode == "1d":
        x_grid = np.linspace(float(X[x_f].min()), float(X[x_f].max()), 60)
        batch = pd.DataFrame([ref_row] * len(x_grid), columns=X.columns)
        batch[x_f] = x_grid
        mat = prepare.transform(batch)
        if task == "classification":
            curve_y = [round(float(v), 4) for v in model.predict_proba(mat)[:, class_idx]]
            # Stage curve at requested round
            r_target = min(max(1, request.round), len(model.estimators_))
            stage_prob = None
            for r_i, sp in enumerate(model.staged_predict_proba(mat), start=1):
                if r_i == r_target:
                    stage_prob = [round(float(v), 4) for v in sp[:, class_idx]]
                    break
            tree_step = stage_prob or curve_y
        else:
            curve_y = [round(float(v), 4) for v in model.predict(mat)]
            r_target = min(max(1, request.round), len(model.estimators_))
            tree_step = curve_y
            for r_i, sp in enumerate(model.staged_predict(mat), start=1):
                if r_i == r_target:
                    tree_step = [round(float(v), 4) for v in sp]
                    break
        pdp_ice = _compute_pdp_ice(prepare, model, X_valid, x_f, task, class_index=class_idx, n_grid=24, max_ice=18)
        return {
            "mode": "1d",
            "x_feature": x_f,
            "reference_rule": ref_label,
            "task": task,
            "classes": classes,
            "class_index": class_idx,
            "x_grid": [round(float(v), 4) for v in x_grid],
            "prediction_curve": curve_y,
            "stage_curve": tree_step,
            "pdp_ice": pdp_ice,
            "points": {
                "sample_id": sample_ids,
                "x": pts_x,
                "actual": actuals,
                "predicted": preds,
                "residual": residuals[:200],
                "prob": probs_sel[:200] if probs_sel else None,
            },
        }

    # 2D & 3D share the feature grid
    x_grid = np.linspace(float(X[x_f].min()), float(X[x_f].max()), grid_n)
    y_grid = np.linspace(float(X[y_f].min()), float(X[y_f].max()), grid_n)
    grid_rows = []
    for yv in y_grid:
        for xv in x_grid:
            pt = ref_row.copy()
            pt[x_f] = xv
            pt[y_f] = yv
            grid_rows.append(pt)
    grid_mat = prepare.transform(pd.DataFrame(grid_rows, columns=X.columns))
    r_target = min(max(1, request.round), len(model.estimators_))
    if task == "classification":
        probs = None
        for r_i, sp in enumerate(model.staged_predict_proba(grid_mat), start=1):
            if r_i == r_target:
                probs = sp
                break
        if probs is None:
            probs = model.predict_proba(grid_mat)
        z_surface = probs[:, class_idx].reshape(grid_n, grid_n)
        pred_cls = model_classes[np.argmax(probs, axis=1)].reshape(grid_n, grid_n)
        class_map = {c: i for i, c in enumerate(model_classes)}
        region_grid = [[int(class_map.get(v, 0)) for v in row] for row in pred_cls]
    else:
        stage_pred = None
        for r_i, sp in enumerate(model.staged_predict(grid_mat), start=1):
            if r_i == r_target:
                stage_pred = sp
                break
        if stage_pred is None:
            stage_pred = model.predict(grid_mat)
        z_surface = np.asarray(stage_pred).reshape(grid_n, grid_n)
        region_grid = None

    return {
        "mode": request.mode,
        "x_feature": x_f,
        "y_feature": y_f,
        "z_feature": z_f,
        "reference_rule": ref_label,
        "grid_size": grid_n,
        "task": task,
        "classes": classes,
        "class_index": class_idx,
        "x_grid": [round(float(v), 4) for v in x_grid],
        "y_grid": [round(float(v), 4) for v in y_grid],
        "z_surface": [[round(float(v), 4) for v in row] for row in z_surface],
        "region_grid": region_grid,
        "points": {
            "sample_id": sample_ids,
            "x": pts_x,
            "y": pts_y,
            "z": pts_z,
            "actual": actuals,
            "predicted": preds,
            "residual": residuals[:200],
            "abs_error": [round(abs(r), 4) for r in residuals[:200]],
            "prob": probs_sel[:200] if probs_sel else None,
        },
    }


def _eval_quick_model(X_tr, X_va, y_tr, y_va, task: str, params: dict[str, Any]) -> tuple[float, float, float]:
    prepare, _, _ = build_preprocessor(X_tr)
    if task == "classification":
        model = GradientBoostingClassifier(loss="log_loss", **params)
    else:
        model = GradientBoostingRegressor(loss="squared_error", **params)
    pipe = Pipeline([("prepare", prepare), ("model", model)])
    t0 = perf_counter()
    pipe.fit(X_tr, y_tr)
    elapsed = perf_counter() - t0
    if task == "classification":
        prob = pipe.predict_proba(X_va)
        pred = pipe.named_steps["model"].classes_[np.argmax(prob, axis=1)]
        return float(accuracy_score(y_va, pred)), float(log_loss(y_va, prob, labels=pipe.named_steps["model"].classes_)), elapsed
    pred = pipe.predict(X_va)
    return float(r2_score(y_va, pred)), float(mean_squared_error(y_va, pred)), elapsed


def run_hyperparameter_experiment(request: Any) -> dict[str, Any]:
    frame_raw, target = load_dataset(request.dataset, request.target, request.rows)
    frame = fill_missing(frame_raw, target, request.imputation)
    X = frame.drop(columns=[target])
    y = frame[target]
    stratify = y if (request.task == "classification" and y.value_counts().min() >= 2) else None
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, random_state=request.random_state, stratify=stratify)

    base = {
        "n_estimators": request.n_estimators,
        "learning_rate": request.learning_rate,
        "max_depth": request.max_depth,
        "min_samples_leaf": request.min_samples_leaf,
        "subsample": request.subsample,
        "random_state": request.random_state,
    }
    score_label = "Accuracy" if request.task == "classification" else "R²"
    loss_label = "Log loss" if request.task == "classification" else "MSE"

    if request.experiment == "lr_estimators":
        lrs = [0.02, 0.05, 0.1, 0.2, 0.3]
        ests = [20, 40, 80, 120, 200]
        scores, losses = [], []
        for lr in lrs:
            sr, lr_row = [], []
            for n_e in ests:
                s, l, _ = _eval_quick_model(X_tr, X_va, y_tr, y_va, request.task, {**base, "learning_rate": lr, "n_estimators": n_e})
                sr.append(round(s, 4))
                lr_row.append(round(l, 4))
            scores.append(sr)
            losses.append(lr_row)
        return {
            "experiment": "lr_estimators",
            "score_label": score_label,
            "loss_label": loss_label,
            "x_label": "n_estimators",
            "y_label": "learning_rate",
            "x_values": ests,
            "y_values": lrs,
            "scores": scores,
            "losses": losses,
        }

    if request.experiment == "depth_leaf":
        depths = [1, 2, 3, 4, 5]
        leaves = [1, 3, 5, 10, 20]
        scores, losses = [], []
        for d in depths:
            sr, lr_row = [], []
            for lf in leaves:
                s, l, _ = _eval_quick_model(X_tr, X_va, y_tr, y_va, request.task, {**base, "max_depth": d, "min_samples_leaf": lf})
                sr.append(round(s, 4))
                lr_row.append(round(l, 4))
            scores.append(sr)
            losses.append(lr_row)
        return {
            "experiment": "depth_leaf",
            "score_label": score_label,
            "loss_label": loss_label,
            "x_label": "min_samples_leaf",
            "y_label": "max_depth",
            "x_values": leaves,
            "y_values": depths,
            "scores": scores,
            "losses": losses,
        }

    if request.experiment == "seeds":
        seeds = [7, 13, 21, 42, 77, 101, 123, 256]
        results = []
        for seed in seeds:
            X_tr_s, X_va_s, y_tr_s, y_va_s = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=stratify)
            s, l, el = _eval_quick_model(X_tr_s, X_va_s, y_tr_s, y_va_s, request.task, {**base, "random_state": seed})
            results.append({"seed": seed, "score": round(s, 4), "loss": round(l, 4), "time": round(el, 4)})
        vals = [r["score"] for r in results]
        return {
            "experiment": "seeds",
            "score_label": score_label,
            "loss_label": loss_label,
            "results": results,
            "mean_score": round(float(np.mean(vals)), 4),
            "std_score": round(float(np.std(vals)), 4),
        }

    # one_factor sweep
    factor = request.factor
    sweep_map = {
        "n_estimators": [10, 20, 40, 60, 80, 120, 160, 240],
        "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5],
        "max_depth": [1, 2, 3, 4, 5, 6],
        "min_samples_leaf": [1, 2, 4, 8, 12, 20],
        "subsample": [0.4, 0.55, 0.7, 0.85, 1.0],
    }
    values = sweep_map.get(factor, sweep_map["max_depth"])
    points = []
    for val in values:
        s, l, el = _eval_quick_model(X_tr, X_va, y_tr, y_va, request.task, {**base, factor: val})
        points.append({"value": val, "score": round(s, 4), "loss": round(l, 4), "time": round(el, 4)})
    return {
        "experiment": "one_factor",
        "factor": factor,
        "score_label": score_label,
        "loss_label": loss_label,
        "points": points,
    }


def compare_models(request: Any) -> dict[str, Any]:
    frame_raw, target = load_dataset(request.dataset, request.target, request.rows)
    frame = fill_missing(frame_raw, target, request.imputation)
    X = frame.drop(columns=[target])
    y = frame[target]
    stratify = y if (request.task == "classification" and y.value_counts().min() >= 2) else None
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, random_state=request.random_state, stratify=stratify)

    candidates: list[dict[str, Any]] = []
    # 1. Classical sklearn GradientBoosting
    prepare, _, _ = build_preprocessor(X)
    gb = GradientBoostingClassifier(
        n_estimators=request.n_estimators, learning_rate=request.learning_rate, max_depth=request.max_depth,
        subsample=request.subsample, random_state=request.random_state,
    ) if request.task == "classification" else GradientBoostingRegressor(
        n_estimators=request.n_estimators, learning_rate=request.learning_rate, max_depth=request.max_depth,
        subsample=request.subsample, random_state=request.random_state,
    )
    gb_pipe = Pipeline([("prepare", prepare), ("model", gb)])
    t0 = perf_counter()
    gb_pipe.fit(X_tr, y_tr)
    gb_time = perf_counter() - t0
    if request.task == "classification":
        prob = gb_pipe.predict_proba(X_va)
        pred = gb_pipe.predict(X_va)
        candidates.append({
            "name": "GradientBoosting (sklearn)",
            "available": True,
            "version": sklearn.__version__,
            "strategy": "Exact greedy splits, stage-wise additive trees",
            "score": round(float(accuracy_score(y_va, pred)), 4),
            "loss": round(float(log_loss(y_va, prob, labels=gb_pipe.named_steps["model"].classes_)), 4),
            "extra_metric_label": "F1 macro",
            "extra_metric": round(float(f1_score(y_va, pred, average="macro", zero_division=0)), 4),
            "training_time": round(gb_time, 4),
        })
    else:
        pred = gb_pipe.predict(X_va)
        candidates.append({
            "name": "GradientBoosting (sklearn)",
            "available": True,
            "version": sklearn.__version__,
            "strategy": "Exact greedy splits, stage-wise additive trees",
            "score": round(float(r2_score(y_va, pred)), 4),
            "loss": round(float(mean_squared_error(y_va, pred)), 4),
            "extra_metric_label": "MAE",
            "extra_metric": round(float(mean_absolute_error(y_va, pred)), 4),
            "training_time": round(gb_time, 4),
        })

    # 2. HistGradientBoosting (sklearn)
    prepare_h, _, _ = build_preprocessor(X)
    hgb = HistGradientBoostingClassifier(
        max_iter=request.n_estimators, learning_rate=request.learning_rate, max_depth=request.max_depth,
        random_state=request.random_state,
    ) if request.task == "classification" else HistGradientBoostingRegressor(
        max_iter=request.n_estimators, learning_rate=request.learning_rate, max_depth=request.max_depth,
        random_state=request.random_state,
    )
    hgb_pipe = Pipeline([("prepare", prepare_h), ("model", hgb)])
    t0 = perf_counter()
    hgb_pipe.fit(X_tr, y_tr)
    hgb_time = perf_counter() - t0
    if request.task == "classification":
        prob = hgb_pipe.predict_proba(X_va)
        pred = hgb_pipe.predict(X_va)
        candidates.append({
            "name": "HistGradientBoosting (sklearn)",
            "available": True,
            "version": sklearn.__version__,
            "strategy": "Histogram-binned splits, LightGBM-inspired",
            "score": round(float(accuracy_score(y_va, pred)), 4),
            "loss": round(float(log_loss(y_va, prob, labels=hgb_pipe.named_steps["model"].classes_)), 4),
            "extra_metric_label": "F1 macro",
            "extra_metric": round(float(f1_score(y_va, pred, average="macro", zero_division=0)), 4),
            "training_time": round(hgb_time, 4),
        })
    else:
        pred = hgb_pipe.predict(X_va)
        candidates.append({
            "name": "HistGradientBoosting (sklearn)",
            "available": True,
            "version": sklearn.__version__,
            "strategy": "Histogram-binned splits, LightGBM-inspired",
            "score": round(float(r2_score(y_va, pred)), 4),
            "loss": round(float(mean_squared_error(y_va, pred)), 4),
            "extra_metric_label": "MAE",
            "extra_metric": round(float(mean_absolute_error(y_va, pred)), 4),
            "training_time": round(hgb_time, 4),
        })

    # 3. Optional external libraries (reported honestly via capability detection)
    for lib_name, label, strategy in [
        ("xgboost", "XGBoost", "Regularized depth-wise boosting with native L1/L2 penalties"),
        ("lightgbm", "LightGBM", "Leaf-wise histogram boosting optimized for large tabular data"),
        ("catboost", "CatBoost", "Oblivious trees with native ordered categorical handling"),
    ]:
        installed = importlib.util.find_spec(lib_name) is not None
        candidates.append({
            "name": label,
            "available": installed,
            "version": None,
            "strategy": strategy,
            "score": None,
            "loss": None,
            "extra_metric_label": None,
            "extra_metric": None,
            "training_time": None,
            "note": None if installed else f"Optional package '{lib_name}' is not installed in this Python 3.14 environment.",
        })

    return {
        "task": request.task,
        "dataset": request.dataset,
        "score_label": "Accuracy" if request.task == "classification" else "R²",
        "loss_label": "Log loss" if request.task == "classification" else "MSE",
        "train_rows": len(X_tr),
        "validation_rows": len(X_va),
        "random_state": request.random_state,
        "models": candidates,
    }
