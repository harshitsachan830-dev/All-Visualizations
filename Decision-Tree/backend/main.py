from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import pandas as pd
import numpy as np

from collections import OrderedDict
from io import BytesIO
from uuid import uuid4

from sklearn.base import clone
from pathlib import Path
from time import perf_counter

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


app = FastAPI(
    title="ModelMind ML Visualization API"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


# Each fitted tree has an opaque ID. Bound memory on long-running demo servers.
FITTED_MODELS = OrderedDict()
MAX_FITTED_MODELS = 64


def save_model(model, features, encoders, classes, task):
    model_id = uuid4().hex
    FITTED_MODELS[model_id] = {
        "model": model, "features": features, "encoders": encoders,
        "classes": classes, "task": task,
    }
    while len(FITTED_MODELS) > MAX_FITTED_MODELS:
        FITTED_MODELS.popitem(last=False)
    return model_id


def feature_context(training, display, encoders):
    encoded = training.median().to_dict()
    shown = {
        name: encoders[name].classes_[int(training[name].mode().iloc[0])]
        if name in encoders else value
        for name, value in encoded.items()
    }
    for name in encoders:
        encoded[name] = int(training[name].mode().iloc[0])
    return {
        "rows_data": display.to_dict(orient="records"),
        "feature_defaults": encoded,
        "feature_defaults_display": shown,
        "feature_categories": {name: encoder.classes_.tolist() for name, encoder in encoders.items()},
    }


def depth_scores(model, X_train, y_train, X_test, y_test, classes=()):
    depths = sorted({1, 2, 3, 4, 6, 8, 12, model.max_depth})
    points = []
    for depth in depths:
        candidate = clone(model).set_params(max_depth=depth).fit(X_train, y_train)
        tree = candidate.tree_
        preview = []

        def add_preview(node_id, level):
            index = int(tree.feature[node_id])
            leaf = index < 0
            value = tree.value[node_id][0]
            prediction = classes[int(candidate.classes_[np.argmax(value)])] if classes else f"{value[0]:.2f}"
            left, right = int(tree.children_left[node_id]), int(tree.children_right[node_id])
            preview.append({
                "id": node_id, "depth": level, "left": left, "right": right,
                "is_leaf": leaf, "feature": None if leaf else X_train.columns[index],
                "threshold": None if leaf else float(tree.threshold[node_id]),
                "samples": int(tree.n_node_samples[node_id]), "gini": round(float(tree.impurity[node_id]), 4),
                "prediction_name": prediction,
            })
            if not leaf and level < 2:
                add_preview(left, level + 1)
                add_preview(right, level + 1)

        add_preview(0, 0)
        points.append({
            "depth": int(depth), "leaves": int(candidate.get_n_leaves()),
            "training_score": float(candidate.score(X_train, y_train)),
            "validation_score": float(candidate.score(X_test, y_test)),
            "preview": preview,
        })
    return points


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    index_file = FRONTEND_DIST / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
    return {
        "message": "ModelMind ML Visualization API is running",
        "status": "ok",
    }


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/sample-dataset")
def sample_dataset(name: str = Query("iris")):
    """Serve a built-in classification or regression dataset for exploration."""
    from fastapi.responses import FileResponse

    dataset_files = {
        "iris": "iris.csv",
        "house-prices": "house_prices.csv",
    }
    filename = dataset_files.get(name)
    if not filename:
        raise HTTPException(status_code=404, detail="Unknown sample dataset.")
    dataset_path = Path(__file__).resolve().parents[1] / filename
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Bundled sample dataset is unavailable.")
    return FileResponse(dataset_path, media_type="text/csv", filename=filename)


class PredictionRequest(BaseModel):
    model_id: str
    features: dict


def trace_tree_prediction(model, feature_names, sample, is_regression):
    tree = model.tree_

    values = np.array([
        float(sample[feature])
        for feature in feature_names
    ])

    node_id = 0
    path = []

    while True:
        feature_index = tree.feature[node_id]
        left = int(tree.children_left[node_id])
        right = int(tree.children_right[node_id])

        if feature_index == -2:
            predicted_class = (
                float(tree.value[node_id][0][0])
                if is_regression
                else int(model.classes_[np.argmax(tree.value[node_id][0])])
            )

            path.append({
                "node_id": int(node_id),
                "type": "leaf",
                "prediction": predicted_class,
                "samples": int(tree.n_node_samples[node_id]),
            })

            return path

        feature_name = feature_names[feature_index]
        feature_value = float(
            values[feature_names.index(feature_name)]
        )

        threshold = float(tree.threshold[node_id])
        goes_left = feature_value <= threshold
        next_node = left if goes_left else right

        path.append({
            "node_id": int(node_id),
            "type": "split",
            "feature": feature_name,
            "threshold": threshold,
            "value": feature_value,
            "operator": "<=",
            "result": bool(goes_left),
            "branch": "left" if goes_left else "right",
            "next_node": int(next_node),
        })

        node_id = next_node


@app.post("/predict")
async def predict_sample(request: PredictionRequest):

    state = FITTED_MODELS.get(request.model_id)
    if state is None:
        raise HTTPException(status_code=404, detail="This fitted model has expired. Retrain the tree and try again.")
    FITTED_MODELS.move_to_end(request.model_id)
    model = state["model"]
    feature_names = state["features"]

    sample = request.features

    missing = [
        feature
        for feature in feature_names
        if feature not in sample
    ]

    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing features: {missing}",
        )

    encoded_values = []

    for feature in feature_names:

        value = sample[feature]

        encoder = state["encoders"].get(feature)

        if encoder is not None:

            # Use the same unknown-category bucket as held-out preprocessing.
            value = next((index for index, label in enumerate(encoder.classes_) if label == str(value)), -1)

        else:

            try:
                value = float(value)

            except (TypeError, ValueError):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Feature '{feature}' must be numeric."
                    ),
                )

        if not np.isfinite(value):
            raise HTTPException(status_code=400, detail=f"Feature '{feature}' must be finite.")
        encoded_values.append(float(value))

    sample_array = np.array(
        [encoded_values],
        dtype=float,
    )

    raw_prediction = model.predict(sample_array)[0]
    is_regression = state["task"] == "regression"
    prediction = float(raw_prediction) if is_regression else int(raw_prediction)

    path = trace_tree_prediction(
        model,
        feature_names,
        dict(
            zip(
                feature_names,
                encoded_values,
            )
        ),
        is_regression,
    )

    class_names = state["classes"]

    for step in path:

        if step["type"] == "leaf":

            step["prediction_name"] = (
                f"{float(step['prediction']):,.2f}" if is_regression
                else class_names[step["prediction"]]
            )

    return {
        "prediction": prediction,
        "prediction_name": f"{prediction:,.2f}" if is_regression else class_names[prediction],
        "path": path,
        "class_shares": [] if is_regression else [
            {"label": class_names[int(label)], "share": float(share)}
            for label, share in zip(model.classes_, model.predict_proba(sample_array)[0])
        ],
    }


def build_split_explorer(model, X_train, y_train, feature_names, class_names):
    """Build candidate split information for Decision Tree explainability."""

    tree = model.tree_
    explorer = {}

    decision_path = model.decision_path(X_train)

    for node_id in range(tree.node_count):
        feature_index = int(tree.feature[node_id])

        if feature_index < 0:
            continue

        feature = feature_names[feature_index]

        row_indices = decision_path[:, node_id].nonzero()[0]

        if len(row_indices) == 0:
            continue

        values = X_train.iloc[row_indices][feature].astype(float)
        targets = y_train[row_indices]

        unique_values = sorted(values.unique().tolist())

        if len(unique_values) < 2:
            continue

        candidates = []

        for left_value, right_value in zip(
            unique_values[:-1],
            unique_values[1:],
        ):
            threshold = (left_value + right_value) / 2.0

            left_mask = values <= threshold
            right_mask = values > threshold

            left_targets = targets[left_mask]
            right_targets = targets[right_mask]

            def distribution(series):
                counts = [
                    int((series == class_id).sum())
                    for class_id in range(len(class_names))
                ]
                return counts

            def gini(series):
                if len(series) == 0:
                    return 0.0

                probabilities = [
                    float((series == class_id).sum()) / len(series)
                    for class_id in range(len(class_names))
                ]

                return 1.0 - sum(
                    probability ** 2
                    for probability in probabilities
                )

            total = len(targets)

            weighted_gini = (
                len(left_targets) * gini(left_targets)
                + len(right_targets) * gini(right_targets)
            ) / total

            candidates.append(
                {
                    "threshold": round(float(threshold), 6),
                    "left_count": int(len(left_targets)),
                    "right_count": int(len(right_targets)),
                    "left_distribution": distribution(left_targets),
                    "right_distribution": distribution(right_targets),
                    "weighted_gini": round(float(weighted_gini), 6),
                }
            )

        candidates.sort(
            key=lambda item: item["weighted_gini"]
        )

        explorer[str(node_id)] = {
            "node_id": int(node_id),
            "feature": feature,
            "current_threshold": float(tree.threshold[node_id]),
            "samples": int(len(row_indices)),
            "current_gini": round(
                float(tree.impurity[node_id]),
                6,
            ),
            "candidates": candidates[:10],
        }

    return explorer

def train_regression_payload(file, target, df, X, y, train_ids, test_ids, encoders, imputation_strategy, imputed_counts, target_missing_rows, max_depth, criterion, splitter, min_samples_split, min_samples_leaf, max_leaf_nodes, max_features_value, min_impurity_decrease, ccp_alpha):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    X_train, X_test = X.loc[train_ids], X.loc[test_ids]
    y_train, y_test = y[train_ids], y[test_ids]
    feature_names = list(X.columns)
    model = DecisionTreeRegressor(criterion=criterion, splitter=splitter, max_depth=max_depth, min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf, max_leaf_nodes=max_leaf_nodes, max_features=max_features_value, min_impurity_decrease=min_impurity_decrease, ccp_alpha=ccp_alpha, random_state=42)
    started = perf_counter(); model.fit(X_train, y_train)
    training_time_ms = (perf_counter() - started) * 1000
    train_predictions, predictions = model.predict(X_train), model.predict(X_test)
    tree = model.tree_; parent_map, depth_map = {0: -1}, {0: 0}
    for parent_id in range(tree.node_count):
        for child_id in (int(tree.children_left[parent_id]), int(tree.children_right[parent_id])):
            if child_id != -1:
                parent_map[child_id] = parent_id; depth_map[child_id] = depth_map[parent_id] + 1
    nodes = []
    for node_id in range(tree.node_count):
        feature_index = tree.feature[node_id]; is_leaf = feature_index == -2; value = float(tree.value[node_id][0][0])
        nodes.append({"id": int(node_id), "parent_id": int(parent_map.get(node_id, -1)), "depth": int(depth_map.get(node_id, 0)), "feature": None if is_leaf else feature_names[feature_index], "threshold": None if is_leaf else float(tree.threshold[node_id]), "samples": int(tree.n_node_samples[node_id]), "gini": round(float(tree.impurity[node_id]), 4), "left": int(tree.children_left[node_id]), "right": int(tree.children_right[node_id]), "is_leaf": bool(is_leaf), "prediction": value, "prediction_name": f"{value:,.2f}", "class_distribution": [int(tree.n_node_samples[node_id])]})
    importance = [{"feature": feature, "importance": round(float(value), 6)} for feature, value in zip(feature_names, model.feature_importances_)]
    importance.sort(key=lambda item: item["importance"], reverse=True)
    learning = []
    for fraction in (0.2, 0.4, 0.6, 0.8, 1.0):
        sample_count = min(max(2, int(len(X_train) * fraction)), len(X_train))
        curve_model = DecisionTreeRegressor(criterion=criterion, splitter=splitter, max_depth=max_depth, min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf, max_leaf_nodes=max_leaf_nodes, max_features=max_features_value, min_impurity_decrease=min_impurity_decrease, ccp_alpha=ccp_alpha, random_state=42)
        curve_model.fit(X_train.iloc[:sample_count], y_train[:sample_count])
        learning.append({"training_rows": sample_count, "training_score": round(float(r2_score(y_train[:sample_count], curve_model.predict(X_train.iloc[:sample_count]))), 4), "validation_score": round(float(r2_score(y_test, curve_model.predict(X_test))), 4)})
    r2 = float(r2_score(y_test, predictions)); train_r2 = float(r2_score(y_train, train_predictions))
    evaluation_rows = [
        {"row_index": int(index), "actual": float(actual), "predicted": float(predicted)}
        for index, actual, predicted in zip(test_ids, y_test, predictions)
    ]
    return {"task": "regression",
        "model_id": save_model(model, feature_names, encoders, [], "regression"),
        "evaluation_rows": evaluation_rows,
        "depth_curve": depth_scores(model, X_train, y_train, X_test, y_test),
        "dataset": {"filename": file.filename, "rows": int(len(df)), "columns": int(len(df.columns)), "features": feature_names, "target": target, "train_rows": int(len(X_train)), "test_rows": int(len(X_test)), **feature_context(X_train, df, encoders), "imputation": {"strategy": imputation_strategy, "imputed_cells": sum(item["count"] for item in imputed_counts.values()), "target_rows_dropped": target_missing_rows, "columns": imputed_counts}}, "metrics": {"r2": round(r2, 4), "mae": round(float(mean_absolute_error(y_test, predictions)), 4), "rmse": round(float(np.sqrt(mean_squared_error(y_test, predictions))), 4), "train_r2": round(train_r2, 4), "validation_r2": round(r2, 4), "training_time_ms": round(float(training_time_ms), 3)}, "confusion_matrix": [], "confusion_rows": [], "class_names": [], "learning_curve": learning, "split_explorer": [], "tree": nodes, "feature_importance": importance, "complexity": {"requested_max_depth": int(max_depth), "requested_criterion": criterion, "requested_splitter": splitter, "requested_min_samples_split": int(min_samples_split), "requested_min_samples_leaf": int(min_samples_leaf), "requested_max_leaf_nodes": int(max_leaf_nodes or 0), "requested_max_features": "all" if max_features_value is None else max_features_value, "requested_class_weight": "none", "requested_min_impurity_decrease": float(min_impurity_decrease), "requested_ccp_alpha": float(ccp_alpha), "random_state": 42, "actual_depth": int(model.get_depth()), "node_count": int(tree.node_count), "leaf_count": int(model.get_n_leaves()), "train_accuracy": None, "validation_accuracy": None, "generalization_gap": None, "train_r2": round(train_r2, 4), "validation_r2": round(r2, 4), "error_node_counts": {}, "max_error_node_count": 0}}

@app.post("/train")
async def train_model(
    file: UploadFile = File(...),
    target: str = Query("target"),
    max_depth: int = 4,
    criterion: str = "gini",
    splitter: str = "best",
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    max_leaf_nodes: int = 0,
    max_features: str = "all",
    class_weight: str = "none",
    min_impurity_decrease: float = 0.0,
    ccp_alpha: float = 0.0,
    imputation_strategy: str = "mean",
    model_type: str = "auto"):

    if criterion not in {"gini", "entropy", "log_loss", "squared_error", "friedman_mse", "absolute_error", "poisson"}:
        raise HTTPException(status_code=400, detail="Unsupported tree criterion.")
    if splitter not in {"best", "random"}:
        raise HTTPException(status_code=400, detail="Splitter must be best or random.")
    if max_features not in {"all", "sqrt", "log2"}:
        raise HTTPException(status_code=400, detail="max_features must be all, sqrt, or log2.")
    if class_weight not in {"none", "balanced"}:
        raise HTTPException(status_code=400, detail="class_weight must be none or balanced.")
    if model_type not in {"auto", "classification", "regression"}:
        raise HTTPException(status_code=400, detail="model_type must be auto, classification, or regression.")
    max_depth = max(1, min(int(max_depth), 20))
    min_samples_split = max(2, min(int(min_samples_split), 10000))
    min_samples_leaf = max(1, min(int(min_samples_leaf), 10000))
    max_leaf_nodes = max(0, min(int(max_leaf_nodes), 10000)) or None
    max_features_value = None if max_features == "all" else max_features
    class_weight_value = None if class_weight == "none" else "balanced"
    min_impurity_decrease = max(0.0, float(min_impurity_decrease))
    ccp_alpha = max(0.0, min(float(ccp_alpha), 0.1))

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file.",
        )

    contents = await file.read()

    try:
        df = pd.read_csv(BytesIO(contents))
    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read CSV: {error}",
        )

    if target not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Target '{target}' not found. "
                f"Available columns: {list(df.columns)}"
            ),
        )

    if imputation_strategy not in {"mean", "median", "mode"}:
        raise HTTPException(status_code=400, detail="Imputation strategy must be mean, median, or mode.")

    df = df.replace(r"^\s*$", np.nan, regex=True).replace([np.inf, -np.inf], np.nan)
    raw_target = df[target]
    is_regression = model_type == "regression" or (
        model_type == "auto" and pd.api.types.is_numeric_dtype(raw_target) and raw_target.nunique() > 10
    )
    if is_regression:
        df[target] = pd.to_numeric(raw_target, errors="coerce")
    target_missing_rows = int(df[target].isna().sum())
    df = df.dropna(subset=[target]).reset_index(drop=True)
    if len(df) < 5 or df[target].nunique() < 2:
        raise HTTPException(status_code=400, detail="Use at least five labeled rows and two distinct target values.")

    feature_names = [column for column in df.columns if column != target]
    if not feature_names:
        raise HTTPException(status_code=400, detail="Add at least one feature column besides the target.")

    if is_regression:
        y = df[target].to_numpy(dtype=float)
        class_names = []
    else:
        df[target] = df[target].map(lambda value: str(value).strip())
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(df[target])
        class_names = label_encoder.classes_.tolist()
        if len(class_names) < 2:
            raise HTTPException(status_code=400, detail="Target must contain at least two classes.")

    ids = np.arange(len(df))
    holdout = max(2, int(np.ceil(len(df) * 0.2)))
    try:
        train_ids, test_ids = train_test_split(ids, test_size=holdout, random_state=42, stratify=None if is_regression else y)
    except ValueError:
        train_ids, test_ids = train_test_split(ids, test_size=holdout, random_state=42)
    if not is_regression and len(np.unique(y[train_ids])) != len(class_names):
        raise HTTPException(status_code=400, detail="The training split could not include every class. Add more examples to the rare classes.")

    X = pd.DataFrame(index=df.index)
    imputed_counts = {}
    feature_encoders = {}
    for column in feature_names:
        numeric = pd.api.types.is_numeric_dtype(df[column])
        method = imputation_strategy if numeric else "mode"
        training_values = df.loc[train_ids, column].dropna()
        if training_values.empty:
            raise HTTPException(status_code=400, detail=f"Feature '{column}' has no usable values in the training split.")
        if method == "mean":
            replacement = float(training_values.mean())
        elif method == "median":
            replacement = float(training_values.median())
        else:
            replacement = training_values.mode().iloc[0]
        missing_count = int(df[column].isna().sum())
        df[column] = df[column].fillna(replacement)
        if missing_count:
            imputed_counts[column] = {"count": missing_count, "method": method, "value": replacement.item() if hasattr(replacement, "item") else replacement}
        if numeric:
            X[column] = df[column].astype(float)
        else:
            encoder = LabelEncoder().fit(df.loc[train_ids, column].astype(str))
            feature_encoders[column] = encoder
            encoded = {name: index for index, name in enumerate(encoder.classes_)}
            X[column] = df[column].astype(str).map(encoded).fillna(-1).astype(float)

    if is_regression:
        if criterion in {"gini", "entropy", "log_loss"}:
            criterion = "squared_error"
        return train_regression_payload(file, target, df, X, y, train_ids, test_ids, feature_encoders, imputation_strategy, imputed_counts, target_missing_rows, max_depth, criterion, splitter, min_samples_split, min_samples_leaf, max_leaf_nodes, max_features_value, min_impurity_decrease, ccp_alpha)

    if criterion not in {"gini", "entropy", "log_loss"}:
        criterion = "gini"
    unique_classes = np.arange(len(class_names))
    X_train, X_test = X.loc[train_ids], X.loc[test_ids]
    y_train, y_test = y[train_ids], y[test_ids]

    # Decision Tree
    model = DecisionTreeClassifier(
        criterion=criterion,
        splitter=splitter,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_leaf_nodes=max_leaf_nodes,
        max_features=max_features_value,
        class_weight=class_weight_value,
        min_impurity_decrease=min_impurity_decrease,
        ccp_alpha=ccp_alpha,
        random_state=42,
    )

    training_started = perf_counter()
    model.fit(X_train, y_train)
    training_time_ms = (perf_counter() - training_started) * 1000

    predictions = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )
    per_class_precision, per_class_recall, per_class_f1, per_class_support = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            labels=np.arange(len(unique_classes)),
            average=None,
            zero_division=0,
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=list(range(len(class_names))),
    )
    per_class_metrics = []
    threshold_curves = []
    test_probabilities = model.predict_proba(X_test)
    for index, class_name in enumerate(class_names):
        true_positive = int(cm[index, index])
        false_positive = int(cm[:, index].sum() - true_positive)
        false_negative = int(cm[index, :].sum() - true_positive)
        true_negative = int(cm.sum() - true_positive - false_positive - false_negative)
        specificity = (
            true_negative / (true_negative + false_positive)
            if true_negative + false_positive
            else 0.0
        )
        negative_predictive_value = (
            true_negative / (true_negative + false_negative)
            if true_negative + false_negative
            else 0.0
        )
        false_positive_rate = (
            false_positive / (false_positive + true_negative)
            if false_positive + true_negative
            else 0.0
        )
        class_targets = (y_test == index).astype(int)
        class_auc = (
            float(roc_auc_score(class_targets, test_probabilities[:, index]))
            if len(np.unique(class_targets)) == 2
            else None
        )
        if class_auc is not None:
            scores = test_probabilities[:, index]
            fpr, tpr, _ = roc_curve(class_targets, scores)
            precision_points, recall_points, _ = precision_recall_curve(class_targets, scores)
            threshold_curves.append({
                "label": class_name, "roc": list(zip(fpr.tolist(), tpr.tolist())),
                "precision_recall": list(zip(recall_points[::-1].tolist(), precision_points[::-1].tolist())),
            })
        per_class_metrics.append(
            {
                "class_name": class_name,
                "precision": round(float(per_class_precision[index]), 4),
                "recall": round(float(per_class_recall[index]), 4),
                "f1": round(float(per_class_f1[index]), 4),
                "specificity": round(float(specificity), 4),
                "negative_predictive_value": round(float(negative_predictive_value), 4),
                "false_positive_rate": round(float(false_positive_rate), 4),
                "roc_auc": round(class_auc, 4) if class_auc is not None else None,
                "support": int(per_class_support[index]),
            }
        )

    learning_curve_data = []
    for fraction in (0.2, 0.4, 0.6, 0.8, 1.0):
        sample_count = max(2, int(len(X_train) * fraction))
        sample_count = min(sample_count, len(X_train))
        curve_model = DecisionTreeClassifier(
            criterion=criterion,
            splitter=splitter,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_leaf_nodes=max_leaf_nodes,
            max_features=max_features_value,
            class_weight=class_weight_value,
            min_impurity_decrease=min_impurity_decrease,
            ccp_alpha=ccp_alpha,
            random_state=42,
        )
        curve_model.fit(X_train.iloc[:sample_count], y_train[:sample_count])
        learning_curve_data.append(
            {
                "training_rows": sample_count,
                "training_score": round(
                    float(accuracy_score(
                        y_train[:sample_count],
                        curve_model.predict(X_train.iloc[:sample_count]),
                    )),
                    4,
                ),
                "validation_score": round(
                    float(accuracy_score(y_test, curve_model.predict(X_test))),
                    4,
                ),
            }
        )

    # Keep the test-row details so the confusion matrix
    # can later link directly to the affected dataset rows.
    confusion_rows = []

    for row_index, actual_class, predicted_class in zip(
        X_test.index,
        y_test,
        predictions,
    ):
        actual_class = int(actual_class)
        predicted_class = int(predicted_class)

        confusion_rows.append(
            {
                "row_index": int(row_index),
                "actual": actual_class,
                "predicted": predicted_class,
                "actual_name": class_names[actual_class],
                "predicted_name": class_names[predicted_class],
                "row": df.loc[row_index].to_dict(),
            }
        )

    # Extract tree
    tree = model.tree_

    nodes = []

    # Build parent and depth information for explainable prediction paths
    parent_map = {
        0: -1
    }

    depth_map = {
        0: 0
    }

    for parent_id in range(tree.node_count):

        left_child = int(tree.children_left[parent_id])
        right_child = int(tree.children_right[parent_id])

        if left_child != -1:
            parent_map[left_child] = parent_id
            depth_map[left_child] = depth_map[parent_id] + 1

        if right_child != -1:
            parent_map[right_child] = parent_id
            depth_map[right_child] = depth_map[parent_id] + 1

    for node_id in range(tree.node_count):

        feature_index = tree.feature[node_id]

        is_leaf = feature_index == -2

        if is_leaf:

            feature = None
            threshold = None

        else:

            feature = feature_names[feature_index]

            threshold = float(
                tree.threshold[node_id]
            )

        class_values = tree.value[node_id][0]

        predicted_class = int(
            np.argmax(class_values)
        )

        class_distribution = [
            int(round(
                float(value)
                * int(tree.n_node_samples[node_id])
            ))
            for value in class_values
        ]

        nodes.append(
            {
                "id": int(node_id),

                "parent_id": int(parent_map.get(node_id, -1)),

                "depth": int(depth_map.get(node_id, 0)),

                "feature": feature,

                "threshold": threshold,

                "samples": int(
                    tree.n_node_samples[node_id]
                ),

                "gini": round(
                    float(tree.impurity[node_id]),
                    4,
                ),

                "left": int(
                    tree.children_left[node_id]
                ),

                "right": int(
                    tree.children_right[node_id]
                ),

                "is_leaf": bool(is_leaf),

                "prediction": predicted_class,

                "prediction_name": (
                    class_names[predicted_class]
                ),

                "class_distribution": class_distribution,
            }
        )

    # Feature importance
    feature_importance = []

    for feature, value in zip(
        feature_names,
        model.feature_importances_,
    ):

        feature_importance.append(
            {
                "feature": feature,
                "importance": round(
                    float(value),
                    6,
                ),
            }
        )

    feature_importance.sort(
        key=lambda item: item["importance"],
        reverse=True,
    )

    split_explorer = build_split_explorer(
        model,
        X_train,
        y_train,
        feature_names,
        class_names,
    )


    train_predictions = model.predict(X_train)

    train_accuracy = float(
        accuracy_score(y_train, train_predictions)
    )

    validation_accuracy = float(accuracy)

    actual_depth = int(model.get_depth())
    node_count = int(model.tree_.node_count)
    leaf_count = int(model.get_n_leaves())

    test_decision_path = model.decision_path(X_test)
    error_node_counts = {}

    for row_position, (actual, predicted) in enumerate(
        zip(y_test, predictions)
    ):
        if actual != predicted:
            visited_nodes = test_decision_path[row_position].indices

            for node_id in visited_nodes:
                key = str(int(node_id))
                error_node_counts[key] = (
                    error_node_counts.get(key, 0) + 1
                )

    max_error_node_count = max(
        error_node_counts.values(),
        default=0,
    )

    return {
        "task": "classification",
        "model_id": save_model(model, feature_names, feature_encoders, class_names, "classification"),
        "depth_curve": depth_scores(model, X_train, y_train, X_test, y_test, class_names),
        "threshold_curves": threshold_curves,
        "dataset": {
            "filename": file.filename,
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "features": feature_names,
            "target": target,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            **feature_context(X_train, df, feature_encoders),
            "imputation": {
                "strategy": imputation_strategy,
                "imputed_cells": sum(item["count"] for item in imputed_counts.values()),
                "target_rows_dropped": target_missing_rows,
                "columns": imputed_counts,
            },
        },

        "metrics": {
            "accuracy": round(
                float(accuracy),
                4,
            ),
            "precision": round(
                float(precision),
                4,
            ),
            "recall": round(
                float(recall),
                4,
            ),
            "f1": round(
                float(f1),
                4,
            ),
            "balanced_accuracy": round(
                float(balanced_accuracy_score(y_test, predictions)),
                4,
            ),
            "macro_precision": round(float(macro_precision), 4),
            "macro_recall": round(float(macro_recall), 4),
            "macro_f1": round(float(macro_f1), 4),
            "specificity": round(
                float(np.mean([item["specificity"] for item in per_class_metrics])),
                4,
            ),
            "negative_predictive_value": round(
                float(np.mean([item["negative_predictive_value"] for item in per_class_metrics])),
                4,
            ),
            "false_positive_rate": round(
                float(np.mean([item["false_positive_rate"] for item in per_class_metrics])),
                4,
            ),
            "roc_auc": round(
                float(np.average(
                    [item["roc_auc"] for item in per_class_metrics if item["roc_auc"] is not None],
                    weights=[
                        item["support"]
                        for item in per_class_metrics
                        if item["roc_auc"] is not None
                    ],
                )),
                4,
            ) if any(item["roc_auc"] is not None for item in per_class_metrics) else None,
            "matthews_correlation": round(
                float(matthews_corrcoef(y_test, predictions)),
                4,
            ),
            "cohen_kappa": round(
                float(cohen_kappa_score(y_test, predictions)),
                4,
            ),
            "training_time_ms": round(float(training_time_ms), 3),
            "per_class": per_class_metrics,
        },

        "confusion_matrix": cm.tolist(),

        "learning_curve": learning_curve_data,

        "confusion_rows": confusion_rows,

        "class_names": class_names,

        "split_explorer": split_explorer,

        "tree": nodes,

        "feature_importance": feature_importance,

        "complexity": {
            "requested_max_depth": int(max_depth),
            "requested_criterion": criterion,
            "requested_splitter": splitter,
            "requested_min_samples_split": int(min_samples_split),
            "requested_min_samples_leaf": int(min_samples_leaf),
            "requested_max_leaf_nodes": int(max_leaf_nodes or 0),
            "requested_max_features": max_features,
            "requested_class_weight": class_weight,
            "requested_min_impurity_decrease": float(min_impurity_decrease),
            "requested_ccp_alpha": float(ccp_alpha),
            "random_state": 42,
            "actual_depth": actual_depth,
            "node_count": node_count,
            "leaf_count": leaf_count,
            "train_accuracy": round(train_accuracy, 4),
            "validation_accuracy": round(validation_accuracy, 4),
            "generalization_gap": round(
                train_accuracy - validation_accuracy,
                4,
            ),
            "error_node_counts": error_node_counts,
            "max_error_node_count": max_error_node_count,
        },
    }


# ============================================================
# P3 — MODEL UNDERSTANDING LAB
# ============================================================

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.decomposition import PCA
import numpy as np


def p3_prepare_dataset(file_bytes, target):
    import io

    df = pd.read_csv(io.BytesIO(file_bytes))

    if target not in df.columns:
        raise ValueError(
            f"Target '{target}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    df = df.dropna(subset=[target]).copy()

    X = df.drop(columns=[target])
    y = df[target].copy()

    feature_names = list(X.columns)

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = [
        column
        for column in X.columns
        if column not in numeric_columns
    ]

    X_encoded = X.copy()

    feature_encoders = {}

    for column in categorical_columns:
        encoder = LabelEncoder()

        values = X_encoded[column].astype(str)

        X_encoded[column] = encoder.fit_transform(values)

        feature_encoders[column] = encoder

    X_encoded = X_encoded.replace(
        [np.inf, -np.inf],
        np.nan
    )

    for column in X_encoded.columns:
        X_encoded[column] = pd.to_numeric(
            X_encoded[column],
            errors="coerce"
        )

        X_encoded[column] = X_encoded[column].fillna(
            X_encoded[column].median()
        )

    target_encoder = LabelEncoder()
    y_encoded = target_encoder.fit_transform(
        y.astype(str)
    )

    class_names = [
        str(value)
        for value in target_encoder.classes_
    ]

    if len(class_names) < 2:
        raise ValueError(
            "The target must contain at least two classes."
        )

    return (
        df,
        X_encoded.astype(float),
        y_encoded,
        feature_names,
        class_names,
    )


def p3_metrics(y_true, predictions):
    return {
        "accuracy": round(
            float(
                accuracy_score(
                    y_true,
                    predictions
                )
            ),
            4,
        ),
        "precision": round(
            float(
                precision_score(
                    y_true,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            4,
        ),
        "recall": round(
            float(
                recall_score(
                    y_true,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            4,
        ),
        "f1": round(
            float(
                f1_score(
                    y_true,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            4,
        ),
    }


@app.post("/p3/analyze")
async def p3_analyze(
    file: UploadFile = File(...),
    target: str = Query("target"),
    model_name: str = Query("logistic"),
):
    try:
        contents = await file.read()

        (
            df,
            X,
            y,
            feature_names,
            class_names,
        ) = p3_prepare_dataset(
            contents,
            target,
        )

        if len(X) < 6:
            raise ValueError(
                "Dataset needs at least 6 rows for P3 analysis."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y if len(np.unique(y)) > 1 else None,
        )

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(
            X_train
        )

        X_test_scaled = scaler.transform(
            X_test
        )

        model_key = model_name.lower().strip()

        if model_key == "logistic":
            model = LogisticRegression(
                max_iter=1000,
                random_state=42,
            )

            model.fit(
                X_train_scaled,
                y_train
            )

            predictions = model.predict(
                X_test_scaled
            )

            coefficients = []

            raw_coef = model.coef_

            if raw_coef.ndim == 1:
                raw_coef = raw_coef.reshape(1, -1)

            importance_values = np.mean(
                np.abs(raw_coef),
                axis=0
            )

            for feature, value in zip(
                feature_names,
                importance_values
            ):
                coefficients.append({
                    "feature": str(feature),
                    "value": round(
                        float(value),
                        6
                    ),
                })

            coefficients.sort(
                key=lambda item: item["value"],
                reverse=True,
            )

        elif model_key == "knn":
            model = KNeighborsClassifier(
                n_neighbors=min(
                    5,
                    max(
                        1,
                        len(X_train) - 1
                    ),
                )
            )

            model.fit(
                X_train_scaled,
                y_train
            )

            predictions = model.predict(
                X_test_scaled
            )

            coefficients = []

        elif model_key == "svm":
            model = SVC(
                kernel="rbf",
                probability=True,
                random_state=42,
            )

            model.fit(
                X_train_scaled,
                y_train
            )

            predictions = model.predict(
                X_test_scaled
            )

            coefficients = []

        elif model_key == "random_forest":
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=6,
                random_state=42,
            )

            model.fit(
                X_train,
                y_train
            )

            predictions = model.predict(
                X_test
            )

            coefficients = [
                {
                    "feature": str(feature),
                    "value": round(
                        float(value),
                        6
                    ),
                }
                for feature, value in zip(
                    feature_names,
                    model.feature_importances_,
                )
            ]

            coefficients.sort(
                key=lambda item: item["value"],
                reverse=True,
            )

        elif model_key == "decision_tree":
            model = DecisionTreeClassifier(
                max_depth=4,
                random_state=42,
            )

            model.fit(
                X_train,
                y_train
            )

            predictions = model.predict(
                X_test
            )

            coefficients = [
                {
                    "feature": str(feature),
                    "value": round(
                        float(value),
                        6
                    ),
                }
                for feature, value in zip(
                    feature_names,
                    model.feature_importances_,
                )
            ]

            coefficients.sort(
                key=lambda item: item["value"],
                reverse=True,
            )

        else:
            raise ValueError(
                "Unsupported P3 model. "
                "Use decision_tree, logistic, knn, svm, "
                "or random_forest."
            )

        metrics = p3_metrics(
            y_test,
            predictions
        )

        matrix = confusion_matrix(
            y_test,
            predictions,
        ).tolist()

        probability_rows = []

        if hasattr(
            model,
            "predict_proba"
        ):
            probabilities = model.predict_proba(
                X_test_scaled
                if model_key in {
                    "logistic",
                    "knn",
                    "svm",
                }
                else X_test
            )

            for index, row in enumerate(
                probabilities
            ):
                probability_rows.append({
                    "row": int(
                        X_test.index[index]
                    ),
                    "actual": class_names[
                        int(y_test[index])
                    ],
                    "predicted": class_names[
                        int(predictions[index])
                    ],
                    "probabilities": {
                        class_names[class_index]:
                            round(
                                float(value),
                                4
                            )
                        for class_index, value
                        in enumerate(row)
                    },
                })

        # ----------------------------------------------------
        # 2D projection for visualization.
        # This is intentionally a visualization projection,
        # not a replacement for the full-dimensional model.
        # ----------------------------------------------------

        projection_scaler = StandardScaler()

        X_scaled_all = projection_scaler.fit_transform(X)

        if X.shape[1] >= 2:
            pca = PCA(
                n_components=2,
                random_state=42
            )

            projected = pca.fit_transform(
                X_scaled_all
            )

            projection_explained = [
                round(
                    float(value),
                    4
                )
                for value in pca.explained_variance_ratio_
            ]
        else:
            first = X_scaled_all[:, 0]

            projected = np.column_stack([
                first,
                np.zeros_like(first)
            ])

            projection_explained = [
                1.0,
                0.0,
            ]

        boundary_model = SVC(
            kernel="rbf",
            probability=True,
            random_state=42,
        )

        boundary_model.fit(
            projected,
            y
        )

        min_x = float(
            projected[:, 0].min()
        )

        max_x = float(
            projected[:, 0].max()
        )

        min_y = float(
            projected[:, 1].min()
        )

        max_y = float(
            projected[:, 1].max()
        )

        x_padding = max(
            0.5,
            (max_x - min_x) * 0.12
        )

        y_padding = max(
            0.5,
            (max_y - min_y) * 0.12
        )

        grid_x = np.linspace(
            min_x - x_padding,
            max_x + x_padding,
            35,
        )

        grid_y = np.linspace(
            min_y - y_padding,
            max_y + y_padding,
            35,
        )

        grid = np.array([
            [x, y_value]
            for x in grid_x
            for y_value in grid_y
        ])

        grid_prediction = boundary_model.predict(
            grid
        )

        boundary_points = []

        for point, prediction in zip(
            grid,
            grid_prediction
        ):
            boundary_points.append({
                "x": round(
                    float(point[0]),
                    4
                ),
                "y": round(
                    float(point[1]),
                    4
                ),
                "class_index": int(
                    prediction
                ),
            })

        scatter_rows = []

        for index, point in enumerate(
            projected
        ):
            scatter_rows.append({
                "row": int(
                    df.index[index]
                ),
                "x": round(
                    float(point[0]),
                    4
                ),
                "y": round(
                    float(point[1]),
                    4
                ),
                "class_index": int(
                    y[index]
                ),
                "class_name": class_names[
                    int(y[index])
                ],
            })

        # ----------------------------------------------------
        # KNN neighbor explanation
        # ----------------------------------------------------

        neighbors = []

        if model_key == "knn":
            distances, indices = model.kneighbors(
                X_test_scaled,
                n_neighbors=min(
                    5,
                    len(X_train)
                ),
            )

            for test_position in range(
                len(X_test)
            ):
                neighbor_items = []

                for distance, train_position in zip(
                    distances[test_position],
                    indices[test_position],
                ):
                    neighbor_items.append({
                        "row": int(
                            X_train.index[
                                train_position
                            ]
                        ),
                        "distance": round(
                            float(distance),
                            4
                        ),
                        "class": class_names[
                            int(
                                y_train[
                                    train_position
                                ]
                            )
                        ],
                    })

                neighbors.append({
                    "test_row": int(
                        X_test.index[
                            test_position
                        ]
                    ),
                    "neighbors": neighbor_items,
                })

        svm_info = None

        if model_key == "svm":
            svm_info = {
                "kernel": "rbf",
                "support_vector_count": int(
                    len(model.support_)
                ),
                "support_vectors_per_class": [
                    int(value)
                    for value in model.n_support_
                ],
            }

        forest_info = None

        if model_key == "random_forest":
            tree_count = len(
                model.estimators_
            )

            forest_predictions = []

            for estimator in model.estimators_:
                forest_predictions.append(
                    estimator.predict(
                        X_test
                    )
                )

            forest_predictions = np.array(
                forest_predictions
            )

            voting = []

            for row_position in range(
                len(X_test)
            ):
                votes = {}

                for prediction in forest_predictions[
                    :, row_position
                ]:
                    key = int(prediction)
                    votes[key] = (
                        votes.get(key, 0) + 1
                    )

                voting.append({
                    "row": int(
                        X_test.index[row_position]
                    ),
                    "votes": {
                        class_names[int(key)]:
                            int(value)
                        for key, value in votes.items()
                    },
                    "trees": tree_count,
                })

            forest_info = {
                "tree_count": tree_count,
                "voting": voting,
            }

        return {
            "model": model_key,
            "classes": class_names,
            "features": feature_names,
            "metrics": metrics,
            "confusion_matrix": matrix,
            "feature_effects": coefficients,
            "probabilities": probability_rows,
            "projection": {
                "explained_variance": projection_explained,
                "points": scatter_rows,
                "boundary": boundary_points,
            },
            "knn_neighbors": neighbors,
            "svm": svm_info,
            "random_forest": forest_info,
            "dataset": {
                "rows": int(len(df)),
                "features": int(len(feature_names)),
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
            },
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"P3 analysis failed: {str(exc)}"
        )


assets_dir = FRONTEND_DIST / "assets"
if assets_dir.is_dir():
    app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend-assets")
