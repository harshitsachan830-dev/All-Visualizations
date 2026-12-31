from __future__ import annotations

import os
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from engine import (
    compare_models,
    explore_slice,
    list_datasets,
    load_pretrained_default,
    run_hyperparameter_experiment,
    train_full_session,
)

app = FastAPI(title="Gradient Boosting Visualizer API", version="2.0.0")
frontend_origins = [
    origin.strip()
    for origin in os.getenv("FRONTEND_ORIGINS", "").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "https://gradient-boosting-frontend.onrender.com",
        *frontend_origins,
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TrainRequest(BaseModel):
    dataset: str = "iris"
    task: Literal["classification", "regression"] = "classification"
    target: str | None = None
    rows: list[dict[str, Any]] | None = None
    imputation: dict[str, Literal["mean", "median", "mode"]] = Field(default_factory=dict)
    n_estimators: int = Field(default=80, ge=2, le=500)
    learning_rate: float = Field(default=0.08, gt=0, le=1)
    max_depth: int = Field(default=2, ge=1, le=6)
    min_samples_split: int = Field(default=2, ge=2, le=40)
    min_samples_leaf: int = Field(default=1, ge=1, le=40)
    subsample: float = Field(default=0.85, gt=0, le=1)
    max_features: str | None = "all"
    loss: str = "log_loss"
    criterion: Literal["friedman_mse", "squared_error"] = "friedman_mse"
    ccp_alpha: float = Field(default=0.0, ge=0.0, le=1.0)
    early_stopping: bool = False
    validation_fraction: float = Field(default=0.15, ge=0.05, le=0.4)
    n_iter_no_change: int = Field(default=10, ge=2, le=50)
    tol: float = Field(default=1e-4, gt=0, le=0.1)
    random_state: int = 42
    validation_size: float = Field(default=0.25, ge=0.1, le=0.4)


class ExploreRequest(BaseModel):
    model_id: str
    mode: Literal["1d", "2d", "3d"] = "2d"
    x_feature: str | None = None
    y_feature: str | None = None
    z_feature: str | None = None
    reference: Literal["median", "mean", "mode", "row"] = "median"
    reference_row_id: str | None = None
    grid_size: int = Field(default=20, ge=10, le=36)
    class_index: int = 0
    round: int = 1


class ExperimentRequest(BaseModel):
    dataset: str = "iris"
    task: Literal["classification", "regression"] = "classification"
    target: str | None = None
    rows: list[dict[str, Any]] | None = None
    imputation: dict[str, Literal["mean", "median", "mode"]] = Field(default_factory=dict)
    experiment: Literal["one_factor", "lr_estimators", "depth_leaf", "seeds"] = "one_factor"
    factor: Literal["n_estimators", "learning_rate", "max_depth", "min_samples_leaf", "subsample"] = "max_depth"
    n_estimators: int = Field(default=80, ge=2, le=300)
    learning_rate: float = Field(default=0.08, gt=0, le=1)
    max_depth: int = Field(default=2, ge=1, le=6)
    min_samples_leaf: int = Field(default=1, ge=1, le=40)
    subsample: float = Field(default=0.85, gt=0, le=1)
    random_state: int = 42


class CompareRequest(BaseModel):
    dataset: str = "iris"
    task: Literal["classification", "regression"] = "classification"
    target: str | None = None
    rows: list[dict[str, Any]] | None = None
    imputation: dict[str, Literal["mean", "median", "mode"]] = Field(default_factory=dict)
    n_estimators: int = Field(default=80, ge=2, le=300)
    learning_rate: float = Field(default=0.08, gt=0, le=1)
    max_depth: int = Field(default=2, ge=1, le=6)
    subsample: float = Field(default=0.85, gt=0, le=1)
    random_state: int = 42


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "2.0.0"}


@app.get("/api/datasets")
def datasets() -> list[dict[str, str]]:
    return list_datasets()


@app.get("/api/pretrained")
def pretrained() -> dict[str, Any]:
    return load_pretrained_default()


@app.post("/api/train")
def train(request: TrainRequest) -> dict[str, Any]:
    return train_full_session(request)


@app.post("/api/explore")
def explore(request: ExploreRequest) -> dict[str, Any]:
    return explore_slice(request)


@app.post("/api/experiment")
def experiment(request: ExperimentRequest) -> dict[str, Any]:
    return run_hyperparameter_experiment(request)


@app.post("/api/compare")
def compare(request: CompareRequest) -> dict[str, Any]:
    return compare_models(request)
