from __future__ import annotations

from time import perf_counter

from engine import save_pretrained_default
from main import TrainRequest


def main() -> None:
    req = TrainRequest(
        dataset="iris",
        task="classification",
        n_estimators=80,
        learning_rate=0.08,
        max_depth=2,
        min_samples_split=2,
        min_samples_leaf=1,
        subsample=0.85,
        max_features="all",
        loss="log_loss",
        criterion="friedman_mse",
        ccp_alpha=0.0,
        early_stopping=False,
        validation_fraction=0.15,
        n_iter_no_change=10,
        random_state=42,
    )
    t0 = perf_counter()
    payload = save_pretrained_default(req)
    print(f"Saved pretrained snapshot '{payload['model_id']}' in {perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
