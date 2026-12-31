"""Build the Customer Lab CSV and its fitted artifacts. Run from CatBoost/."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from backend import main

FEATURES = [
    "sessions_per_week", "support_tickets", "tenure_months", "monthly_fee",
    "feature_adoption", "payment_delays", "plan", "region", "signup_channel",
]


def make_customers() -> pd.DataFrame:
    rng = np.random.default_rng(4201)
    n = 780
    plan = rng.choice(["Basic", "Plus", "Pro"], n, p=[.43, .38, .19])
    region = rng.choice(["North", "South", "West", "East"], n)
    channel = rng.choice(["Direct", "Referral", "Partner"], n, p=[.45, .35, .20])
    tenure = rng.integers(1, 61, n)
    adoption = np.clip(rng.beta(2.3, 2.0, n) + .08 * (plan == "Pro"), .01, .99)
    sessions = np.clip(1.4 + 13 * adoption + rng.normal(0, 2.4, n), .2, 22)
    tickets = rng.poisson(1.1 + .85 * (region == "East") + 1.55 * (1 - adoption))
    delays = np.clip(rng.poisson(.35 + .55 * (plan == "Basic"), n), 0, 6)
    fee = np.select([plan == "Basic", plan == "Plus"], [22, 46], default=75) + rng.normal(0, 4, n)
    # Thresholds, nonlinear interactions, and noise produce interpretable regions and honest model errors.
    risk = (1.55 * (tickets >= 4) + 1.7 * (sessions < 5) + .55 * (delays >= 2)
            + .95 * ((sessions < 8) & (tickets >= 3)) - .7 * (tenure > 30)
            - .55 * (channel == "Referral") + rng.normal(0, .95, n))
    renew = np.where(risk > 1.4, "Leaves", "Renews")
    upgrade = (1.05 * (sessions > 9) + 1.1 * (adoption > .63) + .45 * (plan == "Plus")
               + .55 * ((plan == "Basic") & (tenure > 25)) + rng.normal(0, .58, n))
    outcome = np.where(risk > 1.65, "Leaves", np.where(upgrade > 1.75, "Upgrades", "Stays"))
    spend = np.maximum(4, fee + 1.2 * sessions + 17 * adoption + .22 * tenure
                       + 15 * ((sessions > 9) & (plan == "Pro"))
                       - 6 * (tickets >= 4) + rng.normal(0, 6.5, n))
    data = pd.DataFrame(dict(zip(FEATURES, [sessions, tickets, tenure, fee, adoption, delays, plan, region, channel])))
    # Leave enough complete rows for PCA and t-SNE while giving the missingness plots real examples.
    for col, count in [("monthly_fee", 27), ("feature_adoption", 22), ("signup_channel", 28), ("region", 15)]:
        data.loc[rng.choice(n, count, replace=False), col] = np.nan
    return data.assign(renewal=renew, account_outcome=outcome, next_month_spend=spend).round(3)


def build() -> None:
    state = main.active_workspace.get()
    main.DEMO_DIR.mkdir(exist_ok=True)
    make_customers().to_csv(main.DEMO_CSV, index=False)
    # Read the written CSV so model inputs and runtime data share the exact schema and precision.
    state.frame = pd.read_csv(main.DEMO_CSV)
    state.dataset_name = main.DEMO_CSV.name
    for profile, (target, task) in main.DEMO_PROFILES.items():
        state.experiments = []
        baseline = None
        for depth, rate in [(4, .04), (4, .10), (7, .04), (7, .10)]:
            entry = main.run_experiment(main.TrainRequest(
                target=target, task=task, features=FEATURES, iterations=120, depth=depth,
                learning_rate=rate, random_seed=42, validation_fraction=.25, cv_folds=3,
            ))
            if (depth, rate) == (4, .10):
                state.model.save_model(str(main.DEMO_DIR / f"{profile}.cbm"))
                baseline = {
                    "result": entry["training_result"],
                    "defaults": state.training_defaults,
                    "sentinels": state.category_sentinels,
                    "validation_index": state.validation_features.index.tolist(),
                }
        assert baseline is not None
        baseline["experiments"] = state.experiments
        (main.DEMO_DIR / f"{profile}.json").write_text(
            json.dumps(baseline, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8"
        )
        print(f"{profile}: {baseline['result']['iterations']} fitted trees, {len(state.experiments)} experiment runs")


if __name__ == "__main__":
    build()
