"""Compare baselines on validation, then evaluate the selected model on test."""
import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from integrate import OUT, LABELS, check
from config import RANDOM_SEED, FINAL_KEYS


def run():
    data = pd.read_csv(OUT / "final_dataset.csv.gz")
    # Labels, target metadata and IDs must never become predictors.
    excluded = LABELS + ["season", "player_id", "player_name", "team_id",
                         "cutoff_gw", "target_gw", "split"]
    x = pd.get_dummies(data.drop(columns=excluded), columns=["position"], dtype=float)
    check(not any(c.startswith("target_") for c in x), "Unexpected target field")
    y = data.target_points
    train = data.split.eq("train")
    models = {
        "recent_average": None,
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=100)),
        "gradient_boosting": HistGradientBoostingRegressor(
            max_iter=100, max_leaf_nodes=15, min_samples_leaf=100,
            learning_rate=0.08, early_stopping=False, random_state=RANDOM_SEED)
    }
    scores = []

    def predict(name, mask):
        if models[name] is None:
            return data.loc[mask, "player_points_avg_5"].to_numpy()
        return models[name].predict(x.loc[mask])

    def evaluate(name, split):
        mask = data.split.eq(split)
        errors = predict(name, mask) - y[mask].to_numpy()
        scores.append(dict(split=split, model=name, rows=len(errors),
                           MAE=np.abs(errors).mean(), RMSE=np.sqrt(np.mean(errors ** 2))))

    for name, model in models.items():
        if model is not None:
            model.fit(x.loc[train], y.loc[train])
        evaluate(name, "validation")
    best = min(scores, key=lambda row: row["MAE"])["model"]
    for name in dict.fromkeys(["recent_average", best]):
        evaluate(name, "test")
    print(pd.DataFrame(scores).to_string(index=False))
    print("Selected by validation MAE:", best)
    pd.DataFrame(scores).to_csv(OUT / "model_metrics.csv", index=False)

    live = data.split.eq("live")
    predictions = data.loc[live, FINAL_KEYS + ["target_gw", "player_name", "team_id",
                                               "position", "player_price", "fixture_count"]].copy()
    predictions["predicted_points"] = predict(best, live)
    predictions["model"] = best
    check(np.isfinite(predictions.predicted_points).all(), "Invalid predictions")
    predictions.to_csv(OUT / "live_predictions.csv", index=False, encoding="utf-8-sig")
    print("Live predictions:", len(predictions))


if __name__ == "__main__":
    run()

