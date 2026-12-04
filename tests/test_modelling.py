import numpy as np
import pandas as pd

from fema.modelling import SEED, model_zoo, sample_rows, split_data, split_labels, time_split, tune


def _synthetic(n=2000, seed=0):
    """Small frame with the real feature columns: numeric noise plus one informative flag."""
    from fema.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(NUMERIC_FEATURES))), columns=NUMERIC_FEATURES)
    for c in CATEGORICAL_FEATURES:
        X[c] = rng.choice(["0.0", "1.0", np.nan], size=n).astype(object)
    y = pd.Series((X["days_to_apply"] + rng.normal(scale=0.5, size=n) < 0.2).astype(int))
    return X, y


def test_split_proportions_and_stratification():
    X, y = _synthetic(10_000)
    parts = split_data(X, y)
    sizes = {k: len(v[0]) for k, v in parts.items()}
    assert abs(sizes["train"] - 7000) <= 1 and abs(sizes["val"] - 1500) <= 1 and abs(sizes["test"] - 1500) <= 1
    rates = [parts[k][1].mean() for k in ("train", "val", "test")]
    assert max(rates) - min(rates) <= 0.01
    all_idx = np.concatenate([parts[k][0].index for k in parts])
    assert len(set(all_idx)) == len(X)


def test_time_split_orders_by_date():
    df = pd.DataFrame({"appliedDate": pd.to_datetime(["2024-10-05", "2024-09-30", "2024-12-01", "2024-10-20",
                                                      "2024-11-11"])})
    early, late = time_split(df, test_frac=0.4)
    assert list(early) == [1, 0, 3] and list(late) == [4, 2]


def test_sample_rows_covers_all_splits():
    X, y = _synthetic(10_000)
    parts = split_data(X, y)
    labels = split_labels(sample_rows(X, y, 2000), parts)
    counts = pd.Series(labels).value_counts(normalize=True)
    assert set(counts.index) == {"train", "val", "test"}
    assert abs(counts["train"] - 0.70) < 0.05


def test_model_zoo_names():
    zoo = model_zoo()
    assert set(zoo) == {"dummy", "logreg", "rf", "hgb"}
    for pipe, _ in zoo.values():
        assert [name for name, _ in pipe.steps] == ["prep", "clf"]
    assert zoo["logreg"][0].named_steps["prep"].transformers[0][1].steps[-1][0] == "scale"
    assert zoo["hgb"][0].named_steps["prep"].transformers[0][1].steps[-1][0] == "impute"


def test_tune_returns_fitted_pipeline():
    X, y = _synthetic(600)
    best, info = tune("logreg", X, y, n_iter=2, sample=400, cv=2)
    assert set(info) >= {"best_params", "cv_auc_mean", "cv_auc_std", "cv_results"}
    assert 0.5 < info["cv_auc_mean"] <= 1.0
    p = best.predict_proba(X)[:, 1]
    assert p.shape == (600,) and SEED == 42
