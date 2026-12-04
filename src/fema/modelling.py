"""splits, models, random search"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from fema.features import build_preprocessor

# same seed everywhere so results repeat
SEED = 42


def split_data(X: pd.DataFrame, y: pd.Series, seed: int = SEED) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """70/15/15 stratified. take 30% out first, then halve it into val and test"""
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.50, stratify=y_rest,
                                                    random_state=seed)
    return {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}


def time_split(df: pd.DataFrame, date_col: str = "appliedDate", test_frac: float = 0.2) -> tuple[pd.Index, pd.Index]:
    """first 80% by date = train, last 20% = test. to see how it does on later applications"""
    order = df[date_col].sort_values(kind="stable").index
    cut = int(round(len(order) * (1 - test_frac)))
    return order[:cut], order[cut:]


def sample_rows(X: pd.DataFrame, y: pd.Series, n: int, seed: int = SEED + 1) -> pd.Index:
    """stratified sample for the app.
    seed is different from split_data on purpose - same seed would give the same shuffle and
    the sample would end up being only train rows
    """
    idx, _ = train_test_split(X.index, train_size=n, stratify=y, random_state=seed)
    return idx


def split_labels(index: pd.Index, parts: dict[str, tuple[pd.DataFrame, pd.Series]]) -> np.ndarray:
    """'train'/'val'/'test' label per row"""
    return np.select([index.isin(parts["train"][0].index), index.isin(parts["val"][0].index)],
                     ["train", "val"], "test")


def model_zoo() -> dict[str, tuple[Pipeline, dict]]:
    """(pipeline, search space) for each model.
    preprocessor is inside the pipeline -> refitted on every CV fold, no leak from the held-out fold
    """
    def pipe(kind, clf):
        return Pipeline([("prep", build_preprocessor(kind)), ("clf", clf)])

    return {
        # baseline, always says "eligible"
        "dummy": (pipe("tree", DummyClassifier(strategy="most_frequent")), {}),
        # C = 1/regularisation strength, log scale
        "logreg": (pipe("linear", LogisticRegression(max_iter=2000)),
                   {"clf__C": loguniform(1e-3, 1e2)}),
        "rf": (pipe("tree", RandomForestClassifier(n_jobs=-1, random_state=SEED)),
               {"clf__n_estimators": randint(200, 501), "clf__max_depth": [10, 20, None],
                "clf__min_samples_leaf": randint(1, 21), "clf__max_features": ["sqrt", 0.3]}),
        "hgb": (pipe("tree", HistGradientBoostingClassifier(random_state=SEED)),
                {"clf__learning_rate": uniform(0.02, 0.18), "clf__max_leaf_nodes": randint(15, 64),
                 "clf__min_samples_leaf": randint(20, 201), "clf__l2_regularization": uniform(0.0, 1.0)}),
    }


def tune(name: str, X_train: pd.DataFrame, y_train: pd.Series, n_iter: int = 20, sample: int = 60_000,
         cv: int = 5, seed: int = SEED) -> tuple[Pipeline, dict]:
    """random search on a 60k sample (full train is too slow), then refit best params on all of X_train"""
    pipeline, space = model_zoo()[name]
    if not space:
        # dummy - nothing to tune
        return pipeline.fit(X_train, y_train), {"best_params": {}, "cv_auc_mean": 0.5, "cv_auc_std": 0.0,
                                                "cv_results": pd.DataFrame()}
    if sample < len(X_train):
        X_s, _, y_s, _ = train_test_split(X_train, y_train, train_size=sample, stratify=y_train, random_state=seed)
    else:
        X_s, y_s = X_train, y_train

    # RF already uses all cores per fit, running folds in parallel too ran out of memory
    search = RandomizedSearchCV(pipeline, space, n_iter=n_iter, scoring="roc_auc",
                                cv=StratifiedKFold(cv, shuffle=True, random_state=seed), random_state=seed,
                                n_jobs=1 if name == "rf" else -1, refit=False)
    search.fit(X_s, y_s)
    # best mean AUC
    i = int(np.argmax(search.cv_results_["mean_test_score"]))
    best_params = search.cv_results_["params"][i]
    best = pipeline.set_params(**best_params).fit(X_train, y_train)
    return best, {
        "best_params": best_params,
        "cv_auc_mean": float(search.cv_results_["mean_test_score"][i]),
        "cv_auc_std": float(search.cv_results_["std_test_score"][i]),
        "cv_results": pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score",
                                                        "rank_test_score"]],
    }
