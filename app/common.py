"""shared loaders/helpers for the app pages.

raw OpenFEMA files are not in the repo, so the app only uses what the notebook saved:
  data/processed/app_sample.parquet   50,000-row stratified sample of all splits
  models/final_pipeline.joblib        final fitted pipeline and its cost-based threshold
  results/metrics.json                every number reported in the notebook
  results/figures/*.png               figures saved by the notebook
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
# so we can import the same fema code as the notebook
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fema.features import (CATEGORICAL_FEATURES, DAMAGE_FLAGS, INCOME_ORDER,  # noqa: E402
                           LEAKAGE_COLUMNS, NUMERIC_FEATURES, OCCUPANT_COLUMNS, TARGET)

SAMPLE_PATH = ROOT / "data" / "processed" / "app_sample.parquet"
MODEL_PATH = ROOT / "models" / "final_pipeline.joblib"
METRICS_PATH = ROOT / "results" / "metrics.json"
FIG_DIR = ROOT / "results" / "figures"

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
MODEL_LABELS = {"dummy": "Dummy (majority class)", "logreg": "Logistic regression",
                "rf": "Random forest", "hgb": "Histogram gradient boosting"}
# readable names for the fairness page
CODES = {"ownRent": {"O": "owner", "R": "renter"}}


def _require(path: Path) -> None:
    """show a normal error instead of a traceback if the notebook wasn't run"""
    if not path.exists():
        st.error(f"Missing `{path.relative_to(ROOT)}`. Run `notebooks/fema_ihp.ipynb` first: it saves "
                 "the model, the sample and the metrics this app reads.")
        st.stop()


# cached so files aren't reloaded on every click
@st.cache_data
def load_sample() -> pd.DataFrame:
    _require(SAMPLE_PATH)
    return pd.read_parquet(SAMPLE_PATH)


@st.cache_data
def load_metrics() -> dict:
    _require(METRICS_PATH)
    return json.loads(METRICS_PATH.read_text())


@st.cache_resource
def load_model() -> dict:
    _require(MODEL_PATH)
    return joblib.load(MODEL_PATH)


def split(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """rows of one split"""
    return df[df["split"] == name]


def leak_columns(df: pd.DataFrame) -> list[str]:
    """leak columns that exist in df"""
    return [c for c in LEAKAGE_COLUMNS if c in df.columns]


def build_row(answers: dict) -> pd.DataFrame:
    """form answers -> one model row (same features as fema.features).
    None = blank answer. county volume isn't needed, the pipeline has the train counts already
    """
    occ = [float(answers[c]) for c in OCCUPANT_COLUMNS]
    row = {c: float(answers[c]) for c in OCCUPANT_COLUMNS}
    row.update({
        "household_size": sum(occ),
        "n_dependants": occ[0] + occ[1] + occ[2] + occ[4],
        "days_to_apply": float(answers["days_to_apply"]),
        "income_ord": float(INCOME_ORDER.index(answers["grossIncome"])),
        "n_damage_flags": float(sum(str(answers.get(c)) in {"1", "1.0"} for c in DAMAGE_FLAGS)),
    })
    row.update({c: (np.nan if answers.get(c) is None else str(answers[c])) for c in CATEGORICAL_FEATURES})
    out = pd.DataFrame([row])[FEATURES]
    out[NUMERIC_FEATURES] = out[NUMERIC_FEATURES].astype(float)
    out[CATEGORICAL_FEATURES] = out[CATEGORICAL_FEATURES].astype(object)
    return out


def pct(x: float) -> str:
    """0.967 -> 96.7%"""
    return f"{x:.1%}"
