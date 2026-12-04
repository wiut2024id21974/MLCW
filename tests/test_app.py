"""App tests: every page runs from the committed artifacts alone (no raw data), and the
single-household form engineers features exactly as the notebook does."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
PAGES = ["Home.py", "pages/1_Data_Explorer.py", "pages/2_Preprocessing.py",
         "pages/3_Train_and_Predict.py", "pages/4_Evaluation_and_Fairness.py"]


@pytest.fixture(autouse=True)
def no_raw_data(monkeypatch):
    """Fail loudly if any page reads a CSV: the raw data is not deployed with the app."""
    def refuse(*args, **kwargs):
        raise AssertionError(f"app tried to read raw CSV data: {args[:1]}")
    monkeypatch.setattr(pd, "read_csv", refuse)
    monkeypatch.syspath_prepend(str(APP))
    yield
    sys.modules.pop("common", None)


@pytest.mark.parametrize("page", PAGES)
def test_pages_run_without_raw_data(page):
    at = AppTest.from_file(str(APP / page), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]


def test_predict_form_returns_probability():
    at = AppTest.from_file(str(APP / "pages/3_Train_and_Predict.py"), default_timeout=180).run()
    assert not at.exception
    probs = [m for m in at.metric if m.label == "Predicted probability of eligibility"]
    assert probs and probs[0].value.endswith("%")
    assert 0 <= float(probs[0].value.rstrip("%")) <= 100


def test_build_row_matches_feature_engineering():
    from fema.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
    import common
    answers = {c: "1.0" for c in CATEGORICAL_FEATURES}
    answers.update({"county": "Buncombe (County)", "applicantAge": "35-49", "grossIncome": "$30,001-$60,000",
                    "ownRent": "O", "residenceType": "H", "registrationMethod": "I", "currentLocation": "D",
                    "autoDamage": "0.0", "occupantsUnderTwo": 1, "occupants2to5": 0, "occupants6to18": 2,
                    "occupants19to64": 2, "occupants65andOver": 1, "days_to_apply": 10, "foodNeed": None})
    row = common.build_row(answers)
    assert list(row.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    r = row.iloc[0]
    assert (r["household_size"], r["n_dependants"], r["income_ord"], r["n_damage_flags"]) == (6, 4, 3, 3)
    assert r["days_to_apply"] == 10
    assert pd.isna(r["foodNeed"])  # a blank answer stays missing, as in feature_matrix
    assert r["county"] == "Buncombe (County)" and row["county"].dtype == object
    assert not np.isnan(row[NUMERIC_FEATURES].to_numpy(dtype=float)).any()
