import pandas as pd
import pytest

from fema.data import build_dataset
from fema.features import (ID_ADMIN_COLUMNS, JOIN_COLUMNS, LEAKAGE_COLUMNS, RAW_FEATURE_COLUMNS, TARGET,
                           audit_columns)


@pytest.fixture(scope="module")
def head():
    return build_dataset().head(50)


def test_audit_classifies_every_column(head):
    audit = audit_columns(head)
    assert list(audit["column"]) == list(head.columns)
    assert audit["role"].notna().all() and audit["reason"].str.len().gt(0).all()
    roles = audit.set_index("column")["role"]
    for col in ["ihpAmount", "insufficientDamage", "ineligibleInsurance", "verifiedOccupancy", "ineligibleReason"]:
        assert roles[col] == "leakage", col
    assert roles[TARGET] == "target"
    assert roles["applicantAge"] == "feature"
    assert set(audit["role"]) == {"feature", "leakage", "id_admin", "target", "join"}


def test_audit_rejects_unknown_column(head):
    with pytest.raises(ValueError, match="zzz"):
        audit_columns(head.assign(zzz=1))


def test_feature_and_leakage_disjoint():
    groups = [set(RAW_FEATURE_COLUMNS), set(LEAKAGE_COLUMNS), set(ID_ADMIN_COLUMNS), set(JOIN_COLUMNS), {TARGET}]
    assert sum(len(g) for g in groups) == len(set().union(*groups))
    assert len(RAW_FEATURE_COLUMNS) == 25


# ---- Task 3: preparation ----------------------------------------------------------
import numpy as np

from fema.features import (CATEGORICAL_FEATURES, INCOME_ORDER, NUMERIC_FEATURES, build_preprocessor,
                           engineer_features, feature_matrix)


def _rows():
    """Three synthetic registrations with every raw feature column."""
    base = {c: ["1.0", "0.0", np.nan] for c in RAW_FEATURE_COLUMNS}
    base.update({
        "county": ["Buncombe (County)", "Buncombe (County)", "Yancey (County)"],
        "applicantAge": ["35-49", "<19", "65+"],
        "grossIncome": ["No income reported", "$30,001-$60,000", ">$175,000"],
        "ownRent": ["O", "R", np.nan],
        "occupantsUnderTwo": ["0", "1", "0"], "occupants2to5": ["0", "0", "0"],
        "occupants6to18": [">5", "0", "0"], "occupants19to64": ["2", "1", "1"],
        "occupants65andOver": ["0", "0", "1"],
        "appliedDate": pd.to_datetime(["2024-10-05", "2024-11-04", "2024-09-28"], utc=True),
        "incidentBeginDate": pd.to_datetime(["2024-09-25"] * 3, utc=True),
        TARGET: [1, 0, 1],
        "ihpAmount": [5000.0, 0.0, 700.0],
        "haStatus": ["approved", np.nan, "approved"],
    })
    return pd.DataFrame(base)


def test_engineer_features_values():
    out = engineer_features(_rows())
    assert out["occupants6to18"].tolist() == [6, 0, 0]
    assert out["household_size"].tolist() == [8, 2, 2]
    assert out["n_dependants"].tolist() == [6, 1, 1]
    assert out["days_to_apply"].tolist() == [10, 40, 3]
    assert "county_app_volume" not in out  # learnt from training rows inside the pipeline


def test_income_order_mapping():
    assert INCOME_ORDER[0] == "No income reported" and INCOME_ORDER[-1] == ">$175,000" and len(INCOME_ORDER) == 7
    assert engineer_features(_rows())["income_ord"].tolist() == [0, 3, 6]


def test_feature_matrix_excludes_leakage():
    X, y = feature_matrix(engineer_features(_rows()))
    assert list(X.columns) == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert not set(X.columns) & set(LEAKAGE_COLUMNS)
    assert y.tolist() == [1, 0, 1]
    X_leaky, _ = feature_matrix(engineer_features(_rows()), include_leakage=True)
    assert {"ihpAmount", "haStatus"} <= set(X_leaky.columns)


def test_feature_matrix_keeps_missing_categoricals_missing():
    X, _ = feature_matrix(engineer_features(_rows()))
    assert X.loc[2, "ownRent"] is np.nan or pd.isna(X.loc[2, "ownRent"])
    assert "nan" not in set(X["ownRent"].dropna())
    assert X.loc[0, "homeDamage"] == "1.0"


def _fitted(kind="tree"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    X, y = feature_matrix(engineer_features(_rows()))
    return Pipeline([("prep", build_preprocessor(kind)), ("clf", LogisticRegression())]).fit(X, y), X


def test_pipeline_handles_unseen_category():
    pipe, X = _fitted()
    row = X.iloc[[0]].copy()
    row["county"] = "Nowhere (County)"
    p = pipe.predict_proba(row)[:, 1]
    assert 0 <= p[0] <= 1


def test_pipeline_predicts_all_missing_row():
    pipe, X = _fitted("linear")
    row = pd.DataFrame([[np.nan] * X.shape[1]], columns=X.columns)
    row[NUMERIC_FEATURES] = row[NUMERIC_FEATURES].astype(float)
    row[CATEGORICAL_FEATURES] = row[CATEGORICAL_FEATURES].astype(object)
    assert 0 <= pipe.predict_proba(row)[0, 1] <= 1


def test_linear_preprocessor_scales_tree_does_not():
    X, _ = feature_matrix(engineer_features(_rows()))
    lin = build_preprocessor("linear").set_output(transform="pandas").fit_transform(X)
    tree = build_preprocessor("tree").set_output(transform="pandas").fit_transform(X)
    assert abs(lin["household_size"].mean()) < 1e-9 and abs(lin["household_size"].std(ddof=0) - 1) < 1e-9
    assert tree["household_size"].tolist() == [8, 2, 2]
    assert "ownRent_not_reported" in tree.columns


def test_engineer_features_keeps_rare_large_counts():
    # Counts are bounded by FEMA's own '>5' bucket, so a rare value such as two infants
    # is real and must not be capped.
    rows = pd.concat([_rows().iloc[[1]]] * 300, ignore_index=True)
    rows.loc[0, "occupantsUnderTwo"] = "2"
    out = engineer_features(rows)
    assert out.loc[0, "occupantsUnderTwo"] == 2
    assert out.loc[0, "household_size"] == 3


def test_county_volume_is_learnt_from_training_rows_only():
    X, _ = feature_matrix(engineer_features(_rows()))  # training counties: Buncombe x2, Yancey x1
    prep = build_preprocessor("tree").set_output(transform="pandas").fit(X)
    new = X.iloc[[0, 2, 2]].copy()
    new["county"] = ["Buncombe (County)", "Yancey (County)", "Nowhere (County)"]
    out = prep.transform(new)
    assert out["county_app_volume"].tolist() == [2, 1, 0]  # unseen county: no training applications
    assert "county_app_volume" not in NUMERIC_FEATURES and "county" in CATEGORICAL_FEATURES
