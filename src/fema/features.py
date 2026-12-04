"""which columns the model can use + feature engineering + preprocessing

rule for each column: would FEMA know this when the household applies?
if it's filled in during/after the review -> leakage (model would basically see the answer)
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "ihpEligible"

# what the applicant tells FEMA when registering (+ the date)
RAW_FEATURE_COLUMNS = [
    "county", "applicantAge", "grossIncome", "ownRent", "residenceType", "primaryResidence",
    "occupantsUnderTwo", "occupants2to5", "occupants6to18", "occupants19to64", "occupants65andOver",
    "homeOwnersInsurance", "floodInsurance", "registrationMethod", "currentLocation",
    "selfAssessmentInformation", "utilitiesOut", "homeDamage", "autoDamage", "reportedDamage",
    "emergencyNeeds", "foodNeed", "shelterNeed", "accessFunctionalNeeds", "appliedDate",
]

# come from the declarations join
JOIN_COLUMNS = ["incidentBeginDate", "lastIAFilingDate", "designatedArea", "declared_county"]

# leakage, grouped by why
_LEAKAGE_GROUPS = {
    "decision or referral made by FEMA": [
        "ihpReferral", "ineligibleReason", "haReferral", "haEligible", "haStatus", "onaReferral",
        "onaEligible", "transientAccommodEligible", "onaMedicalAssistEligible", "onaDentalAssistEligible",
        "onaFuneralAssistEligible", "onaMovingAssistEligible", "onaOtherAssistEligible", "tsaEligible",
        "tsaCheckedIn", "rentalAssistanceEligible", "repairAssistanceEligible",
        "replacementAssistanceEligible", "personalPropertyEligible", "sbaApproved",
    ],
    "award amount or programme maximum (non-zero only if eligible)": [
        "ihpAmount", "fipAmount", "haAmount", "onaAmount", "transientAccommodAmount",
        "onaMedicalAssistAmount", "onaDentalAssistAmount", "onaFuneralAssistAmount",
        "onaMovingAssistAmount", "onaOtherAssistAmount", "rentalAssistanceAmount", "repairAmount",
        "replacementAmount", "personalPropertyAmount", "ihpMax", "haMax", "onaMax",
        "unmetNeedRp", "unmetNeedPp",
    ],
    "rental assistance outcome": [
        "rentalAssistanceEndDate", "rentalResourceCity", "rentalResourceStateAbbrev", "rentalResourceZipCode",
    ],
    "recorded by the FEMA home inspection": [
        "inspnIssued", "inspnReturned", "habitabilityRepairsRequired", "rpfvl", "ppfvl", "renterDamageLevel",
        "destroyed", "waterLevel", "highWaterLocation", "floodDamage", "floodDamageAmount",
        "foundationDamage", "foundationDamageAmount", "roofDamage", "roofDamageAmount",
    ],
    "verification check filled in during review (blank = never reached; blank rows are never eligible)": [
        "insufficientDamage", "ineligibleInsurance", "verifiedOwnership", "verifiedOccupancy",
    ],
}

# not leakage but useless/unsafe for the model
_ID_ADMIN_GROUPS = {
    "constant for this disaster": [
        "incidentTypeCode", "declarationDate", "disasterNumber", "censusYear", "damagedStateAbbreviation",
    ],
    "record identifier or refresh timestamp": ["id", "lastRefresh"],
    "location finer than county: too many levels, identifying": [
        "fips", "censusGeoid", "damagedCity", "damagedZipCode",
    ],
    "duplicate of the five occupant counts": ["householdComposition"],
}

LEAKAGE_COLUMNS = [c for cols in _LEAKAGE_GROUPS.values() for c in cols]
ID_ADMIN_COLUMNS = [c for cols in _ID_ADMIN_GROUPS.values() for c in cols]


def _role_table() -> dict[str, tuple[str, str]]:
    """column -> (role, reason)"""
    table = {TARGET: ("target", "what the model predicts")}
    table.update({c: ("feature", "reported by the applicant at registration") for c in RAW_FEATURE_COLUMNS})
    table.update({c: ("join", "from the disaster declaration (county level)") for c in JOIN_COLUMNS})
    for reason, cols in _LEAKAGE_GROUPS.items():
        table.update({c: ("leakage", reason) for c in cols})
    for reason, cols in _ID_ADMIN_GROUPS.items():
        table.update({c: ("id_admin", reason) for c in cols})
    return table


def audit_columns(df: pd.DataFrame) -> pd.DataFrame:
    """table with role + reason for every column.
    raises if some column isn't classified - so a new column in a data refresh can't sneak in
    """
    table = _role_table()
    unknown = [c for c in df.columns if c not in table]
    if unknown:
        raise ValueError(f"columns not classified: {unknown}")
    return pd.DataFrame([(c, *table[c]) for c in df.columns], columns=["column", "role", "reason"])


# ---- Preparation ------------------------------------------------------------------

OCCUPANT_COLUMNS = ["occupantsUnderTwo", "occupants2to5", "occupants6to18", "occupants19to64",
                    "occupants65andOver"]
DAMAGE_FLAGS = ["homeDamage", "autoDamage", "utilitiesOut", "reportedDamage"]
# low -> high, for income_ord
INCOME_ORDER = ["No income reported", "<$15,000", "$15,000-$30,000", "$30,001-$60,000",
                "$60,001-$120,000", "$120,001-$175,000", ">$175,000"]

NUMERIC_FEATURES = OCCUPANT_COLUMNS + ["household_size", "n_dependants", "days_to_apply", "income_ord",
                                       "n_damage_flags"]
# NB county_app_volume is NOT a column of X - CountyVolume learns it from train rows inside
# the preprocessor, so val/test never get counted.
# appliedDate only used via days_to_apply
CATEGORICAL_FEATURES = [c for c in RAW_FEATURE_COLUMNS if c not in OCCUPANT_COLUMNS + ["appliedDate"]]

# can't even go into the leaky demo model (free text, dates, 1000s of levels)
_LEAK_SKIP = {"ineligibleReason", "rentalAssistanceEndDate", "rentalResourceCity",
              "rentalResourceStateAbbrev", "rentalResourceZipCode"}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """new numeric features (no target used here)"""
    out = df.copy()
    for col in OCCUPANT_COLUMNS:
        # stored as text with a ">5" bucket -> 6. the bucket already caps them so no extra
        # outlier capping (2 babies is rare but real)
        out[col] = pd.to_numeric(out[col].astype(object).replace({">5": "6"}), errors="coerce")
    out["household_size"] = out[OCCUPANT_COLUMNS].sum(axis=1, min_count=1)
    # kids 0-18 + 65+
    out["n_dependants"] = out[["occupantsUnderTwo", "occupants2to5", "occupants6to18",
                               "occupants65andOver"]].sum(axis=1, min_count=1)
    # days between incident start and applying
    out["days_to_apply"] = (out["appliedDate"] - out["incidentBeginDate"]).dt.days
    out["income_ord"] = out["grossIncome"].map({v: i for i, v in enumerate(INCOME_ORDER)})
    flags = out[DAMAGE_FLAGS].apply(pd.to_numeric, errors="coerce").fillna(0)
    out["n_damage_flags"] = flags.sum(axis=1)
    return out


def _leak_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """leak cols for the demo, split numeric / categorical"""
    present = [c for c in LEAKAGE_COLUMNS if c in df.columns and c not in _LEAK_SKIP]
    numeric = [c for c in present if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    return numeric, [c for c in present if c not in numeric]


def feature_matrix(df: pd.DataFrame, include_leakage: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """X and y.
    categoricals -> text so 0/1 flags and codes get one-hot encoded; blanks stay NaN
    (preprocessor makes them "not_reported"). include_leakage only for the C.4 demo
    """
    numeric, categorical = list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES)
    if include_leakage:
        leak_num, leak_cat = _leak_columns(df)
        numeric, categorical = numeric + leak_num, categorical + leak_cat
    X = df[numeric + categorical].copy()
    X[numeric] = X[numeric].apply(pd.to_numeric, errors="coerce").astype(float)
    for col in categorical:
        s = X[col]
        X[col] = s.astype(str).astype(object).where(s.notna(), np.nan)
    return X, df[TARGET].astype(int)


class CountyVolume(BaseEstimator, TransformerMixin):
    """county -> how many TRAINING applications came from it (0 if county not seen).
    rough proxy for how badly the county got hit. counted in fit() so only train rows
    (or train folds in CV) count
    """

    def fit(self, X, y=None):
        self.counts_ = pd.Series(np.asarray(X)[:, 0]).value_counts()
        return self

    def transform(self, X):
        county = pd.Series(np.asarray(X)[:, 0])
        return county.map(self.counts_).fillna(0).astype(float).to_numpy().reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(["county_app_volume"], dtype=object)


def build_preprocessor(kind: Literal["linear", "tree"], numeric: list[str] | None = None,
                       categorical: list[str] | None = None) -> ColumnTransformer:
    """impute + encode (+ scale for logreg only). fitted on train only

    numeric: median (data is skewed). scaling only for logreg bc of the L2 penalty,
    trees don't care about scale.
    categorical: blank -> "not_reported" (blanks mean something, see EDA), then one-hot,
    unseen levels ignored
    """
    numeric = NUMERIC_FEATURES if numeric is None else numeric
    categorical = CATEGORICAL_FEATURES if categorical is None else categorical
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if kind == "linear":
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [("impute", SimpleImputer(strategy="constant", fill_value="not_reported")),
                 ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    parts = [("num", Pipeline(num_steps), numeric), ("cat", Pipeline(cat_steps), categorical)]
    if "county" in categorical:
        vol_steps = [("count", CountyVolume())] + ([("scale", StandardScaler())] if kind == "linear" else [])
        parts.append(("vol", Pipeline(vol_steps), ["county"]))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def preprocessor_for(X: pd.DataFrame, kind: Literal["linear", "tree"]) -> ColumnTransformer:
    """same thing but columns taken from X (used for the leaky demo)"""
    numeric = [c for c in X.columns if pd.api.types.is_float_dtype(X[c])]
    return build_preprocessor(kind, numeric, [c for c in X.columns if c not in numeric])
