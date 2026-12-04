"""leakage audit + preprocessing. toggle = what happens if the model sees leaked columns"""
import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from common import FIG_DIR, load_sample, split
from fema.features import (_LEAKAGE_GROUPS, CATEGORICAL_FEATURES, NUMERIC_FEATURES, feature_matrix,
                           preprocessor_for)
from fema.modelling import SEED

st.set_page_config(page_title="Preprocessing", layout="wide")
st.title("Leakage audit and preprocessing")

df = load_sample()

st.subheader("1. Leakage audit")
st.markdown(
    "Every column was classified before modelling. A column is **leakage** if it is only filled in "
    "*after* FEMA has reviewed the case, so it would not exist at application time and often encodes "
    "the answer itself (for example, any award amount above zero means the household was eligible)."
)
audit = pd.DataFrame([(reason, len(cols), ", ".join(cols)) for reason, cols in _LEAKAGE_GROUPS.items()],
                     columns=["why it is excluded", "columns", "names"])
st.dataframe(audit, hide_index=True, width="stretch")


@st.cache_data(show_spinner="Training a quick gradient-boosting model on the sample...")
def quick_auc(include_leakage: bool) -> tuple[float, int, pd.Series]:
    """quick HGB on the sample (train rows), with/without leakage -> AUC on val rows"""
    X, y = feature_matrix(df, include_leakage=include_leakage)
    tr, va = split(df, "train").index, split(df, "val").index
    model = Pipeline([("prep", preprocessor_for(X, "tree")),
                      ("clf", HistGradientBoostingClassifier(random_state=SEED))])
    model.fit(X.loc[tr], y.loc[tr])
    auc = roc_auc_score(y.loc[va], model.predict_proba(X.loc[va])[:, 1])
    return auc, X.shape[1], X.dtypes.astype(str)


# honest AUC always computed too, for the delta
leaky = st.toggle("Include the leaked columns", value=False)
auc, n_cols, _ = quick_auc(leaky)
honest_auc = quick_auc(False)[0]
c1, c2 = st.columns(2)
c1.metric("Validation ROC-AUC", f"{auc:.3f}",
          delta=None if not leaky else f"{auc - honest_auc:+.3f} vs honest")
c2.metric("Input columns", n_cols)
if leaky:
    st.error("Near-perfect score: the model reads FEMA's own decision back from the leaked columns. "
             "It would be useless for a household that has only just applied.")
else:
    st.success("Honest model: only information available when the household applies.")
st.caption("Default hyperparameters, trained on the sample's training rows and scored on its validation rows, "
           "so the numbers differ slightly from the tuned models in the notebook.")
if (FIG_DIR / "leaky_importance.png").exists():
    st.image(str(FIG_DIR / "leaky_importance.png"), caption="Notebook: shuffling one column (the award amount) breaks the leaky model; the honest one uses many")

st.subheader("2. Features the model uses")
st.markdown(
    f"- **{len(NUMERIC_FEATURES)} numeric**: the five occupant counts, plus engineered household size, "
    "number of dependants, days from landfall to application, an ordinal income level and the count of "
    "reported damage flags.\n"
    "- **county application volume**: how many *training* applications came from the same county, a proxy "
    "for how hard it was hit. The pipeline learns these counts when it is fitted, so validation and test "
    "applications never contribute.\n"
    f"- **{len(CATEGORICAL_FEATURES)} categorical**: county, age band, income band, owner/renter, "
    "residence type, insurance, how and where they applied, and the self-reported damage and needs flags."
)

st.subheader("3. Preprocessing pipeline (fitted on training data only)")
st.markdown(
    "| step | numeric columns | categorical columns |\n|---|---|---|\n"
    "| missing values | median of the training data | own level `not_reported` (a blank answer is informative) |\n"
    "| encoding | none | one-hot; levels unseen in training are ignored |\n"
    "| scaling | standardised for logistic regression only | none |\n"
    "| outliers | checked, kept (large households are real) | none |"
)
st.caption("Split: stratified 70 / 15 / 15 train / validation / test with seed 42. Nothing is tuned or chosen "
           "on the test set; it is used only to report results.")
