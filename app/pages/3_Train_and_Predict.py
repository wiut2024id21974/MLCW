"""threshold/cost sliders, quick retrain, score one household"""
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import (CATEGORICAL_FEATURES, MODEL_LABELS, OCCUPANT_COLUMNS, TARGET, build_row, load_model,
                    load_sample, pct, split)
from fema.evaluation import cost_optimal_threshold, metrics_at
from fema.features import INCOME_ORDER, build_preprocessor, feature_matrix
from fema.modelling import SEED

st.set_page_config(page_title="Train and Predict", layout="wide")
st.title("Train and Predict")

df = load_sample()
art = load_model()
val, test = split(df, "val"), split(df, "test")

# ---------------------------------------------------------------- threshold and cost
st.subheader(f"1. Decision threshold of the final model ({MODEL_LABELS[art['model_name']]})")
st.markdown("A missed eligible household (false negative) costs **k** times a wrongly fast-tracked one "
            "(false positive). Pick k to see the threshold that minimises cost on the validation rows, "
            "or set the threshold yourself and see what it does on the test rows.")
c1, c2 = st.columns(2)
k = c1.slider("Cost ratio k (FN cost / FP cost)", 1.0, 10.0, float(art["k"]), 0.5)
# pick threshold on val rows, show results on test rows
best_t, _ = cost_optimal_threshold(val[TARGET], val["p_eligible"], k=k)
c1.caption(f"Cost-optimal threshold for k = {k:g} on the sample's validation rows: **{best_t:.2f}** "
           f"(theory 1/(1+k) = {1 / (1 + k):.2f}; the deployed model uses {art['threshold']:.2f}, chosen on the "
           f"full validation set at k = {art['k']:g})")
t = c2.slider("Threshold", 0.01, 0.99, float(best_t), 0.01)

m = metrics_at(test[TARGET], test["p_eligible"], t)
cost = 1000 * (k * m["fn"] + m["fp"]) / len(test)
cols = st.columns(5)
cols[0].metric("Eligible found (TPR)", pct(m["tpr"]))
cols[1].metric("Ineligible screened out (TNR)", pct(m["tnr"]))
cols[2].metric("Precision", pct(m["precision"]))
cols[3].metric("ROC-AUC", f"{m['roc_auc']:.3f}")
cols[4].metric("Cost per 1,000 applications", f"{cost:.0f}")
cm = pd.DataFrame([[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                  index=["actually not eligible", "actually eligible"],
                  columns=["predicted not eligible", "predicted eligible"])
st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", aspect="auto"),
                width="stretch")
st.caption(f"Test rows of the shipped sample (n = {len(test):,}).")

# ---------------------------------------------------------------- quick retrain
st.subheader("2. Train a quick model yourself")
st.markdown("Fits on the sample's training rows (about 35,000) and scores on its validation rows. "
            "The final model was tuned on the full training set in the notebook.")
with st.form("train"):
    algo = st.radio("Model", ["Logistic regression", "Histogram gradient boosting"], horizontal=True)
    a, b = st.columns(2)
    C = a.select_slider("Logistic regression: C (inverse regularisation)",
                        options=[0.001, 0.01, 0.1, 1.0, 3.47, 10.0, 100.0], value=3.47)
    lr = b.slider("Gradient boosting: learning rate", 0.02, 0.2, 0.1, 0.01)
    leaves = b.slider("Gradient boosting: max leaf nodes", 15, 63, 31)
    submitted = st.form_submit_button("Train")
if submitted:
    # same preprocessing as notebook, just no tuning
    X, y = feature_matrix(df)
    tr, va = split(df, "train").index, val.index
    if algo == "Logistic regression":
        model = Pipeline([("prep", build_preprocessor("linear")), ("clf", LogisticRegression(C=C, max_iter=2000))])
    else:
        model = Pipeline([("prep", build_preprocessor("tree")),
                          ("clf", HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves,
                                                                 random_state=SEED))])
    with st.spinner("Training..."):
        model.fit(X.loc[tr], y.loc[tr])
    p = model.predict_proba(X.loc[va])[:, 1]
    qt, qcost = cost_optimal_threshold(y.loc[va], p, k=k)
    qm = metrics_at(y.loc[va], p, qt)
    r = st.columns(4)
    r[0].metric("Validation ROC-AUC", f"{qm['roc_auc']:.3f}")
    r[1].metric(f"Cost-optimal threshold (k = {k:g})", f"{qt:.2f}")
    r[2].metric("TPR", pct(qm["tpr"]))
    r[3].metric("Cost per 1,000", f"{qcost:.0f}")

# ---------------------------------------------------------------- one household
st.subheader("3. Score one household")
st.markdown("Answer as on the FEMA registration form. Leave an answer as *not reported* if it was blank.")
NOT_REPORTED = "not reported"
LABELS = {"applicantAge": "Age band", "ownRent": "Owner (O) or renter (R)", "residenceType": "Residence type",
          "primaryResidence": "Primary residence (1 = yes)", "homeOwnersInsurance": "Home insurance (1 = yes)",
          "floodInsurance": "Flood insurance (1 = yes)", "registrationMethod": "Registration method",
          "currentLocation": "Current location", "selfAssessmentInformation": "Self-assessment given (1 = yes)",
          "utilitiesOut": "Utilities out", "homeDamage": "Home damage", "autoDamage": "Car damage",
          "reportedDamage": "Damage reported", "emergencyNeeds": "Emergency needs", "foodNeed": "Food need",
          "shelterNeed": "Shelter need", "accessFunctionalNeeds": "Access / functional needs"}

answers: dict = {}
left, mid, right = st.columns(3)
counties = sorted(df["county"].dropna().unique())
answers["county"] = left.selectbox("County", counties, index=counties.index(df["county"].mode()[0]))
answers["grossIncome"] = left.selectbox("Gross income", INCOME_ORDER, index=3)
# keep days inside the data range (trees can't extrapolate)
lo, hi = int(df["days_to_apply"].min()), int(df["days_to_apply"].max())
answers["days_to_apply"] = left.number_input(f"Days from landfall to application ({lo}-{hi} in the data)", lo, hi, 7)
for col in OCCUPANT_COLUMNS:
    answers[col] = left.number_input(col.replace("occupants", "Occupants "), 0, 10,
                                     2 if col == "occupants19to64" else 0)
rest = [c for c in CATEGORICAL_FEATURES if c not in ("county", "grossIncome")]
for i, col in enumerate(rest):
    levels = sorted(df[col].dropna().unique().tolist())
    mode = df[col].mode()[0]
    box = mid if i < len(rest) / 2 else right
    choice = box.selectbox(LABELS.get(col, col), levels + [NOT_REPORTED], index=levels.index(mode), key=col)
    answers[col] = None if choice == NOT_REPORTED else choice

# every real application has >= 1 occupant
if sum(answers[c] for c in OCCUPANT_COLUMNS) == 0:
    st.info("Enter at least one occupant: every registration in the data has one.")
    st.stop()
row = build_row(answers)
prob = float(art["pipeline"].predict_proba(row)[0, 1])
threshold = float(art["threshold"])
a, b = st.columns(2)
a.metric("Predicted probability of eligibility", f"{prob * 100:.1f}%")
if prob >= threshold:
    b.success(f"Above the threshold {threshold:.2f}: **fast-track** for review.")
else:
    b.warning(f"Below the threshold {threshold:.2f}: **standard queue**.")
st.caption("A triage aid, not a decision: FEMA's caseworkers still decide eligibility.")
