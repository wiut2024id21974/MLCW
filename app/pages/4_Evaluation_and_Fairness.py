"""test results, time split, fairness by group"""
import pandas as pd
import plotly.express as px
import streamlit as st

from common import CODES, FIG_DIR, MODEL_LABELS, load_metrics

st.set_page_config(page_title="Evaluation and Fairness", layout="wide")
st.title("Evaluation and Fairness")

m = load_metrics()
final_label = MODEL_LABELS[m["final"]["model"]]

st.subheader("1. Cross-validation (5-fold ROC-AUC on a 60,000-row sample of the training set)")
cv = pd.DataFrame({MODEL_LABELS[k]: {"mean AUC": v["auc_mean"], "std": v["auc_std"],
                                     "best parameters": str(v["best_params"])} for k, v in m["cv"].items()}).T
st.dataframe(cv, width="stretch")

st.subheader("2. Test set (each model at its own threshold, chosen on validation)")
test = pd.DataFrame(m["test"]).T
st.dataframe(test.style.format("{:.3f}").highlight_max(subset=["AUC", "PR-AUC"], color="#d7ecd9")
             .highlight_min(subset=["cost per 1,000"], color="#d7ecd9"), width="stretch")
best_auc, best_cost = test["AUC"].idxmax(), test["cost per 1,000"].idxmin()
# text built from metrics.json so it can't go out of sync with the table
facts = [f"the highest test AUC ({test.loc[final_label, 'AUC']:.3f})" if best_auc == final_label else
         f"a test AUC of {test.loc[final_label, 'AUC']:.3f} ({best_auc}: {test.loc[best_auc, 'AUC']:.3f})",
         f"the lowest test cost ({test.loc[final_label, 'cost per 1,000']:.0f} per 1,000)" if best_cost == final_label else
         f"a test cost of {test.loc[final_label, 'cost per 1,000']:.0f} per 1,000 ({best_cost}: "
         f"{test.loc[best_cost, 'cost per 1,000']:.0f})"]
st.markdown(f"**Final model: {final_label}**, threshold {m['final']['threshold']:.2f} (k = {m['k']:g}), chosen "
            f"on the validation set before this table was computed. On test it has {facts[0]} and {facts[1]}. "
            "The dummy baseline shows what 'fast-track everyone' would cost.")
c1, c2 = st.columns(2)
for col, name in zip((c1, c2), ("roc_pr_calibration_val", "confusion_matrix_test")):
    if (FIG_DIR / f"{name}.png").exists():
        col.image(str(FIG_DIR / f"{name}.png"), caption=name.replace("_", " "))

st.subheader("3. Sensitivity to the cost ratio k")
sens = pd.DataFrame(m["sensitivity"])
sens["model"] = sens["model"].map(MODEL_LABELS)
st.plotly_chart(px.line(sens, x="k", y="threshold", color="model", markers=True,
                        title="Cost-optimal threshold falls as missing an eligible household gets costlier"),
                width="stretch")

st.subheader("4. Does it hold up over time?")
ts = m["time_split"]
a, b, c = st.columns(3)
a.metric("AUC, random test split", f"{ts['random_split_test_auc']:.3f}")
b.metric("AUC, latest 20% of applications", f"{ts['auc']:.3f}",
         delta=f"{ts['auc'] - ts['random_split_test_auc']:+.3f}")
c.metric("Eligible share among late applicants", f"{ts['late_eligible_rate']:.1%}")
st.markdown("Late applications are harder: fewer are eligible and they look different from early ones, "
            "so the model should be monitored and retrained as a disaster response goes on.")

st.subheader("5. Fairness: equal opportunity")
st.markdown("Of the households that really were eligible, what share does the model find (true-positive "
            "rate) in each group? Gaps are computed over reported groups with at least 100 applications.")
attr = st.selectbox("Group by", list(m["fairness"]))
g = pd.DataFrame(m["fairness"][attr]).T
g.index = [CODES.get(attr, {}).get(i, i) for i in g.index]
st.dataframe(g.style.format({"n": "{:,.0f}", "selection_rate": "{:.1%}", "tpr": "{:.1%}", "fpr": "{:.1%}"}),
             width="stretch")
st.metric(f"TPR gap across {attr}", f"{m['fairness_tpr_gap'][attr]:.3f}")
if (FIG_DIR / "fairness_groups.png").exists():
    st.image(str(FIG_DIR / "fairness_groups.png"))

st.subheader("6. Model without age and income")
# final model vs same model without age & income
blind = pd.DataFrame(m["blind_comparison"]).T
st.dataframe(blind.style.format("{:.3f}"), width="stretch")
w, wo = blind.iloc[0], blind.iloc[1]
st.markdown(f"Without age and income, AUC moves from {w['AUC']:.3f} to {wo['AUC']:.3f} and the TPR gaps change: "
            + "; ".join(f"{c.replace('TPR gap ', '')} {w[c]:.4f} → {wo[c]:.4f}" for c in blind.columns if c.startswith("TPR gap"))
            + ". Removing a column does not remove the information: other features (tenure, insurance, county) "
            "partly stand in for it. This is a check of the trade-off, not a model choice; the app uses the "
            "model chosen on validation.")
