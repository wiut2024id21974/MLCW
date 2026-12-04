"""home page - what it predicts, main results, how to use"""
import streamlit as st

from common import MODEL_LABELS, load_metrics, load_sample, pct

st.set_page_config(page_title="FEMA IHP eligibility", layout="wide")
st.title("Who is eligible for FEMA housing aid after Hurricane Helene?")

# numbers come from metrics.json (saved by the notebook)
m = load_metrics()
sample = load_sample()
final = m["final"]
label = MODEL_LABELS[final["model"]]
test = m["test"][label]

st.markdown(
    "After a disaster, FEMA's **Individuals and Households Program (IHP)** reviews every registration and "
    "decides whether the household is eligible for help. This app shows a model that predicts that decision "
    "(`ihpEligible`) for **Hurricane Helene, North Carolina (DR-4827)** using only what is known when the "
    "household applies, so that likely-eligible applications could be triaged sooner."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Final model", label.replace("Histogram gradient boosting", "Gradient boosting"), help=label)
c2.metric("Test ROC-AUC", f"{test['AUC']:.3f}")
c3.metric("Eligible households found (TPR)", pct(test["TPR"]))
c4.metric("Decision threshold", f"{final['threshold']:.2f}", help=f"Cost-optimal for k = {m['k']:g}")

st.markdown(
    f"""
**How the threshold was chosen.** Missing an eligible household (a false negative) is treated as
**{m['k']:g}× as costly** as fast-tracking an ineligible one (a false positive). The threshold that minimises
that cost on the validation set is **{final['threshold']:.2f}**, close to the theoretical 1/(1+k) = {1 / (1 + m['k']):.2f}.

**Pages**
- **Data Explorer**: the {len(sample):,}-row sample this app ships with: distributions and eligibility rates.
- **Preprocessing**: the leakage audit and what happens when leaked columns are kept.
- **Train and Predict**: move the threshold and cost ratio, retrain a quick model, score one household.
- **Evaluation and Fairness**: test results of every model, the time-split check and error rates by group.

The app reads only saved artifacts (a stratified sample, the fitted pipeline and `results/metrics.json`);
the raw OpenFEMA files are not deployed.
"""
)
st.caption("Data: OpenFEMA IHP Valid Registrations v2 and Disaster Declarations Summaries v2 (disaster 4827), "
           "downloaded 25 November 2026. Statistical research only: the model does not decide anyone's "
           "eligibility. WIUT 6COSC017C coursework, student 00021974.")
st.caption("This product uses the Federal Emergency Management Agency's OpenFEMA API, but is not endorsed by FEMA. The Federal Government or FEMA cannot vouch for the data or analyses derived from these data after the data have been retrieved from the Agency's website(s).")
