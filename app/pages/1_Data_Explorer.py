"""explore the sample: distributions + eligibility by category"""
import plotly.express as px
import streamlit as st

from common import CATEGORICAL_FEATURES, FIG_DIR, NUMERIC_FEATURES, TARGET, load_sample, pct

st.set_page_config(page_title="Data Explorer", layout="wide")
st.title("Data Explorer")

df = load_sample()
counties = sorted(df["county"].dropna().unique())
# empty = all counties
chosen = st.multiselect("Counties (empty = all)", counties)
view = df[df["county"].isin(chosen)] if chosen else df

c1, c2, c3 = st.columns(3)
c1.metric("Applications in view", f"{len(view):,}")
c2.metric("Eligible share", pct(view[TARGET].mean()))
c3.metric("Counties", view["county"].nunique())

st.subheader("Numeric feature by outcome")
num = st.selectbox("Feature", NUMERIC_FEATURES, index=NUMERIC_FEATURES.index("days_to_apply"))
plot = view.assign(outcome=view[TARGET].map({1: "eligible", 0: "not eligible"}))
st.plotly_chart(px.histogram(plot, x=num, color="outcome", barmode="overlay", nbins=40, opacity=0.6),
                width="stretch")

st.subheader("Eligibility rate by category")
cat = st.selectbox("Category", CATEGORICAL_FEATURES, index=CATEGORICAL_FEATURES.index("ownRent"))
# hide tiny categories (<30), rates too noisy
rates = (view.assign(**{cat: view[cat].fillna("not reported")})
         .groupby(cat)[TARGET].agg(rate="mean", n="size").reset_index()
         .query("n >= 30").sort_values("rate"))
st.plotly_chart(px.bar(rates, x="rate", y=cat, orientation="h", hover_data=["n"],
                       labels={"rate": "share eligible"}), width="stretch")
st.caption("Categories with fewer than 30 applications in view are hidden.")

st.subheader("Figures from the notebook (full dataset)")
for name in ["target_balance", "missingness", "time_trend", "correlation_matrix"]:
    path = FIG_DIR / f"{name}.png"
    if path.exists():
        st.image(str(path), caption=name.replace("_", " "))
