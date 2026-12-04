# Predicting FEMA Assistance Eligibility after Hurricane Helene

Coursework 1 for 6COSC017C Machine Learning and Data Analytics. Student ID: 00021974.

After Hurricane Helene (North Carolina, disaster DR-4827) FEMA received more than 280 thousand
applications for aid. In this project I try to predict if FEMA's Individuals and Households
Program (IHP) will find an application eligible, using only the information that is known at the
moment of submission. The idea is that such a score can help to review likely-eligible households
first. The model does not reject anyone, it only orders the queue.

Live app: https://fema-ihp-21974.streamlit.app/

## Main results (test set)

| Model | ROC-AUC | TPR (recall) | TNR | Precision | Cost per 1,000 |
|---|---|---|---|---|---|
| Dummy (always "eligible") | 0.500 | 1.000 | 0.000 | 0.572 | 428 |
| Logistic regression | 0.809 | 0.964 | 0.333 | 0.659 | 347 |
| Random forest | 0.870 | 0.959 | 0.539 | 0.735 | 268 |
| Histogram gradient boosting (final) | 0.873 | 0.967 | 0.518 | 0.728 | 263 |

Every model uses its own threshold. Missing an eligible household (FN) is assumed to be k = 3
times worse than fast-tracking an ineligible one (FP), so the threshold is chosen by the cost
3·FN + FP, not by accuracy. For the final model it is 0.27. The model and the threshold were
chosen on the validation set, and the test set was used only once for reporting.
All numbers are saved by the notebook in [`results/metrics.json`](results/metrics.json), and the
app reads them from there.

Other checks in the project:
- Leakage audit. 62 columns are filled in only after the FEMA review. A model with them gets
  ROC-AUC 1.000 just by reading the award amount, so all of them are removed.
- Stability over time. When the model is trained on early applications and tested on the latest
  20%, AUC drops to 0.773 (0.873 with the random split).
- Fairness. The TPR gaps by home ownership, age and income are at most 0.072. The biggest one is
  for applicants younger than 19, but this group has only about 200 applications in the test set.

## Data

| File | Source | Rows × columns |
|---|---|---|
| `data/raw/IndividualsAndHouseholdsProgramValidRegistrations.csv` | [OpenFEMA IHP Valid Registrations v2](https://www.fema.gov/openfema-data-page/individuals-and-households-program-valid-registrations-v2), disaster 4827 | 282,711 × 100 |
| `data/raw/disaster_declarations_4827.csv` | [OpenFEMA Disaster Declarations Summaries v2](https://www.fema.gov/openfema-data-page/disaster-declarations-summaries-v2), disaster 4827 | 40 × 29 |

The two files are joined by county (5-digit FIPS code). Applicants from the tribal area are
matched by the area name, because its county code is "000". The data was downloaded from the
OpenFEMA API on 25 November 2026. The raw files are about 124 MB, which is too big for GitHub, so
they are not in the repository; `scripts/download_data.py` downloads them.

## Project structure

```
app/                 Streamlit app (Home + 4 pages; common.py has the shared helpers)
data/raw/            raw OpenFEMA csv files (not in git, downloaded by the script)
data/processed/      app_sample.parquet: 50,000-row stratified sample for the app
models/              final_pipeline.joblib: preprocessing + final model + threshold
notebooks/           fema_ihp.ipynb: load → EDA → leakage audit → preparation → models →
                     evaluation → fairness → saving
results/             metrics.json and figures/ saved by the notebook
scripts/             download_data.py
src/fema/            code used by both the notebook and the app: data.py, features.py,
                     modelling.py, evaluation.py
tests/               pytest tests (data, features, modelling, evaluation, app)
Dockerfile           container for the app
pyproject.toml, uv.lock, requirements.txt   dependencies with locked versions
```

## Setup

You need Python 3.11. The easiest way is [uv](https://docs.astral.sh/uv/), which installs exactly
the versions from `uv.lock`:

```bash
pip install uv
uv sync
```

Without uv, make a virtual environment and install `requirements.txt` (same versions):

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## How to run

1. Download the data (about 124 MB, only needed for the notebook):

```bash
uv run python scripts/download_data.py
```

2. Run the notebook from top to bottom. It takes about 25 minutes, most of it is the random forest
tuning. At the end it saves the model, the app sample, `results/metrics.json` and the figures:

```bash
uv run jupyter lab notebooks/fema_ihp.ipynb
# or without opening it:
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/fema_ihp.ipynb
```

3. Start the app. It uses only the saved files from the repository, so the raw data is not needed:

```bash
uv run python -m streamlit run app/Home.py
```

Then open http://localhost:8501.

4. Run the tests:

```bash
uv run pytest
```

Docker:

```bash
docker build -t fema-ihp .
docker run -p 8501:8501 fema-ihp
```

## Reproducibility

- All random steps have fixed seeds: 42 for the splits, tuning and models, and 43 for the app
  sample (a different seed, so the sample does not repeat the split).
- The split is stratified 70 / 15 / 15 (train / validation / test). Nothing is tuned or chosen on
  the test set.
- Dependencies are locked in `uv.lock`. `requirements.txt` is exported from it with
  `uv export --no-hashes --no-dev --no-emit-project --format requirements-txt -o requirements.txt`.
- Tuning time depends on the computer, but the results are the same.

## Licence

The code is shared under the MIT licence, see [LICENSE](LICENSE).

The data is not under MIT. It is used under the
[OpenFEMA Terms and Conditions](https://www.fema.gov/about/openfema/terms-conditions). They allow
statistical research and reporting, but do not allow decisions about a specific person's
eligibility for aid. This project is statistical research: the model does not make or change any
decisions, and a real use for sorting applications would need permission from FEMA and a human
check of every decision.

> This product uses the Federal Emergency Management Agency's OpenFEMA API, but is not endorsed by FEMA. The Federal Government or FEMA cannot vouch for the data or analyses derived from these data after the data have been retrieved from the Agency's website(s).
