# Homework 3 — Survival Analysis

Parametric accelerated failure time (AFT) modeling of telecom subscriber churn, customer lifetime value (CLV), and a one-year retention planning scenario, using the supplied `telco.csv` dataset.

## Run the project

Use Python 3.12 (the versions in requirements.txt were tested with Python 3.12).

```bash
python -m venv .venv
```

Activate the environment:

- macOS/Linux: `source .venv/bin/activate`
- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`

```bash
python -m pip install -r requirements.txt
python analysis.py
```

The script refits all models, performs stratified five-fold cross-validation, selects significant features, generates survival curves, and recalculates every CLV and budget output. Run from the extracted project folder. Alternatively, open `homework3.ipynb` in Jupyter or VS Code using the same Python environment and choose **Run All**.

## Project files

- [Final report](report.md): findings, methods, assumptions, decision and retention recommendation.
- [Notebook](homework3.ipynb): runnable analysis and output displays.
- [Python source](analysis.py): reusable complete analysis.
- `telco.csv`: provided dataset.
- `requirements.txt`: tested package versions.
- `outputs/`: model comparison, selection audit, model summary, portable final-model JSON, per-customer CLV, segments, portfolio statistics, budget sensitivity and figures.

## Modeling notes

Churn = Yes is an observed event; Churn = No is right-censored. Tenure is interpreted as months. The three AFT fitters listed in the assignment-linked [lifelines documentation](https://lifelines.readthedocs.io/en/latest/lifelines.fitters.html) are compared. Income and all monetary CLVs use different concepts: annual customer income is a covariate, not company revenue. No transaction revenue, net margin, retention cost or intervention effectiveness is supplied; the monetary results are explicitly illustrative scenarios, not measured company finances.
