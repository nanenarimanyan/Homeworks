"""Homework 3: parametric survival analysis and customer lifetime value."""
from pathlib import Path
import os
import json
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2
from lifelines import WeibullAFTFitter, LogNormalAFTFitter, LogLogisticAFTFitter, KaplanMeierFitter
from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
MODELS = {"Weibull": WeibullAFTFitter, "Log-normal": LogNormalAFTFitter,
          "Log-logistic": LogLogisticAFTFitter}
ALPHA = 0.05
SEED = 42
MONTHLY_MARGIN = 20.0  # illustrative currency units (CU); not observed
ANNUAL_DISCOUNT = 0.10
RISK_THRESHOLD = 0.25
PREVENTED_FRACTION = 0.10  # illustrative fraction of predicted churn events prevented

def prepare(raw):
    """Encode categories with explicit reference levels; do not use ID as predictor."""
    if raw.isna().any().any() or raw.ID.duplicated().any() or (raw.tenure <= 0).any():
        raise ValueError("Unexpected missing values, duplicate IDs, or nonpositive tenure.")
    if set(raw.churn) != {"Yes", "No"}:
        raise ValueError("Unrecognized churn status.")
    d = pd.DataFrame({"tenure": raw.tenure.astype(float),
                      "event": raw.churn.eq("Yes").astype(int),
                      "age": raw.age.astype(float),
                      "address": raw.address.astype(float),
                      "income_10k": raw.income.astype(float) / 10})
    groups = {"age": ["age"], "address": ["address"], "income": ["income_10k"]}
    categories = {
        "region": [("Zone 1", "zone1"), ("Zone 2", "zone2"), ("Zone 3", "zone3")],
        "marital": [("Unmarried", "unmarried"), ("Married", "married")],
        "ed": [("Did not complete high school", "below_hs"), ("High school degree", "high_school"),
               ("Some college", "some_college"), ("College degree", "college_degree"),
               ("Post-undergraduate degree", "postgraduate")],
        "retire": [("No", "no"), ("Yes", "yes")],
        "gender": [("Female", "female"), ("Male", "male")],
        "voice": [("No", "no"), ("Yes", "yes")],
        "internet": [("No", "no"), ("Yes", "yes")],
        "forward": [("No", "no"), ("Yes", "yes")],
        "custcat": [("Basic service", "basic"), ("E-service", "e_service"),
                    ("Plus service", "plus"), ("Total service", "total")],
    }
    for group, levels in categories.items():
        assert set(raw[group]) == {level for level, _ in levels}
        groups[group] = []
        for level, slug in levels[1:]:
            column = f"{group}_{slug}"
            d[column] = raw[group].eq(level).astype(int)
            groups[group].append(column)
    return d, groups

def predictors(groups, active):
    return [column for g in active for column in groups[g]]

def fit(name, d, columns):
    return MODELS[name]().fit(d[["tenure", "event"] + columns],
                              duration_col="tenure", event_col="event")

def compare(raw, d, groups):
    columns = predictors(groups, groups)
    # Stratify fold assignment manually; fixed seed and equal-size event strata.
    rng = np.random.default_rng(SEED)
    folds = np.zeros(len(d), dtype=int)
    for e in [0, 1]:
        indices = np.flatnonzero(d.event.to_numpy() == e)
        folds[rng.permutation(indices)] = np.arange(len(indices)) % 5
    rows, fitted = [], {}
    for name in MODELS:
        model = fit(name, d, columns)
        fitted[name] = model
        c_scores, ll_scores = [], []
        for fold in range(5):
            train = d.loc[folds != fold]
            test = d.loc[folds == fold, ["tenure", "event"] + columns]
            m = fit(name, train, columns)
            c_scores.append(concordance_index(test.tenure, m.predict_median(test), test.event))
            ll_scores.append(m.score(test, scoring_method="log_likelihood"))
        rows.append({"model": name, "parameters": len(model.params_), "log_likelihood": model.log_likelihood_,
                     "AIC": model.AIC_, "BIC": -2 * model.log_likelihood_ + len(model.params_) * np.log(len(d)),
                     "C_index_train": model.concordance_index_,
                     "CV_C_index_mean": np.mean(c_scores), "CV_log_likelihood_per_customer": np.mean(ll_scores)})
    table = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
    table.to_csv(OUT / "model_comparison.csv", index=False)
    # Population-standardized curves: average the conditional curves over observed covariates.
    times = np.linspace(0.01, 100, 400)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    KaplanMeierFitter().fit(raw.tenure, event_observed=d.event).plot_survival_function(ax=ax, ci_show=False,
                    color="black", label="Kaplan–Meier (observed)", linewidth=2)
    for name, model in fitted.items():
        s = model.predict_survival_function(d[columns], times=times).mean(axis=1)
        ax.plot(times, s, lw=2, label=name)
    ax.axvline(raw.tenure.max(), color="gray", ls=":", label="Maximum observed tenure")
    ax.set(xlabel="Tenure (months)", ylabel="Survival probability", ylim=(0, 1.02),
           xlim=(0, 100), title="Population-average fitted AFT survival curves")
    ax.legend(frameon=False); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(OUT / "all_survival_curves.png", dpi=180); plt.close(fig)
    return table, fitted

def backward(name, d, groups, model):
    """Backward likelihood-ratio tests, removing the whole feature, not single factor levels."""
    active = list(groups)
    audit = []
    step = 0
    while active:
        step += 1
        tests = []
        for group in active:
            reduced_groups = [g for g in active if g != group]
            reduced = fit(name, d, predictors(groups, reduced_groups))
            df = len(model.params_) - len(reduced.params_)
            lr = max(0.0, 2 * (model.log_likelihood_ - reduced.log_likelihood_))
            tests.append((float(chi2.sf(lr, df)), group, reduced, lr, df))
        p_max, worst, next_model, _, _ = max(tests, key=lambda x: x[0])
        drop = p_max > ALPHA
        for p, group, _, lr, df in tests:
            audit.append({"step": step, "feature": group, "LR_statistic": lr, "df": df,
                          "p_value": p, "removed": drop and group == worst})
        if not drop:
            break
        active.remove(worst)
        model = next_model
    pd.DataFrame(audit).to_csv(OUT / "feature_selection.csv", index=False)
    return model, active

def coefficient_table(model):
    primary = model._primary_parameter_name
    summary = model.summary.loc[primary].copy()
    summary["time_ratio"] = np.exp(summary["coef"])
    summary["time_ratio_CI_lower"] = np.exp(summary["coef lower 95%"])
    summary["time_ratio_CI_upper"] = np.exp(summary["coef upper 95%"])
    cols = ["coef", "se(coef)", "p", "time_ratio", "time_ratio_CI_lower", "time_ratio_CI_upper"]
    summary[cols].to_csv(OUT / "final_coefficients.csv")
    model.summary.to_csv(OUT / "final_model_summary.csv")
    return summary[cols]

def conditional_matrix(model, x, tenure, months):
    """S(t+m|x)/S(t|x), evaluated efficiently for integer tenures."""
    months = np.asarray(months, dtype=int)
    max_time = int(np.max(tenure)) + int(months.max())
    # Avoid evaluating at t=0 for log-time distributions; S(0)=1.
    sf = model.predict_survival_function(x, times=np.arange(1, max_time + 1)).to_numpy()
    sf = np.vstack([np.ones(len(x)), sf])
    idx = np.arange(len(x))
    base = sf[tenure, idx]
    assert np.all(base > 0)
    result = sf[tenure[None, :] + months[:, None], idx[None, :]] / base
    assert np.all(result >= -1e-9) and np.all(result <= 1 + 1e-9)
    return np.clip(result, 0, 1)

def calculate_clv(raw, d, model, columns):
    x = d[columns]
    t = raw.tenure.to_numpy(dtype=int)
    months = np.arange(1, 1201)  # 100 years: discounted tail negligible at 10% annually.
    discount = (1 + ANNUAL_DISCOUNT) ** (-months / 12)
    from_signup = conditional_matrix(model, x, np.zeros(len(x), dtype=int), months)
    from_now = conditional_matrix(model, x, t, months)
    active = d.event.eq(0).to_numpy()
    result = raw.copy()
    result["signup_CLV_margin_months"] = discount @ from_signup
    result["signup_CLV_CU"] = MONTHLY_MARGIN * result.signup_CLV_margin_months
    result["remaining_CLV_margin_months"] = np.where(active, discount @ from_now, 0)
    result["remaining_CLV_CU"] = MONTHLY_MARGIN * result.remaining_CLV_margin_months
    result["survival_next_12_months"] = np.where(active, from_now[11], np.nan)
    result["churn_risk_next_12_months"] = 1 - result.survival_next_12_months
    result["at_risk_25pct"] = active & (result.churn_risk_next_12_months >= RISK_THRESHOLD)
    # Planning scenario: a successful intervention delays a predicted churn event by
    # 12 months. Value only that extra year's discounted margin, using month 12
    # as the start date for a conservative timing assumption.
    incremental_value = MONTHLY_MARGIN * np.sum((1 + ANNUAL_DISCOUNT) ** (-np.arange(13, 25) / 12))
    target = result.at_risk_25pct
    result["retention_budget_CU"] = np.where(target, result.churn_risk_next_12_months * PREVENTED_FRACTION *
                                             incremental_value, 0)
    result.to_csv(OUT / "customer_clv.csv", index=False)
    live = result.loc[active].copy()
    rows = []
    for feature in ["custcat", "internet", "marital", "ed", "region", "voice", "forward", "retire", "gender"]:
        for level, group in live.groupby(feature):
            rows.append({"segment_feature": feature, "segment": level, "active_customers": len(group),
                         "mean_remaining_CLV_CU": group.remaining_CLV_CU.mean(),
                         "total_remaining_CLV_CU": group.remaining_CLV_CU.sum(),
                         "mean_12m_churn_risk": group.churn_risk_next_12_months.mean(),
                         "expected_12m_churns": group.churn_risk_next_12_months.sum(),
                         "at_risk_customers": group.at_risk_25pct.sum()})
    segments = pd.DataFrame(rows)
    segments.to_csv(OUT / "segment_clv.csv", index=False)
    service = segments[segments.segment_feature.eq("custcat")].sort_values("mean_remaining_CLV_CU")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.barh(service.segment, service.mean_remaining_CLV_CU, color="#287D8E")
    ax.bar_label(bars, fmt="%.0f", padding=5)
    ax.set(xlabel="Mean remaining CLV (illustrative CU)", title="Active subscribers: CLV by service category")
    ax.set_xlim(0, service.mean_remaining_CLV_CU.max() * 1.2)
    ax.grid(axis="x", alpha=.2); ax.set_axisbelow(True); fig.tight_layout()
    fig.savefig(OUT / "segment_clv.png", dpi=180); plt.close(fig)
    budget_rows = []
    for threshold in [0.20, 0.25, 0.30, 0.40]:
        subset = live.loc[live.churn_risk_next_12_months >= threshold]
        for efficacy in [0.05, 0.10, 0.20]:
            exp_churn = subset.churn_risk_next_12_months.sum()
            budget_rows.append({"risk_threshold": threshold, "prevention_fraction": efficacy,
                                "targeted_customers": len(subset), "expected_target_churns": exp_churn,
                                "expected_prevented_churns": efficacy * exp_churn,
                                "incremental_value_per_prevented_churn_CU": incremental_value,
                                "break_even_budget_CU": efficacy * exp_churn * incremental_value})
    budget = pd.DataFrame(budget_rows)
    budget.to_csv(OUT / "retention_budget_sensitivity.csv", index=False)
    stats = {"active": int(active.sum()), "churned": int((~active).sum()),
             "mean_active_CLV": live.remaining_CLV_CU.mean(), "total_active_CLV": live.remaining_CLV_CU.sum(),
             "expected_active_churns_12m": live.churn_risk_next_12_months.sum(),
             "at_risk": int(target.sum()), "target_expected_churns": live.loc[live.at_risk_25pct, "churn_risk_next_12_months"].sum(),
             "target_total_CLV": live.loc[live.at_risk_25pct, "remaining_CLV_CU"].sum(),
             "budget": result.retention_budget_CU.sum(), "incremental_value": incremental_value}
    pd.Series(stats, name="value").to_csv(OUT / "portfolio_summary.csv")
    return result, segments, budget, stats

def main():
    raw = pd.read_csv(ROOT / "telco.csv")
    d, groups = prepare(raw)
    comparison, fitted = compare(raw, d, groups)
    # Lowest full-model AIC; consider held-out scores and extrapolation in report.
    chosen = comparison.iloc[0].model
    final, active_groups = backward(chosen, d, groups, fitted[chosen])
    columns = predictors(groups, active_groups)
    coefficients = coefficient_table(final)
    # Portable model parameters (no unsafe serialized Python objects).
    artifact = {"distribution": chosen, "predictor_columns": columns,
                "retained_features": active_groups,
                "parameters": {str(parameter): {str(k): float(v) for k, v in values.droplevel(0).items()}
                               for parameter, values in final.params_.groupby(level=0)}}
    (OUT / "final_model.json").write_text(json.dumps(artifact, indent=2) + "\n")
    result, segments, budget, stats = calculate_clv(raw, d, final, columns)
    pd.Series({"distribution": chosen, "retained_features": ", ".join(active_groups),
               "log_likelihood": final.log_likelihood_, "AIC": final.AIC_,
               "BIC": -2 * final.log_likelihood_ + len(final.params_) * np.log(len(d)),
               "C_index": final.concordance_index_}).to_csv(OUT / "final_model.csv", header=["value"])
    print(comparison.to_string(index=False))
    print("\nSelected:", chosen, active_groups, "\n", coefficients.to_string())
    print("\nPortfolio:", stats)
    print("\nOutputs written to", OUT)

if __name__ == "__main__":
    main()
