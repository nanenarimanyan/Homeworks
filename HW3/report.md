# Homework 3 | Survival Analysis

## 1. Data and methodology

The supplied dataset has 1,000 unique subscribers, 274 observed churn events (27.4%) and 726 right-censored observations. Tenure ranges from 1 to 72 months and all 15 columns are complete. I treat `churn = Yes` as the event and `churn = No` as right-censoring, so the likelihood contribution of an observed churn is the density f(t), while a censored observation contributes the survival probability S(t). Subscriber ID is excluded from the predictors. The remaining 12 features are included initially. The continuous predictors are age, address (years at the same address) and income (per 10 thousand); categorical predictors use indicator variables. Reference levels are Zone 1, unmarried, did not complete high school, no retirement, female, no voice, no internet, no forwarding and Basic service, respectively. The tenure unit is assumed to be months, and the recorded covariates are assumed to be fixed during the modeled lifetime.

## 2. Parametric AFT models

The three distributions with dedicated AFT regression fitters in the [provided lifelines documentation](https://lifelines.readthedocs.io/en/latest/lifelines.fitters.html) are Weibull, log-normal and log-logistic. All are fitted to the same data and covariates with constant ancillary parameters, so they can be compared directly. For AFT models, the location/scale predictor is a function of the covariates, which multiply survival times by a time ratio.

| Model | Log likelihood | AIC | BIC | Training C-index | 5-fold CV C-index | 5-fold CV mean log likelihood/customer |
|---|---:|---:|---:|---:|---:|---:|
| **Log-normal** | −1457.012 | **2954.024** | **3052.179** | 0.7872 | **0.7762** | **−1.4760** |
| Log-logistic | −1458.104 | 2956.208 | 3054.363 | 0.7873 | 0.7758 | −1.4772 |
| Weibull | −1462.172 | 2964.343 | 3062.498 | 0.7838 | 0.7723 | −1.4820 |

Five-fold cross-validation uses a fixed seed (42) and stratification by event status. Lower AIC/BIC and higher C-index/mean log likelihood are preferable. The combined curve plot averages individual fitted survival probabilities over the observed covariate profiles and overlays the Kaplan–Meier estimate as a descriptive reference; the dotted line marks the maximum observed tenure. The empirical KM estimator is marginal, so this visual comparison is not a formal calibration test.

![Comparison of the three AFT survival curves and Kaplan–Meier estimate](outputs/all_survival_curves.png)

**Decision:** I would use the log-normal model. It has the lowest AIC and BIC, slightly better held-out predictive scores, a flexible nonmonotonic hazard shape that is plausible for telecom churn (risk may rise and then fall with tenure), and a finite lifetime mean, unlike some log-logistic models. The log-logistic result is very close, so the evidence for one exact distribution is not overwhelming. Predictions beyond the observed 72-month period are extrapolations and should be monitored against new churn cohorts, particularly because the fitted curves differ in their tails.

## 3. Significant features and final model

I apply backward feature selection using nested likelihood-ratio tests at the 5% level. Multi-level categorical features are tested jointly. At each step the least significant feature (highest p-value) is removed until every remaining feature is significant. In removal order: retire (p = 0.960), gender (0.651), region (0.570), forward (0.281), education (0.210), income (0.176). The [full selection audit](outputs/feature_selection.csv) records all comparisons.

| Retained feature | Final joint LR test p-value |
|---|---:|
| Age | 4.73 × 10⁻⁹ |
| Address | 9.99 × 10⁻⁷ |
| Marital status | 0.000102 |
| Voice | 0.00539 |
| Internet | 6.82 × 10⁻¹⁰ |
| Customer category | 8.28 × 10⁻¹⁰ |

The final log-normal model has log likelihood −1462.100, AIC 2944.201, BIC 2993.278 and in-sample C-index 0.7810. Its lower AIC and BIC than the full log-normal model support the simpler specification.

The fitted model is log(T) = μ(x) + σZ, where Z is standard normal, σ = exp(0.283032) = 1.32715, and μ(x) is the linear predictor:

```
μ(x) = 2.087571 + 0.036826 × age + 0.042823 × address
       + 0.447323 × married − 0.463499 × voice_yes
       − 0.840543 × internet_yes + 1.025825 × e_service
       + 0.822507 × plus_service + 1.013264 × total_service
```

The baseline customer is unmarried, without voice or internet, and on Basic service. The intercept corresponds to age and address equal to zero, so it is not a realistic individual subscriber. All indicators are coded 0/1. The time ratio exp(β) describes the multiplicative change in any conditional lifetime quantile (for example, median time to churn), holding other variables fixed, not a hazard ratio.

| Predictor | Coefficient | Time ratio | 95% CI for time ratio | p-value |
|---|---:|---:|---:|---:|
| Age, +1 year | 0.0368 | 1.038 | 1.025–1.051 | <0.001 |
| Address, +1 year | 0.0428 | 1.044 | 1.026–1.062 | <0.001 |
| Married vs unmarried | 0.4473 | 1.564 | 1.250–1.958 | <0.001 |
| Voice yes vs no | −0.4635 | 0.629 | 0.454–0.872 | 0.0054 |
| Internet yes vs no | −0.8405 | 0.431 | 0.329–0.566 | <0.001 |
| E-service vs Basic | 1.0258 | 2.789 | 2.003–3.885 | <0.001 |
| Plus vs Basic | 0.8225 | 2.276 | 1.633–3.173 | <0.001 |
| Total vs Basic | 1.0133 | 2.755 | 1.827–4.154 | <0.001 |

These p-values and confidence intervals are conventional post-selection summaries and should not be interpreted as adjusted for the model-selection process. The data are observational; the coefficients are associations, not demonstrated causal effects.

## 4. CLV and customer segments

For an active subscriber with current tenure t and covariates x, the conditional probability of remaining active another m months is S(t+m | x)/S(t | x). The 12-month churn risk is therefore:

```
p12 = 1 − S(t + 12 | x) / S(t | x)
```

I define forward-looking CLV as the expected present value of future net contribution (margin earned at the end of each month conditional on still being subscribed):

```
CLV(t, x) = sum from m=1 to 1200 of:
           margin × [S(t+m | x) / S(t | x)] / (1 + annual_discount)^(m/12)
```

The dataset does not include revenue, service prices, contribution margins, discount rates, retention costs or intervention results, and customer income is not company revenue. I therefore use a normalized CLV in discounted margin-months and an illustrative scenario with **20 currency units (CU) of net contribution per month** and **10% effective annual discount**. The sum is truncated at 1,200 months (100 years); even if survival were 1 thereafter, the omitted discounted contribution would be below 0.19 CU per customer. This is a numerical approximation, not a forecast of a 100-year customer relationship.

The [customer-level output](outputs/customer_clv.csv) has an illustrative signup CLV for every customer, regardless of event status, plus remaining CLV and risk for the current active portfolio. Already-churned customers have zero remaining CLV, and their future churn risk is not applicable. For the 726 active customers, mean remaining CLV is **1,499 CU** and total remaining CLV is **1,088,271 CU** under the assumed margin. Signup CLV is a model-based hypothetical estimate using the observed profile as if fixed at signup, not realized historical profit.

| Service category | Active customers | Mean remaining CLV (CU) | Total remaining CLV (CU) | Mean 12-month risk | At risk (≥25%) |
|---|---:|---:|---:|---:|---:|
| Plus service | 237 | **1,698** | **402,527** | 6.20% | 2 |
| E-service | 158 | 1,665 | 263,131 | 6.76% | 0 |
| Total service | 148 | 1,388 | 205,483 | 11.23% | 12 |
| Basic service | 183 | 1,187 | 217,130 | 15.85% | 33 |

![Mean CLV by service category](outputs/segment_clv.png)

Other segment comparisons are recorded in [segment_clv.csv](outputs/segment_clv.csv). Customers without internet have a mean remaining CLV of 1,606 CU and 7.83% next-year churn risk, versus 1,234 CU and 14.61% for those with internet. Married customers average 1,596 CU compared to 1,399 CU for unmarried customers. Retired customers have the highest mean CLV among the listed groups (2,063 CU, 44 active), but retirement was not significant after controlling for other variables, and its total value is relatively small (90,787 CU). These groups overlap; their totals must not be added across different segmentation dimensions.

## 5. Annual retention budget

Treating the 1,000 records as the population, there are 726 eligible active subscribers. The model predicts approximately 71.01 churn events in this group over the next year (the sum of individual probabilities). I classify a subscriber as at risk if their predicted 12-month churn probability is at least 25%. This identifies 47 people, whose expected churn count is 15.05 and combined baseline remaining CLV is 30,912 CU. The 25% threshold is an illustrative policy choice, not a statistically optimal cutoff; the sensitivity file evaluates alternatives.

For budget planning, assume an intervention prevents 10% of the expected churn events in the targeted group and delays each prevented churn by one year. For conservative within-year timing, count the incremental 12 months of margin from months 13–24, not from today:

```
Incremental value per prevented churn = sum(m=13..24) 20/(1.10)^(m/12)
                                     = 207.28 CU

Break-even annual campaign budget = 15.0472 × 0.10 × 207.2816
                                  = 311.90 CU
```

The whole campaign (including contact costs, discounts and operational costs) would need to cost less than approximately 312 CU to be profitable under these assumptions. I would provisionally cap a pilot at **250 CU** (approximately 5.32 CU per targeted customer), leaving a buffer, and re-estimate the effect using a randomized control group before increasing the budget. At 5% effectiveness the break-even budget drops to 156 CU; at 20% it rises to 624 CU. At the same 10% effectiveness a 20% risk threshold would target 77 people at a 452 CU break-even ceiling, while 30% would target 25 people at 190 CU. These are scenario amounts, not observed budgets. For a different actual monthly net margin M, multiply the monetary CLVs and budget by M/20 (holding other assumptions fixed).

## 6. Short report (findings and recommendation)

The log-normal AFT model is my preferred model because it achieves the lowest AIC (2954.02 before feature selection) and the strongest held-out log likelihood and C-index, although the log-logistic model is close. Feature-level likelihood-ratio tests retain age, address, marital status, voice, internet and customer category. The fitted time ratios show that one additional year of age or residence at the same address is associated with approximately 3.8% or 4.4% longer time to churn, respectively, and married subscribers have 56.4% longer modeled survival time than unmarried subscribers. Voice and internet users have, respectively, 37.1% and 56.9% shorter conditional survival time than non-users with the same other characteristics. E-service, Plus and Total customers have approximately 2.79, 2.28 and 2.75 times the modeled lifetime of corresponding Basic-service subscribers. I define valuable customers as those with high expected discounted future contribution, considering both the value per customer and the segment's total value. Under a common assumed margin, Plus service is the most valuable service category on both measures, followed by E-service. Retired customers have the highest average remaining CLV across the reported single-variable segments, but they are a small group and retirement itself does not independently predict churn.

For retention, only the 726 still-active subscribers are eligible; about 71 are expected to churn over the next 12 months. With a predicted-risk threshold of 25%, 47 customers qualify, representing 15.05 expected churn events and approximately 30,912 CU of combined remaining CLV. Under my illustrative assumptions (20 CU monthly net margin, 10% annual discount, 10% of predicted targeted churn events prevented and one extra year of service for each success), the break-even annual budget is about 312 CU; I would start with a pilot capped at 250 CU, conditional on these assumptions. I would prioritize high-risk customers with larger remaining CLV, investigate service reliability and billing complaints among internet and Basic-service users (33 of the 47 at-risk customers are on Basic), and test targeted support or relevant offers rather than giving blanket discounts. I would run a randomized holdout to measure incremental retention and actual net margin, collect billing and service-quality data, and recalibrate the model on new cohorts. Demographic variables should help diagnose patterns, not justify unfair treatment. The observed associations do not establish causality, and both long-horizon CLV and the budget depend on estimated survival and unobserved economic assumptions.
