# Credit risk stress testing of a consumer loan portfolio

This project measures how the credit losses and the capital of a consumer loan portfolio change when unemployment rises. It uses Lending Club unsecured personal loans issued from 2007 to 2018, observed in a snapshot from March 2019.

The project builds the main parts of a bank stress test in Python:

- a loss given default (LGD) model,
- a monthly default and prepayment model (PD),
- a macroeconomic model that turns an unemployment shock into paths for output, inflation and interest rates,
- a stress engine that projects dollar losses, the tail of the loss distribution and Basel II regulatory capital,
- a model management review with validation, backtesting, monitoring and a model risk register.

## Main results

The stress test starts from the 46,087 active loans in the sample in March 2019. With weights, they represent a balance of \$9,465 million. The test compares three hypothetical paths for US unemployment over 12 quarters: **+0** (unemployment stays at 3.9%), **+2** and **+5** percentage points. In each shocked path, unemployment rises for four quarters, stays at its peak for two quarters and returns to the starting level by quarter 12.

| | +0 | +2 | +5 |
|---|---|---|---|
| Expected 36-month loss (\$ millions) | 1,045 | 927 | 993 |
| Loss rate (% of balance) | 11.0 | 9.8 | 10.5 |
| Lowest capital ratio over 3 years | 10.4% | 11.5% | 10.9% |
| 99.9% loss, Gaussian copula (\$ millions) | 2,265 | 2,092 | 2,195 |

The main findings are:

- **The portfolio loses about 11% of its balance in three years even without a shock.** This is the normal loss level of unsecured consumer loans with this risk mix.
- **The macroeconomic scenarios are realistic.** In +5, real GDP falls 4.9% (about \$1 trillion) below the no-shock path and shrinks by 3% over a year, inflation falls to about −1% and the policy rate stays at its floor for seven quarters. The macroeconomic model forecast the 2008–2009 crisis well out of sample.
- **The credit model turns the recession into lower losses.** The +2 scenario lowers losses by \$118 million and the +5 scenario by \$52 million, and capital is higher under stress than without it.
- **This is a model limitation, not evidence of resilience.** The loan data cover 2010 to 2018. In that period defaults rose while unemployment fell and, in the later years, inflation rose. The PD model learned these trends. It links lower inflation and higher unemployment to *fewer* defaults, so a recession with falling inflation looks safer to it.
- **Model choices matter much more than the scenario.** The choice of copula and correlation changes the 99.9% loss by \$1.1 to \$1.5 billion. The +5 scenario changes it by −\$70 million.
- **The capital buffer is thin against model error.** No unemployment shock up to +20 pp brings capital below 8%. A 33% increase in default probabilities, or a 47% increase in asset correlation, does.
- **The models perform well on what they were built for.** The PD model has a default AUC of 0.76 to 0.79 in every year, and the LGD model has a dollar bias of +1.8% over the out-of-time years 2013 to 2017. All 13 reproducibility checks in Part 4 pass.

The main recommendation is to use the scenario results only with a management overlay on PD, to report the copula and correlation range with every result, and to redevelop the PD model when loan data that covers a recession is available.

## The notebooks

Run the notebooks in order. Each one opens with what it does, how it connects to the other parts and the method. Each step shows the problem, the method, the code and the results. Each notebook ends with conclusions, key takeaways and limitations.

### [Part 0. Data foundation](Part_0_Data_Foundation.ipynb)

Part 0 prepares the data for every later part.

- It draws a reproducible sample of 153,645 loans from the 2.26 million in the file, with weights by issue year. The weights restore the portfolio within 0.2%.
- **Default** is defined as the last payment month plus four months, or the issue month plus four months if the loan was never paid. This is close to the Basel definition of 90 days past due. The rule identifies 20,210 defaults.
- It measures the exposure at default (EAD) and recoveries. The scheduled balance is a good estimate of EAD (median ratio to the observed balance 1.00). Recoveries average 8.8% of EAD.
- It sorts the 112 candidate columns by when the information was known, and flags 38 for review. For example, 14 credit bureau fields exist only from 2016, and three fields are calendar dates.
- It downloads the macroeconomic history from FRED: national and state unemployment, inflation, interest rates, GDP and the charge-off rate on consumer loans.

**Outputs:** `loans_clean.parquet`, `feature_catalog.csv`, `data_config.json`, `macro_us_monthly.csv`, `macro_us_quarterly.csv`, `macro_state_monthly.csv` and data quality tables.

### [Part 1. Loss given default](Part_1_LGD.ipynb)

Part 1 builds the LGD model.

- It measures realized LGD on 138,102 charged-off loans whose recovery period is complete (a 20-month workout). The average LGD is 91.2%, and 21.6% of defaults recover nothing.
- LGD hardly changes with grade, but it changes over time and across states. The full-loss share rose from about 5% in 2012 to 28% in 2017. State differences are tested (Kruskal–Wallis test and a regression with grade and year) and reported as questions for future study.
- All definitions and hard-coded assumptions are listed in tables before Step 1.
- The calendar month of issue has a statistically significant effect on LGD (Kruskal–Wallis and chi-square tests), but mean LGD only ranges from 91.0% to 91.5% across months.
- Two two-stage models are compared (first full loss or not, then the partial loss). The baseline is a WoE logit: binned inputs selected by information value and correlation, a penalized logistic regression in stage 1 and a ridge GLM (statsmodels) in stage 2. The challenger is a LightGBM + CatBoost ensemble with seasonal terms.
- Both models are fitted in rolling windows with test years 2013 to 2017. Each window uses 48 months of defaults whose 20-month workout had finished before the test year, so no model sees recoveries that were not yet known. A check without this gap gives higher AUC and lower PSI, which shows how much look-ahead flatters the results.
- The challenger had to beat the baseline in a monthly Diebold–Mariano test at 5%. It did not (squared errors p = 0.064; on absolute errors the WoE logit is significantly better), so the **two-step WoE logit** is the final model. It is fitted on the latest 48 months of completed workouts, with state-clustered standard errors for inference.
- The model is accurate for the portfolio (dollar bias +0.2% to +5.1% by year) but ranks single defaults weakly (stage 1 AUC 0.52 to 0.60). Seasonal terms did not enter the final model.
- LGD does not depend on the economy in this project. The model uses only information known at loan issue, and Part 3 uses it in all scenarios.

**Outputs:** `lgd_models/lgd_model.joblib`, `lgd_model_contract.json` and the audit tables `lgd_model_metrics.csv`, `lgd_model_tests.csv`, `lgd_rolling_performance.csv` and others.

### [Part 2. Probability of default and prepayment](Part_2_PD.ipynb)

Part 2 builds a monthly competing-risk model. Each month, an active loan either stays, defaults or prepays.

- The panel has 3.40 million loan-months. Prepayment is about three times as frequent as default, so it must be modeled to follow the portfolio balance.
- The economic inputs are state unemployment (lagged six months), inflation, the gap between the loan rate and the 3-year Treasury yield, and the real loan rate.
- Three models are compared: a grade-by-age table, a multinomial logit (statsmodels) and a LightGBM multiclass model. A 36-month training window was chosen first, then the LightGBM columns.
- **LightGBM** is the final model. It wins on the 2016 validation year, on the 2017–2018 test period and in every yearly refit from 2014 to 2018, with significant Diebold–Mariano tests. Its default AUC is 0.762 on the test period.
- The model level is calibrated to the last 12 months with intercept shifts.
- The effects of the economic inputs are measured as the change in probability after a +1 pp shock, with Krinsky–Robb confidence intervals. Standard errors are clustered by state and month. Only the logit's inflation effect is significant, and its sign is wrong. LightGBM has almost no response to unemployment.

**Outputs:** `pd_models/pd_model.joblib`, `pd_model_contract.json` and the audit tables `pd_model_metrics.csv`, `pd_model_tests.csv`, `pd_rolling_performance.csv`, `pd_macro_effects.csv` and others.

### [Part 3. Stress testing](Part_3_Stress_Testing.ipynb)

Part 3 links the unemployment scenarios to losses and capital.

- **Macroeconomic model.** A chain of four tested equations on quarterly data from 1985Q1 to 2019Q1, built and checked first in a separate notebook:
  1. Okun's law turns the unemployment gap into the output gap (OLS with Newey–West standard errors; the two gaps are cointegrated).
  2. A VAR in first differences links changes in inflation to changes in the unemployment rate (the Phillips curve). There is no long-run relation in levels.
  3. The Taylor (1993) rule sets the policy rate. It starts from the actual 2019Q1 rate and has a floor of 0.125%.
  4. A cointegrated term structure links the 3-year Treasury to the policy rate.

  The notebook tests stationarity (ADF and KPSS), cointegration (Johansen and Engle–Granger) and Granger causality, and checks the sign of every link. The chain is backtested out of sample from 2007Q4, 2010Q4, 2013Q4 and 2016Q1, with every equation re-estimated up to each starting point.
- **Scenarios.** The unemployment path is fixed for 12 quarters, and the chain forecasts the other variables. State unemployment paths come from state sensitivities to national unemployment.
- **Losses.** A monthly roll-forward over 36 months applies the Part 2 default and prepayment probabilities, the scheduled balance as EAD and the Part 1 LGD. A channel breakdown separates the effect of state unemployment from the effect of inflation and rates.
- **Loss distribution.** Gaussian, Clayton and Gumbel copulas, with the Basel retail correlation and a stressed correlation of 0.16.
- **Capital.** Basel II retail IRB risk-weighted assets. Starting capital is 10.5% of the year-1 RWA under +0, and the post-stress capital ratio is checked against the 8% minimum.
- **Reverse stress testing.** The unemployment shock, PD multiplier and correlation multiplier that bring the capital ratio to 8%.

**Outputs:** the `stress_results/` folder, with macro diagnostics, scenario paths, loss projections, copula losses, capital and reverse stress tables, and `stress_summary.json`.

### [Part 4. Model management](Part_4_Model_Management.ipynb)

Part 4 reviews the four models as a model risk function would, following SR 11-7 (US Federal Reserve) and Guideline E-23 (OSFI). It builds no new models.

- A model inventory with materiality and risk tiers.
- 13 reproducibility checks on the saved models, their contracts and the models used in Part 3.
- A validation scorecard (green, amber, red) on conceptual soundness, discrimination, calibration, stability, benchmarking and sensitivity. The rules are written in the code before the results are read.
- Backtesting charts over time, a monitoring framework with thresholds and actions, and a model risk register with 12 risks.
- A comparison of what drives the stress result, and a management summary.

**Outputs:** the `model_management/` folder.

### Supporting notebook: building the macroeconomic model

[macro_independent/Macro_Model_New.ipynb](macro_independent/Macro_Model_New.ipynb) builds the macroeconomic chain step by step, before it goes into Part 3. It tests each series and each link, and compares the backtest of the chain with an earlier six-variable VECM. The VECM had weak statistical support and two wrong signs, and it was dropped. The chain beats the VECM for the output gap, and every link has the expected sign.

## How to run

1. Download the Lending Club file `accepted_2007_to_2018Q4.csv` and put it in a project folder on Google Drive.
2. In Colab, create a secret named `credit_stress` that holds the path of this project folder. Each notebook mounts Drive and writes its outputs to `credit_risk_v3/` inside it.
3. Run the notebooks in order: Part 0, Part 1, Part 2, Part 3, Part 4. Part 1 also reads the full loan file. Part 0 downloads data from FRED, so it needs internet access.
4. Each later part reads the saved files of the earlier parts. After a change in one part, rerun that part and every part after it.

The main Python libraries are pandas, NumPy, statsmodels, scikit-learn, LightGBM, CatBoost, SciPy and Matplotlib. All estimation uses these libraries. Parts 1, 3 and 4 install CatBoost with pip in their first step.

### Folder layout

```
credit_risk_v3/
├── loans_clean.parquet, feature_catalog.csv, data_config.json, macro_*.csv   (Part 0)
├── lgd_models/lgd_model.joblib, lgd_model_contract.json, lgd_*.csv           (Part 1)
├── pd_models/pd_model.joblib, pd_model_contract.json, pd_*.csv               (Part 2)
├── stress_results/                                                           (Part 3)
└── model_management/                                                         (Part 4)
```

Each saved model has a contract file in JSON. The contract lists the model type, its inputs, its calibration and how to score it. Parts 3 and 4 read the contract, check it against the saved file and score loans with the same functions as the part that built the model.

## Limitations

- **No recession in the loan data.** The loans cover 2010 to 2018. The effects of unemployment and inflation on default cannot be separated from time trends. The PD model's response to the scenarios has the wrong sign, so the stress losses are understated.
- **LGD does not depend on the economy, and it ranks defaults weakly.** Recoveries usually fall in a recession, and a long LGD history would be needed to model this. The LGD model gets the portfolio average right but separates full losses from partial losses only a little better than chance.
- **Simple macroeconomic links.** The Taylor rule uses textbook weights, and Okun's law and the term structure have no lags. The interest-rate forecasts are poor in the zero-rate years, when the Fed kept rates at zero for longer than the rule implies. The inflation VAR has no oil price and, in changes, no pull back to average inflation, so its inflation forecasts miss large oil price moves.
- **Inputs outside the training range.** In +5, inflation falls below zero, outside the 2016–2018 range the PD model was trained on.
- **Dependence is assumed, not estimated.** The copula family and the correlation have a large effect on tail losses.
- **Simplified balance sheet.** The balance sheet is static, there are no management actions and no new lending, and EAD is the scheduled balance.
- **Proxy default date.** The default month is estimated from the last payment date, because the snapshot does not record it.
- **Revised macro data.** The macroeconomic data are revised series, not the data that was available at the time.
- **No independent validation.** The validation in Part 4 was done within the same project.

## Data sources

- Lending Club accepted loans 2007–2018Q4 (snapshot of March 2019).
- Federal Reserve Bank of St. Louis, FRED: unemployment (national and state), CPI, the fed funds rate, Treasury yields, real and potential GDP, the natural rate of unemployment and the charge-off rate on consumer loans.
