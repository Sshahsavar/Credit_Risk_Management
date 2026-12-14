# Credit risk stress testing of a consumer loan portfolio

This project measures how the credit losses and the capital of a consumer loan portfolio change when unemployment rises. It uses Lending Club unsecured personal loans issued from 2007 to 2018, observed in a snapshot from March 2019.

The project builds the main parts of a bank stress test in Python:

- a loss given default (LGD) model,
- a monthly default and prepayment model (PD),
- a macroeconomic model that turns an unemployment shock into paths for output, inflation and interest rates,
- a stress engine that projects dollar losses, the tail of the loss distribution and Basel II regulatory capital,
- a model management review with validation, backtesting, monitoring and a model risk register.

## Main results

The stress test starts from the 46,087 active loans in the sample in March 2019. With weights, they represent a balance of \$9,465 million. The test compares three hypothetical paths for US unemployment over 12 quarters: **+0** (unemployment stays at 3.8%), **+2** and **+5** percentage points. In each shocked path, unemployment rises for four quarters, stays at its peak for two quarters and returns to the starting level by quarter 12.

| | +0 | +2 | +5 |
|---|---|---|---|
| Expected 36-month loss (\$ millions) | 953 | 981 | 993 |
| Loss rate (% of balance) | 10.1 | 10.4 | 10.5 |
| Lowest capital ratio over 3 years | 10.3% | 10.1% | 10.0% |
| 99.9% loss, Gaussian copula (\$ millions) | 2,163 | 2,206 | 2,231 |

The main findings are:

- **The portfolio loses about 10% of its balance in three years even without a shock.** This is the normal loss level of unsecured consumer loans with this risk mix.
- **The scenarios add little.** The +5 scenario raises losses by only 4.3%, and capital stays above the 8% minimum.
- **The small response is a model limitation, not evidence of resilience.** The loan data cover 2010 to 2018, a long expansion in which defaults rose while unemployment fell. The PD model therefore learned no link between unemployment and default. The whole stress increase comes through inflation and interest rates.
- **Model choices matter much more than the scenario.** The choice of copula and correlation changes the 99.9% loss by \$1.1 to \$1.5 billion. The +5 scenario changes it by \$68 million.
- **The capital buffer is thin against model error.** No unemployment shock up to +20 pp brings capital below 8%. A 33% increase in default probabilities, or a 46% increase in asset correlation, does.
- **The models perform well on what they were built for.** The PD model has a default AUC of 0.76 to 0.79 in every year, and the LGD model has a dollar bias of +0.3% on the test period. All 13 reproducibility checks in Part 4 pass.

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
- LightGBM selects the input columns in rounds. Calendar dates and high-cardinality codes are removed, because they made the model learn periods and places instead of risk.
- Three models are compared: grade averages, a two-stage logit (first full loss or not, then the partial loss) and a two-stage LightGBM. The comparison uses formal tests: Diebold–Mariano tests on squared and absolute errors, DeLong tests for AUC and a bootstrap for dollar bias.
- The **two-stage logit** is the final model. LightGBM won on the validation year only because its training data included recoveries that were not yet known at the time. With only information available at the time, the logit had significantly lower errors in every year from 2014 to 2017.
- Standard errors are clustered by state. Yearly rolling performance (RMSE, dollar bias, AUC, PSI) is reported for monitoring.
- LGD does not depend on the economy in this project. Part 3 uses the same LGD model in all scenarios.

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

- **Macroeconomic model.** A vector error correction model (VECM, statsmodels) with six quarterly variables: oil price growth, the unemployment gap, the output gap, core inflation, the fed funds rate and the 3-year Treasury yield. It is estimated on 1985–2008, because the zero-rate years after 2008 broke the model. The notebook tests stationarity (ADF and KPSS), cointegration (Johansen), residuals, Granger causality, impulse-response signs (Okun's law, Phillips curve, Taylor rule, IS curve, term structure) and the variance decomposition. It also backtests conditional forecasts from 2007Q4, 2010Q4, 2013Q4 and 2016Q1.
- **Scenarios.** A conditional forecast sets unemployment to the scenario path and the oil price flat. The model then forecasts the other variables. Interest rates are floored at zero. State unemployment paths come from state sensitivities to national unemployment.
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

### Supporting notebooks: choosing the macroeconomic model

The first version of Part 3 used a VECM estimated on 1985–2019, and it failed the residual tests. Three test notebooks were used to find a better model:

- [Macro_Model_Test.ipynb](Macro_Model_Test.ipynb): headline against core inflation, and gradient boosting against the VAR for forecasting the fed funds rate.
- [Macro_Model_Test2.ipynb](Macro_Model_Test2.ipynb): versions with core inflation, a pre-2009 sample and a shadow rate.
- [Macro_Model_Test3.ipynb](Macro_Model_Test3.ipynb): gradient boosting with oil and food prices for four target variables.

The tests showed that the zero-rate years break the model, and that core inflation and oil prices help. Gradient boosting was not significantly better than the VECM or a no-change forecast for any variable. It was used only as evidence that the weak links in the VECM are a limit of the data. The final model is the VECM with core inflation and oil prices, estimated on 1985–2008.

## How to run

1. Download the Lending Club file `accepted_2007_to_2018Q4.csv` and put it in a project folder on Google Drive.
2. In Colab, create a secret named `credit_stress` that holds the path of this project folder. Each notebook mounts Drive and writes its outputs to `credit_risk_v3/` inside it.
3. Run the notebooks in order: Part 0, Part 1, Part 2, Part 3, Part 4. Part 1 also reads the full loan file. Parts 0 and 3 download data from FRED, so they need internet access.
4. Each later part reads the saved files of the earlier parts. After a change in one part, rerun that part and every part after it.

The main Python libraries are pandas, NumPy, statsmodels, scikit-learn, LightGBM, SciPy and Matplotlib. All estimation uses these libraries.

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

- **No recession in the loan data.** The loans cover 2010 to 2018. The effect of unemployment on default cannot be separated from the trend toward riskier vintages, so the stress response is understated.
- **LGD does not depend on the economy.** Recoveries usually fall in a recession. A long LGD history would be needed to model this.
- **The macroeconomic model is estimated on 1985–2008.** Its links are not statistically significant, two impulse-response signs are wrong, and it forecasts poorly in zero-rate years.
- **Dependence is assumed, not estimated.** The copula family and the correlation have a large effect on tail losses.
- **Simplified balance sheet.** The balance sheet is static, there are no management actions and no new lending, and EAD is the scheduled balance.
- **Proxy default date.** The default month is estimated from the last payment date, because the snapshot does not record it.
- **Revised macro data.** The macroeconomic data are revised series, not the data that was available at the time.
- **No independent validation.** The validation in Part 4 was done within the same project.

## Data sources

- Lending Club accepted loans 2007–2018Q4 (snapshot of March 2019).
- Federal Reserve Bank of St. Louis, FRED: unemployment (national and state), CPI and core CPI, the fed funds rate, Treasury yields, real and potential GDP, the natural rate of unemployment, oil prices (WTI) and the charge-off rate on consumer loans.
