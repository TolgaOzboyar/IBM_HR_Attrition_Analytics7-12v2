# Employee Attrition Analytics: IBM HR Dataset (YBS405)

**Course:** YBS405 Big Data Management (Piri Reis University, MIS Department)
**Team:** Abdulkadir Şenel (20220305010), Enes Arda Ersöz (20220305047), Tolga Özboyar (20230305038)

An end-to-end HR analytics project: data cleaning and feature engineering in Python, statistical tests and baseline prediction models, and a six-page interactive **Power BI** dashboard that presents every research question to HR managers.

> **Dataset limitation:** the IBM HR Analytics dataset is fictional and was created by IBM data scientists for analytics education. The results demonstrate an analytics workflow, not the condition of a real organization.

## Headline results

| Metric | Value |
|---|---|
| Employees / left / stayed | 1,470 / 237 / 1,233 |
| Overall attrition | **16.12%** |
| Overtime vs. no overtime | **30.53%** vs 10.44% |
| First-year employees (0-1 yr) | **34.88%** |
| Age 18-25 | **35.77%** |
| Job Level 1 | **26.34%** |
| Avg monthly income, left vs. stayed | **$4,787** vs $6,833 |
| Overtime Sales Representatives | **66.67%** (16 of 24) |
| Overtime Laboratory Technicians | **50.00%** (31 of 62) |
| Balanced Logistic Regression (5-fold CV) | **71.31% recall**, **0.8232 ROC-AUC** |

## Repository contents

```
|-- README.md
|-- PRESENTATION_NOTES.md                    page-by-page dashboard walkthrough and likely questions
|-- requirements.txt
|-- .gitignore
|-- IBM_HR_Attrition_Analysis.ipynb          full analysis with saved outputs (cleaning to risk scores)
|-- analysis_pipeline.py                     the same analysis as a script (identical results)
|-- WA_Fn-UseC_-HR-Employee-Attrition.csv    raw Kaggle dataset (1,470 x 35)
|-- IBM_HR_Cleaned_For_PowerBI.csv           cleaned dataset (1,470 x 42), the Power BI source
|-- IBM_HR_Attrition_Dashboard_v2.pbix       six-page Power BI dashboard
|-- results/                                 outputs of the pipeline (CSV)
|-- charts/                                  three Python modeling charts (300 DPI)
|-- powerbi_exports/                         screenshots of the dashboard pages used in the report
```

## Running the project

```bash
pip install -r requirements.txt
python analysis_pipeline.py                         # regenerates the cleaned CSV, results/ and charts/
jupyter notebook IBM_HR_Attrition_Analysis.ipynb    # same analysis, step by step (or upload to Google Colab)
```

Both start from the raw CSV in the same folder, use `SEED = 42`, and produce identical files. Re-running them rewrites `IBM_HR_Cleaned_For_PowerBI.csv` with the same labels the dashboard expects.

## Power BI dashboard

Open `IBM_HR_Attrition_Dashboard_v2.pbix` in Power BI Desktop. The data source was saved with a path from the original author's computer, so on first open use **Home > Transform data > Data source settings > Change Source**, point it to `IBM_HR_Cleaned_For_PowerBI.csv` on your machine, then **Refresh**.

**Language and number format (do this once).** The saved model was created on a Turkish-language computer (model language `tr-TR`), which changes how numbers and dates display; for example `FORMAT(..., "$#,0")` can show `$6.503` instead of `$6,503`. Go to **File > Options and settings > Options > Current File > Regional Settings**, set both **Model language** and **Locale for import** to *English (United States)*, then Refresh. Optionally, in Transform data open the CSV's *Source* step and set **File origin** to *65001: Unicode (UTF-8)* (it was saved as Turkish code page 1254; the cleaned CSV is plain ASCII, so either works).

Every page has Department, OverTime and Gender slicers (synced across pages), page navigation, a company-average reference line (16.12%) and a one-line takeaway.

| Page | Content |
|---|---|
| **Overview** | KPI cards (Total Employees, Attrition Count, Attrition Rate, Avg Monthly Income); attrition by department, age group and tenure |
| **RQ1 Who Leaves** | Department, job role, age group |
| **RQ2 Workload** | Overtime, business travel, distance from home |
| **RQ3 Compensation** | Average and median income of stayers vs. leavers, income band, job level, stock options |
| **RQ4 Experience** | Work-life balance, tenure, job and environment satisfaction |
| **RQ5 Risk Profiles** | Job role x overtime bars and a detail table sorted by attrition rate |

```dax
Total Employees    = COUNTROWS('IBM_HR_Cleaned_For_PowerBI')
Attrition Count    = SUM('IBM_HR_Cleaned_For_PowerBI'[AttritionFlag])
Attrition Rate     = DIVIDE([Attrition Count], [Total Employees], 0)   // formatted 0.00%
Avg Monthly Income = FORMAT(AVERAGE('IBM_HR_Cleaned_For_PowerBI'[MonthlyIncome]), "$#,0")
```

`FORMAT()` keeps the KPI value exact: otherwise Power BI auto-abbreviates it (for example `$6.50K`). Because `FORMAT()` returns text, charts compute income directly from the `MonthlyIncome` column instead. Setting **OverTime = Yes** recalculates every visual to 416 employees, 127 departures and 30.53% attrition.

Category labels are written so that alphabetical order equals logical order (`01-05 km`, `06-10 km`, `11-20 km`, `21-30 km`; `00-01 yrs`, `02-04 yrs`, ...), which keeps the charts correctly sorted without extra Power BI settings.

**Optional extension: model risk scores in Power BI.** *Get data > Text/CSV > `results/employee_risk_scores.csv`*, relate it to the main table on `EmployeeNumber`, and build a table of high-risk employees (`RiskBand`). In validation, employees banded **High** left at 41.9% (150 of 358) and **Low** at 4.0% (30 of 759).

## Pipeline

| Stage | Tools | What was done |
|---|---|---|
| 1. Audit and cleaning | pandas | 1,470 x 35 raw file: 0 missing values, 0 duplicates; dropped constant `EmployeeCount`, `Over18`, `StandardHours` |
| 2. Feature engineering | pandas | Binary `AttritionFlag`; bands for age, distance, income, tenure, salary hike, years since promotion; text labels for the 1-4 rating scales |
| 3. EDA and testing | pandas, scipy | Attrition rates for RQ1-RQ5; chi-square tests (categorical) and Mann-Whitney tests (numeric) |
| 4. Modeling | scikit-learn | Class-balanced Logistic Regression and Random Forest; holdout and 5-fold CV; permutation importance; out-of-fold risk scores |
| 5. BI and versioning | Power BI (DAX), GitHub | Six-page dashboard on the cleaned CSV |

## Findings

**RQ1: Who leaves?** Sales is the highest department (20.63%, 92 of 446). Sales Representatives leave at **39.76%** (33 of 83), Laboratory Technicians at 23.94% and HR at 23.08%; Research Directors (2.50%) and Managers (4.90%) are the most stable. Ages 18-25 leave at **35.77%** vs. 9.19% for 36-45.

**RQ2: Workload.** Overtime: **30.53%** (127 of 416) vs. 10.44% (110 of 1,054). Frequent travelers 24.91% vs. 8.00% for non-travelers. Attrition rises from 13.77% (1-5 km) to 22.06% (21-30 km). Overtime staff are 28.3% of employees but 53.6% of departures.

**RQ3: Compensation.** Mean income $4,787 (left) vs. $6,833 (stayed), a 29.9% gap (medians $3,202 vs. $5,204, a 38.5% gap). Job Level 1 leaves at 26.34%; employees with no stock options at 24.41% vs. 9.40% at stock option level 1. By income band, attrition falls from 28.61% (under 3K) to 8.90% (10K+). Currency and distance units are assumed ($ and km): the dataset does not state them.

**RQ4: Experience.** Attrition falls with tenure: 34.88% (0-1 yr), 18.08% (2-4), 11.07% (5-9), 10.38% (10+). A "Bad" work-life balance rating goes with 31.25% attrition vs. 14.22% for "Better"; the relationship is not strictly linear ("Best" is 17.65%).

**RQ5: Risk profiles (n >= 15).** Sales Representative + overtime **66.67%** (16 of 24); Laboratory Technician + overtime **50.00%** (31 of 62); Research Scientist + overtime **34.02%** (33 of 97).

### Statistical significance

Chi-square tests of independence (`results/chi_square_tests.csv`) show the main factors are not chance: **OverTime** (chi2 = 87.56), **JobRole** (86.19), **TenureGroup** (75.81), **JobLevel** (72.53), **IncomeGroup** (64.29), **StockOptionLevel** (60.60) and **AgeGroup** (59.44) all have p < 0.001. **Gender** (p = 0.291), **Education** (p = 0.546) and **PerformanceRating** (p = 0.990) show no significant association.

## Baseline models

Only 16.12% of employees left, so a model that always predicts "stayed" is 83.88% accurate while catching nobody. Both models use `class_weight='balanced'` and are judged mainly by **recall** and **ROC-AUC**.

| Model | Evaluation | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** | Holdout 80/20 (test n = 294, 47 leavers) | 75.17% | 34.52% | 61.70% | 44.27% | 0.7983 |
| **Logistic Regression** | 5-fold stratified CV (all 1,470 employees) | 75.44% | 36.58% | 71.31% | 48.35% | 0.8232 |
| Random Forest | Holdout 80/20 (test n = 294, 47 leavers) | 82.31% | 41.94% | 27.66% | 33.33% | 0.7776 |
| Random Forest | 5-fold stratified CV (all 1,470 employees) | 85.51% | 58.57% | 34.60% | 43.50% | 0.8055 |

**Quote the cross-validated rows.** The holdout test set has only 47 leavers, so one split is noisy. Repeating the holdout over 10 different splits (`results/holdout_stability.csv`), Logistic Regression recall ranges from 60% to 79% and Random Forest recall from 21% to 49%. Random Forest's higher accuracy comes from favoring the majority class; it finds far fewer actual leavers than Logistic Regression in both evaluations above and in 10 of the 10 repeated splits.

**Which factors matter?** Impurity-based Random Forest importance ranks `MonthlyIncome`, `Age` and the pay-rate columns near the top, but that measure favors columns with many distinct values. Permutation importance (shuffle a column on unseen data and measure the loss in ROC-AUC) is more reliable: **`OverTime_Yes`** leads by a wide margin (0.080), followed by `JobSatisfaction` (0.021) and `StockOptionLevel` (0.016). `HourlyRate` (p = 0.80) and `MonthlyRate` (p = 0.56) show no difference between leavers and stayers, `DailyRate` only a weak one (p = 0.029), and all three score at or below zero under permutation importance. See `charts/model_permutation_importance.png`.

## Recommendations

| Target segment | Observed risk | Suggested intervention |
|---|---|---|
| Overtime Sales Reps and Lab Techs | 66.67% and 50.00% | Audit overtime, cap recurring hours, rebalance quotas and shift rotations |
| First-year and under-26 staff | 34.88% and 35.77% | 30/90/180-day onboarding check-ins, peer mentoring, clear early milestones |
| Level 1 and zero-equity staff | 26.34% and 24.41% | Benchmark entry-level pay; consider retention bonuses or starter equity |
| Frequent travelers and 11-30 km commuters | 24.91% and 20-22% | Flexible work for long commutes; post-travel recovery policy |

## Limitations

- Fictional, cross-sectional data: findings are associations, not causes, and the drivers overlap (overtime, level, income and tenure are related).
- Units are assumed: the dataset does not state a currency for income or a unit for distance.
- Some role x overtime segments are small; interpret with caution.
- Models are baselines; production use would add hyperparameter tuning, threshold optimization, SHAP explainability and fairness audits.
