"""Employee attrition analytics pipeline (IBM HR Analytics dataset).

Input : WA_Fn-UseC_-HR-Employee-Attrition.csv   (raw Kaggle file, same folder)
Output: IBM_HR_Cleaned_For_PowerBI.csv          (cleaned data, Power BI source)
        results/*.csv                           (segment rates, statistical tests, model metrics, risk scores)
        charts/*.png                            (three modeling charts)

Run:    python analysis_pipeline.py
This file is generated from the same code blocks as IBM_HR_Attrition_Analysis.ipynb,
so both always produce identical numbers.
"""

# ======================================================================
# SETUP
# ======================================================================
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
if "__file__" in globals():            # running as a script: no pop-up windows
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
try:
    from IPython.display import display
except ImportError:
    display = print

SEED = 42
BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RAW_FILE = BASE / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
CLEAN_FILE = BASE / "IBM_HR_Cleaned_For_PowerBI.csv"
RESULTS = BASE / "results"; RESULTS.mkdir(exist_ok=True)
CHARTS = BASE / "charts"; CHARTS.mkdir(exist_ok=True)
BLUE, RED, GREY, NAVY = "#2E75B6", "#C0392B", "#5B6B7F", "#1F3A5F"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


# ======================================================================
# AUDIT
# ======================================================================
raw = pd.read_csv(RAW_FILE)
print(f"Raw data: {raw.shape[0]} rows x {raw.shape[1]} columns")
print(f"Missing values: {raw.isnull().sum().sum()}")
print(f"Duplicate rows: {raw.duplicated().sum()}")
constant_cols = [c for c in raw.columns if raw[c].nunique() <= 1]
print(f"Constant columns dropped: {constant_cols}")


# ======================================================================
# FEATURES
# ======================================================================
df = raw.drop(columns=constant_cols).copy()
df["AttritionFlag"] = df["Attrition"].map({"Yes": 1, "No": 0})

df["AgeGroup"] = pd.cut(df["Age"], bins=[17, 25, 35, 45, 55, 65],
                        labels=["18-25", "26-35", "36-45", "46-55", "56+"])
df["DistanceGroup"] = pd.cut(df["DistanceFromHome"], bins=[0, 5, 10, 20, 30],
                             labels=["01-05 km", "06-10 km", "11-20 km", "21-30 km"])
df["IncomeGroup"] = pd.cut(df["MonthlyIncome"], bins=[0, 3000, 6000, 10000, 20000],
                           labels=["1 - Low (<3K)", "2 - Mid-Low (3K-6K)",
                                   "3 - Mid-High (6K-10K)", "4 - High (10K+)"])
df["TenureGroup"] = pd.cut(df["YearsAtCompany"], bins=[-1, 1, 4, 9, 45],
                           labels=["00-01 yrs", "02-04 yrs", "05-09 yrs", "10+ yrs"])

sat_map = {1: "1 - Low", 2: "2 - Medium", 3: "3 - High", 4: "4 - Very High"}
wlb_map = {1: "1 - Bad", 2: "2 - Good", 3: "3 - Better", 4: "4 - Best"}
df["JobSatisfactionLabel"] = df["JobSatisfaction"].map(sat_map)
df["EnvSatisfactionLabel"] = df["EnvironmentSatisfaction"].map(sat_map)
df["WorkLifeBalanceLabel"] = df["WorkLifeBalance"].map(wlb_map)

df["HikeGroup"] = pd.cut(df["PercentSalaryHike"], bins=[10, 13, 17, 21, 26],
                         labels=["11-13%", "14-17%", "18-21%", "22-25%"])
df["PromoGroup"] = pd.cut(df["YearsSinceLastPromotion"], bins=[-1, 0, 2, 5, 20],
                          labels=["0 yrs", "1-2 yrs", "3-5 yrs", "6+ yrs"])

df.to_csv(CLEAN_FILE, index=False)
GROUP_COLS = ["AgeGroup", "DistanceGroup", "IncomeGroup", "TenureGroup", "JobSatisfactionLabel",
              "EnvSatisfactionLabel", "WorkLifeBalanceLabel", "HikeGroup", "PromoGroup"]
total, left = len(df), int(df["AttritionFlag"].sum())
print(f"Cleaned data: {df.shape[0]} rows x {df.shape[1]} columns -> {CLEAN_FILE.name}")
print(f"Left: {left} | Stayed: {total - left} | Attrition rate: {left / total:.2%}")


# ======================================================================
# SEGMENTS
# ======================================================================
def rate_table(col):
    g = df.groupby(col, observed=True)["AttritionFlag"].agg(employees="count", left="sum")
    g["attrition_rate_pct"] = (g["left"] / g["employees"] * 100).round(2)
    g = g.reset_index().rename(columns={col: "segment"})
    g.insert(0, "dimension", col)
    g["segment"] = g["segment"].astype(str)
    return g

DIMS = ["Department", "JobRole", "AgeGroup", "OverTime", "BusinessTravel", "DistanceGroup",
        "IncomeGroup", "JobLevel", "StockOptionLevel", "TenureGroup", "WorkLifeBalanceLabel",
        "JobSatisfactionLabel", "EnvSatisfactionLabel", "MaritalStatus"]
parts = [rate_table(d) for d in DIMS]

role_ot = (df.groupby(["JobRole", "OverTime"], observed=True)["AttritionFlag"]
             .agg(employees="count", left="sum").reset_index())
role_ot["attrition_rate_pct"] = (role_ot["left"] / role_ot["employees"] * 100).round(2)
role_ot["segment"] = role_ot["JobRole"] + " | OverTime=" + role_ot["OverTime"]
role_ot.insert(0, "dimension", "JobRole x OverTime")
parts.append(role_ot[["dimension", "segment", "employees", "left", "attrition_rate_pct"]])

segments = pd.concat(parts, ignore_index=True)
segments.to_csv(RESULTS / "attrition_by_segment.csv", index=False)

income = (df.groupby("Attrition")["MonthlyIncome"].agg(employees="count", mean="mean", median="median").round(1))
income.to_csv(RESULTS / "income_by_attrition.csv")

print("Highest-risk job role x overtime segments (n >= 15):")
display(role_ot[role_ot["employees"] >= 15].sort_values("attrition_rate_pct", ascending=False)
        .head(5)[["segment", "employees", "left", "attrition_rate_pct"]].reset_index(drop=True))
print("Monthly income, stayed vs left:")
display(income)


# ======================================================================
# CHI
# ======================================================================
tests = []
for d in DIMS + ["Gender", "Education", "PerformanceRating"]:
    chi2, p, dof, _ = chi2_contingency(pd.crosstab(df[d], df["AttritionFlag"]))
    tests.append({"variable": d, "chi2": round(chi2, 2), "dof": dof, "p_value": p,
                  "significant_at_0.05": p < 0.05})
chi = pd.DataFrame(tests).sort_values("p_value").reset_index(drop=True)
chi.to_csv(RESULTS / "chi_square_tests.csv", index=False)
display(chi.assign(p_value=chi["p_value"].map("{:.2e}".format)))


# ======================================================================
# NUMERIC
# ======================================================================
numeric_cols = [c for c in df.select_dtypes("number").columns if c not in ("AttritionFlag", "EmployeeNumber")]
rows = []
for c in numeric_cols:
    a, b = df.loc[df.AttritionFlag == 1, c], df.loc[df.AttritionFlag == 0, c]
    p = mannwhitneyu(a, b).pvalue
    rows.append({"variable": c, "median_left": a.median(), "median_stayed": b.median(),
                 "p_value": p, "significant_at_0.05": p < 0.05})
numeric_tests = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
numeric_tests.to_csv(RESULTS / "numeric_association_tests.csv", index=False)
display(numeric_tests[numeric_tests.variable.isin(["MonthlyIncome", "Age", "DailyRate", "HourlyRate", "MonthlyRate"])]
        .assign(p_value=lambda t: t["p_value"].round(4)).reset_index(drop=True))


# ======================================================================
# MODELS
# ======================================================================
y = df["AttritionFlag"]
X = pd.get_dummies(df.drop(columns=["Attrition", "AttritionFlag", "EmployeeNumber"] + GROUP_COLS),
                   drop_first=True, dtype=int)

def make_lr():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED))
def make_rf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED)
MODELS = {"Logistic Regression (balanced)": make_lr, "Random Forest (balanced)": make_rf}

def scores(y_true, pred, prob):
    return {"accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred),
            "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, prob)}

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
metrics, fitted, oof = [], {}, {}
for name, maker in MODELS.items():
    m = maker().fit(X_train, y_train)
    fitted[name] = m
    pred, prob = m.predict(X_test), m.predict_proba(X_test)[:, 1]
    metrics.append({"model": name, "evaluation": f"holdout 80/20 (test n={len(y_test)})",
                    **scores(y_test, pred, prob)})
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(f"{name}: holdout caught {tp} of {tp + fn} leavers, {fp} false alarms")
    oof[name] = cross_val_predict(maker(), X, y, cv=cv, method="predict_proba")[:, 1]
    metrics.append({"model": name, "evaluation": "5-fold stratified CV (pooled)",
                    **scores(y, (oof[name] >= 0.5).astype(int), oof[name])})
model_metrics = pd.DataFrame(metrics).round(4)
model_metrics.to_csv(RESULTS / "model_metrics.csv", index=False)
display(model_metrics)


# ======================================================================
# STABILITY
# ======================================================================
rows = []
for s in range(10):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, stratify=y, random_state=s)
    for name, maker in MODELS.items():
        m = maker().fit(Xa, ya)
        rows.append({"split_seed": s, "model": name, "recall": recall_score(yb, m.predict(Xb)),
                     "roc_auc": roc_auc_score(yb, m.predict_proba(Xb)[:, 1])})
stability = pd.DataFrame(rows).round(4)
stability.to_csv(RESULTS / "holdout_stability.csv", index=False)
display(stability.groupby("model")[["recall", "roc_auc"]].agg(["min", "mean", "max"]).round(3))


# ======================================================================
# IMPORTANCE
# ======================================================================
rf = fitted["Random Forest (balanced)"]
perm = permutation_importance(rf, X_test, y_test, scoring="roc_auc", n_repeats=15, random_state=SEED)
importance = pd.DataFrame({"feature": X.columns,
                           "impurity_importance": rf.feature_importances_,
                           "permutation_auc_drop": perm.importances_mean}
                          ).sort_values("permutation_auc_drop", ascending=False).reset_index(drop=True)
importance.round(4).to_csv(RESULTS / "feature_importance.csv", index=False)
print("Top 8 by permutation importance:")
display(importance.head(8).round(4))
print("Pay-rate columns (impurity importance looks high, permutation importance is at or below zero):")
display(importance[importance.feature.isin(["DailyRate", "HourlyRate", "MonthlyRate"])].round(4).reset_index(drop=True))


# ======================================================================
# RISK
# ======================================================================
risk_scores = cross_val_predict(make_lr(), X, y, cv=cv, method="predict_proba")[:, 1]
risk = df[["EmployeeNumber", "Department", "JobRole", "OverTime", "AttritionFlag"]].copy()
risk["RiskScore"] = risk_scores.round(4)
risk["RiskBand"] = pd.cut(risk["RiskScore"], [0, 0.3, 0.6, 1.0], labels=["Low", "Medium", "High"],
                          include_lowest=True)
risk.sort_values("RiskScore", ascending=False).to_csv(RESULTS / "employee_risk_scores.csv", index=False)
band = (risk.groupby("RiskBand", observed=True)["AttritionFlag"].agg(employees="count", left="sum"))
band["attrition_rate_pct"] = (band["left"] / band["employees"] * 100).round(2)
band.to_csv(RESULTS / "risk_band_summary.csv")
display(band)


# ======================================================================
# CHARTS
# ======================================================================
fig, ax = plt.subplots(figsize=(6, 5))
for (name, prob), c in zip(oof.items(), [BLUE, RED]):
    fpr, tpr, _ = roc_curve(y, prob)
    ax.plot(fpr, tpr, color=c, lw=2, label=f"{name.split(' (')[0]} (AUC {roc_auc_score(y, prob):.3f})")
ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)",
       title="ROC curves, 5-fold cross-validation")
ax.legend(loc="lower right"); fig.tight_layout()
fig.savefig(CHARTS / "model_roc_curves.png", dpi=300); plt.show()

top = importance.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(top["feature"], top["permutation_auc_drop"], color=BLUE)
ax.set(xlabel="Drop in ROC-AUC when the column is shuffled",
       title="Random Forest: top 10 factors by permutation importance")
fig.tight_layout(); fig.savefig(CHARTS / "model_permutation_importance.png", dpi=300); plt.show()

fig, ax = plt.subplots(figsize=(6, 4.5))
bars = ax.bar(band.index.astype(str), band["attrition_rate_pct"], color=[BLUE, GREY, RED])
ax.axhline(left / total * 100, ls="--", color=RED, lw=1)
ax.text(-0.4, left / total * 100 + 1, "company average (16.1%)", color=RED, ha="left", fontsize=9)
for b, (n, l) in zip(bars, zip(band["employees"], band["left"])):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}%\n({l} of {n})", ha="center", fontsize=9)
ax.set(ylabel="Actual attrition rate (%)", title="Out-of-fold risk band vs actual attrition", ylim=(0, 52))
fig.tight_layout(); fig.savefig(CHARTS / "risk_band_validation.png", dpi=300); plt.show()

print("\nDone: cleaned CSV, results/ and charts/ written.")
