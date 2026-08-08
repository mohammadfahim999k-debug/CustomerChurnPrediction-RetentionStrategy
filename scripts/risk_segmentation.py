"""
risk_segmentation.py
The "Customer Risk Segmentation" pipeline stage. Scores EVERY customer
(not just the test set) with the best model, assigns a risk tier, and -- to
directly answer "which customers are most likely to leave and WHY" -- adds a
plain-English top-reasons explanation per customer using the logistic
regression coefficients times each customer's standardized feature values
(a simple, dependency-free stand-in for SHAP: same idea -- each feature's
contribution to *this customer's* score -- without requiring the shap
library, so the pipeline has zero extra dependencies).

Output: reports/customer_risk_scores.csv  (every customer, full detail)
        reports/high_risk_customers_top50.csv  (priority action list)
"""
import pandas as pd
import numpy as np
import joblib

BASE = "/home/claude/churn-prediction-project"

# Full model-ready feature set (all 6,000 customers) + scaled version for LR
model_df = pd.read_csv(f"{BASE}/data/processed/model_ready.csv")
raw = pd.read_csv(f"{BASE}/data/processed/customer_360_clean.csv")

scaler = joblib.load(f"{BASE}/models/scaler.joblib")
feature_names = joblib.load(f"{BASE}/models/feature_names.joblib")
log_reg = joblib.load(f"{BASE}/models/logistic_regression.joblib")
rf = joblib.load(f"{BASE}/models/random_forest.joblib")

with open(f"{BASE}/models/best_model.txt") as f:
    best_model_name = f.read().strip()
best_model = log_reg if "Logistic" in best_model_name else rf

X_all = model_df[feature_names]
numeric_cols = ["tenure_months", "monthly_charges", "total_charges", "num_support_tickets",
                 "num_complaints", "avg_resolution_days", "num_addon_services",
                 "avg_monthly_spend", "spend_change_ratio", "complaint_ratio"]
X_all_scaled = X_all.copy()
X_all_scaled[numeric_cols] = scaler.transform(X_all[numeric_cols])

# Score with the best model
if "Logistic" in best_model_name:
    churn_prob = best_model.predict_proba(X_all_scaled)[:, 1]
else:
    churn_prob = best_model.predict_proba(X_all)[:, 1]

# ---------------------------------------------------------------------------
# Risk tiers -- quantile-based so the tiers stay business-actionable
# (top ~10% Critical, next ~20% High, next ~30% Medium, rest Low) regardless
# of how the raw probabilities are distributed. class_weight="balanced"
# training (needed for recall on the minority churn class) pushes average
# predicted probabilities up, so fixed thresholds like ">=0.70" would flag
# an unworkably large share of the base -- quantiles keep the "high-risk
# list" a genuinely prioritized shortlist.
# ---------------------------------------------------------------------------
q90 = np.quantile(churn_prob, 0.90)
q70 = np.quantile(churn_prob, 0.70)
q40 = np.quantile(churn_prob, 0.40)

def risk_tier(p):
    if p >= q90: return "Critical"
    if p >= q70: return "High"
    if p >= q40: return "Medium"
    return "Low"

risk_df = raw[["customer_id"]].copy()
risk_df["churn_probability"] = churn_prob.round(4)
risk_df["risk_tier"] = risk_df["churn_probability"].apply(risk_tier)

# ---------------------------------------------------------------------------
# Per-customer top reasons: contribution_i = logistic_regression_coef_i * scaled_value_i
# (always computed from the logistic regression, regardless of which model is
# "best", because it's the interpretable one -- this is standard practice:
# use the strongest model to predict, use the interpretable model to explain)
# ---------------------------------------------------------------------------
coefs = log_reg.coef_[0]
contributions = X_all_scaled.values * coefs  # (n_customers, n_features)

readable_names = {
    "contract_type_Two year": "on a Two-Year Contract",
    "contract_type_One year": "on a One-Year Contract",
    "tenure_months": "Tenure",
    "has_fiber_no_support": "Fiber Internet Without Tech Support",
    "senior_citizen": "Senior Citizen",
    "high_risk_payment": "Pays by Electronic Check",
    "payment_method_Electronic check": "Pays by Electronic Check",
    "total_charges": "Total Lifetime Charges",
    "online_security_Yes": "Has Online Security Add-on",
    "tech_support_Yes": "Has Tech Support Add-on",
    "monthly_charges": "Monthly Charges",
    "num_complaints": "Number of Complaints",
    "dependents": "Has Dependents",
    "partner": "Has a Partner",
    "num_support_tickets": "Number of Support Tickets",
    "avg_resolution_days": "Avg. Support Resolution Time",
    "paperless_billing": "Paperless Billing",
    "is_new_customer": "New Customer (<=6 months)",
    "num_addon_services": "Number of Add-on Services",
}

def top_reasons(row_idx, n=3):
    contrib = contributions[row_idx]
    # only take POSITIVE contributions (things pushing THIS customer toward churn)
    pos_idx = np.argsort(contrib)[::-1][:n]
    reasons = []
    for i in pos_idx:
        if contrib[i] <= 0:
            continue
        fname = feature_names[i]
        label = readable_names.get(fname, fname.replace("_", " ").title())
        reasons.append(label)
    return "; ".join(reasons) if reasons else "No strong individual risk factor (borderline case)"

risk_df["top_risk_factors"] = [top_reasons(i) for i in range(len(risk_df))]

# attach business-friendly context columns
context_cols = ["contract_type", "tenure_months", "monthly_charges", "payment_method",
                 "internet_service", "tech_support", "num_complaints"]
risk_df = risk_df.merge(raw[["customer_id"] + context_cols], on="customer_id")

risk_df = risk_df.sort_values("churn_probability", ascending=False)
risk_df.to_csv(f"{BASE}/reports/customer_risk_scores.csv", index=False)

top50 = risk_df.head(50)
top50.to_csv(f"{BASE}/reports/high_risk_customers_top50.csv", index=False)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
tier_summary = risk_df.groupby("risk_tier").agg(
    customers=("customer_id", "count"),
    avg_churn_probability=("churn_probability", "mean"),
    avg_monthly_charges=("monthly_charges", "mean"),
).reindex(["Critical", "High", "Medium", "Low"])
tier_summary["pct_of_customers"] = (100 * tier_summary["customers"] / tier_summary["customers"].sum()).round(1)
tier_summary = tier_summary.round(2)
tier_summary.to_csv(f"{BASE}/reports/risk_tier_summary.csv")

print(f"Scored {len(risk_df):,} customers using: {best_model_name}")
print(f"Tier cutoffs (probability): Critical >= {q90:.3f}, High >= {q70:.3f}, Medium >= {q40:.3f}\n")
print("Risk tier distribution:")
print(tier_summary.to_string())
print(f"\nCritical + High risk customers: "
      f"{(risk_df['risk_tier'].isin(['Critical','High'])).sum():,} "
      f"({100*(risk_df['risk_tier'].isin(['Critical','High'])).mean():.1f}% of base)")
print("\nTop 5 highest-risk customers:")
print(risk_df[["customer_id", "churn_probability", "risk_tier", "top_risk_factors"]].head(5).to_string(index=False))
print("\nSaved: reports/customer_risk_scores.csv, reports/high_risk_customers_top50.csv, reports/risk_tier_summary.csv")
