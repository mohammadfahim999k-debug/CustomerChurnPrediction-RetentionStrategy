"""
export_powerbi_data.py
Builds a single flat, Power-BI-friendly CSV combining the cleaned customer
data with the model's risk scores and segments. Import this one file into
Power BI (or Tableau / Looker / Excel) to build the dashboard -- no joins
needed on the BI side.
"""
import pandas as pd

BASE = "/home/claude/churn-prediction-project"

clean = pd.read_csv(f"{BASE}/data/processed/customer_360_clean.csv")
risk = pd.read_csv(f"{BASE}/reports/customer_risk_scores.csv")[
    ["customer_id", "churn_probability", "risk_tier", "top_risk_factors"]
]

dash = clean.merge(risk, on="customer_id")

# business-friendly buckets used directly as dashboard slicers/axes
def tenure_bucket(t):
    if t <= 6: return "0-6 months"
    if t <= 12: return "7-12 months"
    if t <= 24: return "13-24 months"
    if t <= 48: return "25-48 months"
    return "49+ months"

def charge_bucket(c):
    if c < 35: return "Under $35"
    if c < 65: return "$35-65"
    if c < 90: return "$65-90"
    return "$90+"

dash["tenure_bucket"] = dash["tenure_months"].apply(tenure_bucket)
dash["charges_bucket"] = dash["monthly_charges"].apply(charge_bucket)
dash["churn_label"] = dash["churn"].map({1: "Churned", 0: "Retained"})
dash["is_high_risk"] = dash["risk_tier"].isin(["Critical", "High"]).map({True: "Yes", False: "No"})

dash.to_csv(f"{BASE}/powerbi/churn_dashboard_data.csv", index=False)
print(f"Saved Power BI data extract: powerbi/churn_dashboard_data.csv ({len(dash):,} rows, {dash.shape[1]} columns)")
print("\nColumns:", list(dash.columns))
