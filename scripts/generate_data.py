"""
generate_data.py
Simulates data as it would look coming out of 4 separate operational source
systems (CRM, Billing, Product/Services, Support) for a subscription
business. Each table is deliberately a little messy (missing values,
inconsistent casing, stray whitespace) so the pipeline has real cleaning
work to do -- this mirrors pulling data out of real production systems.

Churn is NOT random. It's generated from a logistic function of realistic
drivers (contract type, tenure, monthly charges, support experience, add-on
services) plus noise, so the ML models and the EDA/business-question layer
later have genuine signal to recover -- not just a label to memorize.

Output (data/raw/):
  customers.csv, accounts.csv, services.csv, support_interactions.csv, churn_labels.csv
"""
import numpy as np
import pandas as pd
from datetime import date, timedelta
import os

SEED = 7
np.random.seed(SEED)

OUT = "/home/claude/churn-prediction-project/data/raw"
os.makedirs(OUT, exist_ok=True)

N = 6000
customer_ids = [f"CUST-{str(i).zfill(5)}" for i in range(1, N + 1)]

# ---------------------------------------------------------------------------
# 1. CRM system -> customers.csv
# ---------------------------------------------------------------------------
genders = np.random.choice(["Male", "Female", "MALE", "female"], N, p=[0.42, 0.42, 0.08, 0.08])  # messy casing
senior_citizen = np.random.choice([0, 1], N, p=[0.84, 0.16])
partner = np.random.choice(["Yes", "No"], N, p=[0.48, 0.52])
dependents = np.array([
    np.random.choice(["Yes", "No"], p=[0.42, 0.58]) if p == "Yes" else np.random.choice(["Yes", "No"], p=[0.12, 0.88])
    for p in partner
])
tenure_months_raw = np.clip(np.random.exponential(24, N), 1, 72).astype(int)
signup_dates = [(date(2025, 6, 30) - timedelta(days=int(t * 30.4))) for t in tenure_months_raw]

customers = pd.DataFrame({
    "customer_id": customer_ids,
    "gender": genders,
    "senior_citizen": senior_citizen,
    "partner": partner,
    "dependents": dependents,
    "signup_date": signup_dates,
})
customers.to_csv(f"{OUT}/customers.csv", index=False)

# ---------------------------------------------------------------------------
# 2. Billing system -> accounts.csv
# ---------------------------------------------------------------------------
contract_type = np.random.choice(["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.24, 0.21])
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], N, p=[0.34, 0.19, 0.23, 0.24]
)
paperless_billing = np.random.choice(["Yes", "No"], N, p=[0.59, 0.41])

base_charge = np.random.normal(65, 20, N)
monthly_charges = np.clip(base_charge + tenure_months_raw * 0.15, 18.25, 120).round(2)
total_charges = (monthly_charges * tenure_months_raw * np.random.uniform(0.95, 1.0, N)).round(2)
new_cust_mask = tenure_months_raw <= 1
total_charges = total_charges.astype(object)
total_charges[new_cust_mask] = ""  # realistic messiness: blank for brand-new customers

accounts = pd.DataFrame({
    "customer_id": customer_ids,
    "contract_type": contract_type,
    "payment_method": payment_method,
    "paperless_billing": paperless_billing,
    "tenure_months": tenure_months_raw,
    "monthly_charges": monthly_charges,
    "total_charges": total_charges,
})
accounts.to_csv(f"{OUT}/accounts.csv", index=False)

# ---------------------------------------------------------------------------
# 3. Product system -> services.csv
# ---------------------------------------------------------------------------
internet_service = np.random.choice(["Fiber optic", "DSL", "No"], N, p=[0.44, 0.34, 0.22])

def dependent_service(internet, p_yes):
    if internet == "No":
        return "No internet service"
    return np.random.choice(["Yes", "No"], p=[p_yes, 1 - p_yes])

online_security = [dependent_service(s, 0.35) for s in internet_service]
online_backup = [dependent_service(s, 0.40) for s in internet_service]
device_protection = [dependent_service(s, 0.40) for s in internet_service]
tech_support = [dependent_service(s, 0.33) for s in internet_service]
streaming_tv = [dependent_service(s, 0.45) for s in internet_service]
streaming_movies = [dependent_service(s, 0.45) for s in internet_service]
phone_service = np.random.choice(["Yes", "No"], N, p=[0.90, 0.10])
multiple_lines = [
    (np.random.choice(["Yes", "No"], p=[0.42, 0.58]) if ph == "Yes" else "No phone service")
    for ph in phone_service
]

services = pd.DataFrame({
    "customer_id": customer_ids,
    "phone_service": phone_service,
    "multiple_lines": multiple_lines,
    "internet_service": internet_service,
    "online_security": online_security,
    "online_backup": online_backup,
    "device_protection": device_protection,
    "tech_support": tech_support,
    "streaming_tv": streaming_tv,
    "streaming_movies": streaming_movies,
})
services.to_csv(f"{OUT}/services.csv", index=False)

# ---------------------------------------------------------------------------
# 4. Support system -> support_interactions.csv
# ---------------------------------------------------------------------------
num_support_tickets = np.random.poisson(1.2, N)
num_complaints = np.array([np.random.binomial(n, 0.25) if n > 0 else 0 for n in num_support_tickets])
avg_resolution_days = np.round(np.random.gamma(2, 1.5, N), 1)

support = pd.DataFrame({
    "customer_id": customer_ids,
    "num_support_tickets": num_support_tickets,
    "num_complaints": num_complaints,
    "avg_resolution_days": avg_resolution_days,
})
support.to_csv(f"{OUT}/support_interactions.csv", index=False)

# ---------------------------------------------------------------------------
# 5. CHURN LABEL -- generated from a logistic function of real drivers
# ---------------------------------------------------------------------------
def enc(arr, mapping, default=0):
    return np.array([mapping.get(v, default) for v in arr])

contract_risk = enc(contract_type, {"Month-to-month": 1.0, "One year": 0.0, "Two year": -0.6})
payment_risk = enc(payment_method, {"Electronic check": 0.55, "Mailed check": 0.0, "Bank transfer": -0.2, "Credit card": -0.25})
security_protect = (np.array(online_security) == "Yes").astype(int) + (np.array(tech_support) == "Yes").astype(int)
fiber_no_support = ((np.array(internet_service) == "Fiber optic") & (np.array(tech_support) != "Yes")).astype(int)

logit = (
    -1.55
    + 1.35 * contract_risk
    + 0.85 * payment_risk
    - 0.055 * tenure_months_raw
    + 0.016 * (monthly_charges - 65)
    - 0.30 * security_protect
    + 0.55 * fiber_no_support
    + 0.30 * num_complaints
    + 0.02 * avg_resolution_days
    + 0.25 * senior_citizen
    - 0.20 * (partner == "Yes").astype(int)
    - 0.15 * (dependents == "Yes").astype(int)
    + np.random.normal(0, 0.65, N)
)
churn_prob = 1 / (1 + np.exp(-logit))
churn = (np.random.rand(N) < churn_prob).astype(int)

churn_labels = pd.DataFrame({
    "customer_id": customer_ids,
    "churn": churn,
})
churn_labels.to_csv(f"{OUT}/churn_labels.csv", index=False)

print("Generated raw source tables:")
for name, df in [("customers", customers), ("accounts", accounts), ("services", services),
                  ("support_interactions", support), ("churn_labels", churn_labels)]:
    print(f"  {name}: {len(df):,} rows")
print(f"\nOverall churn rate: {churn.mean()*100:.1f}%")
