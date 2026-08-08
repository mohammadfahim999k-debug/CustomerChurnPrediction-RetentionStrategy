"""
feature_engineering.py
The "Feature Engineering" pipeline stage. Builds the modeling table:
  - encodes categorical variables (one-hot)
  - derives new features (avg monthly spend consistency, engagement score,
    tenure bucket, has_multiple_services count, complaint ratio)
  - scales numeric features
  - splits into train/test sets (stratified on churn)
Input:  data/processed/customer_360_clean.csv
Output: data/processed/model_ready.csv, X_train/X_test/y_train/y_test CSVs
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

BASE = "/home/claude/churn-prediction-project"
df = pd.read_csv(f"{BASE}/data/processed/customer_360_clean.csv")

# ---------------------------------------------------------------------------
# Derived features
# ---------------------------------------------------------------------------
service_cols = ["online_security", "online_backup", "device_protection", "tech_support",
                 "streaming_tv", "streaming_movies"]
df["num_addon_services"] = (df[service_cols] == "Yes").sum(axis=1)

df["avg_monthly_spend"] = np.where(df["tenure_months"] > 0,
                                    df["total_charges"] / df["tenure_months"],
                                    df["monthly_charges"])
# spend consistency: how much current monthly charge deviates from historical average
df["spend_change_ratio"] = (df["monthly_charges"] / df["avg_monthly_spend"].replace(0, np.nan)).fillna(1)

df["complaint_ratio"] = np.where(df["num_support_tickets"] > 0,
                                  df["num_complaints"] / df["num_support_tickets"], 0)

df["is_new_customer"] = (df["tenure_months"] <= 6).astype(int)
df["has_fiber_no_support"] = ((df["internet_service"] == "Fiber optic") & (df["tech_support"] != "Yes")).astype(int)
df["high_risk_payment"] = (df["payment_method"] == "Electronic check").astype(int)

# tenure bucket as ordinal (keeps some of the non-linear tenure effect explicit for linear models)
def tenure_bucket_ord(t):
    if t <= 6: return 0
    if t <= 12: return 1
    if t <= 24: return 2
    if t <= 48: return 3
    return 4
df["tenure_bucket_ord"] = df["tenure_months"].apply(tenure_bucket_ord)

# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------
binary_map_cols = {
    "partner": {"Yes": 1, "No": 0},
    "dependents": {"Yes": 1, "No": 0},
    "paperless_billing": {"Yes": 1, "No": 0},
    "phone_service": {"Yes": 1, "No": 0},
    "gender": {"Male": 1, "Female": 0},
}
for col, mapping in binary_map_cols.items():
    df[col] = df[col].map(mapping)

onehot_cols = ["contract_type", "payment_method", "internet_service", "multiple_lines",
               "online_security", "online_backup", "device_protection", "tech_support",
               "streaming_tv", "streaming_movies"]
df_encoded = pd.get_dummies(df, columns=onehot_cols, drop_first=True)

drop_cols = ["customer_id", "signup_date", "tenure_bucket", "charges_bucket"]
drop_cols = [c for c in drop_cols if c in df_encoded.columns]
model_df = df_encoded.drop(columns=drop_cols)

# bool -> int (get_dummies in recent pandas returns bool columns)
bool_cols = model_df.select_dtypes(include="bool").columns
model_df[bool_cols] = model_df[bool_cols].astype(int)

model_df.to_csv(f"{BASE}/data/processed/model_ready.csv", index=False)

# ---------------------------------------------------------------------------
# Train / test split (stratified) + scaling for the numeric columns
# ---------------------------------------------------------------------------
y = model_df["churn"]
X = model_df.drop(columns=["churn"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

numeric_cols = ["tenure_months", "monthly_charges", "total_charges", "num_support_tickets",
                 "num_complaints", "avg_resolution_days", "num_addon_services",
                 "avg_monthly_spend", "spend_change_ratio", "complaint_ratio"]
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

X_train.to_csv(f"{BASE}/data/processed/X_train.csv", index=False)
X_test.to_csv(f"{BASE}/data/processed/X_test.csv", index=False)
X_train_scaled.to_csv(f"{BASE}/data/processed/X_train_scaled.csv", index=False)
X_test_scaled.to_csv(f"{BASE}/data/processed/X_test_scaled.csv", index=False)
y_train.to_csv(f"{BASE}/data/processed/y_train.csv", index=False)
y_test.to_csv(f"{BASE}/data/processed/y_test.csv", index=False)
joblib.dump(scaler, f"{BASE}/models/scaler.joblib")
joblib.dump(list(X.columns), f"{BASE}/models/feature_names.joblib")

print(f"Model-ready table: {model_df.shape[0]:,} rows x {model_df.shape[1]} columns")
print(f"Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")
print(f"Train churn rate: {y_train.mean()*100:.1f}% | Test churn rate: {y_test.mean()*100:.1f}%")
print(f"\nFeature list ({len(X.columns)}):")
print(list(X.columns))
