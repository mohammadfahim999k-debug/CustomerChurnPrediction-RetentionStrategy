"""
clean_data.py
The "Data Cleaning" pipeline stage. Fixes the realistic messiness introduced
by the raw source extract:
  - inconsistent gender casing ("MALE", "female" -> "Male", "Female")
  - blank total_charges for brand-new customers -> impute as tenure * monthly
  - whitespace / type coercion
  - sanity-check ranges (tenure, charges) and flag any impossible values
Input:  data/processed/customer_360_raw.csv
Output: data/processed/customer_360_clean.csv
"""
import pandas as pd
import numpy as np

BASE = "/home/claude/churn-prediction-project"
df = pd.read_csv(f"{BASE}/data/processed/customer_360_raw.csv")

n_before = len(df)
report = []

# 1. Standardize gender casing
df["gender"] = df["gender"].str.strip().str.title()
report.append(f"Standardized gender casing ({df['gender'].nunique()} distinct values after cleaning)")

# 2. Fix total_charges: blank -> impute as tenure_months * monthly_charges
# (pandas already reads the blank CSV cells as NaN)
blank_mask = df["total_charges"].isna() | (df["total_charges"].astype(str).str.strip() == "")
n_blank = blank_mask.sum()
df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
df.loc[blank_mask, "total_charges"] = (df.loc[blank_mask, "tenure_months"] * df.loc[blank_mask, "monthly_charges"]).round(2)
report.append(f"Imputed {n_blank} blank total_charges values (new customers) as tenure_months * monthly_charges")

# 3. Trim whitespace on all remaining object/text columns
obj_cols = df.select_dtypes(include=["object", "str"]).columns
for c in obj_cols:
    df[c] = df[c].astype(str).str.strip()
report.append(f"Trimmed whitespace on {len(obj_cols)} text columns")

# 4. Sanity-check numeric ranges
before_rows = len(df)
df = df[(df["tenure_months"] >= 0) & (df["tenure_months"] <= 100)]
df = df[(df["monthly_charges"] > 0) & (df["monthly_charges"] < 500)]
dropped = before_rows - len(df)
report.append(f"Dropped {dropped} rows with impossible tenure/charge values")

# 5. Deduplicate on customer_id (keep first) -- defensive, in case of join fan-out
before_rows = len(df)
df = df.drop_duplicates(subset="customer_id", keep="first")
report.append(f"Removed {before_rows - len(df)} duplicate customer_id rows")

# 6. Confirm no remaining nulls in key modeling columns
key_cols = ["tenure_months", "monthly_charges", "total_charges", "contract_type", "churn"]
remaining_nulls = df[key_cols].isna().sum().sum()
report.append(f"Remaining nulls in key modeling columns: {remaining_nulls}")

df.to_csv(f"{BASE}/data/processed/customer_360_clean.csv", index=False)

print(f"Cleaning complete: {n_before:,} rows in -> {len(df):,} rows out\n")
for line in report:
    print(f"  - {line}")
print(f"\nSaved: data/processed/customer_360_clean.csv")
