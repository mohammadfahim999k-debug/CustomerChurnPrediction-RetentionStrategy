"""
extract_data.py
Runs sql/01_extract_customer_360.sql against the database and saves the
result as data/processed/customer_360_raw.csv -- the handoff point between
"SQL Data Extraction" and "Data Cleaning" in the pipeline.
"""
import sqlite3
import pandas as pd

BASE = "/home/claude/churn-prediction-project"
conn = sqlite3.connect(f"{BASE}/data/churn.db")

with open(f"{BASE}/sql/01_extract_customer_360.sql") as f:
    sql = f.read()

df = pd.read_sql_query(sql, conn)
conn.close()

df.to_csv(f"{BASE}/data/processed/customer_360_raw.csv", index=False)
print(f"Extracted {len(df):,} rows, {df.shape[1]} columns -> data/processed/customer_360_raw.csv")
print("\nDtypes:")
print(df.dtypes)
print("\nMissing / blank values per column:")
print((df == "").sum() + df.isna().sum())
