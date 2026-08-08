"""
load_db.py
Loads the 5 raw source-system CSVs into a SQLite database (data/churn.db)
using sql/schema.sql. This is the "Customer Data -> SQL" step of the
pipeline -- from here on, everything is queried out of the database rather
than read directly from flat files.
"""
import sqlite3
import pandas as pd
import os

BASE = "/home/claude/churn-prediction-project"
DB_PATH = f"{BASE}/data/churn.db"
SCHEMA_PATH = f"{BASE}/sql/schema.sql"
RAW = f"{BASE}/data/raw"

if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

conn = sqlite3.connect(DB_PATH)
with open(SCHEMA_PATH) as f:
    conn.executescript(f.read())

for table in ["customers", "accounts", "services", "support_interactions", "churn_labels"]:
    df = pd.read_csv(f"{RAW}/{table}.csv", dtype=str if table == "accounts" else None, keep_default_na=False)
    df.to_sql(table, conn, if_exists="append", index=False)
    print(f"{table}: {len(df):,} rows loaded")

conn.commit()
conn.close()
print(f"\nDatabase written to {DB_PATH}")
