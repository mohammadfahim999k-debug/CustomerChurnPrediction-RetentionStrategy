"""
eda.py
The "EDA" pipeline stage. Explores churn patterns across the key business
dimensions and saves charts. This is where "what characteristics are
associated with churn?" starts getting answered with real numbers.
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = "/home/claude/churn-prediction-project"
CHARTS = f"{BASE}/reports/charts"
df = pd.read_csv(f"{BASE}/data/processed/customer_360_clean.csv")

plt.rcParams["figure.figsize"] = (9, 5)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

overall_rate = df["churn"].mean() * 100
print(f"Overall churn rate: {overall_rate:.1f}%  ({df['churn'].sum():,} of {len(df):,} customers)\n")

# ---------------------------------------------------------------------------
# 1. Churn by contract type
# ---------------------------------------------------------------------------
by_contract = df.groupby("contract_type")["churn"].agg(["count", "mean"]).rename(columns={"mean": "churn_rate"})
by_contract["churn_rate"] *= 100
by_contract = by_contract.sort_values("churn_rate", ascending=False)
print("Churn by contract type:\n", by_contract, "\n")

fig, ax = plt.subplots()
bars = ax.bar(by_contract.index, by_contract["churn_rate"], color="#dc2626")
ax.axhline(overall_rate, color="gray", linestyle="--", label=f"Overall avg ({overall_rate:.1f}%)")
ax.set_ylabel("Churn Rate %")
ax.set_title("Churn Rate by Contract Type")
for b, v in zip(bars, by_contract["churn_rate"]):
    ax.text(b.get_x() + b.get_width()/2, v + 0.5, f"{v:.1f}%", ha="center")
ax.legend()
plt.tight_layout()
plt.savefig(f"{CHARTS}/01_churn_by_contract.png", dpi=130)
plt.close()

# ---------------------------------------------------------------------------
# 2. Churn by tenure bucket
# ---------------------------------------------------------------------------
def tenure_bucket(t):
    if t <= 6: return "0-6 mo"
    if t <= 12: return "7-12 mo"
    if t <= 24: return "13-24 mo"
    if t <= 48: return "25-48 mo"
    return "49+ mo"

df["tenure_bucket"] = df["tenure_months"].apply(tenure_bucket)
order = ["0-6 mo", "7-12 mo", "13-24 mo", "25-48 mo", "49+ mo"]
by_tenure = df.groupby("tenure_bucket")["churn"].agg(["count", "mean"]).reindex(order)
by_tenure["mean"] *= 100
print("Churn by tenure bucket:\n", by_tenure, "\n")

fig, ax = plt.subplots()
bars = ax.bar(by_tenure.index, by_tenure["mean"], color="#f59e0b")
ax.axhline(overall_rate, color="gray", linestyle="--", label=f"Overall avg ({overall_rate:.1f}%)")
ax.set_ylabel("Churn Rate %")
ax.set_title("Churn Rate by Tenure")
for b, v in zip(bars, by_tenure["mean"]):
    ax.text(b.get_x() + b.get_width()/2, v + 0.5, f"{v:.1f}%", ha="center")
ax.legend()
plt.tight_layout()
plt.savefig(f"{CHARTS}/02_churn_by_tenure.png", dpi=130)
plt.close()

# ---------------------------------------------------------------------------
# 3. Churn by monthly charges bucket
# ---------------------------------------------------------------------------
def charge_bucket(c):
    if c < 35: return "Under $35"
    if c < 65: return "$35-65"
    if c < 90: return "$65-90"
    return "$90+"

df["charges_bucket"] = df["monthly_charges"].apply(charge_bucket)
order2 = ["Under $35", "$35-65", "$65-90", "$90+"]
by_charges = df.groupby("charges_bucket")["churn"].agg(["count", "mean"]).reindex(order2)
by_charges["mean"] *= 100
print("Churn by monthly charges bucket:\n", by_charges, "\n")

fig, ax = plt.subplots()
bars = ax.bar(by_charges.index, by_charges["mean"], color="#2563eb")
ax.axhline(overall_rate, color="gray", linestyle="--", label=f"Overall avg ({overall_rate:.1f}%)")
ax.set_ylabel("Churn Rate %")
ax.set_title("Churn Rate by Monthly Charges")
for b, v in zip(bars, by_charges["mean"]):
    ax.text(b.get_x() + b.get_width()/2, v + 0.5, f"{v:.1f}%", ha="center")
ax.legend()
plt.tight_layout()
plt.savefig(f"{CHARTS}/03_churn_by_charges.png", dpi=130)
plt.close()

# ---------------------------------------------------------------------------
# 4. Correlation heatmap (numeric features)
# ---------------------------------------------------------------------------
num_cols = ["senior_citizen", "tenure_months", "monthly_charges", "total_charges",
            "num_support_tickets", "num_complaints", "avg_resolution_days", "churn"]
corr = df[num_cols].corr()
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(num_cols))); ax.set_xticklabels(num_cols, rotation=45, ha="right")
ax.set_yticks(range(len(num_cols))); ax.set_yticklabels(num_cols)
for i in range(len(num_cols)):
    for j in range(len(num_cols)):
        ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center", va="center", fontsize=8)
plt.colorbar(im)
ax.set_title("Correlation with Churn (numeric features)")
plt.tight_layout()
plt.savefig(f"{CHARTS}/04_correlation_heatmap.png", dpi=130)
plt.close()

print("Correlation with churn (sorted):")
print(corr["churn"].sort_values(ascending=False).to_string())

# ---------------------------------------------------------------------------
# 5. Churn by key categorical service features
# ---------------------------------------------------------------------------
cat_features = ["payment_method", "internet_service", "tech_support", "online_security", "paperless_billing"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()
for i, feat in enumerate(cat_features):
    grp = df.groupby(feat)["churn"].mean().sort_values(ascending=False) * 100
    axes[i].bar(grp.index, grp.values, color="#7c3aed")
    axes[i].set_title(f"Churn by {feat}")
    axes[i].set_ylabel("Churn Rate %")
    axes[i].tick_params(axis="x", rotation=30)
axes[-1].axis("off")
plt.tight_layout()
plt.savefig(f"{CHARTS}/05_churn_by_service_features.png", dpi=130)
plt.close()

df.to_csv(f"{BASE}/data/processed/customer_360_eda.csv", index=False)
print("\nCharts saved to reports/charts/. EDA-enriched data saved to data/processed/customer_360_eda.csv")
