"""
train_models.py
The "Churn Prediction" pipeline stage. Trains and compares:
  1. Logistic Regression  (interpretable baseline -- coefficients = drivers)
  2. Random Forest         (non-linear, handles interactions, feature importance)
  3. XGBoost (if installed) else sklearn HistGradientBoostingClassifier
     as an equivalent gradient-boosting stand-in, so the pipeline runs
     anywhere. To use real XGBoost: `pip install xgboost` and rerun --
     the script auto-detects it.

Saves: trained models (models/*.joblib), a metrics comparison table,
ROC curves, confusion matrices, and feature importance / coefficient charts.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              roc_auc_score, roc_curve, confusion_matrix, classification_report)

BASE = "/home/claude/churn-prediction-project"
CHARTS = f"{BASE}/reports/charts"
MODELS = f"{BASE}/models"

X_train = pd.read_csv(f"{BASE}/data/processed/X_train.csv")
X_test = pd.read_csv(f"{BASE}/data/processed/X_test.csv")
X_train_scaled = pd.read_csv(f"{BASE}/data/processed/X_train_scaled.csv")
X_test_scaled = pd.read_csv(f"{BASE}/data/processed/X_test_scaled.csv")
y_train = pd.read_csv(f"{BASE}/data/processed/y_train.csv").squeeze()
y_test = pd.read_csv(f"{BASE}/data/processed/y_test.csv").squeeze()

results = {}
models = {}

# ---------------------------------------------------------------------------
# 1. Logistic Regression (uses scaled features -- required for coefficients
#    to be comparable and for the solver to converge well)
# ---------------------------------------------------------------------------
log_reg = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
log_reg.fit(X_train_scaled, y_train)
models["Logistic Regression"] = (log_reg, X_test_scaled)

# ---------------------------------------------------------------------------
# 2. Random Forest (tree-based, no scaling needed)
# ---------------------------------------------------------------------------
rf = RandomForestClassifier(
    n_estimators=300, max_depth=8, min_samples_leaf=15,
    class_weight="balanced", random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)
models["Random Forest"] = (rf, X_test)

# ---------------------------------------------------------------------------
# 3. XGBoost if available, else HistGradientBoosting fallback
# ---------------------------------------------------------------------------
try:
    from xgboost import XGBClassifier
    xgb = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        random_state=42
    )
    xgb.fit(X_train, y_train)
    models["XGBoost"] = (xgb, X_test)
    gb_name = "XGBoost"
except ImportError:
    print("xgboost not installed -- using sklearn HistGradientBoostingClassifier as an equivalent "
          "gradient-boosting model. Install xgboost (`pip install xgboost`) and rerun for real XGBoost.\n")
    hgb = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=300, random_state=42
    )
    sw = np.where(y_train == 1, (y_train == 0).sum() / (y_train == 1).sum(), 1.0)
    hgb.fit(X_train, y_train, sample_weight=sw)
    models["Gradient Boosting (HGB, XGBoost-equivalent)"] = (hgb, X_test)
    gb_name = "Gradient Boosting (HGB, XGBoost-equivalent)"

# ---------------------------------------------------------------------------
# Evaluate all models
# ---------------------------------------------------------------------------
fig_roc, ax_roc = plt.subplots(figsize=(7, 6))

for name, (model, X_te) in models.items():
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
    }
    results[name] = metrics

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    ax_roc.plot(fpr, tpr, label=f"{name} (AUC={metrics['ROC-AUC']:.3f})")

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Retained", "Churned"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Retained", "Churned"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=14)
    plt.tight_layout()
    safe_name = name.split(" ")[0].lower().replace("(", "")
    plt.savefig(f"{CHARTS}/06_confusion_matrix_{safe_name}.png", dpi=130)
    plt.close()

    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))

ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC Curves — Model Comparison")
ax_roc.legend()
plt.tight_layout()
plt.savefig(f"{CHARTS}/07_roc_curves.png", dpi=130)
plt.close()

results_df = pd.DataFrame(results).T.round(4)
results_df.to_csv(f"{BASE}/reports/model_comparison.csv")
print("\n=== Model Comparison ===")
print(results_df.to_string())

best_model_name = results_df["ROC-AUC"].idxmax()
print(f"\nBest model by ROC-AUC: {best_model_name}")

# ---------------------------------------------------------------------------
# Save all models
# ---------------------------------------------------------------------------
joblib.dump(log_reg, f"{MODELS}/logistic_regression.joblib")
joblib.dump(rf, f"{MODELS}/random_forest.joblib")
joblib.dump(models[gb_name][0], f"{MODELS}/gradient_boosting.joblib")
with open(f"{MODELS}/best_model.txt", "w") as f:
    f.write(best_model_name)

# ---------------------------------------------------------------------------
# Interpretability: Logistic Regression coefficients (direction + magnitude)
# ---------------------------------------------------------------------------
coef_df = pd.DataFrame({
    "feature": X_train_scaled.columns,
    "coefficient": log_reg.coef_[0]
}).sort_values("coefficient", key=abs, ascending=False)
coef_df.to_csv(f"{BASE}/reports/logistic_regression_coefficients.csv", index=False)

top_coef = coef_df.head(15).sort_values("coefficient")
fig, ax = plt.subplots(figsize=(9, 7))
colors = ["#dc2626" if c > 0 else "#16a34a" for c in top_coef["coefficient"]]
ax.barh(top_coef["feature"], top_coef["coefficient"], color=colors)
ax.set_title("Logistic Regression: Top 15 Churn Drivers\n(red = increases churn risk, green = decreases it)")
ax.set_xlabel("Coefficient (standardized)")
plt.tight_layout()
plt.savefig(f"{CHARTS}/08_logistic_regression_drivers.png", dpi=130)
plt.close()

# ---------------------------------------------------------------------------
# Interpretability: Random Forest feature importance
# ---------------------------------------------------------------------------
rf_imp = pd.DataFrame({
    "feature": X_train.columns,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)
rf_imp.to_csv(f"{BASE}/reports/random_forest_feature_importance.csv", index=False)

top_imp = rf_imp.head(15).sort_values("importance")
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(top_imp["feature"], top_imp["importance"], color="#2563eb")
ax.set_title("Random Forest: Top 15 Feature Importances")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{CHARTS}/09_random_forest_importance.png", dpi=130)
plt.close()

print("\nSaved: models/*.joblib, reports/model_comparison.csv, "
      "reports/logistic_regression_coefficients.csv, reports/random_forest_feature_importance.csv")
print("Charts: 06_confusion_matrix_*.png, 07_roc_curves.png, 08_logistic_regression_drivers.png, "
      "09_random_forest_importance.png")
