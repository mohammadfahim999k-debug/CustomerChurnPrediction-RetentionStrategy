"""
run_all.py
Runs the full pipeline end-to-end, in order:

  Customer Data -> SQL Extraction -> Cleaning -> EDA -> Feature Engineering
  -> Churn Prediction (3 models) -> Risk Segmentation -> Power BI export
  -> Business Questions / Retention Recommendations

Usage:
    python3 scripts/run_all.py
"""
import subprocess
import sys

STEPS = [
    "generate_data.py",
    "load_db.py",
    "extract_data.py",
    "clean_data.py",
    "eda.py",
    "feature_engineering.py",
    "train_models.py",
    "risk_segmentation.py",
    "export_powerbi_data.py",
    "business_questions.py",
]

for step in STEPS:
    print(f"\n{'='*70}\nRunning {step}\n{'='*70}")
    result = subprocess.run([sys.executable, step])
    if result.returncode != 0:
        print(f"FAILED at {step}")
        sys.exit(1)

print("\nPipeline complete.")
print("  - Charts:            reports/charts/")
print("  - Model comparison:  reports/model_comparison.csv")
print("  - Risk scores:       reports/customer_risk_scores.csv")
print("  - Business answers:  reports/business_questions_report.md")
print("  - Power BI data:     powerbi/churn_dashboard_data.csv (see powerbi/README.md)")
print("  - HTML dashboard:    dashboard/dashboard.html (open directly in a browser)")
