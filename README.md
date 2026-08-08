# Customer Churn Prediction & Retention Strategy

An end-to-end churn analytics system: **6,000 customers**, 4 simulated source systems,
SQL extraction, cleaning, EDA, feature engineering, three ML models, risk segmentation,
a Power BI dashboard build, and a standalone HTML dashboard — with every stage answering
a real business question, not just producing a metric.

> Built with **Python, Pandas, Scikit-learn, SQL (SQLite), and Power BI**. The dataset
> is synthetically generated (`scripts/generate_data.py`) but engineered with real,
> well-documented churn drivers (contract type, tenure, service mix, payment method,
> support experience) so the pipeline has genuine signal to recover — the same way
> you'd investigate a real subscription business's data.

---

## Don't stop at "85% accuracy" — here's the business answer

**Q: Which customers are most likely to leave, and why?**
600 customers are flagged **Critical risk** (83% avg. churn probability), holding
**$128,761/month** in revenue at risk. 77% of them are flagged primarily because of
short tenure combined with a month-to-month contract; the next most common pattern is
fiber internet without tech support. Every flagged customer gets a plain-English
explanation (`reports/customer_risk_scores.csv`, column `top_risk_factors`) — not just
a probability score.

**Q: What characteristics are associated with churn?**
Confirmed by *both* SQL breakdowns and *two independent ML models* (Logistic Regression
coefficients + Random Forest importances — cross-validated agreement, not a modeling
artifact):
1. **Contract type** — month-to-month churns at 28.1% vs. 7.1% for two-year (4x higher)
2. **Tenure** — 31.6% churn in months 0-6, down to 2.8% after 49+ months
3. **Fiber internet without tech support** — 26.0% churn, the highest of any service combination
4. **Electronic check payment** — 25.7% churn vs. 16.2% for credit card
5. **Monthly charges** — a real but smaller effect once the above are accounted for

Full write-up with every number sourced live from the data: **[`reports/business_questions_report.md`](reports/business_questions_report.md)**

![Churn by contract](reports/charts/01_churn_by_contract.png)

---

## Pipeline

```
Customer Data (4 simulated source systems)
      ↓
SQL Data Extraction        sql/01_extract_customer_360.sql, scripts/extract_data.py
      ↓
Data Cleaning               scripts/clean_data.py
      ↓
EDA                          scripts/eda.py
      ↓
Feature Engineering           scripts/feature_engineering.py
      ↓
Churn Prediction (3 models)    scripts/train_models.py
      ↓
Customer Risk Segmentation       scripts/risk_segmentation.py
      ↓
Dashboard                          powerbi/ + dashboard/dashboard.html
      ↓
Retention Recommendations            scripts/business_questions.py
```

Run the whole thing with one command — see **How to run** below.

---

## Project structure

```
churn-prediction-project/
├── data/
│   ├── raw/                       # 5 "source system" CSVs (CRM, Billing, Product, Support, Labels)
│   ├── processed/                 # cleaned + feature-engineered tables, train/test splits
│   └── churn.db                   # SQLite database built from the raw CSVs
├── sql/
│   ├── schema.sql
│   ├── 01_extract_customer_360.sql
│   └── 02_churn_breakdowns.sql    # churn by contract/tenure/charges/payment/service — runnable standalone
├── scripts/
│   ├── generate_data.py
│   ├── load_db.py
│   ├── extract_data.py
│   ├── clean_data.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── train_models.py            # Logistic Regression, Random Forest, XGBoost (or HGB fallback)
│   ├── risk_segmentation.py       # per-customer risk tier + plain-English reasons
│   ├── export_powerbi_data.py
│   ├── business_questions.py      # the "why" + retention recommendations
│   └── run_all.py                 # runs the entire pipeline end-to-end
├── models/                        # saved .joblib models + scaler
├── reports/
│   ├── charts/                    # 12 PNG charts (EDA, ROC curves, confusion matrices, importances)
│   ├── model_comparison.csv
│   ├── customer_risk_scores.csv   # every customer, scored + explained
│   ├── high_risk_customers_top50.csv
│   ├── risk_tier_summary.csv
│   └── business_questions_report.md
├── powerbi/
│   ├── churn_dashboard_data.csv   # flat, Power-BI-ready data extract
│   └── README.md                  # DAX measures + visual layout build guide
├── dashboard/
│   └── dashboard.html             # standalone working dashboard (open directly, no Power BI needed)
├── requirements.txt
└── README.md
```

---

## How to run it

```bash
git clone <this-repo>
cd churn-prediction-project
pip install -r requirements.txt
python3 scripts/run_all.py
```

This regenerates the dataset, builds `data/churn.db`, and runs the full pipeline through
to the business questions report. Or run any stage individually — each script is
self-contained and reads/writes to `data/` and `reports/`.

**To see the dashboard immediately**, open `dashboard/dashboard.html` in any browser
(needs internet for the Chart.js CDN import). **To build the Power BI version**, see
`powerbi/README.md` — it's a ~10 minute guide using the pre-built data extract and exact
DAX formulas.

---

## Models

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.706 | 0.383 | 0.771 | 0.512 | **0.791** |
| Random Forest | 0.698 | 0.364 | 0.688 | 0.476 | 0.776 |
| Gradient Boosting (HGB, XGBoost-equivalent) | 0.710 | 0.373 | 0.658 | 0.476 | 0.755 |

**Logistic Regression wins on ROC-AUC** and is used for the deployed risk scores — it's
also directly interpretable, which is why it powers the per-customer explanations
(`top_risk_factors`) as well as the prediction itself. All three models independently
converge on the same top drivers (contract type, tenure, service mix, payment method),
which is the strongest evidence the signal is real rather than overfitting.

`class_weight="balanced"` is used throughout because churn is the minority class (20%) —
without it, a model can hit ~80% accuracy by just predicting "retained" for everyone,
which is useless for a retention team. Recall on the churn class (0.77 for Logistic
Regression) matters more here than raw accuracy: missing an actual churner is far more
costly than a false alarm.

**On XGBoost**: this sandbox has no internet access to `pip install xgboost`, so
`train_models.py` auto-detects it — if you have `xgboost` installed, it uses the real
thing; otherwise it falls back to scikit-learn's `HistGradientBoostingClassifier`, an
equivalent gradient-boosting algorithm, so the pipeline runs anywhere with zero missing
dependencies. Install `xgboost` and rerun `scripts/train_models.py` to swap it in.

---

## Risk segmentation

Risk tiers are **quantile-based** (top 10% Critical, next 20% High, next 30% Medium,
rest Low) rather than fixed probability thresholds. This matters: `class_weight="balanced"`
training pushes average predicted probabilities up across the board, so a fixed cutoff
like "≥70% = high risk" would flag an unworkably large share of the customer base.
Quantiles keep the high-risk list a genuinely prioritized, actionable shortlist regardless
of how the raw probabilities are distributed.

| Tier | Customers | Avg. Probability | % of Base |
|---|---|---|---|
| Critical | 600 | 83% | 10.0% |
| High | 1,199 | 68% | 20.0% |
| Medium | 1,801 | 46% | 30.0% |
| Low | 2,400 | 17% | 40.0% |

Every customer's row includes a `top_risk_factors` column — computed as each customer's
standardized feature values multiplied by the Logistic Regression coefficients (their
individual contribution to *their own* score). It's a lightweight, dependency-free
stand-in for SHAP: same underlying idea — this customer's top reasons — without adding
the `shap` library as a dependency.

---

## Retention recommendations (from `business_questions.py`)

1. **Contract conversion offers for month-to-month customers in months 1-6** — the highest-risk window, targeting the single strongest churn driver.
2. **Bundle free/discounted Tech Support with new Fiber signups** — "fiber without support" is the single highest-churn service combination; this is a targeted product fix, not just a discount.
3. **Review the Electronic Check payment experience**, or incentivize autopay/credit card — payment friction compounds with the contract-type effect.
4. **Immediate outreach to the 600 Critical-risk customers**, using each customer's top risk factors to personalize the save offer instead of a generic discount.
5. **Retrain quarterly** — churn drivers drift as pricing, contract mix, and support processes change over time.

---

## Tech stack

- **Python**: pandas, numpy, scikit-learn, matplotlib, joblib
- **SQL**: SQLite (portable, zero-setup — the schema/queries port directly to Postgres/MySQL/SQL Server)
- **Power BI**: DAX measures + visual layout guide in `powerbi/README.md`, built from the flat CSV export
- No paid tools or external APIs required to run the Python pipeline

## Notes on the dataset

Synthetic data generated with `numpy`/`pandas` (seeded for reproducibility) — not a
real company's data — built to mirror the well-known Telco Customer Churn dataset
structure while adding realistic source-system messiness (mixed casing, blank fields).
The same scripts apply directly to a real transactional dataset by pointing
`load_db.py` at your own CSVs with matching columns.
