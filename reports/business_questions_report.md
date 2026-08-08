# Business Questions — Investigated with SQL + ML

## Q1. Which customers are most likely to leave, and why?

The model scored all 6,000 customers. **600 are Critical risk** (avg. churn probability 83%) and **1,199 are High risk** (68% avg.) -- together 30% of the customer base, and the priority list for retention outreach.

**Most common #1 risk factor among Critical-risk customers:**

- Tenure: 463 customers (77% of Critical tier)
- Fiber Internet Without Tech Support: 80 customers (13% of Critical tier)
- Number of Complaints: 33 customers (6% of Critical tier)
- Senior Citizen: 10 customers (2% of Critical tier)
- Monthly Charges: 7 customers (1% of Critical tier)

**Example — five actual highest-risk customers and why the model flagged them:**

| Customer | Churn Prob. | Contract | Tenure | Monthly $ | Top Risk Factors |
|---|---|---|---|---|---|
| CUST-00776 | 96% | Month-to-month | 1 mo | $78 | Tenure; Fiber Internet Without Tech Support; Senior Citizen |
| CUST-04217 | 96% | Month-to-month | 2 mo | $100 | Tenure; Number of Complaints; Senior Citizen |
| CUST-02318 | 96% | Month-to-month | 4 mo | $111 | Tenure; Fiber Internet Without Tech Support; Monthly Charges |
| CUST-05518 | 95% | Month-to-month | 2 mo | $96 | Tenure; Fiber Internet Without Tech Support; Pays by Electronic Check |
| CUST-00790 | 94% | Month-to-month | 4 mo | $97 | Tenure; Fiber Internet Without Tech Support; Senior Citizen |

Full prioritized list: `reports/high_risk_customers_top50.csv` (or the complete scored base in `reports/customer_risk_scores.csv`).

## Q2. What characteristics are associated with churn?

Both the SQL breakdowns (raw churn rates) and the ML models (Logistic Regression coefficients, Random Forest importances) agree on the same top drivers -- that agreement across independent methods is what makes these findings trustworthy rather than a modeling artifact:

1. **Contract type** — the single strongest driver. Month-to-month customers churn at **28.1%** vs. **7.1%** for Two-year contracts (4.0x higher). Confirmed by both models: it's the #1 Logistic Regression coefficient and #1 Random Forest importance.

2. **Tenure** — churn falls steadily the longer a customer stays: 31.6% in the first 6 months down to 2.8% after 49+ months. The first 6-12 months are the highest-risk window for any customer.

3. **Fiber internet without tech support** — this specific combination churns at **26.0%**, the highest of any service combination in the dataset. Tech support and online security, on their own, are both associated with materially *lower* churn (negative coefficients in the model) -- they look like retention levers, not just correlates.

4. **Payment method** — Electronic check customers churn at **25.7%**, clearly the highest of any payment method, vs. 16.2% for credit card. This is a known real-world churn pattern (electronic check is disproportionately used by month-to-month, less-engaged customers) and shows up as a significant driver in both models.

5. **Monthly charges** — a smaller but real effect: churn rises from the lowest to highest charge bands, but it's a weaker driver than contract type or tenure once those are accounted for (smaller coefficient magnitude in the Logistic Regression).

## Q3. Which model should the business deploy?

|                                             |   Accuracy |   Precision |   Recall |     F1 |   ROC-AUC |
|:--------------------------------------------|-----------:|------------:|---------:|-------:|----------:|
| Logistic Regression                         |     0.7058 |      0.383  |   0.7708 | 0.5118 |    0.7914 |
| Random Forest                               |     0.6975 |      0.3642 |   0.6875 | 0.4762 |    0.7755 |
| Gradient Boosting (HGB, XGBoost-equivalent) |     0.71   |      0.3726 |   0.6583 | 0.4759 |    0.7548 |

**Logistic Regression** has the highest ROC-AUC (0.791) and is used for the customer risk scores. It also has the advantage of being directly interpretable (coefficients), which is why it also powers the per-customer 'top risk factors' explanations above -- for a churn model, being able to tell an account manager *why* a customer is flagged is often as important as the prediction itself.

## Q4. Retention recommendations

Translating the drivers above into concrete, prioritized actions:

1. **Contract conversion offers for month-to-month customers in months 1-6.** This is where risk is highest and where a discount to move to a 1-year contract has the largest expected payoff -- it directly targets the strongest churn driver in the data.
2. **Proactively bundle free/discounted Tech Support with new Fiber signups.** The 'fiber without support' combination is both a large customer segment and the highest-churn service combination found -- this is a targeted product fix, not just a marketing offer.
3. **Review the Electronic Check payment experience**, or incentivize a switch to autopay/credit card (e.g., small bill credit) -- payment friction is compounding with the contract-type effect.
4. **Immediate outreach to the 600 Critical-risk customers** (`reports/high_risk_customers_top50.csv` for the top 50 by revenue-at-risk), using the per-customer top risk factors to personalize the save offer instead of a generic discount.
5. **Monitor, don't just predict once** — retrain the model periodically (e.g., quarterly) as contract mix, pricing, and support processes change; churn drivers drift over time.
