-- =========================================================
-- 02_churn_breakdowns.sql
-- Business-facing churn breakdowns -- these power the "Churn by Contract",
-- "Churn by Tenure", "Churn by Monthly Charges" dashboard panels and are
-- run directly against the database (no Python needed for these numbers).
-- =========================================================

-- Overall churn rate
SELECT
    COUNT(*)                                       AS total_customers,
    SUM(churn)                                      AS churned_customers,
    ROUND(100.0 * SUM(churn) / COUNT(*), 2)         AS churn_rate_pct
FROM churn_labels;

-- Churn by contract type
SELECT
    a.contract_type,
    COUNT(*)                                       AS customers,
    SUM(cl.churn)                                   AS churned,
    ROUND(100.0 * SUM(cl.churn) / COUNT(*), 2)      AS churn_rate_pct
FROM accounts a
JOIN churn_labels cl ON cl.customer_id = a.customer_id
GROUP BY a.contract_type
ORDER BY churn_rate_pct DESC;

-- Churn by tenure bucket
SELECT
    CASE
        WHEN a.tenure_months <= 6  THEN '0-6 months'
        WHEN a.tenure_months <= 12 THEN '7-12 months'
        WHEN a.tenure_months <= 24 THEN '13-24 months'
        WHEN a.tenure_months <= 48 THEN '25-48 months'
        ELSE '49+ months'
    END AS tenure_bucket,
    COUNT(*)                                       AS customers,
    SUM(cl.churn)                                   AS churned,
    ROUND(100.0 * SUM(cl.churn) / COUNT(*), 2)      AS churn_rate_pct
FROM accounts a
JOIN churn_labels cl ON cl.customer_id = a.customer_id
GROUP BY tenure_bucket
ORDER BY MIN(a.tenure_months);

-- Churn by monthly charges bucket
SELECT
    CASE
        WHEN a.monthly_charges < 35  THEN 'Under $35'
        WHEN a.monthly_charges < 65  THEN '$35-65'
        WHEN a.monthly_charges < 90  THEN '$65-90'
        ELSE '$90+'
    END AS charges_bucket,
    COUNT(*)                                       AS customers,
    SUM(cl.churn)                                   AS churned,
    ROUND(100.0 * SUM(cl.churn) / COUNT(*), 2)      AS churn_rate_pct
FROM accounts a
JOIN churn_labels cl ON cl.customer_id = a.customer_id
GROUP BY charges_bucket
ORDER BY MIN(a.monthly_charges);

-- Churn by payment method
SELECT
    a.payment_method,
    COUNT(*)                                       AS customers,
    SUM(cl.churn)                                   AS churned,
    ROUND(100.0 * SUM(cl.churn) / COUNT(*), 2)      AS churn_rate_pct
FROM accounts a
JOIN churn_labels cl ON cl.customer_id = a.customer_id
GROUP BY a.payment_method
ORDER BY churn_rate_pct DESC;

-- Churn by internet service + tech support (the "fiber without support" risk pocket)
SELECT
    s.internet_service,
    s.tech_support,
    COUNT(*)                                       AS customers,
    SUM(cl.churn)                                   AS churned,
    ROUND(100.0 * SUM(cl.churn) / COUNT(*), 2)      AS churn_rate_pct
FROM services s
JOIN churn_labels cl ON cl.customer_id = s.customer_id
GROUP BY s.internet_service, s.tech_support
ORDER BY churn_rate_pct DESC;
