-- =========================================================
-- 01_extract_customer_360.sql
-- The "SQL Data Extraction" pipeline stage: joins CRM, Billing, Product,
-- and Support tables into one flat customer-level extract. This is the
-- query scripts/extract_data.py runs to pull data out of the database
-- for the rest of the pipeline (cleaning -> EDA -> features -> ML).
-- =========================================================

SELECT
    c.customer_id,
    c.gender,
    c.senior_citizen,
    c.partner,
    c.dependents,
    c.signup_date,

    a.contract_type,
    a.payment_method,
    a.paperless_billing,
    a.tenure_months,
    a.monthly_charges,
    a.total_charges,

    s.phone_service,
    s.multiple_lines,
    s.internet_service,
    s.online_security,
    s.online_backup,
    s.device_protection,
    s.tech_support,
    s.streaming_tv,
    s.streaming_movies,

    sup.num_support_tickets,
    sup.num_complaints,
    sup.avg_resolution_days,

    cl.churn
FROM customers c
JOIN accounts a               ON a.customer_id = c.customer_id
JOIN services s                ON s.customer_id = c.customer_id
JOIN support_interactions sup   ON sup.customer_id = c.customer_id
JOIN churn_labels cl             ON cl.customer_id = c.customer_id;
