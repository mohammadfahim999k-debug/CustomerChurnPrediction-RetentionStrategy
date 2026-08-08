-- =========================================================
-- schema.sql — raw source-system tables (SQLite)
-- Mirrors 4 separate operational systems: CRM, Billing, Product, Support
-- =========================================================

CREATE TABLE customers (
    customer_id     TEXT PRIMARY KEY,
    gender          TEXT,
    senior_citizen  INTEGER,
    partner         TEXT,
    dependents      TEXT,
    signup_date     TEXT
);

CREATE TABLE accounts (
    customer_id       TEXT PRIMARY KEY REFERENCES customers(customer_id),
    contract_type     TEXT,
    payment_method    TEXT,
    paperless_billing TEXT,
    tenure_months     INTEGER,
    monthly_charges   REAL,
    total_charges     TEXT      -- stored as TEXT on purpose: source system exports it
                                  -- with blanks for brand-new customers (needs cleaning)
);

CREATE TABLE services (
    customer_id        TEXT PRIMARY KEY REFERENCES customers(customer_id),
    phone_service       TEXT,
    multiple_lines       TEXT,
    internet_service      TEXT,
    online_security        TEXT,
    online_backup           TEXT,
    device_protection        TEXT,
    tech_support               TEXT,
    streaming_tv                 TEXT,
    streaming_movies               TEXT
);

CREATE TABLE support_interactions (
    customer_id           TEXT PRIMARY KEY REFERENCES customers(customer_id),
    num_support_tickets   INTEGER,
    num_complaints        INTEGER,
    avg_resolution_days   REAL
);

CREATE TABLE churn_labels (
    customer_id  TEXT PRIMARY KEY REFERENCES customers(customer_id),
    churn        INTEGER   -- 1 = churned, 0 = retained
);
