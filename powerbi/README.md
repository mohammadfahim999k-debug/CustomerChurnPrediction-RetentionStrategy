# Power BI Dashboard — Build Guide

`.pbix` is a proprietary binary format that can't be generated outside Power BI
Desktop itself, so this folder gives you everything needed to build the exact
dashboard in about 10 minutes: one clean data file + the DAX measures + the
visual layout. (If you don't have Power BI, `dashboard/dashboard.html` in the
project root is a working equivalent you can open right now in a browser.)

## 1. Import the data

1. Open Power BI Desktop → **Get Data** → **Text/CSV**
2. Select `churn_dashboard_data.csv` (in this folder)
3. Click **Load** (no transforms needed — it's already clean and flat)

## 2. Create these DAX measures

In the Fields pane, right-click the table → **New measure**, and add each of these:

```dax
Total Customers = COUNTROWS(churn_dashboard_data)
```

```dax
Churned Customers = SUM(churn_dashboard_data[churn])
```

```dax
Churn Rate = DIVIDE([Churned Customers], [Total Customers], 0)
```
Format as **Percentage**.

```dax
High Risk Customers =
CALCULATE(
    COUNTROWS(churn_dashboard_data),
    churn_dashboard_data[risk_tier] IN {"Critical", "High"}
)
```

```dax
High Risk Rate = DIVIDE([High Risk Customers], [Total Customers], 0)
```

```dax
Critical Risk Customers =
CALCULATE(COUNTROWS(churn_dashboard_data), churn_dashboard_data[risk_tier] = "Critical")
```

```dax
Avg Churn Probability = AVERAGE(churn_dashboard_data[churn_probability])
```

```dax
Revenue at Risk =
CALCULATE(
    SUM(churn_dashboard_data[monthly_charges]),
    churn_dashboard_data[risk_tier] IN {"Critical", "High"}
)
```
This is the monthly recurring revenue sitting in accounts flagged Critical/High —
a much more business-relevant number than a raw customer count.

## 3. Build the pages / visuals

**Page 1 — Executive Summary**
| Visual | Field(s) |
|---|---|
| Card | `Total Customers` |
| Card | `Churn Rate` |
| Card | `High Risk Customers` |
| Card | `Revenue at Risk` |
| Donut chart | `risk_tier` (legend) × `Total Customers` (values) |
| Line/area chart | `tenure_bucket` (axis, sorted 0-6→49+) × `Churn Rate` (values) |

**Page 2 — Churn Drivers**
| Visual | Field(s) |
|---|---|
| Clustered bar | `contract_type` (axis) × `Churn Rate` (values) — *Churn by Contract* |
| Clustered bar | `tenure_bucket` (axis) × `Churn Rate` (values) — *Churn by Tenure* |
| Clustered bar | `charges_bucket` (axis) × `Churn Rate` (values) — *Churn by Monthly Charges* |
| Clustered bar | `payment_method` (axis) × `Churn Rate` (values) |
| Matrix | rows = `internet_service`, columns = `tech_support`, values = `Churn Rate` |

**Page 3 — High-Risk Customer List**
| Visual | Field(s) |
|---|---|
| Table | `customer_id`, `churn_probability`, `risk_tier`, `contract_type`, `tenure_months`, `monthly_charges`, `top_risk_factors` — sorted descending by `churn_probability`, filtered to `risk_tier` = Critical/High |
| Slicer | `risk_tier` |
| Slicer | `contract_type` |

## 4. Suggested filters/slicers on every page
`contract_type`, `internet_service`, `payment_method`, `tenure_bucket`, `risk_tier` —
add these as slicers so a viewer can drill from "overall churn rate" down to
"churn rate for month-to-month, fiber, electronic-check customers" in a few clicks.

## 5. Color convention used throughout this project
- Churn / risk → red (`#DC2626`)
- Retained / healthy → green (`#16A34A`)
- Neutral volume → blue (`#2563EB`)
Keeping this consistent between the Python charts (`reports/charts/`) and the
Power BI report makes it feel like one coherent product, not two separate outputs.
