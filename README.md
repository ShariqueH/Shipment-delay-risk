# Shipment Delay Risk (Applied ML)

## Project Overview

End-to-end, reproducible machine learning pipeline that predicts whether an order will be delivered late, using
the Olist Brazilian e-commerce dataset. The goal is to give operations teams early visibility into delivery risk
so they can intervene before a shipment breaches its delivery promise — reducing customer complaints and
improving on-time delivery rates.

## Problem

Predict `is_late` — whether an order is delivered after its estimated delivery date — from order, customer, and
item-level operational data.

## Dataset

- **Dataset:** Olist Brazilian E-Commerce Public Dataset (Kaggle)
- **Files used:** `olist_orders_dataset.csv`, `olist_customers_dataset.csv`, `olist_order_items_dataset.csv`

To reproduce:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/train.py
```

1. Download the dataset from Kaggle
2. Place the CSVs in `data/raw/`
3. Run the commands above

## Methodology

- Data preparation: merged the orders, customers, and order-items tables; derived the `is_late` label by
  comparing `order_delivered_customer_date` against `order_estimated_delivery_date`; engineered `purchase_dow`,
  `purchase_month`, `delivery_hours` (purchase-to-delivery duration), and `items_count`; dropped orders missing
  delivery timestamps (can't label them); imputed remaining numeric gaps with the median and categorical gaps
  with the most frequent value, one-hot encoded `customer_state`.
- Model: Logistic Regression (scikit-learn `Pipeline` + `ColumnTransformer`), trained on an 80/20 stratified
  train/test split.
- Target variable: `is_late` (binary classification)
- Evaluation metrics: ROC-AUC and PR-AUC (average precision) — PR-AUC specifically because the target is
  imbalanced (~8% of orders are late), where accuracy alone would be misleading.

## Key Results

- ROC-AUC: **0.948**, PR-AUC: **0.773** on a held-out test set of 19,296 orders (trained on 77,180)
- Late-delivery rate in the data is ~8.1%, so PR-AUC was tracked alongside ROC-AUC to properly reflect
  performance on this imbalanced target rather than relying on accuracy
- Predictive signal comes from delivery duration, purchase timing (day of week / month), item count, and
  customer state

## Future Work

- Add a second, non-linear model (e.g., Random Forest or XGBoost) to benchmark against the Logistic Regression
  baseline
- Incorporate seller-level and geographic features (shipping distance, region)
- Cost-sensitive modeling that weights missed-late-shipment errors more heavily than false alarms
- Real-time scoring pipeline for new orders as they're placed
