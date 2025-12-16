# Shipment Delay Risk (Applied ML)

In this project I've built an end-to-end, reproducible ML pipeline to predict whether an order is delivered late
based on operational order data (Olist e-commerce dataset).

## Problem
Predict `is_late` (delivered after estimated delivery date) to support operational visibility and decision-making.

## Data
Uses:
- olist_orders_dataset.csv
- olist_customers_dataset.csv
- olist_order_items_dataset.csv

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/train.py or python .src/train.py
