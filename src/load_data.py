import pandas as pd

def load_data(data_path="data"):
    orders = pd.read_csv(
        f"{data_path}/olist_orders_dataset.csv",
        parse_dates=[
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )

    customers = pd.read_csv(f"{data_path}/olist_customers_dataset.csv")

    items = pd.read_csv(f"{data_path}/olist_order_items_dataset.csv")

    # items per order
    items_agg = (
        items.groupby("order_id")
        .agg(items_count=("order_item_id", "count"))
        .reset_index()
    )

    # merge orders + customers
    df = orders.merge(
        customers[["customer_id", "customer_state"]],
        on="customer_id",
        how="left",
    )

    # merge items
    df = df.merge(items_agg, on="order_id", how="left")

    return df
