import pandas as pd

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Keep only orders that have delivery info (otherwise we can't label "late")
    df = df.dropna(subset=["order_delivered_customer_date", "order_estimated_delivery_date"])

    # Target: late vs on-time
    df["is_late"] = (df["order_delivered_customer_date"] > df["order_estimated_delivery_date"]).astype(int)

    # Time-based features
    df["purchase_dow"] = df["order_purchase_timestamp"].dt.dayofweek
    df["purchase_month"] = df["order_purchase_timestamp"].dt.month

    # Delivery duration (hours)
    df["delivery_hours"] = (
        df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600.0

    # Fill items_count if missing (some orders may not join cleanly)
    df["items_count"] = df["items_count"].fillna(1)

    # Keep final columns (simple + ATS-friendly)
    keep = [
        "is_late",
        "customer_state",
        "items_count",
        "purchase_dow",
        "purchase_month",
        "delivery_hours",
    ]
    return df[keep]
