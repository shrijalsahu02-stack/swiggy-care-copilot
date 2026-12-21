
import pandas as pd
from pathlib import Path


def build_features(orders):

    df = orders.copy()

    # Convert order date
    df["order_date"] = pd.to_datetime(
        df["order_date"],
        errors="coerce"
    )

    # Date-based features
    df["order_month"] = df["order_date"].dt.month

    df["order_dayofweek"] = (
        df["order_date"].dt.dayofweek
    )

    df["is_weekend"] = (
        df["order_dayofweek"] >= 5
    ).astype(int)

    # Delivery delay
    df["delay_min"] = (
        df["actual_delivery_min"]
        - df["promised_eta_min"]
    )

    df["delay_ratio"] = (
        df["delay_min"] / df["promised_eta_min"]
    )

    # Average value per item
    df["value_per_item"] = (
        df["order_value_inr"] / df["items_count"]
    )

    # Distance categories
    df["distance_band"] = pd.cut(
        df["delivery_distance_km"],
        bins=[0, 2, 5, float("inf")],
        labels=["Short", "Medium", "Long"],
        include_lowest=True
    )

    # Membership ordinal encoding
    membership_mapping = {
        "Basic": 0,
        "Silver": 1,
        "Gold": 2
    }

    df["membership_encoded"] = (
        df["membership_level"].map(
            membership_mapping
        )
    )

    # One-hot encoding
    categorical_columns = [
        "city_tier",
        "cuisine_category",
        "payment_mode",
        "weather"
    ]

    df = pd.get_dummies(
        df,
        columns=categorical_columns,
        prefix=categorical_columns,
        dtype=int
    )

    # Validation
    assert df["order_id"].is_unique
    assert df["membership_encoded"].notnull().all()
    assert df["delay_ratio"].notnull().all()

    return df


def main():

    orders = pd.read_csv(
        "data/processed/orders_clean.csv"
    )

    featured_orders = build_features(orders)

    Path("data/processed").mkdir(
        parents=True,
        exist_ok=True
    )

    featured_orders.to_csv(
        "data/processed/orders_featured.csv",
        index=False
    )

    print("Feature engineering completed!")

    print("Original shape:", orders.shape)

    print(
        "Featured dataset shape:",
        featured_orders.shape
    )

    print("\nNew features:")

    new_features = [
        "order_month",
        "order_dayofweek",
        "is_weekend",
        "delay_min",
        "delay_ratio",
        "value_per_item",
        "distance_band",
        "membership_encoded",
        "is_high_value_order"
    ]

    print(featured_orders[new_features].head())

    print("\nSaved: data/processed/orders_featured.csv")


if __name__ == "__main__":
    main()
