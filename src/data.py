
import pandas as pd
from pathlib import Path


def load_data():
    orders = pd.read_csv("data/raw/orders.csv")
    tickets = pd.read_csv("data/raw/tickets.csv")
    return orders, tickets


def clean_orders(orders):

    orders = orders.copy()

    # Remove duplicate order IDs
    orders = orders.drop_duplicates(
        subset="order_id",
        keep="first"
    )

    # Convert date
    orders["order_date"] = pd.to_datetime(
        orders["order_date"],
        format="%d-%m-%Y",
        errors="coerce"
    )

    # Median imputation
    orders["restaurant_rating"] = (
        orders["restaurant_rating"].fillna(
            orders["restaurant_rating"].median()
        )
    )

    orders["customer_age"] = (
        orders["customer_age"].fillna(
            orders["customer_age"].median()
        )
    )

    # Identify high-value orders using IQR
    q1 = orders["order_value_inr"].quantile(0.25)
    q3 = orders["order_value_inr"].quantile(0.75)

    iqr = q3 - q1
    upper_fence = q3 + (1.5 * iqr)

    orders["is_high_value_order"] = (
        orders["order_value_inr"] > upper_fence
    ).astype(int)

    # Validation
    assert orders["order_id"].is_unique
    assert orders.isnull().sum().sum() == 0

    return orders


def main():

    orders, tickets = load_data()

    cleaned_orders = clean_orders(orders)

    Path("data/processed").mkdir(
        parents=True,
        exist_ok=True
    )

    cleaned_orders.to_csv(
        "data/processed/orders_clean.csv",
        index=False
    )

    tickets.to_csv(
        "data/processed/tickets_clean.csv",
        index=False
    )

    print("Original orders:", orders.shape)
    print("Cleaned orders:", cleaned_orders.shape)

    print(
        "High-value orders:",
        cleaned_orders["is_high_value_order"].sum()
    )

    print(
        "Missing values:",
        cleaned_orders.isnull().sum().sum()
    )

    print("Data cleaning completed!")


if __name__ == "__main__":
    main()
