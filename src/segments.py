
import os
import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def build_customer_profiles(orders):
    """Convert order-level data into customer-level profiles."""

    aggregation = {
        "order_id": "count",
        "order_value_inr": ["sum", "mean", "median"],
        "items_count": "mean",
        "actual_delivery_min": "mean",
        "delivery_distance_km": "mean",
        "restaurant_rating": "mean",
        "customer_tenure_days": "mean",
        "orders_last_90d": "mean",
        "refund_requested": "mean",
        "is_high_value_order": "mean"
    }

    profiles = orders.groupby("customer_id").agg(aggregation)

    profiles.columns = [
        "order_count",
        "total_spend",
        "avg_order_value",
        "median_order_value",
        "avg_items_count",
        "avg_delivery_min",
        "avg_delivery_distance",
        "avg_restaurant_rating",
        "avg_tenure_days",
        "avg_orders_last_90d",
        "refund_rate",
        "high_value_order_rate"
    ]

    profiles = profiles.reset_index()

    return profiles


def run_segmentation():
    project_dir = "/content/swiggy-care-copilot"

    input_path = os.path.join(
        project_dir, "data/processed/orders_featured.csv"
    )

    output_dir = os.path.join(project_dir, "data/processed")
    model_dir = os.path.join(project_dir, "models")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # Load engineered orders
    orders = pd.read_csv(input_path)

    print("Orders dataset shape:", orders.shape)

    # Build customer profiles
    profiles = build_customer_profiles(orders)

    feature_columns = [
        "order_count",
        "total_spend",
        "avg_order_value",
        "median_order_value",
        "avg_items_count",
        "avg_delivery_min",
        "avg_delivery_distance",
        "avg_restaurant_rating",
        "avg_tenure_days",
        "avg_orders_last_90d",
        "refund_rate",
        "high_value_order_rate"
    ]

    X = profiles[feature_columns].copy()

    # Handle unexpected missing values
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())

    # Reduce skewness in highly skewed numerical features
    log_columns = [
        "order_count",
        "total_spend",
        "avg_order_value",
        "median_order_value",
        "avg_orders_last_90d"
    ]

    X[log_columns] = np.log1p(X[log_columns].clip(lower=0))

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Compare K-Means models
    results = []

    for k in range(2, 7):
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X_scaled)

        score = silhouette_score(X_scaled, labels)

        cluster_sizes = np.bincount(labels)

        results.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette_score": score,
            "min_cluster_size": int(cluster_sizes.min()),
            "min_cluster_pct": round(
                cluster_sizes.min() / len(labels) * 100, 2
            )
        })

        print(
            f"K={k} | "
            f"Inertia={model.inertia_:.2f} | "
            f"Silhouette={score:.4f}"
        )

    results_df = pd.DataFrame(results)

    # Prefer solutions without extremely small clusters.
    # Here, a cluster must contain at least 5% of customers.
    eligible = results_df[
        results_df["min_cluster_pct"] >= 5
    ]

    if eligible.empty:
        raise ValueError(
            "No clustering solution has all clusters at least 5% "
            "of customers. Review the features and cluster profiles."
        )

    best_k = int(
        eligible.loc[
            eligible["silhouette_score"].idxmax(), "k"
        ]
    )

    print("\nSelected number of clusters:", best_k)

    # Train final clustering model
    final_model = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=10
    )

    profiles["segment"] = final_model.fit_predict(X_scaled)

    # Save outputs
    profiles.to_csv(
        os.path.join(output_dir, "customer_segments.csv"),
        index=False
    )

    results_df.to_csv(
        os.path.join(output_dir, "segmentation_metrics.csv"),
        index=False
    )

    joblib.dump(
        scaler,
        os.path.join(model_dir, "segment_scaler.joblib")
    )

    joblib.dump(
        final_model,
        os.path.join(model_dir, "segmenter.joblib")
    )

    # Generate segment profiles
    segment_summary = profiles.groupby("segment").agg({
        "customer_id": "count",
        "order_count": "mean",
        "total_spend": "mean",
        "avg_order_value": "mean",
        "avg_delivery_min": "mean",
        "refund_rate": "mean",
        "high_value_order_rate": "mean"
    }).round(2)

    segment_summary = segment_summary.rename(
        columns={"customer_id": "customer_count"}
    )

    print("\nSegment summary:")
    print(segment_summary)

    segment_summary.to_csv(
        os.path.join(output_dir, "segment_profiles.csv")
    )

    return profiles, results_df, segment_summary


if __name__ == "__main__":
    profiles, results, summary = run_segmentation()
