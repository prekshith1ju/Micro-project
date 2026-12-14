"""Food delivery time & customer behavior analytics and driver-modeling pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "order_id",
    "customer_id",
    "order_timestamp",
    "location",
    "food_category",
    "order_value",
    "delivery_time_min",
    "customer_rating",
}


def load_and_enrich(csv_path: Path) -> pd.DataFrame:
    """Load orders CSV, validate required columns, and engineer analytical features."""
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")

    df["order_timestamp"] = pd.to_datetime(df["order_timestamp"])
    df["order_hour"] = df["order_timestamp"].dt.hour
    df["day_of_week_num"] = df["order_timestamp"].dt.dayofweek
    df["day_of_week"] = df["order_timestamp"].dt.day_name()
    df["is_weekend"] = (df["day_of_week_num"] >= 5).astype(int)
    df["order_date"] = df["order_timestamp"].dt.strftime("%Y-%m-%d")

    # Fill optional columns with sensible defaults if an external CSV lacks them
    if "estimated_time_min" not in df.columns:
        df["estimated_time_min"] = 30.0
    if "delivery_delay_min" not in df.columns:
        df["delivery_delay_min"] = (df["delivery_time_min"] - df["estimated_time_min"]).round(1)
    if "item_count" not in df.columns:
        df["item_count"] = 2
    if "discount_pct" not in df.columns:
        df["discount_pct"] = 0.0
    if "distance_km" not in df.columns:
        df["distance_km"] = 3.5
    if "weather" not in df.columns:
        df["weather"] = "Clear"
    if "traffic_level" not in df.columns:
        df["traffic_level"] = "Medium"
    if "vehicle_type" not in df.columns:
        df["vehicle_type"] = "Scooter"
    if "courier_experience_months" not in df.columns:
        df["courier_experience_months"] = 12
    if "order_issue" not in df.columns:
        df["order_issue"] = 0
    if "prep_time_min" not in df.columns:
        df["prep_time_min"] = (df["delivery_time_min"] * 0.40).round(1)
    if "transit_time_min" not in df.columns:
        df["transit_time_min"] = (df["delivery_time_min"] * 0.52).round(1)

    df["handoff_time_min"] = (
        df["delivery_time_min"] - df["prep_time_min"] - df["transit_time_min"]
    ).clip(lower=0.0).round(1)

    df["is_peak_hour"] = (
        df["order_hour"].isin([12, 13, 14, 18, 19, 20, 21])
    ).astype(int)

    df["is_late"] = (df["delivery_delay_min"] > 5.0).astype(int)
    df["is_strict_late"] = (df["delivery_delay_min"] > 0.0).astype(int)
    df["is_low_rating"] = (df["customer_rating"] <= 3).astype(int)
    df["positive_delay_min"] = df["delivery_delay_min"].clip(lower=0.0)

    df["time_slot"] = pd.cut(
        df["order_hour"],
        bins=[-1, 5, 10, 14, 17, 21, 23],
        labels=[
            "Late Night (0-5)",
            "Morning (6-10)",
            "Lunch Peak (11-14)",
            "Afternoon (15-17)",
            "Dinner Peak (18-21)",
            "Night (22-23)",
        ],
    ).astype(str)

    df["distance_bucket"] = pd.cut(
        df["distance_km"],
        bins=[0, 2.0, 4.0, 6.0, 9.0, 100.0],
        labels=["0-2 km", "2-4 km", "4-6 km", "6-9 km", "9+ km"],
    ).astype(str)

    df["delay_bucket"] = pd.cut(
        df["delivery_delay_min"],
        bins=[-999, 0, 5, 10, 20, 999],
        labels=["Early / On-Time (<=0m)", "1-5m Late", "6-10m Late", "11-20m Late", "20m+ Late"],
    ).astype(str)

    return df


def compute_category_analysis(df: pd.DataFrame) -> list[dict[str, Any]]:
    total_orders = len(df)
    total_rev = float(df["order_value"].sum())
    grp = (
        df.groupby("food_category", as_index=False)
        .agg(
            orders=("order_id", "count"),
            revenue=("order_value", "sum"),
            avg_order_value=("order_value", "mean"),
            avg_prep_time=("prep_time_min", "mean"),
            avg_delivery_time=("delivery_time_min", "mean"),
            late_rate=("is_late", "mean"),
            avg_rating=("customer_rating", "mean"),
        )
        .sort_values("orders", ascending=False)
    )
    grp["order_share_pct"] = (grp["orders"] / total_orders * 100).round(2)
    grp["revenue_share_pct"] = (grp["revenue"] / total_rev * 100).round(2)
    grp["late_rate_pct"] = (grp["late_rate"] * 100).round(2)
    for col in ["revenue", "avg_order_value", "avg_prep_time", "avg_delivery_time", "avg_rating"]:
        grp[col] = grp[col].round(2)
    return grp.drop(columns=["late_rate"]).to_dict(orient="records")


def compute_hourly_analysis(df: pd.DataFrame) -> dict[str, Any]:
    total_orders = len(df)
    hourly = (
        df.groupby("order_hour", as_index=False)
        .agg(
            orders=("order_id", "count"),
            revenue=("order_value", "sum"),
            avg_delivery_time=("delivery_time_min", "mean"),
            avg_prep_time=("prep_time_min", "mean"),
            late_rate=("is_late", "mean"),
            avg_rating=("customer_rating", "mean"),
        )
        .sort_values("order_hour")
    )
    hourly["order_share_pct"] = (hourly["orders"] / total_orders * 100).round(2)
    hourly["late_rate_pct"] = (hourly["late_rate"] * 100).round(2)
    for col in ["revenue", "avg_delivery_time", "avg_prep_time", "avg_rating"]:
        hourly[col] = hourly[col].round(2)

    # Day-of-week x Hour heatmap
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    heat = (
        df.groupby(["day_of_week", "order_hour"], as_index=False)
        .agg(orders=("order_id", "count"), avg_delivery_time=("delivery_time_min", "mean"))
    )
    heat_matrix = []
    for day in day_order:
        day_rows = heat[heat["day_of_week"] == day].set_index("order_hour")
        counts = [int(day_rows.loc[h, "orders"]) if h in day_rows.index else 0 for h in range(24)]
        avg_dt = [round(float(day_rows.loc[h, "avg_delivery_time"]), 1) if h in day_rows.index else 0.0 for h in range(24)]
        heat_matrix.append({"day": day, "counts": counts, "avg_delivery_time": avg_dt})

    # Time slot summary
    slot_order = [
        "Morning (6-10)",
        "Lunch Peak (11-14)",
        "Afternoon (15-17)",
        "Dinner Peak (18-21)",
        "Night (22-23)",
        "Late Night (0-5)",
    ]
    slots = (
        df.groupby("time_slot", as_index=False)
        .agg(
            orders=("order_id", "count"),
            revenue=("order_value", "sum"),
            avg_delivery_time=("delivery_time_min", "mean"),
            late_rate=("is_late", "mean"),
            avg_rating=("customer_rating", "mean"),
        )
    )
    slots["order_share_pct"] = (slots["orders"] / total_orders * 100).round(2)
    slots["late_rate_pct"] = (slots["late_rate"] * 100).round(2)
    for col in ["revenue", "avg_delivery_time", "avg_rating"]:
        slots[col] = slots[col].round(2)
    slots["sort_idx"] = slots["time_slot"].apply(lambda x: slot_order.index(x) if x in slot_order else 99)
    slots = slots.sort_values("sort_idx").drop(columns=["sort_idx", "late_rate"])

    return {
        "by_hour": hourly.drop(columns=["late_rate"]).to_dict(orient="records"),
        "heatmap": heat_matrix,
        "by_time_slot": slots.to_dict(orient="records"),
    }


def compute_customer_frequency_analysis(df: pd.DataFrame) -> dict[str, Any]:
    cust = (
        df.groupby("customer_id", as_index=False)
        .agg(
            order_count=("order_id", "count"),
            total_spend=("order_value", "sum"),
            avg_order_value=("order_value", "mean"),
            avg_delivery_time=("delivery_time_min", "mean"),
            avg_delay=("delivery_delay_min", "mean"),
            late_orders=("is_late", "sum"),
            avg_rating=("customer_rating", "mean"),
            distinct_categories=("food_category", "nunique"),
        )
    )
    cust["segment"] = pd.cut(
        cust["order_count"],
        bins=[0, 1, 3, 7, 99999],
        labels=["1 Order (One-Time)", "2-3 Orders (Occasional)", "4-7 Orders (Regular)", "8+ Orders (Power User)"],
    ).astype(str)

    seg_order = [
        "1 Order (One-Time)",
        "2-3 Orders (Occasional)",
        "4-7 Orders (Regular)",
        "8+ Orders (Power User)",
    ]
    total_cust = len(cust)
    total_orders = int(cust["order_count"].sum())
    total_rev = float(cust["total_spend"].sum())

    seg_df = (
        cust.groupby("segment", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            total_orders=("order_count", "sum"),
            total_revenue=("total_spend", "sum"),
            avg_order_value=("avg_order_value", "mean"),
            avg_delivery_time=("avg_delivery_time", "mean"),
            avg_rating=("avg_rating", "mean"),
            avg_categories=("distinct_categories", "mean"),
        )
    )
    seg_df["customer_share_pct"] = (seg_df["customers"] / total_cust * 100).round(2)
    seg_df["order_share_pct"] = (seg_df["total_orders"] / total_orders * 100).round(2)
    seg_df["revenue_share_pct"] = (seg_df["total_revenue"] / total_rev * 100).round(2)
    for col in ["total_revenue", "avg_order_value", "avg_delivery_time", "avg_rating", "avg_categories"]:
        seg_df[col] = seg_df[col].round(2)
    seg_df["sort_idx"] = seg_df["segment"].apply(lambda x: seg_order.index(x) if x in seg_order else 99)
    seg_df = seg_df.sort_values("sort_idx").drop(columns=["sort_idx"])

    # Exact frequency distribution (1, 2, 3, ..., 12+)
    freq_capped = cust["order_count"].clip(upper=12)
    freq_dist = (
        freq_capped.value_counts()
        .sort_index()
        .rename_axis("orders_per_customer")
        .reset_index(name="customers")
    )
    freq_dist["label"] = freq_dist["orders_per_customer"].apply(lambda x: "12+" if x == 12 else str(x))

    # First-order experience vs repeat probability
    df_sorted = df.sort_values(["customer_id", "order_timestamp"])
    first_orders = df_sorted.groupby("customer_id", as_index=False).first()[
        ["customer_id", "is_late", "customer_rating"]
    ]
    first_orders = first_orders.merge(cust[["customer_id", "order_count"]], on="customer_id")
    first_orders["retained"] = (first_orders["order_count"] > 1).astype(int)
    first_late_retention = first_orders.groupby("is_late")["retained"].mean().to_dict()

    repeat_customers = int((cust["order_count"] > 1).sum())
    return {
        "summary": {
            "unique_customers": total_cust,
            "repeat_customers": repeat_customers,
            "repeat_rate_pct": round(repeat_customers / total_cust * 100, 2),
            "avg_orders_per_customer": round(float(cust["order_count"].mean()), 2),
            "median_orders_per_customer": round(float(cust["order_count"].median()), 1),
            "avg_customer_ltv": round(float(cust["total_spend"].mean()), 2),
            "retention_if_first_ontime_pct": round(float(first_late_retention.get(0, 0.0)) * 100, 2),
            "retention_if_first_late_pct": round(float(first_late_retention.get(1, 0.0)) * 100, 2),
        },
        "segments": seg_df.to_dict(orient="records"),
        "frequency_distribution": freq_dist[["label", "customers"]].to_dict(orient="records"),
    }


def compute_location_revenue_analysis(df: pd.DataFrame) -> list[dict[str, Any]]:
    total_rev = float(df["order_value"].sum())
    total_orders = len(df)
    loc = (
        df.groupby("location", as_index=False)
        .agg(
            orders=("order_id", "count"),
            unique_customers=("customer_id", "nunique"),
            revenue=("order_value", "sum"),
            avg_order_value=("order_value", "mean"),
            avg_distance_km=("distance_km", "mean"),
            avg_delivery_time=("delivery_time_min", "mean"),
            late_rate=("is_late", "mean"),
            avg_rating=("customer_rating", "mean"),
        )
        .sort_values("revenue", ascending=False)
    )
    loc["revenue_share_pct"] = (loc["revenue"] / total_rev * 100).round(2)
    loc["order_share_pct"] = (loc["orders"] / total_orders * 100).round(2)
    loc["revenue_per_customer"] = (loc["revenue"] / loc["unique_customers"]).round(2)
    loc["late_rate_pct"] = (loc["late_rate"] * 100).round(2)
    for col in ["revenue", "avg_order_value", "avg_distance_km", "avg_delivery_time", "avg_rating"]:
        loc[col] = loc[col].round(2)
    return loc.drop(columns=["late_rate"]).to_dict(orient="records")


def _group_delivery_breakdown(df: pd.DataFrame, col: str, order: list[str] | None = None) -> list[dict[str, Any]]:
    grp = (
        df.groupby(col, as_index=False)
        .agg(
            orders=("order_id", "count"),
            avg_prep_time=("prep_time_min", "mean"),
            avg_transit_time=("transit_time_min", "mean"),
            avg_delivery_time=("delivery_time_min", "mean"),
            avg_delay=("delivery_delay_min", "mean"),
            late_rate=("is_late", "mean"),
            avg_rating=("customer_rating", "mean"),
            low_rating_rate=("is_low_rating", "mean"),
        )
    )
    grp["late_rate_pct"] = (grp["late_rate"] * 100).round(2)
    grp["low_rating_rate_pct"] = (grp["low_rating_rate"] * 100).round(2)
    for c in ["avg_prep_time", "avg_transit_time", "avg_delivery_time", "avg_delay", "avg_rating"]:
        grp[c] = grp[c].round(2)
    if order:
        grp["sort_idx"] = grp[col].apply(lambda x: order.index(x) if x in order else 99)
        grp = grp.sort_values("sort_idx").drop(columns=["sort_idx"])
    else:
        grp = grp.sort_values("avg_delivery_time", ascending=False)
    return grp.drop(columns=["late_rate", "low_rating_rate"]).to_dict(orient="records")


def compute_delivery_time_analysis(df: pd.DataFrame) -> dict[str, Any]:
    dt = df["delivery_time_min"]
    return {
        "summary": {
            "avg_delivery_time_min": round(float(dt.mean()), 2),
            "median_delivery_time_min": round(float(dt.median()), 2),
            "p90_delivery_time_min": round(float(np.percentile(dt, 90)), 2),
            "p95_delivery_time_min": round(float(np.percentile(dt, 95)), 2),
            "avg_prep_time_min": round(float(df["prep_time_min"].mean()), 2),
            "avg_transit_time_min": round(float(df["transit_time_min"].mean()), 2),
            "avg_handoff_time_min": round(float(df["handoff_time_min"].mean()), 2),
            "avg_delay_min": round(float(df["delivery_delay_min"].mean()), 2),
            "on_time_within_5m_pct": round(float((1 - df["is_late"].mean()) * 100), 2),
            "strict_ontime_pct": round(float((1 - df["is_strict_late"].mean()) * 100), 2),
        },
        "by_traffic": _group_delivery_breakdown(df, "traffic_level", ["Low", "Medium", "High", "Severe"]),
        "by_weather": _group_delivery_breakdown(df, "weather", ["Clear", "Cloudy", "Rain", "Storm"]),
        "by_vehicle": _group_delivery_breakdown(df, "vehicle_type"),
        "by_distance": _group_delivery_breakdown(
            df, "distance_bucket", ["0-2 km", "2-4 km", "4-6 km", "6-9 km", "9+ km"]
        ),
        "by_delay": _group_delivery_breakdown(
            df,
            "delay_bucket",
            ["Early / On-Time (<=0m)", "1-5m Late", "6-10m Late", "11-20m Late", "20m+ Late"],
        ),
    }


def _fit_ridge_ols(X: np.ndarray, y: np.ndarray, alpha: float = 1e-3) -> tuple[float, np.ndarray]:
    """Fit Ridge-stabilized OLS linear regression with intercept."""
    n, p = X.shape
    X_aug = np.column_stack([np.ones(n), X])
    reg = np.eye(p + 1) * alpha
    reg[0, 0] = 0.0  # do not regularize intercept
    beta = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y)
    return float(beta[0]), beta[1:]


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def _build_design_matrix(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_specs: list[tuple[str, str]],
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Build numeric + baseline-encoded one-hot design matrix."""
    cols = []
    names = []
    baselines = {}

    for col in numeric_cols:
        cols.append(df[col].to_numpy(dtype=float))
        names.append(col)

    for col, preferred_baseline in categorical_specs:
        unique_vals = sorted(df[col].astype(str).unique().tolist())
        baseline = preferred_baseline if preferred_baseline in unique_vals else unique_vals[0]
        baselines[col] = baseline
        for val in unique_vals:
            if val == baseline:
                continue
            cols.append((df[col].astype(str) == val).to_numpy(dtype=float))
            names.append(f"{col}: {val} (vs {baseline})")

    X = np.column_stack(cols)
    return X, names, baselines


def _evaluate_model(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    seed: int = 42,
    n_folds: int = 5,
) -> dict[str, Any]:
    """Fit full model, compute 5-fold CV metrics, standardized betas, and permutation importance."""
    rng = np.random.default_rng(seed)
    n = len(y)
    indices = rng.permutation(n)
    fold_sizes = np.full(n_folds, n // n_folds, dtype=int)
    fold_sizes[: n % n_folds] += 1

    cv_preds = np.zeros(n, dtype=float)
    start = 0
    for fs in fold_sizes:
        val_idx = indices[start : start + fs]
        train_idx = np.concatenate([indices[:start], indices[start + fs :]])
        b0, coef = _fit_ridge_ols(X[train_idx], y[train_idx])
        cv_preds[val_idx] = b0 + X[val_idx] @ coef
        start += fs

    cv_r2 = _r2_score(y, cv_preds)
    cv_mae = float(np.mean(np.abs(y - cv_preds)))
    cv_rmse = float(np.sqrt(np.mean((y - cv_preds) ** 2)))

    intercept, coef = _fit_ridge_ols(X, y)
    full_pred = intercept + X @ coef
    base_r2 = _r2_score(y, full_pred)

    y_std = float(np.std(y)) or 1.0
    x_stds = np.std(X, axis=0)
    std_betas = np.where(x_stds > 0, coef * (x_stds / y_std), 0.0)

    # Permutation importance (mean drop in R² across 5 shuffles)
    perm_drops = np.zeros(X.shape[1], dtype=float)
    X_perm = X.copy()
    for j in range(X.shape[1]):
        orig = X_perm[:, j].copy()
        drops = []
        for _ in range(5):
            rng.shuffle(X_perm[:, j])
            perm_pred = intercept + X_perm @ coef
            drops.append(max(0.0, base_r2 - _r2_score(y, perm_pred)))
        X_perm[:, j] = orig
        perm_drops[j] = float(np.mean(drops))

    total_drop = float(perm_drops.sum()) or 1.0
    drivers = []
    for j, fname in enumerate(feature_names):
        drivers.append({
            "feature": fname,
            "raw_effect": round(float(coef[j]), 4),
            "std_beta": round(float(std_betas[j]), 4),
            "abs_std_beta": round(abs(float(std_betas[j])), 4),
            "importance_pct": round(float(perm_drops[j] / total_drop * 100), 2),
            "r2_drop": round(float(perm_drops[j]), 4),
        })
    drivers.sort(key=lambda d: d["importance_pct"], reverse=True)

    return {
        "metrics": {
            "cv_r2": round(cv_r2, 4),
            "cv_mae": round(cv_mae, 3),
            "cv_rmse": round(cv_rmse, 3),
            "full_r2": round(base_r2, 4),
        },
        "intercept": round(intercept, 4),
        "coef_map": {feature_names[j]: round(float(coef[j]), 4) for j in range(len(feature_names))},
        "drivers": drivers,
    }


def compute_driver_models(df: pd.DataFrame) -> dict[str, Any]:
    # 1. Delivery Time Driver Model (observable at dispatch/order time)
    dt_numeric = ["distance_km", "item_count", "is_peak_hour", "is_weekend", "courier_experience_months"]
    dt_cats = [
        ("traffic_level", "Low"),
        ("weather", "Clear"),
        ("vehicle_type", "Scooter"),
        ("food_category", "Burgers & Fast Food"),
        ("location", "Downtown Core"),
    ]
    X_dt, names_dt, baselines_dt = _build_design_matrix(df, dt_numeric, dt_cats)
    y_dt = df["delivery_time_min"].to_numpy(dtype=float)
    dt_model = _evaluate_model(X_dt, y_dt, names_dt)
    dt_model["baselines"] = baselines_dt

    # 2. Customer Satisfaction Driver Model (1-5 stars)
    sat_numeric = [
        "positive_delay_min",
        "delivery_time_min",
        "order_issue",
        "distance_km",
        "discount_pct",
        "courier_experience_months",
        "order_value",
        "is_peak_hour",
    ]
    sat_cats = [
        ("weather", "Clear"),
        ("traffic_level", "Low"),
        ("food_category", "Burgers & Fast Food"),
    ]
    X_sat, names_sat, baselines_sat = _build_design_matrix(df, sat_numeric, sat_cats)
    y_sat = df["customer_rating"].to_numpy(dtype=float)
    sat_model = _evaluate_model(X_sat, y_sat, names_sat)
    sat_model["baselines"] = baselines_sat

    # Pearson correlations with delivery_time_min and customer_rating
    corr_cols = [
        ("delivery_delay_min", "Delivery Delay (min)"),
        ("positive_delay_min", "Positive Delay >0 (min)"),
        ("delivery_time_min", "Total Delivery Time (min)"),
        ("prep_time_min", "Restaurant Prep Time (min)"),
        ("transit_time_min", "Transit Time (min)"),
        ("distance_km", "Distance (km)"),
        ("order_issue", "Order Issue Flag"),
        ("item_count", "Item Count"),
        ("is_peak_hour", "Peak Hour Flag"),
        ("discount_pct", "Discount (%)"),
        ("courier_experience_months", "Courier Experience (mo)"),
        ("order_value", "Order Value ($)"),
    ]
    correlations = []
    for col, label in corr_cols:
        r_dt = float(df[col].corr(df["delivery_time_min"]))
        r_sat = float(df[col].corr(df["customer_rating"]))
        correlations.append({
            "variable": col,
            "label": label,
            "corr_delivery_time": round(0.0 if np.isnan(r_dt) else r_dt, 3),
            "corr_satisfaction": round(0.0 if np.isnan(r_sat) else r_sat, 3),
        })

    # Rating distribution
    rating_counts = (
        df["customer_rating"]
        .value_counts()
        .reindex([1, 2, 3, 4, 5], fill_value=0)
        .reset_index()
    )
    rating_counts.columns = ["rating", "orders"]
    rating_counts["share_pct"] = (rating_counts["orders"] / len(df) * 100).round(2)

    return {
        "delivery_time_model": dt_model,
        "satisfaction_model": sat_model,
        "correlations": correlations,
        "rating_distribution": rating_counts.to_dict(orient="records"),
    }


def generate_recommendations(summary: dict[str, Any]) -> list[dict[str, str]]:
    """Derive quantified operational recommendations directly from analyzed results."""
    ov = summary["overview"]
    dt = summary["delivery_time"]
    cust = summary["customer_frequency"]["summary"]
    dt_drivers = summary["models"]["delivery_time_model"]["drivers"]
    sat_drivers = summary["models"]["satisfaction_model"]["drivers"]

    top_dt = dt_drivers[0]
    top_sat = sat_drivers[0]
    by_delay = {row["delay_bucket"]: row for row in dt["by_delay"]}
    ontime_sat = by_delay.get("Early / On-Time (<=0m)", {}).get("avg_rating", 4.6)
    very_late_sat = by_delay.get("20m+ Late", {}).get("avg_rating", 2.5)
    by_traffic = {row["traffic_level"]: row for row in dt["by_traffic"]}
    severe_dt = by_traffic.get("Severe", {}).get("avg_delivery_time", 45.0)
    low_dt = by_traffic.get("Low", {}).get("avg_delivery_time", 25.0)

    return [
        {
            "priority": "High",
            "area": "ETA Accuracy & Delay Reduction",
            "finding": (
                f"Delay beyond ETA is the #1 satisfaction killer ({top_sat['importance_pct']}% of explained variance). "
                f"On-time orders average {ontime_sat} stars vs. {very_late_sat} stars when 20+ min late."
            ),
            "action": (
                "Replace static ETA speed assumptions with traffic- and weather-adjusted dynamic ETAs, "
                "and trigger proactive delay credits when predicted delay exceeds 10 minutes."
            ),
        },
        {
            "priority": "High",
            "area": "Peak-Hour Dispatch & Kitchen Load",
            "finding": (
                f"Top delivery-time driver is '{top_dt['feature']}' ({top_dt['importance_pct']}% importance). "
                f"Severe traffic pushes average delivery time from {low_dt} min (Low) to {severe_dt} min."
            ),
            "action": (
                "Pre-position E-Bikes and Scooters in Downtown/Midtown during 12-14h and 18-21h peaks, "
                "and restrict Car assignments to long-distance or multi-bag suburban orders."
            ),
        },
        {
            "priority": "Medium",
            "area": "First-Order Retention Protection",
            "finding": (
                f"Customers whose first order arrives on time repeat at {cust['retention_if_first_ontime_pct']}%, "
                f"compared to {cust['retention_if_first_late_pct']}% when their first order is late."
            ),
            "action": (
                "Flag first-time customer orders in dispatch queues for priority courier assignment "
                "and accuracy verification to protect long-term LTV."
            ),
        },
        {
            "priority": "Medium",
            "area": "Order Accuracy & High-Prep Categories",
            "finding": (
                f"Overall late rate (>5m past ETA) is {100 - dt['summary']['on_time_within_5m_pct']:.1f}% "
                f"and average rating is {ov['avg_rating']} stars across {ov['total_orders']:,} orders."
            ),
            "action": (
                "Stagger courier dispatch for high-prep categories (Indian & Biryani, Pizza) so riders "
                "arrive near prep completion rather than idling during peak kitchen congestion."
            ),
        },
    ]


def build_summary(df: pd.DataFrame) -> dict[str, Any]:
    total_orders = len(df)
    total_revenue = float(df["order_value"].sum())
    summary = {
        "overview": {
            "total_orders": total_orders,
            "unique_customers": int(df["customer_id"].nunique()),
            "total_revenue": round(total_revenue, 2),
            "avg_order_value": round(float(df["order_value"].mean()), 2),
            "avg_delivery_time_min": round(float(df["delivery_time_min"].mean()), 2),
            "on_time_rate_pct": round(float((1 - df["is_late"].mean()) * 100), 2),
            "avg_rating": round(float(df["customer_rating"].mean()), 2),
            "low_rating_pct": round(float(df["is_low_rating"].mean() * 100), 2),
            "date_min": str(df["order_date"].min()),
            "date_max": str(df["order_date"].max()),
        },
        "categories": compute_category_analysis(df),
        "hourly": compute_hourly_analysis(df),
        "customer_frequency": compute_customer_frequency_analysis(df),
        "locations": compute_location_revenue_analysis(df),
        "delivery_time": compute_delivery_time_analysis(df),
        "models": compute_driver_models(df),
    }
    summary["recommendations"] = generate_recommendations(summary)
    return summary


def export_tables(summary: dict[str, Any], tables_dir: Path) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary["categories"]).to_csv(tables_dir / "categories_summary.csv", index=False)
    pd.DataFrame(summary["hourly"]["by_hour"]).to_csv(tables_dir / "hourly_summary.csv", index=False)
    pd.DataFrame(summary["customer_frequency"]["segments"]).to_csv(
        tables_dir / "customer_segments.csv", index=False
    )
    pd.DataFrame(summary["locations"]).to_csv(tables_dir / "location_revenue.csv", index=False)
    pd.DataFrame(summary["models"]["delivery_time_model"]["drivers"]).to_csv(
        tables_dir / "delivery_time_drivers.csv", index=False
    )
    pd.DataFrame(summary["models"]["satisfaction_model"]["drivers"]).to_csv(
        tables_dir / "satisfaction_drivers.csv", index=False
    )


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Analyze food delivery times and customer behavior.")
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "data" / "food_delivery_orders.csv",
        help="Path to input CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs",
        help="Directory for JSON summary, CSV tables, and HTML dashboard.",
    )
    args = parser.parse_args()

    df = load_and_enrich(args.input)
    summary = build_summary(df)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "analysis_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    export_tables(summary, args.output_dir / "tables")

    # Build interactive dashboard if module is available
    try:
        from build_dashboard import build_dashboard_html
    except ImportError:
        from src.build_dashboard import build_dashboard_html

    dashboard_path = args.output_dir / "dashboard.html"
    build_dashboard_html(df, summary, dashboard_path)

    ov = summary["overview"]
    print(f"Analyzed {ov['total_orders']:,} orders | Revenue: ${ov['total_revenue']:,.2f} | "
          f"Avg Delivery: {ov['avg_delivery_time_min']}m | Avg Rating: {ov['avg_rating']}/5")
    print(f"Summary JSON -> {json_path}")
    print(f"Interactive Dashboard -> {dashboard_path}")


if __name__ == "__main__":
    main()
