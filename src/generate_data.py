"""Synthetic food delivery dataset generator with realistic operational and behavioral drivers."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


LOCATIONS = {
    "Downtown Core": {"weight": 0.22, "base_dist": 2.4, "traffic_bias": 0.35, "aov_mult": 1.15},
    "Midtown Tech Hub": {"weight": 0.19, "base_dist": 3.1, "traffic_bias": 0.25, "aov_mult": 1.20},
    "Westside Suburbs": {"weight": 0.16, "base_dist": 5.6, "traffic_bias": -0.10, "aov_mult": 1.05},
    "University District": {"weight": 0.15, "base_dist": 2.8, "traffic_bias": 0.10, "aov_mult": 0.82},
    "Eastside Residential": {"weight": 0.12, "base_dist": 4.9, "traffic_bias": -0.05, "aov_mult": 0.96},
    "Harborfront": {"weight": 0.09, "base_dist": 4.2, "traffic_bias": 0.05, "aov_mult": 1.18},
    "Northgate Industrial": {"weight": 0.07, "base_dist": 6.4, "traffic_bias": -0.15, "aov_mult": 0.92},
}

CATEGORIES = {
    "Burgers & Fast Food": {"weight": 0.22, "prep_mean": 11.0, "price_mean": 18.5},
    "Pizza & Italian": {"weight": 0.18, "prep_mean": 15.5, "price_mean": 26.0},
    "Asian & Noodles": {"weight": 0.16, "prep_mean": 14.0, "price_mean": 23.5},
    "Indian & Biryani": {"weight": 0.14, "prep_mean": 18.5, "price_mean": 25.0},
    "Healthy & Salads": {"weight": 0.10, "prep_mean": 10.5, "price_mean": 20.5},
    "Mexican & Tacos": {"weight": 0.09, "prep_mean": 12.0, "price_mean": 19.5},
    "Desserts & Bakery": {"weight": 0.06, "prep_mean": 8.0, "price_mean": 14.0},
    "Beverages & Coffee": {"weight": 0.05, "prep_mean": 6.5, "price_mean": 11.5},
}

WEATHER_CONDITIONS = {
    "Clear": {"weight": 0.62, "delay_min": 0.0, "speed_penalty": 1.00},
    "Cloudy": {"weight": 0.18, "delay_min": 1.5, "speed_penalty": 1.05},
    "Rain": {"weight": 0.14, "delay_min": 7.5, "speed_penalty": 1.24},
    "Storm": {"weight": 0.06, "delay_min": 13.5, "speed_penalty": 1.42},
}

VEHICLE_TYPES = {
    "Scooter": {"weight": 0.48, "speed_kmh": 24.0, "traffic_sensitivity": 0.70},
    "E-Bike": {"weight": 0.26, "speed_kmh": 19.5, "traffic_sensitivity": 0.45},
    "Car": {"weight": 0.18, "speed_kmh": 26.0, "traffic_sensitivity": 1.25},
    "Bicycle": {"weight": 0.08, "speed_kmh": 14.5, "traffic_sensitivity": 0.30},
}

# Hourly demand weights (0..23) reflecting breakfast bump, lunch peak (12-14), dinner peak (19-21)
HOUR_WEIGHTS = np.array([
    0.008, 0.005, 0.003, 0.002, 0.002, 0.004,
    0.010, 0.020, 0.032, 0.030, 0.035, 0.068,
    0.105, 0.096, 0.055, 0.036, 0.038, 0.055,
    0.088, 0.118, 0.108, 0.052, 0.022, 0.013,
])
HOUR_WEIGHTS = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()


def _weighted_choice(rng: np.random.Generator, mapping: dict, size: int) -> np.ndarray:
    keys = list(mapping.keys())
    probs = np.array([mapping[k]["weight"] for k in keys], dtype=float)
    probs /= probs.sum()
    return rng.choice(keys, size=size, p=probs)


def generate_dataset(n_orders: int = 12000, n_customers: int = 2600, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic food delivery dataset."""
    rng = np.random.default_rng(seed)

    # Customer pool with latent ordering frequency propensity (Pareto-like heavy-tail)
    customer_ids = np.array([f"CUST-{i:04d}" for i in range(1, n_customers + 1)])
    cust_propensity = rng.gamma(shape=1.15, scale=1.0, size=n_customers)
    cust_probs = cust_propensity / cust_propensity.sum()

    # Assign each customer a home location and favorite category for behavioral consistency
    cust_home_loc = _weighted_choice(rng, LOCATIONS, n_customers)
    cust_fav_cat = _weighted_choice(rng, CATEGORIES, n_customers)
    cust_idx = rng.choice(n_customers, size=n_orders, p=cust_probs)
    order_customer_ids = customer_ids[cust_idx]

    # Locations: 82% from customer's home location, 18% elsewhere
    random_locs = _weighted_choice(rng, LOCATIONS, n_orders)
    use_home_loc = rng.random(n_orders) < 0.82
    locations = np.where(use_home_loc, cust_home_loc[cust_idx], random_locs)

    # Categories: 55% favorite category, 45% other
    random_cats = _weighted_choice(rng, CATEGORIES, n_orders)
    use_fav_cat = rng.random(n_orders) < 0.55
    categories = np.where(use_fav_cat, cust_fav_cat[cust_idx], random_cats)

    # Timestamps over 180 days (2026-06-01 to 2026-11-27)
    start_ts = pd.Timestamp("2026-06-01")
    day_offsets = rng.integers(0, 180, size=n_orders)
    dates = start_ts + pd.to_timedelta(day_offsets, unit="D")
    day_of_week = dates.dayofweek.to_numpy()  # 0=Mon .. 6=Sun
    is_weekend = (day_of_week >= 5).astype(int)

    # Slightly shift hours later on weekends
    hours = rng.choice(np.arange(24), size=n_orders, p=HOUR_WEIGHTS)
    weekend_shift = np.where((is_weekend == 1) & (rng.random(n_orders) < 0.25), 1, 0)
    hours = np.clip(hours + weekend_shift, 0, 23)
    minutes = rng.integers(0, 60, size=n_orders)
    order_timestamps = dates + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(minutes, unit="m")

    # Weather and vehicles
    weather = _weighted_choice(rng, WEATHER_CONDITIONS, n_orders)
    vehicle = _weighted_choice(rng, VEHICLE_TYPES, n_orders)

    # Peak hour indicator: Lunch (12-14) or Dinner (18-21)
    is_lunch_peak = ((hours >= 12) & (hours <= 14)).astype(int)
    is_dinner_peak = ((hours >= 18) & (hours <= 21)).astype(int)
    is_peak_hour = ((is_lunch_peak == 1) | (is_dinner_peak == 1)).astype(int)

    # Traffic score driven by peak hours, location congestion bias, weekend, and weather
    loc_traffic_bias = np.array([LOCATIONS[loc]["traffic_bias"] for loc in locations])
    rain_or_storm = np.isin(weather, ["Rain", "Storm"]).astype(float)
    traffic_score = (
        0.35 * is_lunch_peak
        + 0.55 * is_dinner_peak
        + loc_traffic_bias
        + 0.25 * rain_or_storm
        - 0.12 * is_weekend
        + rng.normal(0.0, 0.22, size=n_orders)
    )
    traffic_level = np.select(
        [traffic_score < 0.20, traffic_score < 0.58, traffic_score < 0.95],
        ["Low", "Medium", "High"],
        default="Severe",
    )
    traffic_mult_map = {"Low": 1.00, "Medium": 1.25, "High": 1.58, "Severe": 1.95}
    traffic_mult = np.array([traffic_mult_map[t] for t in traffic_level])

    # Distance (km)
    base_dist = np.array([LOCATIONS[loc]["base_dist"] for loc in locations])
    distance_km = np.clip(rng.gamma(shape=3.0, scale=base_dist / 3.0) + 0.5, 0.6, 15.0)
    distance_km = np.round(distance_km, 2)

    # Order items & order value (USD)
    item_count = rng.integers(1, 6, size=n_orders) + is_weekend * (rng.random(n_orders) < 0.3).astype(int)
    cat_price_mean = np.array([CATEGORIES[c]["price_mean"] for c in categories])
    loc_aov_mult = np.array([LOCATIONS[loc]["aov_mult"] for loc in locations])
    subtotal = cat_price_mean * loc_aov_mult * (0.72 + 0.22 * item_count) * rng.lognormal(0.0, 0.18, size=n_orders)
    discount_pct = rng.choice([0, 0, 0, 5, 10, 15, 20], size=n_orders)
    delivery_fee = np.round(1.99 + 0.45 * distance_km, 2)
    order_value = np.round(np.maximum(8.0, subtotal * (1 - discount_pct / 100.0) + delivery_fee), 2)

    # Restaurant prep time (minutes): category base + item load + peak kitchen congestion
    cat_prep_mean = np.array([CATEGORIES[c]["prep_mean"] for c in categories])
    prep_time_min = (
        cat_prep_mean
        + 1.35 * (item_count - 1)
        + 3.8 * is_peak_hour
        + 1.5 * is_weekend * is_dinner_peak
        + rng.normal(0.0, 2.6, size=n_orders)
    )
    prep_time_min = np.round(np.clip(prep_time_min, 4.0, 45.0), 1)

    # Courier experience (months) & transit time
    courier_exp_months = np.round(np.clip(rng.exponential(18.0, size=n_orders) + 1.0, 1.0, 72.0), 0).astype(int)
    courier_speed = np.array([VEHICLE_TYPES[v]["speed_kmh"] for v in vehicle])
    veh_traffic_sens = np.array([VEHICLE_TYPES[v]["traffic_sensitivity"] for v in vehicle])
    weather_penalty = np.array([WEATHER_CONDITIONS[w]["speed_penalty"] for w in weather])
    weather_delay = np.array([WEATHER_CONDITIONS[w]["delay_min"] for w in weather])

    # Effective traffic penalty varies by vehicle type (cars hurt most by severe traffic, e-bikes less)
    effective_traffic = 1.0 + (traffic_mult - 1.0) * veh_traffic_sens
    # Experienced couriers navigate ~10% faster
    exp_factor = 1.0 - np.minimum(courier_exp_months, 36) * 0.0028

    transit_time_min = (
        (distance_km / courier_speed) * 60.0 * effective_traffic * weather_penalty * exp_factor
        + 0.35 * weather_delay
        + rng.normal(1.8, 2.1, size=n_orders)
    )
    transit_time_min = np.round(np.clip(transit_time_min, 4.0, 65.0), 1)

    # Handoff + parking overhead (higher in Downtown/Midtown & for Cars)
    parking_overhead = np.where(vehicle == "Car", 3.2, 1.4) + np.maximum(0.0, loc_traffic_bias) * 3.0
    delivery_time_min = np.round(prep_time_min + transit_time_min + parking_overhead, 1)

    # Estimated delivery time shown to user (underestimates severe weather/traffic)
    estimated_time_min = np.round(
        cat_prep_mean + (distance_km / 22.0) * 60.0 + 4.5 + rng.normal(0.0, 2.0, size=n_orders),
        1,
    )
    estimated_time_min = np.maximum(estimated_time_min, 18.0)
    delivery_delay_min = np.round(delivery_time_min - estimated_time_min, 1)

    # Order accuracy / issue probability increases under peak load and long delays
    issue_prob = np.clip(0.02 + 0.03 * is_peak_hour + 0.004 * np.maximum(delivery_delay_min, 0), 0.01, 0.28)
    order_issue = (rng.random(n_orders) < issue_prob).astype(int)

    # Customer satisfaction (1.0 - 5.0 scale, integer stars 1..5 derived from latent utility)
    # Primary drivers: delivery delay, total delivery time, order issue, bad weather/cold food, discount boost
    latent_sat = (
        4.75
        - 0.055 * np.maximum(delivery_delay_min, 0.0)
        - 0.018 * np.maximum(delivery_time_min - 32.0, 0.0)
        - 1.35 * order_issue
        - 0.03 * np.maximum(distance_km - 5.0, 0.0)
        + 0.012 * discount_pct
        + 0.004 * np.minimum(courier_exp_months, 24)
        + rng.normal(0.0, 0.42, size=n_orders)
    )
    customer_rating = np.clip(np.rint(latent_sat), 1, 5).astype(int)

    df = pd.DataFrame({
        "order_id": [f"ORD-{i:06d}" for i in range(1, n_orders + 1)],
        "customer_id": order_customer_ids,
        "order_timestamp": order_timestamps,
        "location": locations,
        "food_category": categories,
        "item_count": item_count,
        "order_value": order_value,
        "discount_pct": discount_pct,
        "distance_km": distance_km,
        "weather": weather,
        "traffic_level": traffic_level,
        "vehicle_type": vehicle,
        "courier_experience_months": courier_exp_months,
        "prep_time_min": prep_time_min,
        "transit_time_min": transit_time_min,
        "delivery_time_min": delivery_time_min,
        "estimated_time_min": estimated_time_min,
        "delivery_delay_min": delivery_delay_min,
        "order_issue": order_issue,
        "customer_rating": customer_rating,
    })
    df = df.sort_values("order_timestamp").reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic food delivery orders dataset.")
    parser.add_argument("--orders", type=int, default=12000, help="Number of orders to generate.")
    parser.add_argument("--customers", type=int, default=2600, help="Number of unique customers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "food_delivery_orders.csv",
        help="Output CSV path.",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset(n_orders=args.orders, n_customers=args.customers, seed=args.seed)
    df.to_csv(args.output, index=False)
    print(f"Generated {len(df):,} orders across {df['customer_id'].nunique():,} customers -> {args.output}")


if __name__ == "__main__":
    main()
