<<<<<<< HEAD
# Food Delivery Time & Customer Behavior Analysis

End-to-end Python analytics pipeline and self-contained interactive HTML dashboard analyzing food delivery operations, customer ordering behavior, and the root-cause factors driving delivery times and customer satisfaction.

## What It Analyzes
1. **Most Ordered Food Categories**: Order volume, share %, revenue, AOV, prep time, delivery time, late rate, and satisfaction per cuisine category.
2. **Peak Ordering Hours**: Hourly demand (0h–23h), Day-of-Week × Hour heatmap, lunch/dinner surge patterns, and peak-hour delivery slowdowns.
3. **Customer Ordering Frequency**: Frequency distribution (1 to 12+ orders), loyalty segments (One-Time, Occasional, Regular, Power User), revenue share, and first-order on-time retention impact.
4. **Average Delivery Time**: Prep vs. transit vs. handoff decomposition, on-time SLA compliance, and breakdowns by distance, traffic, weather, and vehicle type.
5. **Revenue by Location**: Total revenue, revenue per customer, order density, delivery time, and satisfaction across city zones.
6. **Delivery Time & Satisfaction Driver Models**: 5-fold cross-validated Ridge OLS regression models with standardized coefficients and permutation feature importance, plus an interactive What-If Simulator in the dashboard.

## Project Structure
- `src/generate_data.py` — Generates a realistic 12,000-order synthetic dataset (`data/food_delivery_orders.csv`).
- `src/analyze.py` — Runs data validation, feature engineering, aggregations, 5-fold CV driver modeling, and outputs `outputs/analysis_summary.json`, `outputs/tables/*.csv`, and `outputs/dashboard.html`.
- `src/build_dashboard.py` — Renders the zero-dependency interactive HTML dashboard.
- `tests/test_pipeline.py` — Unit and integration tests covering data integrity, aggregations, regression fit/directionality, and dashboard generation.

## Quick Start
```powershell
# 1. Generate synthetic dataset (optional if using your own CSV)
python src/generate_data.py

# 2. Run full analytics pipeline & build dashboard
python src/analyze.py

# 3. Run with a custom CSV dataset
python src/analyze.py --input path/to/your_orders.csv

# 4. Run unit tests
python -m unittest discover -s tests -v
```

Open `outputs/dashboard.html` in any web browser to explore the interactive charts, filters, and What-If simulator.

## Custom Dataset Schema
Required columns: `order_id`, `customer_id`, `order_timestamp`, `location`, `food_category`, `order_value`, `delivery_time_min`, `customer_rating`.
Optional operational columns (imputed with defaults if omitted): `distance_km`, `weather`, `traffic_level`, `vehicle_type`, `prep_time_min`, `transit_time_min`, `estimated_time_min`, `delivery_delay_min`, `item_count`, `discount_pct`, `courier_experience_months`, `order_issue`.
=======
# Micro-project.
>>>>>>> aaef84dcd07d24c838606b71eba4fd91b877af26
