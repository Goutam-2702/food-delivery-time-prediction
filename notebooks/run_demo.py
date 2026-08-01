"""
Full end-to-end run of the delivery time prediction project.
Uses the Agg backend for matplotlib (no GUI window needed).
"""
import sys
import os
import warnings

# Use non-interactive backend for matplotlib
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_cleaning import clean_pipeline
from src.eda import run_eda, summarize_patterns
from src.feature_engineering import run_feature_engineering
from src.modeling import run_modeling

warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════
#  Run All Steps
# ═══════════════════════════════════════════════════════

DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'deliverytime.csv')
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, 'outputs')

print("🍔 FOOD DELIVERY TIME PREDICTION — Full Pipeline Run")
print("=" * 60)

# Step 1: Data Cleaning
df = clean_pipeline(DATA_PATH)

# Step 2: EDA
OUTPUT_DIR = os.path.join(OUTPUTS_DIR, 'figures')
run_eda(df, output_dir=OUTPUT_DIR)

# Step 3: Feature Engineering
X_train, X_test, y_train, y_test, feature_names = run_feature_engineering(df)

# Step 4: Modeling
lr_model, rf_model, comparison, importance_df = run_modeling(
    X_train, X_test, y_train, y_test, feature_names,
    output_dir=OUTPUTS_DIR,
)

# Step 5: Business Insights
print("\n" + "=" * 60)
print("STEP 5: BUSINESS & STRATEGY INSIGHTS")
print("=" * 60)

top_features = importance_df.sort_values('Importance', ascending=False)
print("\n--- Top Features Driving Delivery Time ---")
print(top_features.to_string(index=False))

# Traffic impact
if 'Road_traffic_density' in df.columns:
    traffic_means = df.groupby('Road_traffic_density')['Time_taken(min)'].mean()
    print(f"\n--- Mean Delivery Time by Traffic ---")
    print(traffic_means.sort_values())

# Time slot impact
if 'time_slot' in df.columns:
    slot_means = df.groupby('time_slot')['Time_taken(min)'].mean()
    print(f"\n--- Mean Delivery Time by Time Slot ---")
    print(slot_means.sort_values())

# Business interpretation
print("\n" + "=" * 60)
print("BUSINESS INTERPRETATION")
print("=" * 60)

insights = []

# Insight 1: Top delay driver
top_feature = top_features.iloc[0]['Feature']
top_importance = top_features.iloc[0]['Importance']
insights.append(
    f"1. TOP DELAY DRIVER: '{top_feature}' is the single most important "
    f"predictor of delivery time (importance={top_importance:.3f}). "
    f"Operations teams should prioritise optimising around this factor."
)

# Insight 2: Traffic
if 'Road_traffic_density' in df.columns:
    traffic_means = df.groupby('Road_traffic_density')['Time_taken(min)'].mean()
    if 'Low' in traffic_means.index and 'Jam' in traffic_means.index:
        gap = traffic_means['Jam'] - traffic_means['Low']
        insights.append(
            f"2. TRAFFIC MANAGEMENT: 'Jam' traffic adds ~{gap:.0f} min to "
            f"deliveries vs 'Low' traffic. Real-time routing to avoid "
            f"congestion hotspots and pre-positioning riders in high-demand "
            f"zones before peak hours could reduce this gap."
        )

# Insight 3: Peak hour staffing
if 'time_slot' in df.columns:
    slot_means = df.groupby('time_slot')['Time_taken(min)'].mean()
    slowest_slot = slot_means.idxmax()
    fastest_slot = slot_means.idxmin()
    slot_gap = slot_means[slowest_slot] - slot_means[fastest_slot]
    insights.append(
        f"3. SURGE STAFFING: The '{slowest_slot}' window averages "
        f"~{slot_gap:.0f} min longer than '{fastest_slot}'. Deploying "
        f"additional delivery partners during this window (or offering "
        f"incentives to shift demand to off-peak hours) would improve "
        f"average delivery times."
    )

# Insight 4: Rider quality
if 'Delivery_person_Ratings' in df.columns:
    high = df[df['Delivery_person_Ratings'] >= 4.5]['Time_taken(min)'].mean()
    low = df[df['Delivery_person_Ratings'] < 3.5]['Time_taken(min)'].mean()
    if not np.isnan(high) and not np.isnan(low):
        rider_gap = low - high
        insights.append(
            f"4. RIDER QUALITY: High-rated riders (≥4.5★) deliver "
            f"~{rider_gap:.0f} min faster than lower-rated riders (<3.5★). "
            f"Investing in rider training and retention of top performers "
            f"has a measurable impact on delivery speed."
        )

for insight in insights:
    print(f"\n{insight}")

# Step 6: Resume Bullets
print("\n" + "=" * 60)
print("STEP 6: RESUME BULLET POINTS")
print("=" * 60)

rf_rmse = comparison.loc[comparison['model_name'] == 'Random Forest', 'RMSE'].values[0]
rf_mae = comparison.loc[comparison['model_name'] == 'Random Forest', 'MAE'].values[0]
rf_r2 = comparison.loc[comparison['model_name'] == 'Random Forest', 'R2'].values[0]
n_features = len(feature_names)
n_samples = len(df)

print(f"""
📝 RESUME BULLET POINTS (copy-paste ready):

• Built a Random Forest regression model to predict food delivery time
  using {n_features} engineered features from {n_samples:,} orders, achieving
  {rf_rmse:.1f}-min RMSE and R²={rf_r2:.2f} on a held-out test set; identified
  '{top_feature}' as the top delay driver through feature importance analysis.
  (Python, pandas, scikit-learn, matplotlib)

• Conducted end-to-end EDA and feature engineering — computed Haversine
  delivery distances from coordinates, encoded ordinal/categorical
  variables, and surfaced {len(insights)} actionable operations insights
  (e.g., jam-traffic orders take ~{gap:.0f} min longer) to inform
  delivery fleet staffing and routing decisions.
""")

print("\n✅ Pipeline complete! All plots saved to outputs/figures/")
print("✅ Model results saved to outputs/results/")
