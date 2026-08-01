# %% [markdown]
# # 🍔 Food Delivery Time Prediction
# **Project:** Predict delivery time for food orders using operational features
# and extract business insights about what drives delays.
#
# **Dataset:** Zomato Delivery Operations Analytics (~45k orders)
#
# **Tools:** pandas, numpy, matplotlib, seaborn, scikit-learn
#
# **Structure:** This notebook calls modular functions from `src/` — the same
# code that would power a production pipeline.  Interviewers notice this.
#
# ---

# %% [markdown]
# ## Setup — Imports & Configuration

# %%
import sys
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add the project root to the Python path so we can import from src/
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_cleaning import clean_pipeline
from src.eda import run_eda, summarize_patterns
from src.feature_engineering import run_feature_engineering
from src.modeling import run_modeling

warnings.filterwarnings('ignore')
print(f"Project root: {PROJECT_ROOT}")

# %% [markdown]
# ---
# ## Step 1 — Data Loading & Cleaning
#
# **What happens here:**
# 1. Load the CSV and inspect its structure
# 2. Clean column names and fix messy string values
# 3. Parse the target variable (`Time_taken(min)`) from its string format
# 4. Handle missing values (median for numeric, mode for categorical)
# 5. Calculate **Haversine distance** between restaurant and customer
# 6. Extract time features (hour of day, day of week)
# 7. Remove physically impossible outliers
#
# **⚠️ Double-check point:** After this step, scroll through the output
# and verify that the missing value counts look reasonable and the
# delivery distance stats make sense (mean ~5-10 km for a city).

# %%
# ──────────────────────────────────────────────────────────────
#  CHANGE THIS PATH to wherever you saved the Kaggle CSV
# ──────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'deliverytime.csv')

# Run the full cleaning pipeline
df = clean_pipeline(DATA_PATH)

# %%
# Quick sanity check — look at the cleaned data
print("\n--- Cleaned Data Sample ---")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nData types:\n{df.dtypes}")

# %% [markdown]
# ---
# ## Step 2 — Exploratory Data Analysis
#
# We'll create 4 visualisations, each answering a specific question:
#
# | # | Question | Plot Type |
# |---|----------|-----------|
# | 1 | Does time of day affect delivery time? | Box plot |
# | 2 | How much does traffic density matter? | Bar chart |
# | 3 | Does bad weather slow down deliveries? | Box plot |
# | 4 | How does distance relate to time, by traffic? | Scatter |
#
# **⚠️ Double-check point:** Do the patterns in the plots align with
# common sense?  If "Low" traffic shows LONGER times than "Jam",
# something went wrong in cleaning.

# %%
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'figures')
run_eda(df, output_dir=OUTPUT_DIR)

# %% [markdown]
# ---
# ## Step 3 — Feature Engineering
#
# **Encoding strategy:**
# - **Ordinal** encoding for traffic density (Low < Medium < High < Jam)
# - **One-hot** encoding for weather, vehicle type, city (no natural order)
# - **Binary** encoding for festival (Yes/No)
#
# **Why ordinal vs one-hot matters (interview question!):**
# > If you one-hot encode traffic density, the model can't learn that
# > `Jam` is worse than `High` is worse than `Medium`.  It treats them
# > as completely unrelated categories.  Ordinal encoding preserves the
# > ordering.  Conversely, ordinal-encoding weather (Sunny=0, Rain=1,
# > Fog=2) falsely implies Fog > Rain > Sunny.
#
# **Train / test split:**
# 80 / 20 with `random_state=42` for reproducibility.
#
# **⚠️ Double-check point:** Verify the feature list makes sense —
# no IDs, no raw coordinates, no leaky timestamp columns.

# %%
X_train, X_test, y_train, y_test, feature_names = run_feature_engineering(df)

# %%
# Peek at the training data
print("Training features sample:")
print(X_train.head())
print(f"\nFeature names: {feature_names}")

# %% [markdown]
# ---
# ## Step 4 — Model Building
#
# ### Models
# 1. **Linear Regression** — simple baseline
# 2. **Random Forest** — our main model
#
# ### Metrics
# - **RMSE**: penalises large errors (a 60-min delay is worse than two 10-min delays)
# - **MAE**: "on average, we're off by X minutes"
# - **R²**: proportion of variance explained
#
# ### Why Random Forest usually beats Linear Regression on tabular data
# > Real-world delivery times have **non-linear** patterns (e.g., traffic
# > affects short vs long distances differently) and **feature interactions**
# > (e.g., rain + evening rush = compounding delay).  Linear Regression
# > can't capture these without manual feature engineering.  Random Forest
# > discovers them automatically by building hundreds of decision trees on
# > random subsets of data and features, then averaging their predictions.
#
# **⚠️ Double-check point:** If training RMSE is much lower than test RMSE,
# the model may be overfitting.  The Random Forest's `max_depth=15` helps
# prevent this.

# %%
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, 'outputs')
lr_model, rf_model, comparison, importance_df = run_modeling(
    X_train, X_test, y_train, y_test, feature_names,
    output_dir=OUTPUTS_DIR,
)

# %% [markdown]
# ---
# ## Step 5 — Business / Strategy Insights
#
# This is the section that connects your technical work to a **Strategy
# internship**, not just engineering.  An operations team at Swiggy/Zomato
# doesn't care about RMSE — they care about *what levers they can pull*
# to reduce delivery time.
#
# Everything below is grounded in the actual model outputs and EDA.

# %%
print("=" * 60)
print("STEP 5: BUSINESS & STRATEGY INSIGHTS")
print("=" * 60)

# ── Pull data from model outputs ──
top_features = importance_df.sort_values('Importance', ascending=False)
print("\n--- Top Features Driving Delivery Time ---")
print(top_features.to_string(index=False))

# ── Traffic impact (from EDA) ──
if 'Road_traffic_density' in df.columns:
    traffic_means = df.groupby('Road_traffic_density')['Time_taken(min)'].mean()
    print(f"\n--- Mean Delivery Time by Traffic ---")
    print(traffic_means.sort_values())

# ── Time slot impact (from EDA) ──
if 'time_slot' in df.columns:
    slot_means = df.groupby('time_slot')['Time_taken(min)'].mean()
    print(f"\n--- Mean Delivery Time by Time Slot ---")
    print(slot_means.sort_values())

# ── Weather impact ──
weather_col = 'Weather_conditions' if 'Weather_conditions' in df.columns else None
if weather_col:
    weather_means = df.groupby(weather_col)['Time_taken(min)'].mean()
    print(f"\n--- Mean Delivery Time by Weather ---")
    print(weather_means.sort_values())

# %% [markdown]
# ### Business Interpretation
#
# *The insights below are templates — the exact numbers are filled in by
# the code output above.  Read the printed tables and write your own
# narrative using the actual numbers.*

# %%
print("\n" + "=" * 60)
print("BUSINESS INTERPRETATION")
print("=" * 60)

# ── Generate data-driven insights ──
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

# %% [markdown]
# ---
# ## Step 6 — Resume-Ready Summary
#
# These bullet points use ONLY the actual results from this notebook.
# No fabricated numbers.

# %%
print("\n" + "=" * 60)
print("STEP 6: RESUME BULLET POINTS")
print("=" * 60)

# Pull actual metrics
rf_rmse = comparison.loc[comparison['model_name'] == 'Random Forest', 'RMSE'].values[0]
rf_mae = comparison.loc[comparison['model_name'] == 'Random Forest', 'MAE'].values[0]
rf_r2 = comparison.loc[comparison['model_name'] == 'Random Forest', 'R2'].values[0]
n_features = len(feature_names)
n_samples = len(df)
top_feat = top_features.iloc[0]['Feature']

print(f"""
📝 RESUME BULLET POINTS (copy-paste ready):

• Built a Random Forest regression model to predict food delivery time
  using {n_features} engineered features from {n_samples:,} orders, achieving
  {rf_rmse:.1f}-min RMSE and R²={rf_r2:.2f} on a held-out test set; identified
  '{top_feat}' as the top delay driver through feature importance analysis.
  (Python, pandas, scikit-learn, matplotlib)

• Conducted end-to-end EDA and feature engineering — computed Haversine
  delivery distances from coordinates, encoded ordinal/categorical
  variables, and surfaced {len(insights)} actionable operations insights
  (e.g., traffic-jam orders take ~{gap:.0f} min longer) to inform
  delivery fleet staffing and routing decisions.
""")

print("─" * 60)
print("TIP: Adjust the wording to fit YOUR resume style, but keep the")
print("numbers honest — they come directly from the model output above.")
print("─" * 60)

# %% [markdown]
# ---
# ## Summary
#
# | Step | What we did | Key output |
# |------|-------------|------------|
# | 1 | Cleaned data, computed distances, extracted time features | Clean DataFrame |
# | 2 | 4 EDA plots + pattern summary | Saved PNGs in `outputs/figures/` |
# | 3 | Encoded features, train/test split | X_train, X_test, y_train, y_test |
# | 4 | Linear Regression + Random Forest, compared metrics | Model comparison CSV |
# | 5 | Business insights from feature importances + EDA | 4 actionable insights |
# | 6 | Resume bullets with real metrics | Copy-paste ready text |
#
# **Next steps you could add:**
# - Cross-validation (k-fold) for more robust metric estimates
# - Hyperparameter tuning with GridSearchCV or RandomizedSearchCV
# - XGBoost / LightGBM for potentially better performance
# - Demand forecasting (predicting ORDER VOLUME by area/hour)
# - A simple Streamlit dashboard to demo the model interactively
