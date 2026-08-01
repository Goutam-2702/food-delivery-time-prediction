"""
Step 3 — Feature Engineering
==============================
This module transforms the cleaned DataFrame into a model-ready feature
matrix (X) and target vector (y), then splits into train / test sets.

Encoding strategy:
  • Ordinal encoding  → variables with a natural order (traffic density)
  • One-hot encoding  → nominal categories (weather, vehicle, city)
  • Binary encoding   → yes / no flags (festival)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ─────────────────────────────────────────────────────────────────────
#  Encoding
# ─────────────────────────────────────────────────────────────────────

def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical variables for model consumption.

    WHY DOES THE ENCODING STRATEGY MATTER?
    ML models work with numbers, not strings.  But *how* you convert matters:

    • If you ordinal-encode traffic [Low→0 … Jam→3], the model can learn
      that Jam > High > Medium > Low.  Good — that ordering is real.
    • If you ordinal-encode weather [Sunny→0, Rain→1, Fog→2], you falsely
      imply Fog > Rain > Sunny.  One-hot encoding avoids this.
    """
    df = df.copy()

    # 1. Ordinal: Road_traffic_density (natural order)
    traffic_map = {'Low': 0, 'Medium': 1, 'High': 2, 'Jam': 3}
    if 'Road_traffic_density' in df.columns:
        df['traffic_density_encoded'] = (
            df['Road_traffic_density'].map(traffic_map).fillna(1)  # default Medium
        )
        print(f"  Ordinal encoded Road_traffic_density: {traffic_map}")

    # 2. Binary: Festival
    if 'Festival' in df.columns:
        df['is_festival'] = (
            df['Festival'].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)
        )
        print("  Binary encoded Festival: Yes→1, No→0")

    # 3. One-hot: Weather, Vehicle type, City
    one_hot_cols = []
    weather_col = (
        'Weather_conditions'
        if 'Weather_conditions' in df.columns
        else 'Weatherconditions'
    )
    for col in [weather_col, 'Type_of_vehicle', 'City']:
        if col in df.columns:
            one_hot_cols.append(col)

    if one_hot_cols:
        df = pd.get_dummies(df, columns=one_hot_cols, drop_first=True, dtype=int)
        print(
            f"  One-hot encoded: {one_hot_cols} "
            f"(drop_first=True to avoid multicollinearity)"
        )

    return df


# ─────────────────────────────────────────────────────────────────────
#  Feature Selection
# ─────────────────────────────────────────────────────────────────────

def select_features(df: pd.DataFrame):
    """
    Select the final feature set for modelling.

    WHAT IS DATA LEAKAGE?
    Using information that wouldn't be available at prediction time.
    Example: 'Time_Order_picked' reveals the actual pickup time — in
    production, you don't know that when the prediction is made.

    We also drop raw IDs (no predictive value) and raw coordinates
    (replaced by calculated distance).
    """
    drop_cols = [
        # IDs
        'ID', 'Delivery_person_ID',
        # Raw coordinates (we have distance)
        'Restaurant_latitude', 'Restaurant_longitude',
        'Delivery_location_latitude', 'Delivery_location_longitude',
        # Raw timestamps (we extracted features)
        'Order_Date', 'Time_Orderd', 'Time_Ordered', 'Time_Order_picked',
        # Already encoded
        'Road_traffic_density', 'Festival',
        # Less relevant / redundant
        'Type_of_order', 'time_slot',
    ]
    existing_drops = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=existing_drops)

    target = 'Time_taken(min)'
    feature_cols = [c for c in df.columns if c != target]

    # Keep only numeric features
    X = df[feature_cols].select_dtypes(include=[np.number])
    y = df[target]

    # Fill any remaining NaN values with column medians
    # (e.g., hour_of_day can have NaN from unparseable time strings)
    nan_count = X.isnull().sum().sum()
    if nan_count > 0:
        print(f"\n  ⚠ Filling {nan_count} remaining NaN cells with column medians")
        X = X.fillna(X.median())

    print(f"\n  Final feature set ({len(X.columns)} features):")
    for i, col in enumerate(X.columns, 1):
        print(f"    {i:2d}. {col}")
    print(f"\n  Target: {target}")
    print(f"  Samples: {len(X)}")

    return X, y


# ─────────────────────────────────────────────────────────────────────
#  Train / Test Split
# ─────────────────────────────────────────────────────────────────────

def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split into train and test sets.

    WHAT IS THE TRAIN / TEST SPLIT?
    We hold out 20 % of data the model never sees during training.
    This simulates how the model would perform on genuinely new orders.

    WHY 80/20?
    • 80 % gives enough data to learn patterns.
    • 20 % gives a statistically meaningful test set (~8 k orders).

    WHY random_state=42?
    Reproducibility.  Anyone running this code gets the exact same split,
    making results verifiable.

    WHAT ABOUT OVERFITTING?
    Overfitting = the model memorises training data instead of learning
    general patterns.  Signs: training error ≪ test error.
    A train / test split helps DETECT overfitting.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,
    )

    print(f"\n  Train / Test Split (test_size={test_size}):")
    print(f"    Training: {X_train.shape[0]:,} samples ({(1 - test_size) * 100:.0f} %)")
    print(f"    Test:     {X_test.shape[0]:,} samples ({test_size * 100:.0f} %)")

    return X_train, X_test, y_train, y_test


# ═════════════════════════════════════════════════════════════════════
#  Main Pipeline
# ═════════════════════════════════════════════════════════════════════

def run_feature_engineering(df):
    """Run the complete feature engineering pipeline."""
    print("\n" + "=" * 60)
    print("STEP 3: FEATURE ENGINEERING")
    print("=" * 60)

    print("\n--- Encoding categorical variables ---")
    df_encoded = encode_features(df)

    print("\n--- Selecting features ---")
    X, y = select_features(df_encoded)

    print("\n--- Splitting data ---")
    X_train, X_test, y_train, y_test = split_data(X, y)

    return X_train, X_test, y_train, y_test, X.columns.tolist()
