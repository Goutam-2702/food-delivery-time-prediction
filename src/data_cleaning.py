"""
Step 1 — Data Loading & Cleaning
=================================
This module handles loading the raw CSV dataset, cleaning column names,
parsing the target variable, handling missing values, calculating delivery
distance using the Haversine formula, and extracting time-based features.

Key concepts for interview prep:
- Haversine distance: calculates the great-circle distance between two points
  on a sphere given their latitudes and longitudes. Essential when you only have
  coordinate pairs, not pre-computed distances.
- Median imputation: more robust than mean for skewed distributions because
  it's not affected by extreme outliers.
- We NEVER impute the target variable — a fabricated target would teach the
  model wrong patterns.
"""

import pandas as pd
import numpy as np


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV and print basic info for inspection."""
    df = pd.read_csv(filepath)
    print(f"Dataset shape: {df.shape}")
    print(f"\nColumn names:\n{df.columns.tolist()}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nFirst 3 rows:")
    print(df.head(3))
    return df


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from column names and values in object columns."""
    df.columns = df.columns.str.strip()
    # Strip whitespace from string columns
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].astype(str).str.strip()

    # Normalise target column name variants
    # Some dataset versions use 'Time_taken (min)' (with space),
    # others use 'Time_taken(min)' (without space)
    if 'Time_taken (min)' in df.columns and 'Time_taken(min)' not in df.columns:
        df.rename(columns={'Time_taken (min)': 'Time_taken(min)'}, inplace=True)
        print("  Renamed 'Time_taken (min)' → 'Time_taken(min)' for consistency")

    return df


def parse_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse the target column 'Time_taken(min)'.

    In the Zomato dataset, this often appears as '(min) 25' — we need
    to extract just the number.
    """
    target_col = 'Time_taken(min)'
    if target_col in df.columns:
        # Remove '(min) ' prefix and convert to numeric
        df[target_col] = (
            df[target_col]
            .astype(str)
            .str.replace('(min) ', '', regex=False)
            .str.strip()
        )
        df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
        print(f"Target variable stats:\n{df[target_col].describe()}")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values with appropriate strategies:
    - Numeric columns: median imputation (robust to outliers)
    - Categorical columns: mode imputation
    - Drop rows where the target is missing (never impute the target!)

    WHY MEDIAN OVER MEAN?
    If delivery person ages are [22, 23, 24, 25, 65], the mean is 31.8
    but the median is 24. The median better represents the typical value
    when outliers exist.
    """
    # --- Replace string 'NaN' with actual NaN across the whole frame ---
    df = df.replace(['NaN', 'nan', 'NaN ', ' NaN'], np.nan)

    # --- Convert columns that should be numeric ---
    for col in ['Delivery_person_Age', 'Delivery_person_Ratings',
                'multiple_deliveries']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # --- Drop rows where target is missing ---
    target_col = 'Time_taken(min)'
    if target_col in df.columns:
        before = len(df)
        df = df.dropna(subset=[target_col])
        dropped = before - len(df)
        if dropped > 0:
            print(f"Dropped {dropped} rows with missing target variable")

    # --- Print missing-value summary ---
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({'Missing': missing, 'Percent': missing_pct})
    missing_df = missing_df[missing_df['Missing'] > 0].sort_values(
        'Percent', ascending=False
    )
    if len(missing_df) > 0:
        print(f"\nMissing values before imputation:\n{missing_df}")
    else:
        print("\nNo missing values found!")

    # --- Impute numeric columns with median ---
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"  Imputed '{col}' with median: {median_val}")

    # --- Impute categorical columns with mode ---
    cat_cols = df.select_dtypes(include='object').columns
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0] if not df[col].mode().empty else 'Unknown'
            df[col] = df[col].fillna(mode_val)
            print(f"  Imputed '{col}' with mode: {mode_val}")

    return df


# ─────────────────────────────────────────────────────────────────────
#  Haversine Distance
# ─────────────────────────────────────────────────────────────────────

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the Haversine distance between two points on Earth.

    WHAT IS HAVERSINE?
    The Haversine formula calculates the shortest distance between two
    points on a sphere (the Earth) given their latitude/longitude. It
    accounts for Earth's curvature, unlike Euclidean distance which would
    be wrong for geographic coordinates.

    Formula:
        a = sin²(Δlat/2) + cos(lat1) · cos(lat2) · sin²(Δlon/2)
        c = 2 · atan2(√a, √(1−a))
        d = R · c   (where R ≈ 6371 km)

    Returns distance in kilometres.
    """
    R = 6371  # Earth's radius in kilometres

    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (np.sin(dlat / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2)
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return R * c


def calculate_delivery_distance(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate distance between restaurant and delivery location."""
    required_cols = [
        'Restaurant_latitude', 'Restaurant_longitude',
        'Delivery_location_latitude', 'Delivery_location_longitude',
    ]

    if all(col in df.columns for col in required_cols):
        df['delivery_distance_km'] = haversine_distance(
            df['Restaurant_latitude'],
            df['Restaurant_longitude'],
            df['Delivery_location_latitude'],
            df['Delivery_location_longitude'],
        )
        print(f"\nDelivery distance stats:")
        print(f"  Mean:   {df['delivery_distance_km'].mean():.2f} km")
        print(f"  Median: {df['delivery_distance_km'].median():.2f} km")
        print(f"  Max:    {df['delivery_distance_km'].max():.2f} km")
    else:
        missing = [c for c in required_cols if c not in df.columns]
        print(f"WARNING: Could not calculate distance. Missing columns: {missing}")

    return df


# ─────────────────────────────────────────────────────────────────────
#  Time Features
# ─────────────────────────────────────────────────────────────────────

def extract_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract useful time-based features from order timestamps.

    WHY THESE FEATURES?
    - hour_of_day: captures peak hours (lunch rush, dinner rush)
    - day_of_week: captures weekday vs weekend patterns
    - is_weekend: binary flag, simpler for the model to use
    - time_slot: categorical binning for EDA visualisations
    """
    # ── Order_Date ──
    if 'Order_Date' in df.columns:
        df['Order_Date'] = pd.to_datetime(
            df['Order_Date'], format='mixed', dayfirst=True, errors='coerce'
        )
        df['day_of_week'] = df['Order_Date'].dt.dayofweek   # 0=Mon, 6=Sun
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        print(f"\nDay of week distribution:\n{df['day_of_week'].value_counts().sort_index()}")

    # ── Time_Ordered (some datasets spell it "Time_Orderd") ──
    time_col = 'Time_Orderd' if 'Time_Orderd' in df.columns else 'Time_Ordered'
    if time_col in df.columns:
        df['hour_of_day'] = pd.to_datetime(
            df[time_col], format='mixed', errors='coerce'
        ).dt.hour

        def _time_slot(hour):
            if pd.isna(hour):
                return 'Unknown'
            hour = int(hour)
            if 6 <= hour < 12:
                return 'Morning (6-12)'
            elif 12 <= hour < 17:
                return 'Afternoon (12-5)'
            elif 17 <= hour < 22:
                return 'Evening (5-10)'
            else:
                return 'Night (10-6)'

        df['time_slot'] = df['hour_of_day'].apply(_time_slot)
        print(f"\nTime slot distribution:\n{df['time_slot'].value_counts()}")

    return df


# ─────────────────────────────────────────────────────────────────────
#  Categorical Cleanup
# ─────────────────────────────────────────────────────────────────────

def clean_categorical_prefixes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean known prefixes in categorical columns.
    Some dataset versions have 'conditions ' prefix in Weatherconditions;
    others already use 'Weather_conditions' without a prefix.
    """
    # Handle 'Weatherconditions' column (older dataset format)
    if 'Weatherconditions' in df.columns:
        df['Weatherconditions'] = (
            df['Weatherconditions'].str.replace('conditions ', '', regex=False)
        )
        df.rename(columns={'Weatherconditions': 'Weather_conditions'}, inplace=True)

    # Clean the 'conditions ' prefix if present in Weather_conditions values
    if 'Weather_conditions' in df.columns:
        df['Weather_conditions'] = (
            df['Weather_conditions'].str.replace('conditions ', '', regex=False).str.strip()
        )

    if 'Road_traffic_density' in df.columns:
        df['Road_traffic_density'] = df['Road_traffic_density'].str.strip()

    return df


# ─────────────────────────────────────────────────────────────────────
#  Outlier Removal
# ─────────────────────────────────────────────────────────────────────

def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove clearly unrealistic data points.

    ⚠️  INTERVIEW NOTE: Be careful with outlier removal — always justify
    WHY something is an outlier, not just remove data that doesn't fit
    your model.  Here we remove only physically impossible values.
    """
    before = len(df)

    # Delivery time: < 5 min unrealistic, > 120 min extreme outlier
    if 'Time_taken(min)' in df.columns:
        df = df[(df['Time_taken(min)'] >= 5) & (df['Time_taken(min)'] <= 120)]

    # Distance: > 100 km unrealistic for food delivery
    if 'delivery_distance_km' in df.columns:
        df = df[(df['delivery_distance_km'] > 0.1) & (df['delivery_distance_km'] <= 100)]

    # Age: delivery person must be 18-60
    if 'Delivery_person_Age' in df.columns:
        df['Delivery_person_Age'] = pd.to_numeric(df['Delivery_person_Age'], errors='coerce')
        df = df[(df['Delivery_person_Age'] >= 18) & (df['Delivery_person_Age'] <= 60)]

    # Ratings: 1-5 scale
    if 'Delivery_person_Ratings' in df.columns:
        df['Delivery_person_Ratings'] = pd.to_numeric(
            df['Delivery_person_Ratings'], errors='coerce'
        )
        df = df[(df['Delivery_person_Ratings'] >= 1) & (df['Delivery_person_Ratings'] <= 5)]

    after = len(df)
    print(
        f"\nOutlier removal: {before} → {after} rows "
        f"({before - after} removed, {(before - after) / before * 100:.1f}%)"
    )
    return df


# ═════════════════════════════════════════════════════════════════════
#  Main Pipeline
# ═════════════════════════════════════════════════════════════════════

def clean_pipeline(filepath: str) -> pd.DataFrame:
    """
    Run the complete cleaning pipeline.
    This is the one function you call — it chains all steps together.
    """
    print("=" * 60)
    print("STEP 1: DATA LOADING & CLEANING")
    print("=" * 60)

    print("\n--- Loading data ---")
    df = load_data(filepath)

    print("\n--- Cleaning column names ---")
    df = clean_column_names(df)

    print("\n--- Cleaning categorical prefixes ---")
    df = clean_categorical_prefixes(df)

    print("\n--- Parsing target variable ---")
    df = parse_target(df)

    print("\n--- Handling missing values ---")
    df = handle_missing_values(df)

    print("\n--- Calculating delivery distance ---")
    df = calculate_delivery_distance(df)

    print("\n--- Extracting time features ---")
    df = extract_time_features(df)

    print("\n--- Removing outliers ---")
    df = remove_outliers(df)

    print("\n--- Final dataset ---")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    return df
