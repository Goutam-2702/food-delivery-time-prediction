"""
Food Delivery Time Prediction — Interactive Dashboard
=====================================================
A Streamlit web app to showcase the ML project.
Run with:  streamlit run app.py
"""

import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# ─── Setup ───────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'rf_model.pkl')
FIGURES_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'figures')

st.set_page_config(
    page_title="Food Delivery Time Predictor",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Custom CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    .main-header h1 {
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        font-size: 1.1rem;
        opacity: 0.9;
        margin-top: 0.5rem;
    }

    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        border: 1px solid #e2e8f0;
    }
    .metric-card h3 {
        font-size: 0.85rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin: 0;
    }
    .metric-card .value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1e293b;
        margin: 0.3rem 0;
    }

    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        color: white;
        margin: 1rem 0;
    }
    .prediction-box .time {
        font-size: 3.5rem;
        font-weight: 800;
    }
    .prediction-box .label {
        font-size: 1rem;
        opacity: 0.85;
    }

    .insight-card {
        background: #f8fafc;
        border-left: 4px solid #667eea;
        padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0;
        margin: 0.8rem 0;
    }
    .insight-card strong { color: #667eea; }

    .section-divider {
        height: 3px;
        background: linear-gradient(90deg, #667eea, #764ba2, transparent);
        border: none;
        margin: 2rem 0;
        border-radius: 2px;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%);
    }
    div[data-testid="stSidebar"] * {
        color: white !important;
    }
    div[data-testid="stSidebar"] .stSelectbox label,
    div[data-testid="stSidebar"] .stSlider label,
    div[data-testid="stSidebar"] .stNumberInput label {
        color: #c7d2fe !important;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ─── Load Model ──────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)

bundle = load_model()
model = bundle['model']
feature_names = bundle['feature_names']
metrics = bundle['metrics']
summary = bundle['df_summary']
importances = bundle['feature_importances']


# ─── Sidebar: Prediction Inputs ─────────────────────────────────────
st.sidebar.markdown("## 🎯 Predict Delivery Time")
st.sidebar.markdown("Adjust parameters below and see the predicted delivery time update in real-time.")
st.sidebar.markdown("---")

distance = st.sidebar.slider("Delivery Distance (km)", 0.5, 30.0, 5.0, 0.5)
traffic = st.sidebar.selectbox("Traffic Density", ["Low", "Medium", "High", "Jam"], index=1)
weather = st.sidebar.selectbox("Weather", ["Cloudy", "Fog", "Sandstorms", "Stormy", "Sunny", "Windy"], index=0)
vehicle = st.sidebar.selectbox("Vehicle Type", ["bicycle", "electric_scooter", "motorcycle", "scooter"], index=2)
city = st.sidebar.selectbox("City Type", ["Metropolitian", "Semi-Urban", "Urban"], index=0)
rider_age = st.sidebar.slider("Rider Age", 18, 55, 28)
rider_rating = st.sidebar.slider("Rider Rating", 1.0, 5.0, 4.5, 0.1)
hour = st.sidebar.slider("Hour of Order", 0, 23, 19)
multi_delivery = st.sidebar.selectbox("Multiple Deliveries", [0, 1, 2, 3], index=1)
vehicle_cond = st.sidebar.slider("Vehicle Condition (0=Poor, 3=Good)", 0, 3, 2)
is_festival = st.sidebar.selectbox("Festival Day?", ["No", "Yes"], index=0)


# ─── Build feature vector ────────────────────────────────────────────
traffic_map = {'Low': 0, 'Medium': 1, 'High': 2, 'Jam': 3}
features = {name: 0 for name in feature_names}

features['Delivery_person_Age'] = rider_age
features['Delivery_person_Ratings'] = rider_rating
features['Vehicle_condition'] = vehicle_cond
features['multiple_deliveries'] = multi_delivery
features['delivery_distance_km'] = distance
features['day_of_week'] = 3  # mid-week default
features['is_weekend'] = 0
features['hour_of_day'] = hour
features['traffic_density_encoded'] = traffic_map[traffic]
features['is_festival'] = 1 if is_festival == "Yes" else 0

# One-hot weather (drop_first means Cloudy is the baseline)
for w in ['Fog', 'Sandstorms', 'Stormy', 'Sunny', 'Windy']:
    key = f'Weather_conditions_{w}'
    if key in features:
        features[key] = 1 if weather == w else 0

# One-hot vehicle (drop_first means bicycle is the baseline)
for v in ['electric_scooter', 'motorcycle', 'scooter']:
    key = f'Type_of_vehicle_{v}'
    if key in features:
        features[key] = 1 if vehicle == v else 0

# One-hot city (drop_first means Metropolitian is the baseline)
for c in ['Semi-Urban', 'Urban']:
    key = f'City_{c}'
    if key in features:
        features[key] = 1 if city == c else 0

X_input = pd.DataFrame([features])[feature_names]
prediction = model.predict(X_input)[0]


# ─── Page: Header ───────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🍔 Food Delivery Time Predictor</h1>
    <p>ML-powered delivery time estimation trained on 45,094 real Zomato orders</p>
</div>
""", unsafe_allow_html=True)


# ─── Page: Prediction Result ────────────────────────────────────────
col_pred, col_details = st.columns([1, 2])

with col_pred:
    st.markdown(f"""
    <div class="prediction-box">
        <div class="label">Estimated Delivery Time</div>
        <div class="time">{prediction:.0f} min</div>
        <div class="label">{distance:.1f} km · {traffic} traffic · {weather}</div>
    </div>
    """, unsafe_allow_html=True)

with col_details:
    st.markdown("### How this prediction was made")
    st.markdown(f"""
    The Random Forest model considers **{len(feature_names)} features** simultaneously.
    For your inputs, the key factors are:

    - **Rider rating ({rider_rating}★)** — {'high-rated riders are faster' if rider_rating >= 4.0 else 'lower-rated riders tend to be slower'}
    - **Traffic ({traffic})** — {'adds significant delay' if traffic in ['High', 'Jam'] else 'minimal impact on speed'}
    - **Distance ({distance:.1f} km)** — {'short trip' if distance < 5 else 'moderate distance' if distance < 15 else 'long-distance delivery'}
    - **Time ({hour}:00)** — {'peak dinner hours, expect congestion' if 18 <= hour <= 21 else 'off-peak hours'}
    """)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)


# ─── Page: Model Metrics ────────────────────────────────────────────
st.markdown("## 📊 Model Performance")
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class="metric-card">
        <h3>RMSE</h3>
        <div class="value">{metrics['RMSE']:.1f} min</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card">
        <h3>MAE</h3>
        <div class="value">{metrics['MAE']:.1f} min</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-card">
        <h3>R-Squared</h3>
        <div class="value">{metrics['R2']:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="metric-card">
        <h3>Training Data</h3>
        <div class="value">{summary['n_samples']:,}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)


# ─── Page: Feature Importance ────────────────────────────────────────
st.markdown("## 🔑 What Drives Delivery Time?")

col_chart, col_text = st.columns([3, 2])

with col_chart:
    imp_df = (
        pd.DataFrame(list(importances.items()), columns=['Feature', 'Importance'])
        .sort_values('Importance', ascending=True)
        .tail(10)
    )
    # Clean up feature names for display
    display_names = (
        imp_df['Feature']
        .str.replace('_', ' ', regex=False)
        .str.replace('Weather conditions', 'Weather:', regex=False)
        .str.replace('Type of vehicle', 'Vehicle:', regex=False)
        .str.replace('City ', 'City: ', regex=False)
        .str.replace('traffic density encoded', 'Traffic Density', regex=False)
        .str.replace('delivery distance km', 'Distance (km)', regex=False)
        .str.replace('multiple deliveries', 'Multiple Deliveries', regex=False)
        .str.replace('Delivery person Ratings', 'Rider Rating', regex=False)
        .str.replace('Delivery person Age', 'Rider Age', regex=False)
        .str.replace('is festival', 'Festival Day', regex=False)
        .str.replace('is weekend', 'Weekend', regex=False)
        .str.replace('hour of day', 'Hour of Day', regex=False)
        .str.replace('Vehicle condition', 'Vehicle Condition', regex=False)
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(imp_df)))
    ax.barh(display_names, imp_df['Importance'], color=colors, edgecolor='#333', linewidth=0.5)
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title('Top 10 Features', fontsize=14, fontweight='bold')
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(left=False)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col_text:
    sorted_imp = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    st.markdown("### Key Takeaways")
    st.markdown(f"""
    <div class="insight-card">
        <strong>#1 Rider Rating</strong> — The single most powerful predictor.
        Higher-rated riders deliver significantly faster.
    </div>
    <div class="insight-card">
        <strong>#2 Traffic Density</strong> — Jam traffic adds ~10 min on
        average compared to low traffic conditions.
    </div>
    <div class="insight-card">
        <strong>#3 Multiple Deliveries</strong> — Batching multiple orders
        on one rider increases delivery time per order.
    </div>
    <div class="insight-card">
        <strong>#4 Distance</strong> — Expected factor, but notably ranked
        below rider quality and traffic.
    </div>
    """, unsafe_allow_html=True)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)


# ─── Page: EDA Gallery ──────────────────────────────────────────────
st.markdown("## 📈 Exploratory Data Analysis")

eda_plots = {
    "Delivery Time by Time Slot": "1_delivery_by_time_slot.png",
    "Delivery Time by Traffic": "2_delivery_by_traffic.png",
    "Delivery Time by Weather": "3_delivery_by_weather.png",
    "Distance vs Time": "4_distance_vs_time.png",
}

tabs = st.tabs(list(eda_plots.keys()))
for tab, (title, filename) in zip(tabs, eda_plots.items()):
    filepath = os.path.join(FIGURES_DIR, filename)
    with tab:
        if os.path.exists(filepath):
            st.image(filepath, use_container_width=True)
        else:
            st.warning(f"Plot not found: {filepath}")

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)


# ─── Page: Business Insights ────────────────────────────────────────
st.markdown("## 💡 Business & Strategy Insights")
st.markdown("""
<div class="insight-card">
    <strong>1. Invest in Rider Quality</strong> — Rider rating is the #1 predictor.
    Training programs and retention bonuses for top-rated riders directly reduce delivery times.
</div>
<div class="insight-card">
    <strong>2. Smart Traffic Routing</strong> — Jam traffic adds ~10 min.
    Real-time routing to avoid congestion hotspots and pre-positioning riders near
    restaurants in high-demand zones before peak hours.
</div>
<div class="insight-card">
    <strong>3. Evening Surge Staffing</strong> — The 5-10 PM window has the longest
    average delivery time. Deploy additional riders during this period or offer
    incentives to shift demand to off-peak hours.
</div>
<div class="insight-card">
    <strong>4. Batching Trade-off</strong> — Multiple deliveries per rider increase
    individual order times. Balance fleet utilisation vs customer experience by
    limiting concurrent orders during peak demand.
</div>
""", unsafe_allow_html=True)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)


# ─── Page: About ────────────────────────────────────────────────────
st.markdown("## 🛠️ Tech Stack & Methodology")
c1, c2 = st.columns(2)
with c1:
    st.markdown("""
    **Tools Used:**
    - Python, pandas, NumPy
    - scikit-learn (Random Forest Regressor)
    - matplotlib, seaborn (visualisation)
    - Streamlit (this dashboard)

    **Dataset:** Zomato Delivery Operations Analytics
    (45,584 real delivery orders from Kaggle)
    """)
with c2:
    st.markdown("""
    **Pipeline Steps:**
    1. Data Cleaning & Haversine distance calculation
    2. Exploratory Data Analysis (4 visualisations)
    3. Feature Engineering (20 features, ordinal + one-hot)
    4. Model Training (Linear Regression vs Random Forest)
    5. Business Insight Extraction
    6. Interactive Dashboard (you're looking at it!)
    """)

st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #94a3b8; font-size: 0.85rem;'>"
    "Built as a B.Tech CS portfolio project | "
    "Random Forest model trained on 45,094 orders | "
    "R² = 0.82 | RMSE = 3.96 min"
    "</p>",
    unsafe_allow_html=True,
)
