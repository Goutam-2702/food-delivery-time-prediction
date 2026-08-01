"""
Step 2 — Exploratory Data Analysis
====================================
This module produces four publication-quality visualisations and a plain-
English summary of the key patterns discovered in the cleaned dataset.

Good EDA should INFORM your modelling decisions.  Each plot here answers
a specific question that matters for predicting delivery time.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ─────────────────────────────────────────────────────────────────────
#  Style
# ─────────────────────────────────────────────────────────────────────

def setup_style():
    """Set up consistent, clean plot styling."""
    sns.set_style("whitegrid")
    plt.rcParams.update({
        'figure.figsize': (10, 6),
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'figure.dpi': 100,
    })


# ─────────────────────────────────────────────────────────────────────
#  Plot 1 — Delivery Time by Time Slot
# ─────────────────────────────────────────────────────────────────────

def plot_delivery_by_time_slot(df, save_path=None):
    """
    Box plot: Delivery time by time of day.
    QUESTION: Does the lunch / dinner rush cause longer deliveries?
    """
    setup_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    order = ['Morning (6-12)', 'Afternoon (12-5)',
             'Evening (5-10)', 'Night (10-6)']
    existing_order = [s for s in order if s in df['time_slot'].unique()]

    sns.boxplot(
        data=df, x='time_slot', y='Time_taken(min)',
        order=existing_order, palette='viridis', ax=ax,
    )

    ax.set_title('Delivery Time by Time of Day', fontweight='bold')
    ax.set_xlabel('Time Slot')
    ax.set_ylabel('Delivery Time (minutes)')

    # Annotate means
    means = df.groupby('time_slot')['Time_taken(min)'].mean()
    for i, slot in enumerate(existing_order):
        if slot in means.index:
            ax.annotate(
                f'μ={means[slot]:.1f}', xy=(i, means[slot]),
                fontsize=10, ha='center', va='bottom',
                color='red', fontweight='bold',
            )

    plt.tight_layout()
    _save_and_show(fig, save_path)


# ─────────────────────────────────────────────────────────────────────
#  Plot 2 — Delivery Time by Traffic Density
# ─────────────────────────────────────────────────────────────────────

def plot_delivery_by_traffic(df, save_path=None):
    """
    Bar chart: Mean delivery time by traffic density.
    QUESTION: How much does traffic density affect delivery time?
    """
    setup_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    traffic_order = ['Low', 'Medium', 'High', 'Jam']
    existing_order = [t for t in traffic_order
                      if t in df['Road_traffic_density'].unique()]

    stats = (
        df.groupby('Road_traffic_density')['Time_taken(min)']
        .agg(['mean', 'std'])
        .reindex(existing_order)
    )

    bars = ax.bar(
        stats.index, stats['mean'], yerr=stats['std'], capsize=5,
        color=sns.color_palette('viridis', len(existing_order)),
        edgecolor='black', linewidth=0.8,
    )

    for bar, val in zip(bars, stats['mean']):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f'{val:.1f} min', ha='center', va='bottom', fontweight='bold',
        )

    ax.set_title('Average Delivery Time by Traffic Density', fontweight='bold')
    ax.set_xlabel('Road Traffic Density')
    ax.set_ylabel('Average Delivery Time (minutes)')

    plt.tight_layout()
    _save_and_show(fig, save_path)


# ─────────────────────────────────────────────────────────────────────
#  Plot 3 — Delivery Time by Weather
# ─────────────────────────────────────────────────────────────────────

def plot_delivery_by_weather(df, save_path=None):
    """
    Box plot: Delivery time by weather condition.
    QUESTION: Does bad weather meaningfully slow down deliveries?
    """
    setup_style()
    fig, ax = plt.subplots(figsize=(12, 6))

    weather_col = (
        'Weather_conditions'
        if 'Weather_conditions' in df.columns
        else 'Weatherconditions'
    )

    if weather_col in df.columns:
        weather_medians = (
            df.groupby(weather_col)['Time_taken(min)'].median().sort_values()
        )
        sns.boxplot(
            data=df, x=weather_col, y='Time_taken(min)',
            order=weather_medians.index, palette='coolwarm', ax=ax,
        )
        ax.set_title('Delivery Time by Weather Condition', fontweight='bold')
        ax.set_xlabel('Weather Condition')
        ax.set_ylabel('Delivery Time (minutes)')
        plt.xticks(rotation=30, ha='right')

    plt.tight_layout()
    _save_and_show(fig, save_path)


# ─────────────────────────────────────────────────────────────────────
#  Plot 4 — Distance vs Time (coloured by traffic)
# ─────────────────────────────────────────────────────────────────────

def plot_distance_vs_time(df, save_path=None):
    """
    Scatter plot: Distance vs delivery time, coloured by traffic.
    QUESTION: How does the distance-time curve shift with traffic?
    """
    setup_style()
    fig, ax = plt.subplots(figsize=(10, 7))

    traffic_colours = {
        'Low': '#2ecc71', 'Medium': '#f39c12',
        'High': '#e74c3c', 'Jam': '#8e44ad',
    }

    # Sub-sample for readability (40 k points → unreadable scatter)
    sample_size = min(3000, len(df))
    df_sample = df.sample(n=sample_size, random_state=42)

    for traffic in ['Low', 'Medium', 'High', 'Jam']:
        subset = df_sample[df_sample['Road_traffic_density'] == traffic]
        if len(subset) > 0:
            ax.scatter(
                subset['delivery_distance_km'], subset['Time_taken(min)'],
                alpha=0.4, s=20, label=traffic,
                color=traffic_colours.get(traffic, '#95a5a6'),
            )

    ax.set_title(
        'Delivery Distance vs Time (by Traffic Density)', fontweight='bold'
    )
    ax.set_xlabel('Delivery Distance (km)')
    ax.set_ylabel('Delivery Time (minutes)')
    ax.legend(title='Traffic', loc='upper left')

    plt.tight_layout()
    _save_and_show(fig, save_path)


# ─────────────────────────────────────────────────────────────────────
#  Pattern Summary
# ─────────────────────────────────────────────────────────────────────

def summarize_patterns(df):
    """
    Print plain-English summary of the 2-3 most interesting patterns.
    Every number comes from the dataset — nothing is made up.
    """
    print("\n" + "=" * 60)
    print("KEY PATTERNS FROM EDA")
    print("=" * 60)

    # 1. Traffic
    if 'Road_traffic_density' in df.columns:
        traffic_means = df.groupby('Road_traffic_density')['Time_taken(min)'].mean()
        if 'Low' in traffic_means.index and 'Jam' in traffic_means.index:
            diff = traffic_means['Jam'] - traffic_means['Low']
            print(
                f"\n1. TRAFFIC IMPACT: Orders in 'Jam' traffic take on average "
                f"{diff:.1f} min longer than 'Low' traffic "
                f"({traffic_means['Jam']:.1f} vs {traffic_means['Low']:.1f} min)."
            )

    # 2. Time of day
    if 'time_slot' in df.columns:
        slot_means = df.groupby('time_slot')['Time_taken(min)'].mean()
        slowest = slot_means.idxmax()
        fastest = slot_means.idxmin()
        print(
            f"\n2. TIME OF DAY: '{slowest}' has the longest avg delivery time "
            f"({slot_means[slowest]:.1f} min), while '{fastest}' is fastest "
            f"({slot_means[fastest]:.1f} min)."
        )

    # 3. Distance
    if 'delivery_distance_km' in df.columns:
        corr = df['delivery_distance_km'].corr(df['Time_taken(min)'])
        strength = (
            'Strong' if abs(corr) > 0.5
            else 'Moderate' if abs(corr) > 0.3
            else 'Weak'
        )
        print(
            f"\n3. DISTANCE: Correlation with delivery time = {corr:.3f} "
            f"({strength} positive relationship). Distance matters, but "
            f"other factors also play a big role."
        )

    # 4. Rider ratings
    if 'Delivery_person_Ratings' in df.columns:
        high = df[df['Delivery_person_Ratings'] >= 4.5]['Time_taken(min)'].mean()
        low = df[df['Delivery_person_Ratings'] < 3.5]['Time_taken(min)'].mean()
        if not np.isnan(high) and not np.isnan(low):
            print(
                f"\n4. RIDER RATINGS: High-rated riders (≥4.5) deliver in "
                f"{high:.1f} min on average vs {low:.1f} min for lower-rated "
                f"riders (<3.5) — a {low - high:.1f} min gap."
            )


# ─────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────

def _save_and_show(fig, save_path):
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight')
        print(f"  → Saved: {save_path}")
    plt.show()


# ═════════════════════════════════════════════════════════════════════
#  Main Pipeline
# ═════════════════════════════════════════════════════════════════════

def run_eda(df, output_dir='outputs/figures'):
    """Run the complete EDA pipeline."""
    print("\n" + "=" * 60)
    print("STEP 2: EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    plot_delivery_by_time_slot(
        df, save_path=os.path.join(output_dir, '1_delivery_by_time_slot.png')
    )
    plot_delivery_by_traffic(
        df, save_path=os.path.join(output_dir, '2_delivery_by_traffic.png')
    )
    plot_delivery_by_weather(
        df, save_path=os.path.join(output_dir, '3_delivery_by_weather.png')
    )
    plot_distance_vs_time(
        df, save_path=os.path.join(output_dir, '4_distance_vs_time.png')
    )
    summarize_patterns(df)
