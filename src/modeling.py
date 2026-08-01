"""
Step 4 — Model Building
=========================
Train a baseline Linear Regression and a Random Forest Regressor,
evaluate both on RMSE / MAE / R², compare them, and extract feature
importances from the Random Forest.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ─────────────────────────────────────────────────────────────────────
#  Training
# ─────────────────────────────────────────────────────────────────────

def train_linear_regression(X_train, y_train):
    """
    Train a Linear Regression model (baseline).

    WHY START WITH LINEAR REGRESSION?
    1. Simple & interpretable — gives a performance floor.
    2. If it does well, the problem might be fundamentally linear.
    3. If it does poorly, that justifies a more complex model.

    HOW IT WORKS:
      ŷ = β₀ + β₁x₁ + β₂x₂ + … + βₙxₙ
    Each βᵢ says how much predicted time changes per unit change in xᵢ,
    holding everything else constant.

    LIMITATION: Assumes a LINEAR relationship.  Real delivery times have
    non-linear patterns (e.g., traffic affects short and long distances
    differently).
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("  Linear Regression trained successfully")
    print(f"    Features used : {X_train.shape[1]}")
    print(f"    Intercept     : {model.intercept_:.2f}")
    return model


def train_random_forest(X_train, y_train,
                        n_estimators=200, max_depth=15, random_state=42):
    """
    Train a Random Forest Regressor.

    WHY RANDOM FOREST?
    1. Captures non-linear relationships (e.g., distance × traffic).
    2. Handles mixed feature types well.
    3. Robust to outliers — individual trees can ignore them.
    4. Built-in feature importance.
    5. Ensemble of many trees → lower variance than a single deep tree.

    HOW IT WORKS:
    1. Build N decision trees, each trained on a random subset of data
       AND a random subset of features.
    2. Each tree makes its own prediction.
    3. Average all predictions → final prediction.
    The "wisdom of crowds" reduces variance (overfitting) while keeping
    the ability to capture complex patterns.

    KEY HYPERPARAMETERS:
    • n_estimators = 200 — more trees = more stable, but diminishing
      returns past ~200.
    • max_depth = 15 — caps tree complexity to prevent memorisation.
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,            # use all CPU cores
    )
    model.fit(X_train, y_train)
    print(f"  Random Forest trained successfully")
    print(f"    Trees     : {n_estimators}")
    print(f"    Max depth : {max_depth}")
    print(f"    Features  : {X_train.shape[1]}")
    return model


# ─────────────────────────────────────────────────────────────────────
#  Evaluation
# ─────────────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluate a model using RMSE, MAE, and R².

    RMSE (Root Mean Squared Error)
        √( Σ(actual − predicted)² / n )
        Penalises large errors heavily.  A 30-min error contributes 9×
        more than a 10-min error.  Use when big errors are costly
        (e.g. a 60-min delay triggers a refund; 10-min doesn't).

    MAE (Mean Absolute Error)
        Σ|actual − predicted| / n
        Treats all errors equally.  More interpretable: "on average,
        we're off by X minutes."  More robust to outliers than RMSE.

    R² (Coefficient of Determination)
        1 − Σ(actual − predicted)² / Σ(actual − mean)²
        Proportion of variance explained.  R²=0.70 means "our features
        explain 70 % of the variation in delivery time."
    """
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\n  {'─' * 40}")
    print(f"  {model_name} — Test Set Performance")
    print(f"  {'─' * 40}")
    print(f"    RMSE : {rmse:.2f} min")
    print(f"    MAE  : {mae:.2f} min")
    print(f"    R²   : {r2:.4f}")

    return {
        'model_name': model_name,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'predictions': y_pred,
    }


# ─────────────────────────────────────────────────────────────────────
#  Feature Importance
# ─────────────────────────────────────────────────────────────────────

def plot_feature_importance(model, feature_names, top_n=10, save_path=None):
    """
    Horizontal bar chart of feature importances (Random Forest).

    WHAT IS FEATURE IMPORTANCE?
    In a Random Forest, importance = how much each feature reduces
    prediction error across all trees ("mean decrease in impurity").

    CAVEAT: Impurity-based importance can be biased toward high-cardinality
    features.  For production, you'd also check permutation importance.
    For this project, impurity-based is fine.
    """
    importances = model.feature_importances_
    imp_df = (
        pd.DataFrame({'Feature': feature_names, 'Importance': importances})
        .sort_values('Importance', ascending=True)
        .tail(top_n)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(
        imp_df['Feature'], imp_df['Importance'],
        color=sns.color_palette('viridis', top_n),
        edgecolor='black', linewidth=0.5,
    )
    ax.set_title('Top Feature Importances (Random Forest)', fontweight='bold')
    ax.set_xlabel('Importance (Mean Decrease in Impurity)')

    for bar, val in zip(bars, imp_df['Importance']):
        ax.text(
            bar.get_width() + 0.001,
            bar.get_y() + bar.get_height() / 2,
            f'{val:.3f}', va='center', fontsize=10,
        )

    plt.tight_layout()
    _save_and_show(fig, save_path)
    return imp_df


def plot_predictions_vs_actual(y_test, y_pred, model_name, save_path=None):
    """Scatter plot of predicted vs actual delivery times."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test, y_pred, alpha=0.3, s=10, color='#3498db')

    lo = min(y_test.min(), y_pred.min())
    hi = max(y_test.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], 'r--', lw=2, label='Perfect Prediction')

    ax.set_title(f'{model_name}: Predicted vs Actual', fontweight='bold')
    ax.set_xlabel('Actual Delivery Time (min)')
    ax.set_ylabel('Predicted Delivery Time (min)')
    ax.legend()

    plt.tight_layout()
    _save_and_show(fig, save_path)


# ─────────────────────────────────────────────────────────────────────
#  Model Comparison
# ─────────────────────────────────────────────────────────────────────

def compare_models(results_list, save_path=None):
    """
    Side-by-side comparison of all trained models.

    WHY RANDOM FOREST USUALLY BEATS LINEAR REGRESSION ON TABULAR DATA:
    1. Non-linearity: real relationships aren't perfectly linear.
    2. Interactions: RF naturally captures "distance matters MORE in
       heavy traffic" without explicit feature engineering.
    3. Robustness: outliers affect one tree, not the whole ensemble.
    4. No distributional assumptions: LR assumes normally distributed
       errors; RF doesn't.
    """
    comparison = pd.DataFrame([
        {k: v for k, v in r.items() if k != 'predictions'}
        for r in results_list
    ])

    print("\n  " + "=" * 50)
    print("  MODEL COMPARISON")
    print("  " + "=" * 50)
    print(comparison.to_string(index=False))

    # Bar-chart comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colours = ['#e74c3c', '#3498db']

    for ax, metric in zip(axes, ['RMSE', 'MAE', 'R2']):
        bars = ax.bar(
            comparison['model_name'], comparison[metric],
            color=colours, edgecolor='black',
        )
        ax.set_title(metric, fontweight='bold', fontsize=14)
        ax.set_ylabel(metric)
        for bar, val in zip(bars, comparison[metric]):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f'{val:.2f}', ha='center', va='bottom', fontweight='bold',
            )

    plt.suptitle('Model Performance Comparison', fontsize=16,
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    _save_and_show(fig, save_path)

    best = comparison.loc[comparison['RMSE'].idxmin(), 'model_name']
    print(f"\n  → Best model by RMSE: {best}")
    return comparison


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

def run_modeling(X_train, X_test, y_train, y_test, feature_names,
                 output_dir='outputs'):
    """Run the complete modelling pipeline."""
    print("\n" + "=" * 60)
    print("STEP 4: MODEL BUILDING")
    print("=" * 60)

    # ── Train ──
    print("\n--- Training Linear Regression (baseline) ---")
    lr_model = train_linear_regression(X_train, y_train)

    print("\n--- Training Random Forest ---")
    rf_model = train_random_forest(X_train, y_train)

    # ── Evaluate ──
    lr_res = evaluate_model(lr_model, X_test, y_test, "Linear Regression")
    rf_res = evaluate_model(rf_model, X_test, y_test, "Random Forest")

    # ── Compare ──
    comparison = compare_models(
        [lr_res, rf_res],
        save_path=os.path.join(output_dir, 'figures', '5_model_comparison.png'),
    )

    # ── Feature importance ──
    print("\n--- Feature Importance (Random Forest) ---")
    imp_df = plot_feature_importance(
        rf_model, feature_names,
        save_path=os.path.join(output_dir, 'figures', '6_feature_importance.png'),
    )

    # ── Predicted vs Actual ──
    plot_predictions_vs_actual(
        y_test, rf_res['predictions'], 'Random Forest',
        save_path=os.path.join(output_dir, 'figures', '7_predicted_vs_actual.png'),
    )

    # ── Persist results ──
    results_dir = os.path.join(output_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)
    comparison.to_csv(os.path.join(results_dir, 'model_comparison.csv'), index=False)
    imp_df.to_csv(os.path.join(results_dir, 'feature_importance.csv'), index=False)

    return lr_model, rf_model, comparison, imp_df
