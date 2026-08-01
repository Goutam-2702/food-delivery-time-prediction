"""Save the trained model + metadata to disk so the Streamlit app can load it instantly."""
import sys, os, pickle, warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_cleaning import clean_pipeline
from src.feature_engineering import run_feature_engineering
from src.modeling import train_random_forest, evaluate_model

import numpy as np

DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'deliverytime.csv')
MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'rf_model.pkl')

print("Training model...")
df = clean_pipeline(DATA_PATH)
X_train, X_test, y_train, y_test, feature_names = run_feature_engineering(df)
rf_model = train_random_forest(X_train, y_train)
results = evaluate_model(rf_model, X_test, y_test, "Random Forest")

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
bundle = {
    'model': rf_model,
    'feature_names': feature_names,
    'metrics': {'RMSE': results['RMSE'], 'MAE': results['MAE'], 'R2': results['R2']},
    'df_summary': {
        'n_samples': len(df),
        'n_features': len(feature_names),
        'target_mean': float(df['Time_taken(min)'].mean()),
        'target_std': float(df['Time_taken(min)'].std()),
    },
    'feature_importances': dict(zip(feature_names, rf_model.feature_importances_)),
}
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(bundle, f)
print(f"\nModel saved to {MODEL_PATH}")
