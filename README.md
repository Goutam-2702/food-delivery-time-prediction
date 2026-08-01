# 🍔 Food Delivery Time Prediction

Predict delivery time for food orders using operational features (distance, traffic,
weather, time of day, delivery partner rating/age) and extract business insights
about what drives delays.

## Project Structure

```
ml project/
├── data/
│   └── deliverytime.csv          ← Download from Kaggle (see below)
├── notebooks/
│   └── delivery_time_prediction.py   ← Main notebook (all 6 steps)
├── src/
│   ├── data_cleaning.py          ← Step 1: Loading & cleaning
│   ├── eda.py                    ← Step 2: EDA & visualisation
│   ├── feature_engineering.py    ← Step 3: Feature engineering
│   └── modeling.py               ← Step 4: Model training & evaluation
├── outputs/
│   ├── figures/                  ← Saved EDA plots (PNG)
│   └── results/                  ← Model metrics, feature importances (CSV)
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Download the Dataset

1. Go to [Kaggle](https://www.kaggle.com/)
2. Search for **"Zomato Delivery Operations Analytics"**
3. Download the CSV and place it at `data/deliverytime.csv`

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Notebook

Open `notebooks/delivery_time_prediction.py` in VS Code — it uses `# %%` cell
markers, so VS Code treats it as an interactive Jupyter notebook. Run cells
sequentially.

Alternatively, run the entire pipeline:

```bash
python notebooks/delivery_time_prediction.py
```

## Steps

| Step | Description | Output |
|------|-------------|--------|
| 1 | Data loading, cleaning, Haversine distance, time features | Clean DataFrame |
| 2 | 4 EDA visualisations + pattern summary | PNGs in `outputs/figures/` |
| 3 | Feature encoding (ordinal + one-hot), train/test split | X_train, X_test |
| 4 | Linear Regression + Random Forest, RMSE/MAE/R² comparison | Comparison CSV |
| 5 | Business / strategy insights from model + EDA | 4 actionable insights |
| 6 | Resume-ready bullet points with real metrics | Copy-paste text |

## Tools & Libraries

- **Python 3.10+**
- **pandas** — data manipulation
- **numpy** — numerical computation
- **matplotlib + seaborn** — visualisation
- **scikit-learn** — machine learning (Linear Regression, Random Forest)

## Key Concepts Explained in Code

Each module contains detailed docstrings explaining concepts you'd be expected to
know in an interview:

- Haversine distance formula
- Median vs mean imputation
- Ordinal vs one-hot encoding
- Data leakage
- Train/test split & overfitting
- RMSE vs MAE
- Why Random Forest beats Linear Regression on tabular data
- Feature importance (mean decrease in impurity)

## License

This project is for educational / portfolio purposes.
