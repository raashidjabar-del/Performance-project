
\"\"\"train_model.py
Simple end-to-end ML script for Student Performance prediction.
Usage:
1. Put your dataset CSV file named 'StudentsPerformance.csv' in the same folder as this script
   (You can rename the Kaggle dataset or download it into this folder).
2. Run: python train_model.py
Outputs:
- trained_model.joblib          (saved model)
- feature_importances.csv       (feature importance)
- model_metrics.json            (MAE, RMSE, R2)
- preprocessing_columns.json    (columns used by the model)
Notes:
- This script predicts the average score (math+reading+writing)/3 as a regression target.
- It uses pandas, scikit-learn, and joblib.
\"\"\"

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

DATA_FILE = "StudentsPerformance.csv"  # put your dataset here
OUTPUT_DIR = "."

def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f\"Dataset file not found: {path}. Please place StudentsPerformance.csv here.\")
    df = pd.read_csv(path)
    return df

def preprocess_and_split(df):
    # Create a target: average score
    required = {'math score','reading score','writing score'}
    if required.issubset(set(df.columns)):
        df['average_score'] = df[['math score','reading score','writing score']].mean(axis=1)
    else:
        raise KeyError(\"Expected columns 'math score', 'reading score', 'writing score' not found. Please check dataset column names.\")

    # Select features (drop raw score columns to predict average only from other info)
    X = df.drop(columns=['average_score','math score','reading score','writing score'], errors=False)
    y = df['average_score']

    # Basic cleaning: fill numeric NA with median, categorical NA with mode
    for col in X.select_dtypes(include=[np.number]).columns:
        X[col] = X[col].fillna(X[col].median())
    for col in X.select_dtypes(include=['object','category']).columns:
        X[col] = X[col].fillna(X[col].mode().iloc[0])

    # One-hot encode categorical features with pandas.get_dummies (keeps code simple)
    X_encoded = pd.get_dummies(X, drop_first=True)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test, X_encoded.columns.tolist()

def train_and_evaluate(X_train, X_test, y_train, y_test):
    # Scale numeric features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Baseline: Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)
    lr_metrics = {
        'mae': mean_absolute_error(y_test, y_pred_lr),
        'rmse': mean_squared_error(y_test, y_pred_lr, squared=False),
        'r2': r2_score(y_test, y_pred_lr)
    }

    # Random Forest with a small grid search
    rf = RandomForestRegressor(random_state=42)
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [None, 8, 12],
        'min_samples_split': [2,5]
    }
    grid = GridSearchCV(rf, param_grid, cv=3, scoring='neg_mean_absolute_error', n_jobs=-1)
    grid.fit(X_train, y_train)
    best_rf = grid.best_estimator_
    y_pred_rf = best_rf.predict(X_test)
    rf_metrics = {
        'mae': mean_absolute_error(y_test, y_pred_rf),
        'rmse': mean_squared_error(y_test, y_pred_rf, squared=False),
        'r2': r2_score(y_test, y_pred_rf)
    }

    return scaler, lr, lr_metrics, best_rf, rf_metrics, grid

def save_outputs(scaler, best_model, feature_columns, metrics, grid):
    # Save scaler and model
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, 'scaler.joblib'))
    joblib.dump(best_model, os.path.join(OUTPUT_DIR, 'trained_model.joblib'))

    # Save metrics
    with open(os.path.join(OUTPUT_DIR, 'model_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)

    # Save feature columns
    with open(os.path.join(OUTPUT_DIR, 'preprocessing_columns.json'), 'w') as f:
        json.dump(feature_columns, f, indent=4)

    # Feature importances (if available)
    try:
        importances = best_model.feature_importances_
        fi = sorted(zip(feature_columns, importances), key=lambda x: x[1], reverse=True)
        import pandas as pd
        fi_df = pd.DataFrame(fi, columns=['feature','importance'])
        fi_df.to_csv(os.path.join(OUTPUT_DIR, 'feature_importances.csv'), index=False)
    except Exception:
        # not all models have feature_importances_
        pass

    # Save best params from grid
    try:
        with open(os.path.join(OUTPUT_DIR, 'best_params.json'), 'w') as f:
            json.dump(grid.best_params_, f, indent=4)
    except Exception:
        pass

def main():
    print(\"Loading data...\")
    df = load_data(DATA_FILE)
    print(f\"Data loaded. Shape: {df.shape}\")\

    print(\"Preprocessing and splitting...\")
    X_train, X_test, y_train, y_test, feature_columns = preprocess_and_split(df)
    print(f\"Features after encoding: {len(feature_columns)} columns\")\

    print(\"Training and evaluating models...\")
    scaler, lr_model, lr_metrics, best_rf, rf_metrics, grid = train_and_evaluate(X_train, X_test, y_train, y_test)

    print(\"Linear Regression metrics:\", lr_metrics)
    print(\"Random Forest metrics:\", rf_metrics)

    # Choose model: prefer Random Forest if it has lower MAE
    chosen_model = best_rf if rf_metrics['mae'] <= lr_metrics['mae'] else lr_model
    chosen_metrics = rf_metrics if chosen_model is best_rf else lr_metrics

    print(\"Saving outputs...\")
    save_outputs(scaler, chosen_model, feature_columns, chosen_metrics, grid)
    print(\"Done. Outputs saved in the current folder:\") 
    print(\"- trained_model.joblib, scaler.joblib, model_metrics.json, feature_importances.csv (if available)\")

if __name__ == '__main__':
    main()
