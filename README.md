# Student Performance ML Project

This repository contains a simple end-to-end Machine Learning script to predict student performance (average of math, reading and writing scores).

## How to use
1. Put the `StudentsPerformance.csv` file (download from Kaggle) in this folder.
2. Run: `python train_model.py`
3. Outputs will be created in the same folder:
   - `trained_model.joblib`
   - `scaler.joblib`
   - `model_metrics.json`
   - `feature_importances.csv`
   - `preprocessing_columns.json`
   - `best_params.json`

## Requirements
See `requirements.txt`

## Notes
- The script creates a target column `average_score` as the mean of `math score`, `reading score`, and `writing score`.
- If your dataset column names differ, please rename them accordingly.
