# Water Quality Prediction and Analysis

**VOIS AICTE Batch 2 (2026–2027) — Major Project**

An end-to-end machine learning classification project that predicts drinking water potability (`Potability`: `1` = Potable, `0` = Non-Potable) from 9 physicochemical measurements using the provided `water_potability.csv` dataset (`3,276` samples).

## Project Structure

```text
water-quality-prediction/
├── data/
│   └── water_potability.csv          # Exact dataset provided (3,276 rows x 10 columns)
├── models/
│   ├── best_water_quality_model.joblib
│   ├── logistic_regression.joblib
│   ├── logistic_regression_balanced.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   ├── random_forest_balanced.joblib
│   └── model_metadata.json
├── notebooks/
│   └── water_quality_prediction.ipynb # Executed notebook with charts, metrics & Q&A
├── outputs/
│   ├── 01_missing_and_class_balance.png
│   ├── 02_feature_distributions.png
│   ├── 03_feature_boxplots.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_model_comparison.png
│   ├── 06_confusion_matrices.png
│   ├── 07_feature_importance.png
│   ├── model_comparison.csv
│   └── feature_importance.csv
├── src/
│   ├── __init__.py
│   ├── build_and_run_notebook.py     # Builds, executes, and saves the .ipynb
│   ├── charts.py                     # Matplotlib/Seaborn + OpenCV fallback charts
│   └── predict.py                    # CLI utility to score new water readings
├── requirements.txt
└── README.md
```

## Key Results (Held-Out Stratified 20% Test Split — 656 Samples)

| Model | CV F1 | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Balanced)** | **0.5398** | 0.6494 | 0.5691 | 0.4180 | **0.4820** | **0.6597** |
| Decision Tree | 0.5015 | 0.5960 | 0.4813 | 0.4531 | 0.4668 | 0.5703 |
| Logistic Regression (Balanced) | 0.4155 | 0.5244 | 0.4146 | **0.5312** | 0.4658 | 0.5474 |
| Random Forest | 0.4575 | **0.6631** | **0.6378** | 0.3164 | 0.4230 | 0.6566 |
| Logistic Regression | 0.0000 | 0.6098 | 0.0000 | 0.0000 | 0.0000 | 0.5481 |

- **Missing Values (Leakage-Safe)**: `Sulfate` (`781` / `23.84%`), `ph` (`491` / `14.99%`), and `Trihalomethanes` (`162` / `4.95%`) are imputed via `SimpleImputer(strategy="median")` fitted strictly inside each scikit-learn `Pipeline` on `X_train`.
- **Top Tree Features (`Random Forest (Balanced)`)**: `ph` (`0.1311`), `Sulfate` (`0.1250`), `Hardness` (`0.1202`), `Chloramines` (`0.1162`), `Solids` (`0.1132`).

## How to Run

1. **Rebuild and execute the full notebook, charts, and saved models**:
   ```bash
   python src/build_and_run_notebook.py
   ```
2. **Run CLI predictions with the saved best pipeline**:
   ```bash
   python src/predict.py
   python src/predict.py --ph 7.1 --hardness 190 --solids 18500 --chloramines 7.0 --sulfate 330 --conductivity 410 --organic-carbon 13.5 --trihalomethanes 65 --turbidity 3.8
   ```

> **Disclaimer**: Predictions are strictly for exploratory screening. The dataset excludes pathogens (*E. coli*, viruses), heavy metals, and pesticides, so model outputs cannot prove water is safe to drink without certified laboratory testing.
