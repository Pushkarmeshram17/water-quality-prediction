"""Build and execute the Water Quality Prediction and Analysis Jupyter notebook.

Executes every code cell sequentially in a shared namespace, captures stdout,
Pandas HTML tables, and PNG charts, and writes the fully populated `.ipynb`
to `notebooks/water_quality_prediction.ipynb`.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "water_quality_prediction.ipynb"
CHART_MARKER_RE = re.compile(r"^\[CHART_IMAGE:(.+)\]$", re.MULTILINE)


def md_cell(source: str) -> dict[str, Any]:
    """Create a Jupyter markdown cell."""
    lines = [line + "\n" for line in source.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(source: str) -> dict[str, Any]:
    """Create a Jupyter code cell."""
    lines = [line + "\n" for line in source.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def _display_obj_output(obj: Any) -> dict[str, Any] | None:
    """Convert a cell return value or Pandas object into a Jupyter output dict."""
    if obj is None:
        return None
    if isinstance(obj, str):
        m = CHART_MARKER_RE.search(obj)
        if m:
            img_path = Path(m.group(1))
            if not img_path.is_absolute():
                img_path = PROJECT_ROOT / img_path
            if img_path.exists():
                b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
                return {
                    "output_type": "display_data",
                    "data": {"image/png": b64, "text/plain": [f"<Figure: {img_path.name}>"]},
                    "metadata": {},
                }
    if hasattr(obj, "to_html") and hasattr(obj, "to_string"):
        return {
            "output_type": "execute_result",
            "execution_count": None,
            "data": {"text/html": obj.to_html(classes="dataframe"), "text/plain": [obj.to_string()]},
            "metadata": {},
        }
    return {
        "output_type": "execute_result",
        "execution_count": None,
        "data": {"text/plain": [repr(obj)]},
        "metadata": {},
    }


def execute_cells(cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Execute all code cells sequentially and populate outputs."""
    import ast

    ns: dict[str, Any] = {"__name__": "__main__"}
    exec_counter = 0

    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        exec_counter += 1
        cell["execution_count"] = exec_counter
        code = "".join(cell["source"])
        buf = io.StringIO()

        tree = ast.parse(code, mode="exec")
        last_expr = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_expr = tree.body.pop()

        with contextlib.redirect_stdout(buf):
            if tree.body:
                exec(compile(tree, f"<cell-{exec_counter}>", "exec"), ns)
            result = None
            if last_expr is not None:
                expr_code = ast.Expression(body=last_expr.value)
                result = eval(compile(expr_code, f"<cell-{exec_counter}-expr>", "eval"), ns)

        outputs: list[dict[str, Any]] = []
        stdout_text = buf.getvalue()
        if stdout_text:
            outputs.append(
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": [line + "\n" for line in stdout_text.splitlines()],
                }
            )
            if outputs[-1]["text"] and not stdout_text.endswith("\n"):
                outputs[-1]["text"][-1] = outputs[-1]["text"][-1].rstrip("\n")

        disp = _display_obj_output(result)
        if disp is not None:
            if disp["output_type"] == "execute_result":
                disp["execution_count"] = exec_counter
            outputs.append(disp)

        cell["outputs"] = outputs

    return cells


def build_initial_cells() -> list[dict[str, Any]]:
    """Construct the ordered markdown and code cells for the notebook."""
    return [
        md_cell(
            """# Water Quality Prediction and Analysis

**VOIS AICTE Batch 2 (2026–2027) — Major Project**

## 1. Project Overview
Access to safe drinking water is critical to public health. Laboratory microbial and chemical testing is the gold standard, yet routine physicochemical water measurements can provide an initial screening signal when full testing is delayed or expensive.

In this notebook, we build an end-to-end **Machine Learning classification pipeline** on the provided `water_potability.csv` dataset (9 physicochemical water measurements + binary `Potability` target: `1` = Potable, `0` = Non-Potable):
1. **Explore & Clean**: Inspect rows, columns, data types, missing values, duplicates, and target class balance; isolate imputation inside pipelines to avoid test-data leakage.
2. **Visualize**: Inspect class balance, missingness, feature distributions, class-wise boxplots, and feature correlations.
3. **Prepare & Train**: Perform a stratified 80/20 train-test split and train **Logistic Regression**, **Decision Tree**, and **Random Forest** models (including class-balanced variants for imbalanced classes).
4. **Evaluate & Test**: Compare Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrices, and tree-based Feature Importances; save trained model artifacts; reload and test sample water readings; and document honest limitations."""
        ),
        code_cell(
            """import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Resolve project root cleanly regardless of where Jupyter is launched
def _find_project_root() -> Path:
    cwd = Path.cwd().resolve()
    for candidate in (cwd, cwd.parent, cwd / "water-quality-prediction"):
        if (candidate / "data" / "water_potability.csv").exists():
            return candidate
    return cwd.parent if cwd.name == "notebooks" else cwd

PROJECT_ROOT = _find_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.charts import (
    plot_class_balance_and_missing,
    plot_confusion_matrices,
    plot_correlation_heatmap,
    plot_feature_boxplots,
    plot_feature_distributions,
    plot_feature_importance,
    plot_model_comparison,
    show_chart,
)

DATA_PATH = PROJECT_ROOT / "data" / "water_potability.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 120)
print(f"Project Root : {PROJECT_ROOT}")
print(f"Dataset Path : {DATA_PATH}")"""
        ),
        md_cell(
            """---
## 2. Step 1 — Explore & Clean the Data
Let's load `data/water_potability.csv`, inspect its structure, check for duplicate rows, measure missing values across features, and examine the target class distribution."""
        ),
        code_cell(
            """df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Exact duplicate rows: {df.duplicated().sum()}")
print(f"Rows with >= 1 missing value: {df.isna().any(axis=1).sum():,} ({df.isna().any(axis=1).mean() * 100:.2f}%)")
print(f"Complete rows (no NaNs): {df.dropna().shape[0]:,}")

df.head()"""
        ),
        code_cell(
            """# Summary table: data types, non-null counts, missing counts, and missing percentages
audit_df = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "non_null": df.notna().sum(),
    "missing_count": df.isna().sum(),
    "missing_pct": (df.isna().mean() * 100).round(2),
})
audit_df"""
        ),
        code_cell(
            """# Descriptive statistics for all columns
df.describe().T.round(3)"""
        ),
        code_cell(
            """# Target class distribution
class_counts = df["Potability"].value_counts().sort_index()
class_pct = (df["Potability"].value_counts(normalize=True).sort_index() * 100).round(2)
balance_df = pd.DataFrame({
    "Label": ["Non-Potable (0)", "Potable (1)"],
    "Count": [int(class_counts[0]), int(class_counts[1])],
    "Percentage (%)": [float(class_pct[0]), float(class_pct[1])],
})
print(balance_df.to_string(index=False))

chart_01 = plot_class_balance_and_missing(df, OUTPUTS_DIR / "01_missing_and_class_balance.png")
show_chart(chart_01)"""
        ),
        md_cell(
            """### Data Cleaning Decisions (Preventing Data Leakage)
- **Duplicates**: `df.duplicated().sum()` is `0`, so no duplicate rows need removal (we still apply `df.drop_duplicates()` as a defensive cleaning step).
- **Missing Values**: `Sulfate` (781 missing, 23.84%), `ph` (491 missing, 14.99%), and `Trihalomethanes` (162 missing, 4.95%) have substantial missingness. Dropping all rows with missing values would discard 1,265 of 3,276 samples (~38.6% of the dataset).
- **Leakage-Safe Imputation**: Rather than computing global column medians before splitting (which would leak test-set distribution statistics into training), we preserve missing values now and place `SimpleImputer(strategy="median")` **inside each scikit-learn `Pipeline`** so medians are learned strictly from `X_train` during fitting."""
        ),
        code_cell(
            """# Defensive deduplication and feature/target separation
df_clean = df.drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df_clean.columns if c != "Potability"]
X = df_clean[feature_cols].copy()
y = df_clean["Potability"].astype(int).copy()

print(f"Cleaned shape: {df_clean.shape}")
print(f"Features ({len(feature_cols)}): {feature_cols}")"""
        ),
        md_cell(
            """---
## 3. Step 2 — Visualize Distributions, Spread & Correlations
Next, we visualize each physicochemical measurement across `Potability = 0` vs `Potability = 1` using histograms, boxplots, and a Pearson correlation heatmap."""
        ),
        code_cell(
            """chart_02 = plot_feature_distributions(df_clean, feature_cols, OUTPUTS_DIR / "02_feature_distributions.png")
show_chart(chart_02)"""
        ),
        code_cell(
            """chart_03 = plot_feature_boxplots(df_clean, feature_cols, OUTPUTS_DIR / "03_feature_boxplots.png")
show_chart(chart_03)"""
        ),
        code_cell(
            """corr_with_target = df_clean.corr(numeric_only=True)["Potability"].drop("Potability").sort_values(key=abs, ascending=False)
print("Pearson correlation with Potability (sorted by absolute magnitude):")
print(corr_with_target.round(4).to_string())

chart_04 = plot_correlation_heatmap(df_clean, OUTPUTS_DIR / "04_correlation_heatmap.png")
show_chart(chart_04)"""
        ),
        md_cell(
            """**Visual Inspection Insights**:
- Both classes (`0` and `1`) overlap heavily across every single feature's histogram and boxplot, with near-identical medians.
- Linear Pearson correlations with `Potability` are all very small (`|r| <= 0.034`), confirming that simple linear boundaries will struggle and motivating non-linear tree-based models."""
        ),
        md_cell(
            """---
## 4. Step 3 — Prepare & Train Classification Pipelines
We split the dataset using **stratified sampling** (`80%` train / `20%` test, `random_state=42`) so both splits preserve the 60.99% / 39.01% class ratio.

Each model is wrapped in a `Pipeline`:
- **Logistic Regression** & **Logistic Regression (Balanced)**: `SimpleImputer(median)` -> `StandardScaler()` -> `LogisticRegression`
- **Decision Tree**: `SimpleImputer(median)` -> `DecisionTreeClassifier`
- **Random Forest** & **Random Forest (Balanced)**: `SimpleImputer(median)` -> `RandomForestClassifier(n_estimators=300)`

Notice that `StandardScaler()` is used for Logistic Regression (which is scale-sensitive) and omitted for tree models (which are scale-invariant)."""
        ),
        code_cell(
            """X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"X_train: {X_train.shape}, Potable rate: {y_train.mean() * 100:.2f}%")
print(f"X_test : {X_test.shape}, Potable rate: {y_test.mean() * 100:.2f}%")

pipelines = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ]),
    "Logistic Regression (Balanced)": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ]),
    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
    ]),
    "Random Forest (Balanced)": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}
rows = []
trained_models = {}
confusion_matrices = {}

for name, pipe in pipelines.items():
    cv_res = cross_validate(
        pipe,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
    )
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    trained_models[name] = pipe
    confusion_matrices[name] = confusion_matrix(y_test, y_pred)

    rows.append({
        "Model": name,
        "CV F1": round(float(cv_res["test_f1"].mean()), 4),
        "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, y_pred)), 4),
        "F1-Score": round(float(f1_score(y_test, y_pred)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
    })

results_df = pd.DataFrame(rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)
results_df.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)
results_df"""
        ),
        md_cell(
            """---
## 5. Step 4 — Evaluate Models, Confusion Matrices & Feature Importance
Let's visualize the test-set metric comparison across all models and inspect their confusion matrices."""
        ),
        code_cell(
            """chart_05 = plot_model_comparison(results_df, OUTPUTS_DIR / "05_model_comparison.png")
show_chart(chart_05)"""
        ),
        code_cell(
            """chart_06 = plot_confusion_matrices(confusion_matrices, OUTPUTS_DIR / "06_confusion_matrices.png")
show_chart(chart_06)"""
        ),
        code_cell(
            """best_f1_name = results_df.iloc[0]["Model"]
best_acc_name = results_df.sort_values("Accuracy", ascending=False).iloc[0]["Model"]

print(f"Best F1-Score Model : {best_f1_name} (F1 = {results_df.iloc[0]['F1-Score']:.4f})")
print(f"Best Accuracy Model : {best_acc_name} (Accuracy = {results_df['Accuracy'].max():.4f})")
print()
print(f"Classification Report for {best_f1_name}:")
print(classification_report(y_test, trained_models[best_f1_name].predict(X_test), target_names=["Non-Potable (0)", "Potable (1)"]))"""
        ),
        code_cell(
            """# Feature importances from tree-based models
rf_bal_imp = pd.Series(
    trained_models["Random Forest (Balanced)"].named_steps["clf"].feature_importances_,
    index=feature_cols,
    name="Random Forest (Balanced)",
)
rf_imp = pd.Series(
    trained_models["Random Forest"].named_steps["clf"].feature_importances_,
    index=feature_cols,
    name="Random Forest",
)
dt_imp = pd.Series(
    trained_models["Decision Tree"].named_steps["clf"].feature_importances_,
    index=feature_cols,
    name="Decision Tree",
)

imp_df = pd.concat([rf_bal_imp, rf_imp, dt_imp], axis=1).sort_values("Random Forest (Balanced)", ascending=False).round(4)
imp_df.to_csv(OUTPUTS_DIR / "feature_importance.csv")
print("Tree-Based Feature Importances (Gini Importance):")
print(imp_df.to_string())

chart_07 = plot_feature_importance(
    {
        "Random Forest (Balanced)": rf_bal_imp,
        "Decision Tree": dt_imp,
    },
    OUTPUTS_DIR / "07_feature_importance.png",
)
show_chart(chart_07)"""
        ),
        md_cell(
            """---
## 6. Save Trained Models & Test Sample Water Readings
We save every trained pipeline to `models/`, designate `Random Forest (Balanced)` (highest test F1-score & ROC-AUC) as `models/best_water_quality_model.joblib`, save training metadata to `models/model_metadata.json`, reload the saved model from disk, and test sample predictions—including a held-out sample containing `NaN` values."""
        ),
        code_cell(
            """# Save all trained pipelines and metadata
def _slug(text: str) -> str:
    return text.lower().replace("(", "").replace(")", "").replace(" ", "_")

saved_paths = {}
for name, pipe in trained_models.items():
    p = MODELS_DIR / f"{_slug(name)}.joblib"
    joblib.dump(pipe, p)
    saved_paths[name] = str(p.relative_to(PROJECT_ROOT))

best_model_path = MODELS_DIR / "best_water_quality_model.joblib"
joblib.dump(trained_models[best_f1_name], best_model_path)

train_medians = {
    col: round(float(val), 4)
    for col, val in zip(feature_cols, trained_models[best_f1_name].named_steps["imputer"].statistics_)
}

metadata = {
    "best_model_by_f1": best_f1_name,
    "best_model_by_accuracy": best_acc_name,
    "features": feature_cols,
    "train_medians": train_medians,
    "dataset_rows": int(len(df_clean)),
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "model_files": saved_paths,
    "test_metrics": results_df.to_dict(orient="records"),
}
(MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

print(f"Saved best model -> {best_model_path.relative_to(PROJECT_ROOT)}")
print("Training medians learned inside imputer:")
print(json.dumps(train_medians, indent=2))"""
        ),
        code_cell(
            """# Reload saved model from disk and test sample water readings
loaded_model = joblib.load(best_model_path)

# Select distinct held-out test examples: potable (correctly screened), non-potable, and a row with NaNs
test_preds = loaded_model.predict(X_test)
pos_mask = (y_test == 1) & (test_preds == 1)
pos_idx = y_test[pos_mask].index[0] if pos_mask.any() else y_test[y_test == 1].index[0]
neg_idx = y_test[(y_test == 0) & (test_preds == 0)].index[0]
nan_candidates = X_test[X_test.isna().any(axis=1)].index.difference([pos_idx, neg_idx])
nan_test_idx = nan_candidates[0]

synthetic_who = pd.DataFrame([{
    "ph": 7.1,
    "Hardness": 190.0,
    "Solids": 18500.0,
    "Chloramines": 7.0,
    "Sulfate": 330.0,
    "Conductivity": 410.0,
    "Organic_carbon": 13.5,
    "Trihalomethanes": 65.0,
    "Turbidity": 3.8,
}])

test_batch = pd.concat([
    synthetic_who.assign(Sample="Synthetic WHO-Range Reading", Actual="N/A (Synthetic)"),
    X_test.loc[[pos_idx]].assign(Sample=f"Held-Out Test Row #{pos_idx}", Actual=f"Potable ({int(y_test.loc[pos_idx])})"),
    X_test.loc[[neg_idx]].assign(Sample=f"Held-Out Test Row #{neg_idx}", Actual=f"Non-Potable ({int(y_test.loc[neg_idx])})"),
    X_test.loc[[nan_test_idx]].assign(Sample=f"Held-Out Row #{nan_test_idx} (Has NaNs)", Actual=f"{'Potable' if int(y_test.loc[nan_test_idx]) == 1 else 'Non-Potable'} ({int(y_test.loc[nan_test_idx])})"),
], ignore_index=True)

preds = loaded_model.predict(test_batch[feature_cols])
probs = loaded_model.predict_proba(test_batch[feature_cols])[:, 1]

prediction_report = pd.DataFrame({
    "Sample": test_batch["Sample"],
    "Actual": test_batch["Actual"],
    "Predicted_Class": preds,
    "Prediction_Label": ["Potable (1)" if p == 1 else "Non-Potable (0)" for p in preds],
    "Potable_Probability": probs.round(4),
})
prediction_report"""
        ),
        md_cell(
            """---
## 7. Guiding Analysis Questions & Honest Observations

### Q1. Which columns have missing values, and how are they handled without leaking test data?
- Three feature columns contain missing values out of 3,276 total rows:
  - **`Sulfate`**: 781 missing (`23.84%`)
  - **`ph`**: 491 missing (`14.99%`)
  - **`Trihalomethanes`**: 162 missing (`4.95%`)
  - The remaining 6 features (`Hardness`, `Solids`, `Chloramines`, `Conductivity`, `Organic_carbon`, `Turbidity`) and `Potability` have `0` missing values. Overall, 1,265 rows (`38.61%`) have at least one missing measurement.
- To prevent test-data leakage, missing values are **not** filled prior to splitting. Instead, `SimpleImputer(strategy="median")` is placed inside each scikit-learn `Pipeline`, ensuring imputation medians are computed solely from `X_train` (and within each fold during 5-fold cross-validation) before transforming `X_test`.

### Q2. Are potable (1) and non-potable (0) samples balanced, and how does that affect which metrics we look at?
- No—the classes are moderately imbalanced: **`1,998` Non-Potable (`60.99%`)** vs **`1,278` Potable (`39.01%`)**.
- Because of this imbalance, **Accuracy alone is misleading**. As seen directly in our evaluation, standard `Logistic Regression` predicts `0` for every test sample and still achieves **`60.98%` Accuracy**, while scoring **`0.0000` Precision, `0.0000` Recall, and `0.0000` F1-Score** for potable water. Therefore, we must inspect **Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices** rather than relying on Accuracy alone.

### Q3. Which model gets the highest F1-score or best balance of precision and recall on the test set?
- **`Random Forest (Balanced)`** achieves the highest test **F1-Score (`0.4820`)** and highest **ROC-AUC (`0.6597`)**, with Precision `0.5691`, Recall `0.4180`, and Accuracy `64.94%`.
- Standard `Random Forest` achieves slightly higher Accuracy (`66.31%`) and Precision (`0.6378`), but misses more than two-thirds of potable samples (Recall `0.3164`, F1 `0.4230`, ROC-AUC `0.6566`). Using `class_weight="balanced"` recovers recall (`0.3164` -> `0.4180`) and yields the best overall Precision–Recall balance (`0.4820` F1-Score).

### Q4. Which water measurements have the highest feature importance in the tree-based models?
- In **`Random Forest (Balanced)`**, **`ph` (`0.1311`)** and **`Sulfate` (`0.1250`)** rank as the top two features, followed by **`Hardness` (`0.1202`)**, **`Chloramines` (`0.1162`)**, and **`Solids` (`0.1132`)**.
- In **`Decision Tree`**, **`ph` (`0.1370`)**, **`Solids` (`0.1370`)**, and **`Sulfate` (`0.1366`)** lead.
- Notably, feature importances across all 9 variables in `Random Forest (Balanced)` fall within a narrow range (`0.0960` to `0.1311`), showing that potability in this dataset depends weakly on multiple interacting measurements rather than a single dominant indicator.

### Q5. What are the main limitations of this dataset and model when thinking about real-world drinking water safety?
1. **No Microbiological or Pathogen Indicators**: The dataset measures only 9 physicochemical properties—it lacks *E. coli*/coliform counts, viruses, parasites, heavy metals (lead, arsenic, mercury), pesticides, and nitrates. Water can fall within normal pH/hardness/solids ranges and still cause acute waterborne illness.
2. **Moderate Predictive Ceiling (~65–66% Accuracy, ~0.48 F1)**: Heavy distribution overlap across classes and substantial missingness in top features (`Sulfate` 23.84%, `ph` 14.99%) limit achievable separation; median imputation also dampens true variance in missing readings, and individual samples (even synthetic WHO-range inputs) can receive low or uncertain probabilities when training distributions overlap.
3. **Asymmetric Real-World Safety Cost**: A **false positive** (predicting unsafe water as `Potable = 1`—seen in 81/400 non-potable test cases even for the best F1 model) carries direct health risks.
4. **Screening Only, Not Lab Proof**: Therefore, predictions from this model can only act as an **exploratory screening signal**, never as proof that water is safe to drink without certified laboratory microbiological and chemical testing."""
        ),
    ]


def main() -> None:
    import os

    os.chdir(PROJECT_ROOT)
    cells = build_initial_cells()
    executed_cells = execute_cells(cells)

    notebook = {
        "cells": executed_cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"Successfully executed and wrote notebook -> {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
