"""CLI helper to predict drinking water potability using the saved pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_water_quality_model.joblib"
DEFAULT_META_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]


def load_model(model_path: Path = DEFAULT_MODEL_PATH):
    """Load the serialized scikit-learn Pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. Run src/build_and_run_notebook.py first."
        )
    return joblib.load(model_path)


def predict_samples(samples: pd.DataFrame, model_path: Path = DEFAULT_MODEL_PATH) -> pd.DataFrame:
    """Predict potability class and probability for one or more water samples."""
    model = load_model(model_path)
    X = samples[FEATURES].copy()
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]
    out = samples.copy()
    out["Predicted_Potability"] = preds
    out["Prediction_Label"] = ["Potable (1)" if int(p) == 1 else "Non-Potable (0)" for p in preds]
    out["Potable_Probability"] = np.round(probs, 4)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict water potability from physicochemical readings.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to saved .joblib pipeline.")
    parser.add_argument("--csv", type=Path, help="Optional CSV file containing water samples to score.")
    parser.add_argument("--ph", type=float, default=np.nan)
    parser.add_argument("--hardness", type=float, default=np.nan)
    parser.add_argument("--solids", type=float, default=np.nan)
    parser.add_argument("--chloramines", type=float, default=np.nan)
    parser.add_argument("--sulfate", type=float, default=np.nan)
    parser.add_argument("--conductivity", type=float, default=np.nan)
    parser.add_argument("--organic-carbon", type=float, default=np.nan)
    parser.add_argument("--trihalomethanes", type=float, default=np.nan)
    parser.add_argument("--turbidity", type=float, default=np.nan)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.csv:
        df = pd.read_csv(args.csv)
    else:
        single = {
            "ph": args.ph,
            "Hardness": args.hardness,
            "Solids": args.solids,
            "Chloramines": args.chloramines,
            "Sulfate": args.sulfate,
            "Conductivity": args.conductivity,
            "Organic_carbon": args.organic_carbon,
            "Trihalomethanes": args.trihalomethanes,
            "Turbidity": args.turbidity,
        }
        if all(pd.isna(v) for v in single.values()):
            df = pd.DataFrame(
                [
                    {
                        "Sample": "Demo WHO-Range Reading",
                        "ph": 7.1,
                        "Hardness": 190.0,
                        "Solids": 18500.0,
                        "Chloramines": 7.0,
                        "Sulfate": 330.0,
                        "Conductivity": 410.0,
                        "Organic_carbon": 13.5,
                        "Trihalomethanes": 65.0,
                        "Turbidity": 3.8,
                    },
                    {
                        "Sample": "Demo Partial Reading (missing Sulfate & pH)",
                        "ph": np.nan,
                        "Hardness": 215.0,
                        "Solids": 26500.0,
                        "Chloramines": 8.2,
                        "Sulfate": np.nan,
                        "Conductivity": 475.0,
                        "Organic_carbon": 16.0,
                        "Trihalomethanes": 72.0,
                        "Turbidity": 4.4,
                    },
                ]
            )
        else:
            df = pd.DataFrame([single])

    scored = predict_samples(df, model_path=args.model)
    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8")) if DEFAULT_META_PATH.exists() else {}
    if meta:
        print(f"Loaded Model: {meta.get('best_model_by_f1', 'Saved Pipeline')}")
    print(scored.to_string(index=False))
    print("\nNote: Screening prediction only -- not a substitute for certified laboratory water testing.")


if __name__ == "__main__":
    main()
