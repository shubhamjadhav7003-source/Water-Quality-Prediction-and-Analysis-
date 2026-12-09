"""
prediction.py - Load the saved water-quality model and predict potability.

Usage (interactive):   python src/prediction.py
Usage (in Python):     from prediction import predict_water_quality
                       predict_water_quality({"ph": 7.0, "Hardness": 190, ...})

IMPORTANT: This is a student ML project. A prediction is NOT a certification of
safe drinking water. Always rely on certified laboratory testing.
"""
from pathlib import Path
import joblib
import pandas as pd

# Default model location: <project>/models/best_water_quality_model.pkl
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_water_quality_model.pkl"

# Feature order must match the training data (column names are from the CSV)
FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]

LABELS = {1: "Potable (1)", 0: "Non-Potable (0)"}

WARNING = ("WARNING: This is a machine-learning estimate based on a small public dataset. "
           "It is NOT a substitute for certified laboratory testing and must NOT be used "
           "to decide whether water is safe to drink.")


def load_model(model_path=DEFAULT_MODEL_PATH):
    """Load the saved bundle (dict with the full sklearn pipeline + metadata)."""
    return joblib.load(model_path)


def predict_water_quality(values, model_path=DEFAULT_MODEL_PATH, bundle=None):
    """
    Predict potability for ONE water sample.

    values : dict with the 9 feature names. A missing/None value is allowed -
             the saved pipeline fills it with the training-set median.
    Returns a dict with the label, class probabilities, explanation and warning.
    """
    bundle = bundle or load_model(model_path)
    row = {f: (float(values[f]) if values.get(f) is not None else float("nan")) for f in FEATURES}
    X = pd.DataFrame([row], columns=FEATURES)

    pipe = bundle["pipeline"]
    pred = int(pipe.predict(X)[0])
    proba = pipe.predict_proba(X)[0]
    p_potable = float(proba[list(pipe.classes_).index(1)])

    n_missing = sum(v != v for v in row.values())  # NaN check
    explanation = (
        f"The {bundle['model_name']} model estimates a {p_potable:.1%} probability that this sample "
        f"belongs to the 'potable' class in the training data, so it is labelled {LABELS[pred]}. "
        "The label reflects statistical patterns in this dataset only; "
        "individual measurements are not compared against drinking-water standards."
    )
    if n_missing:
        explanation += f" {n_missing} missing value(s) were filled with training-set medians."

    return {"prediction": pred, "label": LABELS[pred], "probability_potable": p_potable,
            "explanation": explanation, "warning": WARNING}


def _ask_float(name):
    """Ask for one number on the command line; blank = missing."""
    while True:
        raw = input(f"  {name}: ").strip()
        if raw == "":
            return None
        try:
            return float(raw)
        except ValueError:
            print("  Please enter a number (or press Enter to leave blank).")


def main():
    print("=== Water Quality Prediction (press Enter to leave a value blank) ===")
    values = {f: _ask_float(f) for f in FEATURES}
    result = predict_water_quality(values)
    print("\nPredicted Potability:", result["label"])
    print("Probability (potable): {:.1%}".format(result["probability_potable"]))
    print("Explanation:", result["explanation"])
    print(result["warning"])


if __name__ == "__main__":
    main()
