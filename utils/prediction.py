"""Validation and prediction with the saved pipeline (scaler included)."""
import joblib
import pandas as pd
from .preprocessing import COUNTS, FEATURES, MODEL, PERCENTS, YEARS, engineer


def load_model():
    model = joblib.load(MODEL)
    if list(model.feature_names_in_) != FEATURES:
        raise ValueError("The model's feature order does not match the application.")
    return model


def validate(values: dict) -> list:
    errors = []
    for col in YEARS + PERCENTS + COUNTS:
        v, name = values.get(col), col.replace("_", " ")
        top = 10 if col in YEARS else 100 if col in PERCENTS else None
        if v is None or v != v:
            errors.append(f"Enter a value for {name}.")
        elif v < 0 or (top and v > top):
            errors.append(f"{name} must be between 0 and {top}." if top else f"{name} cannot be negative.")
        elif col in COUNTS and v != int(v):
            errors.append(f"{name} must be a whole number.")
    return errors


def predict(model, values: dict, maxima: dict) -> dict:
    errors = validate(values)
    if errors:
        raise ValueError(" ".join(errors))
    scores = engineer(values, maxima)
    row = pd.DataFrame([{**values, **scores}])[FEATURES]
    proba = dict(zip(model.classes_, model.predict_proba(row)[0]))
    return {"label": "Placed" if model.predict(row)[0] == 1 else "Not Placed",
            "placed": float(proba[1]), "not_placed": float(proba[0]), "scores": scores}
