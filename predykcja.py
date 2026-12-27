"""Prediction logic shared by the Streamlit app, the API and the tests.

There are no Streamlit imports here, so every function can be called and
tested with plain Python (pandas + scikit-learn + joblib are enough).
"""
import json
import math
from pathlib import Path

import joblib
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent / "model"
MODEL_PATH = MODEL_DIR / "model_cena_bmw.joblib"
INFO_PATH = MODEL_DIR / "model_info.json"

NUMERIC_LABELS = {
    "production_year": "Production year",
    "mileage": "Mileage",
    "engine_capacity": "Engine capacity",
}


def load_model(path=MODEL_PATH):
    """Load the trained scikit-learn pipeline (preprocessing + model in one file).

    joblib files can run code while loading, so load only files you created yourself.
    """
    return joblib.load(path)


def load_model_info(path=INFO_PATH):
    """Load the small JSON file saved next to the model (features, ranges, RMSE, versions)."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _to_number(name, value):
    """Convert a form or JSON value to float; reject text, empty values and infinity."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, got {value!r}.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}.") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if number < 0:
        raise ValueError(f"{name} cannot be negative, got {value!r}.")
    return number


def _format(name, number):
    """Years without a thousands separator, everything else with one."""
    if name == "production_year":
        return str(int(number))
    return f"{number:,.0f}"


def build_input(info, production_year, mileage, engine_capacity, fuel_type):
    """Return a one-row DataFrame with exactly the columns the model was trained on."""
    if fuel_type not in info["fuel_types"]:
        raise ValueError(f"fuel_type must be one of {info['fuel_types']}, got {fuel_type!r}.")
    row = {
        "production_year": _to_number("production_year", production_year),
        "mileage": _to_number("mileage", mileage),
        "engine_capacity": _to_number("engine_capacity", engine_capacity),
        "fuel_type": fuel_type,
    }
    return pd.DataFrame([row])[info["features"]]


def range_warnings(info, row):
    """List the values that lie outside the training data (the model extrapolates there)."""
    warnings = []
    for name, label in NUMERIC_LABELS.items():
        value = float(row[name].iloc[0])
        limits = info["ranges"][name]
        if value < limits["min"] or value > limits["max"]:
            warnings.append(
                f"{label} {_format(name, value)} is outside the training data "
                f"({_format(name, limits['min'])} - {_format(name, limits['max'])}). "
                "The estimate may be unreliable."
            )
    return warnings


def estimate_price(model, info, production_year, mileage, engine_capacity, fuel_type):
    """Estimate the price and describe how much to trust it.

    Returns a dictionary with the price in PLN, a range of plus/minus the model
    error on test data (RMSE) and a list of warnings. Raises ValueError for
    values that are not numbers or for an unknown fuel type.
    """
    row = build_input(info, production_year, mileage, engine_capacity, fuel_type)
    price = float(model.predict(row)[0])
    rmse = float(info["rmse_test"])
    warnings = range_warnings(info, row)
    if price <= 0:
        warnings.append(
            "The model returned a price of zero or less. These values are too far "
            "from the training data to give a usable estimate."
        )
    return {
        "estimated_price_pln": round(price, 2),
        "low_pln": round(max(price - rmse, 0.0), 2),
        "high_pln": round(max(price + rmse, 0.0), 2),
        "rmse_pln": round(rmse, 2),
        "warnings": warnings,
    }
