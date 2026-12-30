"""Tests of the prediction logic. They need only pandas, scikit-learn and joblib.

Run with pytest:      python -m pytest -q
or without pytest:    python tests/test_predykcja.py

The tests do not hard-code a price, so they keep passing after the model file
is replaced with a retrained one.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predykcja import (  # noqa: E402
    INFO_PATH,
    MODEL_PATH,
    build_input,
    estimate_price,
    load_model,
    load_model_info,
)

MODEL = load_model()
INFO = load_model_info()
REFERENCE_CAR = {"production_year": 2008, "mileage": 200000, "engine_capacity": 2000, "fuel_type": "Diesel"}


def expect_value_error(**changes):
    car = {**REFERENCE_CAR, **changes}
    try:
        estimate_price(MODEL, INFO, **car)
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for {changes}")


def test_model_files_exist():
    assert MODEL_PATH.is_file()
    assert INFO_PATH.is_file()


def test_model_info_has_what_the_app_needs():
    assert INFO["features"] == ["production_year", "mileage", "engine_capacity", "fuel_type"]
    assert "Diesel" in INFO["fuel_types"]
    for name in ("production_year", "mileage", "engine_capacity"):
        limits = INFO["ranges"][name]
        assert limits["min"] <= limits["median"] <= limits["max"]
    assert INFO["rmse_test"] > 0
    assert INFO["data_year"] == 2020
    for key in ("model_type", "n_offers", "trained_on"):
        assert key in INFO
    for library in ("python", "scikit-learn", "pandas", "numpy", "joblib"):
        assert library in INFO["versions"]


def test_model_is_a_single_scikit_learn_pipeline():
    from sklearn.pipeline import Pipeline

    assert isinstance(MODEL, Pipeline)


def test_input_has_the_training_columns_in_order():
    row = build_input(INFO, **REFERENCE_CAR)
    assert list(row.columns) == INFO["features"]
    assert len(row) == 1


def test_reference_car_gets_a_sensible_price():
    result = estimate_price(MODEL, INFO, **REFERENCE_CAR)
    assert 5000 < result["estimated_price_pln"] < 80000
    assert result["low_pln"] < result["estimated_price_pln"] < result["high_pln"]
    assert abs((result["high_pln"] - result["low_pln"]) - 2 * result["rmse_pln"]) < 0.05
    assert result["warnings"] == []


def test_result_is_ready_for_json():
    result = estimate_price(MODEL, INFO, **REFERENCE_CAR)
    assert json.loads(json.dumps(result)) == result


def test_same_input_gives_same_price():
    first = estimate_price(MODEL, INFO, **REFERENCE_CAR)
    second = estimate_price(MODEL, INFO, **REFERENCE_CAR)
    assert first == second


def test_newer_car_with_lower_mileage_is_more_expensive():
    newer = estimate_price(MODEL, INFO, 2011, 100000, 2000, "Diesel")
    older = estimate_price(MODEL, INFO, 2006, 300000, 2000, "Diesel")
    assert newer["estimated_price_pln"] > older["estimated_price_pln"]


def test_every_fuel_type_from_model_info_works():
    for fuel_type in INFO["fuel_types"]:
        result = estimate_price(MODEL, INFO, 2008, 200000, 2000, fuel_type)
        assert result["estimated_price_pln"] > 0


def test_numbers_sent_as_text_are_accepted():
    as_text = estimate_price(MODEL, INFO, "2008", "200000", "2000", "Diesel")
    as_numbers = estimate_price(MODEL, INFO, **REFERENCE_CAR)
    assert as_text == as_numbers


def test_values_outside_training_data_give_warnings():
    result = estimate_price(MODEL, INFO, 2008, 900000, 2000, "Diesel")
    assert any("Mileage" in message for message in result["warnings"])
    result = estimate_price(MODEL, INFO, 2013, 200000, 4400, "Diesel")
    assert len(result["warnings"]) == 2
    assert "2013" in result["warnings"][0]


def test_price_range_never_goes_below_zero():
    result = estimate_price(MODEL, INFO, 2004, 1000000, 2000, "Diesel")
    assert result["low_pln"] >= 0
    assert result["high_pln"] >= 0
    if result["estimated_price_pln"] <= 0:
        assert any("zero or less" in message for message in result["warnings"])


def test_wrong_values_raise_value_error():
    expect_value_error(fuel_type="Electric")
    expect_value_error(mileage="abc")
    expect_value_error(mileage=None)
    expect_value_error(mileage=-5)
    expect_value_error(engine_capacity=float("nan"))
    expect_value_error(production_year=True)


def test_requirements_pin_the_versions_the_model_was_saved_with():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    pins = dict(re.findall(r"^([A-Za-z0-9_.-]+)==([^\s#]+)", requirements, flags=re.MULTILINE))
    for library in ("scikit-learn", "pandas", "numpy", "joblib"):
        assert pins.get(library) == INFO["versions"][library], library


if __name__ == "__main__":
    tests = [(name, function) for name, function in sorted(globals().items())
             if name.startswith("test_") and callable(function)]
    for name, function in tests:
        function()
        print("ok  ", name)
    print(f"{len(tests)} tests passed")
