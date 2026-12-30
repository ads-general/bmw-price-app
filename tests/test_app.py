"""Tests of the Streamlit app with AppTest - no browser needed.

Run with:  python -m pytest -q

AppTest runs app.py like Streamlit does, lets the test fill in the widgets
and click the button, and gives access to everything the app displayed.
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predykcja import estimate_price, load_model, load_model_info  # noqa: E402

APP_FILE = str(ROOT / "app.py")


def start_app():
    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()
    return app


def fill_form_and_click(app, production_year, mileage, engine_capacity, fuel_type):
    app.number_input(key="production_year").set_value(production_year)
    app.number_input(key="mileage").set_value(mileage)
    app.number_input(key="engine_capacity").set_value(engine_capacity)
    app.selectbox(key="fuel_type").set_value(fuel_type)
    app.button(key="estimate").click()
    app.run()
    return app


def test_app_starts_without_errors():
    app = start_app()
    assert not app.exception
    assert app.title[0].value == "BMW 3 Series (E90) price estimator"
    assert len(app.metric) == 0


def test_app_shows_the_price_from_the_model():
    app = fill_form_and_click(start_app(), 2008, 200000, 2000, "Diesel")
    expected = estimate_price(load_model(), load_model_info(), 2008, 200000, 2000, "Diesel")
    assert not app.exception
    assert app.metric[0].value == f"{expected['estimated_price_pln']:,.0f} PLN"
    assert len(app.warning) == 0


def test_app_warns_outside_training_data():
    app = fill_form_and_click(start_app(), 2008, 900000, 2000, "Diesel")
    assert not app.exception
    assert len(app.warning) >= 1
    assert "Mileage" in app.warning[0].value
