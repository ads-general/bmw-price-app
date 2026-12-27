"""BMW 3 Series (E90) price estimator - a Streamlit app.

Run locally with:  streamlit run app.py
"""
import streamlit as st

from predykcja import estimate_price, load_model, load_model_info

st.set_page_config(page_title="BMW 3 Series (E90) price estimator")


@st.cache_resource
def get_model_and_info():
    """Load the model once per server process, not on every click."""
    return load_model(), load_model_info()


model, info = get_model_and_info()
ranges = info["ranges"]

st.title("BMW 3 Series (E90) price estimator")
st.write(
    "Enter the details of a car to get an estimated asking price. The estimate comes from "
    f"a machine learning model trained on used car listings from Poland ({info['data_year']})."
)

production_year = st.number_input(
    "Production year",
    value=int(ranges["production_year"]["median"]),
    step=1,
    key="production_year",
)
mileage = st.number_input(
    "Mileage (km)",
    value=int(round(ranges["mileage"]["median"], -3)),
    step=1000,
    key="mileage",
)
engine_capacity = st.number_input(
    "Engine capacity (cm3)",
    value=int(ranges["engine_capacity"]["median"]),
    step=100,
    key="engine_capacity",
)
fuel_type = st.selectbox("Fuel type", info["fuel_types"], key="fuel_type")

if st.button("Estimate price", type="primary", key="estimate"):
    result = estimate_price(model, info, production_year, mileage, engine_capacity, fuel_type)
    st.metric("Estimated price", f"{result['estimated_price_pln']:,.0f} PLN")
