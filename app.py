"""BMW 3 Series (E90) price estimator - a Streamlit app.

Run locally with:  streamlit run app.py
"""
import streamlit as st

from predykcja import estimate_price, load_model, load_model_info

st.set_page_config(page_title="BMW 3 Series (E90) price estimator")

# Hard limits of the form fields. A value inside these limits but outside the
# training data is still accepted - the app only shows a warning.
FIELD_LIMITS = {
    "production_year": (2004, 2013),
    "mileage": (0, 1_000_000),
    "engine_capacity": (1000, 4500),
}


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
st.caption("Educational project. This is not a valuation tool.")

production_year = st.number_input(
    "Production year",
    min_value=FIELD_LIMITS["production_year"][0],
    max_value=FIELD_LIMITS["production_year"][1],
    value=int(ranges["production_year"]["median"]),
    step=1,
    key="production_year",
    help=f"Training data: {int(ranges['production_year']['min'])} - {int(ranges['production_year']['max'])}",
)
mileage = st.number_input(
    "Mileage (km)",
    min_value=FIELD_LIMITS["mileage"][0],
    max_value=FIELD_LIMITS["mileage"][1],
    value=int(round(ranges["mileage"]["median"], -3)),
    step=1000,
    key="mileage",
    help=f"Training data: {int(ranges['mileage']['min']):,} - {int(ranges['mileage']['max']):,} km",
)
engine_capacity = st.number_input(
    "Engine capacity (cm3)",
    min_value=FIELD_LIMITS["engine_capacity"][0],
    max_value=FIELD_LIMITS["engine_capacity"][1],
    value=int(ranges["engine_capacity"]["median"]),
    step=100,
    key="engine_capacity",
    help=f"Training data: {int(ranges['engine_capacity']['min']):,} - {int(ranges['engine_capacity']['max']):,} cm3",
)
fuel_type = st.selectbox("Fuel type", info["fuel_types"], key="fuel_type")

if st.button("Estimate price", type="primary", key="estimate"):
    result = estimate_price(model, info, production_year, mileage, engine_capacity, fuel_type)
    for message in result["warnings"]:
        st.warning(message)
    if result["estimated_price_pln"] > 0:
        st.metric("Estimated price", f"{result['estimated_price_pln']:,.0f} PLN")
        st.write(
            f"Likely range: {result['low_pln']:,.0f} - {result['high_pln']:,.0f} PLN "
            f"(the estimate plus or minus the typical model error, RMSE {result['rmse_pln']:,.0f} PLN)."
        )

with st.expander("About this model"):
    st.markdown(
        f"""
- **Purpose:** an educational project that shows how to deploy a machine learning model. It is not a valuation tool.
- **Data:** {info['n_offers']:,} listings of used BMW 3 Series (E90) cars collected in Poland in {info['data_year']}. These are asking prices, and the market has changed since then.
- **Model:** {info['model_type']} trained with scikit-learn {info['versions']['scikit-learn']} on {info['trained_on']}.
- **Inputs:** production year, mileage, engine capacity and fuel type. Condition, equipment, accident history and body type are not included.
- **Accuracy:** the typical error on test data (RMSE) is {info['rmse_test']:,.0f} PLN, so a single estimate can be off by several thousand PLN.
- **Training data ranges:** production year {int(ranges['production_year']['min'])} - {int(ranges['production_year']['max'])}, mileage {int(ranges['mileage']['min']):,} - {int(ranges['mileage']['max']):,} km, engine capacity {int(ranges['engine_capacity']['min']):,} - {int(ranges['engine_capacity']['max']):,} cm3. Outside these ranges the app shows a warning.
"""
    )
