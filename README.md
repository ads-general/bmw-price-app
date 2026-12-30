# BMW 3 Series (E90) price estimator

A small web app that estimates the asking price of a used BMW 3 Series (E90) from four inputs: production year, mileage,
engine capacity and fuel type. Built with scikit-learn and Streamlit as an end-to-end machine learning project: from
collected listings, through a trained model, to an app anyone can open in a browser.

**Live app:** https://ads-bmw-price.streamlit.app

> Educational project. The model was trained on listings from 2020, so this is not a valuation tool.

## How it works

1. The model is a scikit-learn `Pipeline`: scaling of numeric features, one-hot encoding of the fuel type and a regression
   model, saved together in one file (`model/model_cena_bmw.joblib`).
2. `model/model_info.json` stores what the app needs to know about the model: feature names, fuel types, the ranges of the
   training data, the error on test data (RMSE) and the library versions used for training.
3. `predykcja.py` loads the model and returns the estimate with a range of plus or minus RMSE and warnings for values
   outside the training data.
4. `app.py` is the Streamlit interface: a form, a button and the result.

## Model

| | |
| --- | --- |
| Data | 1,788 listings of BMW 3 Series (E90), Poland, 2020 (after removing outliers) |
| Features | production year, mileage, engine capacity, fuel type |
| Algorithm | random forest (scikit-learn) |
| Error on test data (RMSE) | about 6,800 PLN |

Limitations: asking prices from 2020, no information about condition, equipment or accident history, and a typical error
of several thousand PLN. The training data is not part of this repository.

## Run locally

Use Python 3.11, 3.12 or 3.13: the pinned library versions do not all have ready packages outside this range.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Tests

```bash
pip install pytest
python -m pytest -q
```

`tests/test_predykcja.py` checks the prediction logic without Streamlit. `tests/test_app.py` runs the app with
Streamlit's testing tool (`AppTest`): it fills in the form, clicks the button and checks the displayed price.

## Project structure

```
app.py                      Streamlit interface
predykcja.py                loading the model and estimating the price
requirements.txt            pinned library versions
model/model_cena_bmw.joblib trained pipeline
model/model_info.json       model description used by the app
tests/                      automated tests
```

## Tech stack

Python, pandas, scikit-learn, joblib, Streamlit, Streamlit Community Cloud.
