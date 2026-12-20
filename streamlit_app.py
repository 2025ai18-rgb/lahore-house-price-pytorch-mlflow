"""Streamlit web app: Lahore House Price Predictor (uses the trained PyTorch MLP from Project 3)."""
import json

import streamlit as st

from predictor import OUT_DIR, load_model, get_options, to_sqft, predict_price, format_pkr

OUT = OUT_DIR

st.set_page_config(page_title="Lahore House Price Predictor (PyTorch)", page_icon="🏠", layout="centered")


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_metrics():
    path = OUT / "test_metrics.json"
    return json.loads(path.read_text()) if path.exists() else {}


model = get_model()
locations, property_types = get_options(model)
metrics = get_metrics()

st.title("🏠 Lahore House Price Predictor")
st.caption("Predicts the sale price of a house in Lahore with a PyTorch neural network (MLP), "
           "tuned with Optuna and tracked with MLflow, trained on Zameen.com listings.")

tab_predict, tab_model = st.tabs(["Predict price", "About the model"])

with tab_predict:
    col1, col2 = st.columns(2)
    with col1:
        unit = st.selectbox("Area unit", ["Marla", "Kanal", "Square feet"])
        default_area = {"Marla": 10.0, "Kanal": 1.0, "Square feet": 2700.0}[unit]
        area = st.number_input(f"Area ({unit})", min_value=0.5, max_value=100000.0,
                               value=default_area, step=1.0)
        bedrooms = st.number_input("Bedrooms", min_value=0, max_value=10, value=4, step=1)
        bathrooms = st.number_input("Bathrooms", min_value=0, max_value=10, value=4, step=1)
    with col2:
        default_loc = locations.index("DHA Phase 6") if "DHA Phase 6" in locations else 0
        location = st.selectbox("Location", locations, index=default_loc)
        default_type = property_types.index("House") if "House" in property_types else 0
        property_type = st.selectbox("Property type", property_types, index=default_type)

    area_sqft = to_sqft(area, unit)
    st.caption(f"Area used by the model: {area_sqft:,.0f} sq ft")

    if st.button("Predict price", type="primary"):
        if area_sqft < 500 or area_sqft > 11000:
            st.warning("The model was trained on houses between about 540 and 10,900 sq ft, "
                       "so this estimate may be unreliable.")
        price = predict_price(model, area_sqft, bedrooms, bathrooms, location, property_type)
        st.success(f"Estimated price: **PKR {price:,.0f}**  ({format_pkr(price)})")
        mape = metrics.get("test_mape_pct")
        if mape:
            lo, hi = price * (1 - mape / 100), price * (1 + mape / 100)
            st.write(f"Typical error on the test set is about {mape:.0f}%, so a rough range is "
                     f"**{format_pkr(lo)} to {format_pkr(hi)}**.")
        st.caption("This is an estimate from historical listing data, not a market valuation.")

with tab_model:
    st.subheader("Test set performance")
    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("R²", f"{metrics['test_r2']:.3f}")
        c2.metric("MAE", f"{metrics['test_mae'] / 1e6:.2f}M PKR")
        c3.metric("RMSE", f"{metrics['test_rmse'] / 1e6:.2f}M PKR")
        c4.metric("MAPE", f"{metrics['test_mape_pct']:.1f}%")
        st.caption("Same held-out test set as the scikit-learn pipeline in Project 2 "
                   "(GradientBoosting: R² 0.812, MAE 4.41M PKR, RMSE 9.27M PKR, MAPE 20.5%).")
        best = metrics.get("best_params")
        if best:
            st.subheader("Best hyperparameters (Optuna)")
            st.json(best)
    st.write("Features used: area, bedrooms, bathrooms, location and property type. "
             "The model is trained mostly on houses (about 95% of the data), the data is a few "
             "years old, and very expensive houses are usually under-predicted.")
    for name, caption in [("loss_curve.png", "Training and validation loss"),
                          ("pred_vs_actual.png", "Predicted vs actual price")]:
        if (OUT / name).exists():
            st.image(str(OUT / name), caption=caption)
