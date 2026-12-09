import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Smart Irrigation", page_icon="💧")
st.title("💧 Smart Irrigation Prediction")

# Load the model saved from your notebook (joblib.dump(rf, "random_forest_model.joblib"))
model = joblib.load("random_forest_model.joblib")

# Label encoder mappings (LabelEncoder sorts alphabetically)
growth_stages = {"Flowering": 0, "Harvest": 1, "Sowing": 2, "Vegetative": 3}
mulching = {"No": 0, "Yes": 1}
results = {0: "High", 1: "Low", 2: "Medium"}

# Inputs
soil_moisture = st.slider("Soil Moisture", 8.0, 65.0, 37.0)
stage = st.selectbox("Crop Growth Stage", list(growth_stages.keys()))
rainfall = st.slider("Rainfall (mm)", 0.0, 2500.0, 1250.0)
temperature = st.slider("Temperature (°C)", 12.0, 42.0, 27.0)
wind = st.slider("Wind Speed (km/h)", 0.5, 20.0, 10.0)
mulch = st.selectbox("Mulching Used", list(mulching.keys()))

if st.button("Predict"):
    data = pd.DataFrame([{
        "Soil_Moisture": soil_moisture,
        "Crop_Growth_Stage": growth_stages[stage],
        "Rainfall_mm": rainfall,
        "Temperature_C": temperature,
        "Wind_Speed_kmh": wind,
        "Mulching_Used": mulching[mulch],
    }])

    pred = model.predict(data)[0]
    label = results[pred]

    if label == "High":
        st.error(f"Irrigation Need: {label}")
    elif label == "Medium":
        st.warning(f"Irrigation Need: {label}")
    else:
        st.success(f"Irrigation Need: {label}")