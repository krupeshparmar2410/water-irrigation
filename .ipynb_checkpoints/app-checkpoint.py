
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Smart Irrigation", page_icon="")
st.title("Smart Irrigation & Water Optimization")
st.write("Predict irrigation needs using Machine Learning.")


data = pd.read_csv("irrigation_prediction.csv")


features = [
    "Soil_Moisture",
    "Temperature_C",
    "Rainfall_mm",
    "Soil_Type",
    "Crop_Type"
]

X = pd.get_dummies(data[features], dtype=int)
y = data["Irrigation_Need"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42,stratify=y)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

from sklearn.metrics import classification_report, confusion_matrix

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClass Distribution:")
print(y.value_counts())
st.sidebar.header("Sensor Inputs")  

soil_moisture = st.sidebar.slider(
    "Soil Moisture (%)", 0, 100, 25
)
temperature = st.sidebar.slider(
    "Temperature (°C)", 0, 50, 30
)
rainfall = st.sidebar.slider(
    "Rainfall (mm)", 0, 50, 2
)

soil_type = st.sidebar.selectbox(
    "Soil Type", sorted(data["Soil_Type"].unique())
)
crop_type = st.sidebar.selectbox(
    "Crop Type", sorted(data["Crop_Type"].unique())
)


row = data.drop("Irrigation_Need", axis=1).iloc[0].copy()


row["Soil_Moisture"] = soil_moisture
row["Temperature_C"] = temperature
row["Rainfall_mm"] = rainfall
row["Soil_Type"] = soil_type
row["Crop_Type"] = crop_type


if st.button("Predict Irrigation"):

    new_data = pd.DataFrame([{
        "Soil_Moisture": soil_moisture,
        "Temperature_C": temperature,
        "Rainfall_mm": rainfall,
        "Soil_Type": soil_type,
        "Crop_Type": crop_type
    }])

    input_data = pd.get_dummies(new_data, dtype=int)
    input_data = input_data.reindex(
        columns=X.columns,
        fill_value=0
    )

    need = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    # st.subheader("Prediction Results")
    # st.metric("Irrigation Need", str(need))

    # st.write("Prediction probabilities:")
    # for label, probability in zip(model.classes_, probabilities):
    #     st.write(f"{label}: {probability * 100:.2f}%")

    st.metric(
        "Model Accuracy",
        f"{accuracy_score(y_test, model.predict(X_test)) * 100:.2f}%"
    )

    if soil_moisture >= 40 and rainfall >= 10:
        decision = "Skip Irrigation"
        water = 0
    elif need == "High":
        decision = "Irrigate Today"
        water = 15
    elif need == "Medium":
        decision = "Irrigate Today"
        water = 10
    else:
        decision = "Irrigate Today"
        water = 5

    if decision == "Skip Irrigation":
        st.warning(decision)
    else:
        st.success(decision)

    st.metric("Water Required", f"{water} mm")

    water_litres = water * 10000
    st.metric("Water for 1 Hectare", f"{water_litres:,.0f} litres")

    st.caption(
        "Water amounts and sensor thresholds are illustrative "
        "project rules, not validated agricultural recommendations."
    )
