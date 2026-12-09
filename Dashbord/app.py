import joblib
import seaborn as sns
import streamlit as st 
import matplotlib.pyplot as plt 
import numpy as np 
import pandas as pd

st.set_page_config(page_title="Smart Irrigation & Water Optimization",layout="wide")

def load_model():
    model = joblib.load(r"D:\BrainyBeam\Smart water\models\random_forest_model.joblib")
    scalar = joblib.load(r"D:\BrainyBeam\Smart water\models\scaler.pkl")
    feature = joblib.load(r"D:\BrainyBeam\Smart water\models\features.pkl")
    return model, scalar, feature


def load_data():
    df = pd.read_csv(r"D:\BrainyBeam\Smart water\datasets\irrigation_prediction.csv")
    return df


model, scalar, feature = load_model()   
df = load_data()                       

label_encoders = joblib.load(r"D:\BrainyBeam\Smart water\models\label_encoder.pkl")
onehot_columns = joblib.load(r"D:\BrainyBeam\Smart water\models\onehot_encoding.pkl")

with st.sidebar:
    st.title("Smart Irrigation & Water Optimization App")
    st.write("---")
    page = st.radio("Navigate to : ",["overview","eda","prediction"])
    st.write("---")
    st.write("Dataset : Irrigation Prediction dataset ")

if page == "overview":
    st.title("Dataset Overview")
    st.write("a sammary of dataset")
    st.write("---")

    total_records = len(df)
    high_count = int((df['Irrigation_Need'] == 'High').sum())
    low_count = int((df['Irrigation_Need'] == 'Low').sum())
    medium_count = int((df['Irrigation_Need'] == 'Medium').sum())
    st.subheader('Key Numbers')

    col1,col2,col3,col4 = st.columns(4)

    with col1:
        st.metric(label='Total Records', value=total_records)
    with col2:
        st.metric(label='High Irrigation', value=high_count)
    with col3:
        st.metric(label='Medium Irrigation', value=medium_count)
    with col4:
        st.metric(label='Low Irrigation', value=low_count)

    st.write("---")
    
    st.subheader("statestical information")
    st.write("min,max,corr,std,abg for each columns")

    st.dataframe(df.describe().round(2))

elif page == "eda":
    st.title("Data visulization")
    st.write("analysis of dataset")
    st.write("---")

    st.subheader("Irrigation Need Distribution")
    irrigation_count = df['Irrigation_Need'].value_counts()

    fig1,ax1 = plt.subplots()
    ax1.bar(irrigation_count.index, irrigation_count.values)
    ax1.set_title('Irrigation Need Distribution')
    ax1.set_xlabel('Irrigation Need')
    ax1.set_ylabel('Number of Records')
    st.pyplot(fig1)
    plt.close(fig1)
    st.write('---')

    st.subheader('2. Soil Moisture and Rainfall Analysis')
    left, right = st.columns(2)
    with left:
        fig2, ax2 = plt.subplots(figsize=(7, 5))
        sns.histplot(data=df, x='Soil_Moisture', bins=20, kde=True, ax=ax2)
        ax2.set_title('Soil Moisture Distribution')
        ax2.set_xlabel('Soil Moisture')
        ax2.set_ylabel('Number of Records')
        st.pyplot(fig2)
        plt.close(fig2)
    with right:
        fig3, ax3 = plt.subplots(figsize=(7, 5))
        sns.histplot(data=df, x='Rainfall_mm', bins=20, kde=True, ax=ax3)
        ax3.set_title('Rainfall Distribution')
        ax3.set_xlabel('Rainfall (mm)')
        ax3.set_ylabel('Number of Records')
        st.pyplot(fig3)
        plt.close(fig3)
    st.write('---')

    st.subheader('3. Soil Moisture vs Rainfall')
    fig4, ax4 = plt.subplots(figsize=(10, 5))
    sns.scatterplot(data=df, x='Soil_Moisture', y='Rainfall_mm', hue='Irrigation_Need', ax=ax4)
    ax4.set_title('Soil Moisture vs Rainfall')
    ax4.set_xlabel('Soil Moisture')
    ax4.set_ylabel('Rainfall (mm)') 
    st.pyplot(fig4)
    plt.close()
    st.write('---')

    st.subheader('4. Soil Moisture by Irrigation Need')
    fig5, ax5 = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=df, x='Irrigation_Need', y='Soil_Moisture', order=['High', 'Medium', 'Low'], ax=ax5)
    ax5.set_title('Soil Moisture vs Irrigation Need')
    ax5.set_xlabel('Irrigation Need')
    ax5.set_ylabel('Soil Moisture')
    st.pyplot(fig5)
    plt.close()
    st.write("---")

    st.subheader('5. Correlation HeatMap')
    fig6, ax6 = plt.subplots(figsize=(14, 9))
    correlation = df.select_dtypes(include=['number']).corr()
    sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5, ax=ax6)
    ax6.set_title('Correlation Heatmap of Smart Irrigation Dataset')
    plt.tight_layout()
    st.pyplot(fig6)
    plt.close(fig6)
    st.write('---')

    st.subheader("Soil Moisture analysis")
    fig7, ax7 = plt.subplots(figsize=(7, 5))
    ax7.hist(df['Soil_Moisture'], bins=20, edgecolor='black')
    ax7.set_title('Soil_Moisture Distribution')
    ax7.set_xlabel('Soil_Moisture')
    ax7.set_ylabel('Number of Records')
    st.pyplot(fig7)
    plt.close(fig7) 

elif page == "prediction":
    st.title("Smart Irrigation & Water Optimization prediction")
    st.write('Enter soil and weather information to predict the irrigation requirement.')
    st.write('---')
    st.subheader('Enter Sensor Information')

    crop_cols = [c for c in onehot_columns if c.startswith("Crop_Type_")]
    crop_options = sorted(df["Crop_Type"].unique())   

    left, right = st.columns(2)
    input_values = {}

    with left:

        input_values['Soil_Moisture'] = st.slider('Soil Moisture', min_value=8.0, max_value=65.0, value=37.0)
        stage = st.selectbox("Crop Growth Stage", df["Crop_Growth_Stage"].unique())
        crop = st.selectbox("Crop Type", crop_options)
        input_values['Rainfall_mm'] = st.slider('Rainfall (mm)', min_value=0.0, max_value=2500.0, value=1250.0)

    with right:

        input_values['Temperature_C'] = st.slider('Temperature ', min_value=12.0, max_value=42.0, value=27.0)
        input_values['Wind_Speed_kmh'] = st.slider('Wind Speed (km/h)', min_value=0.5, max_value=20.0, value=10.0)
        mulch = st.selectbox("Mulching Used",label_encoders["Mulching_Used"].classes_)
        input_values["Mulching_Used"] = label_encoders["Mulching_Used"].transform([mulch])[0]

    
    for c in onehot_columns:
        input_values[c] = 0

    input_values[f"Crop_Type_{crop}"] = 1
    input_values[f"Crop_Growth_Stage_{stage}"] = 1
    st.write('---')

    if st.button("Predict"):

        input_data = pd.DataFrame([input_values])
        input_data = input_data[feature]

        prediction = model.predict(input_data)[0]

        st.write("Raw Prediction:", prediction)

        label = label_encoders["Irrigation_Need"].inverse_transform([int(prediction)])[0]

        st.success("Predicted Irrigation Need: " + str(label))

        col_a,col_b = st.columns(2)
        with col_a:
            proba = model.predict_proba(input_data)[0]
            class_names = label_encoders["Irrigation_Need"].inverse_transform(
                model.classes_.astype(int)
            )

            fig_p, ax_p = plt.subplots(figsize=(6, 4))
            ax_p.bar(class_names, proba * 100)
            ax_p.set_title("Prediction Probability by Class")
            ax_p.set_ylabel("Probability (%)")
            ax_p.set_ylim(0, 100)
            for i, p in enumerate(proba):
                ax_p.text(i, p * 100 + 1, f"{p*100:.1f}%", ha="center")
            st.pyplot(fig_p)
            plt.close(fig_p)
        
        crop_cols = [c for c in onehot_columns if c.startswith("Crop_Type_")]
        stage_cols = [c for c in onehot_columns if c.startswith("Crop_Growth_Stage_")]
        
        with col_b:

            importances = pd.Series(model.feature_importances_, index=feature)

            crop_importance = importances[crop_cols].sum()
            stage_importance = importances[stage_cols].sum()

            importances = importances.drop(crop_cols + stage_cols)
            importances["Crop_Type"] = crop_importance
            importances["Crop_Growth_Stage"] = stage_importance
            importances = importances.sort_values()

            fig_f, ax_f = plt.subplots(figsize=(6, 4))
            ax_f.barh(importances.index, importances.values)
            ax_f.set_title("Feature Importance")
            ax_f.set_xlabel("Importance")
            st.pyplot(fig_f)
            plt.close(fig_f)