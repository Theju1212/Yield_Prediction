import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

# --- Page Config ---
st.set_page_config(page_title="Crop Yield Predictor 🌾", page_icon="🌱", layout="wide")

# --- Load data & model ---
@st.cache_data
def load_data():
    return pd.read_csv("notebooks/data/processed/processed_features_ahmedabad_vadodara_2023_24.csv")

@st.cache_resource
def load_model():
    return joblib.load("models/xgb_yield_model.pkl")

df = load_data()
model = load_model()

# --- Sidebar ---
st.sidebar.title("📌 How to Use")
st.sidebar.markdown("""
1. Select **District** and **Crop**
2. Enter feature values
3. Click **Predict Yield**
4. View prediction, feature importance & charts
""")

st.sidebar.info("💡 Tip: Try changing `area_ha` to see how yield changes.")

# --- Title ---
st.markdown("<h1 style='text-align:center;'>🌾 Crop Yield Prediction Dashboard</h1>", unsafe_allow_html=True)
st.write("Use this tool to predict crop yield based on soil, weather, and NDVI features.")

# --- User Inputs ---
st.subheader("📥 Enter Features")

# Category inputs
col1, col2 = st.columns(2)
with col1:
    district = st.selectbox("District", df['district'].unique())
with col2:
    crop = st.selectbox("Crop", df['crop'].unique())

# Numeric features in two columns
colA, colB = st.columns(2)
with colA:
    area_ha = st.number_input("Area (ha)", min_value=0.0, value=1.0)
    production_tonnes = st.number_input("Production (tonnes)", min_value=0.0, value=1.0)
    soil_pH = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=7.0)
    soil_OC_gkg = st.number_input("Soil OC (g/kg)", min_value=0.0, value=5.0)
    cum_rainfall_mm = st.number_input("Cumulative Rainfall (mm)", min_value=0.0, value=500.0)
    gdd = st.number_input("Growing Degree Days (GDD)", min_value=0.0, value=1500.0)
with colB:
    ndvi_auc = st.number_input("NDVI AUC", min_value=0.0, value=0.5)
    ndvi_count = st.number_input("NDVI Count", min_value=0, value=10)
    ndvi_max = st.number_input("NDVI Max", min_value=0.0, value=0.8)
    ndvi_mean = st.number_input("NDVI Mean", min_value=0.0, value=0.5)
    rainfall = st.number_input("Recent Rainfall (mm)", min_value=0.0, value=50.0)
    soil_moisture = st.number_input("Soil Moisture", min_value=0.0, value=0.2)
    temperature = st.number_input("Temperature (°C)", min_value=-10.0, value=25.0)

# Prepare input row
feature_cols = ['district','crop','area_ha','production_tonnes',
                'soil_pH','soil_OC_gkg','cum_rainfall_mm','gdd',
                'ndvi_auc','ndvi_count','ndvi_max','ndvi_mean',
                'rainfall','soil_moisture','temperature']

input_data = pd.DataFrame([[
    district, crop, area_ha, production_tonnes,
    soil_pH, soil_OC_gkg, cum_rainfall_mm, gdd,
    ndvi_auc, ndvi_count, ndvi_max, ndvi_mean,
    rainfall, soil_moisture, temperature
]], columns=feature_cols)

# One-hot encode
input_encoded = pd.get_dummies(input_data, columns=['district','crop'])
model_features = model.get_booster().feature_names
for col in model_features:
    if col not in input_encoded.columns:
        input_encoded[col] = 0
input_encoded = input_encoded[model_features]

# --- Predict & Show Results ---
if st.button("🔮 Predict Yield", use_container_width=True):
    pred = model.predict(input_encoded)[0]
    st.success(f"### ✅ Predicted yield: **{pred:.2f} t/ha**")

    st.subheader("📋 Entered Features")
    st.dataframe(input_data.T.rename(columns={0:"value"}))

    # --- Feature Importance ---
    st.subheader("📊 Feature Importance")
    booster = model.get_booster()
    importance = booster.get_score(importance_type='gain')
    if importance:
        imp_df = pd.DataFrame(list(importance.items()), columns=["feature","importance"]).sort_values("importance", ascending=False)
        fig, ax = plt.subplots(figsize=(6,4))
        ax.barh(imp_df["feature"], imp_df["importance"])
        ax.set_xlabel("Importance (Gain)")
        ax.set_ylabel("Feature")
        ax.invert_yaxis()
        st.pyplot(fig)
    else:
        st.info("Feature importance not available.")

    # --- Yield vs Area ---
    st.subheader("📈 Predicted Yield vs Area")
    test_areas = np.linspace(0.5, 10, 20)
    sim_preds = []
    for a in test_areas:
        tmp = input_data.copy()
        tmp['area_ha'] = a
        tmp_enc = pd.get_dummies(tmp, columns=['district','crop'])
        for col in model_features:
            if col not in tmp_enc.columns:
                tmp_enc[col] = 0
        tmp_enc = tmp_enc[model_features]
        sim_preds.append(model.predict(tmp_enc)[0])

    fig2, ax2 = plt.subplots(figsize=(6,4))
    ax2.plot(test_areas, sim_preds, marker='o')
    ax2.set_xlabel("Area (ha)")
    ax2.set_ylabel("Predicted Yield (t/ha)")
    st.pyplot(fig2)
