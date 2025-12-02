# wind.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ---------------- Paths ----------------
MODEL_PATH = r"C:\Users\shahi\OneDrive\Desktop\wind turbine notebook\turbine_failure_model.pkl"
FEATURES_PATH = r"C:\Users\shahi\OneDrive\Desktop\wind turbine notebook\feature_columns.pkl"
DATA_PATH = r"C:\Users\shahi\OneDrive\Desktop\wind_turbine_cleaned.csv"

# ---------------- Load model and feature order ----------------
model = joblib.load(MODEL_PATH)
feature_order = joblib.load(FEATURES_PATH)

# Page setup
st.set_page_config(page_title="⚡ Turbine Health Monitoring", layout="wide")
st.title("⚡ Wind Turbine Health Monitoring & Failure Forecasting")

# ---------------- Sidebar inputs ----------------
st.sidebar.header("Sensor Input Data")
def user_input_features():
    TurbineID = st.sidebar.text_input("Turbine ID", "T-001")
    WindSpeed = st.sidebar.slider("Wind Speed (m/s)", 0.0, 25.0, 12.3)
    RotorSpeed = st.sidebar.slider("Rotor Speed (RPM)", 0, 2000, 900)
    BladeAngle = st.sidebar.slider("Blade Angle (°)", 0, 45, 18)
    GearboxTemp = st.sidebar.slider("Gearbox Temperature (°C)", 0.0, 150.0, 68.0)
    GeneratorTemp = st.sidebar.slider("Generator Temperature (°C)", 0.0, 150.0, 75.0)
    Vibration = st.sidebar.slider("Vibration (mm/s)", 0.0, 20.0, 3.2)
    PowerOutput = st.sidebar.slider("Power Output (kW)", 0, 5000, 1500)
    Humidity = st.sidebar.slider("Humidity (%)", 0, 100, 55)
    AmbientTemperature = st.sidebar.slider("Ambient Temperature (°C)", -10, 50, 32)
    TimeSinceLastMaintenance = st.sidebar.slider("Days Since Last Maintenance", 0, 365, 30)

    # Derived features
    TempDiff = GeneratorTemp - GearboxTemp
    RotorToWindRatio = RotorSpeed / (WindSpeed + 1e-3)

    data = {
        'TurbineID': TurbineID,
        'WindSpeed': WindSpeed,
        'RotorSpeed': RotorSpeed,
        'BladeAngle': BladeAngle,
        'GearboxTemp': GearboxTemp,
        'GeneratorTemp': GeneratorTemp,
        'Vibration': Vibration,
        'PowerOutput': PowerOutput,
        'Humidity': Humidity,
        'AmbientTemperature': AmbientTemperature,
        'TimeSinceLastMaintenance': TimeSinceLastMaintenance,
        'TempDiff': TempDiff,
        'RotorToWindRatio': RotorToWindRatio
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# Ensure correct order & check missing
missing_features = [f for f in feature_order if f not in input_df.columns]
if missing_features:
    st.warning(f"Missing features in input: {missing_features}. They will be set to 0.")

X_new = input_df.reindex(columns=feature_order, fill_value=0)

# ---------------- Prediction ----------------
st.subheader(" Failure Prediction")
prediction = model.predict(X_new)[0]

# Check if multiclass
if hasattr(model, "classes_") and len(model.classes_) > 2:
    # Multiclass (FaultType prediction)
    fault_probs = model.predict_proba(X_new)[0]
    predicted_class = model.classes_[np.argmax(fault_probs)]
    st.error(f"⚠ ALERT: Predicted FaultType = {predicted_class}")
    st.write("Class Probabilities:")
    for cls, prob in zip(model.classes_, fault_probs):
        st.write(f"{cls}: {prob:.2f}")
else:
    # Binary (Failure yes/no)
    proba = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_new)[0][1]
        except Exception:
            pass

    if prediction == 1:
        if proba is not None:
            st.error(f"⚠ ALERT: Failure Predicted! (Probability: {proba:.2f})")
        else:
            st.error("⚠ ALERT: Failure Predicted!")
    else:
        if proba is not None:
            st.success(f" Turbine Operating Normally (Failure Probability: {proba:.2f})")
        else:
            st.success(" Turbine Operating Normally")

# ---------------- Feature importance ----------------
st.subheader(" Feature Importance")
if hasattr(model, "feature_importances_"):
    importances = model.feature_importances_
    fig_imp, ax_imp = plt.subplots(figsize=(8, 5))
    sns.barplot(x=importances, y=feature_order, ax=ax_imp)
    ax_imp.set_xlabel("Importance")
    ax_imp.set_ylabel("Feature")
    st.pyplot(fig_imp, clear_figure=True)
    plt.close(fig_imp)

# ---------------- SHAP Interpretability ----------------
st.subheader(" Model Interpretability (SHAP)")
explainer = shap.TreeExplainer(model)

# Local SHAP
st.write("**Current Prediction Explanation (Local)**")
shap_values = explainer(X_new)

if shap_values.values.ndim == 3:  # multi-output
    class_idx = 1 if len(model.classes_) > 2 else 0
    exp_local = shap.Explanation(
        values=shap_values.values[0, :, class_idx],
        base_values=shap_values.base_values[0, class_idx],
        data=shap_values.data[0],
        feature_names=shap_values.feature_names
    )
else:
    exp_local = shap_values[0]

try:
    fig_local = plt.figure(figsize=(9, 6))
    shap.plots.waterfall(exp_local, show=False)
    st.pyplot(fig_local, clear_figure=True)
    plt.close(fig_local)
except Exception as e:
    st.error(f"Local SHAP waterfall failed: {e}")

# Global SHAP
st.write("**Overall Feature Contribution (Global)**")
try:
    background_df = pd.read_csv(DATA_PATH)
    background_sample = background_df.reindex(columns=feature_order).dropna()
    background_sample = background_sample.sample(min(300, len(background_sample)), random_state=42)
except Exception:
    background_sample = X_new.copy()

shap_values_global = explainer(background_sample)

if shap_values_global.values.ndim == 3:
    class_idx = 1 if len(model.classes_) > 2 else 0
    vals_g = shap_values_global.values[:, :, class_idx]
    base_g = shap_values_global.base_values[:, class_idx]
    exp_global = shap.Explanation(
        values=vals_g,
        base_values=base_g,
        data=shap_values_global.data,
        feature_names=shap_values_global.feature_names
    )
else:
    exp_global = shap_values_global

try:
    fig_global = plt.figure(figsize=(9, 6))
    shap.summary_plot(exp_global.values, background_sample, plot_type="bar", show=False)
    st.pyplot(fig_global, clear_figure=True)
    plt.close(fig_global)
except Exception as e:
    st.warning(f"Global SHAP plot failed: {e}")

# ---------------- End of app ----------------
# Run with: streamlit run "C:\Users\shahi\PycharmProjects\PythonProject1\wind.py"
