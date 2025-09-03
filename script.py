import streamlit as st
import numpy as np
import pickle

# Load model and scaler
with open("NB_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open("scaler.pkl", "rb") as scaler_file:
    scaler = pickle.load(scaler_file)

st.title("🍷 Wine Quality Prediction App")
st.markdown("Enter the wine features below to predict the quality.")

# Input sliders
fixed_acidity = st.slider("Fixed Acidity", 4.0, 16.0, 7.0)
volatile_acidity = st.slider("Volatile Acidity", 0.1, 1.5, 0.5)
citric_acid = st.slider("Citric Acid", 0.0, 1.0, 0.3)
residual_sugar = st.slider("Residual Sugar", 0.5, 15.0, 2.5)
chlorides = st.slider("Chlorides", 0.01, 0.2, 0.05)
free_sulfur_dioxide = st.slider("Free Sulfur Dioxide", 1.0, 70.0, 15.0)
total_sulfur_dioxide = st.slider("Total Sulfur Dioxide", 6.0, 300.0, 46.0)
density = st.slider("Density", 0.9900, 1.0050, 0.9960)
pH = st.slider("pH", 2.5, 4.5, 3.2)
sulphates = st.slider("Sulphates", 0.2, 2.0, 0.6)
alcohol = st.slider("Alcohol", 8.0, 15.0, 10.0)

# Prepare input array
input_data = np.array([[fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
                        chlorides, free_sulfur_dioxide, total_sulfur_dioxide, density,
                        pH, sulphates, alcohol]])

# Scale input
scaled_input = scaler.transform(input_data)

# Predict
if st.button("Predict Quality"):
    prediction = model.predict(scaled_input)[0]
    if prediction == 1:
        st.success("✅ Good Quality Wine!")
    else:
        st.error("❌ Poor Quality Wine.")
