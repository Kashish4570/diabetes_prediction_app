import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("🤖 Diabetes Prediction App")
st.write("Enter the following details to predict diabetes risk:")

# Inputs
preg = st.number_input("Pregnancies", 0, 20, 1)
glu = st.number_input("Glucose Level", 0, 200, 90)
bp = st.number_input("Blood Pressure", 0, 150, 70)
skin = st.number_input("Skin Thickness", 0, 100, 20)
ins = st.number_input("Insulin Level", 0, 900, 79)
bmi = st.number_input("BMI", 0.0, 70.0, 23.5)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.35)
age = st.number_input("Age", 1, 120, 25)

if st.button("Predict"):
    input_data = np.array([[preg, glu, bp, skin, ins, bmi, dpf, age]])
    scaled_data = scaler.transform(input_data)   # ✅ scaling correctly
    prediction = model.predict(scaled_data)

    if prediction[0] == 1:
        st.error("⚠️ The person is likely to have diabetes.")
    else:
        st.success("✅ The person is not likely to have diabetes.")

