import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open('heart_model.pkl', 'rb'))

st.title("Heart Disease Prediction")

age = st.number_input("Age")
chol = st.number_input("Cholesterol")

if st.button("Predict"):
    prediction = model.predict([[age, chol]])
    st.success(f"Prediction: {prediction[0]}")
    