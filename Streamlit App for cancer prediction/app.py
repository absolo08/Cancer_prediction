import streamlit as st
import numpy as np
import joblib

# Set page config early
st.set_page_config(page_title="Cancer Prediction App", layout="centered")

# Load the trained model
model = joblib.load(r'c:\Users\PC\Downloads\jaja.pkl')  # raw string to avoid path error

# App title and intro
st.title("🧬 Breast Cancer Prediction")
st.markdown("Fill in the features below to predict if the tumor is malignant or benign.")

# Define feature names
feature_names = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean',
    'compactness_mean', 'concavity_mean', 'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
    'compactness_se', 'concavity_se', 'concave_points_se', 'symmetry_se', 'fractal_dimension_se',
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst',
    'compactness_worst', 'concavity_worst', 'concave_points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

# Layout
col1, col2 = st.columns(2)
inputs = []

# Input fields
for i, feature in enumerate(feature_names):
    with (col1 if i % 2 == 0 else col2):
        value = st.number_input(feature.replace('_', ' ').title(), step=0.01, format="%.4f")
        inputs.append(value)

st.markdown("⬆️ Enter all values and click **Predict**")

# Prediction
if st.button("Predict"):
    try:
        input_array = np.array([inputs])
        st.write("Input shape:", input_array.shape)
        prediction = model.predict(input_array)[0]

        if prediction == 1:
            st.error("Prediction: 🚨 **Malignant (Cancer)**")
        else:
            st.success("Prediction: ✅ **Benign (Not Cancer)**")
    except Exception as e:
        st.warning(f"An error occurred: {e}")