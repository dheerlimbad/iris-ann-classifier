import streamlit as st
import tensorflow as tf
import joblib
import numpy as np


# -----------------------------
# Load model and scaler
# -----------------------------

model = tf.keras.models.load_model("iris_ann.keras")
scaler = joblib.load("scaler.pkl")


# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="Iris ANN Classifier",
    page_icon="🌸",
    layout="centered"
)


# -----------------------------
# Title
# -----------------------------

st.title("🌸 Iris Flower Classifier")
st.write("ANN-powered Iris species prediction")


# -----------------------------
# Input fields
# -----------------------------

st.subheader("Enter Flower Measurements")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input(
        "Sepal Length (cm)",
        min_value=0.0,
        value=5.1,
        step=0.1
    )

    petal_length = st.number_input(
        "Petal Length (cm)",
        min_value=0.0,
        value=1.4,
        step=0.1
    )

with col2:
    sepal_width = st.number_input(
        "Sepal Width (cm)",
        min_value=0.0,
        value=3.5,
        step=0.1
    )

    petal_width = st.number_input(
        "Petal Width (cm)",
        min_value=0.0,
        value=0.2,
        step=0.1
    )


# -----------------------------
# Prediction
# -----------------------------

if st.button("🔮 Predict Species"):

    # Create input array
    input_data = np.array([
        [
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]
    ])

    # Scale using the SAME scaler
    input_scaled = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(input_scaled, verbose=0)

    # Get predicted class
    predicted_class = np.argmax(prediction[0])

    # Class names
    class_names = [
        "Iris-setosa",
        "Iris-versicolor",
        "Iris-virginica"
    ]

    predicted_species = class_names[predicted_class]

    # Confidence
    confidence = prediction[0][predicted_class] * 100

    # Display result
    st.success(f"Prediction: {predicted_species}")

    st.metric(
        "Confidence",
        f"{confidence:.2f}%"
    )