# 🌸 Iris ANN Classifier

A Deep Learning web application that uses an Artificial Neural Network (ANN) to classify Iris flowers into three species.

## 🚀 Project Overview

This project demonstrates the complete workflow of a Deep Learning classification project:

- Data preprocessing
- Feature scaling using StandardScaler
- Artificial Neural Network
- ReLU activation
- Softmax output layer
- Model evaluation
- Model serialization
- Streamlit deployment

## 🧠 Model Architecture

The ANN uses:

- Input: 4 features
- Dense Layer: 16 neurons + ReLU
- Dense Layer: 8 neurons + ReLU
- Output Layer: 3 neurons + Softmax

### Input Features

1. Sepal Length
2. Sepal Width
3. Petal Length
4. Petal Width

### Output Classes

- Iris-setosa
- Iris-versicolor
- Iris-virginica

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- Scikit-learn
- NumPy
- Joblib
- Streamlit

## 📂 Project Structure

```text
iris-ann-classifier/
│
├── app.py
├── iris_ann.keras
├── scaler.pkl
├── requirements.txt
├── README.md
└── .gitignore