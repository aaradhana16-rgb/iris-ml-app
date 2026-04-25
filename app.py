import streamlit as st
import numpy as np
import joblib

model = joblib.load("model.pkl")

st.title("Iris Flower Prediction 🌸")

sl = st.number_input("Sepal Length")
sw = st.number_input("Sepal Width")
pl = st.number_input("Petal Length")
pw = st.number_input("Petal Width")

if st.button("Predict"):
    features = np.array([[sl, sw, pl, pw]])
    prediction = model.predict(features)

    labels = ["Setosa", "Versicolor", "Virginica"]
    st.write("Prediction:", labels[prediction[0]])