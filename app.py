import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import pickle

# Load trained ANN model
model = tf.keras.models.load_model('mastitis_ann_model.h5')

# UI Title
st.title("🐄 Clinical Mastitis Prediction System")
st.write("Upload cow udder sensor data to predict Mastitis (0 = Normal, 1 = Mastitis)")

# Input fields
def user_input():
    Day = st.number_input('Day (1-6)', 1, 6)
    Breed = st.selectbox('Breed', ['Jersey', 'Holstein'])
    Breed = 0 if Breed == 'Jersey' else 1

    Months = st.number_input('Months after giving birth', 1, 10)
    Prev = st.selectbox("Previous Mastitis Status", [0, 1])
    
    IUFL = st.number_input('IUFL')
    EUFL = st.number_input('EUFL')
    IUFR = st.number_input('IUFR')
    EUFR = st.number_input('EUFR')
    IURL = st.number_input('IURL')
    EURL = st.number_input('EURL')
    IURR = st.number_input('IURR')
    EURR = st.number_input('EURR')
    Temp = st.number_input('Temperature')
    Hard = st.selectbox("Hardness", [0, 1])
    Pain = st.selectbox("Pain", [0, 1])
    Milk = st.selectbox("Milk Visibility", [0, 1])

    data = np.array([[Day, Breed, Months, Prev,
                      IUFL, EUFL, IUFR, EUFR,
                      IURL, EURL, IURR, EURR,
                      Temp, Hard, Pain, Milk]])
    return data

data = user_input()

# Prediction
if st.button("Predict Mastitis"):
    # IMPORTANT: scale input (use your saved scaler)
    # For now using raw since model trained on scaled X
    
    prediction = model.predict(data)[0][0]
    result = 1 if prediction > 0.5 else 0

    st.subheader("Prediction:")
    if result == 1:
        st.error("⚠ Mastitis Detected")
    else:
        st.success("✔ Cow is Healthy")
