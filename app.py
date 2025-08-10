import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Load saved models and scaler
model = load_model("meta_learner_incremental.h5")
scaler = joblib.load("scaler.save")
sgd = joblib.load("sgd_model.pkl")
gnb = joblib.load("gnb_model.pkl")
ht = joblib.load("ht_model.pkl")
expected_cols = joblib.load("expected_columns.pkl")

# Initialize polynomial features transformer
poly = PolynomialFeatures(degree=2, include_bias=False)

# Custom CSS for baby blue background
st.markdown(
    """
    <style>
    .stApp {
        background-color: #ADD8E6;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 5px;
    }
    .stSlider .stSliderLabel {
        color: #333;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Streamlit UI setup
st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="centered")
st.title("🩺 Heart Disease Prediction Dashboard")
st.markdown("Enter patient clinical data below to assess heart disease risk using AI.")

# User input function
def user_input_features():
    st.sidebar.header("Patient Clinical Data")
    age = st.sidebar.slider('Age', 29, 77, 52, help="Patient's age in years")
    sex = st.sidebar.radio('Sex', [1, 0], format_func=lambda x: 'Male' if x == 1 else 'Female', help="Patient's biological sex")
    cp = st.sidebar.selectbox('Chest Pain Type', ['ATA', 'NAP', 'ASY', 'TA'], help="ATA: Atypical Angina, NAP: Non-Anginal Pain, ASY: Asymptomatic, TA: Typical Angina")
    trestbps = st.sidebar.slider('Resting Blood Pressure (mm Hg)', 90, 200, 125, help="Blood pressure at rest")
    chol = st.sidebar.slider('Serum Cholesterol (mg/dl)', 100, 600, 212, help="Total cholesterol level")
    fbs = st.sidebar.radio('Fasting Blood Sugar > 120 mg/dl?', [1, 0], format_func=lambda x: 'Yes' if x == 1 else 'No', help="Fasting blood sugar > 120 mg/dl")
    restecg = st.sidebar.selectbox('Resting ECG', ['Normal', 'ST', 'LVH'], help="Normal, ST-T wave abnormality, or Left Ventricular Hypertrophy")
    thalach = st.sidebar.slider('Max Heart Rate Achieved', 70, 210, 168, help="Maximum heart rate during exercise")
    exang = st.sidebar.radio('Exercise-Induced Angina?', ['Y', 'N'], help="Angina caused by exercise")
    oldpeak = st.sidebar.slider('ST Depression (oldpeak)', 0.0, 6.2, 1.0, step=0.1, help="ST depression induced by exercise")
    slope = st.sidebar.selectbox('ST Segment Slope', ['Up', 'Flat', 'Down'], help="Slope of the peak exercise ST segment")
    ca = st.sidebar.slider('Major Vessels Colored by Fluoroscopy (CA)', 0, 3, 0, help="Number of major vessels (0-3)")
    thal = st.sidebar.selectbox('Thalassemia Type', ['Normal', 'Fixed', 'Reversible'], help="Thalassemia condition")

    data = {
        'Age': age,
        'Sex': sex,
        'ChestPainType': cp,
        'RestingBP': trestbps,
        'Cholesterol': chol,
        'FastingBS': fbs,
        'RestingECG': restecg,
        'MaxHR': thalach,
        'ExerciseAngina': exang,
        'Oldpeak': oldpeak,
        'ST_Slope': slope,
        'CA': ca,
        'Thal': thal
    }
    return pd.DataFrame(data, index=[0])

# Get user input
input_df = user_input_features()

# Display input data
st.subheader("📋 Patient Clinical Data")
st.dataframe(input_df.style.set_properties(**{'background-color': '#E6F3FA', 'border-color': '#333', 'color': '#333'}))

# Prediction button
if st.button("🔍 Predict Heart Disease Risk"):
    # Apply one-hot encoding
    input_processed = pd.get_dummies(input_df)

    # Apply polynomial features
    input_poly = poly.fit_transform(input_processed)
    input_poly = pd.DataFrame(input_poly, columns=poly.get_feature_names_out(input_processed.columns))

    # Align with expected training columns
    for col in expected_cols:
        if col not in input_poly.columns:
            input_poly[col] = 0
    input_poly = input_poly[expected_cols]

    # Scale input
    input_scaled = scaler.transform(input_poly)

    # Base model probabilities
    sgd_prob = sgd.predict_proba(input_scaled)[:, 1]
    gnb_prob = gnb.predict_proba(input_scaled)[:, 1]
    ht_prob = np.array([ht.predict_proba_one(dict(enumerate(xi))).get(1, 0.0) for xi in input_scaled])

    # Meta-model input
    meta_input = np.column_stack((sgd_prob, gnb_prob, ht_prob))

    # Predict final risk
    proba = model.predict(meta_input, verbose=0)[0][0]
    percent = proba * 100
    prediction = 'Disease' if proba > 0.5 else 'No Disease'

    # Display results
    st.markdown(f"## 🧠 Prediction: `{prediction}`")
    st.markdown(f"### 📊 Risk Probability: **{percent:.2f}%**")

    if proba > 0.5:
        st.error("💔 High risk of heart disease detected!")
        st.markdown(
            """
            **Positive Outlook**: Early detection is a powerful step! Many heart conditions are manageable with lifestyle changes, 
            medical treatment, or regular monitoring. Consult a healthcare professional to discuss personalized options and take 
            proactive steps toward a healthier heart.
            """
        )
    else:
        st.success("💚 Low risk of heart disease!")
        st.markdown(
            """
            **Great News**: Your heart appears to be in good shape! Maintain a healthy lifestyle with balanced nutrition, 
            regular exercise, and routine check-ups to keep it that way.
            """
        )

# Footer
st.markdown("---")
st.markdown("Developed with ❤️ by Vasu")