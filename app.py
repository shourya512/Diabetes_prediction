import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="centered",
)

# ── Train model (cached so it runs only once) ────────────────────────────────
@st.cache_resource
def train_model():
    df = pd.read_csv("diabetes.csv")
    X = df.drop(columns="Outcome", axis=1)
    Y = df["Outcome"]

    scaler = StandardScaler()
    scaler.fit(X)
    X_scaled = scaler.transform(X)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X_scaled, Y, test_size=0.2, stratify=Y, random_state=2
    )

    clf = svm.SVC(kernel="linear")
    clf.fit(X_train, Y_train)

    train_acc = accuracy_score(clf.predict(X_train), Y_train)
    test_acc  = accuracy_score(clf.predict(X_test),  Y_test)

    return clf, scaler, train_acc, test_acc

classifier, scaler, train_acc, test_acc = train_model()

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🩺 Diabetes Prediction System")
st.markdown("Enter the patient's details below to predict whether they are **diabetic or not**.")

with st.expander("ℹ️ Model Accuracy", expanded=False):
    col1, col2 = st.columns(2)
    col1.metric("Training Accuracy", f"{train_acc:.2%}")
    col2.metric("Test Accuracy",     f"{test_acc:.2%}")

st.divider()

# Input form
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies",           min_value=0,   max_value=20,  value=1,    step=1)
    glucose     = st.number_input("Glucose (mg/dL)",       min_value=0,   max_value=200, value=120,  step=1)
    blood_pres  = st.number_input("Blood Pressure (mm Hg)",min_value=0,   max_value=130, value=70,   step=1)
    skin_thick  = st.number_input("Skin Thickness (mm)",   min_value=0,   max_value=100, value=20,   step=1)

with col2:
    insulin     = st.number_input("Insulin (μU/mL)",       min_value=0,   max_value=900, value=80,   step=1)
    bmi         = st.number_input("BMI",                   min_value=0.0, max_value=70.0,value=32.0, step=0.1, format="%.1f")
    dpf         = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.47, step=0.001, format="%.3f")
    age         = st.number_input("Age",                   min_value=1,   max_value=120, value=33,   step=1)

st.divider()

if st.button("🔍 Predict", use_container_width=True, type="primary"):
    input_array = np.asarray(
        [pregnancies, glucose, blood_pres, skin_thick, insulin, bmi, dpf, age]
    ).reshape(1, -1)

    std_input  = scaler.transform(input_array)
    prediction = classifier.predict(std_input)

    if prediction[0] == 0:
        st.success("✅ The person is **NOT Diabetic**", icon="✅")
    else:
        st.error("⚠️ The person **IS Diabetic**", icon="⚠️")

    st.caption("*This tool is for educational purposes only and should not replace professional medical advice.*")
