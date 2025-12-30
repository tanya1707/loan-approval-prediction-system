import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load the trained model and encoders
model = joblib.load('loan_model.pkl')
encoders = joblib.load('encoders.pkl')

st.title("🏦 Loan Approval Prediction System")

st.write("Fill in the details below to check if your loan will be approved.")

with st.form("loan_form"):
    gender = st.selectbox("Gender", ['Male', 'Female'])
    married = st.selectbox("Married", ['Yes', 'No'])
    dependents = st.selectbox("Dependents", ['0', '1', '2', '3+'])
    education = st.selectbox("Education", ['Graduate', 'Not Graduate'])
    self_employed = st.selectbox("Self Employed", ['Yes', 'No'])
    applicant_income = st.number_input("Applicant Income", min_value=0)
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0)
    loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0)
    loan_amount_term = st.number_input("Loan Amount Term (in months)", min_value=0)
    credit_history = st.selectbox("Credit History", [1, 0])
    property_area = st.selectbox("Property Area", ['Urban', 'Rural', 'Semiurban'])

    submitted = st.form_submit_button("Predict")

    if submitted:
        try:
            # Encode inputs using saved label encoders
            gender = encoders['Gender'].transform([gender])[0]
            married = encoders['Married'].transform([married])[0]
            dependents = encoders['Dependents'].transform([dependents])[0]
            education = encoders['Education'].transform([education])[0]
            self_employed = encoders['Self_Employed'].transform([self_employed])[0]
            property_area = encoders['Property_Area'].transform([property_area])[0]

            features = np.array([[gender, married, dependents, education,
                                  self_employed, applicant_income, coapplicant_income,
                                  loan_amount, loan_amount_term, credit_history, property_area]])

            prediction = model.predict(features)[0]
            result = encoders['Loan_Status'].inverse_transform([prediction])[0]

            if result == 'Y':
                st.success("🎉 Your loan is likely to be **approved**!")
            else:
                st.error("❌ Your loan is likely to be **rejected**.")
        except Exception as e:
            st.error(f"Error during prediction: {e}")
