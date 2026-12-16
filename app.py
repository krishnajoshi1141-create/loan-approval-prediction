# app.py
import streamlit as st
import pandas as pd
import pickle

# === Load Model ===
@st.cache_data
def load_model():
    with open(__import__("pathlib").Path(__file__).with_name("loan_model.pkl"), "rb") as f:
        return pickle.load(f)

data = load_model()
model = data["model"]
le = data["label_encoder"]

# === UI ===
st.title("🏦 Loan Approval Prediction App")
st.write("Enter customer details to check loan approval status:")

# === User Inputs ===
def user_input():
    no_of_dependents = st.number_input("Number of Dependents", 0, 10, 0)
    education = st.selectbox("Education", [" Graduate", " Not Graduate"])
    self_employed = st.selectbox("Self Employed", [" Yes", " No"])
    income_annum = st.number_input("Annual Income (₹)", 0, 100000000, 5000000)
    loan_amount = st.number_input("Loan Amount (₹)", 0, 50000000, 10000000)
    loan_term = st.number_input("Loan Term (Years)", 1, 40, 10)
    cibil_score = st.number_input("CIBIL Score", 300, 900, 700)
    residential_assets_value = st.number_input("Residential Assets Value (₹)", 0, 50000000, 5000000)
    commercial_assets_value = st.number_input("Commercial Assets Value (₹)", 0, 50000000, 2000000)
    luxury_assets_value = st.number_input("Luxury Assets Value (₹)", 0, 50000000, 10000000)
    bank_asset_value = st.number_input("Bank Asset Value (₹)", 0, 50000000, 3000000)

    return pd.DataFrame([{
        " no_of_dependents": no_of_dependents,
        " education": education,
        " self_employed": self_employed,
        " income_annum": income_annum,
        " loan_amount": loan_amount,
        " loan_term": loan_term,
        " cibil_score": cibil_score,
        " residential_assets_value": residential_assets_value,
        " commercial_assets_value": commercial_assets_value,
        " luxury_assets_value": luxury_assets_value,
        " bank_asset_value": bank_asset_value
    }])

input_df = user_input()

if st.button("Predict Loan Status"):
    pred = model.predict(input_df)[0]
    label = le.inverse_transform([int(pred)])[0]
    st.subheader(f"✅ Prediction: **{label}**")
    if label == "Approved":
        st.success("Congratulations! The loan is likely to be approved.")
    else:
        st.error("Loan likely to be rejected — check income and CIBIL score.")

st.write("---")
st.caption("Note: Model trained on a small dataset — use for learning/demo only.")
