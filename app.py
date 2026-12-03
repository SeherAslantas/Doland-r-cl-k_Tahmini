
import streamlit as st
import pandas as pd
import joblib

# Model ve sütunları yükle
model = joblib.load("random_forest_smote.pkl")
model_columns = joblib.load("model_columns.pkl")

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳")

st.title("💳 Credit Card Fraud Detection")
st.write("Kredi kartı işleminin dolandırıcılık olup olmadığını tahmin edin.")

st.subheader("İşlem Bilgileri")

input_data = {}

# Modelin beklediği özellikleri kullanıcıdan al
for column in model_columns:
    input_data[column] = st.number_input(
        column,
        value=0.0,
        key=column
    )

if st.button("Dolandırıcılık Tahmini"):
    input_df = pd.DataFrame([input_data])
    input_df = input_df[model_columns]

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.error("⚠️ Bu işlem dolandırıcılık olabilir!")
    else:
        st.success("✅ Bu işlem normal görünüyor.")

    st.write("Dolandırıcılık olasılığı:")
    st.progress(float(probability))
    st.write(f"%{probability * 100:.2f}")
