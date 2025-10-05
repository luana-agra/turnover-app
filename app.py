import streamlit as st
import pickle
import pandas as pd
import numpy as np

with open("modelo_turnover.pkl", "rb") as f:
    model = pickle.load(f)

st.title("📊 People Analytics - Turnover Prediction")
st.write("Preveja a probabilidade de desligamento de um colaborador com base em seus dados demográficos e contratuais.")

col1, col2 = st.columns(2)
with col1:
    salario = st.number_input("💰 Salário (R$)", min_value=0.0, step=100.0)
    nivel = st.selectbox("📈 Nível", ["Júnior", "Pleno", "Sênior", "Líder", "Coordenador"])
    tempo_casa = st.slider("⏳ Tempo de casa (anos)", 0, 20, 1)
with col2:
    formacao = st.selectbox("🎓 Formação", ["Ensino Médio", "Graduação", "Pós-graduação", "Mestrado", "Doutorado"])
    formato = st.selectbox("💼 Formato de trabalho", ["CLT", "PJ", "Estágio", "Aprendiz"])
    area = st.selectbox("🏢 Área", ["Tecnologia", "Saúde", "Financeiro", "RH", "Comercial", "Operações"])

dados = pd.DataFrame({
    "Salario": [salario],
    "Nível": [nivel],
    "Tempo_de_Casa": [tempo_casa],
    "formacao": [formacao],
    "formato": [formato],
    "Área": [area]
})

try:
    prob = model.predict_proba(pd.get_dummies(dados, drop_first=True))[0][1]
    st.subheader("📉 Probabilidade de desligamento:")
    st.metric(label="Turnover Probability", value=f"{prob*100:.1f}%")

    if prob > 0.7:
        st.error("🚨 Alto risco de desligamento!")
    elif prob > 0.4:
        st.warning("⚠️ Risco moderado de desligamento.")
    else:
        st.success("✅ Baixo risco de desligamento.")
except Exception as e:
    st.warning("O modelo pode precisar de ajustes nas colunas de entrada.")
    st.text(e)
