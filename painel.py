import pandas as pd
import streamlit as st
from src.data import ROOT

st.set_page_config(page_title="Revisão de fraudes", layout="wide")
reports = ROOT/"reports"
st.title("Revisão de fraudes")
if not (reports/"teste.csv").exists():
    st.info("Execute python -m src.train para gerar os relatórios.")
    st.stop()
r = pd.read_csv(reports/"teste.csv").iloc[0]
st.subheader(f"{r.modelo} no teste temporal · limiar {r.corte:.5f}")
for col, label, value in zip(st.columns(4), ["Detectadas", "Perdidas", "Falsos alertas", "F1"],
                             [r.TP, r.FN, r.FP, f"{r.F1:.4f}"]):
    col.metric(label, value)
left, right = st.columns(2)
with left:
    st.image(str(reports/"figures/matriz.png"), width=420)
with right:
    st.subheader("Simulação de custo")
    fee = st.number_input("Custo por alerta revisado", min_value=0., value=1.)
    loss = st.slider("Percentual perdido nas fraudes sem alerta", 0, 100, 100)
    st.metric("Custo estimado", f"{fee*(r.TP+r.FP)+loss*r.perdido/100:,.2f}")
    st.write(f"Valor sinalizado em fraudes {r.detectado:,.2f} · Valor perdido potencial {r.perdido:,.2f}")
    st.caption("Mesma unidade de Amount. Supõe bloqueio de todas as fraudes sinalizadas e revisão de todos os alertas.")
st.subheader("Comparação na validação")
st.dataframe(pd.read_csv(reports/"validacao.csv"), hide_index=True)
for chart in ["valores", "shap"]:
    st.image(str(reports/f"figures/{chart}.png"), width=680)
