import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sncf.config import ARTIFACTS_DIR, STRIKE_DAYS, TEST_START, VAL_START

st.set_page_config(page_title="Affluence SNCF-Transilien", layout="wide")
st.title("Affluence en gare : SNCF-Transilien")


@st.cache_data
def load():
    allp = pd.read_csv(ARTIFACTS_DIR / "predictions_all.csv.gz", parse_dates=["date"])
    return allp, json.loads((ARTIFACTS_DIR / "metrics.json").read_text())


allp, metrics = load()

c1, c2, c3 = st.columns(3)
c1.metric("Erreur du modèle sur 2022 (WAPE)", f"{metrics['wape_validation']:.1%}")
c2.metric("Erreur de la copie de l'an dernier", f"{metrics['wape_naive_n1']:.1%}")
c3.metric("Erreur sur le total du réseau", f"{metrics['wape_network_total']:.1%}")

options = ["Total de toutes les gares", *sorted(allp["station"].unique())]
choice = st.selectbox("Gare", options)
d = allp if choice == options[0] else allp[allp["station"] == choice]
g = d.groupby("date")[["y", "pred"]].sum(min_count=1).sort_index()
g.loc[g.index >= TEST_START, "y"] = float("nan")
g = g.rolling(7, min_periods=1).mean()

fig = go.Figure()
fig.add_scatter(x=g.index, y=g["y"], name="réel (moy. 7 j)", line={"color": "#1f77b4"})
fig.add_scatter(x=g.index, y=g["pred"], name="prédiction (moy. 7 j)", line={"color": "#d62728"})
for x, txt in [(VAL_START, "début validation"), (TEST_START, "début test")]:
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper", line={"dash": "dash", "color": "black"})
    fig.add_annotation(x=x, y=1, yref="paper", text=txt, showarrow=False, xanchor="left")
if st.checkbox("Afficher les jours de grève connus (2023)"):
    for s in STRIKE_DAYS:
        fig.add_vrect(x0=s, x1=s + pd.Timedelta(days=1), fillcolor="orange", opacity=0.25, line_width=0)
st.plotly_chart(fig, use_container_width=True)

val = allp[allp["split"] == "validation"]
err = (val.assign(ae=(val["y"] - val["pred"]).abs()).groupby("station")[["ae", "y"]].sum()
       .assign(wape=lambda t: t["ae"] / t["y"])["wape"])
st.subheader("Gares les plus difficiles à prévoir (validation 2022)")
st.dataframe(err.sort_values(ascending=False).head(15).rename("WAPE").to_frame().style.format("{:.1%}"))

with st.expander("Pourquoi le score du challenge est différent ?"):
    st.write(
        "Le classement utilise la MAPE ligne par ligne. Quelques jours où une gare tombe à 5-30 validations "
        "dominent l'erreur : surestimer est puni sans limite, sous-estimer est plafonné à 100 %. "
        "La prévision réaliste obtient donc un mauvais score ; la valeur soumise est plafonnée à 120. "
        "Cette page montre la vraie prévision."
    )