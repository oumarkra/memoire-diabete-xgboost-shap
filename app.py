"""Application de démonstration : streamlit run app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from donnees import MESURES  # noqa: E402
from prediction import predire  # noqa: E402

# Profils inventés, situés dans les valeurs connues du modèle.
EXEMPLES = {
    "Adulte de 55 ans": [30, 55, 32, 130, 250, 42, 170, 25, 60, 70, 2, 50, 3200],
    "Enfant de 10 ans": [10, 10, 19, 100, 170, 30, 125, 12, 50, 80, 1, 50, 3000],
    "Nouveau-né": [10, 0, 15, 70, 150, 24, 160, 5, 25, 65, 1, 20, 2000],
}


def virgule(nombre, decimales=0):
    return f"{nombre:.{decimales}f}".replace(".", ",")


st.set_page_config(page_title="Reconnaître 13 types de diabète", layout="centered")
st.title("Reconnaître 13 types de diabète")
st.warning("Démonstration d'un mémoire de master, entraînée sur des données très probablement simulées. "
           "Elle ne doit pas servir à un diagnostic. Pour votre santé, consultez un médecin.")

exemple = st.selectbox("Partir d'un exemple", list(EXEMPLES))
with st.form("mesures"):
    st.subheader("Les 13 mesures")
    saisie, colonnes = {}, st.columns(2)
    for i, ((nom, (libelle, mini, maxi)), valeur) in enumerate(zip(MESURES.items(), EXEMPLES[exemple])):
        saisie[nom] = colonnes[i % 2].number_input(
            libelle, min_value=mini, max_value=maxi, value=valeur, step=1,
            help=f"De {mini} à {maxi} dans les données d'apprentissage", key=f"{exemple}-{nom}")
    envoye = st.form_submit_button("Analyser", type="primary")

if envoye:
    r = predire(saisie)
    st.subheader(r["nom"])
    if r["probabilite"] < 0.7:
        st.info("Le modèle hésite entre plusieurs types.")
    for t in r["types_probables"]:
        st.progress(t["probabilite"], text=f"{t['nom']} : {virgule(100 * t['probabilite'])} %")

    st.markdown("**Ce qui a le plus compté**")
    for raison in r["raisons"]:
        sens = "va dans ce sens" if raison["effet"] > 0 else "va dans l'autre sens"
        st.markdown(f"- {raison['libelle']} = {raison['valeur']:g} : {sens} ({'+' if raison['effet'] > 0 else '−'}{virgule(abs(raison['effet']), 2)})")

    st.markdown("**Complications associées à ce type**")
    st.markdown("\n".join(f"- {c}" for c in r["complications_associees"]))
    st.caption("Cette liste vient d'un tableau du mémoire. Le modèle ne la prédit pas.")
