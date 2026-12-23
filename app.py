"""Application de démonstration : streamlit run app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from chat import ollama, repondre  # noqa: E402
from donnees import MESURES  # noqa: E402
from prediction import predire  # noqa: E402

# Profils inventés, situés dans les valeurs connues du modèle.
EXEMPLES = {
    "Adulte de 55 ans": [30, 55, 32, 130, 250, 42, 170, 25, 60, 70, 2, 50, 3200],
    "Enfant de 10 ans": [10, 10, 19, 100, 170, 30, 125, 12, 50, 80, 1, 50, 3000],
    "Nouveau-né": [10, 0, 15, 70, 150, 24, 160, 5, 25, 65, 1, 20, 2000],
}
QUESTIONS = ["Quels sont les signes du diabète ?", "Que manger quand on a un diabète ?",
             "Quel est le résultat pour le rein ?", "Quelles sont les limites du projet ?"]


def virgule(nombre, decimales=0):
    return f"{nombre:.{decimales}f}".replace(".", ",")


def montrer_resultat(r):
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


def poser(question):
    """Ajoute la question et la réponse à la conversation."""
    modele = st.session_state.get("modele", "").strip()
    try:
        reponse = repondre(question, st.session_state.get("resultat"), ollama(modele) if modele else None)
    except OSError:
        reponse = repondre(question, st.session_state.get("resultat"))
        reponse.note = "Ollama ne répond pas : la réponse vient directement des fiches."
    st.session_state.setdefault("messages", []).append((question, reponse))


def montrer_reponse(numero, reponse, derniere):
    if reponse.genre == "urgence":
        st.error(reponse.texte)
    elif reponse.genre in ("traitement", "detresse"):
        st.warning(reponse.texte)
    else:
        if reponse.fiche:
            st.markdown(f"**{reponse.fiche.titre}**")
        st.markdown(reponse.texte)
    if reponse.genre in ("urgence", "traitement") and reponse.fiche:
        st.markdown(f"**{reponse.fiche.titre}**\n\n{reponse.fiche.texte}")
    if reponse.note:
        st.info(reponse.note)
    if reponse.fiche and reponse.fiche.source:
        st.caption(f"Source : {reponse.fiche.source}")
    if reponse.propositions and derniere:
        if reponse.fiche:
            st.caption("Voir aussi")
        for titre in reponse.propositions:
            st.button(titre, key=f"{numero}-{titre}", on_click=poser, args=(titre,))


st.set_page_config(page_title="Diabète : 13 types et questions", layout="centered")
st.title("Reconnaître 13 types de diabète")
st.warning("Démonstration d'un mémoire de master, entraînée sur des données très probablement simulées. "
           "Elle ne doit pas servir à un diagnostic. Pour votre santé, consultez un médecin.")
analyse, discussion = st.tabs(["Analyser des mesures", "Poser une question"])

with analyse:
    exemple = st.selectbox("Partir d'un exemple", list(EXEMPLES), on_change=lambda: st.session_state.pop("resultat", None))
    with st.form("mesures"):
        st.subheader("Les 13 mesures")
        saisie, colonnes = {}, st.columns(2)
        for i, ((nom, (libelle, mini, maxi)), valeur) in enumerate(zip(MESURES.items(), EXEMPLES[exemple])):
            saisie[nom] = colonnes[i % 2].number_input(
                libelle, min_value=mini, max_value=maxi, value=valeur, step=1,
                help=f"De {mini} à {maxi} dans les données d'apprentissage", key=f"{exemple}-{nom}")
        if st.form_submit_button("Analyser", type="primary"):
            st.session_state["resultat"] = predire(saisie)
    if "resultat" in st.session_state:
        montrer_resultat(st.session_state["resultat"])
        st.info("Vous voulez comprendre ce résultat ? Ouvrez l'onglet « Poser une question ».")

with discussion:
    st.error("Malaise, perte de connaissance, vomissements, respiration difficile : n'utilisez pas ce chat, appelez les urgences.")
    st.markdown("Je réponds sur le diabète, sur ce projet et sur le résultat de votre analyse. Chaque réponse sur le diabète cite sa source.")
    suggestions = (["Explique-moi ce résultat"] if "resultat" in st.session_state else []) + QUESTIONS
    if not st.session_state.get("messages"):
        for q in suggestions:
            st.button(q, key=f"suggestion-{q}", on_click=poser, args=(q,))
    messages = st.session_state.get("messages", [])
    for n, (question, reponse) in enumerate(messages):
        with st.chat_message("user"):
            st.markdown(question.replace("$", "\\$"))
        with st.chat_message("assistant"):
            montrer_reponse(n, reponse, n == len(messages) - 1)
    if messages and "resultat" in st.session_state and messages[-1][1].genre != "resultat":
        st.button("Explique-moi ce résultat", key="expliquer", on_click=poser, args=("Explique-moi ce résultat",))
    st.chat_input("Votre question", key="question", max_chars=500, on_submit=lambda: poser(st.session_state["question"]))
    with st.expander("Réglage avancé"):
        st.text_input("Modèle Ollama installé sur cet ordinateur (facultatif)", key="modele", placeholder="mistral",
                      help="Le modèle reformule la réponse à partir des fiches. Vide : la fiche est affichée telle quelle.")
