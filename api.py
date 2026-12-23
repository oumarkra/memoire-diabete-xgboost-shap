"""API de démonstration : python api.py, puis
POST /predire avec {"mesures": {...}} ou POST /question avec {"question": "..."}"""
import sys
from pathlib import Path

from flask import Flask, jsonify, request

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from chat import repondre  # noqa: E402
from prediction import predire  # noqa: E402

app = Flask(__name__)
AVERTISSEMENT = "Démonstration sur des données très probablement simulées. Ne pas utiliser pour un diagnostic."


@app.post("/predire")
def route_predire():
    corps = request.get_json(silent=True)
    if not isinstance(corps, dict) or "mesures" not in corps:
        return jsonify(erreur="Envoyez un objet JSON avec la clé « mesures »."), 400
    try:
        return jsonify(**predire(corps["mesures"]), avertissement=AVERTISSEMENT)
    except ValueError as erreur:
        return jsonify(erreur=str(erreur)), 400


@app.post("/question")
def route_question():
    corps = request.get_json(silent=True)
    if not isinstance(corps, dict) or not isinstance(corps.get("question"), str) or not corps["question"].strip():
        return jsonify(erreur="Envoyez un objet JSON avec la clé « question »."), 400
    r = repondre(corps["question"])
    return jsonify(genre=r.genre, reponse=r.texte, note=r.note, propositions=r.propositions,
                   fiche={"titre": r.fiche.titre, "texte": r.fiche.texte, "source": r.fiche.source} if r.fiche else None)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
