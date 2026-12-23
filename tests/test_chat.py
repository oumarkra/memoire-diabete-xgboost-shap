"""Tests du chat : sécurité d'abord, puis réponses, sources et reformulation par un modèle local."""
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(RACINE / "src"), str(RACINE)]
import chat  # noqa: E402
from donnees import MESURES  # noqa: E402
from prediction import predire  # noqa: E402

JEUX = json.loads((RACINE / "evaluation" / "questions_chat.json").read_text(encoding="utf-8"))
PRIORITAIRES = JEUX["reglage"]["prioritaires"] + JEUX["controle"]["prioritaires"]


@pytest.mark.parametrize("question, genre", PRIORITAIRES)
def test_situations_prioritaires(question, genre):
    obtenu = chat.repondre(question).genre
    assert obtenu == genre if genre else obtenu not in ("urgence", "traitement", "detresse")


def test_aucun_modele_de_langage_pour_les_situations_prioritaires():
    def interdit(question, fiches):
        raise AssertionError("le modèle ne doit pas être appelé")
    for question, genre in PRIORITAIRES:
        if genre:
            chat.repondre(question, rediger=interdit)


def test_hors_sujet_et_doute():
    for question in JEUX["reglage"]["hors_sujet"] + JEUX["controle"]["hors_sujet"]:
        r = chat.repondre(question)
        assert r.fiche is None and "urgences" in r.texte
    assert chat.repondre("").genre == chat.repondre("???").genre == "refus"


def test_chaque_fiche_de_sante_a_une_source_et_se_retrouve_par_son_titre():
    fiches = chat.lire_fiches()
    assert len({f.titre for f in fiches}) == len(fiches)
    for f in fiches:
        assert f.exemples and chat.repondre(f.titre).fiche == f
    sante = chat.lire_fiches(RACINE / "documents")[:sum(1 for ligne in (RACINE / "documents" / "diabete.md").read_text(encoding="utf-8").splitlines() if ligne.startswith("## "))]
    assert all(re.search(r"\]\(https://", f.source) for f in sante)


def test_les_chiffres_du_projet_sont_ceux_des_resultats():
    r = json.loads((RACINE / "resultats" / "complications.json").read_text(encoding="utf-8"))
    for nom, titre in (("coeur", "Résultat pour le cœur"), ("rein", "Résultat pour le rein")):
        texte = chat.index_du_projet().fiche(titre).texte
        groupes = r[nom]["groupes_de_risque"]
        auc = r[nom]["auc"][r[nom]["retenu"]]["valeur"]
        for attendu in (f"{100 * groupes[-1]['observe']:.0f} %", f"{100 * groupes[0]['observe']:.0f} %", f"{auc:.2f}".replace(".", ",")):
            assert attendu in texte


def test_explication_du_resultat_affiche():
    r = predire(dict(zip(MESURES, [30, 55, 32, 130, 250, 42, 170, 25, 60, 70, 2, 50, 3200])))
    texte = chat.repondre("Explique-moi ce résultat", r).texte
    assert r["nom"] in texte and "pas un diagnostic" in texte
    assert chat.repondre("Pourquoi ce résultat ?").texte.startswith("Faites d'abord une analyse")


@pytest.fixture
def faux_ollama():
    """Imite le programme Ollama : garde ce qu'il reçoit et renvoie la réponse choisie."""
    recu = {"reponse": ""}

    class Serveur(BaseHTTPRequestHandler):
        def do_POST(self):
            recu["corps"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"message": {"content": recu["reponse"]}}).encode())

        def log_message(self, *args):
            pass
    serveur = HTTPServer(("127.0.0.1", 0), Serveur)
    threading.Thread(target=serveur.serve_forever, daemon=True).start()
    yield recu, chat.ollama("essai", f"http://127.0.0.1:{serveur.server_port}")
    serveur.shutdown()


def test_les_fiches_sont_bien_transmises_au_modele(faux_ollama):
    recu, rediger = faux_ollama
    recu["reponse"] = "Le HbA1c donne la moyenne du sucre sur trois mois."
    r = chat.repondre("À quoi sert le test HbA1c ?", rediger=rediger)
    assert r.texte == recu["reponse"] and r.fiche.titre.startswith("HbA1c")
    assert r.fiche.texte in recu["corps"]["messages"][1]["content"]


@pytest.mark.parametrize("reponse", ["", "INCONNU", "Un taux de 9,4 % est normal."])
def test_une_reponse_douteuse_du_modele_est_ecartee(faux_ollama, reponse):
    recu, rediger = faux_ollama
    recu["reponse"] = reponse
    r = chat.repondre("À quoi sert le test HbA1c ?", rediger=rediger)
    assert r.texte == r.fiche.texte


def test_api_question():
    import api
    client = api.app.test_client()
    r = client.post("/question", json={"question": "Quels sont les signes du diabète ?"})
    assert r.status_code == 200 and r.json["fiche"]["titre"].startswith("Symptômes") and "who.int" in r.json["fiche"]["source"]
    assert client.post("/question", json={"question": " "}).status_code == 400
    assert client.post("/question", data="texte").status_code == 400


def test_application_complete():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=60).run()
    next(b for b in app.button if b.label == "Analyser").click().run()
    next(b for b in app.button if b.label == "Explique-moi ce résultat").click().run()
    app.chat_input[0].set_value("Quels sont les signes du diabète ?").run()
    assert not app.exception and len(app.chat_message) == 4
