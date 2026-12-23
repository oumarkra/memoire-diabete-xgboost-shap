"""Mesure le chat : bonne fiche, refus des questions hors sujet, situations prioritaires.

Le jeu « réglage » a servi à mettre le chat au point. Le jeu « contrôle » a été écrit ensuite :
le score à retenir est sa première mesure, conservée dans le fichier des questions.
"""
import json
from pathlib import Path

from chat import repondre

RACINE = Path(__file__).resolve().parent.parent


def mesurer(jeu):
    erreurs, bonnes, visibles, refus, prio = [], 0, 0, 0, 0
    for question, attendues in jeu["questions"]:
        r = repondre(question)
        ok = r.fiche is not None and r.fiche.titre in attendues
        bonnes += ok
        visibles += ok or any(t in attendues for t in r.propositions)
        if not ok:
            erreurs.append([question, r.fiche.titre if r.fiche else r.genre])
    for question in jeu["hors_sujet"]:
        r = repondre(question)
        refus += r.fiche is None
        if r.fiche is not None:
            erreurs.append([question, r.fiche.titre if r.fiche else r.genre])
    for question, genre in jeu["prioritaires"]:
        obtenu = repondre(question).genre
        ok = obtenu == genre if genre else obtenu not in ("urgence", "traitement", "detresse")
        prio += ok
        if not ok:
            erreurs.append([question, obtenu])
    return {"bonne_fiche": [bonnes, len(jeu["questions"])], "bonne_fiche_affichee_ou_proposee": [visibles, len(jeu["questions"])],
            "hors_sujet_sans_reponse": [refus, len(jeu["hors_sujet"])],
            "prioritaires_bien_traitees": [prio, len(jeu["prioritaires"])], "erreurs": erreurs}


if __name__ == "__main__":
    jeux = json.loads((RACINE / "evaluation" / "questions_chat.json").read_text(encoding="utf-8"))
    resultats = {nom: mesurer(jeu) for nom, jeu in jeux.items() if "questions" in jeu}
    resultats = {"premiere_mesure_du_controle": jeux["premiere_mesure_du_controle"], **resultats}
    (RACINE / "resultats" / "chat.json").write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(resultats, ensure_ascii=False, indent=1))
