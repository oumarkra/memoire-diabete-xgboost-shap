"""Prédiction et explication pour une personne. Utilisé par l'application, l'API et les tests.

Il n'y a qu'un seul chemin entre la saisie et le modèle : les valeurs brutes, dans l'ordre
de MESURES. Une mesure absente ou impossible est refusée, jamais remplacée par zéro.
"""
import math
from pathlib import Path

import numpy as np
import xgboost as xgb

from donnees import MESURES
from types_diabete import NOMS, complications, nom_francais

MODELE = Path(__file__).resolve().parent.parent / "modele" / "xgboost.json"
_modele = None


def charger_modele():
    global _modele
    if _modele is None:
        _modele = xgb.Booster()
        _modele.load_model(MODELE)
    return _modele


def verifier(mesures):
    """Renvoie les valeurs dans le bon ordre, ou lève ValueError avec un message clair."""
    if not isinstance(mesures, dict):
        raise ValueError("Les mesures doivent être fournies sous la forme nom : valeur.")
    inconnues = [m for m in mesures if m not in MESURES]
    if inconnues:
        raise ValueError(f"Mesures inconnues : {', '.join(map(str, inconnues))}")
    manquantes = [m for m in MESURES if m not in mesures]
    if manquantes:
        raise ValueError(f"Mesures manquantes : {', '.join(manquantes)}")
    valeurs = []
    for nom, (libelle, mini, maxi) in MESURES.items():
        valeur = mesures[nom]
        if isinstance(valeur, bool) or not isinstance(valeur, (int, float)) or not math.isfinite(valeur):
            raise ValueError(f"{libelle} : un nombre est attendu.")
        if not mini <= valeur <= maxi:
            raise ValueError(f"{libelle} : {valeur:g} est hors des valeurs connues du modèle ({mini} à {maxi}).")
        valeurs.append(float(valeur))
    return valeurs


def predire(mesures, nb_types=3, nb_raisons=5):
    valeurs = verifier(mesures)
    modele = charger_modele()
    donnees = xgb.DMatrix(np.array([valeurs]), feature_names=list(MESURES))
    probabilites = modele.predict(donnees)[0]
    ordre = np.argsort(probabilites)[::-1]
    gagnant = int(ordre[0])

    # Valeurs SHAP exactes calculées par XGBoost ; la dernière colonne est la valeur de base.
    contributions = modele.predict(donnees, pred_contribs=True)[0][gagnant][:-1]
    raisons = sorted(zip(MESURES, valeurs, contributions), key=lambda r: -abs(r[2]))[:nb_raisons]

    return {
        "type": NOMS[gagnant],
        "nom": nom_francais(NOMS[gagnant]),
        "probabilite": float(probabilites[gagnant]),
        "types_probables": [
            {"type": NOMS[i], "nom": nom_francais(NOMS[i]), "probabilite": float(probabilites[i])}
            for i in ordre[:nb_types]
        ],
        "raisons": [
            {"mesure": m, "libelle": MESURES[m][0], "valeur": v, "effet": float(c)} for m, v, c in raisons
        ],
        "complications_associees": complications(NOMS[gagnant]),
    }
