"""Tests du tableau de bord : chiffres identiques aux résultats publiés, et aucun dossier de patient dans la page."""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
import construire_tableau as ct  # noqa: E402

PAGE = (RACINE / "resultats" / "tableau_de_bord.html").read_text(encoding="utf-8")
D = json.loads(re.search(r"const D=(\{.*\});\n", PAGE)[1])
PUBLIES = json.loads((RACINE / "resultats" / "complications.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("nom", ["coeur", "rein"])
def test_memes_chiffres_que_les_resultats(nom):
    g, r = D["complications"][nom]["groupes"]["tous"], PUBLIES[nom]
    assert D["patients"] == PUBLIES["patients_revenus"] and g["ensemble"]["n"] == r["patients"]
    assert g["ensemble"]["valeur"] == pytest.approx(100 * r["frequence"], abs=0.01)
    assert g["auc"] == pytest.approx(r["auc"][r["retenu"]]["valeur"], abs=0.001)
    for affiche, publie in zip(g["cinquiemes"], r["groupes_de_risque"]):
        assert affiche["n"] == publie["patients"] and affiche["valeur"] == pytest.approx(100 * publie["observe"], abs=0.01)


def test_calculs_coherents():
    for c in D["complications"].values():
        g = c["groupes"]
        assert g["femmes"]["ensemble"]["n"] + g["hommes"]["ensemble"]["n"] == g["tous"]["ensemble"]["n"]
        assert sum(p["resultat"]["n"] for p in g["tous"]["profils"]["Âge"]) == g["tous"]["ensemble"]["n"]
        for groupe in g.values():
            trouves = [p["trouves"] for p in groupe["suivi"]]
            for p in groupe["suivi"]:  # deux façons de compter les malades trouvés sur 1 000 patients
                assert 10 * p["part"] * p["frequence"] / 100 == pytest.approx(groupe["futurs_malades"] * p["trouves"] / 100, abs=1)
            assert trouves == sorted(trouves) and all(p["bas"] <= p["trouves"] <= p["haut"] for p in groupe["suivi"])


def test_aucun_dossier_ni_petit_groupe():
    assert not re.search(r"patient_nbr|encounter_id|\brace\b", PAGE)
    effectifs = [int(n) for n in re.findall(r'"n":(\d+)', PAGE)]
    assert min(effectifs) >= ct.EFFECTIF_MINIMAL and len(PAGE) < 80_000
    assert not re.search(r'(src|href)="http(?!s://(archive\.ics\.uci\.edu|github\.com))', PAGE)  # la page fonctionne sans connexion


def test_page_a_jour():
    modele = (RACINE / "src" / "modele_tableau.html").read_text(encoding="utf-8")
    assert modele.split("/*DONNEES*/null")[1] == PAGE.split(re.search(r"const D=(\{.*\});\n", PAGE)[1])[1]


def test_proportion():
    e = ct.proportion(20, 200)
    assert e["valeur"] == 10 and e["bas"] == pytest.approx(6.57, abs=0.02) and e["haut"] == pytest.approx(14.94, abs=0.02)
    assert ct.proportion(5, 99) is None


def test_suivi_sur_un_cas_simple():
    y, p = np.array([1] * 10 + [0] * 90), np.linspace(1, 0, 100)
    points = {q["part"]: q for q in ct.suivi(y, p, tirages=50)}
    assert points[5]["trouves"] == 50 and points[10]["trouves"] == 100 and points[10]["frequence"] == 100


@pytest.mark.skipif(not (RACINE / "donnees" / "diabetic_data.csv").exists(), reason="fichier UCI absent")
def test_simulateur_calcule_comme_le_modele():
    """La formule écrite dans la page redonne, en moyenne, la fréquence observée dans les données."""
    from hopitaux import charger, une_ligne_par_patient, variables
    premier, ensuite = une_ligne_par_patient(charger())
    for nom, c in D["complications"].items():
        s, a = c["simulateur"], premier.index[~premier[nom].to_numpy()]
        q = ct.questions(variables(premier.loc[a]))
        risque = [1 / (1 + math.exp(-z)) for z in s["constante"] + (q[list(s["poids"])] * list(s["poids"].values())).sum(axis=1)]
        assert 100 * np.mean(risque) == pytest.approx(s["moyenne"], abs=0.5)
