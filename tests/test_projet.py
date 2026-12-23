import sys
from pathlib import Path

import numpy as np
import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(RACINE), str(RACINE / "src")]

import api
import donnees
import prediction
from types_diabete import NOMS, TYPES

EXEMPLE = dict(zip(donnees.MESURES, [30, 55, 32, 130, 250, 42, 170, 25, 60, 70, 2, 50, 3200]))
avec_donnees = pytest.mark.skipif(not donnees.FICHIER.exists(), reason="fichier Kaggle absent")


def test_resultat_complet():
    r = prediction.predire(EXEMPLE)
    assert r["type"] in TYPES and 0 < r["probabilite"] <= 1
    assert r["types_probables"][0]["type"] == r["type"]
    assert len(r["raisons"]) == 5 and r["complications_associees"]


def test_ordre_de_saisie_sans_effet():
    inverse = dict(reversed(list(EXEMPLE.items())))
    assert prediction.predire(inverse) == prediction.predire(EXEMPLE)


def test_explications_exactes():
    """La somme des effets SHAP et de la base redonne exactement le score du modèle."""
    import xgboost as xgb
    d = xgb.DMatrix(np.array([prediction.verifier(EXEMPLE)]), feature_names=list(donnees.MESURES))
    m = prediction.charger_modele()
    assert np.allclose(m.predict(d, pred_contribs=True)[0].sum(axis=1), m.predict(d, output_margin=True)[0], atol=1e-3)


def test_mesure_absente_refusee():
    incomplet = {k: v for k, v in EXEMPLE.items() if k != "Age"}
    with pytest.raises(ValueError, match="manquantes"):
        prediction.predire(incomplet)


@pytest.mark.parametrize("valeur", [90, -1, "45", None, True, float("nan")])
def test_valeur_impossible_refusee(valeur):
    with pytest.raises(ValueError):
        prediction.predire({**EXEMPLE, "Waist Circumference": valeur})


def test_api():
    client = api.app.test_client()
    bon = client.post("/predire", json={"mesures": EXEMPLE})
    assert bon.status_code == 200 and "diagnostic" in bon.get_json()["avertissement"]
    assert bon.get_json()["type"] == prediction.predire(EXEMPLE)["type"]
    for mauvais in ({}, [], {"mesures": {}}, {"mesures": None}, {"mesures": {"Age": 45}}):
        assert client.post("/predire", json=mauvais).status_code == 400


def test_application():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(RACINE / "app.py"), default_timeout=60).run()
    for exemple in app.selectbox[0].options:
        app.selectbox[0].set_value(exemple).run()
        app.button[0].click().run()
        assert not app.exception and len(app.subheader) == 2
        assert "simulées" in app.warning[0].value


@avec_donnees
def test_valeurs_limites():
    df = donnees.charger()
    for nom, (_, mini, maxi) in donnees.MESURES.items():
        assert (df[nom].min(), df[nom].max()) == (mini, maxi)
    assert sorted(df[donnees.CIBLE].unique()) == NOMS


@avec_donnees
def test_application_aussi_precise_que_le_modele():
    """Le défaut de la première version : 91 % à l'entraînement, 8 % dans l'application."""
    _, _, test = donnees.separer(donnees.charger())
    cas = test.sample(400, random_state=0)
    justes = [prediction.predire({m: float(l[m]) for m in donnees.MESURES})["type"] == l[donnees.CIBLE]
              for _, l in cas.iterrows()]
    assert np.mean(justes) > 0.85


def test_codes_des_complications():
    from hopitaux import familles
    assert familles("250.41") == {"rein"} and familles("250.6") == {"nerfs"} and familles("250.02") == set()
    assert familles("428") == {"coeur"} and familles("404") == {"coeur", "rein"}
    assert familles("?") == familles("V45") == familles("") == set()


avec_hopitaux = pytest.mark.skipif(not (RACINE / "donnees" / "diabetic_data.csv").exists(), reason="fichier UCI absent")


@avec_hopitaux
def test_vrais_patients_sans_fuite():
    """Une ligne par patient, et rien du séjour suivant dans les variables."""
    import hopitaux
    df = hopitaux.charger()
    premier, ensuite = hopitaux.une_ligne_par_patient(df)
    assert premier.index.is_unique and premier.index.equals(ensuite.index)
    plus_petit = df.assign(n=df.encounter_id.astype(int)).groupby("patient_nbr").n.min()
    assert (premier.encounter_id.astype(int) == plus_petit.loc[premier.index]).all()
    x = hopitaux.variables(premier)
    assert set(x) == set(hopitaux.LIBELLES) and "race" not in x
    # Effacer tout ce qui est noté aux séjours suivants ne doit rien changer aux variables.
    suivants = ~df.encounter_id.isin(premier.encounter_id)
    efface = df.copy()
    efface.loc[suivants, ["age", "insulin", "A1Cresult", *hopitaux.DIAGNOSTICS]] = "?"
    assert hopitaux.variables(hopitaux.une_ligne_par_patient(efface)[0]).equals(x)
