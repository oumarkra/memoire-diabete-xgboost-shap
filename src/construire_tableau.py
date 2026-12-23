"""Construit le tableau de bord : une page web autonome, à partir des 16 746 patients revenus à l'hôpital.

La page ne contient que des résultats regroupés : aucun dossier, aucun groupe de moins de 100 patients.
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from entrainer import RACINE
from hopitaux import COMPLICATIONS, charger, une_ligne_par_patient, variables
from predire_complications import GRAINE, etudier

EFFECTIF_MINIMAL = 100
PARTS = list(range(5, 55, 5))  # part des patients que l'on peut suivre, en %
GROUPES = {"tous": "Femmes et hommes", "femmes": "Femmes", "hommes": "Hommes"}

# Profils affichés : nom, puis (libellé, condition sur les variables du premier séjour).
PROFILS = {
    "Âge": [("Moins de 40 ans", lambda x: x.age < 40), ("40 à 49 ans", lambda x: x.age == 45), ("50 à 59 ans", lambda x: x.age == 55),
            ("60 à 69 ans", lambda x: x.age == 65), ("70 à 79 ans", lambda x: x.age == 75), ("80 ans et plus", lambda x: x.age > 80)],
    "Nombre de diagnostics": [("1 à 4", lambda x: x.nombre_diagnostics <= 4), ("5 ou 6", lambda x: x.nombre_diagnostics.isin([5, 6])),
                              ("7 ou 8", lambda x: x.nombre_diagnostics.isin([7, 8])), ("9 et plus", lambda x: x.nombre_diagnostics >= 9)],
    "Maladies déjà notées": [("Cœur", lambda x: x.deja_coeur == 1), ("Rein", lambda x: x.deja_rein == 1), ("Poumons", lambda x: x.deja_respiratoire == 1),
                             ("Hypertension", lambda x: x.deja_hypertension == 1), ("AVC", lambda x: x.deja_cerveau == 1), ("Infection", lambda x: x.deja_infection == 1)],
    "Traitement au premier séjour": [("Metformine", lambda x: x.metformine == 1), ("Sans metformine", lambda x: x.metformine == 0),
                                     ("Insuline", lambda x: x.insuline > 0), ("Sans insuline", lambda x: x.insuline == 0)],
    "HbA1c, sucre moyen sur trois mois": [("Normale", lambda x: x.hba1c == 0), ("Entre 7 et 8 %", lambda x: x.hba1c == 1),
                                          ("Plus de 8 %", lambda x: x.hba1c == 2), ("Non mesurée", lambda x: x.hba1c.isna())],
}
# Questions du simulateur. Une version simplifiée du modèle suffit, et elle tient dans la page.
QUESTIONS = ["age", "age2", "femme", "nombre_diagnostics", "medicaments", "jours_hospitalises", "metformine", "insuline_oui",
             "deja_coeur", "deja_rein", "deja_respiratoire", "deja_hypertension"]


def proportion(k, n):
    """Proportion en % et intervalle de Wilson à 95 %, ou None si le groupe est trop petit."""
    if n < EFFECTIF_MINIMAL:
        return None
    p, z = k / n, 1.96
    centre, demi = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"valeur": 100 * p, "bas": 100 * (centre - demi), "haut": 100 * (centre + demi), "n": int(n)}


def suivi(y, p, tirages=1000):
    """Pour chaque part suivie : part des futurs malades trouvés, et fréquence de la maladie parmi les patients suivis."""
    y, alea = y[np.argsort(-p, kind="stable")], np.random.default_rng(GRAINE)
    rang = np.arange(len(y))
    indices = np.sort(alea.integers(0, len(y), (tirages, len(y))), axis=1)  # l'ordre de risque est conservé
    copies = y[indices]
    points = []
    for part in PARTS:
        k = round(len(y) * part / 100)
        trouves = 100 * copies[:, :k].sum(axis=1) / copies.sum(axis=1)
        points.append({"part": part, "trouves": 100 * y[rang < k].sum() / y.sum(), "bas": np.percentile(trouves, 2.5),
                       "haut": np.percentile(trouves, 97.5), "frequence": 100 * y[:k].mean()})
    return points


def questions(x):
    x = x.assign(age2=(x.age - 65) ** 2 / 100, insuline_oui=(x.insuline > 0).astype(float))
    return x[QUESTIONS]


def simulateur(nom, x, y, separation):
    """Régression logistique sur les questions du simulateur, avec son score sur les patients de test."""
    colonnes = [c for c in QUESTIONS if c != f"deja_{nom}"]
    apprentissage, test = separation
    q = questions(x)[colonnes]
    modele = LogisticRegression(C=1e6, max_iter=20000).fit(q.iloc[apprentissage], y[apprentissage])
    p = modele.predict_proba(q)[:, 1]
    return {"constante": float(modele.intercept_[0]), "poids": dict(zip(colonnes, map(float, modele.coef_[0]))),
            "moyennes": {c: float(m) for c, m in q.mean().items()},
            "auc": float(roc_auc_score(y[test], p[test])), "moyenne": 100 * float(y.mean()),
            "rangs": [100 * float(v) for v in np.percentile(p, range(0, 101, 5))]}


def donnees():
    premier, ensuite = une_ligne_par_patient(charger())
    sortie = {"patients": len(premier), "minimum": EFFECTIF_MINIMAL, "groupes": GROUPES, "complications": {}}
    publies = json.loads((RACINE / "resultats" / "complications.json").read_text(encoding="utf-8"))
    for nom, titre in COMPLICATIONS.items():
        lignes = premier.index[~premier[nom].to_numpy()]
        x, y = variables(premier.loc[lignes]), ensuite.loc[lignes, nom].to_numpy().astype(int)
        resultat, test, p = etudier(nom, premier, ensuite, details=True)
        if abs(resultat["auc"]["XGBoost"]["valeur"] - publies[nom]["auc"]["XGBoost"]["valeur"]) > 0.002:
            raise SystemExit("Le modèle ne redonne pas les résultats publiés : relancez d'abord predire_complications.py.")
        femme = x.femme.to_numpy() == 1
        par_groupe = {}
        for groupe, masque in {"tous": np.ones(len(x), bool), "femmes": femme, "hommes": ~femme}.items():
            garde = masque[test]
            yt, pt = y[test][garde], p[garde]
            cinq = np.array_split(np.argsort(pt, kind="stable"), 5)
            par_groupe[groupe] = {
                "ensemble": proportion(y[masque].sum(), masque.sum()), "test": int(garde.sum()), "futurs_malades": 1000 * float(yt.mean()),
                "auc": float(roc_auc_score(yt, pt)),
                "cinquiemes": [{"prevu": 100 * float(pt[g].mean()), **proportion(yt[g].sum(), len(g))} for g in cinq],
                "suivi": suivi(yt, pt),
                "profils": {t: [{"nom": n, "resultat": proportion(y[(c := cond(x).to_numpy() & masque)].sum(), c.sum())} for n, cond in cas
                                if not (t == "Maladies déjà notées" and n == {"coeur": "Cœur", "rein": "Rein"}[nom])]
                            for t, cas in PROFILS.items()},
            }
        separation = train_test_split(np.arange(len(y)), test_size=0.25, random_state=GRAINE, stratify=y)
        sortie["complications"][nom] = {"titre": titre, "groupes": par_groupe, "simulateur": simulateur(nom, x, y, separation)}
    return sortie


def arrondir(v):
    if isinstance(v, dict):
        return {k: arrondir(w) for k, w in v.items()}
    if isinstance(v, (list, tuple)):
        return [arrondir(w) for w in v]
    return float(f"{v:.5g}") if isinstance(v, (float, np.floating)) else v


def main():
    d = arrondir(donnees())
    modele = (RACINE / "src" / "modele_tableau.html").read_text(encoding="utf-8")
    page = modele.replace("/*DONNEES*/null", json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    (RACINE / "resultats" / "tableau_de_bord.html").write_text(page, encoding="utf-8")
    print(f"Tableau de bord écrit ({len(page) // 1000} ko)")


if __name__ == "__main__":
    main()
