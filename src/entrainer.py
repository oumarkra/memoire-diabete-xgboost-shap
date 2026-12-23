"""Entraîne et compare les modèles, mesure les limites des données, écrit les résultats et les graphiques."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import chi2_contingency
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from donnees import CIBLE, MESURES, charger, separer
from types_diabete import NOMS, nom_francais

RACINE = Path(__file__).resolve().parent.parent
GRAINE = 42
BLEU, GRIS, ENCRE = "#2a78d6", "#c9ced6", "#26303d"


def xgboost():
    return xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, random_state=GRAINE, tree_method="hist")


def mesurer(modele, x, y):
    p = modele.predict(x)
    return {"exactitude": accuracy_score(y, p), "f1_macro": f1_score(y, p, average="macro")}


def main():
    df = charger()
    app, val, test = separer(df)
    code = {n: i for i, n in enumerate(NOMS)}
    y = {k: d[CIBLE].map(code).to_numpy() for k, d in (("app", app), ("val", val), ("test", test))}
    cols = list(MESURES)
    x = {k: d[cols].astype(float) for k, d in (("app", app), ("val", val), ("test", test))}

    modeles = {
        "Régression logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=20, max_features="log2",
                                                min_samples_split=10, n_jobs=-1, random_state=GRAINE),
        "Réseau de neurones": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(128, 64), early_stopping=True, random_state=GRAINE)),
        "XGBoost": xgboost(),
    }
    comparaison = {}
    for nom, m in modeles.items():
        m.fit(x["app"], y["app"])
        comparaison[nom] = {"validation": mesurer(m, x["val"], y["val"]), "test": mesurer(m, x["test"], y["test"])}
        print(nom, {k: round(v["exactitude"], 4) for k, v in comparaison[nom].items()}, flush=True)
    retenu = modeles["XGBoost"]

    # Les 20 réponses en catégories apportent-elles quelque chose ?
    categories = [c for c in df.columns if c not in cols and c not in (CIBLE, "Complications")]
    recode = lambda d: pd.concat([d[cols].astype(float).reset_index(drop=True), pd.DataFrame(
        {c: pd.Categorical(d[c], categories=sorted(df[c].unique())).codes for c in categories})], axis=1)
    complet = xgboost().fit(recode(app), y["app"])
    p_valeurs = {c: float(chi2_contingency(pd.crosstab(df[c], df[CIBLE]))[1]) for c in categories}

    proba = retenu.predict_proba(x["test"])
    predit = proba.argmax(1)
    deux = np.argsort(proba, axis=1)[:, -2:]
    matrice = confusion_matrix(y["test"], predit, normalize="true")
    np_diag = matrice.copy(); np.fill_diagonal(np_diag, 0)
    confusions = [(NOMS[i], NOMS[j], float(np_diag[i, j])) for i, j in
                  sorted(np.ndindex(np_diag.shape), key=lambda t: -np_diag[t])[:4]]

    booster = retenu.get_booster()
    d = xgb.DMatrix(x["test"].to_numpy(), feature_names=cols)
    contrib = np.abs(booster.predict(d, pred_contribs=True)[:, :, :-1]).mean(axis=(0, 1))
    booster.feature_names = cols
    booster.save_model(RACINE / "modele" / "xgboost.json")

    resultats = {
        "lignes": len(df), "test": len(test), "types": len(NOMS), "hasard": 1 / len(NOMS),
        "comparaison": comparaison,
        "bon_type_dans_les_deux_premiers": float(np.mean([v in d for v, d in zip(y["test"], deux)])),
        "exactitude_avec_les_33_variables": accuracy_score(y["test"], complet.predict(recode(test))),
        "categories": len(categories), "categories_p_inferieur_0_05": [c for c, p in p_valeurs.items() if p < 0.05],
        "p_valeurs": p_valeurs,
        "rappel_par_type": {n: float(matrice[i, i]) for i, n in enumerate(NOMS)},
        "principales_confusions": confusions,
        "importance_shap": dict(sorted(zip(cols, map(float, contrib)), key=lambda t: -t[1])),
    }
    (RACINE / "resultats" / "resultats.json").write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    graphiques(resultats)
    print(json.dumps({k: v for k, v in resultats.items() if k != "p_valeurs"}, ensure_ascii=False, indent=1))


def barres(noms, valeurs, titre, sous_titre, fichier, formats, forts):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ENCRE, "axes.labelcolor": ENCRE})
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(noms) + 1.5), dpi=160)
    ax.barh(range(len(noms)), valeurs, color=[BLEU if f else GRIS for f in forts], height=0.62)
    for i, v in enumerate(valeurs):
        ax.text(v + max(valeurs) * 0.01, i, formats(v), va="center", fontsize=9)
    ax.set_yticks(range(len(noms)), noms, fontsize=9.5)
    ax.invert_yaxis(); ax.set_xticks([]); ax.set_xlim(0, max(valeurs) * 1.1)
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / fig.get_figheight()))
    fig.text(0.015, 1 - 0.28 / fig.get_figheight(), titre, fontsize=13, weight="bold", va="center")
    fig.text(0.015, 1 - 0.55 / fig.get_figheight(), sous_titre, fontsize=9.5, va="center", color="#5b6675")
    fig.savefig(RACINE / "resultats" / fichier, facecolor="white"); plt.close(fig)


def graphiques(r):
    pct = lambda v: f"{100 * v:.0f} %"
    rappel = sorted(r["rappel_par_type"].items(), key=lambda t: -t[1])
    barres([nom_francais(n) for n, _ in rappel], [v for _, v in rappel], "Tous les types ne sont pas aussi faciles à reconnaître",
           "Part des cas de chaque type correctement reconnus par XGBoost, sur 7 000 cas de test (en gris : moins de 85 %)",
           "rappel_par_type.png", pct, [v >= 0.85 for _, v in rappel])
    imp = list(r["importance_shap"].items())
    barres([MESURES[n][0] for n, _ in imp], [v for _, v in imp], "Quelles mesures pèsent le plus dans la décision ?",
           "Effet moyen de chaque mesure (valeurs SHAP absolues, 7 000 cas de test ; en bleu : les trois premières)", "importance_shap.png",
           lambda v: f"{v:.2f}".replace(".", ","), [i < 3 for i in range(len(imp))])


if __name__ == "__main__":
    main()
