"""Prédit une nouvelle complication (cœur ou rein) notée lors d'un séjour suivant, sur de vrais patients."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from entrainer import BLEU, ENCRE, GRIS, RACINE
from hopitaux import COMPLICATIONS, LIBELLES, charger, une_ligne_par_patient, variables

GRAINE = 42


def intervalle_auc(y, p, tirages=1000):
    alea, scores = np.random.default_rng(GRAINE), []
    while len(scores) < tirages:
        i = alea.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            scores.append(roc_auc_score(y[i], p[i]))
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]


def groupes_de_risque(y, p, parts=5):
    """Fréquence observée par cinquième de risque prédit, du plus faible au plus élevé."""
    return [{"patients": len(g), "prevu": float(p[g].mean()), "observe": float(y[g].mean())}
            for g in np.array_split(np.argsort(p, kind="stable"), parts)]


def etudier(nom, premier, ensuite, details=False):
    """Résultats sur les patients de test ; avec details, aussi leur position et leur risque prédit."""
    a_risque = premier.index[~premier[nom].to_numpy()]
    x = variables(premier.loc[a_risque]).drop(columns=f"deja_{nom}")
    y = ensuite.loc[a_risque, nom].to_numpy().astype(int)
    xa, xt, ya, yt = train_test_split(x, y, test_size=0.25, random_state=GRAINE, stratify=y)
    xe, xv, ye, yv = train_test_split(xa, ya, test_size=0.2, random_state=GRAINE, stratify=ya)

    modeles = {
        "Âge seul": (make_pipeline(LogisticRegression()), ["age"]),
        "Régression logistique": (make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(),
                                                LogisticRegression(max_iter=2000)), list(x)),
    }
    probabilites = {m: modele.fit(xa[c], ya).predict_proba(xt[c])[:, 1] for m, (modele, c) in modeles.items()}
    arbre = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.03, max_depth=3, min_child_weight=10, subsample=0.8,
                              colsample_bytree=0.6, early_stopping_rounds=50, eval_metric="auc", random_state=GRAINE)
    arbre.fit(xe, ye, eval_set=[(xv, yv)], verbose=False)
    probabilites["XGBoost"] = arbre.predict_proba(xt)[:, 1]

    contributions = arbre.get_booster().predict(
        xgb.DMatrix(xt), pred_contribs=True, iteration_range=(0, arbre.best_iteration + 1))[:, :-1]
    importance = dict(sorted(zip(x, map(float, np.abs(contributions).mean(axis=0))), key=lambda t: -t[1])[:8])
    # Le meilleur modèle est désigné sur la validation, pas sur le test.
    logistique = make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(), LogisticRegression(max_iter=2000)).fit(xe, ye)
    validation = {"Régression logistique": roc_auc_score(yv, logistique.predict_proba(xv)[:, 1]),
                  "XGBoost": roc_auc_score(yv, arbre.predict_proba(xv)[:, 1])}
    retenu = max(validation, key=validation.get)
    p = probabilites[retenu]
    femme = xt.femme.to_numpy() == 1
    resultat = {
        "patients": len(y), "test": len(yt), "nouvelles_complications": int(y.sum()), "frequence": float(y.mean()),
        "auc": {m: {"valeur": float(roc_auc_score(yt, q)), "ic95": intervalle_auc(yt, q)} for m, q in probabilites.items()},
        "auc_validation": {m: float(v) for m, v in validation.items()}, "retenu": retenu,
        "auc_femmes": float(roc_auc_score(yt[femme], p[femme])), "auc_hommes": float(roc_auc_score(yt[~femme], p[~femme])),
        "brier": float(brier_score_loss(yt, p)), "brier_sans_modele": float(yt.mean() * (1 - yt.mean())),
        "groupes_de_risque": groupes_de_risque(yt, p), "importance_shap": importance,
    }
    return (resultat, x.index.get_indexer(xt.index), p) if details else resultat


def graphique(resultats):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ENCRE})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), dpi=160)
    for ax, (nom, r) in zip(axes, resultats.items()):
        g = r["groupes_de_risque"]
        observe = [100 * v["observe"] for v in g]
        ax.bar(range(5), observe, color=[GRIS] * 4 + [BLEU], width=0.68)
        for i, v in enumerate(observe):
            ax.text(i, v + max(observe) * 0.02, f"{v:.0f} %", ha="center", fontsize=10)
        ax.set_xticks(range(5), ["Très\nfaible", "Faible", "Moyen", "Élevé", "Très\nélevé"], fontsize=9.5)
        ax.set_yticks([]); ax.spines[:].set_visible(False); ax.tick_params(length=0)
        ax.set_ylim(0, max(observe) * 1.15)
        ax.set_title(COMPLICATIONS[nom], fontsize=11.5, weight="bold", loc="left")
        ax.set_xlabel("Risque prédit à la fin du premier séjour", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.85), w_pad=4)
    fig.text(0.015, 0.95, "Les patients classés à risque ont bien plus souvent une nouvelle complication", fontsize=13, weight="bold", va="center")
    fig.text(0.015, 0.895, "Part des patients de test avec une complication notée à un séjour suivant, par cinquième de risque prédit",
             fontsize=9.5, color="#5b6675", va="center")
    fig.savefig(RACINE / "resultats" / "risque_complications.png", facecolor="white"); plt.close(fig)


def main():
    premier, ensuite = une_ligne_par_patient(charger())
    resultats = {nom: etudier(nom, premier, ensuite) for nom in COMPLICATIONS}
    (RACINE / "resultats" / "complications.json").write_text(
        json.dumps({"patients_revenus": len(premier), **resultats}, ensure_ascii=False, indent=2), encoding="utf-8")
    graphique(resultats)
    print(json.dumps({"patients_revenus": len(premier), **resultats}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
