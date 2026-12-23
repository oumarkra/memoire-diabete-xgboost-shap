# Prédire les complications du diabète : du mémoire aux vrais patients

Mon mémoire de master reconnaissait le type de diabète avec 90 % de réussite, mais sur des données très probablement simulées, et sans vraiment prédire les complications. Ce dépôt corrige ce travail et ajoute l'étape promise à la soutenance : **prédire de nouvelles complications chez 16 746 patients réels.**

### [Ouvrir le tableau de bord interactif](https://oumarkra.github.io/memoire-diabete-xgboost-shap/)

[![Tableau de bord](resultats/apercu_tableau.png)](https://oumarkra.github.io/memoire-diabete-xgboost-shap/)

Il s'ouvre dans un navigateur, sans installation. On y choisit combien de patients on peut suivre, on compare les profils, on essaie un profil dans un simulateur et l'on voit où le modèle se trompe.

*Master's thesis project, reworked. Part 1: predicting new heart or kidney disease at a later hospital stay on real records from 130 US hospitals (AUC 0.62 and 0.67, risk groups that differ 3 to 4-fold). Results are explored in an interactive dashboard. Part 2: 13-class diabetes type classification with XGBoost and SHAP, served by a Streamlit app and a Flask API, with a sourced question-answering chat. Includes an honest audit of the original data and deployment.*

**Origine.** Master en intelligence artificielle, Dakar Institute of Technology. Mémoire « Développement d'un système de prédiction des complications des maladies chroniques à l'aide de l'IA : cas du diabète », soutenu le 25 janvier 2025. Version reprise et complétée en décembre 2026.

> Travail de recherche et de démonstration, à ne pas utiliser pour un diagnostic.

## 1. Prédire une nouvelle complication, sur de vrais patients

**La question.** À la fin d'un premier séjour à l'hôpital, peut-on savoir quels patients diabétiques auront une nouvelle maladie du cœur ou du rein notée lors d'un séjour suivant ?

![Risque prédit et complications observées](resultats/risque_complications.png)

| | Cœur | Rein |
|---|---:|---:|
| Patients sans cette maladie notée au premier séjour | 11 209 | 14 988 |
| Nouvelle maladie notée ensuite | 24 % | 9 % |
| Parmi les 20 % classés le plus à risque | 33 % | 17 % |
| Parmi les 20 % classés le moins à risque | 10 % | 4 % |
| Score AUC (0,5 = hasard, 1 = parfait) | 0,62 (0,60 à 0,64) | 0,67 (0,64 à 0,69) |

**Ce que cela veut dire.** Le modèle sépare bien des groupes de risque : trois fois plus de nouvelles maladies du cœur dans le groupe le plus à risque que dans le moins à risque, et quatre fois plus pour le rein. En revanche, il se trompe trop souvent pour décider du sort d'un patient précis. Il pourrait aider à choisir qui suivre en priorité, pas à poser un diagnostic.

- Pour le cœur, l'âge pèse le plus. Seul, il donne déjà 0,60 : le reste ajoute peu.
- Pour le rein, l'âge seul ne donne presque rien (0,52). Le modèle s'appuie surtout sur l'absence de metformine, le nombre de diagnostics et une maladie du cœur déjà connue. La metformine est évitée quand les reins sont fragiles : ce signal révèle peut-être un problème déjà connu du médecin, mais absent du dossier.
- Une simple régression logistique fait aussi bien que XGBoost (0,62 et 0,67).

**Pourquoi 0,67 vaut mieux que 90 %.** Les 90 % ci-dessous viennent d'un exercice facile sur des données simulées. Ici, les patients sont réels et le modèle prédit un événement qui n'a pas encore eu lieu.

## 2. Reconnaître 13 types de diabète

C'est la partie d'origine du mémoire. Sur 7 000 cas jamais vus pendant l'apprentissage :

| Modèle | Bonnes réponses |
|---|---:|
| Réponse au hasard | 7,7 % |
| Régression logistique | 75,1 % |
| Réseau de neurones | 86,2 % |
| **XGBoost (retenu)** | **90,4 %** |
| Random Forest | 90,5 % |

XGBoost et Random Forest font jeu égal. XGBoost est retenu parce que son fichier est léger et que ses explications SHAP se calculent directement et exactement. Dans 98,9 % des cas, le bon type est l'un des deux premiers proposés.

![Reconnaissance par type](resultats/rappel_par_type.png)

La moyenne cache des écarts. Le diabète de type 2 n'est reconnu que dans 67 % des cas : il est confondu avec le diabète secondaire (19 %) et celui causé par les corticoïdes (12 %).

![Mesures importantes](resultats/importance_shap.png)

## 3. Poser une question

![Le chat de l'application](resultats/chat.png)

Un second onglet de l'application répond aux questions sur le diabète, sur ce projet et sur le résultat affiché (« Explique-moi ce résultat »).

- **Des réponses vérifiables.** Les réponses viennent de 46 fiches courtes. Celles sur le diabète citent leur source : OMS, CDC, NIDDK, Diabetes UK. Elles n'ont pas été relues par un médecin.
- **La sécurité d'abord.** Une urgence, une question de dose ou une détresse passe avant toute recherche. Le chat ne conseille aucun médicament.
- **Le doute est dit.** Si le chat hésite, il propose trois sujets au lieu de répondre. Le titre de la fiche est toujours affiché, pour voir tout de suite si elle correspond à la question.
- **Un modèle de langage local, si l'on veut.** Avec [Ollama](https://ollama.com), un modèle installé sur l'ordinateur reformule la réponse à partir des fiches. Toute réponse qui contient un nombre absent des fiches est écartée. Cette option a été testée avec un serveur simulé, pas encore avec un vrai modèle.

Mesure sur 55 questions nouvelles, écrites après la mise au point :

| | Résultat |
|---|---:|
| Bonne fiche affichée tout de suite | 12 sur 30 |
| Bonne fiche affichée ou proposée | 24 sur 30 |
| Autre fiche affichée à la place | 6 sur 30 |
| Questions hors sujet laissées sans réponse | 10 sur 10 |
| Situations prioritaires bien traitées | 11 sur 15 |

Les quatre situations manquées ont ensuite été ajoutées aux règles, mais d'autres formulations peuvent encore échapper au chat. C'est pourquoi l'onglet affiche toujours l'appel aux urgences. Ce chat n'est pas un service médical.

Chercher par les mots atteint ici sa limite : « Quel type touche le plus de monde ? » ne ressemble à aucune fiche. Les vecteurs de mots de spaCy, essayés sur un jeu précédent, n'ont presque rien changé. La prochaine étape est un vrai modèle de langage, avec les mêmes fiches et les mêmes règles de sécurité.

## Ce que j'ai corrigé depuis la soutenance

| Première version | Problème | Correction |
|---|---|---|
| L'application envoyait des valeurs brutes à un modèle entraîné sur des valeurs normalisées, et remplaçait par zéro les mesures non demandées | 91 % à l'entraînement, mais **7,7 % dans l'application** : elle répondait « type 2 » presque à chaque fois, sans aucun message d'erreur | Un seul chemin entre la saisie et le modèle, les 13 mesures exigées, et un test qui compare l'application au modèle |
| Un second modèle « prédisait » les complications | Elles venaient d'un tableau qui donne une complication à chaque type : le modèle apprenait encore le type | Une vraie prédiction, sur de vrais patients (partie 1). Dans l'application, le tableau est affiché comme une simple information |
| 33 variables utilisées | Les 20 variables en catégories n'apportent rien : 90,6 % avec, 90,4 % sans | 13 mesures seulement |

La première ligne est la leçon principale : un bon score à l'entraînement ne dit rien de ce que reçoit l'utilisateur.

## Utilisation

```bash
pip install -r requirements.txt
streamlit run app.py                 # application : types de diabète et chat
python api.py                        # API : POST /predire et POST /question
python -m pytest                     # tests

python src/predire_complications.py  # partie 1, avec diabetic_data.csv
python src/construire_tableau.py     # tableau de bord, avec diabetic_data.csv
python src/entrainer.py              # partie 2, avec diabetes_dataset00.csv
python src/evaluer_chat.py           # partie 3, mesure du chat
```

L'application et l'API fonctionnent sans télécharger de données. Les commandes des parties 1 et 2 refont tous les calculs et les graphiques.

L'application refuse une mesure absente ou hors des valeurs connues du modèle. Il ne devine pas.

## Limites

**Partie 1, vrais patients**

- Seuls trois diagnostics sont fournis par séjour. Une complication absente du dossier peut exister quand même.
- Seuls les patients revenus à l'hôpital sont étudiés. Ce ne sont pas tous les patients.
- Le fichier ne donne pas les dates. Les séjours sont classés par numéro, un ordre que l'âge des patients confirme : il augmente 1 567 fois et ne recule que 18 fois. On ne sait pas combien de temps sépare deux séjours.
- Hôpitaux américains, 1999 à 2008. Rien ne garantit le même résultat en Afrique de l'Ouest ou aujourd'hui.

**Partie 2, types de diabète**

- **Les données sont très probablement simulées.** Dans le fichier, avoir la mucoviscidose n'a aucun lien avec le diabète lié à la mucoviscidose, et prendre des corticoïdes n'en a aucun avec le diabète causé par les corticoïdes. Les 13 types y sont aussi fréquents les uns que les autres, alors que plusieurs sont très rares.
- La « prise de poids pendant la grossesse » est renseignée pour tout le monde, et elle compte dans la décision. Un modèle médical ne devrait pas l'utiliser ainsi.
- Le tableau des complications affiché dans l'application n'a pas été validé par un médecin.

Le sujet du mémoire visait des données multimodales. Seules des données en tableau sont utilisées ici : ni notes cliniques, ni images.

**La suite :** des dossiers datés, avec les résultats de laboratoire, puis une validation par des cliniciens dans un hôpital d'Afrique de l'Ouest.

## Données

Les fichiers ne sont pas redistribués ici. Placez-les dans `donnees/`.

- **Partie 1 :** `diabetic_data.csv`, [Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hopitals+for+years+1999-2008), Clore, Cios, DeShazo et Strack, 2014, UCI Machine Learning Repository, licence CC BY 4.0, DOI 10.24432/C5230J. Dossiers anonymes : 101 766 séjours, 71 518 patients. L'origine ethnique, présente dans le fichier, n'est pas utilisée.
- **Partie 2 :** `diabetes_dataset00.csv`, [Diabetes Dataset](https://www.kaggle.com/datasets/ankitbatra1210/diabetes-dataset), Kaggle, 70 000 lignes et 34 colonnes.

## Organisation

| Fichier | Rôle |
|---|---|
| `src/hopitaux.py` | Partie 1 : une ligne par patient, codes des complications |
| `src/predire_complications.py` | Partie 1 : modèles, mesures, graphique |
| `src/construire_tableau.py`, `src/modele_tableau.html` | Tableau de bord de la partie 1, écrit dans `resultats/tableau_de_bord.html` |
| `src/donnees.py` | Partie 2 : contrôle du fichier et séparation apprentissage, validation, test |
| `src/entrainer.py` | Partie 2 : comparaison des modèles, résultats, graphiques |
| `src/chat.py`, `src/evaluer_chat.py` | Partie 3 : règles de sécurité, recherche, réponse, mesure |
| `documents/` | Partie 3 : les fiches et leurs sources |
| `src/prediction.py` | Prédiction et explication, utilisées par l'application et l'API |
| `src/types_diabete.py` | Noms des types et tableau des complications |
| `app.py`, `api.py` | Application Streamlit et API Flask |

Code sous licence MIT.
