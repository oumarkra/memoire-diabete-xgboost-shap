# Le projet en questions

## De quoi parle ce projet ?
C'est un mémoire de master en intelligence artificielle, soutenu le 25 janvier 2025 au Dakar Institute of Technology, puis repris en décembre 2026. Il comprend deux parties : prédire une nouvelle maladie du cœur ou du rein chez de vrais patients diabétiques, et reconnaître 13 types de diabète.
Questions : présente le projet | c'est quoi cette application | sujet du mémoire | où a été soutenu le mémoire | quand a eu lieu la soutenance | résume le travail | but du projet

## Qui a fait ce projet ?
Oumar KRA, ingénieur en IA et data science, expert en suivi-évaluation.
Questions : qui est l'auteur | qui a créé l'application | qui est Oumar KRA | qui a développé cela

## Données utilisées : les vrais patients
Les dossiers anonymes viennent de 130 hôpitaux américains, de 1999 à 2008 : 101 766 séjours et 71 518 patients. L'étude porte sur les 16 746 patients revenus à l'hôpital. Le fichier est public, publié par l'UCI Machine Learning Repository.
Questions : combien de dossiers médicaux avez-vous analysés | d'où viennent les patients | combien de patients dans l'étude | quels hôpitaux | les données sont-elles réelles | de quand datent les données | où trouver le fichier | dossiers anonymes | dataset UCI

## Données utilisées : les 13 types de diabète
Le fichier vient de Kaggle : 70 000 lignes. Ces données sont très probablement simulées. Par exemple, avoir la mucoviscidose n'y a aucun lien avec le diabète lié à la mucoviscidose.
Questions : données simulées | fichier Kaggle | combien de lignes | base d'entraînement des types

## Résultat pour le cœur
Parmi les patients classés les plus à risque, 33 % ont ensuite une nouvelle maladie du cœur, contre 10 % parmi les moins à risque. Le score AUC est de 0,62, où 0,5 correspond au hasard. L'âge est ce qui pèse le plus.
Questions : score pour le cœur | performance sur la maladie du cœur | le modèle prédit-il la maladie du cœur

## Résultat pour le rein
Parmi les patients classés les plus à risque, 17 % ont ensuite une nouvelle maladie du rein, contre 4 % parmi les moins à risque. Le score AUC est de 0,67, où 0,5 correspond au hasard.
Questions : score pour le rein | performance sur la maladie du rein | le modèle prédit-il la maladie rénale

## Résultat pour les types de diabète : précision du modèle
Le modèle XGBoost trouve le bon type dans 90,4 % des 7 000 cas de test. Une réponse au hasard donnerait 7,7 %. Le type 2 est le plus difficile : 67 % de réussite.
Questions : le modèle se trompe-t-il souvent | taux d'erreur | le modèle est-il fiable | quelle est la précision | taux de réussite | pourcentage de bonnes réponses | quel type est le moins bien reconnu | performance de XGBoost

## Modèles comparés et algorithme choisi
Quatre modèles ont été comparés : régression logistique, réseau de neurones, Random Forest et XGBoost. Pour les types de diabète, XGBoost est retenu parce que son fichier est léger et que ses explications se calculent exactement.
Questions : quels modèles avez-vous testés | pourquoi avoir choisi XGBoost | quel algorithme | Random Forest ou XGBoost | réseau de neurones | méthode de machine learning

## Que veut dire SHAP ?
SHAP est une méthode qui explique une prédiction. Elle montre quelles mesures ont poussé le modèle vers sa réponse, et lesquelles l'en ont éloigné.
Questions : comment le modèle explique-t-il ses réponses | interprétation du modèle | explicabilité | pourquoi le modèle décide ainsi | valeurs SHAP

## Que veut dire le score AUC ?
L'AUC est la probabilité que le modèle classe un patient qui tombera malade au-dessus d'un patient qui ne le sera pas. 0,5 correspond au hasard et 1 à un classement parfait.
Questions : que veut dire 0,62 | c'est quoi l'AUC | comment lire 0,67 | signification du score

## Erreur corrigée depuis la soutenance
La première application donnait 7,7 % de bonnes réponses, alors que le modèle en donnait 91 % à l'entraînement. Elle envoyait des valeurs qui n'étaient pas préparées comme pendant l'apprentissage. C'est corrigé, et un test vérifie que cela ne se reproduit pas.
Questions : pourquoi la première application donnait de mauvais résultats | quel bug avez-vous corrigé | qu'est-ce qui a changé depuis la soutenance | problème de la première version | pourquoi 7,7 % | améliorations apportées

## Limites du projet
Les dossiers ne donnent que trois diagnostics par séjour et pas les dates. Ils viennent d'hôpitaux américains, donc rien ne garantit le même résultat en Afrique de l'Ouest. Les données des 13 types sont très probablement simulées.
Questions : ces résultats sont-ils valables dans mon pays, en Afrique | quels sont les points faibles | défauts du projet | que ne sait pas faire le modèle | marche-t-il en Afrique | critiques

## Peut-on utiliser cette application pour un diagnostic ?
Non. C'est une démonstration de recherche. Elle ne remplace ni un médecin, ni une prise de sang.
Questions : un hôpital peut-il utiliser cet outil | l'application remplace-t-elle un médecin | puis-je me fier à l'application | est-ce un dispositif médical | peut-elle dire si je suis malade | usage à l'hôpital

## Tableau de bord
Un tableau de bord interactif présente les résultats sur les vrais patients. On y choisit combien de patients suivre, on compare les profils et on essaie un simulateur. Il s'ouvre dans un navigateur : oumarkra.github.io/memoire-diabete-xgboost-shap
Questions : y a-t-il un tableau de bord | où voir les graphiques | dashboard | comment explorer les résultats | simulateur

## Suite du projet
Travailler sur des dossiers datés avec les résultats de laboratoire, puis faire valider l'outil par des cliniciens dans un hôpital d'Afrique de l'Ouest.
Questions : quelle est la prochaine étape | qu'allez-vous améliorer | perspectives | projets futurs

## Comment fonctionne ce chat ?
Il cherche la fiche la plus proche de la question, puis l'affiche avec sa source. Il n'invente pas de réponse : s'il ne trouve rien, il le dit. Les fiches sur le diabète sont tirées de l'OMS, du CDC, du NIDDK et de Diabetes UK. Elles n'ont pas été relues par un médecin.
Questions : es-tu une intelligence artificielle | qui répond à mes questions | d'où viennent tes réponses | es-tu un médecin | tes sources | ChatGPT
