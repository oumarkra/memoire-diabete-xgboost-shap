"""Noms français des 13 types et complications souvent associées.

Les complications viennent d'un tableau écrit à la main dans le mémoire.
Ce ne sont PAS des prédictions du modèle et ce tableau n'a pas été validé par un médecin.
"""

TYPES = {
    "Cystic Fibrosis-Related Diabetes (CFRD)": ("Diabète lié à la mucoviscidose", ["Problèmes pulmonaires"]),
    "Gestational Diabetes": ("Diabète gestationnel", ["Malformations congénitales", "Poids excessif à la naissance"]),
    "LADA": ("LADA, diabète auto-immun de l'adulte", ["Problèmes auto-immuns"]),
    "MODY": ("MODY, diabète d'origine génétique", ["Diabète modéré"]),
    "Neonatal Diabetes Mellitus (NDM)": ("Diabète néonatal", ["Retard de développement"]),
    "Prediabetic": ("Prédiabète", ["Risque accru de diabète"]),
    "Secondary Diabetes": ("Diabète secondaire", ["Troubles endocriniens"]),
    "Steroid-Induced Diabetes": ("Diabète causé par les corticoïdes", ["Ostéoporose", "Immunosuppression"]),
    "Type 1 Diabetes": ("Diabète de type 1", ["Insuffisance rénale", "Rétinopathie"]),
    "Type 2 Diabetes": ("Diabète de type 2", ["Maladies cardiovasculaires", "Neuropathie"]),
    "Type 3c Diabetes (Pancreatogenic Diabetes)": ("Diabète de type 3c (pancréas)", ["Troubles pancréatiques"]),
    "Wolcott-Rallison Syndrome": ("Syndrome de Wolcott-Rallison", ["Dysfonctionnement hépatique"]),
    "Wolfram Syndrome": ("Syndrome de Wolfram", ["Perte de vision", "Perte d'audition"]),
}
NOMS = sorted(TYPES)  # l'ordre des classes du modèle


def nom_francais(nom):
    return TYPES[nom][0]


def complications(nom):
    return list(TYPES[nom][1])
