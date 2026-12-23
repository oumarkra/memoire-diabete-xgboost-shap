"""Chargement et contrôle du fichier Kaggle, puis séparation apprentissage / validation / test."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

FICHIER = Path(__file__).resolve().parent.parent / "donnees" / "diabetes_dataset00.csv"
CIBLE = "Target"

# Les 13 mesures : nom dans le fichier, libellé français, minimum et maximum observés.
# L'ordre compte : c'est celui des colonnes du modèle.
MESURES = {
    "Insulin Levels": ("Insuline (µU/mL)", 5, 49),
    "Age": ("Âge (années)", 0, 79),
    "BMI": ("Indice de masse corporelle", 12, 39),
    "Blood Pressure": ("Tension artérielle (mmHg)", 60, 149),
    "Cholesterol Levels": ("Cholestérol (mg/dL)", 100, 299),
    "Waist Circumference": ("Tour de taille (unité du fichier)", 20, 54),
    "Blood Glucose Levels": ("Glycémie (mg/dL)", 80, 299),
    "Weight Gain During Pregnancy": ("Prise de poids pendant la grossesse", 0, 39),
    "Pancreatic Health": ("Santé du pancréas (score)", 10, 99),
    "Pulmonary Function": ("Fonction pulmonaire (score)", 30, 89),
    "Neurological Assessments": ("Évaluation neurologique (score)", 1, 3),
    "Digestive Enzyme Levels": ("Enzymes digestives (score)", 10, 99),
    "Birth Weight": ("Poids de naissance (g)", 1500, 4499),
}


def charger(fichier=FICHIER):
    fichier = Path(fichier)
    if not fichier.exists():
        raise SystemExit(
            f"Fichier absent : {fichier}\nTéléchargez « diabetes_dataset00.csv » sur Kaggle "
            "(voir « Données » dans le README) et placez-le dans le dossier donnees/."
        )
    df = pd.read_csv(fichier)
    manquantes = [c for c in (CIBLE, *MESURES) if c not in df.columns]
    if manquantes:
        raise SystemExit(f"Colonnes absentes : {', '.join(manquantes)}")
    if df[[CIBLE, *MESURES]].isna().any().any():
        raise SystemExit("Le fichier contient des valeurs vides.")
    return df


def separer(df, graine=42):
    """80 % apprentissage, 10 % validation, 10 % test, avec les mêmes proportions de chaque type."""
    apprentissage, reste = train_test_split(df, test_size=0.2, random_state=graine, stratify=df[CIBLE])
    validation, test = train_test_split(reste, test_size=0.5, random_state=graine, stratify=reste[CIBLE])
    return apprentissage, validation, test
