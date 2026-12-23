"""Données hospitalières réelles : 101 766 séjours de patients diabétiques, États-Unis, 1999-2008.

Une ligne par patient : ce que l'on sait à la fin du premier séjour, et les complications
notées pour la première fois lors d'un séjour suivant.
"""
from pathlib import Path

import numpy as np
import pandas as pd

FICHIER = Path(__file__).resolve().parent.parent / "donnees" / "diabetic_data.csv"
SEJOURS, PATIENTS = 101_766, 71_518
DIAGNOSTICS = ["diag_1", "diag_2", "diag_3"]
DECES_OU_FIN_DE_VIE = {"11", "13", "14", "19", "20", "21"}

# Codes de la classification internationale des maladies, 9e révision (CIM-9).
CODES = {
    "coeur": {402, 404, 410, 411, 412, 413, 414, 428},
    "rein": {403, 404, 581, 582, 583, 585, 586, 588},
    "cerveau": set(range(430, 439)),
    "vaisseaux": {440, 443},
    "plaies": {707},
    "nerfs": {337, 356, 357},
    "yeux": {362},
    "hypertension": {401},
    "respiratoire": set(range(460, 520)),
    "infection": set(range(1, 140)) | {590, 595, 599, 680, 681, 682, 686},
}
CODES_DIABETE = {4: "rein", 5: "yeux", 6: "nerfs", 7: "vaisseaux"}  # 250.4x, 250.5x, 250.6x, 250.7x
COMPLICATIONS = {"coeur": "Maladie du cœur", "rein": "Maladie du rein"}


def familles(code):
    """Familles auxquelles appartient un code CIM-9, par exemple « 250.41 » : {"rein"}."""
    entier, _, decimales = str(code).strip().partition(".")
    if not entier.isdigit():
        return set()
    if int(entier) == 250:
        return {CODES_DIABETE[int(decimales[0])]} if decimales and int(decimales[0]) in CODES_DIABETE else set()
    return {f for f, codes in CODES.items() if int(entier) in codes}


def charger(fichier=FICHIER):
    if not Path(fichier).exists():
        raise SystemExit(f"Fichier absent : {fichier}\nTéléchargez « diabetic_data.csv » (voir « Données » dans le README).")
    df = pd.read_csv(fichier, dtype=str, keep_default_na=False)
    if (len(df), df.patient_nbr.nunique()) != (SEJOURS, PATIENTS):
        raise SystemExit("Ce fichier ne correspond pas à la version officielle (101 766 séjours, 71 518 patients).")
    return df


def une_ligne_par_patient(df):
    df = df.assign(ordre=df.encounter_id.astype(int)).sort_values("ordre", kind="stable")
    connus = {c: familles(c) for c in pd.unique(df[DIAGNOSTICS].to_numpy().ravel())}
    for f in CODES:
        df[f] = np.any([df[d].map(lambda c, f=f: f in connus[c]) for d in DIAGNOSTICS], axis=0)
    rang = df.groupby("patient_nbr").cumcount()
    premier = df[rang == 0].set_index("patient_nbr")
    ensuite = df[rang > 0].groupby("patient_nbr")[list(CODES)].any()
    premier = premier[~premier.discharge_disposition_id.isin(DECES_OU_FIN_DE_VIE)]
    revenus = premier.index.intersection(ensuite.index)
    return premier.loc[revenus], ensuite.loc[revenus]


def variables(premier):
    """Ce que l'on sait à la fin du premier séjour. L'origine ethnique n'est pas utilisée."""
    x = pd.DataFrame(index=premier.index)
    x["age"] = premier.age.str.extract(r"\[(\d+)-")[0].astype(float) + 5
    x["femme"] = (premier.gender == "Female").astype(float)
    for nom, col in {
        "jours_hospitalises": "time_in_hospital", "examens": "num_lab_procedures", "actes": "num_procedures",
        "medicaments": "num_medications", "consultations_avant": "number_outpatient",
        "urgences_avant": "number_emergency", "hospitalisations_avant": "number_inpatient",
        "nombre_diagnostics": "number_diagnoses",
    }.items():
        x[nom] = premier[col].astype(float)
    x["urgence"] = (premier.admission_type_id == "1").astype(float)
    x["hba1c"] = premier.A1Cresult.map({"Norm": 0, ">7": 1, ">8": 2}).astype(float)          # vide si non mesurée
    x["glycemie"] = premier.max_glu_serum.map({"Norm": 0, ">200": 1, ">300": 2}).astype(float)
    x["insuline"] = premier.insulin.map({"No": 0, "Steady": 1, "Down": 2, "Up": 3}).astype(float)
    x["metformine"] = (premier.metformin != "No").astype(float)
    x["traitement_modifie"] = (premier.change == "Ch").astype(float)
    for f in CODES:
        x[f"deja_{f}"] = premier[f].astype(float)
    return x


LIBELLES = {
    "age": "Âge", "femme": "Femme", "jours_hospitalises": "Durée du séjour", "examens": "Nombre d'examens",
    "actes": "Nombre d'actes", "medicaments": "Nombre de médicaments", "consultations_avant": "Consultations avant",
    "urgences_avant": "Passages aux urgences avant", "hospitalisations_avant": "Hospitalisations avant",
    "nombre_diagnostics": "Nombre de diagnostics", "urgence": "Admission en urgence", "hba1c": "Taux d'HbA1c",
    "glycemie": "Glycémie", "insuline": "Insuline", "metformine": "Metformine", "traitement_modifie": "Traitement modifié",
    "deja_coeur": "Maladie du cœur déjà notée", "deja_rein": "Maladie du rein déjà notée",
    "deja_cerveau": "AVC déjà noté", "deja_vaisseaux": "Atteinte des vaisseaux déjà notée",
    "deja_plaies": "Plaie chronique déjà notée", "deja_nerfs": "Atteinte des nerfs déjà notée",
    "deja_yeux": "Atteinte des yeux déjà notée", "deja_hypertension": "Hypertension déjà notée",
    "deja_respiratoire": "Maladie respiratoire déjà notée", "deja_infection": "Infection déjà notée",
}
