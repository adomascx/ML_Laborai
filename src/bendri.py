# Bendras duomenų sutvarkymas, padalijimas ir CV dalys (medžiui ir kNN)
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

SEKLA = 0
PADALIJIMO_APLANKAS = "results/padalijimas/"

POZYMIAI = ["Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "AspectRation", "Eccentricity",
            "ConvexArea", "EquivDiameter", "Extent", "Solidity", "roundness", "Compactness",
            "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4"]


def sutvarkyti_duomenis():
    # 1 laboratorinio darbo taisyklės, be pildymo klasių vidurkiais
    df = pd.read_csv("A21.csv")
    df.index.name = "ID"  # eilutės numeris A21.csv faile

    # dublikatai šalinami prieš padalijimą
    dublikatai = df.duplicated(keep="first")
    print(f"Pasikartojančių eilučių: {dublikatai.sum()} (pašalinamos)")
    df = df[~dublikatai].copy()

    # tekstas -> skaičius, netinkamos reikšmės -> NaN
    for pozymis in POZYMIAI:
        tekstas = df[pozymis].astype(str).str.replace(" px", "", regex=False)
        df[pozymis] = pd.to_numeric(tekstas, errors="coerce")

    # praleistas Eccentricity apskaičiuojamas iš ašių
    tuscia = df["Eccentricity"].isna()
    df.loc[tuscia, "Eccentricity"] = np.sqrt(1 - (df["MinorAxisLength"] / df["MajorAxisLength"]) ** 2)[tuscia]

    # praleistas roundness apskaičiuojamas iš Area ir Perimeter
    tuscia = df["roundness"].isna()
    df.loc[tuscia, "roundness"] = (4 * np.pi * df["Area"] / df["Perimeter"] ** 2)[tuscia]

    # ConvexArea negali būti mažesnis už Area
    blogi = df["ConvexArea"] < df["Area"]
    df.loc[blogi, "ConvexArea"] = (df["Area"] / df["Solidity"])[blogi]

    # Solidity negali būti > 1
    blogi = df["Solidity"] > 1
    df.loc[blogi, "Solidity"] = (df["Area"] / df["ConvexArea"])[blogi]

    # Compactness negali būti > 1
    df.loc[df["Compactness"] > 1, "Compactness"] = np.nan

    # likusios tuščios reikšmės vėliau pildomos pagal artimiausius kaimynus
    print("Liko tuščių reikšmių (bus užpildytos pagal artimiausius mokymo dalies kaimynus):")
    print(df[POZYMIAI].isna().sum()[lambda s: s > 0].to_string())
    return df


def padalyti(df):
    # 80 % mokymui, 20 % testavimui, stratifikuotai
    mokymo_id, testavimo_id = train_test_split(df.index, test_size=0.2, stratify=df["class"],
                                               random_state=SEKLA)
    # 5 dalių stratifikuota kryžminė validacija
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEKLA)
    mokymas = df.loc[mokymo_id]
    dalys = np.zeros(len(mokymas), dtype=int)
    for dalis, (_, validavimo) in enumerate(cv.split(mokymas, mokymas["class"])):
        dalys[validavimo] = dalis

    # indeksai išsaugomi priedui
    os.makedirs(PADALIJIMO_APLANKAS, exist_ok=True)
    pd.DataFrame({"ID": mokymo_id, "cv_dalis": dalys}).to_csv(PADALIJIMO_APLANKAS + "mokymas.csv", index=False)
    pd.DataFrame({"ID": testavimo_id}).to_csv(PADALIJIMO_APLANKAS + "testavimas.csv", index=False)
    return mokymo_id, testavimo_id, cv


def gauti_duomenis():
    # bendri duomenys abiem skriptams
    df = sutvarkyti_duomenis()
    mokymo_id, testavimo_id, cv = padalyti(df)
    X_mokymas, y_mokymas = df.loc[mokymo_id, POZYMIAI], df.loc[mokymo_id, "class"]
    X_testas, y_testas = df.loc[testavimo_id, POZYMIAI], df.loc[testavimo_id, "class"]
    return df, X_mokymas, y_mokymas, X_testas, y_testas, cv
