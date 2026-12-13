# Bendra abiem nariams (sprendimų medis ir kNN) duomenų dalis:
# duomenų sutvarkymas, mokymo / testavimo padalijimas ir CV dalys.
# Abu skriptai importuoja šį failą, todėl naudoja tuos pačius objektus, indeksus ir dalis.
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

SEKLA = 0  # random_state visur, kad rezultatai būtų atkartojami
PADALIJIMO_APLANKAS = "results/padalijimas/"

POZYMIAI = ["Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "AspectRation", "Eccentricity",
            "ConvexArea", "EquivDiameter", "Extent", "Solidity", "roundness", "Compactness",
            "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4"]


def sutvarkyti_duomenis():
    # 1 laboratorinio darbo taisyklės (python/main.py ir python/marijus.py, pirmas-laboras šaka).
    # Čia paliktos tik taisyklės, kurios naudoja TOS PAČIOS eilutės reikšmes (formulės, vienetai),
    # todėl jas galima taikyti prieš padalijimą - informacija iš testavimo imties į mokymą nepatenka.
    # 1 LD klasių vidurkių pildymas čia NETAIKOMAS: jis naudoja klasių žymes ir visą aibę.
    # Tos reikšmės paliekamos tuščios (NaN) ir vėliau užpildomos tik mokymo dalies mediana.
    df = pd.read_csv("A21.csv")
    df.index.name = "ID"  # ID - eilutės numeris A21.csv faile (nuo 0), klaidų analizei

    # dublikatai šalinami prieš padalijimą, kad ta pati pupelė nepatektų ir į mokymą, ir į testavimą
    dublikatai = df.duplicated(keep="first")
    print(f"Pasikartojančių eilučių: {dublikatai.sum()} (pašalinamos)")
    df = df[~dublikatai].copy()

    # tekstas -> skaičius: "1078.866 px" -> 1078.866, "error", "?" ir pan. -> NaN
    for pozymis in POZYMIAI:
        tekstas = df[pozymis].astype(str).str.replace(" px", "", regex=False)
        df[pozymis] = pd.to_numeric(tekstas, errors="coerce")

    # praleistas Eccentricity apskaičiuojamas iš ašių: sqrt(1 - (Minor / Major)^2)
    tuscia = df["Eccentricity"].isna()
    df.loc[tuscia, "Eccentricity"] = np.sqrt(1 - (df["MinorAxisLength"] / df["MajorAxisLength"]) ** 2)[tuscia]

    # praleistas roundness apskaičiuojamas: 4 * pi * Area / Perimeter^2
    tuscia = df["roundness"].isna()
    df.loc[tuscia, "roundness"] = (4 * np.pi * df["Area"] / df["Perimeter"] ** 2)[tuscia]

    # ConvexArea negali būti mažesnis už Area (tarp jų ir neigiami) -> Area / Solidity
    blogi = df["ConvexArea"] < df["Area"]
    df.loc[blogi, "ConvexArea"] = (df["Area"] / df["Solidity"])[blogi]

    # Solidity negali būti > 1 -> Area / ConvexArea
    blogi = df["Solidity"] > 1
    df.loc[blogi, "Solidity"] = (df["Area"] / df["ConvexArea"])[blogi]

    # Compactness > 1 neįmanoma; 1 LD jis keistas klasės vidurkiu, čia paliekamas tuščias
    df.loc[df["Compactness"] > 1, "Compactness"] = np.nan

    # Extent ir ShapeFactor4 neapskaičiuojami iš kitų požymių - lieka tušti (NaN)
    print("Liko tuščių reikšmių (bus užpildytos mokymo dalies mediana):")
    print(df[POZYMIAI].isna().sum()[lambda s: s > 0].to_string())
    return df


def padalyti(df):
    # 80 % mokymui, 20 % galutiniam testavimui, stratifikuotai (klasių proporcijos išlieka)
    mokymo_id, testavimo_id = train_test_split(df.index, test_size=0.2, stratify=df["class"],
                                               random_state=SEKLA)
    # 5 dalių stratifikuota kryžminė validacija mokymo imtyje
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEKLA)
    mokymas = df.loc[mokymo_id]
    dalys = np.zeros(len(mokymas), dtype=int)  # kiekvienam mokymo objektui - jo validavimo dalies numeris
    for dalis, (_, validavimo) in enumerate(cv.split(mokymas, mokymas["class"])):
        dalys[validavimo] = dalis

    # indeksai išsaugomi, kad juos būtų galima pateikti priede ir patikrinti
    os.makedirs(PADALIJIMO_APLANKAS, exist_ok=True)
    pd.DataFrame({"ID": mokymo_id, "cv_dalis": dalys}).to_csv(PADALIJIMO_APLANKAS + "mokymas.csv", index=False)
    pd.DataFrame({"ID": testavimo_id}).to_csv(PADALIJIMO_APLANKAS + "testavimas.csv", index=False)
    return mokymo_id, testavimo_id, cv


def gauti_duomenis():
    # vienas iškvietimas abiem skriptams: sutvarkyti duomenys, padalijimas ir CV
    df = sutvarkyti_duomenis()
    mokymo_id, testavimo_id, cv = padalyti(df)
    X_mokymas, y_mokymas = df.loc[mokymo_id, POZYMIAI], df.loc[mokymo_id, "class"]
    X_testas, y_testas = df.loc[testavimo_id, POZYMIAI], df.loc[testavimo_id, "class"]
    return df, X_mokymas, y_mokymas, X_testas, y_testas, cv
