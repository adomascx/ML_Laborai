# 3 laboratorinis darbas: kiek objektų pateko ne į savo veislės klasterį arba liko be klasterio (k-means ir DBSCAN)
# Prieš paleidžiant reikia įvykdyti dbscan_analize.py: iš jo imamos erdvės (erdves.npz) ir parinkti DBSCAN parametrai.
# Objektų veislės naudojamos TIK rezultatui įvertinti. Klasterizuojant naudotas tik veislių SKAIČIUS (k-means k = 3).
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

APLANKAS = "results/klasteriai_veisles/"
os.makedirs(APLANKAS, exist_ok=True)

df = pd.read_csv("results/A21_cleaned.csv")
veisles = df["class"].to_numpy()
VEISLES = ["BARBUNYA", "BOMBAY", "CALI"]
erdves = dict(np.load("results/dbscan/erdves.npz"))  # abu algoritmai vertinami TOSE PAČIOSE erdvėse
dbscan_parametrai = pd.read_csv("results/dbscan/B2_rezultatai.csv").set_index("erdve")

# geometriškai nesuderinamos eilutės (ta pati taisyklė kaip dbscan_analize.py, EksperimentasA5)
blogas_area = (df["Area"] / (np.pi / 4 * df["EquivDiameter"] ** 2) - 1).abs() > 0.05
blogas_major = (df["MajorAxisLength"] / (df["AspectRation"] * df["MinorAxisLength"]) - 1).abs() > 0.05
iskraipyta = (blogas_area | blogas_major).to_numpy()


# 1 ŽINGSNIS: galutiniai abiejų algoritmų klasteriai kiekvienoje erdvėje
zymes = {}
for erdve, Y in erdves.items():
    zymes[(erdve, "k-means")] = KMeans(n_clusters=3, n_init=50, random_state=0).fit_predict(Y)

    # DBSCAN: eps = kelio taškas x daugiklis, parinktas dbscan_analize.py (EksperimentasB2)
    p = dbscan_parametrai.loc[erdve]
    atstumai, _ = NearestNeighbors(n_neighbors=int(p["min_samples"])).fit(Y).kneighbors(Y)
    atstumai = np.sort(atstumai[:, -1])
    x = np.linspace(0, 1, len(atstumai))
    y = (atstumai - atstumai[0]) / (atstumai[-1] - atstumai[0])
    eps = atstumai[np.argmax(x - y)] * p["daugiklis"]
    zymes[(erdve, "DBSCAN")] = DBSCAN(eps=eps, min_samples=int(p["min_samples"])).fit_predict(Y)


# 2 ŽINGSNIS: kiekvienam objektui nustatoma būsena
#   klasterio veislė - dažniausia jo objektų veislė (klasteris veislės pavadinimo neturi, todėl jį priskiriame patys)
#   sava    - objekto veislė sutampa su klasterio veisle
#   kita    - objektas pateko į klasterį, kuriame vyrauja kita veislė
#   be klasterio - DBSCAN triukšmas (-1); k-means tokių neturi, nes klasteriui priskiria kiekvieną objektą
busenos, suvestine, pagal_veisle, sudetis = {}, [], [], []
for (erdve, algoritmas), z in zymes.items():
    lentele = pd.crosstab(z, veisles)[VEISLES]
    klasterio_veisle = lentele.drop(index=-1, errors="ignore").idxmax(axis=1)
    priskirta = pd.Series(z).map(klasterio_veisle).to_numpy()  # triukšmui - NaN
    busena = np.where(z == -1, "be klasterio", np.where(priskirta == veisles, "sava", "kita"))
    busenos[(erdve, algoritmas)] = busena

    suvestine.append({"erdve": erdve, "algoritmas": algoritmas, "klasteriu_sk": len(klasterio_veisle),
                      "sava": (busena == "sava").sum(), "kita": (busena == "kita").sum(),
                      "be_klasterio": (busena == "be klasterio").sum(), "sava_proc": (busena == "sava").mean() * 100,
                      "ARI_su_veislemis": adjusted_rand_score(veisles, z)})
    for veisle in VEISLES:
        b = busena[veisles == veisle]
        pagal_veisle.append({"erdve": erdve, "algoritmas": algoritmas, "veisle": veisle, "objektu": len(b),
                             "sava": (b == "sava").sum(), "kita": (b == "kita").sum(),
                             "be_klasterio": (b == "be klasterio").sum(), "sava_proc": (b == "sava").mean() * 100})
    for klasteris, eilute in lentele.iterrows():
        sudetis.append({"erdve": erdve, "algoritmas": algoritmas, "klasteris": klasteris,
                        "vyrauja": klasterio_veisle.get(klasteris, "triukšmas"), **eilute,
                        "geometriskai_nesuderinamu": iskraipyta[z == klasteris].sum()})

suvestine, pagal_veisle, sudetis = pd.DataFrame(suvestine), pd.DataFrame(pagal_veisle), pd.DataFrame(sudetis)
assert (suvestine[["sava", "kita", "be_klasterio"]].sum(axis=1) == len(df)).all()  # kiekvienas objektas suskaičiuotas kartą
suvestine.to_csv(APLANKAS + "suvestine.csv", index=False)
pagal_veisle.to_csv(APLANKAS + "pagal_veisle.csv", index=False)
sudetis.to_csv(APLANKAS + "sudetis.csv", index=False)
print("Objektai savo veislės klasteryje, kitos veislės klasteryje ir be klasterio:")
print(suvestine.round(3).to_string(index=False))
print(f"Palyginimui: visus objektus priskyrus dažniausiai veislei, sutaptų {pd.Series(veisles).value_counts(normalize=True).max():.1%}")
print("\nPagal veislę:\n", pagal_veisle.round(1).to_string(index=False))
print("\nKlasterių sudėtis:\n", sudetis.to_string(index=False))


# 3 ŽINGSNIS: ar abu algoritmai nesutampa dėl tų pačių objektų (originali erdvė)
bendra = pd.crosstab(busenos[("Originali", "k-means")], busenos[("Originali", "DBSCAN")],
                     rownames=["k-means"], colnames=["DBSCAN"])
bendra.to_csv(APLANKAS + "abu_algoritmai.csv")
print("\nTų pačių objektų būsena pagal abu algoritmus (originali erdvė):\n", bendra)


# 4 ŽINGSNIS: grafikas - objektų dalys pagal būseną kiekvienoje erdvėje
SPALVOS = {"sava": "tab:blue", "kita": "tab:orange", "be_klasterio": "lightgrey"}
PAVADINIMAI = {"sava": "savo veislės klasteryje", "kita": "kitos veislės klasteryje", "be_klasterio": "be klasterio (triukšmas)"}
fig, asys = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, algoritmas in zip(asys, ["k-means", "DBSCAN"]):
    d = suvestine[suvestine["algoritmas"] == algoritmas].iloc[::-1]  # pirma erdvė - viršuje
    kaire = np.zeros(len(d))
    for busena, spalva in SPALVOS.items():
        plotis = d[busena].to_numpy()
        ax.barh(d["erdve"], plotis, left=kaire, color=spalva, label=PAVADINIMAI[busena])
        for i, (pradzia, n) in enumerate(zip(kaire, plotis)):
            if n > 150:  # labai siaurose juostose skaičius netelpa (jie yra lentelėje)
                ax.text(pradzia + n / 2, i, n, ha="center", va="center", fontsize=9,
                        color="white" if busena == "sava" else "black")
        kaire += plotis
    ax.set_title(algoritmas)
    ax.set_xlabel("Objektų skaičius")
    ax.set_xlim(0, len(df))
fig.legend(*asys[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(APLANKAS + "suvestine.png", dpi=150)
plt.close(fig)
