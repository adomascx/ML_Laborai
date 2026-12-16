# reikia pirma paleisti dbscan_analize.py (erdves.npz ir B2_rezultatai.csv)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

aplankas = "results/klasteriai_veisles/"
os.makedirs(aplankas, exist_ok=True)

df = pd.read_csv("results/A21_cleaned.csv")
veisles = df["class"].values
VEISLES = ["BARBUNYA", "BOMBAY", "CALI"]
erdves = dict(np.load("results/dbscan/erdves.npz"))
parametrai = pd.read_csv("results/dbscan/B2_rezultatai.csv", index_col="erdve")

blogas_area = abs(df["Area"] / (np.pi / 4 * df["EquivDiameter"] ** 2) - 1) > 0.05
blogas_major = abs(df["MajorAxisLength"] / (df["AspectRation"] * df["MinorAxisLength"]) - 1) > 0.05
iskraipyta = (blogas_area | blogas_major).values

zymes = {}
for erdve in erdves:
    Y = erdves[erdve]
    zymes[(erdve, "k-means")] = KMeans(n_clusters=3, n_init=50, random_state=0).fit_predict(Y)

    ms = int(parametrai.loc[erdve, "min_samples"]) # type: ignore
    atstumai, _ = NearestNeighbors(n_neighbors=ms).fit(Y).kneighbors(Y)
    atstumai = np.sort(atstumai[:, -1])
    x = np.linspace(0, 1, len(atstumai))
    y = (atstumai - atstumai[0]) / (atstumai[-1] - atstumai[0])
    eps = atstumai[np.argmax(x - y)] * parametrai.loc[erdve, "daugiklis"]
    zymes[(erdve, "DBSCAN")] = DBSCAN(eps=eps, min_samples=ms).fit_predict(Y)

# klasterio veisle = dazniausia jo veisle
busenos = {}
suvestine = []
pagal_veisle = []
sudetis = []
for raktas in zymes:
    erdve, algoritmas = raktas
    z = zymes[raktas]
    lentele = pd.crosstab(z, veisles)[VEISLES]
    klasterio_veisle = {}
    for k in lentele.index:
        if k != -1:
            klasterio_veisle[k] = lentele.loc[k].idxmax()

    busena = []
    for i in range(len(z)):
        if z[i] == -1:
            busena.append("be klasterio")
        elif klasterio_veisle[z[i]] == veisles[i]:
            busena.append("sava")
        else:
            busena.append("kita")
    busena = np.array(busena)
    busenos[raktas] = busena

    suvestine.append({"erdve": erdve, "algoritmas": algoritmas, "klasteriu_sk": len(klasterio_veisle),
                      "sava": np.sum(busena == "sava"), "kita": np.sum(busena == "kita"),
                      "be_klasterio": np.sum(busena == "be klasterio"),
                      "sava_proc": np.mean(busena == "sava") * 100,
                      "ARI_su_veislemis": adjusted_rand_score(veisles, z)}) # type: ignore
    for v in VEISLES:
        b = busena[veisles == v]
        pagal_veisle.append({"erdve": erdve, "algoritmas": algoritmas, "veisle": v, "objektu": len(b),
                             "sava": np.sum(b == "sava"), "kita": np.sum(b == "kita"),
                             "be_klasterio": np.sum(b == "be klasterio"), "sava_proc": np.mean(b == "sava") * 100})
    for k in lentele.index:
        eil = {"erdve": erdve, "algoritmas": algoritmas, "klasteris": k,
               "vyrauja": klasterio_veisle.get(k, "triukšmas")}
        for v in VEISLES:
            eil[v] = lentele.loc[k, v]
        eil["geometriskai_nesuderinamu"] = iskraipyta[z == k].sum() # type: ignore
        sudetis.append(eil)

suvestine = pd.DataFrame(suvestine)
pagal_veisle = pd.DataFrame(pagal_veisle)
sudetis = pd.DataFrame(sudetis)
suvestine.to_csv(aplankas + "suvestine.csv", index=False)
pagal_veisle.to_csv(aplankas + "pagal_veisle.csv", index=False)
sudetis.to_csv(aplankas + "sudetis.csv", index=False)
print(suvestine.round(3).to_string(index=False))
print("Visus priskyrus dažniausiai veislei:", pd.Series(veisles).value_counts(normalize=True).max())
print(pagal_veisle.round(1).to_string(index=False))
print(sudetis.to_string(index=False))

bendra = pd.crosstab(busenos[("Originali", "k-means")], busenos[("Originali", "DBSCAN")],
                     rownames=["k-means"], colnames=["DBSCAN"])
bendra.to_csv(aplankas + "abu_algoritmai.csv")
print(bendra)

spalvos = {"sava": "tab:blue", "kita": "tab:orange", "be_klasterio": "lightgrey"}
pavadinimai = {"sava": "savo veislės klasteryje", "kita": "kitos veislės klasteryje",
               "be_klasterio": "be klasterio (triukšmas)"}
fig, asys = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for n, algoritmas in enumerate(["k-means", "DBSCAN"]):
    ax = asys[n]
    d = suvestine[suvestine["algoritmas"] == algoritmas].iloc[::-1]
    kaire = np.zeros(len(d))
    for b in spalvos:
        plotis = d[b].values
        ax.barh(d["erdve"], plotis, left=kaire, color=spalvos[b], label=pavadinimai[b])
        for i in range(len(plotis)):
            if plotis[i] > 150: # type: ignore
                ax.text(kaire[i] + plotis[i] / 2, i, plotis[i], ha="center", va="center", fontsize=9, # type: ignore
                        color="white" if b == "sava" else "black")
        kaire += plotis # type: ignore
    ax.set_title(algoritmas)
    ax.set_xlabel("Objektų skaičius")
    ax.set_xlim(0, len(df))
handles, labels = asys[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(aplankas + "suvestine.png", dpi=150)
plt.close(fig)
