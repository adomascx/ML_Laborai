import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment

os.makedirs("results/kmeans/figs", exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

K = 3
N_INIT = 50  # su 10 kai kurios imtys istrigdavo blogesniame minimume
ERDVES = ["Originali", "PCA 2D", "PCA 4D", "UMAP 2D", "UMAP 5D"]

df = pd.read_csv("results/A21_cleaned.csv")
klases = df["class"].values
pozymiai = df.drop(columns=["class", "change_log"])

# salinami koreliuoti pozymiai
kor = pozymiai.corr(method="spearman").abs()
stulpeliai = list(pozymiai.columns)
salinti = []
for i in range(len(stulpeliai)):
    if stulpeliai[i] in salinti:
        continue
    for j in range(i + 1, len(stulpeliai)):
        if kor.iloc[i, j] > 0.9 and stulpeliai[j] not in salinti:
            salinti.append(stulpeliai[j])
pozymiai = pozymiai.drop(columns=salinti)

q1 = pozymiai.quantile(0.25)
q3 = pozymiai.quantile(0.75)
isskirtys = (pozymiai < q1 - 7.5 * (q3 - q1)) | (pozymiai > q3 + 7.5 * (q3 - q1))

X = StandardScaler().fit_transform(pozymiai)

print("Objektų:", len(X))
print("Pašalinti požymiai:", salinti)
print("Likę požymiai:", list(pozymiai.columns))
print(pd.Series(klases).value_counts())
print("Išskirtys pagal požymį:")
print(isskirtys.sum())
print("Eilučių su išskirtimi:", isskirtys.any(axis=1).sum())


def jaccard(a, b):
    n = pd.crosstab(a, b).values.astype(np.int64)
    abu = (n * (n - 1) // 2).sum()
    eil = n.sum(axis=1)
    st = n.sum(axis=0)
    viena = (eil * (eil - 1) // 2).sum() + (st * (st - 1) // 2).sum()
    return abu / (viena - abu)


def suderinti(atskaita, zymes):
    # pernumeruoja klasterius kad sutaptu su atskaitos numeriais
    lentele = pd.crosstab(zymes, atskaita)
    eil, st = linear_sum_assignment(-lentele.values)
    nauji = {}
    for i in range(len(eil)):
        nauji[lentele.index[eil[i]]] = lentele.columns[st[i]]
    sk = max(atskaita) + 1
    for z in lentele.index:
        if z not in nauji:
            nauji[z] = sk
            sk += 1
    return np.array([nauji[z] for z in zymes])


def sumazinti(X, erdve, seed):
    if erdve == "Originali":
        return X
    d = int(erdve[-2])
    if erdve.startswith("PCA"):
        return PCA(n_components=d).fit_transform(X)
    return umap.UMAP(n_neighbors=15, min_dist=0.0, n_components=d, random_state=seed, n_jobs=1).fit_transform(X)


def EksperimentasA1(X):
    inercijos = []
    siluetai = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=N_INIT, random_state=0).fit(X)
        inercijos.append(km.inertia_)
        siluetai.append(silhouette_score(X, km.labels_))
    lentele = pd.DataFrame({"k": range(2, 11), "inercija": inercijos, "silhouette": siluetai})
    lentele.to_csv("results/kmeans/A1_k_parinkimas.csv", index=False)
    print(lentele.round(3))

    # elbow: taskas labiausiai nutoles nuo tieses tarp kreives galu
    x = np.linspace(0, 1, len(inercijos))
    y = np.array(inercijos)
    y = (y - y.min()) / (y.max() - y.min())
    k_elbow = np.argmax(1 - x - y) + 2
    k_sil = np.argmax(siluetai) + 2
    print("Empyrinis k:", len(set(klases)))
    print("Elbow k:", k_elbow)
    print("Siluetas k:", k_sil)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(lentele["k"], inercijos, marker="o")
    ax1.scatter(k_elbow, inercijos[k_elbow - 2], color="red", s=80, zorder=3, label=f"siūlo k={k_elbow}")
    ax1.set_title("Elbow: inercija ↓")
    ax2.plot(lentele["k"], siluetai, marker="o")
    ax2.scatter(k_sil, siluetai[k_sil - 2], color="red", s=80, zorder=3, label=f"siūlo k={k_sil}")
    ax2.set_title("Vidutinis siluetas ↑")
    for ax in [ax1, ax2]:
        ax.axvline(len(set(klases)), color="grey", linestyle="--", label=f"empyrinis k={len(set(klases))}")
        ax.set_xlabel("k")
        ax.legend()
    fig.suptitle("k-means: optimalaus klasterių skaičiaus parinkimas (originali erdvė)")
    fig.tight_layout()
    fig.savefig("results/kmeans/figs/A1_k_parinkimas.png", dpi=150)
    plt.close(fig)


def EksperimentasA2(X):
    z_eukl = KMeans(n_clusters=K, n_init=N_INIT, random_state=0).fit_predict(X)
    Xn = normalize(X)  # kosinusinis atstumas - eilutes normuojamos i ilgi 1
    z_kos = KMeans(n_clusters=K, n_init=N_INIT, random_state=0).fit_predict(Xn)

    print("Euklidinis dydžiai:", sorted(np.bincount(z_eukl), reverse=True))
    print("Kosinusinis dydžiai:", sorted(np.bincount(z_kos), reverse=True))
    print("Euklidinis siluetas:", round(silhouette_score(X, z_eukl), 3))
    print("Kosinusinis siluetas (kosinusinis atstumas):", round(silhouette_score(X, z_kos, metric="cosine"), 3))
    print("Kosinusinis siluetas (euklidinis atstumas):", round(silhouette_score(X, z_kos), 3))
    print("ARI tarp jų:", round(adjusted_rand_score(z_eukl, z_kos), 3))

    eilute = {"erdve": "Originali", "algoritmas": "k-means",
              "parametrai": f"k={K}, kosinusinis (eilutės normuotos), k-means++, n_init={N_INIT}, random_state=0",
              "k": K,
              "silhouette": silhouette_score(Xn, z_kos),
              "CH": calinski_harabasz_score(Xn, z_kos),
              "DB": davies_bouldin_score(Xn, z_kos),
              "ARI": adjusted_rand_score(z_eukl, z_kos),
              "NMI": normalized_mutual_info_score(z_eukl, z_kos),
              "Jaccard": jaccard(z_eukl, z_kos)}

    Y2 = PCA(n_components=2).fit_transform(X)
    fig, asys = plt.subplots(1, 2, figsize=(11, 4.5))
    asys[0].scatter(Y2[:, 0], Y2[:, 1], s=4, c=z_eukl, cmap="tab10", vmin=0, vmax=9)
    asys[0].set_title("euklidinis")
    asys[1].scatter(Y2[:, 0], Y2[:, 1], s=4, c=suderinti(z_eukl, z_kos), cmap="tab10", vmin=0, vmax=9)
    asys[1].set_title(f"kosinusinis, ARI su euklidiniu {adjusted_rand_score(z_eukl, z_kos):.3f}")
    for ax in asys:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"k-means (k={K}) su skirtingais atstumo matais (piešta PCA 2D)")
    fig.tight_layout()
    fig.savefig("results/kmeans/figs/A2_matai_klasteriai.png", dpi=150)
    plt.close(fig)

    return eilute


def EksperimentasA3(X):
    km = KMeans(n_clusters=K, n_init=N_INIT, random_state=0).fit(X)
    zymes = km.labels_
    print("Atskaita: siluetas", round(silhouette_score(X, zymes), 3),
          "CH", round(calinski_harabasz_score(X, zymes), 1),
          "DB", round(davies_bouldin_score(X, zymes), 3),
          "inercija", round(km.inertia_, 1))

    # atsiskyreliai: atstumas iki centro > Q3 + 3*IQR to klasterio
    atstumas = np.linalg.norm(X - km.cluster_centers_[zymes], axis=1)
    atsiskyrele = np.zeros(len(X), dtype=bool)
    for j in range(K):
        a = atstumas[zymes == j]
        q1, q3 = np.percentile(a, [25, 75])
        atsiskyrele[zymes == j] = a > q3 + 3 * (q3 - q1)

    profiliai = pozymiai.groupby(zymes).median()
    profiliai.insert(0, "tasku_sk", np.bincount(zymes))
    profiliai.insert(1, "atsiskyreliai", pd.Series(atsiskyrele).groupby(zymes).sum())
    profiliai.to_csv("results/kmeans/A3_profiliai.csv")
    print(profiliai.round(3).T)
    print("Atsiskyrėlių:", atsiskyrele.sum())

    return zymes


def EksperimentasB1(X):
    failas = "results/kmeans/erdves.npz"
    if os.path.exists(failas):
        return dict(np.load(failas))
    erdves = {}
    for erdve in ERDVES:
        print("Skaičiuojama", erdve)
        erdves[erdve] = sumazinti(X, erdve, 0)
    np.savez(failas, **erdves)
    return erdves


def EksperimentasB2(erdves, atskaita):
    rezultatai = []
    zymes_k3 = {}
    sutampa = pd.DataFrame({"atskaitos_dydis": np.bincount(atskaita)})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    for erdve in ERDVES:
        Y = erdves[erdve]
        visos_zymes = {}
        inercijos = []
        siluetai = []
        for k in range(2, 11):
            km = KMeans(n_clusters=k, n_init=N_INIT, random_state=0).fit(Y)
            visos_zymes[k] = km.labels_
            inercijos.append(km.inertia_)
            siluetai.append(silhouette_score(Y, km.labels_))
        k_naujas = np.argmax(siluetai) + 2

        ax1.plot(range(2, 11), np.array(inercijos) / inercijos[0], marker="o", label=erdve)
        ax2.plot(range(2, 11), siluetai, marker="o", label=erdve)

        ks = [K]
        if k_naujas != K:
            ks.append(k_naujas)
        for k in ks:
            zymes = visos_zymes[k]
            if k == K:
                zymes = suderinti(atskaita, zymes)
                zymes_k3[erdve] = zymes
                sutampa[erdve] = [np.sum((zymes == j) & (atskaita == j)) for j in range(K)]
            parametrai = f"k={k}, euklidinis, k-means++, n_init={N_INIT}, random_state=0"
            if erdve.startswith("UMAP"):
                parametrai = "n_neighbors=15, min_dist=0; " + parametrai
            eilute = {"erdve": erdve, "algoritmas": "k-means", "parametrai": parametrai, "k": k,
                      "silhouette": silhouette_score(Y, zymes),
                      "CH": calinski_harabasz_score(Y, zymes),
                      "DB": davies_bouldin_score(Y, zymes),
                      "ARI": adjusted_rand_score(atskaita, zymes),
                      "NMI": normalized_mutual_info_score(atskaita, zymes),
                      "Jaccard": jaccard(atskaita, zymes)}
            if k == K:
                eilute["sutampa_tasku"] = np.sum(zymes == atskaita)
            rezultatai.append(eilute)
            print(erdve, "k =", k, "siluetas", round(eilute["silhouette"], 3), "ARI", round(eilute["ARI"], 3),
                  "NMI", round(eilute["NMI"], 3), "Jaccard", round(eilute["Jaccard"], 3))

    ax1.set_title("Elbow (inercija / inercija su k=2)")
    ax2.set_title("Vidutinis siluetas savo erdvėje")
    for ax in [ax1, ax2]:
        ax.axvline(K, color="grey", linestyle="--")
        ax.set_xlabel("k")
        ax.legend()
    fig.tight_layout()
    fig.savefig("results/kmeans/figs/B2_k_kreives.png", dpi=150)
    plt.close(fig)

    sutampa.loc["iš viso"] = sutampa.sum()
    sutampa.to_csv("results/kmeans/B2_sutampantys_taskai.csv")
    print(sutampa)

    # PCA 4D ir Originali piesiami PCA 2D koordinatese, UMAP 5D - UMAP 2D
    fig, asys = plt.subplots(2, 3, figsize=(16, 9))
    asys = asys.flatten()
    for i in range(len(ERDVES)):
        erdve = ERDVES[i]
        piesti = "UMAP 2D" if erdve.startswith("UMAP") else "PCA 2D"
        Y2 = erdves[piesti]
        asys[i].scatter(Y2[:, 0], Y2[:, 1], s=4, c=zymes_k3[erdve], cmap="tab10", vmin=0, vmax=9)
        asys[i].set_title(f"{erdve} (piešta {piesti})")
        asys[i].set_xticks([])
        asys[i].set_yticks([])
    asys[-1].axis("off")
    fig.suptitle(f"k-means (k={K}) skirtingose erdvėse; spalvos suderintos su originalios erdvės klasteriais")
    fig.tight_layout()
    fig.savefig("results/kmeans/figs/B2_klasteriai.png", dpi=150)
    plt.close(fig)

    return rezultatai


def EksperimentasC1(pozymiai):
    # 20 imciu po 80%, kiekvienai viskas is naujo
    poros = []
    vidiniai = []
    for erdve in ERDVES:
        print("Stabilumas:", erdve)
        imciu_zymes = []
        for seed in range(20):
            imtis = pozymiai.sample(frac=0.8, random_state=seed)
            Y = sumazinti(StandardScaler().fit_transform(imtis), erdve, seed)
            zymes = KMeans(n_clusters=K, n_init=N_INIT, random_state=seed).fit_predict(Y)
            imciu_zymes.append(pd.Series(zymes, index=imtis.index))
            vidiniai.append({"erdve": erdve, "seed": seed, "silhouette": silhouette_score(Y, zymes),
                             "CH": calinski_harabasz_score(Y, zymes), "DB": davies_bouldin_score(Y, zymes)})

        for i in range(20):
            for j in range(i + 1, 20):
                bendri = imciu_zymes[i].index.intersection(imciu_zymes[j].index)
                a = imciu_zymes[i][bendri]
                b = imciu_zymes[j][bendri]
                poros.append({"erdve": erdve, "i": i, "j": j, "ARI": adjusted_rand_score(a, b),
                              "NMI": normalized_mutual_info_score(a, b), "Jaccard": jaccard(a, b)})

    poros = pd.DataFrame(poros)
    vidiniai = pd.DataFrame(vidiniai)
    suvestine = pd.concat([poros.groupby("erdve")[["ARI", "NMI", "Jaccard"]].agg(["mean", "std", "min"]),
                           vidiniai.groupby("erdve")[["silhouette", "CH", "DB"]].agg(["mean", "std"])], axis=1)
    suvestine = suvestine.loc[ERDVES]
    suvestine.to_csv("results/kmeans/C1_suvestine.csv")
    print(suvestine.round(3).T)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))
    ax1.boxplot([poros[poros["erdve"] == e]["ARI"] for e in ERDVES], tick_labels=ERDVES)
    ax1.set_ylabel("ARI tarp imčių porų")
    ax1.set_title("Stabilumas: ARI per visas 190 imčių poras")
    for e in ERDVES:
        p = poros[poros["erdve"] == e]
        vid = []
        for n in [5, 10, 15, 20]:
            vid.append(p[(p["i"] < n) & (p["j"] < n)]["ARI"].mean())
        ax2.plot([5, 10, 15, 20], vid, marker="o", label=e)
    ax2.set_xlabel("Imčių skaičius N")
    ax2.set_ylabel("ARI vidurkis")
    ax2.set_title("Ar imčių pakanka? (vidurkis turi nusistovėti)")
    ax2.legend()
    fig.tight_layout()
    fig.savefig("results/kmeans/figs/C1_stabilumas.png", dpi=150)
    plt.close(fig)

    return suvestine


EksperimentasA1(X)
kosinusinis = EksperimentasA2(X)
atskaita = EksperimentasA3(X)
erdves = EksperimentasB1(X)
rezultatai = EksperimentasB2(erdves, atskaita)
stabilumas = EksperimentasC1(pozymiai)

rezultatai.insert(1, kosinusinis)
lentele = pd.DataFrame(rezultatai)
stab = []
for i in range(len(lentele)):
    e = lentele["erdve"][i]
    if lentele["k"][i] == K and "kosinusinis" not in lentele["parametrai"][i]:
        stab.append(f"{stabilumas.loc[e, ('ARI', 'mean')]:.2f} ± {stabilumas.loc[e, ('ARI', 'std')]:.2f}")
    else:
        stab.append("-")
lentele["stabilumas_ARI"] = stab
lentele.to_csv("results/kmeans/eksperimentu_lentele.csv", index=False)
print(lentele.round(3).to_string(index=False))
