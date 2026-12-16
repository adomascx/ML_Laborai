import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment

os.makedirs("results/dbscan/figs", exist_ok=True)

MIN_SAMPLES = [4, 8, 16]
DAUGIKLIAI = [0.5, 0.75, 1.0, 1.25, 1.5]
ERDVES = ["Originali", "PCA 2D", "PCA 4D", "UMAP 2D", "UMAP 5D"]

df = pd.read_csv("results/A21_cleaned.csv")
klases = df["class"].values
pozymiai = df.drop(columns=["class", "change_log"])

kor = pozymiai.corr(method="spearman").abs()
stulpeliai = list(pozymiai.columns)
salinti = []
for i in range(len(stulpeliai)):
    if stulpeliai[i] in salinti:
        continue
    for j in range(i + 1, len(stulpeliai)):
        if kor.iloc[i, j] > 0.9 and stulpeliai[j] not in salinti: # type: ignore
            salinti.append(stulpeliai[j])
pozymiai = pozymiai.drop(columns=salinti)

X = StandardScaler().fit_transform(pozymiai)

print("Objektų:", len(X))
print("Pašalinti požymiai:", salinti)
print("Likę požymiai:", list(pozymiai.columns))


def kelio_eps(Y, min_samples):
    atstumai, _ = NearestNeighbors(n_neighbors=min_samples).fit(Y).kneighbors(Y)
    atstumai = np.sort(atstumai[:, -1])
    x = np.linspace(0, 1, len(atstumai))
    y = (atstumai - atstumai[0]) / (atstumai[-1] - atstumai[0])
    return atstumai[np.argmax(x - y)]


def jaccard(a, b):
    n = pd.crosstab(a, b).values.astype(np.int64)
    abu = (n * (n - 1) // 2).sum()
    eil = n.sum(axis=1)
    st = n.sum(axis=0)
    viena = (eil * (eil - 1) // 2).sum() + (st * (st - 1) // 2).sum()
    return abu / (viena - abu)


def sumazinti(X, erdve, seed):
    if erdve == "Originali":
        return X
    d = int(erdve[-2])
    if erdve.startswith("PCA"):
        return PCA(n_components=d).fit_transform(X)
    return umap.UMAP(n_neighbors=15, min_dist=0.0, n_components=d, random_state=seed, n_jobs=1).fit_transform(X)


def EksperimentasA1(X):
    eps_reiksmes = {}
    fig, asys = plt.subplots(1, 3, figsize=(15, 4))
    for i in range(3):
        ms = MIN_SAMPLES[i]
        atstumai, _ = NearestNeighbors(n_neighbors=ms).fit(X).kneighbors(X)
        atstumai = np.sort(atstumai[:, -1])
        x = np.linspace(0, 1, len(atstumai))
        y = (atstumai - atstumai[0]) / (atstumai[-1] - atstumai[0])
        kelias = np.argmax(x - y)
        eps = atstumai[kelias]
        eps_reiksmes[ms] = eps
        print(f"min_samples={ms}: eps={eps:.3f}")

        asys[i].plot(atstumai)
        asys[i].axhline(eps, linestyle="--", color="grey")
        asys[i].scatter(kelias, eps, color="red", zorder=3)
        asys[i].set_title(f"min_samples={ms}, eps={eps:.3f}")
        asys[i].set_xlabel("Taškai, surūšiuoti pagal atstumą")
        asys[i].set_ylabel(f"Atstumas iki {ms}-ojo kaimyno")
    fig.suptitle("Kelio metodas: eps parinkimas (originali erdvė)")
    fig.tight_layout()
    fig.savefig("results/dbscan/figs/A1_kelio_metodas.png", dpi=150)
    plt.close(fig)
    return eps_reiksmes


def EksperimentasA2(X, eps_reiksmes):
    for ms in MIN_SAMPLES:
        zymes = DBSCAN(eps=eps_reiksmes[ms], min_samples=ms).fit_predict(X)
        print(f"min_samples={ms}: klasterių {len(set(zymes)) - (-1 in zymes)}, "
              f"triukšmas {np.mean(zymes == -1) * 100:.1f}%")
        print(pd.crosstab(zymes, klases))


def EksperimentasA3(X, eps_reiksmes):
    eilutes = []
    for ms in MIN_SAMPLES:
        for d in DAUGIKLIAI:
            eps = eps_reiksmes[ms] * d
            zymes = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
            k = len(set(zymes)) - (-1 in zymes)
            if k >= 2:
                sil = silhouette_score(X[zymes != -1], zymes[zymes != -1])
            else:
                sil = np.nan
            ari = adjusted_rand_score(klases, zymes) # type: ignore
            eilutes.append({"min_samples": ms, "daugiklis": d, "eps": eps, "klasteriu_sk": k,
                            "triuksmas": np.mean(zymes == -1), "silhouette": sil, "ARI_klases": ari})
            print(f"min_samples={ms}, eps={eps:.3f} (x{d}): klasterių {k}, "
                  f"triukšmas {np.mean(zymes == -1) * 100:.1f}%, siluetas {sil:.3f}, ARI {ari:.3f}")
    lentele = pd.DataFrame(eilutes)
    lentele.to_csv("results/dbscan/A3_jautrumas.csv", index=False)

    stulp = ["klasteriu_sk", "triuksmas", "silhouette", "ARI_klases"]
    pavad = ["Klasterių skaičius", "Triukšmo dalis", "Silhouette (be triukšmo)", "ARI su klasėmis"]
    fig, asys = plt.subplots(2, 2, figsize=(12, 7.5))
    asys = asys.flatten()
    for n in range(4):
        ax = asys[n]
        m = lentele.pivot(index="min_samples", columns="daugiklis", values=stulp[n]).values
        ax.imshow(m, cmap="viridis", aspect="auto")
        ax.set_xticks(range(5), ["x" + str(d) for d in DAUGIKLIAI])
        ax.set_yticks(range(3), MIN_SAMPLES)
        ax.set_xlabel("eps daugiklis (x kelio taškas)")
        ax.set_ylabel("min_samples")
        ax.set_title(pavad[n])
        riba = (np.nanmin(m) + np.nanmax(m)) / 2
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if np.isnan(m[i, j]):
                    tekstas = "-"
                elif n == 0:
                    tekstas = str(int(m[i, j]))
                else:
                    tekstas = f"{m[i, j]:.2f}"
                spalva = "white" if m[i, j] < riba else "black"
                ax.text(j, i, tekstas, ha="center", va="center", color=spalva, fontsize=16)
    fig.suptitle("DBSCAN parametrų jautrumas (originali erdvė)")
    fig.tight_layout()
    fig.savefig("results/dbscan/figs/A3_jautrumas.png", dpi=150)
    plt.close(fig)


def EksperimentasA4(X, eps_reiksmes):
    eps = eps_reiksmes[8]
    zymes = DBSCAN(eps=eps, min_samples=8).fit_predict(X)
    yra = zymes != -1
    eilute = {"erdve": "Originali (atskaita)", "parametrai": f"eps={eps:.3f}, min_samples=8",
              "k": len(set(zymes[yra])), "triuksmas": np.mean(~yra),
              "silhouette": silhouette_score(X[yra], zymes[yra]),
              "CH": calinski_harabasz_score(X[yra], zymes[yra]),
              "DB": davies_bouldin_score(X[yra], zymes[yra])}
    print(eilute)
    print("ARI su klasėmis:", round(adjusted_rand_score(klases, zymes), 3)) # type: ignore
    print("NMI su klasėmis:", round(normalized_mutual_info_score(klases, zymes), 3)) # type: ignore
    return zymes, eilute


def EksperimentasA5(zymes):
    # iskraipytos eilutes - nesutampa Area ir MajorAxisLength formules (5% paklaida)
    blogas_area = abs(df["Area"] / (np.pi / 4 * df["EquivDiameter"] ** 2) - 1) > 0.05
    blogas_major = abs(df["MajorAxisLength"] / (df["AspectRation"] * df["MinorAxisLength"]) - 1) > 0.05
    iskraipyta = (blogas_area | blogas_major).values
    print("Iškraipytų eilučių:", iskraipyta.sum(), "Area", blogas_area.sum(), "Major", blogas_major.sum()) # type: ignore
    print(pd.crosstab(zymes, iskraipyta))

    profiliai = pozymiai.groupby(zymes).median()
    profiliai.insert(0, "tasku_sk", np.unique(zymes, return_counts=True)[1])
    profiliai.to_csv("results/dbscan/A5_profiliai.csv")
    print(profiliai.round(3).T)
    return iskraipyta


def EksperimentasB1(X):
    failas = "results/dbscan/erdves.npz"
    if os.path.exists(failas):
        return dict(np.load(failas))
    erdves = {}
    for erdve in ERDVES:
        print("Skaičiuojama", erdve)
        erdves[erdve] = sumazinti(X, erdve, 0)
    np.savez(failas, **erdves)
    return erdves


def EksperimentasB2(erdves, atskaita):
    # parametrai kiekvienoje erdveje is naujo: triuksmas <= 10%, bent 2 klasteriai, didziausias siluetas
    rezultatai = []
    visos_zymes = {}
    for erdve in ERDVES:
        Y = erdves[erdve]
        geriausias = None
        for ms in MIN_SAMPLES:
            eps_kelio = kelio_eps(Y, ms)
            for d in DAUGIKLIAI:
                zymes = DBSCAN(eps=eps_kelio * d, min_samples=ms).fit_predict(Y)
                yra = zymes != -1
                if np.mean(~yra) > 0.1 or len(set(zymes[yra])) < 2:
                    continue
                sil = silhouette_score(Y[yra], zymes[yra])
                if geriausias is None or sil > geriausias["sil"]:
                    geriausias = {"sil": sil, "ms": ms, "d": d, "eps": eps_kelio * d, "zymes": zymes}

        zymes = geriausias["zymes"] # type: ignore
        visos_zymes[erdve] = zymes
        yra = zymes != -1
        lentele = pd.crosstab(zymes, atskaita).values
        eil, st = linear_sum_assignment(-lentele)
        eilute = {"erdve": erdve, "parametrai": f"eps={geriausias['eps']:.3f}, min_samples={geriausias['ms']}", # type: ignore
                  "min_samples": geriausias["ms"], "daugiklis": geriausias["d"], # type: ignore
                  "k": len(set(zymes[yra])), "triuksmas": np.mean(~yra),
                  "silhouette": geriausias["sil"], # type: ignore
                  "CH": calinski_harabasz_score(Y[yra], zymes[yra]),
                  "DB": davies_bouldin_score(Y[yra], zymes[yra]),
                  "silhouette_orig": silhouette_score(X[yra], zymes[yra]),
                  "ARI": adjusted_rand_score(atskaita, zymes),
                  "NMI": normalized_mutual_info_score(atskaita, zymes),
                  "Jaccard": jaccard(atskaita, zymes),
                  "sutampa_tasku": lentele[eil, st].sum(),
                  "ARI_klases": adjusted_rand_score(klases, zymes), # type: ignore
                  "NMI_klases": normalized_mutual_info_score(klases, zymes)} # type: ignore
        rezultatai.append(eilute)
        print(erdve, eilute["parametrai"], "k =", eilute["k"], f"triukšmas {eilute['triuksmas'] * 100:.1f}%",
              "siluetas", round(eilute["silhouette"], 3), "orig. erdvėje", round(eilute["silhouette_orig"], 3),
              "ARI", round(eilute["ARI"], 3), "sutampa", eilute["sutampa_tasku"])
        print(pd.crosstab(zymes, klases))

    rezultatai = pd.DataFrame(rezultatai)
    rezultatai.to_csv("results/dbscan/B2_rezultatai.csv", index=False)

    fig, asys = plt.subplots(2, 3, figsize=(15, 9))
    asys = asys.flatten()
    for i in range(len(ERDVES)):
        erdve = ERDVES[i]
        piesti = "UMAP 2D" if erdve.startswith("UMAP") else "PCA 2D"
        Y2 = erdves[piesti]
        z = visos_zymes[erdve]
        asys[i].scatter(Y2[z == -1, 0], Y2[z == -1, 1], s=4, c="lightgrey")
        asys[i].scatter(Y2[z != -1, 0], Y2[z != -1, 1], s=4, c=z[z != -1], cmap="tab10", vmin=0, vmax=9)
        asys[i].set_title(f"{erdve} (piešta {piesti})\nk={len(set(z)) - (-1 in z)}, "
                          f"triukšmas {np.mean(z == -1) * 100:.1f}%")
        asys[i].set_xticks([])
        asys[i].set_yticks([])
    asys[-1].axis("off")
    fig.suptitle("DBSCAN rezultatai skirtingose erdvėse (pilki taškai - triukšmas)")
    fig.tight_layout()
    fig.savefig("results/dbscan/figs/B2_klasteriai.png", dpi=150)
    plt.close(fig)

    return rezultatai, visos_zymes


def EksperimentasC1(pozymiai, rezultatai):
    poros = []
    vidiniai = []
    for n in range(len(ERDVES)):
        erdve = ERDVES[n]
        ms = rezultatai["min_samples"][n]
        d = rezultatai["daugiklis"][n]
        print("Stabilumas:", erdve)
        imciu_zymes = []
        for seed in range(20):
            imtis = pozymiai.sample(frac=0.8, random_state=seed)
            Y = sumazinti(StandardScaler().fit_transform(imtis), erdve, seed)
            eps = kelio_eps(Y, ms) * d
            zymes = DBSCAN(eps=eps, min_samples=ms).fit_predict(Y)
            imciu_zymes.append(pd.Series(zymes, index=imtis.index))

            yra = zymes != -1
            k = len(set(zymes[yra]))
            if k >= 2:
                sil = silhouette_score(Y[yra], zymes[yra]) # type: ignore
                ch = calinski_harabasz_score(Y[yra], zymes[yra]) # type: ignore
                db = davies_bouldin_score(Y[yra], zymes[yra]) # type: ignore
            else:
                sil, ch, db = np.nan, np.nan, np.nan
            vidiniai.append({"erdve": erdve, "seed": seed, "k": k, "triuksmas": np.mean(~yra),
                             "silhouette": sil, "CH": ch, "DB": db})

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
                           vidiniai.groupby("erdve")[["k", "triuksmas", "silhouette", "CH", "DB"]].agg(["mean", "std"])],
                          axis=1)
    suvestine = suvestine.loc[ERDVES]
    suvestine.to_csv("results/dbscan/C1_suvestine.csv")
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
    fig.savefig("results/dbscan/figs/C1_stabilumas.png", dpi=150)
    plt.close(fig)

    return suvestine


def EksperimentasD1(pozymiai, iskraipyta, zymes):
    # UMAP 5D klasteriai
    sudetis = pd.crosstab(zymes, klases)
    sudetis["iskraipytu"] = pd.Series(iskraipyta).groupby(zymes).sum()
    print(sudetis)
    profiliai = pozymiai.groupby(zymes).median()
    profiliai.insert(0, "tasku_sk", np.unique(zymes, return_counts=True)[1])
    print(profiliai.round(3).T)

    # BARBUNYA ir CALI palyginimas klasteriuose, kur pateko dauguma ju
    pagrindiniai = []
    for v in ["BARBUNYA", "CALI"]:
        k = pd.Series(zymes[(klases == v) & (zymes != -1)]).mode()[0]
        if k not in pagrindiniai:
            pagrindiniai.append(k)
    print("Klasteriai:", pagrindiniai)
    viduje = np.isin(zymes, pagrindiniai)
    grupe = pozymiai[viduje]
    iqr = grupe.quantile(0.75) - grupe.quantile(0.25)
    med_b = grupe[klases[viduje] == "BARBUNYA"].median()
    med_c = grupe[klases[viduje] == "CALI"].median()
    skirtumai = pd.DataFrame({"BARBUNYA": med_b, "CALI": med_c, "skirtumas_IQR": abs(med_b - med_c) / iqr})
    print(skirtumai.sort_values("skirtumas_IQR", ascending=False).round(3))


def EksperimentasE1(atskaitos_eilute, rezultatai, stabilumas):
    lentele = pd.concat([pd.DataFrame([atskaitos_eilute]), rezultatai[1:]], ignore_index=True)
    lentele = lentele[["erdve", "parametrai", "k", "triuksmas", "silhouette", "CH", "DB", "ARI", "NMI"]]
    for i in range(1, len(lentele)):
        if lentele["erdve"][i].startswith("UMAP"):
            lentele.loc[i, "parametrai"] = "n_neighbors=15, min_dist=0; " + lentele["parametrai"][i]
    stab = []
    for e in ERDVES:
        stab.append(f"{stabilumas.loc[e, ('ARI', 'mean')]:.3f} ± {stabilumas.loc[e, ('ARI', 'std')]:.3f}")
    lentele["stabilumas_ARI"] = stab
    lentele = lentele.round(3)
    lentele.to_csv("results/dbscan/E1_eksperimentu_lentele.csv", index=False, encoding="utf-8-sig")
    print(lentele.to_string(index=False))


def EksperimentasF1(pozymiai):
    # RobustScaler vs z reiksmes, tos pacios 20 imciu, parametrai kiekvienoje imtyje parenkami is naujo
    eilutes = []
    for mastelis in ["RobustScaler", "Z reikšmės"]:
        for erdve in ["Originali", "PCA 4D", "UMAP 2D", "UMAP 5D"]:
            imciu_zymes = []
            ari, nmi, ks, triuksmai = [], [], [], []
            atskirtos = 0
            for seed in range(20):
                imtis = pozymiai.sample(frac=0.8, random_state=seed)
                if mastelis == "RobustScaler":
                    Xs = RobustScaler().fit_transform(imtis)
                else:
                    Xs = StandardScaler().fit_transform(imtis)
                kl = klases[imtis.index]
                Y = sumazinti(Xs, erdve, seed)

                geriausios = None
                geriausias_sil = -1
                for ms in MIN_SAMPLES:
                    eps_kelio = kelio_eps(Y, ms)
                    for d in DAUGIKLIAI:
                        zymes = DBSCAN(eps=eps_kelio * d, min_samples=ms).fit_predict(Y)
                        yra = zymes != -1
                        if np.mean(~yra) > 0.1 or len(set(zymes[yra])) < 2:
                            continue
                        sil = silhouette_score(Y[yra], zymes[yra]) # type: ignore
                        if sil > geriausias_sil:
                            geriausias_sil = sil
                            geriausios = zymes
                if geriausios is None:
                    continue

                zymes = geriausios
                imciu_zymes.append(pd.Series(zymes, index=imtis.index))
                ari.append(adjusted_rand_score(kl, zymes)) # type: ignore
                nmi.append(normalized_mutual_info_score(kl, zymes)) # type: ignore
                ks.append(len(set(zymes)) - (-1 in zymes))
                triuksmai.append(np.mean(zymes == -1))
                kb = pd.Series(zymes[(kl == "BARBUNYA") & (zymes != -1)]).mode()[0]
                kc = pd.Series(zymes[(kl == "CALI") & (zymes != -1)]).mode()[0]
                if kb != kc:
                    atskirtos += 1

            stab = []
            for i in range(len(imciu_zymes)):
                for j in range(i + 1, len(imciu_zymes)):
                    bendri = imciu_zymes[i].index.intersection(imciu_zymes[j].index)
                    stab.append(adjusted_rand_score(imciu_zymes[i][bendri], imciu_zymes[j][bendri]))

            eilutes.append({"mastelis": mastelis, "erdve": erdve, "tinkamu": len(ari),
                            "ARI_klases": np.mean(ari), "ARI_klases_sn": np.std(ari, ddof=1),
                            "NMI_klases": np.mean(nmi), "k": np.mean(ks), "triuksmas": np.mean(triuksmai),
                            "atskirtos": atskirtos, "stabilumas": np.mean(stab),
                            "stabilumas_sn": np.std(stab, ddof=1)})
            print(eilutes[-1])

    lentele = pd.DataFrame(eilutes)
    lentele.to_csv("results/dbscan/F1_suvestine.csv", index=False)
    print(lentele.round(3).to_string(index=False))


eps_reiksmes = EksperimentasA1(X)
EksperimentasA2(X, eps_reiksmes)
EksperimentasA3(X, eps_reiksmes)
atskaita, atskaitos_eilute = EksperimentasA4(X, eps_reiksmes)
iskraipyta = EksperimentasA5(atskaita)
erdves = EksperimentasB1(X)
rezultatai, visos_zymes = EksperimentasB2(erdves, atskaita)
stabilumas = EksperimentasC1(pozymiai, rezultatai)
EksperimentasD1(pozymiai, iskraipyta, visos_zymes["UMAP 5D"])
EksperimentasE1(atskaitos_eilute, rezultatai, stabilumas)
EksperimentasF1(pozymiai)
