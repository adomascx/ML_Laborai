import os
from datetime import date
from itertools import combinations  # visos imčių poros stabilumo palyginimui
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler, normalize
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, silhouette_samples, calinski_harabasz_score,
                             davies_bouldin_score, adjusted_rand_score, normalized_mutual_info_score)
from scipy.optimize import linear_sum_assignment  # klasterių numerių suderinimui tarp dviejų rezultatų
import umap

os.makedirs("results/kmeans/figs/", exist_ok=True)  # vieta rezultatams ir paveikslėliams
pd.set_option("display.width", 200)  # kad plačios lentelės nebūtų sutrumpintos išvestyje
pd.set_option("display.max_columns", 30)

SEKLA = 0  # fiksuota sėkla (random_state), kad rezultatai būtų atkartojami
K_REIKSMES = list(range(2, 11))  # tiriami klasterių skaičiai
N_INIT = 10  # kiek kartų k-means paleidžiamas su skirtingais pradiniais centrais (paliekamas geriausias)

# 1 ŽINGSNIS: duomenų nuskaitymas ir paruošimas (užduoties 5 skaidrė)

df = pd.read_csv("results/A21_cleaned.csv")  # trūkstamos reikšmės ir dublikatai pašalinti 1 laboratoriniame

# klasė NEnaudojama klasterizavimui - tik empyriniam k ir papildomam palyginimui
klases = df["class"].to_numpy()

# paliekame tik skaitinius požymius (kategorinių koduoti nereikia)
pozymiai = df.drop(columns=["class", "change_log"])

# šaliname stipriai koreliuotus požymius: Spearman |r| > 0.9 (tas pats slenkstis kaip 2 laboratoriniame)
koreliacija = pozymiai.corr(method="spearman").abs()
stulpeliai = list(pozymiai.columns)
koreliuoti = []
for i, pirmas in enumerate(stulpeliai):
    if pirmas in koreliuoti:  # jau pašalintas požymis nieko nebešalina
        continue
    for antras in stulpeliai[i + 1:]:
        if koreliacija.loc[pirmas, antras] > 0.9 and antras not in koreliuoti:
            koreliuoti.append(antras)
pozymiai = pozymiai.drop(columns=koreliuoti)

# išskirtys pagal IQR taisyklę: reikšmė už [Q1 - 1.5*IQR; Q3 + 1.5*IQR]
q1, q3 = pozymiai.quantile(0.25), pozymiai.quantile(0.75)
isskirtys = (pozymiai < q1 - 1.5 * (q3 - q1)) | (pozymiai > q3 + 1.5 * (q3 - q1))

# mastelio suvienodinimas: RobustScaler -> (reikšmė - mediana) / IQR.
# Išskirčių daug (žr. išvestį), o mediana ir IQR į jas beveik nereaguoja (vidurkis ir st. nuokrypis - reaguoja).
# Išskirčių NEšaliname: 2 laboratorinis parodė, kad jų šalinimas struktūros nekeičia, o k-means jas parodys pats.
X = RobustScaler().fit_transform(pozymiai)

# iškraipytos eilutės: nesutampa geometrinės formulės (leidžiama 5 % paklaida)
#   Area turi būti = pi/4 * EquivDiameter^2,  MajorAxisLength turi būti = AspectRation * MinorAxisLength
# Klasterizavimui nenaudojama - tik paaiškinti, kas pateko į mažus klasterius
iskraipyta = ((np.abs(df["Area"] / (np.pi / 4 * df["EquivDiameter"] ** 2) - 1) > 0.05) |
              (np.abs(df["MajorAxisLength"] / (df["AspectRation"] * df["MinorAxisLength"]) - 1) > 0.05)).to_numpy()

# empyrinis k: žinomų pupelių veislių skaičius duomenyse (dalykinės srities žinios)
EMPIRINIS_K = len(set(klases))

print("Objektų skaičius:", X.shape[0])
print("Pašalinti požymiai:", koreliuoti)
print("Likę požymiai:", list(pozymiai.columns))
print("Klasės:", pd.Series(klases).value_counts().to_dict())
print("IQR išskirčių pagal požymį:", isskirtys.sum().to_dict())
print(f"Eilučių su bent viena išskirtimi: {isskirtys.any(axis=1).sum()} ({isskirtys.any(axis=1).mean():.1%})")
print("Iškraipytų eilučių:", iskraipyta.sum())


# --- pagalbinės funkcijos ---

def kelio_taskas(y):
    # mažėjančios kreivės (Elbow) lūžio taškas: abi ašis normuojame į [0;1],
    # tada tiesė tarp kreivės galų yra y = 1 - x; lūžis - taškas, labiausiai nutolęs žemyn nuo jos
    x = np.linspace(0, 1, len(y))
    yn = (y - y.min()) / (y.max() - y.min())
    return int(np.argmax(1 - x - yn))


def poru_jaccard(a, b):
    # porų Jaccard indeksas: J = poros, kurios kartu ABIEJUOSE rezultatuose / poros, kurios kartu BENT VIENAME
    # (sklearn jaccard_score netinka - jis lygina žymių numerius, o klasterių numeriai tarp rezultatų skiriasi)
    n = pd.crosstab(a, b).to_numpy().astype(np.int64)
    kartu_abiejuose = (n * (n - 1) // 2).sum()
    kartu_a = (n.sum(axis=1) * (n.sum(axis=1) - 1) // 2).sum()
    kartu_b = (n.sum(axis=0) * (n.sum(axis=0) - 1) // 2).sum()
    return kartu_abiejuose / (kartu_a + kartu_b - kartu_abiejuose)


def suderinti(atskaita, zymes):
    # perskaičiuoja klasterių numerius taip, kad jie sutaptų su atskaitos numeriais
    # (k-means numeracija atsitiktinė: atskaitos 0 gali būti 2 kitame rezultate).
    # linear_sum_assignment parenka porą taip, kad sutampančių taškų būtų daugiausia.
    lentele = pd.crosstab(zymes, atskaita)
    eilutes, stulpeliai = linear_sum_assignment(-lentele.to_numpy())  # minusas - funkcija ieško minimumo
    zemelapis = {lentele.index[i]: lentele.columns[j] for i, j in zip(eilutes, stulpeliai)}
    naujas = max(atskaita) + 1
    for z in lentele.index:  # nesuporuoti klasteriai (kai k skiriasi) gauna naujus numerius
        if z not in zemelapis:
            zemelapis[z] = naujas
            naujas += 1
    return np.array([zemelapis[z] for z in zymes])


def silueto_diagrama(ax, Y, zymes, pavadinimas):
    # klasikinė silueto diagrama: kiekvieno klasterio taškų silueto reikšmės, surūšiuotos
    s = silhouette_samples(Y, zymes)
    y0 = 0
    for j in sorted(set(zymes)):
        sj = np.sort(s[zymes == j])
        ax.fill_betweenx(np.arange(y0, y0 + len(sj)), 0, sj, color=plt.cm.tab10(j % 10))
        ax.text(-0.08, y0 + len(sj) / 2, str(j))
        y0 += len(sj) + 30
    ax.axvline(s.mean(), color="red", linestyle="--")
    ax.set_title(f"{pavadinimas}, vid. siluetas {s.mean():.3f}")
    ax.set_xlabel("Silueto reikšmė")
    ax.set_yticks([])


def vidiniai_matai(Y, zymes):
    return {"silhouette": silhouette_score(Y, zymes),
            "CH": calinski_harabasz_score(Y, zymes),
            "DB": davies_bouldin_score(Y, zymes)}


# 2 ŽINGSNIS: optimalaus klasterių skaičiaus parinkimas (užduoties 3 punktas, 6 skaidrė)
def EksperimentasA1(X, klases):
    # Eksperimento tikslas - rasti optimalų k keliais būdais ir palyginti jų siūlymus:
    #   Empyrinis - dalykinės žinios: kiek pupelių veislių yra duomenyse
    #   Elbow - inercija (taškų atstumų iki savo centro kvadratų suma) mažėja didinant k;
    #           ten, kur kreivė "lūžta", papildomas klasteris jau mažai ką duoda
    #   Vidutinis siluetas ↑ - kaip gerai taškas tinka savo klasteriui, palyginus su artimiausiu kitu (-1..1)
    #   Papildomai: Calinski-Harabasz ↑ (tarpklasterinė / vidinė sklaida) ir Davies-Bouldin ↓ - jų maksimumas /
    #   minimumas taip pat siūlo k (NbClust straipsnio idėja: kiekvienas indeksas "balsuoja")
    eilutes, visos_zymes = [], {}
    for k in K_REIKSMES:
        km = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEKLA).fit(X)
        visos_zymes[k] = km.labels_
        eilutes.append({"k": k, "inercija": km.inertia_, **vidiniai_matai(X, km.labels_),
                        "ARI_klases": adjusted_rand_score(klases, km.labels_)})
    lentele = pd.DataFrame(eilutes)
    lentele.to_csv("results/kmeans/A1_k_parinkimas.csv", index=False)
    print("\n", lentele.round(3).to_string(index=False))

    siulymai = {"Empyrinis (veislių sk.)": EMPIRINIS_K,
                "Elbow (lūžio taškas)": K_REIKSMES[kelio_taskas(lentele["inercija"].to_numpy())],
                "Vidutinis siluetas (max)": K_REIKSMES[lentele["silhouette"].idxmax()],
                "Calinski-Harabasz (max)": K_REIKSMES[lentele["CH"].idxmax()],
                "Davies-Bouldin (min)": K_REIKSMES[lentele["DB"].idxmin()]}
    pd.Series(siulymai, name="k").to_csv("results/kmeans/A1_siulymai.csv")
    print("\nSiūlomas k:")
    for metodas, k in siulymai.items():
        print(f"  {metodas}: {k}")

    # grafikas: 4 kriterijai pagal k
    fig, asys = plt.subplots(1, 4, figsize=(20, 4))
    for ax, (stulpelis, pavadinimas, siulymas) in zip(asys, [
            ("inercija", "Elbow: inercija ↓", "Elbow (lūžio taškas)"),
            ("silhouette", "Vidutinis siluetas ↑", "Vidutinis siluetas (max)"),
            ("CH", "Calinski-Harabasz ↑", "Calinski-Harabasz (max)"),
            ("DB", "Davies-Bouldin ↓", "Davies-Bouldin (min)")]):
        ax.plot(lentele["k"], lentele[stulpelis], marker="o")
        k = siulymai[siulymas]
        ax.scatter(k, lentele.loc[lentele["k"] == k, stulpelis], color="red", s=80, zorder=3, label=f"siūlo k={k}")
        ax.axvline(EMPIRINIS_K, color="grey", linestyle="--", label=f"empyrinis k={EMPIRINIS_K}")
        ax.set_xlabel("k")
        ax.set_title(pavadinimas)
        ax.legend()
    fig.suptitle("k-means: optimalaus klasterių skaičiaus parinkimas (originali erdvė)")
    fig.tight_layout()
    fig.savefig("results/kmeans/figs/A1_k_parinkimas.png", dpi=150)
    plt.close(fig)

    # silueto diagramos k = 2..5: parodo ne tik vidurkį, bet ir kiekvieno klasterio kokybę bei dydį
    fig, asys = plt.subplots(1, 4, figsize=(20, 5))
    for ax, k in zip(asys, [2, 3, 4, 5]):
        silueto_diagrama(ax, X, visos_zymes[k], f"k={k}")
    fig.suptitle("Silueto diagramos (raudona linija - vidurkis)")
    fig.tight_layout()
    fig.savefig("results/kmeans/figs/A1_silueto_diagramos.png", dpi=150)
    plt.close(fig)

    # kaip klasteriai skyla didinant k: kryžminės lentelės su klasėmis ir iškraipytomis eilutėmis
    dalys = []
    for k in [2, 3, 4, 5, 6]:
        z = visos_zymes[k]
        lent = pd.crosstab(z, klases, rownames=["klasteris"], colnames=["klasė"])
        lent["iškraipytos"] = pd.Series(iskraipyta).groupby(z).sum()
        lent.insert(0, "k", k)
        dalys.append(lent)
    skilimas = pd.concat(dalys)
    skilimas.to_csv("results/kmeans/A1_skilimas.csv")
    print("\nKlasterių sudėtis didinant k:\n", skilimas)

    return lentele, siulymai


# Galutinis k originalioje erdvėje. Pasirinkta pagal A1 (2026-12-09 paleidimas):
#   siluetas siūlo k=3, bet tada CALI ir BARBUNYA lieka viename klasteryje, o atskirai išskiriamos tik iškraipytos
#   eilutės; k=4 = 3 veislės (empyrinis k) + iškraipytų eilučių klasteris, ARI su klasėmis 0.78 vs 0.34.
GALUTINIS_K = 4


# 3 ŽINGSNIS: kaip keičiasi rezultatai keičiant parametrus (6 skaidrė: "panašumo matai ir pan.")
def k_medianos(X, k, seed, n_init=N_INIT, max_iter=100):
    # k-means variantas su Manhatano (L1) atstumu: taškas priskiriamas artimiausiam centrui pagal L1,
    # centras = klasterio MEDIANA (ne vidurkis), nes būtent mediana minimizuoja L1 atstumų sumą.
    # sklearn tokio neturi, todėl paprastas Lloyd algoritmas parašytas čia.
    rng = np.random.default_rng(seed)
    geriausia_suma, geriausios_zymes = np.inf, None
    for _ in range(n_init):
        centrai = X[rng.choice(len(X), k, replace=False)]  # atsitiktiniai pradiniai centrai
        zymes = None
        for _ in range(max_iter):
            atstumai = np.abs(X[:, None, :] - centrai[None, :, :]).sum(axis=2)  # n x k L1 atstumų matrica
            naujos = atstumai.argmin(axis=1)
            if zymes is not None and np.array_equal(naujos, zymes):
                break  # priskyrimai nebesikeičia - konvergavo
            zymes = naujos
            centrai = np.array([np.median(X[zymes == j], axis=0) if np.any(zymes == j) else centrai[j]
                                for j in range(k)])
        suma = atstumai.min(axis=1).sum()
        if suma < geriausia_suma:
            geriausia_suma, geriausios_zymes = suma, zymes
    return geriausios_zymes


ATSTUMO_MATAI = {"euklidinis": "euclidean", "kosinusinis": "cosine", "Manhatano": "manhattan"}


def klasterizuoti(X, k, matas, seed=SEKLA):
    if matas == "euklidinis":  # standartinis k-means
        return KMeans(n_clusters=k, n_init=N_INIT, random_state=seed).fit_predict(X)
    if matas == "kosinusinis":  # sferinis k-means: eilutės normuojamos į ilgį 1 -> svarbi kryptis, ne dydis
        return KMeans(n_clusters=k, n_init=N_INIT, random_state=seed).fit_predict(normalize(X))
    return k_medianos(X, k, seed)  # Manhatano


def EksperimentasA2(X, klases):
    # Eksperimento tikslas - ištirti, kaip rezultatą keičia:
    #   a) atstumo (panašumo) matas: euklidinis, kosinusinis, Manhatano;
    #      siluetas kiekvienam skaičiuojamas SAVO mato prasme ir dar euklidiniu (palyginamumui)
    #   b) pradinių centrų parinkimas: k-means++ (centrai išdėliojami toli vienas nuo kito) vs atsitiktinis,
    #      su vienu paleidimu (n_init=1) per 20 sėklų - k-means randa tik lokalų minimumą, todėl
    #      rezultatas gali priklausyti nuo pradžios

    atskaita = klasterizuoti(X, GALUTINIS_K, "euklidinis")

    # a) atstumo matai: silueto kreivė pagal k ir rezultatas su GALUTINIS_K
    kreives, eilutes, zymes_k = [], [], {}
    for matas, metrika in ATSTUMO_MATAI.items():
        for k in K_REIKSMES:
            z = klasterizuoti(X, k, matas)
            kreives.append({"matas": matas, "k": k, "silhouette_savo": silhouette_score(X, z, metric=metrika)})
            if k == GALUTINIS_K:
                zymes_k[matas] = z
                eilutes.append({"matas": matas, "k": k,
                                "silhouette_savo": silhouette_score(X, z, metric=metrika),
                                "silhouette_euklid": silhouette_score(X, z),
                                "ARI_su_euklid": adjusted_rand_score(atskaita, z),
                                "ARI_klases": adjusted_rand_score(klases, z),
                                "dydziai": sorted(np.bincount(z).tolist(), reverse=True)})
    kreives = pd.DataFrame(kreives)
    matai = pd.DataFrame(eilutes)
    kreives.to_csv("results/kmeans/A2_matai_kreives.csv", index=False)
    matai.to_csv("results/kmeans/A2_matai.csv", index=False)
    print("\nAtstumo matų palyginimas (k =", GALUTINIS_K, "):\n", matai.round(3).to_string(index=False))
    for matas, z in zymes_k.items():
        print(f"\n{matas}:\n", pd.crosstab(z, klases, rownames=["klasteris"], colnames=["klasė"]))

    # b) pradinių centrų jautrumas
    init_eilutes = []
    for init in ["k-means++", "random"]:
        for seed in range(20):
            km = KMeans(n_clusters=GALUTINIS_K, init=init, n_init=1, random_state=seed).fit(X)
            init_eilutes.append({"init": init, "seed": seed, "inercija": km.inertia_,
                                 "ARI_su_atskaita": adjusted_rand_score(atskaita, km.labels_)})
    init_lentele = pd.DataFrame(init_eilutes)
    init_lentele.to_csv("results/kmeans/A2_init.csv", index=False)
    print("\nPradinių centrų jautrumas (n_init=1, 20 sėklų):")
    print(init_lentele.groupby("init")[["inercija", "ARI_su_atskaita"]].agg(["mean", "std", "min", "max"]).round(3))

    # grafikai: silueto kreivės pagal matą + inercijos sklaida pagal init
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    for matas in ATSTUMO_MATAI:
        km = kreives[kreives["matas"] == matas]
        ax1.plot(km["k"], km["silhouette_savo"], marker="o", label=matas)
    ax1.set_xlabel("k")
    ax1.set_ylabel("Vidutinis siluetas (savo atstumo matu)")
    ax1.set_title("Silueto kreivė su skirtingais atstumo matais")
    ax1.legend()
    inits = ["k-means++", "random"]
    ax2.boxplot([init_lentele.loc[init_lentele["init"] == i, "inercija"] for i in inits], tick_labels=inits)
    ax2.set_ylabel("Inercija (mažiau - geriau)")
    ax2.set_title(f"Pradinių centrų įtaka (k={GALUTINIS_K}, n_init=1, 20 sėklų)")
    fig.tight_layout()
    fig.savefig("results/kmeans/figs/A2_parametrai.png", dpi=150)
    plt.close(fig)

    # klasteriai su skirtingais matais PCA 2D projekcijoje (spalvos suderintos su euklidiniu)
    Y2 = PCA(n_components=2).fit_transform(X)
    fig, asys = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (matas, z) in zip(asys, zymes_k.items()):
        zs = suderinti(atskaita, z)
        ax.scatter(Y2[:, 0], Y2[:, 1], s=4, c=zs, cmap="tab10", vmin=0, vmax=9)
        ax.set_title(f"{matas}, ARI su euklidiniu {adjusted_rand_score(atskaita, z):.3f}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"k-means (k={GALUTINIS_K}) su skirtingais atstumo matais (piešta PCA 2D)")
    fig.tight_layout()
    fig.savefig("results/kmeans/figs/A2_matai_klasteriai.png", dpi=150)
    plt.close(fig)

    return matai, init_lentele


# 4 ŽINGSNIS: atskaitos rezultatas ir klasterių interpretacija (užduoties 6 ir 8 punktai, 10 skaidrė)
def EksperimentasA3(X, klases):
    # Eksperimento tikslas - galutinis originalios erdvės rezultatas. Jis yra ATSKAITA, su kuria lyginsime
    # klasterizavimą sumažintose erdvėse. Taip pat:
    #   klasterių profiliai - medianos ORIGINALIAIS vienetais (interpretacijai)
    #   atsiskyrėliai - taškai, labai nutolę nuo savo klasterio centro:
    #     atstumas > Q3 + 3*IQR to klasterio atstumų (griežta Tukey riba)
    km = KMeans(n_clusters=GALUTINIS_K, n_init=N_INIT, random_state=SEKLA).fit(X)
    zymes = km.labels_

    eilute = {"erdve": "Originali", "algoritmas": "k-means",
              "parametrai": f"k={GALUTINIS_K}, euklidinis, k-means++, n_init={N_INIT}, random_state={SEKLA}",
              "k": GALUTINIS_K, **vidiniai_matai(X, zymes), "inercija": km.inertia_,
              "ARI_klases": adjusted_rand_score(klases, zymes),
              "NMI_klases": normalized_mutual_info_score(klases, zymes),
              "data": date.today().isoformat()}
    pd.DataFrame([eilute]).to_csv("results/kmeans/A3_atskaita.csv", index=False)
    print("\nAtskaitos rezultatas (originali erdvė):")
    for raktas, reiksme in eilute.items():
        print(f"  {raktas}: {reiksme:.3f}" if isinstance(reiksme, float) else f"  {raktas}: {reiksme}")

    # atstumas iki savo centro ir atsiskyrėliai
    atstumas = np.linalg.norm(X - km.cluster_centers_[zymes], axis=1)
    atsiskyrele = np.zeros(len(X), dtype=bool)
    for j in range(GALUTINIS_K):
        dj = atstumas[zymes == j]
        q1j, q3j = np.percentile(dj, [25, 75])
        atsiskyrele[zymes == j] = dj > q3j + 3 * (q3j - q1j)

    # profiliai: dydis, siluetas, sudėtis, atsiskyrėliai, iškraipytos eilutės, medianos originaliais vienetais
    s = silhouette_samples(X, zymes)
    profiliai = pozymiai.groupby(zymes).median()
    profiliai.insert(0, "tasku_sk", np.bincount(zymes))
    profiliai.insert(1, "siluetas", pd.Series(s).groupby(zymes).mean())
    profiliai.insert(2, "atsiskyreliai", pd.Series(atsiskyrele).groupby(zymes).sum())
    profiliai.insert(3, "iskraipytos", pd.Series(iskraipyta).groupby(zymes).sum())
    sudetis = pd.crosstab(zymes, klases)
    profiliai = pd.concat([profiliai.iloc[:, :4], sudetis, profiliai.iloc[:, 4:]], axis=1)
    profiliai.index.name = "klasteris"
    profiliai.to_csv("results/kmeans/A3_profiliai.csv")
    print("\nKlasterių profiliai (medianos originaliais vienetais):\n", profiliai.round(3).T)
    print(f"\nAtsiskyrėlių iš viso: {atsiskyrele.sum()}, iš jų iškraipytų eilučių: {(atsiskyrele & iskraipyta).sum()}")

    # centrų grafikas: kiekvieno klasterio centras RobustScaler vienetais (0 = visų duomenų mediana)
    centrai = pd.DataFrame(km.cluster_centers_, columns=pozymiai.columns)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    plotis = 0.8 / GALUTINIS_K
    for j in range(GALUTINIS_K):
        ax.bar(np.arange(len(centrai.columns)) + j * plotis, centrai.iloc[j], width=plotis,
               color=plt.cm.tab10(j), label=f"klasteris {j} ({np.sum(zymes == j)} t.)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(centrai.columns)) + 0.4 - plotis / 2, centrai.columns, rotation=20)
    ax.set_ylabel("Centras (mediana = 0, vienetas = IQR)")
    ax.set_title("k-means klasterių centrai: kuo klasteriai skiriasi")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/kmeans/figs/A3_centrai.png", dpi=150)
    plt.close(fig)

    return zymes, atsiskyrele


# 5 ŽINGSNIS: dimensijos mažinimas (18 skaidrė: savo geriausias metodas + PCA kaip globali atskaita)
#   UMAP - geriausiai grupavo klases 2 laboratoriniame (n_neighbors=15, min_dist=0 - tankūs, klasterizavimui tinkami
#   gumulai); PCA - globalus metodas. Kiekvienas 2D (vizualizacijai) ir 4-5D (2 lab.: 4-5 dimensijų pakanka, T, C ≥ 0.97)
ERDVIU_FAILAS = "results/kmeans/erdves.npz"
UMAP_PARAMETRAI = {"n_neighbors": 15, "min_dist": 0.0}


def sumazinti(Xs, pavadinimas, seed):
    if pavadinimas == "Originali":
        return Xs
    metodas, dimensija = pavadinimas.split()  # "PCA 4D" -> "PCA", "4D"
    d = int(dimensija[:-1])
    if metodas == "PCA":
        return PCA(n_components=d).fit_transform(Xs)
    return umap.UMAP(n_components=d, random_state=seed, n_jobs=1, **UMAP_PARAMETRAI).fit_transform(Xs)


ERDVES = ["Originali", "PCA 2D", "PCA 4D", "UMAP 2D", "UMAP 5D"]


def EksperimentasB1(X):
    # visos erdvės - iš TOS PAČIOS paruoštos matricos X; UMAP lėtas, todėl erdvės išsaugomos faile
    # (pakeitus paruošimą ar parametrus - ištrinkite erdves.npz!)
    if os.path.exists(ERDVIU_FAILAS):
        print("\nErdvės nuskaitomos iš", ERDVIU_FAILAS)
        return dict(np.load(ERDVIU_FAILAS))
    erdves = {}
    for pavadinimas in ERDVES:
        print("Skaičiuojama erdvė:", pavadinimas)
        erdves[pavadinimas] = sumazinti(X, pavadinimas, SEKLA)
    pca = PCA().fit(X)
    print("PCA paaiškinta dispersija (kaupiamoji):", np.cumsum(pca.explained_variance_ratio_).round(3))
    np.savez(ERDVIU_FAILAS, **erdves)
    return erdves


# 6-7 ŽINGSNIAI: k-means kiekvienoje erdvėje ir palyginimas su atskaita
def EksperimentasB2(erdves, X, klases, atskaita):
    # Eksperimento tikslas - suklasterizuoti kiekvieną erdvę ir palyginti su originalios erdvės rezultatu.
    # k kiekvienoje erdvėje parenkamas IŠ NAUJO (5 skaidrė) - silueto maksimumu, kaip A1.
    # Kad atskirtume "pasikeitė k" nuo "pasikeitė grupės", kiekvienai erdvei skaičiuojame dvi eilutes:
    #   k parinktas iš naujo  ir  k = atskaitos k
    # Matai:
    #   vidiniai SAVO erdvėje (UMAP juos dirbtinai padidina - nelyginti su kitomis erdvėmis!)
    #   + siluetas tų pačių žymių ORIGINALIOJE erdvėje (sąžiningas palyginimas)
    #   išoriniai (ARI, NMI, Jaccard) - lyginant su atskaita (k-means originalioje erdvėje)
    #   sutampančių taškų skaičius (10 skaidrė) - po klasterių numerių suderinimo
    rezultatai, kreives, zymes_atskaitos_k, sutampa = [], [], {}, {}
    for pavadinimas in ERDVES:
        Y = erdves[pavadinimas]
        siluetai = {}
        for k in K_REIKSMES:
            km = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEKLA).fit(Y)
            siluetai[k] = silhouette_score(Y, km.labels_)
            kreives.append({"erdve": pavadinimas, "k": k, "inercija": km.inertia_, "silhouette": siluetai[k]})
        k_naujas = max(siluetai, key=siluetai.get)

        for budas, k in [("iš naujo (silueto max)", k_naujas), ("= atskaitos", GALUTINIS_K)]:
            zymes = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEKLA).fit_predict(Y)
            if budas == "= atskaitos":
                zymes = suderinti(atskaita, zymes)  # spalvos ir numeriai kaip atskaitoje
                zymes_atskaitos_k[pavadinimas] = zymes
                # sutampantys taškai kiekviename atskaitos klasteryje
                sutampa[pavadinimas] = pd.Series(atskaita[zymes == atskaita]).value_counts().reindex(
                    range(GALUTINIS_K), fill_value=0)
            parametrai = f"k={k}, euklidinis, k-means++, n_init={N_INIT}, random_state={SEKLA}"
            if pavadinimas.startswith("UMAP"):
                parametrai = "n_neighbors=15, min_dist=0; " + parametrai
            eilute = {"erdve": pavadinimas, "algoritmas": "k-means", "k_budas": budas, "parametrai": parametrai,
                      "k": k, **vidiniai_matai(Y, zymes),
                      "silhouette_orig": silhouette_score(X, zymes),
                      "ARI": adjusted_rand_score(atskaita, zymes),
                      "NMI": normalized_mutual_info_score(atskaita, zymes),
                      "Jaccard": poru_jaccard(atskaita, zymes),
                      "sutampa_tasku": int(np.sum(zymes == atskaita)) if budas == "= atskaitos" else np.nan,
                      "ARI_klases": adjusted_rand_score(klases, zymes),
                      "NMI_klases": normalized_mutual_info_score(klases, zymes),
                      "data": date.today().isoformat()}
            rezultatai.append(eilute)
            print(f"\n{pavadinimas}, k {budas} = {k}: silhouette {eilute['silhouette']:.3f} "
                  f"(orig. erdvėje {eilute['silhouette_orig']:.3f}), ARI su atskaita {eilute['ARI']:.3f}, "
                  f"NMI {eilute['NMI']:.3f}, Jaccard {eilute['Jaccard']:.3f}")
            print(pd.crosstab(zymes, klases, rownames=["klasteris"], colnames=["klasė"]))

    rezultatai = pd.DataFrame(rezultatai)
    rezultatai.to_csv("results/kmeans/B2_rezultatai.csv", index=False)
    kreives = pd.DataFrame(kreives)
    kreives.to_csv("results/kmeans/B2_k_kreives.csv", index=False)

    # 10 skaidrės lentelė: kiek kiekvieno atskaitos klasterio taškų liko tame pačiame klasteryje
    sutampa = pd.DataFrame(sutampa)
    sutampa.insert(0, "atskaitos_dydis", np.bincount(atskaita))
    sutampa.loc["iš viso"] = sutampa.sum()
    sutampa.index.name = "atskaitos klasteris"
    sutampa.to_csv("results/kmeans/B2_sutampantys_taskai.csv")
    print(f"\nSutampantys taškai (k = {GALUTINIS_K}):\n", sutampa)

    # k parinkimo kreivės visose erdvėse
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    for pavadinimas in ERDVES:
        ke = kreives[kreives["erdve"] == pavadinimas]
        inercija = ke["inercija"].to_numpy()
        ax1.plot(ke["k"], inercija / inercija[0], marker="o", label=pavadinimas)  # normuota, kad tilptų viename
        ax2.plot(ke["k"], ke["silhouette"], marker="o", label=pavadinimas)
    ax1.set_title("Elbow (inercija / inercija su k=2)")
    ax2.set_title("Vidutinis siluetas savo erdvėje")
    for ax in (ax1, ax2):
        ax.axvline(GALUTINIS_K, color="grey", linestyle="--")
        ax.set_xlabel("k")
        ax.legend()
    fig.tight_layout()
    fig.savefig("results/kmeans/figs/B2_k_kreives.png", dpi=150)
    plt.close(fig)

    return rezultatai, zymes_atskaitos_k


def klasteriu_grafikai(erdves, zymes_atskaitos_k, klases):
    # 2x3 tinklelis (19 skaidrė): 5 erdvės + tikros klasės palyginimui.
    # Aukštesnės dimensijos erdvės piešiamos savo 2D "sesers" koordinatėse.
    piesimo_erdve = {"Originali": "PCA 2D", "PCA 2D": "PCA 2D", "PCA 4D": "PCA 2D",
                     "UMAP 2D": "UMAP 2D", "UMAP 5D": "UMAP 2D"}
    fig, asys = plt.subplots(2, 3, figsize=(16, 9))
    asys = asys.flatten()
    for ax, (pavadinimas, zymes) in zip(asys, zymes_atskaitos_k.items()):
        Y2 = erdves[piesimo_erdve[pavadinimas]]
        ax.scatter(Y2[:, 0], Y2[:, 1], s=4, c=zymes, cmap="tab10", vmin=0, vmax=9)
        ax.set_title(f"{pavadinimas} (piešta {piesimo_erdve[pavadinimas]})")
        ax.set_xticks([])
        ax.set_yticks([])
    Y2 = erdves["UMAP 2D"]
    for j, klase in enumerate(sorted(set(klases))):
        ax = asys[-1]
        ax.scatter(Y2[klases == klase, 0], Y2[klases == klase, 1], s=4, color=plt.cm.Set1(j), label=klase)
    asys[-1].set_title("Tikros klasės (UMAP 2D)")
    asys[-1].legend(markerscale=4)
    asys[-1].set_xticks([])
    asys[-1].set_yticks([])
    fig.suptitle(f"k-means (k={GALUTINIS_K}) skirtingose erdvėse; spalvos suderintos su originalios erdvės klasteriais")
    fig.tight_layout()
    fig.savefig("results/kmeans/figs/B2_klasteriai.png", dpi=150)
    plt.close(fig)


# 8 ŽINGSNIS: stabilumas (13-15 skaidrės)
IMCIU_SK = 20  # N = 20 imčių, random_state = 0..19


def EksperimentasC1(pozymiai):
    # Kiekvienai imčiai VISKAS daroma iš naujo (15 skaidrė):
    #   80 % eilučių -> RobustScaler pagal imtį -> dimensijos mažinimas -> k-means (k = GALUTINIS_K)
    # (jei dimensiją sumažintume vieną kartą visiems duomenims, stabilumas būtų pervertintas)
    # Požymių rinkinys fiksuotas. Palyginimas: visos N(N-1)/2 = 190 porų, TIK bendriems objektams (14 skaidrė),
    # objektai derinami pagal df indeksą, ne pagal eilės numerį imtyje.
    poros, vidiniai = [], []
    for pavadinimas in ERDVES:
        print(f"\nStabilumas: {pavadinimas}")
        imciu_zymes = []
        for seed in range(IMCIU_SK):
            imtis = pozymiai.sample(frac=0.8, random_state=seed)
            Xs = RobustScaler().fit_transform(imtis)  # mastelis - pagal IMTĮ
            Y = sumazinti(Xs, pavadinimas, seed)
            zymes = KMeans(n_clusters=GALUTINIS_K, n_init=N_INIT, random_state=seed).fit_predict(Y)
            imciu_zymes.append(pd.Series(zymes, index=imtis.index))
            vidiniai.append({"erdve": pavadinimas, "seed": seed, **vidiniai_matai(Y, zymes)})

        for i, j in combinations(range(IMCIU_SK), 2):
            bendri = imciu_zymes[i].index.intersection(imciu_zymes[j].index)
            a, b = imciu_zymes[i].loc[bendri], imciu_zymes[j].loc[bendri]
            poros.append({"erdve": pavadinimas, "i": i, "j": j, "bendru": len(bendri),
                          "ARI": adjusted_rand_score(a, b), "NMI": normalized_mutual_info_score(a, b),
                          "Jaccard": poru_jaccard(a, b)})
        p = pd.DataFrame([x for x in poros if x["erdve"] == pavadinimas])
        print(f"  ARI {p['ARI'].mean():.3f} ± {p['ARI'].std():.3f} (min {p['ARI'].min():.3f}), "
              f"bendrų objektų vidutiniškai {p['bendru'].mean():.0f}")

    poros, vidiniai = pd.DataFrame(poros), pd.DataFrame(vidiniai)
    poros.to_csv("results/kmeans/C1_poros.csv", index=False)
    vidiniai.to_csv("results/kmeans/C1_imtys.csv", index=False)

    suvestine = pd.concat([poros.groupby("erdve")[["ARI", "NMI", "Jaccard"]].agg(["mean", "std", "min"]),
                           vidiniai.groupby("erdve")[["silhouette", "CH", "DB"]].agg(["mean", "std"])],
                          axis=1).loc[ERDVES]
    suvestine.to_csv("results/kmeans/C1_suvestine.csv")
    print("\n", suvestine.round(3).T)

    # vienas paveikslas (19 skaidrė): ARI boxplot + ar imčių pakanka (ARI vidurkis su N = 5, 10, 15, 20)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))
    ax1.boxplot([poros.loc[poros["erdve"] == e, "ARI"] for e in ERDVES], tick_labels=ERDVES)
    ax1.set_ylabel("ARI tarp imčių porų")
    ax1.set_title(f"Stabilumas: ARI per visas {IMCIU_SK * (IMCIU_SK - 1) // 2} imčių poras")
    n_reiksmes = [5, 10, 15, 20]
    for e in ERDVES:
        pe = poros[poros["erdve"] == e]
        ax2.plot(n_reiksmes, [pe[(pe["i"] < n) & (pe["j"] < n)]["ARI"].mean() for n in n_reiksmes],
                 marker="o", label=e)
    ax2.set_xlabel("Imčių skaičius N")
    ax2.set_ylabel("ARI vidurkis")
    ax2.set_title("Ar imčių pakanka? (vidurkis turi nusistovėti)")
    ax2.legend()
    fig.tight_layout()
    fig.savefig("results/kmeans/figs/C1_stabilumas.png", dpi=150)
    plt.close(fig)

    return suvestine


# 16 skaidrės eksperimentų lentelė
def eksperimentu_lentele(rezultatai, stabilumas):
    lentele = rezultatai[["erdve", "algoritmas", "parametrai", "k", "k_budas", "silhouette", "CH", "DB",
                          "ARI", "NMI", "Jaccard", "data"]].copy()
    # stabilumas skaičiuotas su k = atskaitos k, todėl priskiriamas tik toms eilutėms
    stab = {e: f"{stabilumas.loc[e, ('ARI', 'mean')]:.2f} ± {stabilumas.loc[e, ('ARI', 'std')]:.2f}"
            for e in stabilumas.index}
    lentele["stabilumas_ARI"] = [stab[e] if b == "= atskaitos" else "-"
                                 for e, b in zip(lentele["erdve"], lentele["k_budas"])]
    # pasikartojančios eilutės (kai iš naujo parinktas k = atskaitos k) - paliekame vieną
    lentele = lentele.sort_values("k_budas").drop_duplicates(subset=["erdve", "k"], keep="first")
    lentele = lentele.set_index("erdve").loc[ERDVES].reset_index()
    lentele.to_csv("results/kmeans/eksperimentu_lentele.csv", index=False)
    print("\nEksperimentų lentelė:\n", lentele.round(3).to_string(index=False))
    return lentele


k_lentele, siulymai = EksperimentasA1(X, klases)
EksperimentasA2(X, klases)
atskaita, atsiskyreles = EksperimentasA3(X, klases)

erdves = EksperimentasB1(X)
rezultatai, zymes_atskaitos_k = EksperimentasB2(erdves, X, klases, atskaita)
klasteriu_grafikai(erdves, zymes_atskaitos_k, klases)

stabilumas = EksperimentasC1(pozymiai)
eksperimentu_lentele(rezultatai, stabilumas)
