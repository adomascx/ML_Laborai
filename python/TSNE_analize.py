import os
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.spatial import procrustes
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.manifold import TSNE, trustworthiness
from sklearn.neighbors import NearestNeighbors


SEKLOS = [627774, 123456, 654321, 8888, 149]
PERPLEXITY = [5, 10, 15, 20, 30]
NUMATYTAS_PERPLEXITY = 30
DIMENSIJOS = [2, 3, 4, 5, 10]
SPALVOS = {"BARBUNYA": "#1f77b4", "BOMBAY": "#d62728", "CALI": "#2ca02c"}
TIRIAMOS_DIMENSIJOS = [2, 4]
KAIMYNAI = [5, 15, 50]

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "python" / "results" / "tsne"
DATA_FILE = ROOT_DIR / "python" / "results" / "A21_cleaned.csv"


def projekcija(X, seed, dimensija, perplexity):
    method = "barnes_hut" if dimensija <= 3 else "exact"
    modelis = TSNE(
        n_components=dimensija,
        perplexity=perplexity,
        init="random",
        learning_rate="auto",
        max_iter=1000,
        method=method,
        n_jobs=1,
        random_state=seed,
    )
    return modelis.fit_transform(X)


def kaimynai_lentele(Y, k):
    return NearestNeighbors(n_neighbors=k + 1).fit(Y).kneighbors(
        Y, return_distance=False
    )[:, 1:]


def neighborhood_hit(Y, pavadinimai, k):
    return (pavadinimai[kaimynai_lentele(Y, k)] == pavadinimai[:, None]).mean()


def kaimynu_sutapimas(Y1, Y2, k):
    n1, n2 = kaimynai_lentele(Y1, k), kaimynai_lentele(Y2, k)
    return sum(len(set(a) & set(b)) for a, b in zip(n1, n2)) / (len(n1) * k)


def atstumu_koreliacija(Y1, Y2):
    return spearmanr(pdist(Y1), pdist(Y2)).statistic


def normuotas_stress(X, Y):
    dX, dY = pdist(X), pdist(Y)
    scale = (dX @ dY) / (dY @ dY)
    return ((dX - scale * dY) ** 2).sum() / (dX ** 2).sum()


def ivertinti(X, Y, pavadinimai):
    eilute = {"spearman": atstumu_koreliacija(X, Y), "stress": normuotas_stress(X, Y)}
    for k in KAIMYNAI:
        eilute[f"T{k}"] = trustworthiness(X, Y, n_neighbors=k)
        eilute[f"C{k}"] = trustworthiness(Y, X, n_neighbors=k)
        eilute[f"KNN{k}"] = kaimynu_sutapimas(X, Y, k)
        eilute[f"NH{k}"] = neighborhood_hit(Y, pavadinimai, k)
    return eilute


def paveiksliukogeneravimas(rinkinys, pavadinimai, titulas, failopavadinimas):
    plt.figure(figsize=(8, 6))
    for klase, spalva in SPALVOS.items():
        eilutes = pavadinimai == klase
        plt.scatter(rinkinys[eilutes, 0], rinkinys[eilutes, 1], s=5, c=spalva, label=klase)
    plt.gca().set_aspect("equal", adjustable="datalim")
    plt.legend()
    plt.title(titulas)
    plt.savefig(RESULTS_DIR / "figs" / f"{failopavadinimas}.png", dpi=150)
    plt.close()


def suvestine(lentele, grupes, ignoruoti):
    return lentele.drop(columns=ignoruoti).groupby(grupes).agg(["mean", "std"])


def eksperimentasA1(X, pavadinimai):
    print("\nPradedamas eksperimentas A1 - perplexity ir sėklų įtaka")
    rezultatai = []
    for perplexity in PERPLEXITY:
        for seed in SEKLOS:
            Y = projekcija(X, seed, 2, perplexity)
            rezultatai.append({
                "perplexity": perplexity,
                "seed": seed,
                **ivertinti(X, Y, pavadinimai),
            })
            if seed == SEKLOS[0]:
                paveiksliukogeneravimas(
                    Y, pavadinimai, f"t-SNE 2D, perplexity: {perplexity}",
                    f"A1_P{perplexity}",
                )
            print(perplexity, seed)

    lentele = pd.DataFrame(rezultatai)
    lentele["TC15"] = (lentele["T15"] + lentele["C15"]) / 2
    lentele.to_csv(RESULTS_DIR / "tsne_A1_metrikos.csv", index=False)
    suvest = suvestine(lentele, ["perplexity"], ["seed"])
    suvest.round(4).to_csv(RESULTS_DIR / "tsne_A1_suvestine.csv")
    pasirinktas = int(suvest[("TC15", "mean")].idxmax())
    print(suvest[["TC15"]].round(4))
    print(f"Pagal vidutinį TC15 pasirinktas perplexity={pasirinktas}.")
    return pasirinktas


def eksperimentasA2(X, pavadinimai, perplexity):
    print("\nPradedamas eksperimentas A2 - dimensijos įtaka")
    rezultatai = []
    for dimensija in DIMENSIJOS:
        for seed in SEKLOS:
            Y = projekcija(X, seed, dimensija, perplexity)
            eilute = {
                "n_components": dimensija,
                "perplexity": perplexity,
                "seed": seed,
            }
            for k in KAIMYNAI:
                eilute[f"T{k}"] = trustworthiness(X, Y, n_neighbors=k)
                eilute[f"C{k}"] = trustworthiness(Y, X, n_neighbors=k)
            rezultatai.append(eilute)
            if dimensija == 2 and seed == SEKLOS[0]:
                paveiksliukogeneravimas(
                    Y, pavadinimai, f"t-SNE 2D, perplexity: {perplexity}",
                    "A2_2d",
                )
            print(dimensija, seed)

    lentele = pd.DataFrame(rezultatai)
    lentele["TC15"] = (lentele["T15"] + lentele["C15"]) / 2
    lentele.to_csv(RESULTS_DIR / "tsne_A2_dimensijos.csv", index=False)
    suvest = suvestine(lentele, ["n_components"], ["seed", "perplexity"])
    suvest.round(4).to_csv(RESULTS_DIR / "tsne_A2_dimensiju_suvestine.csv")
    print(suvest[["TC15"]].round(4))


def eksperimentasA3(X, pavadinimai, pasirinktas_perplexity):
    print("\nPradedamas eksperimentas A3 - parametrų palyginimas ir stabilumas")
    nustatymai = {"numatytasis": NUMATYTAS_PERPLEXITY}
    if pasirinktas_perplexity != NUMATYTAS_PERPLEXITY:
        nustatymai["pasirinktas"] = pasirinktas_perplexity

    rezultatai = []
    stabilumas = []
    for pavadinimas, perplexity in nustatymai.items():
        for dimensija in TIRIAMOS_DIMENSIJOS:
            projekcijos = {}
            for seed in SEKLOS:
                Y = projekcija(X, seed, dimensija, perplexity)
                projekcijos[seed] = Y
                eilute = {
                    "nustatymas": pavadinimas,
                    "perplexity": perplexity,
                    "n_components": dimensija,
                    "seed": seed,
                    **ivertinti(X, Y, pavadinimai),
                }
                rezultatai.append(eilute)
                print(pavadinimas, dimensija, seed)

            for seed1, seed2 in combinations(SEKLOS, 2):
                eilute = {
                    "nustatymas": pavadinimas,
                    "perplexity": perplexity,
                    "n_components": dimensija,
                    "seed1": seed1,
                    "seed2": seed2,
                    "procrustes": procrustes(
                        projekcijos[seed1], projekcijos[seed2]
                    )[2],
                }
                for k in KAIMYNAI:
                    eilute[f"sutapimas{k}"] = kaimynu_sutapimas(
                        projekcijos[seed1], projekcijos[seed2], k
                    )
                stabilumas.append(eilute)

    metrikos = pd.DataFrame(rezultatai)
    metrikos.to_csv(RESULTS_DIR / "tsne_A3_metrikos.csv", index=False)
    stab = pd.DataFrame(stabilumas)
    stab.to_csv(RESULTS_DIR / "tsne_A3_stabilumas.csv", index=False)
    suvestine(
        metrikos, ["nustatymas", "n_components"], ["seed"]
    ).round(4).to_csv(RESULTS_DIR / "tsne_A3_metriku_suvestine.csv")
    suvestine(
        stab, ["nustatymas", "n_components"], ["seed1", "seed2"]
    ).round(4).to_csv(RESULTS_DIR / "tsne_A3_stabilumo_suvestine.csv")


def eksperimentasBirC(X_a, X_b, X_c, pavadinimai, pavadinimai_c, liko,
                      pasirinktas_perplexity):
    print("\nPradedamas eksperimentas B ir C - duomenų paruošimo įtaka")
    rezultatai = []
    baze = []
    for dimensija in TIRIAMOS_DIMENSIJOS:
        projekcijos_a = {}
        for seed in SEKLOS:
            Y_a = projekcija(X_a, seed, dimensija, pasirinktas_perplexity)
            Y_b = projekcija(X_b, seed, dimensija, pasirinktas_perplexity)
            Y_c = projekcija(X_c, seed, dimensija, pasirinktas_perplexity)
            projekcijos_a[seed] = Y_a
            eilute = {
                "n_components": dimensija,
                "seed": seed,
                "rho_AB": atstumu_koreliacija(Y_a, Y_b),
                "rho_AC": atstumu_koreliacija(Y_a[liko], Y_c),
            }
            for vardas, X, Y, labels in [
                ("A", X_a, Y_a, pavadinimai),
                ("B", X_b, Y_b, pavadinimai),
                ("C", X_c, Y_c, pavadinimai_c),
            ]:
                for k in KAIMYNAI:
                    eilute[f"T{k}_{vardas}"] = trustworthiness(X, Y, n_neighbors=k)
                    eilute[f"C{k}_{vardas}"] = trustworthiness(Y, X, n_neighbors=k)
                    eilute[f"NH{k}_{vardas}"] = neighborhood_hit(Y, labels, k)
            for k in KAIMYNAI:
                eilute[f"sutapimas{k}_AB"] = kaimynu_sutapimas(Y_a, Y_b, k)
                eilute[f"sutapimas{k}_AC"] = kaimynu_sutapimas(Y_a[liko], Y_c, k)
            rezultatai.append(eilute)
            print(dimensija, seed)

            if dimensija == 2 and seed == SEKLOS[0]:
                paveiksliukogeneravimas(Y_b, pavadinimai, "t-SNE B (be koreliuotų požymių)", "B_2d")
                paveiksliukogeneravimas(Y_c, pavadinimai_c, "t-SNE C (be išskirčių)", "C_2d")

        for seed1, seed2 in combinations(SEKLOS, 2):
            Y1, Y2 = projekcijos_a[seed1], projekcijos_a[seed2]
            eilute = {
                "n_components": dimensija,
                "seed1": seed1,
                "seed2": seed2,
                "rho_AA": atstumu_koreliacija(Y1, Y2),
                "rho_AA_bendri": atstumu_koreliacija(Y1[liko], Y2[liko]),
            }
            for k in KAIMYNAI:
                eilute[f"sutapimas{k}_AA"] = kaimynu_sutapimas(Y1, Y2, k)
                eilute[f"sutapimas{k}_AA_bendri"] = kaimynu_sutapimas(
                    Y1[liko], Y2[liko], k
                )
            baze.append(eilute)

    lentele = pd.DataFrame(rezultatai)
    lentele.to_csv(RESULTS_DIR / "tsne_BC.csv", index=False)
    pd.DataFrame(baze).to_csv(RESULTS_DIR / "tsne_BC_atskaita.csv", index=False)
    suvestine(lentele, ["n_components"], ["seed"]).round(4).to_csv(
        RESULTS_DIR / "tsne_BC_suvestine.csv"
    )
    suvestine(pd.DataFrame(baze), ["n_components"], ["seed1", "seed2"]).round(4).to_csv(
        RESULTS_DIR / "tsne_BC_atskaita_suvestine.csv"
    )


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Duomenų failas nerastas: {DATA_FILE}")
    os.makedirs(RESULTS_DIR / "figs", exist_ok=True)

    df = pd.read_csv(DATA_FILE)
    pavadinimai = df["class"].to_numpy()
    pozymiai = df.drop(columns=["class", "change_log"])
    X = ((pozymiai - pozymiai.mean()) / pozymiai.std()).to_numpy()

    pasirinktas_perplexity = eksperimentasA1(X, pavadinimai)
    eksperimentasA2(X, pavadinimai, pasirinktas_perplexity)
    eksperimentasA3(X, pavadinimai, pasirinktas_perplexity)

    q1 = pozymiai.quantile(0.25)
    q3 = pozymiai.quantile(0.75)
    isskirtis = (pozymiai > q3 + 7.5 * (q3 - q1)).any(axis=1)
    liko = (~isskirtis).to_numpy()
    pozymiai_c = pozymiai[liko]
    pavadinimai_c = pavadinimai[liko]
    X_c = ((pozymiai_c - pozymiai_c.mean()) / pozymiai_c.std()).to_numpy()

    koreliacija = pozymiai.corr(method="spearman").abs()
    stulpeliai = list(pozymiai.columns)
    koreliuoti = []
    for i, pirmas in enumerate(stulpeliai):
        if pirmas in koreliuoti:
            continue
        for antras in stulpeliai[i + 1:]:
            if koreliacija.loc[pirmas, antras] > 0.9 and antras not in koreliuoti:
                koreliuoti.append(antras)
    pozymiai_b = pozymiai.drop(columns=koreliuoti)
    X_b = ((pozymiai_b - pozymiai_b.mean()) / pozymiai_b.std()).to_numpy()

    eksperimentasBirC(
        X, X_b, X_c, pavadinimai, pavadinimai_c, liko, pasirinktas_perplexity
    )


if __name__ == "__main__":
    main()
