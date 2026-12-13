# 4 laboratorinis darbas: k artimiausių kaimynų (kNN) klasifikatorius (Adomas)
# Prieš paleidžiant reikia įvykdyti decisiontree-analize.py: jo rezultatai naudojami bendroje palyginimo lentelėje.
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, auc, balanced_accuracy_score, f1_score,
                             precision_recall_curve, precision_recall_fscore_support, roc_curve)
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from bendri import gauti_duomenis

APLANKAS = "results/knn/"
os.makedirs(APLANKAS + "figs/", exist_ok=True)


def geriausi_deriniai(lentele):
    # "vienos standartinės paklaidos" taisyklė (kaip ir medžiui): paliekami deriniai, kurių macro-F1 vidurkis
    # ne mažesnis už geriausio vidurkį, atėmus jo standartinę paklaidą SD / sqrt(5)
    geriausias = lentele.loc[lentele["macro_F1_vid"].idxmax()]
    return lentele[lentele["macro_F1_vid"] >= geriausias["macro_F1_vid"] - geriausias["macro_F1_SD"] / 5 ** 0.5]


df, X_mokymas, y_mokymas, X_testas, y_testas, cv = gauti_duomenis()


# 1 ŽINGSNIS: parametrų parinkimas 5 dalių kryžmine validacija
# kNN objektui priskiria klasę, už kurią balsuoja k artimiausių mokymo objektų (Euklido atstumas).
#   n_neighbors (k) - kiek kaimynų balsuoja: mažas k jautrus triukšmui, didelis - suvienodina klasių ribas
#   weights - ar visų kaimynų balsai lygūs (uniform), ar artimesnių svaresni (distance)
# Normavimas būtinas: kitaip atstumą nulemtų didžiausių skaičių požymiai (Area, ConvexArea).
# Mediana ir normavimas kiekvienoje CV iteracijoje išmokstami tik iš jos mokymo dalies.
grandine = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier())
paieska = GridSearchCV(grandine, {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51, 71, 101],
                                  "kneighborsclassifier__weights": ["uniform", "distance"]},
                       cv=cv, scoring="f1_macro", refit=False)
paieska.fit(X_mokymas, y_mokymas)

r = paieska.cv_results_
lentele = pd.DataFrame({"k": r["param_kneighborsclassifier__n_neighbors"].astype(int),
                        "weights": r["param_kneighborsclassifier__weights"].astype(str),
                        "macro_F1_vid": r["mean_test_score"], "macro_F1_SD": r["std_test_score"]})
lentele.to_csv(APLANKAS + "paieska.csv", index=False)
print("\nParametrų paieška (CV macro-F1):")
print(lentele.round(4).to_string(index=False))

# iš beveik vienodai gerų derinių imamas paprasčiausias modelis - su didžiausiu k (glotniausios klasių ribos)
parinktas = geriausi_deriniai(lentele).sort_values(["k", "macro_F1_vid"], ascending=False).iloc[0]
pradinis = lentele[(lentele["k"] == 5) & (lentele["weights"] == "uniform")].iloc[0]  # numatytieji sklearn parametrai

fig, ax = plt.subplots(figsize=(7, 4))
for weights, grupe in lentele.groupby("weights"):
    ax.errorbar(grupe["k"], grupe["macro_F1_vid"], yerr=grupe["macro_F1_SD"], marker="o", capsize=3, label=weights)
ax.axvline(parinktas["k"], color="grey", linestyle="--", label=f"parinktas k = {parinktas['k']}")
ax.set_xlabel("k (kaimynų skaičius)")
ax.set_ylabel("CV macro-F1 (vid. ± SD)")
ax.set_title("kNN parametrų paieška")
ax.legend()
fig.tight_layout()
fig.savefig(APLANKAS + "figs/paieska.png", dpi=150)
plt.close(fig)


# 2 ŽINGSNIS: pradinis ir parinktas modeliai išmokomi visa mokymo imtimi ir įvertinami testavimo imtyje
eilutes = []
for pavadinimas, derinys in [("pradinis", pradinis), ("parinktas", parinktas)]:
    grandine.set_params(kneighborsclassifier__n_neighbors=derinys["k"], kneighborsclassifier__weights=derinys["weights"])
    prognozes = grandine.fit(X_mokymas, y_mokymas).predict(X_testas)
    eilutes.append({"modelis": pavadinimas, **derinys,
                    "macro_F1": f1_score(y_testas, prognozes, average="macro"),
                    "balansuotas_tikslumas": balanced_accuracy_score(y_testas, prognozes),
                    "tikslumas": accuracy_score(y_testas, prognozes)})
testavimas = pd.DataFrame(eilutes)
testavimas.to_csv(APLANKAS + "testavimas.csv", index=False)
print("\nPradinis ir parinktas kNN (CV ir testavimo imtis):")
print(testavimas.round(4).to_string(index=False))

# toliau grandine ir prognozes - parinkto modelio (paskutinė ciklo iteracija)
klases = grandine.classes_
tikimybes = grandine.predict_proba(X_testas)  # kaimynų balsų už klasę dalis (pagal weights)


# 3 ŽINGSNIS: kiekvienos klasės rodikliai, ROC ir PR kreivės ("viena prieš likusias"), klaidų matrica
preciziskumas, jautrumas, f1, kiekis = precision_recall_fscore_support(y_testas, prognozes, labels=klases)
rodikliai = pd.DataFrame({"klase": klases, "preciziskumas": preciziskumas, "jautrumas": jautrumas, "F1": f1,
                          "objektu_sk": kiekis})

fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.5))
for i, klase in enumerate(klases):
    fpr, tpr, _ = roc_curve(y_testas == klase, tikimybes[:, i])
    precision, recall, _ = precision_recall_curve(y_testas == klase, tikimybes[:, i])
    rodikliai.loc[i, ["ROC_AUC", "PR_AUC"]] = auc(fpr, tpr), auc(recall, precision)  # trapecijų metodas
    ax_roc.plot(fpr, tpr, label=f"{klase} (AUC {auc(fpr, tpr):.3f})")
    ax_pr.plot(recall, precision, label=f"{klase} (AUC {auc(recall, precision):.3f})")
ax_roc.plot([0, 1], [0, 1], color="grey", linestyle="--", label="atsitiktinis (0.5)")
ax_roc.set(xlabel="FPR (1 - specifiškumas)", ylabel="TPR (jautrumas)", title="ROC kreivės")
ax_pr.set(xlabel="Jautrumas", ylabel="Preciziškumas", title="PR kreivės")
ax_roc.legend()
ax_pr.legend()
fig.suptitle("Parinktas kNN, testavimo imtis (viena klasė prieš likusias)")
fig.tight_layout()
fig.savefig(APLANKAS + "figs/ROC_PR.png", dpi=150)
plt.close(fig)

rodikliai.to_csv(APLANKAS + "klasiu_rodikliai.csv", index=False)
print("\nParinkto kNN rodikliai pagal klasę:")
print(rodikliai.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay.from_predictions(y_testas, prognozes, ax=ax, cmap="Blues", colorbar=False)
ax.set(xlabel="Prognozuota klasė", ylabel="Tikra klasė", title="kNN klaidų matrica (testavimo imtis)")
fig.tight_layout()
fig.savefig(APLANKAS + "figs/klaidu_matrica.png", dpi=150)
plt.close(fig)


# 4 ŽINGSNIS: visi klaidingai klasifikuoti objektai - ID, klasės, kaimynų balsai ir požymiai (tuščias = praleista reikšmė)
klaidos = pd.DataFrame(tikimybes, index=X_testas.index, columns=[f"p_{klase}" for klase in klases])
klaidos.insert(0, "tikra", y_testas)
klaidos.insert(1, "prognoze", prognozes)
klaidos = klaidos.join(X_testas)[klaidos["tikra"] != klaidos["prognoze"]]
klaidos.to_csv(APLANKAS + "klaidos.csv")
print(f"\nKlaidingai klasifikuota: {len(klaidos)} iš {len(X_testas)}. Pirmi 5:")
print(klaidos.head().round(3).T.to_string())


# 5 ŽINGSNIS: bendra grupės palyginimo lentelė
# medžio parinktas derinys randamas ta pačia taisykle kaip decisiontree-analize.py (mažiausias gylis, didžiausias lapas)
medis_cv = geriausi_deriniai(pd.read_csv("results/medis/B2_paieska.csv")).sort_values(
    ["max_depth", "min_samples_leaf", "macro_F1_vid"], ascending=[True, False, False]).iloc[0]
medis_testas = pd.read_csv("results/medis/C1_testavimas.csv").set_index("modelis").loc["parinktas"]
knn_testas = testavimas.set_index("modelis").loc["parinktas"]

palyginimas = pd.DataFrame([
    {"klasifikatorius": klasifikatorius, "parametrai": parametrai,
     "CV_macro_F1": f"{cv_eilute['macro_F1_vid']:.3f} ± {cv_eilute['macro_F1_SD']:.3f}",
     "testavimo_macro_F1": testas["macro_F1"], "testavimo_balansuotas_tikslumas": testas["balansuotas_tikslumas"]}
    for klasifikatorius, parametrai, cv_eilute, testas in [
        ("kNN", f"k={parinktas['k']}, weights={parinktas['weights']}", parinktas, knn_testas),
        ("Sprendimų medis", f"max_depth={medis_cv['max_depth']:.0f}, min_samples_leaf={medis_cv['min_samples_leaf']}, "
                            f"criterion={medis_cv['criterion']}", medis_cv, medis_testas)]])
palyginimas.to_csv("results/palyginimas.csv", index=False)
print("\nMetodų palyginimas:")
print(palyginimas.round(3).to_string(index=False))
