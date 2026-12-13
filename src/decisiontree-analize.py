# 4 laboratorinis darbas: sprendimų medžio klasifikatorius (Marijus)
import os
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_validate, GridSearchCV
import matplotlib.pyplot as plt
from bendri import gauti_duomenis, SEKLA

os.makedirs("results/medis/figs/", exist_ok=True)

# 1 ŽINGSNIS: bendri duomenys, padalijimas ir klasių disbalansas
df, X_mokymas, y_mokymas, X_testas, y_testas, cv = gauti_duomenis()

print(f"\nObjektų: {len(df)} | mokymui: {len(X_mokymas)} | testavimui: {len(X_testas)}")

# klasių dažniai visoje aibėje, mokymo ir testavimo imtyse (stratifikavimas turi išlaikyti proporcijas)
for pavadinimas, y in [("Visa aibė", df["class"]), ("Mokymas", y_mokymas), ("Testavimas", y_testas)]:
    dalys = y.value_counts(normalize=True).round(3).to_dict()
    print(f"{pavadinimas}: {y.value_counts().to_dict()} -> {dalys}")

# disbalanso laipsnis (užduoties 5 skaidrė): imb = M / m, mažumos dalis = m / M * 100
M, m = df["class"].value_counts().max(), df["class"].value_counts().min()
print(f"\nDisbalansas imb = {M} / {m} = {M / m:.2f}; mažumos klasė sudaro {m / M * 100:.1f} % daugumos klasės")


# 2 ŽINGSNIS: pradinis (numatytųjų parametrų) medis, įvertintas kryžmine validacija
# Sprendimų medis klausia klausimų apie požymius ("Area <= 120000?") ir taip dalija objektus, kol lapuose
# lieka vienos klasės objektai. Numatytieji parametrai: medis auga tol, kol visi lapai "švarūs"
# (max_depth=None, min_samples_leaf=1), skaidymo kriterijus - gini.
# Normavimas medžiui nereikalingas: jis lygina vieno požymio reikšmę su slenksčiu, masteliai nesvarbūs.
# Praleistos reikšmės pildomos mediana. make_pipeline užtikrina, kad mediana kiekvienoje CV iteracijoje
# skaičiuojama TIK tos iteracijos mokymo dalyje (be klasių žymių), o validavimo daliai tik pritaikoma.
MATAI = {"macro_F1": "f1_macro", "balansuotas_tikslumas": "balanced_accuracy", "tikslumas": "accuracy"}

pradinis = make_pipeline(SimpleImputer(strategy="median"), DecisionTreeClassifier(random_state=SEKLA))
cv_rezultatai = cross_validate(pradinis, X_mokymas, y_mokymas, cv=cv, scoring=MATAI,
                               return_train_score=True, return_estimator=True)

eilutes = []
for matas in MATAI:
    mokymo = cv_rezultatai[f"train_{matas}"]
    validavimo = cv_rezultatai[f"test_{matas}"]  # sklearn "test" čia reiškia CV validavimo dalį, ne testavimo imtį
    eilutes.append({"matas": matas, "mokymo_vid": mokymo.mean(), "validavimo_vid": validavimo.mean(),
                    "validavimo_SD": validavimo.std(), "validavimo_min": validavimo.min()})
pradinio_lentele = pd.DataFrame(eilutes)
pradinio_lentele.to_csv("results/medis/B1_pradinis_cv.csv", index=False)
print("\nPradinis medis, 5 dalių CV (mokymo imtyje):")
print(pradinio_lentele.round(3).to_string(index=False))

# medžio dydis: kiek gylio ir lapų užauga be apribojimų (kiekvienoje CV iteracijoje)
gyliai = [int(modelis[-1].get_depth()) for modelis in cv_rezultatai["estimator"]]  # [-1] - paskutinis grandinės žingsnis, medis
lapai = [int(modelis[-1].get_n_leaves()) for modelis in cv_rezultatai["estimator"]]
print(f"Medžio gylis: {gyliai}, lapų skaičius: {lapai}")


# 3 ŽINGSNIS: parametrų parinkimas kryžmine validacija (GridSearchCV)
# Tiriami parametrai, kurie riboja medžio augimą (prieš persimokymą):
#   max_depth - didžiausias klausimų skaičius nuo šaknies iki lapo (None - neribojama)
#   min_samples_leaf - mažiausias objektų skaičius lape (didesnis -> medis nepritaiko taisyklės vos keliems objektams)
#   criterion - kaip matuojamas lapo "nešvarumas": gini arba entropija (informacijos kiekis)
# Kiekvienam deriniui atliekama visa 5 dalių CV su TOMIS PAČIOMIS dalimis (cv), o kiekvienoje iteracijoje
# GridSearchCV sukuria naują neišmokytą grandinės kopiją (mediana + medis).
PAIESKA = {"decisiontreeclassifier__max_depth": [2, 3, 4, 5, 6, 8, 10, 12, None],
           "decisiontreeclassifier__min_samples_leaf": [1, 2, 5, 10, 20, 40],
           "decisiontreeclassifier__criterion": ["gini", "entropy"]}

paieska = GridSearchCV(pradinis, PAIESKA, cv=cv, scoring=MATAI, refit=False, return_train_score=True)
paieska.fit(X_mokymas, y_mokymas)

r = pd.DataFrame(paieska.cv_results_)
paieskos_lentele = pd.DataFrame({
    "max_depth": [("None" if pd.isna(v) else str(int(v))) for v in r["param_decisiontreeclassifier__max_depth"]],  # None -> "None"
    "min_samples_leaf": r["param_decisiontreeclassifier__min_samples_leaf"],
    "criterion": r["param_decisiontreeclassifier__criterion"],
    "macro_F1_vid": r["mean_test_macro_F1"], "macro_F1_SD": r["std_test_macro_F1"],
    "macro_F1_mokymo": r["mean_train_macro_F1"],
    "balansuotas_vid": r["mean_test_balansuotas_tikslumas"], "balansuotas_SD": r["std_test_balansuotas_tikslumas"],
    "tikslumas_vid": r["mean_test_tikslumas"]})
paieskos_lentele = paieskos_lentele.sort_values("macro_F1_vid", ascending=False)
paieskos_lentele.to_csv("results/medis/B2_paieska.csv", index=False)  # visi 108 deriniai - priedui
print(f"\nIštirta derinių: {len(paieskos_lentele)}. Geriausi 10 pagal macro-F1:")
print(paieskos_lentele.head(10).round(3).to_string(index=False))

# Pasirinkimas įvertinant kintamumą - "vienos standartinės paklaidos" taisyklė (Breiman ir kt., CART, 1984):
# riba = geriausio derinio vidurkis - jo standartinė paklaida (SE = SD / sqrt(dalių sk.)).
# Deriniai virš ribos nuo geriausio skiriasi mažiau nei CV paklaida, todėl iš jų imamas paprasčiausias medis
# (mažiausias gylis, tada didžiausias min_samples_leaf) - jis mažiau persimoko ir lengviau interpretuojamas.
geriausias = paieskos_lentele.iloc[0]
riba = geriausias["macro_F1_vid"] - geriausias["macro_F1_SD"] / cv.get_n_splits() ** 0.5
kandidatai = paieskos_lentele[paieskos_lentele["macro_F1_vid"] >= riba].copy()
kandidatai["gylis"] = kandidatai["max_depth"].replace("None", "99").astype(int)  # None = neribotas, rikiuojamas paskutinis
pasirinktas = kandidatai.sort_values(["gylis", "min_samples_leaf", "macro_F1_vid"],
                                     ascending=[True, False, False]).iloc[0]
print(f"\nGeriausias vidurkis: {geriausias['macro_F1_vid']:.4f} ± {geriausias['macro_F1_SD']:.4f}; "
      f"riba (vid. - SE) {riba:.4f}, ją viršija {len(kandidatai)} deriniai")
print(f"Pasirinktas: max_depth={pasirinktas['max_depth']}, min_samples_leaf={pasirinktas['min_samples_leaf']}, "
      f"criterion={pasirinktas['criterion']} -> macro-F1 {pasirinktas['macro_F1_vid']:.3f} ± {pasirinktas['macro_F1_SD']:.3f}")

# persimokymo grafikas: macro-F1 mokymo ir validavimo dalyse pagal gylį (min_samples_leaf=1, gini)
kreive = paieskos_lentele[(paieskos_lentele["min_samples_leaf"] == 1) & (paieskos_lentele["criterion"] == "gini")].copy()
kreive["gylis"] = kreive["max_depth"].replace("None", "99").astype(int)
kreive = kreive.sort_values("gylis")
fig, ax = plt.subplots(figsize=(7, 4))
x = range(len(kreive))
ax.plot(x, kreive["macro_F1_mokymo"], marker="o", label="mokymo dalys")
ax.errorbar(x, kreive["macro_F1_vid"], yerr=kreive["macro_F1_SD"], marker="o", capsize=3, label="validavimo dalys (vid. ± SD)")
ax.set_xticks(list(x), kreive["max_depth"])
ax.set_xlabel("max_depth (None - neribojamas)")
ax.set_ylabel("macro-F1")
ax.set_title("Sprendimų medis: persimokymas didinant gylį (min_samples_leaf=1, gini)")
ax.legend()
fig.tight_layout()
fig.savefig("results/medis/figs/B2_gylis.png", dpi=150)
plt.close(fig)
