# 4 laboratorinis darbas: sprendimų medžio klasifikatorius (Marijus)
import os
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_validate, GridSearchCV
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay,
                             roc_curve, precision_recall_curve, auc)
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


# 4 ŽINGSNIS: galutinis modelis ir jo įvertinimas testavimo imtyje
# Parinkus parametrus, visa grandinė (mediana + medis) iš naujo išmokoma su VISA mokymo imtimi
# (mediana perskaičiuojama iš visų 2779 mokymo objektų), o tada vieną kartą įvertinama testavimo imtyje.
# Testavimo imtis iki šiol nebuvo naudota. Pradinis medis įvertinamas taip pat - tik palyginimui, ne pasirinkimui.
KLASES = ["BARBUNYA", "BOMBAY", "CALI"]
galutinis = clone(pradinis).set_params(
    decisiontreeclassifier__max_depth=None if pasirinktas["max_depth"] == "None" else int(pasirinktas["max_depth"]),
    decisiontreeclassifier__min_samples_leaf=int(pasirinktas["min_samples_leaf"]),
    decisiontreeclassifier__criterion=pasirinktas["criterion"])

modeliai = {"pradinis": clone(pradinis).fit(X_mokymas, y_mokymas),
            "parinktas": galutinis.fit(X_mokymas, y_mokymas)}

bendri_rodikliai = []
for pavadinimas, modelis in modeliai.items():
    prognozes = modelis.predict(X_testas)
    bendri_rodikliai.append({"modelis": pavadinimas,
                             "gylis": modelis[-1].get_depth(), "lapai": modelis[-1].get_n_leaves(),
                             "macro_F1": f1_score(y_testas, prognozes, average="macro"),
                             "balansuotas_tikslumas": balanced_accuracy_score(y_testas, prognozes),
                             "tikslumas": accuracy_score(y_testas, prognozes)})
bendri_rodikliai = pd.DataFrame(bendri_rodikliai)
bendri_rodikliai.to_csv("results/medis/C1_testavimas.csv", index=False)
print("\nTestavimo imtis (695 objektai):")
print(bendri_rodikliai.round(3).to_string(index=False))

# kiekvienos klasės rodikliai galutiniam modeliui
prognozes = galutinis.predict(X_testas)
preciziskumas, jautrumas, f1, kiekis = precision_recall_fscore_support(y_testas, prognozes, labels=KLASES)
klasiu_rodikliai = pd.DataFrame({"klase": KLASES, "preciziskumas": preciziskumas, "jautrumas": jautrumas,
                                 "F1": f1, "objektu_sk": kiekis})
klasiu_rodikliai.to_csv("results/medis/C1_klasiu_rodikliai.csv", index=False)
print("\nParinkto medžio rodikliai pagal klasę:")
print(klasiu_rodikliai.round(3).to_string(index=False))

# klaidų matrica: eilutės - tikra klasė, stulpeliai - prognozuota
matrica = confusion_matrix(y_testas, prognozes, labels=KLASES)
pd.DataFrame(matrica, index=KLASES, columns=KLASES).to_csv("results/medis/C1_klaidu_matrica.csv")
print("\nKlaidų matrica (eilutės - tikra klasė, stulpeliai - prognozė):")
print(pd.DataFrame(matrica, index=KLASES, columns=KLASES).to_string())

fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay(matrica, display_labels=KLASES).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_xlabel("Prognozuota klasė")
ax.set_ylabel("Tikra klasė")
ax.set_title("Medžio klaidų matrica (testavimo imtis)")
fig.tight_layout()
fig.savefig("results/medis/figs/C1_klaidu_matrica.png", dpi=150)
plt.close(fig)


# 5 ŽINGSNIS: ROC ir PR kreivės testavimo imtyje, ROC-AUC ir PR-AUC
# Medis kiekvienam objektui grąžina klasių tikimybes: lapo, į kurį patenka objektas, klasių dalis mokymo imtyje.
# Daugiaklasiu atveju kiekviena klasė vertinama "viena prieš likusias": ta klasė - teigiama, kitos dvi - neigiamos.
# Keičiant slenkstį nuo 1 iki 0 gaunami taškai:
#   ROC: (FPR, TPR) - klaidingų aliarmų dalis prieš jautrumą; AUC 0.5 - atsitiktinis spėjimas, 1 - tobulas
#   PR: (jautrumas, preciziškumas) - jautresnė retai klasei, nes nenaudoja teisingai atmestų neigiamų objektų
# Abu plotai skaičiuojami trapecijų metodu (auc). Medis turi mažai skirtingų tikimybių (tiek, kiek lapų),
# todėl kreivės laiptuotos, o ne glotnios.
kreiviu_rodikliai = []
fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.5))
for pavadinimas, modelis in modeliai.items():
    tikimybes = modelis.predict_proba(X_testas)
    for i, klase in enumerate(modelis.classes_):
        teigiama = (y_testas == klase).to_numpy()  # True - šios klasės objektai
        fpr, tpr, _ = roc_curve(teigiama, tikimybes[:, i])
        preciziskumas, jautrumas, _ = precision_recall_curve(teigiama, tikimybes[:, i])
        kreiviu_rodikliai.append({"modelis": pavadinimas, "klase": klase, "ROC_AUC": auc(fpr, tpr),
                                  "PR_AUC": auc(jautrumas, preciziskumas), "klases_dalis": teigiama.mean()})
        if pavadinimas == "parinktas":  # grafike - tik galutinis modelis
            ax_roc.plot(fpr, tpr, label=f"{klase} (AUC {auc(fpr, tpr):.3f})")
            ax_pr.plot(jautrumas, preciziskumas, label=f"{klase} (AUC {auc(jautrumas, preciziskumas):.3f})")

ax_roc.plot([0, 1], [0, 1], color="grey", linestyle="--", label="atsitiktinis (0.5)")
ax_roc.set_xlabel("FPR (1 - specifiškumas)")
ax_roc.set_ylabel("TPR (jautrumas)")
ax_roc.set_title("ROC kreivės (viena klasė prieš likusias)")
ax_roc.legend(loc="lower right")
ax_pr.set_xlabel("Jautrumas")
ax_pr.set_ylabel("Preciziškumas")
ax_pr.set_title("PR kreivės (viena klasė prieš likusias)")
ax_pr.legend(loc="lower left")
fig.suptitle("Parinktas sprendimų medis, testavimo imtis")
fig.tight_layout()
fig.savefig("results/medis/figs/C2_ROC_PR.png", dpi=150)
plt.close(fig)

kreiviu_rodikliai = pd.DataFrame(kreiviu_rodikliai)
kreiviu_rodikliai.to_csv("results/medis/C2_ROC_PR.csv", index=False)
print("\nROC-AUC ir PR-AUC (trapecijų metodas), testavimo imtis:")
print(kreiviu_rodikliai.round(3).to_string(index=False))


# 6 ŽINGSNIS: klaidų analizė - klaidingai klasifikuoti testavimo objektai
# Kiekvienam klaidingam objektui apskaičiuojama:
#   - tikimybė, kurią medis skyrė prognozuotai ir tikrajai klasei (kiek medis buvo "tikras" klysdamas)
#   - atstumas iki tikrosios ir prognozuotos klasės centro mokymo imtyje (standartizuotais požymiais, kad
#     dideli Area skaičiai neužgožtų kitų). Jei objektas arčiau prognozuotos klasės - jis tikrai panašus į ją,
#     t. y. klasės persidengia ir klaida neišvengiama bet kuriam modeliui
#   - ar objektas turėjo praleistų reikšmių (pildytų mediana)
#   - sprendimo kelias: kokius klausimus medis uždavė ir į kurią pusę objektas nukrypo
medis = galutinis[-1]
X_testas_pildytas = pd.DataFrame(galutinis[0].transform(X_testas), index=X_testas.index, columns=X_testas.columns)
tikimybes = pd.DataFrame(galutinis.predict_proba(X_testas), index=X_testas.index, columns=medis.classes_)

# klasių centrai ir sklaida mokymo imtyje (pildyta ta pačia mediana)
X_mokymas_pildytas = pd.DataFrame(galutinis[0].transform(X_mokymas), index=X_mokymas.index, columns=X_mokymas.columns)
vidurkis, sklaida = X_mokymas_pildytas.mean(), X_mokymas_pildytas.std()
centrai = ((X_mokymas_pildytas - vidurkis) / sklaida).groupby(y_mokymas).mean()
Z_testas = (X_testas_pildytas - vidurkis) / sklaida

klaidos = pd.DataFrame({"tikra": y_testas, "prognoze": prognozes}, index=X_testas.index)
klaidos = klaidos[klaidos["tikra"] != klaidos["prognoze"]].copy()
for objekto_id, eil in klaidos.iterrows():
    klaidos.loc[objekto_id, "p_prognozes"] = tikimybes.loc[objekto_id, eil["prognoze"]]
    klaidos.loc[objekto_id, "p_tikros"] = tikimybes.loc[objekto_id, eil["tikra"]]
    klaidos.loc[objekto_id, "atstumas_iki_tikros"] = ((Z_testas.loc[objekto_id] - centrai.loc[eil["tikra"]]) ** 2).sum() ** 0.5
    klaidos.loc[objekto_id, "atstumas_iki_prognozes"] = ((Z_testas.loc[objekto_id] - centrai.loc[eil["prognoze"]]) ** 2).sum() ** 0.5
    klaidos.loc[objekto_id, "lapo_objektu_sk"] = medis.tree_.n_node_samples[medis.apply(X_testas_pildytas.loc[[objekto_id]].to_numpy())[0]]
klaidos["arciau_prognozes"] = klaidos["atstumas_iki_prognozes"] < klaidos["atstumas_iki_tikros"]
klaidos["praleistos"] = X_testas.loc[klaidos.index].isna().any(axis=1)
klaidos["lapo_objektu_sk"] = klaidos["lapo_objektu_sk"].astype(int)
klaidos = klaidos.join(X_testas.loc[klaidos.index])
klaidos.to_csv("results/medis/C3_klaidos.csv")

print(f"\nKlaidingai klasifikuota: {len(klaidos)} iš {len(X_testas)}")
print(klaidos.groupby(["tikra", "prognoze"]).agg(kiekis=("p_prognozes", "size"),
                                                  vid_p_prognozes=("p_prognozes", "mean"),
                                                  arciau_prognozes=("arciau_prognozes", "mean"),
                                                  su_praleistomis=("praleistos", "sum")).round(2).to_string())

# pavyzdžiai ataskaitai: kiekvienam klaidos tipui po 2 objektus, kuriems medis buvo labiausiai tikras
pavyzdziai = klaidos.sort_values("p_prognozes", ascending=False).groupby(["tikra", "prognoze"]).head(2)
pavyzdziai.to_csv("results/medis/C3_klaidu_pavyzdziai.csv")

def sprendimo_kelias(objekto_id):
    # medžio mazgai, per kuriuos objektas praėjo, ir kiekviename - požymis, slenkstis ir objekto reikšmė
    x = X_testas_pildytas.loc[[objekto_id]].to_numpy()
    eilute = []
    for mazgas in medis.decision_path(x).indices[:-1]:  # paskutinis mazgas - lapas, jame klausimo nėra
        pozymis = X_testas.columns[medis.tree_.feature[mazgas]]
        slenkstis, reiksme = medis.tree_.threshold[mazgas], x[0, medis.tree_.feature[mazgas]]
        zenklas = "<=" if reiksme <= slenkstis else ">"
        eilute.append(f"{pozymis} {reiksme:.4g} {zenklas} {slenkstis:.4g}")
    return " -> ".join(eilute)

print("\nKlaidų pavyzdžiai (ID - eilutės numeris A21.csv faile):")
for objekto_id, eil in pavyzdziai.iterrows():
    print(f"\nID {objekto_id}: tikra {eil['tikra']}, prognozė {eil['prognoze']} "
          f"(p = {eil['p_prognozes']:.2f}, tikrosios klasės p = {eil['p_tikros']:.2f}, lape {eil['lapo_objektu_sk']} obj.)")
    print(f"  atstumas iki {eil['tikra']} centro {eil['atstumas_iki_tikros']:.2f}, iki {eil['prognoze']} "
          f"centro {eil['atstumas_iki_prognozes']:.2f}; praleistos reikšmės: {'taip' if eil['praleistos'] else 'ne'}")
    print(f"  Area {eil['Area']:.0f}, Perimeter {eil['Perimeter']:.1f}, MajorAxisLength {eil['MajorAxisLength']:.1f}, "
          f"MinorAxisLength {eil['MinorAxisLength']:.1f}, AspectRation {eil['AspectRation']:.3f}, "
          f"roundness {eil['roundness']:.3f}, Compactness {eil['Compactness']:.3f}")
    print(f"  kelias: {sprendimo_kelias(objekto_id)}")

# grafikas: mokymo imties BARBUNYA ir CALI dviejų svarbiausių medžio požymių erdvėje, ant viršaus - klaidos
svarbiausi = pd.Series(medis.feature_importances_, index=X_testas.columns).nlargest(2).index.tolist()
# klaidos spalva - tikrosios klasės spalva, žymeklio forma - prognozuota klasė
SPALVOS = {"BARBUNYA": "tab:blue", "BOMBAY": "tab:orange", "CALI": "tab:green"}
ZYMEKLIAI = {"BARBUNYA": "P", "BOMBAY": "*", "CALI": "X"}
fig, ax = plt.subplots(figsize=(7, 5.5))
for klase, spalva in SPALVOS.items():
    taskai = X_mokymas_pildytas[y_mokymas == klase]
    ax.scatter(taskai[svarbiausi[0]], taskai[svarbiausi[1]], s=6, alpha=0.25, color=spalva, label=f"{klase} (mokymas)")
for (tikra, prognoze), grupe in klaidos.groupby(["tikra", "prognoze"]):
    ax.scatter(X_testas_pildytas.loc[grupe.index, svarbiausi[0]], X_testas_pildytas.loc[grupe.index, svarbiausi[1]],
               s=70 if prognoze == "BOMBAY" else 45, marker=ZYMEKLIAI[prognoze], color=SPALVOS[tikra],
               edgecolor="black", linewidth=0.6, label=f"klaida: {tikra} -> {prognoze}")
for objekto_id in pavyzdziai.index:
    ax.annotate(str(objekto_id), (X_testas_pildytas.loc[objekto_id, svarbiausi[0]],
                                  X_testas_pildytas.loc[objekto_id, svarbiausi[1]]), fontsize=8,
                xytext=(4, 4), textcoords="offset points")
ax.set_xlabel(svarbiausi[0])
ax.set_ylabel(svarbiausi[1])
ax.set_title("Klaidingai klasifikuoti testavimo objektai\n(dviejų svarbiausių medžio požymių erdvėje)")
ax.legend(fontsize=8, markerscale=1.5)
fig.tight_layout()
fig.savefig("results/medis/figs/C3_klaidos.png", dpi=150)
plt.close(fig)


# 7 ŽINGSNIS: medžio interpretacija - požymių svarba ir medžio struktūra
# Dvi požymių svarbos rūšys:
#   - priemaišų (Gini) mažinimo svarba: kiek kiekvienas požymis iš viso sumažino mazgų priemaišą mokant medį.
#     Apskaičiuojama iš mokymo imties; koreliuotų požymių atveju medis pasirenka vieną, kiti gauna ~0
#   - permutacinė svarba: testavimo imtyje vieno požymio reikšmės atsitiktinai sumaišomos (ryšys su klase
#     sugriaunamas) ir žiūrima, kiek nukrenta macro-F1. Kartojama 30 kartų, pateikiamas vidurkis ± SN.
#     Matuoja, kiek modelis TIKRAI remiasi požymiu naujuose duomenyse
gini_svarba = pd.Series(medis.feature_importances_, index=X_testas.columns)
permutacija = permutation_importance(galutinis, X_testas, y_testas, scoring="f1_macro",
                                     n_repeats=30, random_state=SEKLA)
svarba = pd.DataFrame({"gini_svarba": gini_svarba,
                       "permutacine_svarba": permutacija.importances_mean,
                       "permutacine_SN": permutacija.importances_std}).sort_values("gini_svarba", ascending=False)
svarba.to_csv("results/medis/C4_pozymiu_svarba.csv", index_label="pozymis")
print("\nPožymių svarba (parinktas medis):")
print(svarba.round(4).to_string())
print(f"Medis naudoja {(gini_svarba > 0).sum()} iš {len(gini_svarba)} požymių")

fig, (ax_g, ax_p) = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
eiliskumas = svarba.index[::-1]  # svarbiausias viršuje
ax_g.barh(eiliskumas, svarba.loc[eiliskumas, "gini_svarba"], color="tab:blue")
ax_g.set_xlabel("Priemaišos sumažėjimas (dalis)")
ax_g.set_title("Gini svarba (mokymo imtis)")
ax_p.barh(eiliskumas, svarba.loc[eiliskumas, "permutacine_svarba"],
          xerr=svarba.loc[eiliskumas, "permutacine_SN"], color="tab:orange")
ax_p.set_xlabel("macro-F1 sumažėjimas")
ax_p.set_title("Permutacinė svarba (testavimo imtis, 30 kart.)")
fig.suptitle("Parinkto sprendimų medžio požymių svarba")
fig.tight_layout()
fig.savefig("results/medis/figs/C4_pozymiu_svarba.png", dpi=150)
plt.close(fig)

# medžio struktūra: visas medis (gylis 6, 31 lapas) į skaidrę netelpa, todėl piešiami 3 viršutiniai lygiai.
# Pilnas medis įrašomas tekstu
fig, ax = plt.subplots(figsize=(11, 6))
plot_tree(medis, max_depth=2, feature_names=list(X_testas.columns), class_names=list(medis.classes_),
          filled=True, impurity=False, proportion=True, rounded=True, fontsize=12, ax=ax)
ax.set_title("Parinkto sprendimų medžio viršutiniai 3 lygiai (value - klasių dalys mazge)")
fig.tight_layout()
fig.savefig("results/medis/figs/C4_medis.png", dpi=150)
plt.close(fig)
with open("results/medis/C4_medis.txt", "w", encoding="utf-8") as f:
    f.write(export_text(medis, feature_names=list(X_testas.columns), show_weights=True))


# 8 ŽINGSNIS: suvestinė grupės palyginimui (užduoties 11 skaidrės lentelė)
# Bendrame aplanke kiekvienas narys įrašo savo metodo eilutes tuo pačiu formatu:
#   metodas | nustatymai | parametrai | CV vid. ± SD (macro-F1, balansuotas tikslumas) | testavimo rodikliai
# Taip pat įrašomos testavimo prognozės pagal ID - pagal jas grupė gali palyginti, kuriuos objektus
# klaidingai klasifikuoja abu metodai, o kuriuos - tik vienas.
os.makedirs("results/palyginimas/", exist_ok=True)
pradinio_cv = pradinio_lentele.set_index("matas")
testo = bendri_rodikliai.set_index("modelis")
suvestine = pd.DataFrame([
    {"metodas": "Sprendimų medis", "nustatymai": "pradiniai",
     "parametrai": "max_depth=None, min_samples_leaf=1, criterion=gini",
     "CV_macro_F1_vid": pradinio_cv.loc["macro_F1", "validavimo_vid"],
     "CV_macro_F1_SD": pradinio_cv.loc["macro_F1", "validavimo_SD"],
     "CV_balansuotas_vid": pradinio_cv.loc["balansuotas_tikslumas", "validavimo_vid"],
     "CV_balansuotas_SD": pradinio_cv.loc["balansuotas_tikslumas", "validavimo_SD"],
     "test_macro_F1": testo.loc["pradinis", "macro_F1"],
     "test_balansuotas": testo.loc["pradinis", "balansuotas_tikslumas"],
     "test_tikslumas": testo.loc["pradinis", "tikslumas"]},
    {"metodas": "Sprendimų medis", "nustatymai": "parinkti CV",
     "parametrai": f"max_depth={pasirinktas['max_depth']}, min_samples_leaf={pasirinktas['min_samples_leaf']}, "
                   f"criterion={pasirinktas['criterion']}",
     "CV_macro_F1_vid": pasirinktas["macro_F1_vid"], "CV_macro_F1_SD": pasirinktas["macro_F1_SD"],
     "CV_balansuotas_vid": pasirinktas["balansuotas_vid"], "CV_balansuotas_SD": pasirinktas["balansuotas_SD"],
     "test_macro_F1": testo.loc["parinktas", "macro_F1"],
     "test_balansuotas": testo.loc["parinktas", "balansuotas_tikslumas"],
     "test_tikslumas": testo.loc["parinktas", "tikslumas"]}])
suvestine.to_csv("results/palyginimas/medis_suvestine.csv", index=False)

# kiekvienos klasės rodikliai ir AUC - atskira lentelė (užduotis prašo klasių rodiklius pateikti atskirai)
klasiu_suvestine = klasiu_rodikliai.merge(
    kreiviu_rodikliai[kreiviu_rodikliai["modelis"] == "parinktas"][["klase", "ROC_AUC", "PR_AUC"]], on="klase")
klasiu_suvestine.insert(0, "metodas", "Sprendimų medis")
klasiu_suvestine.to_csv("results/palyginimas/medis_klases.csv", index=False)

# testavimo prognozės pagal ID (galutinis modelis)
pd.DataFrame({"tikra": y_testas, "prognoze": prognozes}, index=X_testas.index).join(
    tikimybes.add_prefix("p_")).to_csv("results/palyginimas/medis_prognozes.csv", index_label="ID")

print("\nSuvestinė grupės palyginimui:")
for _, eil in suvestine.iterrows():
    print(f"{eil['metodas']} ({eil['nustatymai']}): {eil['parametrai']}\n"
          f"  CV macro-F1 {eil['CV_macro_F1_vid']:.3f} ± {eil['CV_macro_F1_SD']:.3f}, "
          f"balansuotas {eil['CV_balansuotas_vid']:.3f} ± {eil['CV_balansuotas_SD']:.3f} | "
          f"testas: macro-F1 {eil['test_macro_F1']:.3f}, balansuotas {eil['test_balansuotas']:.3f}, "
          f"tikslumas {eil['test_tikslumas']:.3f}")
print(klasiu_suvestine.round(3).to_string(index=False))
