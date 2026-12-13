# 4 laboratorinis darbas: sprendimų medžio klasifikatorius (Marijus)
import os
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_validate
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
