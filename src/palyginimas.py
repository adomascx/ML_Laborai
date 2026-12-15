# 4 laboratorinis darbas: sprendimų medžio ir kNN klaidų palyginimas
# Prieš paleidžiant reikia įvykdyti decisiontree-analize.py ir knn_analize.py: naudojami jų rezultatų failai.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import ConfusionMatrixDisplay
from bendri import gauti_duomenis

KLASES = ["BARBUNYA", "BOMBAY", "CALI"]
df, X_mokymas, y_mokymas, X_testas, y_testas, cv = gauti_duomenis()

# 1) abiejų modelių prognozės tiems patiems testavimo objektams (kNN faile - tik klaidos, kitur prognozė teisinga)
prognozes = pd.DataFrame({"tikra": y_testas})
prognozes["medis"] = pd.read_csv("results/palyginimas/medis_prognozes.csv", index_col="ID")["prognoze"]
prognozes["knn"] = pd.read_csv("results/knn/klaidos.csv", index_col="ID")["prognoze"]
prognozes["knn"] = prognozes["knn"].fillna(prognozes["tikra"])

# 2) kiek objektų klaidingai klasifikuoja abu metodai, o kiek - tik vienas
medis_klysta = prognozes["medis"] != prognozes["tikra"]
knn_klysta = prognozes["knn"] != prognozes["tikra"]
tik_medis, tik_knn = (medis_klysta & ~knn_klysta).sum(), (~medis_klysta & knn_klysta).sum()
print(f"\nKlaidos: medis {medis_klysta.sum()}, kNN {knn_klysta.sum()}, abu {(medis_klysta & knn_klysta).sum()}, "
      f"tik medis {tik_medis}, tik kNN {tik_knn}")

# tikslusis McNemar testas: ar skirtumas tarp "tik medis" ir "tik kNN" didesnis nei atsitiktinis
print(f"McNemar testas: p = {binomtest(int(tik_medis), int(tik_medis + tik_knn)).pvalue:.3f}")

klaidos = prognozes[medis_klysta | knn_klysta].join(X_testas)
klaidos.to_csv("results/palyginimas/abieju_klaidos.csv")

# 3) eilutės, kurių matmenys geometriškai nesuderinami (kaip 3 laboratoriniame darbe) - ar jos lemia klaidas?
nesuderinama = ((df["Area"] / (np.pi / 4 * df["EquivDiameter"] ** 2) - 1).abs() > 0.05) | (
    (df["MajorAxisLength"] / (df["AspectRation"] * df["MinorAxisLength"]) - 1).abs() > 0.05)
print(f"Nesuderinamų eilučių: {nesuderinama.sum()}, iš jų testavimo imtyje {nesuderinama[X_testas.index].sum()}, "
      f"tarp klaidų {nesuderinama[klaidos.index].sum()}")

# 4) klaidų matricos greta
fig, asys = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, stulpelis, pavadinimas in zip(asys, ["medis", "knn"], ["Sprendimų medis", "kNN"]):
    ConfusionMatrixDisplay.from_predictions(prognozes["tikra"], prognozes[stulpelis], labels=KLASES, ax=ax,
                                            cmap="Blues", colorbar=False)
    ax.set(xlabel="Prognozuota klasė", ylabel="Tikra klasė", title=pavadinimas)
fig.tight_layout()
fig.savefig("results/palyginimas/klaidu_matricos.png", dpi=150)
plt.close(fig)
