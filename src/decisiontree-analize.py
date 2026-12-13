# 4 laboratorinis darbas: sprendimų medžio klasifikatorius (Marijus)
import os
from bendri import gauti_duomenis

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
