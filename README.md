# 4 Laboratorinis Darbas

Duomenų tyrybos ir mašininio mokymosi 4-as laboratorinis darbas – klasifikavimas, naudojant "UCI Dry Bean" duomenų aibę

**Tikslas:** susipažinti su klasifikavimo procesu, parinkti klasifikatorių parametrus ir įvertinti klasifikavimo kokybę originalioje požymių erdvėje.

## Komandos nariai

- Marijus Kuprys - [*sprendimų medis*](src/decisiontree-analize.py)
- Adomas Lukoševičius - [*kNN*](src/knn_analize.py)

## Turinys

- [4 Laboratorinis Darbas](#4-laboratorinis-darbas)
  - [Komandos nariai](#komandos-nariai)
  - [Turinys](#turinys)
  - [Paleidimas](#paleidimas)
  - [Bendri palyginimo reikalavimai](#bendri-palyginimo-reikalavimai)
  - [Pradiniai duomenys - DRY BEAN A21](#pradiniai-duomenys---dry-bean-a21)
    - [Bendras duomenų aibės aprašas](#bendras-duomenų-aibės-aprašas)
    - [Klasės](#klasės)
    - [Duomenų kokybės problemos](#duomenų-kokybės-problemos)
    - [Požymiai](#požymiai)

## Paleidimas

Reikia Python 3.14+ ir [uv](https://docs.astral.sh/uv/). Komandos vykdomos iš projekto šakninio aplanko:

```bash
uv sync
uv run src/decisiontree-analize.py
uv run src/knn_analize.py
uv run src/palyginimas.py
```

Pradiniai duomenys yra `A21.csv`, rezultatai saugomi `results/` aplanke. Mokymo ir testavimo imčių indeksai – `results/padalijimas/` aplanke.

## Bendri palyginimo reikalavimai

Abu metodai turi būti vertinami vienodai, kitaip jų rezultatų palyginti negalima:

- **Duomenys:** pradedama nuo `A21.csv`, išlaikomos visos klasės ir visi 16 pirminių požymių. Dublikatai įvertinami prieš dalijimą.
- **Dalijimas:** stratifikuotai 80 % mokymui ir 20 % galutiniam testavimui; mokymo imtyje – 5 dalių stratifikuota kryžminė validacija (CV). Abu nariai naudoja tuos pačius imčių indeksus ir CV dalis.
- **Apdorojimas:** praleistų reikšmių pildymas ir normavimas išmokstami tik mokymo dalyje (kiekvienoje CV iteracijoje iš naujo). Klasių žymės pildymui nenaudojamos. Normavimas svarbus kNN, medžiui paprastai nebūtinas.
- **Parametrai:** pradiniai nustatymai lyginami su parinktais per CV (vidurkis ± SD). Testavimo imtis parametrams parinkti nenaudojama.
- **Pagrindinė metrika:** macro-F1 – pasirinkta iš anksto, bendra abiem metodams, nes visos veislės laikomos vienodai svarbiomis.
- **Privalomi matai:** bendras tikslumas, macro-F1, balansuotas tikslumas, kiekvienos klasės preciziškumas, jautrumas, F1 ir objektų skaičius, ROC ir PR kreivės su ROC-AUC ir PR-AUC (trapecijų metodu).
- **Klaidų analizė:** klaidų matricos ir bent 5 klaidingai klasifikuotų objektų pavyzdžiai (ID, požymiai, galimos priežastys).

<!-- > **Dėmesio:** `results/A21_cleaned.csv` (1-o laboratorinio rezultatas) šiam darbui netinka: dalis reikšmių jame pakeista klasių vidurkiais iš visos aibės, todėl į mokymą nutekėtų klasių žymės ir testavimo duomenys. -->

## Pradiniai duomenys - DRY BEAN A21

Duomenys parengti iš dėstytojos duoto UCI Dry Bean aibės poaibio.

### Bendras duomenų aibės aprašas

Duomenys gauti iš realių sausų pupelių vaizdų. Viena eilutė atitinka vieną pupelės grūdą. Vaizdai buvo segmentuoti, o iš pupelės formos ir dydžio apskaičiuota 16 skaitinių morfologinių požymių.

**Originali UCI aibė:** <https://archive.ics.uci.edu/dataset/602/dry+bean+dataset>
**DOI:** <https://doi.org/10.24432/C50S4B>

Originalioje aibėje yra 13 611 objektų, 7 pupelių veislės ir nėra praleistų reikšmių. Mūsų poaibyje `A21.csv` yra 3 509 eilutės ir 3 veislės, o duomenyse yra kokybės problemų, aprašytų žemiau.

### Klasės

| Klasė       |   Objektų |  Dalis | Be dublikatų |
| ----------- | --------: | -----: | -----------: |
| CALI        |     1 646 | 46,9 % |        1 630 |
| BARBUNYA    |     1 335 | 38,0 % |        1 322 |
| BOMBAY      |       528 | 15,0 % |          522 |
| **Iš viso** | **3 509** |        |    **3 474** |

Aibė nesubalansuota: didžiausios ir mažiausios klasės santykis yra apie 3,1, todėl vien bendro tikslumo nepakanka.

### Duomenų kokybės problemos

Nustatyta `A21.csv` faile:

- 35 pasikartojančios eilutės;
- `Perimeter` reikšmės įrašytos kaip tekstas su vienetu (pvz., `1078.866 px`);
- `Eccentricity` turi 35 tekstines reikšmes vietoj skaičių (`error`, `unknown`, `not_measured`, `?`);
- `Extent`, `roundness` ir `ShapeFactor4` turi po 69 praleistas reikšmes;
- `ConvexArea` turi 12 neigiamų reikšmių; dar dalis reikšmių mažesnės už `Area`, nors taip būti negali;
- `Solidity` (12) ir `Compactness` (11) turi reikšmių, didesnių už 1.

### Požymiai

- **`Area`** – Pupelės srities plotas; pikselių skaičius jos ribose. (pikseliai)
- **`Perimeter`** – Pupelės kontūro ilgis. (pikselių atstumo vienetai)
- **`MajorAxisLength`** – Ilgiausios pagrindinės ašies ilgis. (vaizdo ilgio vienetai)
- **`MinorAxisLength`** – Pagrindinei ašiai statmenos mažosios ašies ilgis. (vaizdo ilgio vienetai)
- **`AspectRation`** – Pagrindinės ir mažosios ašies ilgių santykis (UCI apraše – AspectRatio). (be mato)
- **`Eccentricity`** – Elipsės, turinčios tuos pačius momentus kaip pupelės sritis, ekscentricitetas. (0–1)
- **`ConvexArea`** – Mažiausio pupelę apgaubiančio iškilo daugiakampio plotas. (pikseliai)
- **`EquivDiameter`** – Tokio pat ploto apskritimo ekvivalentinis skersmuo. (vaizdo ilgio vienetai)
- **`Extent`** – Pupelės srities ir ją apgaubiančio stačiakampio ploto santykis. (0–1)
- **`Solidity`** – Pupelės ploto ir iškilo apvalkalo ploto santykis. (0–1)
- **`roundness`** – Apvalumo rodiklis 4πA/P². (paprastai 0–1)
- **`Compactness`** – Kompaktiškumo rodiklis, paremtas ekvivalentiniu skersmeniu ir pagrindine ašimi. (santykinis)
- **`ShapeFactor1`** – Formos deskriptorius 1. (be mato)
- **`ShapeFactor2`** – Formos deskriptorius 2. (be mato)
- **`ShapeFactor3`** – Formos deskriptorius 3. (be mato)
- **`ShapeFactor4`** – Formos deskriptorius 4. (be mato)
- **`class`** – pupelių veislė (klasė, kurią prognozuojame).
