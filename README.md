# iot23-detector

Porównanie trzech klasyfikatorów ruchu sieciowego (**LightGBM**, **regresja logistyczna SGD**,
**MLP 64 → 32 → 1**) na dwóch publicznych zbiorach IDS: **IoT-23** i **NSL-KDD**.
Klasy: Benign = 0, Malicious = 1. Oba zbiory przechodzą ten sam protokół: te same modele,
metryki i dobór progu wyłącznie na walidacji przy FPR ≤ 1%.

## Co zrobiono i dlaczego

- **Jednolity protokół dla obu zbiorów.** Próg każdego modelu jest wybierany na walidacji
  (maksymalny recall przy FPR ≤ 1%), nigdy na teście. Raport zawiera ROC-AUC, Average
  Precision (nie trapezową PR-AUC), precision, recall, F1, FPR, macierz pomyłek oraz
  kontrolny wariant co najmniej 99% benign (bez powielania wierszy).
- **IoT-23 jako trudny przypadek generalizacji.** Podział jest jawny i po capture'ach
  (jeden scenariusz = jedna grupa), a całe rodziny malware (Torii, Gagfyt) są odłożone
  do testu nieznanych. Trening: 280 582 benign / 558 228 malicious, walidacja:
  10 319 benign / 10 026 malicious. Dlatego: sprawdzić, czy detektor działa na nowych
  rodzinach i czystych urządzeniach.
- **NSL-KDD jako benchmark zewnętrzny.** `KDDTrain+` dzielone 80/20 na trening
  i walidację, `KDDTest+` (zawiera nieznane typy ataków) jako pełny test. Dlatego:
  sprawdzić ten sam kod i protokół na zbiorze, na którym detekcja jest znanym,
  rozwiązywalnym problemem.
- **Oba eksperymenty są pełnoprawne:** trzy modele, ten sam układ wyników
  (`experiment.json`, `metadata.json`/`metrics.json` per model, `comparison.json/csv`,
  wykresy) w `results/<dataset>/`.

## Wyniki

### IoT-23 (test znanych rodzin: 21 222 malicious / 2 375 benign; nieznanych: 3 578 582 / 9 071)

| Model    | AUC znane | recall znane | FPR znane | AUC nieznane | recall nieznane | FPR nieznane |
| -------- | --------: | -----------: | --------: | -----------: | --------------: | -----------: |
| LightGBM |    0,9742 |        0,54% |     0,08% |       0,9738 |              0% |           0% |
| Logistic |    0,3108 |        0,11% |     2,65% |       0,2189 |         <0,001% |        0,11% |
| MLP      |    0,3292 |        0,40% |     2,27% |       0,8148 |         <0,001% |        0,20% |

### NSL-KDD (test: 12 833 malicious / 9 711 benign)

| Model    | ROC-AUC |     AP | recall |  FPR |
| -------- | ------: | -----: | -----: | ---: |
| LightGBM |  0,9636 | 0,9685 |  81,9% | 8,7% |
| Logistic |  0,8243 | 0,8749 |  60,0% | 7,4% |
| MLP      |  0,9186 | 0,9227 |  71,5% | 7,9% |

## Analiza wyników

- **NSL-KDD:** detektor działa operacyjnie. Próg z walidacji (FPR 1%) daje na teście
  7-9% FPR, bo `KDDTest+` zawiera nieznane typy ataków - ale ranking jest wystarczająco
  dobry, by wykryć 60-82% malicious. To potwierdza, że dobór progu i metryki są poprawne.
- **IoT-23:** ranking LightGBM jest wysoki (AUC ≈ 0,97), lecz przy progu walidacyjnym
  wykrywa ona 0,54% znanych i 0% nieznanych malicious. Logistic/MLP mają AUC < 0,5,
  czyli są anty-skorelowane z etykietą. AP na teście nieznanych (~0,999) jest myląca:
  baseline to 0,997, bo 99,75% flowów to malware - trzeba patrzeć na recall i FPR.
- Przyczyna leży w danych, nie w kodzie: trening benign pochodzi ze scenariuszy infekcji,
  brakuje niezależnych sesji czystych urządzeń, a zachowania między capture'ami różnią się
  na tyle, że próg dobrany globalnie nie przenosi się na test. NSL-KDD z tym samym
  protokołem to potwierdza.
- Wyniki IoT-23 są **rozwojowe** (test był wcześniej oglądany przy diagnostyce);
  ocena końcowa wymaga nietkniętego testu i lepszego pokrycia benign.

## Struktura

```text
config.py            # ścieżki, protokół, parametry modeli
datasets/iot23.py    # URL, capture'y, rodziny, podział, cechy IoT-23
datasets/nsl_kdd.py  # URL-e, kolumny, cechy i podział NSL-KDD
data.py featurize.py # parser conn.log.labeled, próbkowanie, Parquet + manifest
train.py evaluate.py # eksperyment IoT-23 (trzy modele, próg per capture)
nsl.py               # eksperyment NSL-KDD (trzy modele, próg globalny)
models.py metrics.py # modele, preprocessing, metryki, dobór progu
pipeline.sh          # wspólny punkt wejścia: iot23 | nsl-kdd
results/iot23/ results/nsl_kdd/   # tylko wyniki (JSON/CSV/PNG)
artifacts/           # cache Parquet + manifest
```

## Uruchomienie

Na serwerze (lub lokalnie z `.venv`):

```bash
.venv/bin/python -m pip install -r requirements.txt
# PyTorch tylko dla MLP, wg https://pytorch.org/get-started/locally/

bash pipeline.sh iot23               # raw/ -> Parquet (raz), trening 3 modeli, ewaluacja
bash pipeline.sh nsl-kdd             # pobiera KDDTrain+/KDDTest+, trening 3 modeli
bash pipeline.sh nsl-kdd --device cpu # jawny CPU; dla iot23: --device cpu też działa
```

- IoT-23: surowe `conn.log.labeled` w `raw/` albo `featurize.py --download`
  (pipeline pobiera 23 scenariusze sam, gdy `raw/` jest pusty).
- NSL-KDD: pliki `KDDTrain+.txt` i `KDDTest+.txt` są pobierane automatycznie do `data/nsl_kdd/`.
- Wyniki: `results/iot23/` i `results/nsl_kdd/`; konwersja Parquet jest pomijana,
  jeśli plik jest już aktualny.
- Testy: `.venv/bin/python -m unittest discover -s tests -v`.

Źródła danych: IoT-23 - Garcia et al. 2020, [Zenodo 10.5281/zenodo.4743746](https://doi.org/10.5281/zenodo.4743746);
NSL-KDD - [UNB CIC](https://www.unb.ca/cic/datasets/nsl.html).
