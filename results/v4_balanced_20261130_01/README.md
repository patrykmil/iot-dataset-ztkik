# v4 — zrównoważona walidacja i próg per capture

Id eksperymentu: `13449d87c26746038d6af108731b44f7`, status `complete`.
Protokół: `balanced-valid-group-fpr-v4`, rola: **development**. Podział trening/test
bez zmian względem v3 — wyniki są bezpośrednio porównywalne.

## Co zmieniono

- Walidacja: 10 tys. wierszy na capture z wyrównaniem klas i szczegółowych zachowań
  (zamiast 100 tys. z zachowaniem proporcji). Otrzymano 20 345 wierszy; dawne
  skanowanie `48-1` nie dominuje już oceny.
- Próg: wybierany tak, aby FPR ≤ 1% obowiązywało na **każdym** capture walidacyjnym
  z osobna; maksymalizujemy średni recall po capture'ach. Nowy argument
  `groups=` w `metrics.pick_threshold`; stara ścieżka bez grup pozostaje bez zmian.
- Trening: tylko LightGBM. Waga klasy, cechy i hiperparametry bez zmian.

## Uruchomienie na torusie

Kod wysyła się lokalnie `bash push.sh`. Potem na serwerze:

```bash
ssh miler.patryk@torus.uck.pk.edu.pl
cd /home/inf1s-22z/miler.patryk/ztk/projekt/iot23-detector
DETECTOR_THREADS=2 .venv/bin/python -m unittest discover -s tests -v

# Nowy katalog eksperymentu; Parquety można skopiować z v3 zamiast konwertować raw
mkdir -p results/v4_balanced_20261130_01
cp -a results/data_v3_20261107_01/artifacts/manifest.json results/v4_balanced_20261130_01/
cp -a results/data_v3_20261107_01/artifacts/parquet results/v4_balanced_20261130_01/
# Alternatywnie od zera:
# DETECTOR_ARTIFACTS=results/v4_balanced_20261130_01 DETECTOR_THREADS=4 \
#   .venv/bin/python -u featurize.py raw/

export DETECTOR_ARTIFACTS=results/v4_balanced_20261130_01
export DETECTOR_THREADS=4
.venv/bin/python -u train.py --models lightgbm --device cuda --cap-per-capture 100000
.venv/bin/python -u evaluate.py --device cpu
```

Wyniki ściąga się rsyncem (zwykły `pull.sh` nie pobiera podkatalogów `results/`):

```bash
rsync -av --protect-args --exclude='parquet/' \
  miler.patryk@torus.uck.pk.edu.pl:/home/inf1s-22z/miler.patryk/ztk/projekt/iot23-detector/results/v4_balanced_20261130_01/ \
  results/v4_balanced_20261130_01/
```

Logi: `logs/train_v4_20261130_01.log` i `logs/evaluate_v4_20261130_01.log`.

## Wyniki — ten sam test co v3

| Metryka LightGBM | v3 | v4 |
|---|---:|---:|
| ROC-AUC, znane rodziny | 0,96075 | **0,97423** |
| ROC-AUC, nieznane rodziny | 0,92774 | **0,96921** |
| Recall, znane | 0,556% | 0,537% |
| Recall, nieznane | 0% | 0% |
| FPR, znane / nieznane | 0,084% / 0% | 0,084% / 0% |
| `oracle_tpr_at_fpr_1pct`, znane | 0,556% | 0,556% |
| `oracle_tpr_at_fpr_1pct`, nieznane | 0,0019% | 0,0017% |

Walidacja jest trudniejsza: AUC 0,828 → 0,624, recall 82,6% → 24,4%;
próg 0,9571 → 0,9945, najlepsza iteracja 49 → 92. Czas treningu 4,76 s.

**Wniosek:** poprawa rankingowa (AUC), ale bez poprawy operacyjnej — liczba
wykryć i `oracle_tpr_at_fpr_1pct` stoją w miejscu. Kontrolny eksperyment na
NSL-KDD ([run_nsl.py](../nsl_kdd_20261130_01/run_nsl.py)) z tym samym doborem
progu daje 80% recall przy 8% FPR, więc problem leży w danych IoT-23, nie w kodzie.
Próba z wagą malicious ×5 (v5) nie poprawiła wyników; jej kod usunięto, wyniki
zostały jako dowód.

## Ograniczenia

Testy były wcześniej użyte do diagnostyki — to wynik rozwojowy, nie niezależna
ocena końcowa. W treningu nadal nie ma sesji czystych urządzeń, a FPR na teście
nie jest gwarantowany przez próg z walidacji.
