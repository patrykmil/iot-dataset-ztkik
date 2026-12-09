# iot23-detector

Porównanie trzech klasyfikatorów ruchu IoT23: **LightGBM**, **regresji logistycznej
trenowanej SGD** i **sieci MLP (64 → 32 → 1)**. Klasy: Benign = 0, Malicious* = 1.

| Model | Metoda | Trening | Predykcja |
|---|---|---|---|
| LightGBM | boosting drzew, natywne kategorie | CUDA na NVIDIA L4 lub jawnie CPU | CPU |
| logistic | liniowy model, `SGDClassifier(loss="log_loss")` | CPU | CPU |
| mlp | nieliniowa sieć PyTorch, minibatch 4096 | CUDA na NVIDIA L4 lub jawnie CPU | CUDA/CPU |

Modele trenują **kolejno**, na dokładnie tych samych wierszach. CUDA jest domyślna;
błąd GPU zatrzymuje trening, bez cichego fallbacku na CPU. Nie ma automatycznego
strojenia hiperparametrów. Early stopping każdego modelu korzysta z ROC-AUC walidacji.

## Środowisko torusa

Kod przygotowany lokalnie można przesłać tą komendą (bez danych, venv i wyników,
bez usuwania czegokolwiek z serwera). Uruchom ją **lokalnie z katalogu repozytorium**:

```bash
rsync -av --exclude='.git/' --exclude='.venv/' --exclude='raw/' \
  --exclude='artifacts/' --exclude='__pycache__/' ./ \
  miler.patryk@torus.uck.pk.edu.pl:/home/inf1s-22z/miler.patryk/ztk/projekt/iot23-detector/
```

Pozostałe komendy wykonuje się na serwerze:

```bash
ssh miler.patryk@torus.uck.pk.edu.pl
cd /home/inf1s-22z/miler.patryk/ztk/projekt/iot23-detector
```

Znane wersje: Python **3.13.5**, CUDA Toolkit **13.4**, GPU **NVIDIA L4**.
`Failed to initialize NVML: Driver/library version mismatch` wymaga rozwiązania przez
administrację. **Nie instaluj sterowników ani nie zmieniaj konfiguracji serwera w ramach
tego projektu. Poniższe komendy są instrukcją do późniejszego wykonania, nie zostały uruchomione.**

### Instalacja zależności

Użyj istniejącego `.venv`; jeśli go nie ma:

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

PyTorch jest zależnością opcjonalną, potrzebną tylko do MLP. Wybierz aktualny pakiet
Linux/Pip/Python/CUDA obsługujący Python 3.13 z [oficjalnego selektora](https://pytorch.org/get-started/locally/).
Użyj `.venv/bin/python -m pip` zamiast systemowego `pip`. Sam `torch` wystarczy;
`torchvision` i `torchaudio` nie są potrzebne.

Przykładowa kompletna komenda używająca gotowego runtime CUDA 12.8, obsługującego L4:

```bash
.venv/bin/python -m pip install 'torch>=2.7' --index-url https://download.pytorch.org/whl/cu128
```

Wersja CUDA w gotowym pakiecie PyTorch **nie musi wynosić 13.4**. Pakiet zawiera własny
runtime, ale wymaga zgodnego sterownika. Możesz wybrać inny aktualny wariant z selektora;
nie kompilujemy PyTorch z lokalnym Toolkit. Ta komenda także pozostaje nieprzetestowana
na torusie do czasu naprawy sterownika.

### LightGBM CUDA

`device_type="gpu"` oznacza OpenCL, a `device_type="cuda"` osobny backend CUDA.
Używamy **CUDA**, z natywnymi cechami kategorycznymi i `use_quantized_grad=False`.
Kwantyzowane gradienty wraz z kategoriami nie są obsługiwane przez ten backend.

Wagi klas przekazujemy jako wagi wierszy `Dataset`, nie `scale_pos_weight`:
backend CUDA LightGBM 4.7.0 błędnie indeksuje wagę klasy benign w tej drugiej
ścieżce. Oba backendy nadal używają tej samej wagi malicious `n_benign / n_malicious`.
Włączone są ostrzeżenia treningu; stały model bez żadnego podziału zatrzymuje
eksperyment zamiast zostać zapisany jako poprawnie wytrenowany detektor.

Zwykły pakiet LightGBM nie gwarantuje obsługi CUDA. Jeśli trzeba go zbudować, poniższa
komenda instaluje go **wyłącznie w venv**, używając dostępnego CUDA Toolkit i kompilatora C++:

```bash
CMAKE_BUILD_PARALLEL_LEVEL=2 .venv/bin/python -m pip install \
  --force-reinstall --no-deps --no-binary=lightgbm 'lightgbm>=4.6' \
  --config-settings=cmake.define.USE_CUDA=ON \
  --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=89
```

Wymaga zgodnych CMake, kompilatora C++ i CUDA; build isolation może pobrać narzędzia
budowania. L4 ma compute capability 8.9. **Zgodność konkretnego wydania LightGBM
z CUDA 13.4 pozostaje do sprawdzenia**. Jeśli kompilacja się nie powiedzie, zachowaj log
i skonsultuj zgodny zestaw z administracją, zamiast zmieniać systemowy Toolkit.

## Przygotowanie danych bez pobierania

**Nowy trening wymaga kolumny `detailed-label` w Parquet.** Zachowujemy ją
wyłącznie jako metadane próbkowania; nie trafia do modelu. Przed treningiem
ponownie wygeneruj Parquet z istniejących raw.

Niektóre oryginalne pliki IoT-23 (m.in. `34-1`) nazywają tę kolumnę `det_label`;
parser mapuje ją na `detailed-label`, zachowując jej wartości.

Aby zachować stary eksperyment:

```bash
export DETECTOR_ARTIFACTS=results/data_v3/artifacts
DETECTOR_THREADS=4 .venv/bin/python -u featurize.py raw/
```

Jeśli dane są gdzie indziej, zamiast `raw/` podaj ich katalog. Obsługiwane układy:

```text
raw/CTU-IoT-Malware-Capture-34-1/conn.log.labeled
raw/CTU-IoT-Malware-Capture-34-1/bro/conn.log.labeled
raw/CTU-Honeypot-Capture-7-1/Somfy-01/bro/conn.log.labeled
raw/CTU-Honeypot-Capture-7-1/CTU-Honeypot-Capture-7-1__Somfy-01.conn.log.labeled
```

Konwersja i zapis odbywają się partiami. Błąd parsera pozostawia poprzedni Parquet.
Manifest jest aktualizowany po każdym capture, zawiera liczebności obu klas,
rodzajów ataku (`malicious_detailed_counts`) i liczbę
wierszy odrzuconych z powodu etykiety. Nieznane etykiety są pomijane, brak wymaganych
kolumn, niepoprawne liczby i uszkodzone wiersze zatrzymują konwersję.
Braki wartości liczbowych są zastępowane zerem, kategorii — `-`, jak w poprzednim pipeline.
Liczby są zapisywane jako float32, aby ograniczyć pamięć treningu.

`--limit` ogranicza **prefiks wierszy źródłowych**, tylko do sprawdzenia parsera.
Trening odrzuca takie pliki, aby nie raportować wyników na niereprezentatywnym prefiksie.
Po tej próbie powtórz konwersję bez limitu.

Tylko jeśli faktycznie brakuje plików, opcjonalne pobieranie wybranych scenariuszy:

```bash
DETECTOR_THREADS=4 .venv/bin/python -u featurize.py --download \
  --captures CTU-IoT-Malware-Capture-20-1 CTU-IoT-Malware-Capture-21-1
```

Bez `--captures` pobierane są wszystkie 23 scenariusze. Istniejące niepuste pliki raw
nie są pobierane ponownie. Pliki pozostawione przez starą, przerwaną operację pobierania
mogą być niekompletne — sprawdź je przed konwersją.

## Podział i uczciwe porównanie

Jawny podział w `config.py`, ustalony przed nowym treningiem na podstawie
rodzajów zachowań, nie przez dobieranie capture'ów pod wynik:

- **Walidacja:** Mirai `35-1` (DDoS), `48-1` (skanowanie), `44-1`
  (C&C/pobieranie plików) + benign Amazon Echo `5-1`.
- **Test znanych rodzin:** Mirai `34-1` + benign Philips HUE `4-1`.
- **Test nieznanych rodzin:** oba Torii (`20-1`, `21-1`), Gagfyt `60-1` i wszystkie
  dostępne części benign Somfy `7-1`.
- **Trening:** pozostałe dostępne scenariusze. Musi zawierać Mirai i obie klasy.

Brak wymaganych scenariuszy zatrzymuje eksperyment; nie ma losowego podziału po flowach.
Części Somfy należą do jednej grupy. Rodziny testu generalizacji nie mogą trafić do
treningu ani walidacji. Przed raportowaniem wyników zadbaj o kompletność całego datasetu;
program dopuszcza brak innych, niewymaganych capture'ów treningowych i zapisuje ich listę.

**Train:** domyślnie do **50 tys. benign i 50 tys. malicious na capture**
(połowa `--cap-per-capture` na klasę). Nie uzupełniamy brakującej klasy kopiami
ani dodatkowymi wierszami klasy dominującej. Limit malicious dzielimy równomiernie
między szczegółowe etykiety; niewykorzystany limit rzadkiego rodzaju trafia do
pozostałych. Zbyt mały limit, który nie mieści wszystkich obecnych rodzajów ataku,
jest odrzucany. To zwiększa reprezentację rzadkich zachowań, ale nie gwarantuje
balansu klas w całym treningu ani przewagi benign.

**Valid:** zachowuje proporcje klas wewnątrz capture, do 100 tys. flowów na capture,
z co najmniej jednym wierszem każdej obecnej klasy. Nie równoważymy rodzajów
ataków na walidacji. Metoda i fingerprinty próbek są zapisane w `experiment.json`.

Próbkowanie odczytuje cały plik partiami. Rezerwuar treningu utrzymuje do połowy
limitu na szczegółową etykietę, więc pamięć rośnie z liczbą rodzajów zachowań,
nie liczbą wierszy źródłowych. Pełny skan dużego datasetu może długo trwać.
Test nadal obejmuje **wszystkie flowy** odłożonych capture'ów.

Obecne testy zostały już użyte do diagnostyki. Nowy protokół jest oznaczony jako
**rozwojowy** (`protocol.evaluation_role=development`), a nie niezależna ocena końcowa.
Nie przenosimy capture'ów testowych do treningu. Do oceny końcowej i lepszego
pokrycia benign potrzebne są nowe niezależne sesje czystych urządzeń oraz
nieoglądany test. Nie generujemy ani nie powielamy benign zamiast takich danych.

Preprocessing jest dopasowany tylko na treningu:
- LightGBM: natywne kategorie, nowe wartości traktowane jako brak.
- Logistic i MLP: ten sam one-hot (do 256 kategorii/cechę; rzadkie łączone),
  `log1p` i skalowanie liczników, osobne skalowanie portów. Macierz pozostaje rzadka;
  dla MLP zagęszczany jest tylko aktualny minibatch.
- Wszystkie modele używają tej samej wagi klasy pozytywnej `n_benign / n_malicious`.

IP, czas, UID i szczegółowe etykiety nie są cechami. Jeden stały podział nie jest
cross-validation; wynik generalizacji dotyczy tych konkretnych rodzin/scenariuszy,
nie gwarantuje jakości dla wszystkich urządzeń i nowych rodzin malware.

## Trening i ewaluacja — po naprawie sterownika

Cały domyślny pipeline (pobranie danych w razie pustego raw → konwersja → trening trzech modeli → ewaluacja):

```bash
nohup bash pipeline.sh > pipeline.log 2>&1 &
```

Podgląd postępu:

```bash
tail -f pipeline.log
```

`pipeline.sh` używa istniejącego `.venv`, domyślnego limitu 100 tys. flowów na capture
i CUDA dla LightGBM/MLP. Nie instaluje zależności. Jeśli `raw/` nie istnieje albo nie
zawiera żadnego niepustego pliku `*conn.log.labeled` (także w podkatalogach), uruchamia
`featurize.py --download`, pobierając wszystkie 23 scenariusze i konwertując je do
Parquet. Wymaga to dostępu do internetu oraz miejsca na raw i Parquet. Jeśli dane
już istnieją, używa ich bez pobierania; częściowego datasetu nie uzupełnia automatycznie.
Do jego uzupełnienia użyj opisanego wyżej `featurize.py --download`. Zatrzymuje
się przy pierwszym błędzie. Działa również uruchomiony przez pełną ścieżkę z innego
katalogu. Domyślnie używa `raw/` i 4 wątków; istniejące `DETECTOR_RAW` oraz
`DETECTOR_THREADS` są respektowane. `DETECTOR_ARTIFACTS` wybiera osobny katalog
Parquet, manifestu, modeli i raportów (ścieżka względna względem repozytorium).
Nowy trening nadpisuje poprzedni eksperyment tylko w wybranym katalogu.

Mniejszy eksperyment na początek:

```bash
DETECTOR_THREADS=4 .venv/bin/python -u train.py \
  --models lightgbm logistic mlp --device cuda --cap-per-capture 100000

DETECTOR_THREADS=4 .venv/bin/python -u evaluate.py --device cuda
```

Po ocenie pamięci i czasu można zwiększyć limit treningu/walidacji do miliona:

```bash
DETECTOR_THREADS=4 .venv/bin/python -u train.py --device cuda --cap-per-capture 1000000
```

Przy rozłączeniu SSH:

```bash
nohup env DETECTOR_THREADS=4 .venv/bin/python -u train.py \
  --device cuda --cap-per-capture 100000 > train.log 2>&1 &
```

Ewaluację uruchom dopiero po zakończeniu treningu. Jawny CPU jest dostępny przez
`--device cpu` w obu skryptach. Do treningu tylko regresji nie potrzeba PyTorch:

```bash
DETECTOR_THREADS=4 .venv/bin/python train.py --models logistic --device cpu
DETECTOR_THREADS=4 .venv/bin/python evaluate.py --device cpu
```

`threadcap.py` ustawia limity BLAS/OpenMP/NumExpr/Arrow przed importami bibliotek.
PyTorch ma dodatkowo jeden wątek inter-op, brak procesów DataLoader. Treningi nie są
równoległe. Limit 4 to zachowawczy punkt startowy, nie gwarancja zmieszczenia się w
`ulimit -u=100`, który dotyczy też innych procesów/wątków tego użytkownika.
Nie uruchamiaj kilku eksperymentów jednocześnie w tym samym katalogu artifacts.

## Wyniki

Ukończony przebieg rozwojowy v3 i jego ograniczenia opisano w
[`results/data_v3_20261107_01/README.md`](results/data_v3_20261107_01/README.md).
Modele i raporty tego przebiegu są w `results/data_v3_20261107_01/artifacts/`;
dotychczasowe `artifacts/` nie zostało nadpisane. Kolejny przebieg v4 ze
zrównoważoną walidacją i progiem per capture opisano w
[`results/v4_balanced_20261130_01/README.md`](results/v4_balanced_20261130_01/README.md).

```text
artifacts/experiment.json          # podział, seed, liczebności, wersje, fingerprint próbki
artifacts/preprocessor.joblib      # współdzielony preprocessing logistic/MLP
artifacts/lightgbm/model.txt
artifacts/logistic/model.joblib
artifacts/mlp/model.pt
artifacts/<model>/metadata.json    # backend, czas treningu, parametry, próg i walidacja
artifacts/<model>/metrics.json     # test znanych i nieznanych rodzin
artifacts/comparison.csv
artifacts/comparison.json
artifacts/test_known_curves.png
artifacts/test_unknown_curves.png
```

Nowy trening **nadpisuje** modele i unieważnia stare porównanie. Przerwany trening
nie pozwala uruchomić ewaluacji częściowo nadpisanych modeli. Stare pliki pojedynczego
detektora (`artifacts/model.txt`, `threshold.json`, `features.json`, `metrics.json`, `roc.png`)
nie są już używane. Pliki `joblib` ładuj wyłącznie z zaufanego źródła.

Próg każdego modelu jest wybierany **wyłącznie na walidacji**, maksymalizując recall przy
FPR ≤ 1%, z uwzględnieniem remisów. Gdy żaden alarm nie spełnia limitu, wybierany jest
próg ponad 1. Limit FPR nie jest gwarantowany na teście.

Dla każdego pełnego testu raport zawiera także **kontrolowany wariant z co najmniej
99% benign** (`benign_majority` w JSON, dodatkowe wiersze `_benign_majority` w CSV).
Zachowuje wszystkie benign i losuje bez zwracania do `n_benign // 99` malicious,
jednorodnie z całego testu, niezależnie od ocen modelu. Seed i fingerprint wyboru
są wspólne dla wszystkich modeli. Próg pozostaje ten sam co na pełnym teście.
Jeżeli brakuje danych do choć jednego malicious, wariant jest oznaczony jako
niedostępny zamiast powielać wiersze. Złośliwe flowy rzadkich rodzin mogą nie trafić do tej małej
próbki; ich pełne wyniki nadal są raportowane osobno. To kontrola proporcji,
nie symulacja rzeczywistej sieci. Nie podajemy osobnej przepustowości dla wariantu,
ponieważ wykorzystuje już obliczone oceny. Przykład: 9 071 benign pozwala na
tylko 91 malicious, więc wyniki takiego testu mają dużą niepewność.

Raport zawiera ROC-AUC, **Average Precision** (nie trapezową PR-AUC), precision, recall,
F1, FPR i macierz `[[TN, FP], [FN, TP]]` przy zapisanym progu, a także wyniki per capture,
per rodzina oraz średnie FPR/recall po capture'ach. AUC/AP dla grup jednoklasowych są
`null`, ale ich FPR lub recall nadal są mierzone. `oracle_tpr_at_fpr_*` to diagnostyka
krzywej testowej, **nie** wynik operacyjny progu ustalonego na walidacji.
`average_precision_baseline` podaje udział malicious jako punkt odniesienia dla AP.

Czas treningu obejmuje przygotowanie danych specyficzne dla modelu i zapis modelu,
bez wspólnego próbkowania. Czas wspólnego preprocessingu jest osobno w experiment.json.
Przepustowość predykcji obejmuje transformację cech i transfery MLP CPU↔GPU, bez
odczytu Parquet i obliczania metryk. Wyniki nie są zaokrąglane przed zapisaniem.
Dokładne ROC/AP wymagają przechowania etykiet i wyników testowych w RAM; same cechy
są odczytywane partiami. Kontrola danych używa rozmiaru, mtime i liczby wierszy,
nie pełnego kryptograficznego hasha wielogigabajtowych Parquetów.

## Testy — komendy do późniejszego wykonania

### Diagnostyka istniejącego eksperymentu

```bash
DETECTOR_THREADS=4 .venv/bin/python -u diagnose.py results/diagnostics_01
```

Katalog wynikowy musi być nowy i znajdować się wewnątrz projektu, poza `artifacts/`. Skrypt zachowuje
kopię dotychczasowych modeli i raportów (bez kopiowania Parquet), odtwarza próbki
train/valid i sprawdza ich fingerprinty. Porównuje LightGBM CPU i CUDA kolejno,
z widocznymi ostrzeżeniami, oraz zapisuje rozkłady cech i ocen w `diagnostics.json`.
Nie nadpisuje `artifacts/`. Wyniki rozkładów testowych dotyczą próbek do limitu
na capture, nie zastępują pełnej ewaluacji. `samples.joblib` pozwala powtórzyć
diagnostykę backendu bez kolejnego pełnego skanowania danych; ładuj go tylko
z zaufanego źródła.

### Testy automatyczne

```bash
DETECTOR_THREADS=2 .venv/bin/python -m unittest discover -s tests -v
```

Testy obejmują próg z remisami, wyciek rodzin/scenariuszy, rzadkie klasy w próbkowaniu,
porty i parser, bezpieczny zapis, aktualizację manifestu, nieznane kategorie i odczyt
modeli. Mały test całego pipeline trenuje trzy modele **na syntetycznych danych CPU**,
jeśli LightGBM i PyTorch są zainstalowane; w przeciwnym razie jest pomijany.
Nie sprawdza działania CUDA ani kompatybilności Toolkit 13.4.

Dataset: Garcia et al. 2020, Zenodo DOI: [10.5281/zenodo.4743746](https://doi.org/10.5281/zenodo.4743746).
