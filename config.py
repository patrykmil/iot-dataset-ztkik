"""Konfiguracja wspólna: ścieżki, protokół i parametry modeli. Metadane zbiorów w datasets/."""

import os
from pathlib import Path

from threadcap import THREADS  # noqa: F401  (re-eksport, threadcap leci pierwszy)
from datasets.iot23 import (  # noqa: F401  (re-eksport dla istniejącego kodu IoT-23)
    BASE_URL,
    CAPTURES,
    CATEGORICAL,
    FAMILY_OF,
    GENERALIZATION_BENIGN,
    HELD_OUT_FAMILIES,
    KNOWN_TEST_CAPTURES,
    NUMERIC,
    VALID_CAPTURES,
)

ROOT = Path(__file__).resolve().parent
ART = ROOT / os.environ.get("DETECTOR_ARTIFACTS", "artifacts")
RAW_DIR = Path(os.environ.get("DETECTOR_RAW", str(ROOT / "raw")))
# Cache konwersji raw -> Parquet jest niezależny od katalogu wyników eksperymentu.
CACHE = Path(os.environ.get("DETECTOR_CACHE", str(ROOT / "artifacts")))
PARQUET_DIR = CACHE / "parquet"
MANIFEST_PATH = CACHE / "manifest.json"
EXPERIMENT_PATH = ART / "experiment.json"

SEED = 42
LABEL = "label"
DETAILED_LABEL = "detailed-label"  # metadane próbkowania, nigdy cecha modelu
CAPTURE = "_capture"  # grupa anty-wyciekowa: jeden scenariusz = jedna grupa
FAMILY = "_family"  # rodzina malware do ewaluacji generalizacji

TARGET_FPR = 0.01
CAP_PER_CAPTURE = 100_000
# Walidacja 10k/capture z wyrównaniem klas: bez tego jedno skanowanie Mirai
# stanowi 82% malicious i narzuca próg, który nie działa na inne zachowania.
VALID_CAP_PER_CAPTURE = 10_000
BATCH_ROWS = 100_000
BENIGN_PER_MALICIOUS = 99  # dodatkowy kontrolowany test, bez powielania benign

LGBM_PARAMS = dict(
    objective="binary",
    metric="auc",
    boosting_type="gbdt",
    num_leaves=127,
    min_data_in_leaf=200,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=5,
    lambda_l2=1.0,
    learning_rate=0.05,
    verbose=1,
    seed=SEED,
    num_threads=THREADS,
    use_quantized_grad=False,  # CUDA z kategoriami nie obsługuje kwantyzowanych gradientów.
)
LGBM_ROUNDS = 500
LGBM_EARLY_STOP = 50

LOGISTIC_EPOCHS = 30
LOGISTIC_ALPHA = 0.0001
MLP_HIDDEN = [64, 32]
MLP_EPOCHS = 30
MLP_BATCH_SIZE = 4096
MLP_LEARNING_RATE = 0.001
EARLY_STOP_PATIENCE = 5
