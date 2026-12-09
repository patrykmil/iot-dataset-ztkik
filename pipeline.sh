#!/usr/bin/env bash
# Wspólny punkt wejścia: `bash pipeline.sh [iot23|nsl-kdd] [dodatkowe argumenty]`.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export DETECTOR_THREADS="${DETECTOR_THREADS:-4}"
DATASET="${1:-iot23}"

case "$DATASET" in
iot23)
    export DETECTOR_RAW="${DETECTOR_RAW:-raw}"
    export DETECTOR_ARTIFACTS="${DETECTOR_ARTIFACTS:-results/iot23}"

    raw_file=''
    if [[ -d "$DETECTOR_RAW" ]]; then
        raw_file="$(find -H "$DETECTOR_RAW" -type f -name '*conn.log.labeled' -size +0c -print -quit)"
    elif [[ -e "$DETECTOR_RAW" ]]; then
        echo "Błąd: DETECTOR_RAW nie jest katalogiem: $DETECTOR_RAW" >&2
        exit 1
    fi

    if [[ -n "$raw_file" ]]; then
        # shortcut: częściowy raw nie jest uzupełniany; użyj featurize.py --download przy brakujących scenariuszach.
        echo '[1/3] Konwersja istniejących danych raw do Parquet'
        .venv/bin/python -u featurize.py "$DETECTOR_RAW"
    else
        echo '[1/3] Brak danych raw: pobieranie 23 scenariuszy IoT23 i konwersja do Parquet'
        .venv/bin/python -u featurize.py --download
    fi

    echo '[2/3] Domyślny trening LightGBM, logistic i MLP'
    .venv/bin/python -u train.py "${@:2}"

    echo '[3/3] Ewaluacja i raport porównawczy'
    .venv/bin/python -u evaluate.py "${@:2}"

    echo 'Pipeline zakończony. Wyniki: results/iot23/comparison.csv i results/iot23/comparison.json'
    ;;
nsl-kdd)
    echo '[1/1] Trening trzech modeli i ewaluacja na NSL-KDD'
    .venv/bin/python -u nsl.py "${@:2}"
    echo 'Pipeline zakończony. Wyniki: results/nsl_kdd/comparison.csv i results/nsl_kdd/comparison.json'
    ;;
*)
    echo "Nieznany dataset: $DATASET (dozwolone: iot23, nsl-kdd)" >&2
    exit 1
    ;;
esac
