"""Eksperyment NSL-KDD: te same trzy modele, metryki i dobór progu co IoT-23.

Podział: KDDTrain+ 80/20 (stratyfikowany) na trening i walidację, KDDTest+ jako
pełny test. Próg wybieramy wyłącznie na walidacji, przy globalnym FPR <= target.
"""

import threadcap  # noqa: F401  MUSI być pierwsze
import argparse
import hashlib
import importlib.metadata
import platform
import time
import urllib.request
import uuid
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split

import config as C
from data import write_json
from datasets.nsl_kdd import CATEGORICAL, COLUMNS, EXPECTED_ROWS, FEATURES, NUMERIC, SOURCES, VALID_FRACTION
from metrics import benign_majority_indices, pick_threshold, score_metrics
from models import MODEL_NAMES, make_preprocessor, predict, torch_runtime, train_lightgbm, train_logistic, train_mlp

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "nsl_kdd"
OUT_DIR = ROOT / "results" / "nsl_kdd"

PROTOCOL = {
    "name": "nsl-kdd-stratified-valid-global-fpr",
    "evaluation_role": "benchmark",
    "benign_per_malicious": C.BENIGN_PER_MALICIOUS,
    "threshold_groups": None,
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_data(directory=DATA_DIR):
    directory.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = directory / name
        if path.is_file() and path.stat().st_size:
            continue
        temporary = path.with_name(path.name + ".part")
        print(f"GET {url}", flush=True)
        try:
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as output:
                output.write(response.read())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read(path):
    df = pd.read_csv(path, header=None, names=COLUMNS)
    if df.shape[1] != len(COLUMNS) or df.isna().any().any():
        raise ValueError(f"{path}: nieoczekiwany format NSL-KDD (oczekiwano {len(COLUMNS)} kolumn bez braków)")
    attack = df.pop("label").astype(str).str.strip()
    df = df.drop(columns=["difficulty"])
    y = attack.ne("normal").to_numpy(dtype=np.int8)
    for col in CATEGORICAL:
        df[col] = df[col].astype("object")
    df[NUMERIC] = df[NUMERIC].astype("float32")
    if not np.isfinite(df[NUMERIC].to_numpy()).all():
        raise ValueError(f"{path}: niepoprawne cechy liczbowe")
    return df[FEATURES], y, attack.to_numpy()


def fingerprint(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def class_counts(y):
    return {"rows": len(y), "benign": int((y == 0).sum()), "malicious": int((y == 1).sum())}


def majority_result(y, proba, threshold):
    indices = benign_majority_indices(y, C.BENIGN_PER_MALICIOUS, C.SEED)
    if indices is None:
        return {"available": False, "reason": "za mało benign lub brak malicious; nie powielamy wierszy"}
    return {
        "available": True, **score_metrics(y[indices], proba[indices], threshold),
        "sampling": "all_benign_uniform_malicious_without_replacement", "seed": C.SEED,
        "maximum_malware_rate": 1 / (C.BENIGN_PER_MALICIOUS + 1),
        "row_indices_sha256": hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="LightGBM i MLP; logistic zawsze CPU")
    ap.add_argument("--target-fpr", type=float, default=C.TARGET_FPR)
    args = ap.parse_args()
    if len(set(args.models)) != len(args.models) or not 0 <= args.target_fpr <= 1:
        ap.error("modele nie mogą się powtarzać, FPR musi być w [0, 1]")

    if "lightgbm" in args.models:
        import lightgbm  # noqa: F401
    if "mlp" in args.models:
        torch_runtime(args.device)

    ensure_data()
    for name, expected in EXPECTED_ROWS.items():
        rows = sum(1 for _ in (DATA_DIR / name).open())
        if rows != expected:
            raise ValueError(f"{name}: {rows} wierszy, oczekiwano {expected}; usuń plik i pobierz ponownie")

    train_df, train_y, _ = read(DATA_DIR / "KDDTrain+.txt")
    test_df, test_y, test_attack = read(DATA_DIR / "KDDTest+.txt")
    index_fit, index_valid = train_test_split(
        np.arange(len(train_y)), test_size=VALID_FRACTION, random_state=C.SEED, stratify=train_y
    )
    Xf, yf = train_df.iloc[index_fit], train_y[index_fit]
    Xv, yv = train_df.iloc[index_valid], train_y[index_valid]
    for labels, subset in ((yf, "train"), (yv, "valid"), (test_y, "test")):
        if len(np.unique(labels)) != 2:
            raise ValueError(f"Podział {subset} musi zawierać obie klasy")

    experiment_id = uuid.uuid4().hex
    versions = {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn")}
    for model, package in (("lightgbm", "lightgbm"), ("mlp", "torch")):
        if model in args.models:
            versions[package] = importlib.metadata.version(package)
    files = {name: {"sha256": sha256(DATA_DIR / name), "rows": sum(1 for _ in (DATA_DIR / name).open())} for name in SOURCES}
    experiment = {
        "id": experiment_id, "status": "running", "dataset": "nsl-kdd", "models": args.models,
        "device": args.device, "seed": C.SEED, "threads": C.THREADS, "target_fpr": args.target_fpr,
        "features": FEATURES, "categorical": CATEGORICAL, "protocol": PROTOCOL,
        "files": files,
        "split": {
            "train": {**class_counts(yf), "row_indices_sha256": fingerprint(index_fit)},
            "valid": {**class_counts(yv), "row_indices_sha256": fingerprint(index_valid)},
            "test": {**class_counts(test_y), "source": "KDDTest+.txt"},
        },
        "versions": versions, "python": platform.python_version(),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(OUT_DIR / "experiment.json", experiment)
    for filename in ("comparison.csv", "comparison.json", "test_curves.png"):
        (OUT_DIR / filename).unlink(missing_ok=True)

    preprocessor = None
    encoded_fit = encoded_valid = None
    if any(name in args.models for name in ("logistic", "mlp")):
        preprocessor = make_preprocessor(CATEGORICAL, NUMERIC)
        encoded_fit = preprocessor.fit_transform(Xf).astype(np.float32)
        encoded_valid = preprocessor.transform(Xv).astype(np.float32)
        joblib.dump(preprocessor, OUT_DIR / "preprocessor.joblib")

    rows, results, curves = [], {"experiment_id": experiment_id, "protocol": PROTOCOL, "models": {}}, {}
    for name in args.models:
        directory = OUT_DIR / name
        directory.mkdir(parents=True, exist_ok=True)
        device = "cpu" if name == "logistic" else args.device
        print(f"Trening {name}, backend={device}", flush=True)
        start = time.perf_counter()
        if name == "lightgbm":
            model, details = train_lightgbm(Xf, yf, Xv, yv, device, directory, FEATURES, CATEGORICAL)
        elif name == "logistic":
            model, details = train_logistic(encoded_fit, yf, encoded_valid, yv, directory)
        else:
            model, details = train_mlp(encoded_fit, yf, encoded_valid, yv, device, directory)
        training_seconds = time.perf_counter() - start

        valid_proba = predict(name, model, Xv, details, preprocessor, device, FEATURES, CATEGORICAL)
        threshold, rates = pick_threshold(yv, valid_proba, args.target_fpr)
        metadata = {
            "experiment_id": experiment_id, "model": name, "training_device": device,
            "training_seconds": training_seconds, "threshold": threshold,
            "validation": score_metrics(yv, valid_proba, threshold), **details,
        }
        write_json(directory / "metadata.json", metadata)
        print(f"{name}: valid ROC-AUC={metadata['validation']['roc_auc']:.6f}, "
              f"próg={threshold:.8g}, FPR={rates['fpr']:.6f}, recall={rates['recall']:.6f}", flush=True)

        start = time.perf_counter()
        test_proba = predict(name, model, test_df, details, preprocessor, device, FEATURES, CATEGORICAL)
        prediction_seconds = time.perf_counter() - start
        test = score_metrics(test_y, test_proba, threshold)
        per_attack = {
            attack: score_metrics(test_y[test_attack == attack], test_proba[test_attack == attack], threshold)
            for attack in sorted(set(test_attack) - {"normal"})
        }
        majority = majority_result(test_y, test_proba, threshold)
        model_metrics = {
            "test": test, "test_benign_majority": majority, "per_attack": per_attack,
            "prediction_seconds": prediction_seconds,
            "flows_per_second": len(test_y) / prediction_seconds if prediction_seconds else None,
            "prediction_device": device if name == "mlp" else "cpu",
        }
        write_json(directory / "metrics.json", model_metrics)
        results["models"][name] = {"training_seconds": training_seconds, "training_device": device, **model_metrics}
        for test_name, values in (("test", test), ("test_benign_majority", majority)):
            rows.append({
                "model": name, "test": test_name, "training_device": device, "training_seconds": training_seconds,
                **{key: value for key, value in values.items() if key not in (
                    "confusion_at_threshold", "per_capture", "per_family", "omitted_captures",
                )},
            })
        curves[name] = (roc_curve(test_y, test_proba)[:2], precision_recall_curve(test_y, test_proba)[:2])
        del model

    for name, recorded in files.items():
        if sha256(DATA_DIR / name) != recorded["sha256"]:
            raise ValueError(f"{name}: dane zmieniły się podczas eksperymentu; powtórz przebieg")
    write_json(OUT_DIR / "comparison.json", results)
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "comparison.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, ((fpr, tpr), (precision, recall)) in curves.items():
        axes[0].plot(fpr, tpr, label=f"{name} AUC={results['models'][name]['test']['roc_auc']:.6f}")
        axes[1].plot(recall, precision, label=f"{name} AP={results['models'][name]['test']['average_precision']:.6f}")
    axes[0].set(xlabel="FPR", ylabel="TPR", xscale="log", xlim=(1e-5, 1), ylim=(0, 1.01))
    axes[1].set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01))
    for axis in axes:
        axis.grid(True, which="both", alpha=0.3)
        axis.legend()
    figure.suptitle("test NSL-KDD (KDDTest+)")
    figure.tight_layout()
    figure.savefig(OUT_DIR / "test_curves.png", dpi=120)
    plt.close(figure)

    experiment["status"] = "complete"
    write_json(OUT_DIR / "experiment.json", experiment)
    print(table[["model", "test", "roc_auc", "average_precision", "recall", "fpr", "training_seconds"]].to_string(index=False))
    print(f"Zapisano eksperyment: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, FileNotFoundError, ImportError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
