"""NSL-KDD: ten sam dobór progu co w projekcie, ale test z odłożonymi typami ataków."""

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config as C  # noqa: E402
from metrics import pick_threshold, score_metrics  # noqa: E402

HERE = Path(__file__).resolve().parent
CATS = [1, 2, 3]


def read(path):
    df = pd.read_csv(path, header=None)
    y = (df[41] != "normal").to_numpy(dtype=np.int8)
    attack = df[41].to_numpy()
    X = df.drop(columns=[41, 42]).copy()
    for col in CATS:
        X[col] = X[col].astype("category")
    for col in X.columns.difference(CATS):
        X[col] = pd.to_numeric(X[col]).astype("float32")
    return X, y, attack


def main():
    target_fpr = float(sys.argv[1]) if len(sys.argv) > 1 else C.TARGET_FPR
    X, y, attack = read(HERE / "data/KDDTrain+.txt")
    Xt, yt, attack_t = read(HERE / "data/KDDTest+.txt")
    idx_fit, idx_valid = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=C.SEED, stratify=y
    )
    Xf, Xv = X.iloc[idx_fit], X.iloc[idx_valid]
    yf, yv = y[idx_fit], y[idx_valid]
    params = {
        "objective": "binary", "metric": "auc", "verbosity": -1,
        "num_leaves": 31, "min_data_in_leaf": 50, "learning_rate": 0.05,
        "feature_fraction": 0.9, "lambda_l2": 1.0, "seed": C.SEED,
        "device_type": "cpu", "num_threads": C.THREADS,
    }
    fit = lgb.Dataset(Xf, label=yf, categorical_feature=CATS)
    valid = lgb.Dataset(Xv, label=yv, reference=fit)
    model = lgb.train(
        params, fit, 500, valid_sets=[valid],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)],
    )
    pv = model.predict(Xv)
    pt = model.predict(Xt)
    threshold, rates = pick_threshold(yv, pv, target_fpr)
    result = {
        "best_iteration": model.best_iteration,
        "threshold": threshold,
        "validation": score_metrics(yv, pv, threshold),
        "test": score_metrics(yt, pt, threshold),
        "per_attack": {},
    }
    for name in sorted(set(attack_t) - {"normal"}):
        mask = attack_t == name
        result["per_attack"][name] = score_metrics(yt[mask], pt[mask], threshold)
    (HERE / f"results_{target_fpr:g}.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    print(f"best_iteration={model.best_iteration} threshold={threshold:.6f}")
    for subset in ("validation", "test"):
        r = result[subset]
        print(f"{subset}: auc={r['roc_auc']:.6f} ap={r['average_precision']:.6f} "
              f"recall={r['recall']:.6f} fpr={r['fpr']:.6f} precision={r['precision']:.6f} "
              f"n={r['n']} ")
    print("per attack (test):")
    for name, r in sorted(result["per_attack"].items()):
        print(f"  {name:<20} n={r['malicious']:>6} recall={r['recall'] if r['recall'] is not None else float('nan'):.4f}")


if __name__ == "__main__":
    main()
