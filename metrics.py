"""Próg wybieramy na walidacji; metryki testu nie zmieniają progu."""

import threadcap  # noqa: F401
import hashlib

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve

import config as C


def benign_majority_indices(y, ratio=C.BENIGN_PER_MALICIOUS, seed=C.SEED):
    """Indeksy wszystkich benign i jednorodnej próbki malicious, bez powielania wierszy."""
    if not isinstance(ratio, int) or ratio < 1:
        raise ValueError("liczba benign na malicious musi być dodatnią liczbą całkowitą")
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("wymagany wektor etykiet 0/1")
    benign, malicious = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    size = min(len(malicious), len(benign) // ratio)
    if not size:
        return None
    selected = np.random.default_rng(seed).choice(malicious, size=size, replace=False)
    return np.sort(np.concatenate([benign, selected]))


def validate_scores(y, proba):
    y, proba = np.asarray(y), np.asarray(proba, dtype=np.float64)
    if y.ndim != 1 or proba.shape != y.shape or not len(y):
        raise ValueError("Etykiety i prawdopodobieństwa muszą być niepustymi wektorami tej samej długości")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(proba).all() or ((proba < 0) | (proba > 1)).any():
        raise ValueError("Wymagane etykiety 0/1 i skończone prawdopodobieństwa w [0, 1]")
    return y, proba


def threshold_rates(y, proba, threshold):
    y, proba = validate_scores(y, proba)
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Próg musi być skończony i nieujemny")
    tn, fp, fn, tp = confusion_matrix(y, proba >= threshold, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn)) if tp + fn else None
    return {
        "confusion_at_threshold": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "precision": precision,
        "recall": recall,
        "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
        "fpr": float(fp / (tn + fp)) if tn + fp else None,
    }


def pick_threshold(y, proba, target_fpr, groups=None):
    y, proba = validate_scores(y, proba)
    if len(np.unique(y)) != 2 or not 0 <= target_fpr <= 1:
        raise ValueError("Dobór progu wymaga obu klas i FPR w [0, 1]")
    fpr, tpr, thresholds = roc_curve(y, proba, drop_intermediate=False)
    thresholds[0] = np.nextafter(1.0, np.inf)  # skończony próg „żadnych alarmów”, także gdy p=1
    if groups is None:
        eligible = np.flatnonzero(fpr <= target_fpr)
        index = eligible[np.argmax(tpr[eligible])]
        threshold = float(thresholds[index])
    else:
        groups = np.asarray(groups)
        if groups.shape != y.shape:
            raise ValueError("Grupy muszą mieć długość etykiet")
        sorted_scores = {}
        for group in np.unique(groups):
            mask = groups == group
            group_y, group_p = y[mask], proba[mask]
            sorted_scores[group] = (np.sort(group_p[group_y == 0]), np.sort(group_p[group_y == 1]))
        threshold, best = None, -1.0
        for candidate in thresholds:
            recalls, allowed = [], True
            for benign, malicious in sorted_scores.values():
                if len(benign):
                    false_positives = len(benign) - np.searchsorted(benign, candidate, side="left")
                    if false_positives / len(benign) > target_fpr:
                        allowed = False
                        break
                if len(malicious):
                    true_positives = len(malicious) - np.searchsorted(malicious, candidate, side="left")
                    recalls.append(true_positives / len(malicious))
            if allowed and recalls and sum(recalls) / len(recalls) > best:
                best = sum(recalls) / len(recalls)
                threshold = float(candidate)
        if threshold is None:
            threshold = float(thresholds[0])  # żadnych alarmów, gdy żaden próg nie mieści FPR
    rates = threshold_rates(y, proba, threshold)
    if rates["fpr"] > target_fpr:
        raise ValueError("Wybrany próg przekracza docelowy FPR")
    return threshold, rates


def score_metrics(y, proba, threshold):
    y, proba = validate_scores(y, proba)
    result = {
        "n": len(y),
        "benign": int((y == 0).sum()),
        "malicious": int((y == 1).sum()),
        "malware_rate": float(y.mean()),
        "average_precision_baseline": float(y.mean()),
        "threshold": threshold,
        **threshold_rates(y, proba, threshold),
        "roc_auc": None,
        "average_precision": None,
        "oracle_tpr_at_fpr_1pct": None,
        "oracle_tpr_at_fpr_0_1pct": None,
    }
    if len(np.unique(y)) == 2:
        result["roc_auc"] = float(roc_auc_score(y, proba))
        result["average_precision"] = float(average_precision_score(y, proba))
        fpr, tpr, _ = roc_curve(y, proba)
        for target, key in ((0.01, "oracle_tpr_at_fpr_1pct"), (0.001, "oracle_tpr_at_fpr_0_1pct")):
            result[key] = float(tpr[fpr <= target].max())
    return result


def majority_summary(indices, y, proba, threshold, ratio=C.BENIGN_PER_MALICIOUS, seed=C.SEED):
    return {
        "available": True, **score_metrics(y[indices], proba[indices], threshold),
        "sampling": "all_benign_uniform_malicious_without_replacement", "seed": seed,
        "maximum_malware_rate": 1 / (ratio + 1),
        "row_indices_sha256": hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
    }
