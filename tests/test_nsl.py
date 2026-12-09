"""Mały CPU smoke test eksperymentu NSL-KDD; nie wymaga pobierania datasetu."""

import threadcap  # noqa: F401
import importlib.util
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import config as C
import nsl


def write_fixture(path, labels, attacks):
    rows = []
    for index, (label, attack) in enumerate(zip(labels, attacks)):
        values = {col: 0 for col in nsl.NUMERIC}
        values.update({
            "duration": 10 * label + index % 3, "src_bytes": 1000 * label + index % 5,
            "dst_bytes": 500 * label, "count": index % 17, "srv_count": index % 11,
        })
        categorical = {
            "protocol_type": "tcp" if index % 2 else "udp",
            "service": "http" if index % 3 else "ftp", "flag": "SF" if label else "S0",
        }
        rows.append([categorical.get(col, values.get(col, 0)) for col in nsl.FEATURES] + [attack, 0])
    path.write_text("\n".join(",".join(map(str, row)) for row in rows) + "\n")


@unittest.skipUnless(importlib.util.find_spec("lightgbm") and importlib.util.find_spec("torch"), "wymaga LightGBM i PyTorch")
class NslExperimentTests(unittest.TestCase):
    def test_three_models_train_and_report(self):
        train_labels = [0, 1] * 300
        train_attacks = ["normal" if label == 0 else ("neptune", "smurf", "back")[index % 3]
                         for index, label in enumerate(train_labels)]
        test_labels = [0] * 100 + [1] * 200
        test_attacks = ["normal"] * 100 + [("neptune", "smurf", "apache2")[index % 3] for index in range(200)]
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            data, out = root / "data", root / "out"
            data.mkdir()
            write_fixture(data / "KDDTrain+.txt", train_labels, train_attacks)
            write_fixture(data / "KDDTest+.txt", test_labels, test_attacks)
            for key, value in {
                "DATA_DIR": data, "OUT_DIR": out,
                "EXPECTED_ROWS": {"KDDTrain+.txt": len(train_labels), "KDDTest+.txt": len(test_labels)},
            }.items():
                stack.enter_context(patch.object(nsl, key, value))
            for key, value in {
                "LGBM_ROUNDS": 3, "LGBM_EARLY_STOP": 2,
                "LGBM_PARAMS": {**C.LGBM_PARAMS, "num_leaves": 4, "min_data_in_leaf": 1},
                "LOGISTIC_EPOCHS": 2, "MLP_EPOCHS": 2,
            }.items():
                stack.enter_context(patch.object(C, key, value))
            with patch("sys.argv", ["nsl.py", "--device", "cpu"]):
                nsl.main()
            experiment = json.loads((out / "experiment.json").read_text())
            self.assertEqual(experiment["status"], "complete")
            self.assertEqual(set(experiment["models"]), {"lightgbm", "logistic", "mlp"})
            self.assertEqual(experiment["split"]["test"]["rows"], len(test_labels))
            comparison = json.loads((out / "comparison.json").read_text())
            for name in experiment["models"]:
                metadata = json.loads((out / name / "metadata.json").read_text())
                self.assertLessEqual(metadata["validation"]["fpr"], C.TARGET_FPR)
                self.assertEqual(comparison["models"][name]["test"]["threshold"], metadata["threshold"])
                metrics = json.loads((out / name / "metrics.json").read_text())
                self.assertEqual(set(metrics["per_attack"]), {"neptune", "smurf", "apache2"})
                self.assertTrue(metrics["test_benign_majority"]["available"])
            self.assertTrue((out / "test_curves.png").exists())
            self.assertEqual(len(pd.read_csv(out / "comparison.csv")), 6)


if __name__ == "__main__":
    unittest.main()
