"""Step 6 (project milestone): Lab 4 data pipeline -> trained baseline model -> metrics.json.

    .venv\\Scripts\\python lab08\\project\\train_baseline.py      (from the repository root)

1. runs the whole Lab 4 pipeline (lab04/src/pipeline.py: ingest, validate, split/clean, features, label
   audit, data card, SHA256 of the processed data); it writes no timestamps, so lab04/results must come
   out byte-identical to the committed files;
2. trains the final Lab 4 baseline (clean -> StandardScaler + OneHotEncoder -> LogisticRegression, both
   derived features) on the leak-free train split;
3. saves the fitted pipeline (baseline_logreg.joblib) and metrics.json next to this script.
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "lab04" / "src"))  # Lab 4 modules (common, cleaning, features, ...)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import sklearn  # noqa: E402
import sklearn.datasets._openml as _openml  # noqa: E402

# api.openml.org no longer serves the v1 JSON API (it returns an HTML 404 page) and www.openml.org
# redirects to openml.org; scikit-learn 1.5.0 has the old host hard-coded. Same data, same MD5 check.
_openml._OPENML_PREFIX = "https://openml.org/"
import yaml  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,  # noqa: E402
                             roc_auc_score)

import pipeline  # noqa: E402
from common import CONFIG_PATH, RESULTS_DIR as LAB04_RESULTS, feature_columns, load_config  # noqa: E402
from features import build_model  # noqa: E402
from preprocess import load_split  # noqa: E402

MODEL_PATH = HERE / "baseline_logreg.joblib"
METRICS_PATH = HERE / "metrics.json"


class Tee:
    def __init__(self, *s):
        self.s = s

    def write(self, x):
        for st in self.s:
            st.write(x)
        return len(x)

    def flush(self):
        for st in self.s:
            st.flush()


def main():
    cfg = load_config()
    t0 = time.perf_counter()
    pipeline.main()
    pipeline_s = time.perf_counter() - t0
    version = yaml.safe_load((LAB04_RESULTS / "data_version.yaml").read_text(encoding="utf-8"))

    _, train_raw, test_raw = load_split(cfg)
    feats, target, pos = feature_columns(cfg), cfg["target"]["column"], cfg["target"]["positive"]
    x_tr, x_te = train_raw[feats], test_raw[feats]
    y_tr, y_te = (train_raw[target] == pos).astype(int), (test_raw[target] == pos).astype(int)
    derived = list(cfg["features"]["derived"])

    t0 = time.perf_counter()
    model = build_model(cfg, derived).fit(x_tr, y_tr)
    fit_s = time.perf_counter() - t0
    joblib.dump(model, MODEL_PATH)
    reloaded = joblib.load(MODEL_PATH)
    assert (reloaded.predict(x_te) == model.predict(x_te)).all()

    pred, proba = model.predict(x_te), model.predict_proba(x_te)[:, 1]
    row = x_te.iloc[[0]]
    for _ in range(20):
        model.predict(row)
    times = []
    for _ in range(200):
        t = time.perf_counter()
        model.predict(row)
        times.append((time.perf_counter() - t) * 1e3)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()

    metrics = {
        "task": "UCI Adult income > 50K, binary classification (Lab 4 problem definition)",
        "model": "Lab 4 pipeline: impute + clip (fit on train) -> derived features "
                 f"{derived} -> StandardScaler + OneHotEncoder -> "
                 f"LogisticRegression(C={cfg['model']['C']}, max_iter={cfg['model']['max_iter']})",
        "data": {"dataset": version["dataset"], "processed_dataset_sha256": version["sha256"]["processed_dataset"],
                 "raw_content_sha256": version["sha256"]["raw_content"],
                 # LF-normalized, so the hash does not depend on git's CRLF conversion on Windows
                 "config_sha256": hashlib.sha256(CONFIG_PATH.read_text(encoding="utf-8")
                                                 .replace("\r\n", "\n").encode("utf-8")).hexdigest(),
                 "split": f"{int(100 * (1 - cfg['split']['test_size']))}/{int(100 * cfg['split']['test_size'])} "
                          f"stratified, seed {cfg['seed']}, train duplicates dropped",
                 "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
                 "test_positive_share": round(float(y_te.mean()), 4)},
        "test": {"f1": round(float(f1_score(y_te, pred)), 4), "accuracy": round(float(accuracy_score(y_te, pred)), 4),
                 "precision": round(float(precision_score(y_te, pred)), 4),
                 "recall": round(float(recall_score(y_te, pred)), 4),
                 "roc_auc": round(float(roc_auc_score(y_te, proba)), 4),
                 "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
                 "majority_class_accuracy": round(float(1 - y_te.mean()), 4), "majority_class_f1": 0.0},
        "system": {"model_file": MODEL_PATH.name, "model_file_bytes": MODEL_PATH.stat().st_size,
                   "fit_seconds": round(fit_s, 2), "pipeline_seconds": round(pipeline_s, 1),
                   "predict_1_row_ms_median": round(float(np.median(times)), 3),
                   "predict_1_row_ms_p95": round(float(np.percentile(times, 95)), 3)},
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                        "numpy": np.__version__},
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    lab04_ref = version["baseline_logreg_test"]
    print(f"\nLab 4 reported: accuracy {lab04_ref['accuracy']}, F1 {lab04_ref['f1']}; "
          f"this run: accuracy {metrics['test']['accuracy']}, F1 {metrics['test']['f1']}")


if __name__ == "__main__":
    with open(HERE / "train_baseline.txt", "w", encoding="utf-8", newline="\n") as f:
        old, sys.stdout = sys.stdout, Tee(sys.stdout, f)
        try:
            main()
        finally:
            sys.stdout = old
