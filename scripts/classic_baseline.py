"""Classic reference without deep learning: colour histogram + logistic regression.

It is trained on the training split and evaluated twice: with the grouped split
(photos of the same plate stay together) and with a random split, to measure how much
a random split inflates the result.

Usage: python scripts/classic_baseline.py
Outputs: eval/baseline/classic_color.json and classic_color_test.csv;
         data/processed/color_classifier.npz (classifier weights, not versioned).
"""
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn: C renamed to alpha
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project.color import BINS, color_histogram  # noqa: E402
from project.evaluation import accuracy, bootstrap_ci, macro_f1  # noqa: E402
from project.labels import CLASSES  # noqa: E402

RAW = ROOT / "data" / "raw" / "Dataset PeruFoodNet"
CACHE = ROOT / "data" / "processed" / "color_hist.npy"
WEIGHTS = ROOT / "data" / "processed" / "color_classifier.npz"


def evaluate(features, rows, column):
    idx = {s: [i for i, r in enumerate(rows) if r[column] == s] for s in ("train", "validation", "test")}
    y = np.array([r["label"] for r in rows])
    scaler = StandardScaler().fit(features[idx["train"]])
    x = scaler.transform(features)
    best = None
    for c in (0.01, 0.1, 1.0):
        clf = LogisticRegression(C=c, max_iter=3000).fit(x[idx["train"]], y[idx["train"]])
        val = accuracy(clf.predict(x[idx["validation"]]).tolist(), y[idx["validation"]].tolist())
        if best is None or val > best[0]:
            best = (val, c, clf)
    val_acc, c, clf = best
    preds = clf.predict(x[idx["test"]]).tolist()
    refs = y[idx["test"]].tolist()
    hits = [p == r for p, r in zip(preds, refs)]
    return {"C": c, "validation_top1": val_acc, "test_n": len(refs), "test_top1": accuracy(preds, refs),
            "test_top1_ci95": bootstrap_ci(hits), "test_macro_f1": macro_f1(preds, refs, CLASSES)}, \
        [(rows[i]["file"], p) for i, p in zip(idx["test"], preds)], (scaler, clf)


def main():
    with (ROOT / "eval" / "split_manifest.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if CACHE.exists() and len(np.load(CACHE)) == len(rows):
        features = np.load(CACHE)
    else:
        features = np.stack([color_histogram(RAW / r["file"]) for r in rows])
        np.save(CACHE, features)

    grouped, predictions, (scaler, clf) = evaluate(features, rows, "split")
    randomized, _, _ = evaluate(features, rows, "random_split")
    np.savez(WEIGHTS, mean=scaler.mean_, scale=scaler.scale_, coef=clf.coef_, intercept=clf.intercept_,
             classes=clf.classes_)
    result = {"features": f"HSV colour histogram {BINS}, square root", "classifier": "logistic regression",
              "grouped_split": grouped, "random_split": randomized,
              "inflation_top1": randomized["test_top1"] - grouped["test_top1"]}
    out = ROOT / "eval" / "baseline" / "classic_color.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out.parent / "classic_color_test.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "prediction"])
        writer.writerows(predictions)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
