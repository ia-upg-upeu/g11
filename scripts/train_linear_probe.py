"""First adjustment: linear classifier on top of frozen CLIP ViT-B/16 image features.

CLIP is not modified. A logistic regression learns to map its image vectors to the 40 dishes
using the training photos only. The regularisation strength C is chosen on validation and the
test photos are scored once, with the same metrics as the zero-shot baseline.

Usage: python scripts/train_linear_probe.py
Outputs: eval/adjustment/linear_probe.json and linear_probe_test.csv;
         data/processed/linear_probe_b16.npz (classifier weights, not versioned).
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from project.clip_features import MODELS, ClipEncoder  # noqa: E402
from project.evaluation import paired_bootstrap_diff  # noqa: E402
from run_baseline import CACHE, image_embeddings, load_split, summarize  # noqa: E402

NAME = "clip_b16"
SEED = 42
C_GRID = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
# Dishes that always contain fish or seafood: predicting any other dish hides the allergen.
SEAFOOD = {"Ceviche", "Arroz con Mariscos", "Chicharron de Mariscos", "Choritos a la Chalaca", "Pulpo al Olivo"}
OUT = ROOT / "eval" / "adjustment"
BASELINE = ROOT / "eval" / "baseline"


def read_hits(path, column, labels):
    with path.open(encoding="utf-8") as f:
        return {r["file"]: r[column] == labels[r["file"]] for r in csv.DictReader(f)}


def seafood_hidden(predictions, labels):
    """Seafood photos whose predicted dish is not a seafood dish."""
    return sum(y in SEAFOOD and p not in SEAFOOD for p, y in zip(predictions, labels))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    encoder = ClipEncoder(NAME)
    rows = {s: load_split(s) for s in ("train", "validation", "test")}
    x = {s: image_embeddings(encoder, NAME, r, s) for s, r in rows.items()}
    y = {s: [r["label"] for r in rs] for s, rs in rows.items()}
    feature_seconds = time.time() - start

    start, sweep, models = time.time(), [], {}
    for c in C_GRID:
        models[c] = LogisticRegression(C=c, max_iter=5000, random_state=SEED).fit(x["train"], y["train"])
        sweep.append({"C": c, "train_top1": models[c].score(x["train"], y["train"]),
                      "validation_top1": models[c].score(x["validation"], y["validation"])})
        print(sweep[-1])
    best = max(sweep, key=lambda r: r["validation_top1"])  # ties: smallest C
    model = models[best["C"]]
    fit_seconds = time.time() - start

    probs = model.predict_proba(x["test"])
    order = np.argsort(-probs, axis=1)
    ranked = [[str(model.classes_[j]) for j in row[:5]] for row in order]
    confidence = probs[np.arange(len(probs)), order[:, 0]].tolist()
    result = {"model": MODELS[NAME], "method": "logistic regression on frozen image features",
              "seed": SEED, "n_train": len(y["train"]), "n_validation": len(y["validation"]),
              "trained_parameters": int(model.coef_.size + model.intercept_.size),
              "chosen_C": best["C"], "sweep": sweep,
              "feature_seconds": round(feature_seconds, 1), "fit_seconds": round(fit_seconds, 1),
              "test": summarize(ranked, y["test"], confidence, rows["test"])}

    files = [r["file"] for r in rows["test"]]
    hits = {f: rk[0] == label for f, rk, label in zip(files, ranked, y["test"])}
    for key, path, column in [("vs_zero_shot", "clip_b16_peruvian_food_test.csv", "top1"),
                              ("vs_classic_color", "classic_color_test.csv", "prediction")]:
        other = read_hits(BASELINE / path, column, dict(zip(files, y["test"])))
        assert set(other) == set(files), "both models must use the same test photos"
        diff, ci = paired_bootstrap_diff([hits[f] for f in files], [other[f] for f in files])
        result[key] = {"top1_difference": diff, "ci95": ci,
                       "fixed": sum(hits[f] and not other[f] for f in files),
                       "broken": sum(other[f] and not hits[f] for f in files),
                       "both_wrong": sum(not hits[f] and not other[f] for f in files)}

    with (BASELINE / "clip_b16_peruvian_food_test.csv").open(encoding="utf-8") as f:
        zero_shot = {r["file"]: r["top1"] for r in csv.DictReader(f)}
    result["seafood_hidden"] = {"n": sum(label in SEAFOOD for label in y["test"]),
                                "zero_shot": seafood_hidden([zero_shot[f] for f in files], y["test"]),
                                "linear_probe": seafood_hidden([rk[0] for rk in ranked], y["test"])}

    (OUT / "linear_probe.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT / "linear_probe_test.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "top1", "top2", "top3", "confidence"])
        for file, label, rk, p in zip(files, y["test"], ranked, confidence):
            writer.writerow([file, label, *rk[:3], round(p, 4)])
    np.savez(CACHE / "linear_probe_b16.npz", coef=model.coef_, intercept=model.intercept_, classes=model.classes_)
    print(json.dumps({k: v for k, v in result.items() if k != "sweep"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
