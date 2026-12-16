"""Zero-shot baseline: CLIP chooses the dish whose text prompt is most similar to the photo.

No training: the model only compares the photo with one sentence per dish
("a photo of ceviche, a type of food.").

Usage:
    python scripts/run_baseline.py --split validation          # all models and templates
    python scripts/run_baseline.py --split test --model clip_b16 --template food
Outputs: eval/baseline/<model>_<template>_<split>.json and .csv (predictions).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project.clip_features import MODELS, ClipEncoder  # noqa: E402
from project.evaluation import (accuracy, bootstrap_ci, confusion_pairs, macro_f1,  # noqa: E402
                                per_class_recall, top_k_accuracy)
from project.labels import CLASSES, DISHES, TEMPLATES, prompts  # noqa: E402

RAW = ROOT / "data" / "raw" / "Dataset PeruFoodNet"
CACHE = ROOT / "data" / "processed"
OUT = ROOT / "eval" / "baseline"


def load_split(split):
    with (ROOT / "eval" / "split_manifest.csv").open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def image_embeddings(encoder, name, rows, split):
    path = CACHE / f"emb_{name}_{split}.npy"
    if path.exists():
        emb = np.load(path)
        if len(emb) == len(rows):
            return emb
    emb = encoder.images([RAW / r["file"] for r in rows])
    np.save(path, emb)
    return emb


def summarize(ranked, refs, scores, rows):
    preds = [r[0] for r in ranked]
    hits = [p == y for p, y in zip(preds, refs)]
    return {
        "n": len(refs),
        "top1": accuracy(preds, refs),
        "top1_ci95": bootstrap_ci(hits),
        "top3": top_k_accuracy(ranked, refs, 3),
        "top5": top_k_accuracy(ranked, refs, 5),
        "macro_f1": macro_f1(preds, refs, CLASSES),
        "mean_confidence_correct": float(np.mean([s for s, h in zip(scores, hits) if h])) if any(hits) else 0.0,
        "mean_confidence_wrong": float(np.mean([s for s, h in zip(scores, hits) if not h])) if not all(hits) else 0.0,
        "confusions": [[DISHES[t], DISHES[p], n] for (t, p), n in confusion_pairs(preds, refs, top=12)],
        "recall_per_class": {DISHES[k]: v for k, v in per_class_recall(preds, refs).items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--template", choices=list(TEMPLATES))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_split(args.split)
    refs = [r["label"] for r in rows]

    for name in [args.model] if args.model else list(MODELS):
        encoder = ClipEncoder(name)
        img = image_embeddings(encoder, name, rows, args.split)
        for template in [args.template] if args.template else list(TEMPLATES):
            txt = encoder.texts(prompts(template))
            logits = encoder.logit_scale * img @ txt.T
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            order = np.argsort(-probs, axis=1)
            ranked = [[CLASSES[j] for j in row[:5]] for row in order]
            top_prob = probs[np.arange(len(rows)), order[:, 0]].tolist()
            result = {"model": MODELS[name], "template": TEMPLATES[template], "split": args.split,
                      **summarize(ranked, refs, top_prob, rows)}
            stem = f"{name}_{template}_{args.split}"
            (OUT / f"{stem}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            with (OUT / f"{stem}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["file", "label", "top1", "top2", "top3", "confidence"])
                for r, rk, p in zip(rows, ranked, top_prob):
                    writer.writerow([r["file"], r["label"], *rk[:3], round(p, 4)])
            lo, hi = result["top1_ci95"]
            print(f"{stem}: top1 {result['top1']:.3f} [{lo:.3f}; {hi:.3f}]  top3 {result['top3']:.3f}  "
                  f"top5 {result['top5']:.3f}  macroF1 {result['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
