"""Stress test of the linear probe: does it still work on photos unlike the training ones?

1. Contiguous blocks: each dish is cut into 5 blocks of consecutive photos. Each block is scored
   by a classifier that never saw it, nor any photo sharing a group with it.
2. Similarity: official test hits, split by the similarity to the closest training photo of the dish.

Usage: python scripts/check_linear_probe.py   (after train_linear_probe.py)
Output: eval/adjustment/linear_probe_check.json
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from project.clip_features import ClipEncoder  # noqa: E402
from project.evaluation import bootstrap_ci  # noqa: E402
from project.labels import CLASSES, prompts  # noqa: E402
from run_baseline import CACHE, load_split  # noqa: E402

OUT = ROOT / "eval" / "adjustment"
N_BLOCKS = 5


def main():
    config = json.loads((OUT / "linear_probe.json").read_text(encoding="utf-8"))
    rows, parts = [], []
    for split in ("train", "validation", "test"):
        rows += load_split(split)
        parts.append(np.load(CACHE / f"emb_clip_b16_{split}.npy"))
    x = np.concatenate(parts)
    y, group, split = (np.array([r[k] for r in rows]) for k in ("label", "group", "split"))
    number = np.array([int(re.match(r"\D*(\d+)", Path(r["file"]).name).group(1)) for r in rows])

    block = np.zeros(len(rows), dtype=int)
    for dish in set(y):
        idx = np.where(y == dish)[0]
        idx = idx[np.argsort(number[idx], kind="stable")]
        block[idx] = np.arange(len(idx)) * N_BLOCKS // len(idx)

    probe_hits, blocks = np.zeros(len(rows), dtype=bool), []
    for b in range(N_BLOCKS):
        test = block == b
        train = ~test & ~np.isin(group, group[test])
        model = LogisticRegression(C=config["chosen_C"], max_iter=5000, random_state=42).fit(x[train], y[train])
        probe_hits[test] = model.predict(x[test]) == y[test]
        missing = sorted(set(y) - set(y[train]))
        blocks.append({"block": b + 1, "n_train": int(train.sum()), "top1": float(probe_hits[test].mean()),
                       "dishes_without_training_photos": missing})
        print(blocks[-1], flush=True)

    texts = ClipEncoder("clip_b16").texts(prompts("peruvian_food"))
    zero_hits = np.array(CLASSES)[(x @ texts.T).argmax(axis=1)] == y

    with (OUT / "linear_probe_test.csv").open(encoding="utf-8") as f:
        official = {r["file"]: r["top1"] == r["label"] for r in csv.DictReader(f)}
    tr, te = split == "train", np.where(split == "test")[0]
    closest = np.where(y[te][:, None] == y[tr][None], x[te] @ x[tr].T, -1).max(axis=1)
    hits = np.array([official[rows[i]["file"]] for i in te])
    bins = []
    for low, high in [(-1, 0.85), (0.85, 0.90), (0.90, 1.01)]:
        k = (closest >= low) & (closest < high)
        bins.append({"similarity": [low, high], "n": int(k.sum()), "probe_top1": float(hits[k].mean()),
                     "zero_shot_top1": float(zero_hits[te][k].mean())})

    result = {"blocks": blocks, "n": len(rows), "probe_top1": float(probe_hits.mean()),
              "probe_ci95": bootstrap_ci(probe_hits.tolist(), n_samples=500),
              "zero_shot_top1_same_photos": float(zero_hits.mean()), "official_test_by_similarity": bins}
    (OUT / "linear_probe_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
