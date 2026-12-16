"""Check the images, group photos of the same plate and build a split without leakage.

Steps
1. Open every image, record size and SHA-256 (exact duplicates).
2. Compute CLIP ViT-B/32 image embeddings.
3. Group photos of the same plate (photo session): within a dish, consecutive file
   numbers whose cosine similarity is >= --adjacent, plus any pair >= --near.
4. Split by group: 70 % train, 15 % validation, 15 % test (seed 42).
5. Compare with a random split: how many test photos have an almost identical
   photo of the same dish in training.

Outputs: eval/split_manifest.csv, eval/data_report.json and data/processed/ (cache).
Usage: python scripts/prepare_data.py
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project.labels import CLASSES  # noqa: E402
from project.splits import SPLITS, UnionFind, grouped_split  # noqa: E402

RAW = ROOT / "data" / "raw" / "Dataset PeruFoodNet"
PROCESSED = ROOT / "data" / "processed"


def file_number(name: str) -> int:
    return int(name.split("_")[0])


def inspect_images():
    rows = []
    for label in CLASSES:
        paths = sorted((RAW / label).glob("*.jpg"), key=lambda p: file_number(p.name))
        for p in paths:
            data = p.read_bytes()
            with Image.open(p) as im:
                im.load()
                width, height, mode = im.width, im.height, im.mode
            rows.append({"file": f"{label}/{p.name}", "label": label, "number": file_number(p.name),
                         "sha256": hashlib.sha256(data).hexdigest(), "width": width, "height": height, "mode": mode})
    return rows


def embeddings(rows):
    cache = PROCESSED / "embeddings_clip_b32.npy"
    files = PROCESSED / "embeddings_clip_b32.files.json"
    names = [r["file"] for r in rows]
    if cache.exists() and files.exists() and json.loads(files.read_text(encoding="utf-8")) == names:
        return np.load(cache)
    from project.clip_features import ClipEncoder
    emb = ClipEncoder("clip_b32").images([RAW / n for n in names])
    np.save(cache, emb)
    files.write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    return emb


def leakage(rows, split, sim, thresholds=(0.95, 0.93, 0.90)):
    """Share of test photos whose most similar training photo of the same dish reaches each threshold."""
    by_label = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        by_label[r["label"]][split[i]].append(i)
    best = []
    for label, parts in by_label.items():
        if parts["test"] and parts["train"]:
            best.extend(sim[np.ix_(parts["test"], parts["train"])].max(axis=1).tolist())
    return {f">={t}": round(sum(b >= t for b in best) / len(best), 4) for t in thresholds}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adjacent", type=float, default=0.88)
    parser.add_argument("--near", type=float, default=0.93)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    PROCESSED.mkdir(parents=True, exist_ok=True)

    rows = inspect_images()
    exact = Counter(r["sha256"] for r in rows)
    sim = embeddings(rows)
    sim = sim @ sim.T

    uf = UnionFind(range(len(rows)))
    by_label = defaultdict(list)
    for i, r in enumerate(rows):
        by_label[r["label"]].append(i)
    adjacent_links = near_links = 0
    for label, ids in by_label.items():
        for a, b in zip(ids, ids[1:]):
            if sim[a, b] >= args.adjacent:
                uf.union(a, b)
                adjacent_links += 1
        sub = sim[np.ix_(ids, ids)]
        for x, y in zip(*np.where(np.triu(sub >= args.near, 1))):
            uf.union(ids[x], ids[y])
            near_links += 1
    groups = uf.groups()

    records = [{"id": i, "label": r["label"], "group": groups[i]} for i, r in enumerate(rows)]
    split = grouped_split(records, seed=args.seed)

    rng = random.Random(args.seed)
    random_split = {}
    for label, ids in by_label.items():
        shuffled = ids[:]
        rng.shuffle(shuffled)
        n_train, n_val = round(0.70 * len(ids)), round(0.15 * len(ids))
        for k, i in enumerate(shuffled):
            random_split[i] = "train" if k < n_train else "validation" if k < n_train + n_val else "test"

    with (ROOT / "eval" / "split_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "group", "split", "random_split"])
        for i, r in enumerate(rows):
            writer.writerow([r["file"], r["label"], groups[i], split[i], random_split[i]])

    sizes = Counter(groups.values())
    counts = {s: sum(v == s for v in split.values()) for s in SPLITS}
    per_class = {label: {s: sum(split[i] == s for i in ids) for s in SPLITS} for label, ids in by_label.items()}
    short_side = sorted(min(r["width"], r["height"]) for r in rows)
    report = {
        "images": len(rows),
        "classes": len(by_label),
        "images_per_class": sorted(Counter(r["label"] for r in rows).values())[0],
        "color_modes": dict(Counter(r["mode"] for r in rows)),
        "short_side_px": {"min": short_side[0], "median": short_side[len(short_side) // 2], "max": short_side[-1],
                          "below_224": sum(s < 224 for s in short_side)},
        "exact_duplicate_groups": sum(c > 1 for c in exact.values()),
        "grouping": {"adjacent_threshold": args.adjacent, "near_threshold": args.near,
                     "adjacent_links": adjacent_links, "near_links": int(near_links),
                     "groups": len(sizes), "single_photo_groups": sum(n == 1 for n in sizes.values()),
                     "largest_group": max(sizes.values()),
                     "median_largest_group_per_class": int(np.median([max(Counter(groups[i] for i in ids).values())
                                                                      for ids in by_label.values()]))},
        "split_counts": counts,
        "min_per_class": {s: min(v[s] for v in per_class.values()) for s in SPLITS},
        "max_per_class": {s: max(v[s] for v in per_class.values()) for s in SPLITS},
        "per_class": per_class,
        "leakage_test_vs_train": {"grouped_split": leakage(rows, split, sim),
                                  "random_split": leakage(rows, random_split, sim)},
    }
    (ROOT / "eval" / "data_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_class"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
