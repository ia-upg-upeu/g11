"""Compare the LoRA fine-tuning with the zero-shot baseline and the linear probe.

Same test photos and metrics for the three models, plus the strict checks of check_linear_probe.py.

Usage: python scripts/compare_finetuning.py final   (after train_lora.py --run final --test and block1-5)
Output: eval/finetuning/comparison.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from project.evaluation import bootstrap_ci, paired_bootstrap_diff  # noqa: E402
from project.labels import DISHES  # noqa: E402
from run_baseline import CACHE, load_split  # noqa: E402
from train_linear_probe import SEAFOOD  # noqa: E402
from train_lora import N_BLOCKS, OUT, contiguous_blocks, manifest  # noqa: E402


def predictions(path):
    with path.open(encoding="utf-8") as f:
        return {r["file"]: r for r in csv.DictReader(f)}


def paired(a, b):
    diff, ci = paired_bootstrap_diff(a.tolist(), b.tolist())
    return {"top1_difference": diff, "ci95": ci, "fixed": int((a & ~b).sum()), "broken": int((b & ~a).sum()),
            "both_wrong": int((~a & ~b).sum())}


def main():
    run = sys.argv[1]
    test = load_split("test")
    files, y = [r["file"] for r in test], np.array([r["label"] for r in test])
    tables = {"zero_shot": predictions(ROOT / "eval/baseline/clip_b16_peruvian_food_test.csv"),
              "linear_probe": predictions(ROOT / "eval/adjustment/linear_probe_test.csv"),
              "lora": predictions(OUT / f"{run}_test.csv")}
    pred = {m: np.array([t[f]["top1"] for f in files]) for m, t in tables.items()}
    hit = {m: p == y for m, p in pred.items()}
    result = {"n_test": len(files), "top1": {m: float(h.mean()) for m, h in hit.items()},
              "lora_vs_zero_shot": paired(hit["lora"], hit["zero_shot"]),
              "lora_vs_linear_probe": paired(hit["lora"], hit["linear_probe"])}
    sea = np.isin(y, list(SEAFOOD))
    result["seafood_hidden"] = {"n": int(sea.sum()), **{
        m: int((sea & ~np.isin(p, list(SEAFOOD))).sum()) for m, p in pred.items()}}

    # Test photos by similarity to the closest training photo of the same dish (original CLIP vectors)
    train = load_split("train")
    y_train = np.array([r["label"] for r in train])
    x_train, x_test = np.load(CACHE / "emb_clip_b16_train.npy"), np.load(CACHE / "emb_clip_b16_test.npy")
    closest = np.where(y[:, None] == y_train[None], x_test @ x_train.T, -1).max(axis=1)
    result["by_similarity"] = []
    for low, high in [(-1, 0.85), (0.85, 0.90), (0.90, 1.01)]:
        k = (closest >= low) & (closest < high)
        result["by_similarity"].append({"similarity": [low, high], "n": int(k.sum()),
                                        **{m: float(h[k].mean()) for m, h in hit.items()}})
    result["recall_per_dish"] = [{"dish": DISHES[d], "n": int((y == d).sum()),
                                  **{m: float(h[y == d].mean()) for m, h in hit.items()}} for d in sorted(set(y))]
    result["mistakes"] = [{"file": f, "similarity": round(float(s), 3), "zero_shot": tables["zero_shot"][f]["top1"],
                           "linear_probe": tables["linear_probe"][f]["top1"], "lora": tables["lora"][f]["top1"],
                           "confidence": float(tables["lora"][f]["confidence"])}
                          for f, s, h in zip(files, closest, hit["lora"]) if not h]

    # Strict check: five blocks of consecutive photos, each one scored without having seen it
    if all((OUT / f"block{b}.json").exists() for b in range(1, N_BLOCKS + 1)):
        rows = manifest()
        vectors = {}
        for split in ("train", "validation", "test"):
            vectors.update(zip((r["file"] for r in load_split(split)), np.load(CACHE / f"emb_clip_b16_{split}.npy")))
        x = np.stack([vectors[r["file"]] for r in rows])
        label, group = (np.array([r[k] for r in rows]) for k in ("label", "group"))
        block, c = contiguous_blocks(rows), json.loads((ROOT / "eval/adjustment/linear_probe.json").read_text())["chosen_C"]
        probe, lora, blocks = np.zeros(len(rows), bool), np.zeros(len(rows), bool), []
        for b in range(N_BLOCKS):
            out = block == b
            inside = ~out & ~np.isin(group, group[out])
            model = LogisticRegression(C=c, max_iter=5000, random_state=42).fit(x[inside], label[inside])
            probe[out] = model.predict(x[out]) == label[out]
            hits = json.loads((OUT / f"block{b + 1}.json").read_text(encoding="utf-8"))["hits"]
            lora[out] = [hits[r["file"]] for r, o in zip(rows, out) if o]
            blocks.append({"block": b + 1, "linear_probe": float(probe[out].mean()), "lora": float(lora[out].mean())})
        result["blocks"] = {"n": len(rows), "per_block": blocks, "linear_probe": float(probe.mean()),
                            "lora": float(lora.mean()), "lora_ci95": bootstrap_ci(lora.tolist(), 500),
                            "lora_vs_linear_probe": paired(lora, probe)}
    (OUT / "comparison.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("recall_per_dish", "mistakes")}, indent=1))


if __name__ == "__main__":
    main()
