"""Paired comparison on the same test photos: CLIP zero-shot vs. colour histogram.

Usage: python scripts/compare_baselines.py
Output: eval/baseline/comparison_test.json
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project.evaluation import paired_bootstrap_diff  # noqa: E402

BASE = ROOT / "eval" / "baseline"
CHOSEN = "clip_b16_peruvian_food_test"


def read(name):
    with (BASE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    clip = {r["file"]: r for r in read(f"{CHOSEN}.csv")}
    classic = {r["file"]: r["prediction"] for r in read("classic_color_test.csv")}
    files = sorted(clip)
    assert set(files) == set(classic), "both baselines must use the same test photos"
    clip_hits = [clip[f]["top1"] == clip[f]["label"] for f in files]
    classic_hits = [classic[f] == clip[f]["label"] for f in files]
    diff, ci = paired_bootstrap_diff(clip_hits, classic_hits)
    both_wrong = sum(not a and not b for a, b in zip(clip_hits, classic_hits)) / len(files)
    result = {"n": len(files), "clip_minus_classic_top1": diff, "ci95": ci,
              "clip_right_classic_wrong": sum(a and not b for a, b in zip(clip_hits, classic_hits)),
              "classic_right_clip_wrong": sum(b and not a for a, b in zip(clip_hits, classic_hits)),
              "both_wrong_share": both_wrong}
    (BASE / "comparison_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
