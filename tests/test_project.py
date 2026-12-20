import csv
import json
from collections import defaultdict
from pathlib import Path

from project.evaluation import (accuracy, bootstrap_ci, confusion_pairs, macro_f1, paired_bootstrap_diff,
                                per_class_recall, top_k_accuracy)
from project.labels import CLASSES, DISHES, TEMPLATES, ascii_name, prompts
from project.splits import UnionFind, grouped_split

ROOT = Path(__file__).resolve().parents[1]


def test_forty_dishes_with_unique_names():
    assert len(CLASSES) == 40
    assert len(set(DISHES.values())) == 40


def test_prompts_are_plain_ascii_and_ordered():
    for template in TEMPLATES:
        texts = prompts(template)
        assert len(texts) == len(CLASSES)
        assert all(t.isascii() for t in texts)
    assert prompts("food")[CLASSES.index("Aji de Gallina")] == "a photo of aji de gallina, a type of food."
    assert ascii_name("Papa a la huancaína") == "papa a la huancaina"


def test_union_find_merges_chains():
    uf = UnionFind(range(5))
    uf.union(0, 1)
    uf.union(1, 2)
    groups = uf.groups()
    assert groups[0] == groups[2] != groups[3]


def test_grouped_split_keeps_groups_together_and_is_reproducible():
    records = [{"id": i, "label": "a" if i < 60 else "b", "group": i // 3} for i in range(120)]
    first, second = grouped_split(records), grouped_split(records)
    assert first == second
    by_group = defaultdict(set)
    for r in records:
        by_group[r["group"]].add(first[r["id"]])
    assert all(len(s) == 1 for s in by_group.values())
    train = sum(v == "train" for v in first.values())
    assert 78 <= train <= 90  # about 70 % of 120


def test_metrics():
    assert accuracy(["a", "b", "a"], ["a", "a", "a"]) == 2 / 3
    assert top_k_accuracy([["b", "a"], ["c", "b"]], ["a", "a"], 2) == 0.5
    assert macro_f1(["a", "a"], ["a", "b"], ["a", "b"]) == (2 / 3 + 0) / 2
    assert per_class_recall(["a", "a"], ["a", "b"]) == {"a": 1.0, "b": 0.0}
    assert confusion_pairs(["a", "a", "b"], ["b", "b", "b"]) == [(("b", "a"), 2)]
    low, high = bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1], n_samples=500)
    assert 0 <= low <= 0.75 <= high <= 1
    diff, (lo, hi) = paired_bootstrap_diff([1, 1, 1, 0], [0, 1, 0, 0], n_samples=500)
    assert diff == 0.5 and lo <= diff <= hi


def test_published_split_has_no_group_across_splits():
    with (ROOT / "eval" / "split_manifest.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4000
    splits_per_group = defaultdict(set)
    for r in rows:
        splits_per_group[(r["label"], r["group"])].add(r["split"])
    assert all(len(s) == 1 for s in splits_per_group.values())
    report = json.loads((ROOT / "eval" / "data_report.json").read_text(encoding="utf-8"))
    for split, n in report["split_counts"].items():
        assert sum(r["split"] == split for r in rows) == n


def test_every_dish_has_an_allergen_entry():
    from project.allergens import ALLERGENS
    from project.labels import DISHES
    assert set(ALLERGENS) == set(DISHES)
    assert all(not set(usual) & set(possible) for usual, possible in ALLERGENS.values())
