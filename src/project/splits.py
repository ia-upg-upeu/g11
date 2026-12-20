"""Grouped, stratified split without external dependencies.

Near-duplicate photos share a group id; a whole group always lands in one split,
so the same photo (or an almost identical copy) never appears in training and test.
"""
import random
from collections import defaultdict

SPLITS = ("train", "validation", "test")


class UnionFind:
    """Merges items connected by near-duplicate pairs into groups."""

    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def groups(self):
        return {item: self.find(item) for item in self.parent}


def grouped_split(records, ratios=(0.70, 0.15, 0.15), seed=42):
    """Assign each record to a split.

    records: list of dicts with keys "id", "label" and "group".
    Returns {id: split}. Within each label, groups are shuffled with a fixed seed and
    the largest groups are placed first in the split that is furthest below its target.
    """
    by_label = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_label[r["label"]][r["group"]].append(r["id"])

    rng = random.Random(seed)
    assignment = {}
    for label in sorted(by_label):
        groups = list(by_label[label].values())
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)  # stable: equal sizes keep the shuffled order
        total = sum(len(g) for g in groups)
        targets = [ratio * total for ratio in ratios]
        counts = [0, 0, 0]
        for group in groups:
            deficit = [targets[i] - counts[i] for i in range(3)]
            k = max(range(3), key=lambda i: (deficit[i], -i))
            counts[k] += len(group)
            for item in group:
                assignment[item] = SPLITS[k]
    return assignment
