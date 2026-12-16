"""Classification metrics in plain Python (no external dependencies)."""
import random
from collections import Counter


def accuracy(predictions, references):
    pairs = list(zip(predictions, references))
    return sum(p == r for p, r in pairs) / len(pairs) if pairs else 0.0


def top_k_accuracy(ranked_predictions, references, k):
    """ranked_predictions: one list of labels per example, best first."""
    pairs = list(zip(ranked_predictions, references))
    return sum(r in ranked[:k] for ranked, r in pairs) / len(pairs) if pairs else 0.0


def macro_f1(predictions, references, labels=None):
    labels = sorted(set(references) | set(predictions)) if labels is None else labels
    scores = []
    for label in labels:
        tp = sum(p == label and r == label for p, r in zip(predictions, references))
        fp = sum(p == label and r != label for p, r in zip(predictions, references))
        fn = sum(p != label and r == label for p, r in zip(predictions, references))
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(scores) / len(scores) if scores else 0.0


def per_class_recall(predictions, references):
    totals, hits = Counter(references), Counter(r for p, r in zip(predictions, references) if p == r)
    return {label: hits[label] / n for label, n in sorted(totals.items())}


def confusion_pairs(predictions, references, top=10):
    """Most frequent (true label, predicted label) mistakes."""
    errors = Counter((r, p) for p, r in zip(predictions, references) if p != r)
    return errors.most_common(top)


def bootstrap_ci(values, n_samples=2000, seed=42, alpha=0.05):
    """Percentile confidence interval of the mean of per-example values (e.g. 0/1 hits)."""
    values = list(values)
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_samples))
    low = means[int(alpha / 2 * n_samples)]
    high = means[min(n_samples - 1, int((1 - alpha / 2) * n_samples))]
    return (low, high)


def paired_bootstrap_diff(a, b, n_samples=2000, seed=42, alpha=0.05):
    """Mean difference a - b over the same examples, with a percentile interval."""
    diffs = [x - y for x, y in zip(a, b)]
    mean = sum(diffs) / len(diffs) if diffs else 0.0
    return mean, bootstrap_ci(diffs, n_samples, seed, alpha)
