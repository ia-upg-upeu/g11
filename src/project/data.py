"""Carga y preparación de datos (CP2). Adapten este módulo a su conjunto de datos."""
import json
import random
from pathlib import Path

SAMPLE_PATH = Path(__file__).resolve().parents[2] / "data" / "sample" / "documents.jsonl"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_dataset(examples, val=0.1, test=0.1, seed=42):
    """Divide en entrenamiento, validación y prueba de forma reproducible."""
    items = list(examples)
    random.Random(seed).shuffle(items)
    n = len(items)
    n_test, n_val = int(n * test), int(n * val)
    return items[n_test + n_val:], items[n_test:n_test + n_val], items[:n_test]
