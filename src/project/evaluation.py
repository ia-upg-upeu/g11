"""Métricas simples para la línea base y el modelo ajustado (CP2/CP3)."""


def accuracy(predictions, references):
    pairs = list(zip(predictions, references))
    return sum(p == r for p, r in pairs) / len(pairs) if pairs else 0.0


def token_f1(prediction: str, reference: str) -> float:
    """F1 por superposición de tokens (útil para respuestas en texto libre)."""
    pred, ref = prediction.lower().split(), reference.lower().split()
    common = sum(min(pred.count(t), ref.count(t)) for t in set(pred))
    if not pred or not ref or common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)
