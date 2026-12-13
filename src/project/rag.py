"""RAG mínimo (CP4): recuperador léxico sin dependencias + llamada a un LLM.

En el proyecto, reemplacen el recuperador por embeddings
(p. ej., sentence-transformers + FAISS o Chroma).
"""
import json
import math
import re
import urllib.request
from collections import Counter

from . import config


def _tokenize(text: str):
    return re.findall(r"\w+", text.lower())


class Retriever:
    """Recuperador TF-IDF simple sobre documentos {"id", "text"}."""

    def __init__(self, documents):
        self.documents = documents
        self.tf = [Counter(_tokenize(d["text"])) for d in documents]
        df = Counter(t for counts in self.tf for t in counts)
        n = len(documents)
        self.idf = {t: math.log((n + 1) / (f + 1)) + 1 for t, f in df.items()}

    def search(self, query: str, k: int = 3):
        terms = _tokenize(query)
        scores = [(sum(c[t] * self.idf.get(t, 0) for t in terms), i) for i, c in enumerate(self.tf)]
        scores.sort(reverse=True)
        return [self.documents[i] for score, i in scores[:k] if score > 0]


def build_prompt(question: str, context):
    sources = "\n".join(f"[{d['id']}] {d['text']}" for d in context)
    # El prompt al modelo puede estar en el idioma de los usuarios finales
    return ("Responda solo con base en las fuentes y cite los identificadores entre corchetes. "
            "Si la información no está en las fuentes, diga que no sabe.\n\n"
            f"Fuentes:\n{sources}\n\nPregunta: {question}")


def call_llm(prompt: str) -> str:
    """Llama a un servidor compatible con la API de OpenAI (configurado en .env)."""
    if not config.LLM_API_KEY:
        return "(Configure LLM_API_KEY en .env para obtener una respuesta del modelo.)"
    request = urllib.request.Request(
        f"{config.LLM_BASE_URL}/chat/completions",
        data=json.dumps({"model": config.LLM_MODEL,
                         "messages": [{"role": "user", "content": prompt}]}).encode(),
        headers={"Authorization": f"Bearer {config.LLM_API_KEY}",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def answer(question: str, retriever: Retriever, k: int = 3):
    context = retriever.search(question, k)
    return call_llm(build_prompt(question, context)), context
