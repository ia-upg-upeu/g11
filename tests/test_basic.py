from project.data import SAMPLE_PATH, read_jsonl, split_dataset
from project.evaluation import accuracy, token_f1
from project.rag import Retriever, build_prompt


def test_split_is_reproducible():
    a = split_dataset(range(100))
    b = split_dataset(range(100))
    assert a == b and sum(len(x) for x in a) == 100


def test_retriever_finds_document():
    docs = read_jsonl(SAMPLE_PATH)
    top = Retriever(docs).search("¿Qué incluye una anamnesis?", k=1)
    assert top and top[0]["id"] == "doc2"


def test_prompt_cites_sources():
    prompt = build_prompt("¿Qué es LoRA?", [{"id": "doc3", "text": "LoRA ..."}])
    assert "[doc3]" in prompt


def test_metrics():
    assert accuracy([1, 0, 1], [1, 1, 1]) == 2 / 3
    assert token_f1("el gato negro", "el gato") > 0.7
