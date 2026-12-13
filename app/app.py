"""Interfaz de demostración (CP4/Final). Ejecutar: python app/app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gradio as gr  # noqa: E402

from project.data import SAMPLE_PATH, read_jsonl  # noqa: E402
from project.rag import Retriever, answer  # noqa: E402

retriever = Retriever(read_jsonl(SAMPLE_PATH))


def chat(question):
    response, context = answer(question, retriever)
    sources = "\n".join(f"- [{d['id']}] {d['text']}" for d in context) or "Sin fuentes relevantes."
    return response, sources


demo = gr.Interface(fn=chat, inputs=gr.Textbox(label="Pregunta"),
                    outputs=[gr.Textbox(label="Respuesta"), gr.Markdown(label="Fuentes recuperadas")],
                    title="gXX – Nombre del proyecto")

if __name__ == "__main__":
    demo.launch()
