"""PlatoSeguro demo: dish recognition, live model comparison and the 40 dishes.

Runs only on this computer (http://127.0.0.1:7860); photos are not stored or sent anywhere.

Usage: python app/app.py
Needs data/processed/linear_probe_b16.npz (train_linear_probe.py) and, for the comparison,
data/processed/color_classifier.npz (classic_baseline.py).
"""
import csv
import io
import json
import os
import sys
import threading
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from project.allergens import ALLERGENS  # noqa: E402
from project.clip_features import ClipEncoder  # noqa: E402
from project.color import color_histogram  # noqa: E402
from project.labels import CLASSES, DISHES, prompts  # noqa: E402

PORT = 7860
MIN_CONFIDENCE = 0.60
MAX_BYTES = 20 * 1024 * 1024
PROCESSED = ROOT / "data" / "processed"
EVAL = ROOT / "eval"
PHOTOS = ROOT / "data" / "raw" / "Dataset PeruFoodNet"
# Photos of the test split: never used for training.
EXAMPLES = ["Ceviche/57_Ceviche.jpg", "Pulpo al Olivo/23_Pulpo_Olivo.jpg", "Ocopa/96_Ocopa.jpg",
            "Choritos a la Chalaca/36_Choritos_Chalaca.jpg", "Olluquito/76_Olluquito.jpg",
            "Ocopa/17_Ocopa.jpg"]
LOCK = threading.Lock()


def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()


class Models:
    """The three models shown in the demo, all applied to the same photo."""

    def __init__(self):
        self.probe = np.load(PROCESSED / "linear_probe_b16.npz", allow_pickle=False)
        self.color = np.load(PROCESSED / "color_classifier.npz", allow_pickle=False)
        self.encoder = ClipEncoder("clip_b16")
        self.texts = self.encoder.texts(prompts("peruvian_food"))
        self.scale = self.encoder.logit_scale

    def predict(self, image: bytes) -> dict:
        with LOCK:
            vector = self.encoder.images([io.BytesIO(image)])[0]
        hist = (color_histogram(io.BytesIO(image)) - self.color["mean"]) / self.color["scale"]
        probe = softmax(self.probe["coef"] @ vector + self.probe["intercept"])
        zero = softmax(self.scale * (self.texts @ vector))
        color = softmax(self.color["coef"] @ hist + self.color["intercept"])
        options = []
        for i in np.argsort(-probe)[:3]:
            dish = str(self.probe["classes"][i])
            usual, possible = ALLERGENS[dish]
            options.append({"dish": DISHES[dish], "confidence": float(probe[i]), "usual": usual, "possible": possible})
        compare = {key: {"dish": DISHES[str(names[p.argmax()])], "confidence": float(p.max())}
                   for key, p, names in [("color", color, self.color["classes"]), ("zero", zero, CLASSES),
                                         ("probe", probe, self.probe["classes"])]}
        return {"options": options, "sure": options[0]["confidence"] >= MIN_CONFIDENCE, "compare": compare}


def load_json(path):
    return json.loads((EVAL / path).read_text(encoding="utf-8"))


def site_data() -> dict:
    """Everything the page shows besides live predictions, read from the evaluation files."""
    with (EVAL / "split_manifest.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    color = load_json("baseline/classic_color.json")["grouped_split"]
    b32 = load_json("baseline/clip_b32_peruvian_food_test.json")
    zero = load_json("baseline/clip_b16_peruvian_food_test.json")
    probe = load_json("adjustment/linear_probe.json")["test"]
    dishes = []
    for label in CLASSES:
        mine = [r for r in rows if r["label"] == label]
        usual, possible = ALLERGENS[label]
        dishes.append({"dish": DISHES[label], "folder": label, "photos": len(mine), "usual": usual, "possible": possible,
                       "test": sum(r["split"] == "test" for r in mine),
                       "zero": zero["recall_per_class"][DISHES[label]], "probe": probe["recall_per_class"][DISHES[label]]})
    return {
        "folder": str(PHOTOS),
        "results": [{"key": "b32", "top1": b32["top1"], "top3": b32["top3"], "f1": b32["macro_f1"]},
                    {"key": "zero", "top1": zero["top1"], "top3": zero["top3"], "f1": zero["macro_f1"]},
                    {"key": "color", "top1": color["test_top1"], "top3": None, "f1": color["test_macro_f1"]},
                    {"key": "probe", "top1": probe["top1"], "top3": probe["top3"], "f1": probe["macro_f1"]}],
        "dishes": dishes,
        "examples": [{"file": f, "dish": DISHES[f.split("/")[0]]} for f in EXAMPLES],
        "test": [{"file": r["file"], "dish": DISHES[r["label"]]} for r in rows if r["split"] == "test"],
    }


@lru_cache(maxsize=256)
def thumbnail(file: str) -> bytes:
    with Image.open(PHOTOS / file) as im:
        im = im.convert("RGB")
        im.thumbnail((360, 360))
        out = io.BytesIO()
        im.save(out, "JPEG", quality=82)
    return out.getvalue()


class Handler(BaseHTTPRequestHandler):
    models, data, files = None, b"", []

    def reply(self, body: bytes, kind: str, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self.reply((ROOT / "app" / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/data":
            return self.reply(self.data, "application/json")
        kind, _, number = self.path.strip("/").partition("/")
        # Photos are requested by position in a fixed list, never by path.
        if kind in ("photo", "thumb") and number.isdigit() and int(number) < len(self.files):
            file = self.files[int(number)]
            if (PHOTOS / file).exists():
                return self.reply(thumbnail(file) if kind == "thumb" else (PHOTOS / file).read_bytes(), "image/jpeg")
        return self.reply(b"", "text/plain", 404)

    def do_POST(self):
        size = int(self.headers.get("Content-Length", 0))
        if self.path != "/predict" or not 0 < size <= MAX_BYTES:
            return self.reply(b'{"error": "Foto no v\\u00e1lida o de m\\u00e1s de 20 MB"}', "application/json", 400)
        try:
            result, status = self.models.predict(self.rfile.read(size)), 200
        except OSError:  # Pillow could not open the file
            result, status = {"error": "No pude abrir ese archivo como foto. Pruebe con JPG o PNG."}, 400
        return self.reply(json.dumps(result).encode(), "application/json", status)

    def log_message(self, *args):
        pass


def main():
    for name, script in [("linear_probe_b16.npz", "train_linear_probe.py"), ("color_classifier.npz", "classic_baseline.py")]:
        if not (PROCESSED / name).exists():
            sys.exit(f"Falta {name}: ejecute python scripts/{script}")
    print("Cargando PlatoSeguro...", flush=True)
    data = site_data()
    for item in data["examples"] + data["test"] + data["dishes"]:
        # One representative photo per dish: the first one of its folder.
        file = item.pop("file", None) or min(f"{item['folder']}/{p.name}" for p in (PHOTOS / item["folder"]).glob("*.jpg"))
        item["id"] = len(Handler.files)
        Handler.files.append(file)
        item["name"] = file.split("/")[1]
    Handler.data = json.dumps(data).encode()
    Handler.models = Models()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"Listo: {url}\nDeje esta ventana abierta. Para terminar, ciérrela.", flush=True)
    if not os.environ.get("NO_BROWSER"):
        webbrowser.open(url)
    server.serve_forever()


if __name__ == "__main__":
    main()
