"""CLIP image and text embeddings (requires torch, transformers, numpy and Pillow)."""
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODELS = {
    "clip_b32": "openai/clip-vit-base-patch32",
    "clip_b16": "openai/clip-vit-base-patch16",
}


class ClipEncoder:
    def __init__(self, name: str, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = CLIPModel.from_pretrained(MODELS[name], dtype=dtype).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(MODELS[name])
        self.dtype = dtype

    @torch.no_grad()
    def images(self, paths, batch_size: int = 64) -> np.ndarray:
        """L2-normalised image embeddings, one row per path."""
        out = []
        for i in range(0, len(paths), batch_size):
            batch = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            feats = self.model.get_image_features(pixel_values=inputs["pixel_values"].to(self.dtype))
            feats = getattr(feats, "pooler_output", feats)
            out.append(torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def texts(self, prompts) -> np.ndarray:
        inputs = self.processor(text=list(prompts), return_tensors="pt", padding=True).to(self.device)
        feats = self.model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        feats = getattr(feats, "pooler_output", feats)
        return torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy()

    @property
    def logit_scale(self) -> float:
        return float(self.model.logit_scale.exp())
