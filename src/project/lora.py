"""CLIP image encoder fine-tuned with LoRA, plus one weight vector per dish.

LoRA keeps the original weights W frozen and learns a small correction B·A next to them.
The dish vectors start as the CLIP text vectors of the 40 prompts, so before training the
model gives exactly the zero-shot baseline.
"""
import numpy as np
import torch
from torch import nn
from transformers import CLIPModel

from .clip_features import MODELS

MEAN = (0.48145466, 0.4578275, 0.40821073)  # CLIP input normalisation
STD = (0.26862954, 0.26130258, 0.27577711)
TARGETS = ("q_proj", "v_proj")  # attention layers that receive a correction


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / rank)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))  # zero: no change at the start
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale


class LoRAClassifier(nn.Module):
    """image_vectors: normalised CLIP vectors; forward: one score per dish."""

    def __init__(self, dish_vectors: np.ndarray, rank: int = 8, alpha: float = 16, name: str = "clip_b16"):
        super().__init__()
        clip = CLIPModel.from_pretrained(MODELS[name])
        self.vision, self.projection = clip.vision_model, clip.visual_projection
        self.logit_scale = clip.logit_scale.exp().item()
        self.requires_grad_(False)
        for layer in self.vision.encoder.layers:
            for target in TARGETS:
                setattr(layer.self_attn, target, LoRALinear(getattr(layer.self_attn, target), rank, alpha))
        self.dishes = nn.Parameter(torch.tensor(dish_vectors, dtype=torch.float32))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def image_vectors(self, pixels):
        """pixels: float tensor in [0, 1], N x 3 x 224 x 224."""
        pooled = self.vision(pixel_values=(pixels - self.mean) / self.std).pooler_output
        return nn.functional.normalize(self.projection(pooled).float(), dim=-1)

    def forward(self, pixels):
        return self.logit_scale * self.image_vectors(pixels) @ nn.functional.normalize(self.dishes, dim=-1).T

    def trained_state(self) -> dict:
        """Only the parameters that were trained (about 1 MB)."""
        return {k: p.detach().cpu().numpy() for k, p in self.named_parameters() if p.requires_grad}

    def load_trained_state(self, state) -> None:
        own = {k: p for k, p in self.named_parameters() if p.requires_grad}
        assert set(own) == set(state), "weights and model configuration do not match"
        with torch.no_grad():
            for k, p in own.items():
                p.copy_(torch.as_tensor(state[k]))


def augment(pixels, size: int = 224, generator=None):
    """Random crop, mirror and light changes, different for every photo of the batch.

    Imitates another framing, distance and lighting so that the model depends less on the
    table, the plate or the light of the training photos.
    """
    n, dev = len(pixels), pixels.device

    def uniform(low, high):
        return torch.rand(n, device=dev, generator=generator) * (high - low) + low

    area, ratio = uniform(0.35, 1.0), torch.exp(uniform(-0.29, 0.29))  # aspect ratio 3:4 to 4:3
    w, h = (area * ratio).sqrt().clamp(max=1), (area / ratio).sqrt().clamp(max=1)
    cx, cy = uniform(-1, 1) * (1 - w), uniform(-1, 1) * (1 - h)
    flip = torch.where(uniform(0, 1) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = w * flip, cx, h, cy
    grid = nn.functional.affine_grid(theta, (n, 3, size, size), align_corners=False)
    out = nn.functional.grid_sample(pixels, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    def factor(low, high):
        return uniform(low, high).view(n, 1, 1, 1)

    out = out * factor(0.6, 1.4)                                                       # brightness
    out = (out - out.mean((1, 2, 3), keepdim=True)) * factor(0.6, 1.4) + out.mean((1, 2, 3), keepdim=True)  # contrast
    grey = out.mean(1, keepdim=True)
    out = (out - grey) * factor(0.6, 1.4) + grey                                       # saturation
    tint = torch.rand(n, 3, 1, 1, device=dev, generator=generator) * 0.2 + 0.9         # warm or cold light
    return (out * tint).clamp(0, 1)
