"""CP3 improvement: fine-tune the CLIP ViT-B/16 image encoder with LoRA.

Every run logs the training and validation curves. The configuration is chosen on validation;
the test photos are only scored with --test.

Usage:
    python scripts/train_lora.py --run aug_lr2e-4                  # validation only
    python scripts/train_lora.py --run aug_lr2e-4 --no-augment
    python scripts/train_lora.py --run final --test --save         # chosen configuration
    python scripts/train_lora.py --run block1 --block 1            # strict check, blocks 1 to 5
Outputs: eval/finetuning/<run>.json (and <run>_test.csv); data/processed/lora_b16.npz with --save.
"""
import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from project.clip_features import MODELS, ClipEncoder  # noqa: E402
from project.labels import CLASSES, prompts  # noqa: E402
from project.lora import LoRAClassifier, augment  # noqa: E402
from run_baseline import RAW, summarize  # noqa: E402

CACHE = ROOT / "data" / "processed"
OUT = ROOT / "eval" / "finetuning"
N_BLOCKS = 5


def manifest():
    with (ROOT / "eval" / "split_manifest.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cached_photos(rows, side):
    """All photos as uint8 squares: CLIP's own resize and centre crop, at the given side."""
    path = CACHE / f"photos_{side}.npy"
    if not path.exists():
        processor = CLIPProcessor.from_pretrained(MODELS["clip_b16"]).image_processor

        def load(row):
            with Image.open(RAW / row["file"]) as im:
                out = processor(images=im.convert("RGB"), size={"shortest_edge": side}, return_tensors="np",
                                crop_size={"height": side, "width": side}, do_rescale=False, do_normalize=False)
            return out["pixel_values"][0].transpose(1, 2, 0).astype(np.uint8)

        with ThreadPoolExecutor(8) as pool:
            np.save(path, np.stack(list(pool.map(load, rows))))
    return np.load(path, mmap_mode="r")


def contiguous_blocks(rows):
    """Block 0-4 of each photo: consecutive photos of each dish (same as check_linear_probe.py)."""
    number = [int(re.match(r"\D*(\d+)", Path(r["file"]).name).group(1)) for r in rows]
    block = np.zeros(len(rows), dtype=int)
    for dish in CLASSES:
        idx = sorted((i for i, r in enumerate(rows) if r["label"] == dish), key=lambda i: number[i])
        block[idx] = np.arange(len(idx)) * N_BLOCKS // len(idx)
    return block


def to_pixels(photos, idx):
    return torch.from_numpy(photos[np.sort(idx)]).cuda().permute(0, 3, 1, 2).float() / 255


@torch.no_grad()
def probabilities(model, photos, idx):
    model.eval()
    out = []
    for i in range(0, len(idx), 128):
        with torch.autocast("cuda", torch.float16):
            out.append(model(to_pixels(photos, idx[i:i + 128])).float().softmax(-1).cpu())
    return torch.cat(out).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--block", type=int, choices=range(1, N_BLOCKS + 1))
    p.add_argument("--test", action="store_true")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows = manifest()
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    split = np.array([r["split"] for r in rows])
    if args.block:
        held_out = contiguous_blocks(rows) == args.block - 1
        group = np.array([r["group"] for r in rows])
        train = np.where(~held_out & ~np.isin(group, group[held_out]))[0]
        check = np.where(held_out)[0]
    else:
        train, check = np.where(split == "train")[0], np.where(split == "validation")[0]

    wide, plain = cached_photos(rows, 288), cached_photos(rows, 224)
    source = plain if args.no_augment else wide
    encoder = ClipEncoder("clip_b16")
    texts = encoder.texts(prompts("peruvian_food"))
    del encoder
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = LoRAClassifier(texts, args.rank, args.alpha).cuda()
    params = [q for q in model.parameters() if q.requires_grad]
    steps = args.epochs * (len(train) // args.batch)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    warmup = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, 0.5 * (1 + np.cos(np.pi * s / steps))))
    scaler = torch.amp.GradScaler("cuda")

    def evaluate(idx):
        prob = probabilities(model, plain, idx)
        return {"top1": float((prob.argmax(1) == y[idx]).mean()),
                "loss": float(-np.log(np.clip(prob[np.arange(len(idx)), y[idx]], 1e-9, 1)).mean())}, prob

    start_metrics, _ = evaluate(check)
    history = [{"epoch": 0, "check_top1": start_metrics["top1"], "check_loss": start_metrics["loss"]}]
    print(history[-1], flush=True)
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order, loss_sum, hits, seen = rng.permutation(train), 0.0, 0, 0
        for i in range(0, len(order) - args.batch + 1, args.batch):
            idx = np.sort(order[i:i + args.batch])
            pixels, target = to_pixels(source, idx), torch.from_numpy(y[idx]).cuda()
            if not args.no_augment:
                pixels = augment(pixels)
            with torch.autocast("cuda", torch.float16):
                logits = model(pixels).float()
            loss = torch.nn.functional.cross_entropy(logits, target)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            loss_sum += loss.item() * len(idx)
            hits += (logits.argmax(1) == target).sum().item()
            seen += len(idx)
        metrics, prob = evaluate(check)
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "train_top1": hits / seen,
                        "check_top1": metrics["top1"], "check_loss": metrics["loss"],
                        "seconds": round(time.time() - start, 1)})
        print(history[-1], flush=True)

    result = {"run": args.run, "config": {**{k: v for k, v in vars(args).items() if k not in ("run", "test", "save")},
                                          "augment": not args.no_augment, "targets": "q_proj, v_proj (12 layers)"},
              "trained_parameters": sum(q.numel() for q in params), "n_train": len(train), "n_check": len(check),
              "check_set": f"block {args.block}" if args.block else "validation",
              "train_seconds": round(time.time() - start, 1),
              "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
              "gpu": torch.cuda.get_device_name(), "history": history}
    if args.block:
        result["hits"] = {rows[i]["file"]: bool(h) for i, h in zip(check, prob.argmax(1) == y[check])}
    if args.test:
        test = np.where(split == "test")[0]
        prob = probabilities(model, plain, test)
        ranked = [[CLASSES[j] for j in r[:5]] for r in np.argsort(-prob, axis=1)]
        confidence = prob.max(axis=1).tolist()
        test_rows = [rows[i] for i in test]
        result["test"] = summarize(ranked, [r["label"] for r in test_rows], confidence, test_rows)
        with (OUT / f"{args.run}_test.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["file", "label", "top1", "top2", "top3", "confidence"])
            for r, rk, c in zip(test_rows, ranked, confidence):
                writer.writerow([r["file"], r["label"], *rk[:3], round(c, 4)])
        print({k: result["test"][k] for k in ("top1", "top3", "top5", "macro_f1")})
    if args.save:
        np.savez(CACHE / "lora_b16.npz", rank=args.rank, alpha=args.alpha, **model.trained_state())
    (OUT / f"{args.run}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
