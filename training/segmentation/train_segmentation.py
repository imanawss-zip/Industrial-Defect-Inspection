"""Severstal binary defect-region segmentation (U-Net benchmark).

Architectures
  unet          : compact U-Net (3 levels, base 16) trained from scratch
  resnet18_unet : U-Net decoder on an ImageNet-pretrained ResNet-18 encoder

ONNX interface (both architectures):
  input  "image"  float32 [1,1,256,512] grayscale in [0,1]   (native resolution of this dataset copy)
  output "logits" float32 [1,1,256,512]                      sigmoid(logit) >= 0.5 -> defect pixel

Masks are the union of the four Severstal defect classes ("any defect"), so this is binary semantic
segmentation. Split: datasets/splits/severstal_split.json (run training/prepare_datasets.py first).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
H, W = 256, 512


def rle_decode(enc, h, w):
    m = np.zeros(h * w, dtype=np.uint8)
    if enc:
        n = np.array(enc.split(), dtype=np.int64).reshape(-1, 2)
        for s, l in n:
            m[s - 1:s - 1 + l] = 1
    return m.reshape((h, w), order="F")


def load(name):
    split = json.loads((ROOT / "datasets/splits/severstal_split.json").read_text())
    img_dir = ROOT / split["image_dir"]
    xs, ms, has = [], [], []
    for e in split[name]:
        with Image.open(img_dir / e["image"]) as im:
            g = im.convert("L")
            w, h = g.size
            if (w, h) != (W, H):
                g = g.resize((W, H), Image.Resampling.BILINEAR)
            xs.append(np.asarray(g, dtype=np.uint8))
        m = np.zeros((h, w), dtype=np.uint8)
        for _, enc in e["rle"]:
            m |= rle_decode(enc, h, w)
        if (w, h) != (W, H):
            m = np.asarray(Image.fromarray(m).resize((W, H), Image.Resampling.NEAREST))
        ms.append(m); has.append(e["has_defect"])
    return torch.from_numpy(np.stack(xs)).unsqueeze(1), torch.from_numpy(np.stack(ms)).unsqueeze(1), torch.tensor(has)


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                         nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = block(1, base), block(base, base * 2), block(base * 2, base * 4), block(base * 4, base * 8)
        self.d3, self.d2, self.d1 = block(base * 12, base * 4), block(base * 6, base * 2), block(base * 3, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2)); e4 = self.e4(F.max_pool2d(e3, 2))
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([up(e4, e3), e3], 1))
        d2 = self.d2(torch.cat([up(d3, e2), e2], 1))
        d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
        return self.out(d1)


class ResNet18UNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)          # /2, 64
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4 64, /8 128, /16 256, /32 512
        self.d4, self.d3, self.d2 = block(512 + 256, 256), block(256 + 128, 128), block(128 + 64, 64)
        self.d1, self.d0 = block(64 + 64, 32), block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        size = x.shape[-2:]
        x = (x.repeat(1, 3, 1, 1) - self.mean) / self.std
        s = self.stem(x); l1 = self.l1(self.pool(s)); l2 = self.l2(l1); l3 = self.l3(l2); l4 = self.l4(l3)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        d = self.d4(torch.cat([up(l4, l3), l3], 1))
        d = self.d3(torch.cat([up(d, l2), l2], 1))
        d = self.d2(torch.cat([up(d, l1), l1], 1))
        d = self.d1(torch.cat([up(d, s), s], 1))
        d = self.d0(F.interpolate(d, size=size, mode="bilinear", align_corners=False))
        return self.out(d)


def loss_fn(logits, t):
    bce = F.binary_cross_entropy_with_logits(logits, t, pos_weight=torch.tensor(3.0, device=t.device))
    p = torch.sigmoid(logits)
    inter = (p * t).sum((1, 2, 3)); den = p.sum((1, 2, 3)) + t.sum((1, 2, 3))
    dice = 1 - ((2 * inter + 1) / (den + 1)).mean()
    return 0.5 * bce + 0.5 * dice


@torch.no_grad()
def evaluate(model, x, m, has, device, area_threshold=0.0, bs=8):
    """Dataset-level foreground IoU/Dice + image-level reject statistics."""
    model.eval()
    inter = union = ps = ts = 0
    per_img_iou = []
    rejected = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].to(device).float() / 255
        tb = m[i:i + bs].to(device) > 0
        pb = torch.sigmoid(model(xb)) >= 0.5
        inter += (pb & tb).sum().item(); union += (pb | tb).sum().item()
        ps += pb.sum().item(); ts += tb.sum().item()
        for p, t in zip(pb, tb):
            u = (p | t).sum().item()
            if t.any():
                per_img_iou.append((p & t).sum().item() / u)
            rejected.append(p.float().mean().item() > area_threshold)
    rejected = np.array(rejected); has = has.numpy().astype(bool)
    return {"foreground_iou": inter / union if union else 1.0, "dice": 2 * inter / (ps + ts) if ps + ts else 1.0,
            "mean_iou_defect_images": float(np.mean(per_img_iou)) if per_img_iou else None,
            "false_reject_rate": float(rejected[~has].mean()) if (~has).any() else None,
            "miss_rate": float((~rejected[has]).mean()) if has.any() else None,
            "defect_free_images": int((~has).sum()), "defect_images": int(has.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="unet", choices=["unet", "resnet18_unet"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-train", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ROOT / a.output; out.mkdir(parents=True, exist_ok=True)
    t_load = time.time()
    xtr, mtr, _ = load("train"); xva, mva, hva = load("val"); xte, mte, hte = load("test")
    if a.max_train:
        xtr, mtr = xtr[:a.max_train], mtr[:a.max_train]
    print(f"loaded in {time.time()-t_load:.0f}s train={len(xtr)} val={len(xva)} test={len(xte)} device={device}", flush=True)
    model = (UNet() if a.arch == "unet" else ResNet18UNet()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * ((len(xtr) + a.batch - 1) // a.batch))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    history, best, t0 = [], -1.0, time.time()
    for epoch in range(1, a.epochs + 1):
        model.train(); perm = torch.randperm(len(xtr)); tot = 0.0
        for i in range(0, len(perm), a.batch):
            idx = perm[i:i + a.batch]
            xb = xtr[idx].to(device).float() / 255; tb = mtr[idx].to(device).float()
            if random.random() < 0.5: xb, tb = xb.flip(3), tb.flip(3)
            if random.random() < 0.5: xb, tb = xb.flip(2), tb.flip(2)
            xb = (xb * (1 + (random.random() - 0.5) * 0.3)).clamp(0, 1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(xb)
            loss = loss_fn(logits.float(), tb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(idx)
        v = evaluate(model, xva, mva, hva, device)
        row = {"epoch": epoch, "train_loss": tot / len(xtr), "val_iou": v["foreground_iou"], "val_dice": v["dice"]}
        history.append(row); print(json.dumps({k: round(x, 4) if isinstance(x, float) else x for k, x in row.items()}), flush=True)
        if v["foreground_iou"] > best:
            best = v["foreground_iou"]
            torch.save({"state_dict": model.state_dict(), "arch": a.arch, "epoch": epoch}, out / "best.pt")
    with (out / "history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0])); w.writeheader(); w.writerows(history)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True)["state_dict"])
    # Choose the image-level reject area threshold on VAL (not test): smallest threshold with val FRR <= 5%.
    best_thr = 0.0
    for thr in [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01]:
        r = evaluate(model, xva, mva, hva, device, thr)
        best_thr = thr
        if r["false_reject_rate"] is not None and r["false_reject_rate"] <= 0.05:
            break
    test = evaluate(model, xte, mte, hte, device, best_thr)
    res = {"arch": a.arch, "config": vars(a), "train_seconds": round(time.time() - t0, 1),
           "parameters": sum(p.numel() for p in model.parameters()),
           "best_epoch": int(torch.load(out / "best.pt", weights_only=True)["epoch"]),
           "reject_area_fraction_threshold": best_thr, "val": evaluate(model, xva, mva, hva, device, best_thr), "test": test,
           "note": "binary 'any defect' mask; IoU/Dice are dataset-level pixel scores on the held-out test split"}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print("TEST", json.dumps(test), flush=True)
    model.eval().cpu().float()
    torch.onnx.export(model, (torch.rand(1, 1, H, W),), str(out / "segmenter.onnx"), input_names=["image"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    import onnxruntime as ort
    s = ort.InferenceSession(str(out / "segmenter.onnx"), providers=["CPUExecutionProvider"])
    xt = (xte[:2].float() / 255).numpy()
    ref = model(torch.from_numpy(xt)).detach().numpy()
    got = np.concatenate([s.run(None, {"image": xt[i:i + 1]})[0] for i in range(2)])
    print("ONNX parity max |diff| =", float(np.abs(ref - got).max()), flush=True)


if __name__ == "__main__":
    main()
