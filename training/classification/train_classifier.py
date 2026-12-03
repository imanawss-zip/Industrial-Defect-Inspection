"""NEU-DET 6-class surface-defect classification (benchmark + ablation driver).

Architectures
  cnn       : 4-block CNN from scratch (optional BatchNorm) -- original project baseline
  resnet18  : torchvision ResNet-18, ImageNet-pretrained, fine-tuned
  googlenet : torchvision GoogLeNet, ImageNet-pretrained, fine-tuned

Every exported ONNX model has the SAME interface, so the C++ application can swap them:
  input  "image"  float32 [1,1,200,200], grayscale in [0,1]
  output "logits" float32 [1,6]
(ImageNet normalisation and grey->RGB replication happen inside the exported graph.)

Data: datasets/splits/neu_split.json (run training/prepare_datasets.py first).
  train -> optimisation, val -> checkpoint selection, test -> reported once at the end.

Example:
  python training/classification/train_classifier.py --arch resnet18 --epochs 25 --output models/classification/resnet18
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

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
SIZE = 200


def load_split(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    split = json.loads((ROOT / "datasets/splits/neu_split.json").read_text())
    xs, ys = [], []
    for e in split[name]:
        with Image.open(ROOT / e["image"]) as im:
            xs.append(np.asarray(im.convert("L").resize((SIZE, SIZE)), dtype=np.uint8))
        ys.append(e["label"])
    return torch.from_numpy(np.stack(xs)).unsqueeze(1), torch.tensor(ys)


class SimpleCNN(nn.Module):
    def __init__(self, bn: bool = True, dropout: float = 0.0):
        super().__init__()
        layers, c_in = [], 1
        for c in (16, 32, 64, 128):
            layers += [nn.Conv2d(c_in, c, 3, padding=1)]
            if bn:
                layers += [nn.BatchNorm2d(c)]
            layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2) if c != 128 else nn.AdaptiveAvgPool2d(1)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(128, len(CLASSES))

    def forward(self, x):
        return self.head(self.drop(self.features(x).flatten(1)))


class ImageNetWrapper(nn.Module):
    """Grey [0,1] -> normalised 3-channel input for an ImageNet backbone."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        out = self.backbone((x.repeat(1, 3, 1, 1) - self.mean) / self.std)
        return out.logits if hasattr(out, "logits") else out


def build(arch: str, bn: bool, init: str, pretrained: bool) -> nn.Module:
    if arch == "cnn":
        m = SimpleCNN(bn=bn, dropout=0.2)
        for mod in m.modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                if init == "kaiming":
                    nn.init.kaiming_normal_(mod.weight, nonlinearity="relu"); nn.init.zeros_(mod.bias)
                elif init == "xavier":
                    nn.init.xavier_uniform_(mod.weight); nn.init.zeros_(mod.bias)
                elif init == "small_normal":
                    nn.init.normal_(mod.weight, 0, 0.01); nn.init.zeros_(mod.bias)
        return m
    import torchvision
    if arch == "resnet18":
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        b = torchvision.models.resnet18(weights=w)
        b.fc = nn.Linear(b.fc.in_features, len(CLASSES))
    elif arch == "googlenet":
        w = torchvision.models.GoogLeNet_Weights.IMAGENET1K_V1 if pretrained else None
        if pretrained:   # pretrained weights require the auxiliary heads at load time; drop them afterwards
            b = torchvision.models.googlenet(weights=w)
            b.aux_logits, b.aux1, b.aux2 = False, None, None
        else:
            b = torchvision.models.googlenet(weights=None, aux_logits=False, init_weights=True)
        b.fc = nn.Linear(b.fc.in_features, len(CLASSES))
    else:
        raise ValueError(arch)
    return ImageNetWrapper(b)


def augment(x: torch.Tensor) -> torch.Tensor:
    """x: float [B,1,H,W] on device. Flips, 90-degree rotations, brightness/contrast jitter, noise."""
    b = x.shape[0]
    flip_h = torch.rand(b, device=x.device) < 0.5
    flip_v = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip_h.view(-1, 1, 1, 1), x.flip(3), x)
    x = torch.where(flip_v.view(-1, 1, 1, 1), x.flip(2), x)
    k = int(torch.randint(0, 4, (1,)))
    x = torch.rot90(x, k, (2, 3))
    contrast = 1 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.4
    bright = (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.2
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * contrast + mean + bright
    x = x + torch.randn_like(x) * 0.02
    return x.clamp(0, 1)


def metrics(conf: np.ndarray) -> dict:
    tp = np.diag(conf).astype(float)
    prec = tp / np.maximum(conf.sum(0), 1)
    rec = tp / np.maximum(conf.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return {"accuracy": float(tp.sum() / conf.sum()), "macro_precision": float(prec.mean()),
            "macro_recall": float(rec.mean()), "macro_f1": float(f1.mean()),
            "per_class": {c: {"precision": float(p), "recall": float(r), "f1": float(f)}
                          for c, p, r, f in zip(CLASSES, prec, rec, f1)},
            "confusion_matrix": conf.tolist(), "classes": CLASSES}


@torch.no_grad()
def evaluate(model, x, y, device, bs=64):
    model.eval()
    conf = np.zeros((6, 6), dtype=np.int64)
    loss_sum = 0.0
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].to(device).float() / 255
        yb = y[i:i + bs].to(device)
        logits = model(xb)
        loss_sum += nn.functional.cross_entropy(logits, yb, reduction="sum").item()
        for t, p in zip(yb.cpu().numpy(), logits.argmax(1).cpu().numpy()):
            conf[t, p] += 1
    m = metrics(conf)
    m["loss"] = loss_sum / len(x)
    return m


def plot_confusion(conf, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conf = np.array(conf)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.imshow(conf, cmap="Blues")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, conf[i, j], ha="center", va="center", color="white" if conf[i, j] > conf.max() / 2 else "black")
    ax.set_xticks(range(6), CLASSES, rotation=35, ha="right"); ax.set_yticks(range(6), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cnn", choices=["cnn", "resnet18", "googlenet"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--optimizer", default="adam", choices=["adam", "sgd", "momentum", "nesterov", "batchgd"])
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-bn", action="store_true")
    ap.add_argument("--init", default="default", choices=["default", "kaiming", "xavier", "small_normal"])
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--train-fraction", type=float, default=1.0, help="use a subset of train (overfitting study)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ROOT / a.output
    out.mkdir(parents=True, exist_ok=True)
    xtr, ytr = load_split("train"); xva, yva = load_split("val"); xte, yte = load_split("test")
    if a.train_fraction < 1:
        g = torch.Generator().manual_seed(a.seed)
        idx = torch.randperm(len(xtr), generator=g)[: int(len(xtr) * a.train_fraction)]
        xtr, ytr = xtr[idx], ytr[idx]
    print(f"device={device} train={len(xtr)} val={len(xva)} test={len(xte)} arch={a.arch}", flush=True)

    model = build(a.arch, not a.no_bn, a.init, not a.no_pretrained).to(device)
    lr = a.lr if a.lr is not None else (1e-3 if a.optimizer == "adam" else 0.1 if a.optimizer == "batchgd" else 0.01)
    params = model.parameters()
    if a.optimizer == "adam":
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=a.weight_decay)
    elif a.optimizer in ("sgd", "batchgd"):
        opt = torch.optim.SGD(params, lr=lr, weight_decay=a.weight_decay)
    elif a.optimizer == "momentum":
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=a.weight_decay)
    else:
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=a.weight_decay)
    # Batch GD = one update per epoch on the full-training-set gradient, computed by accumulating
    # micro-batch gradients (the full batch does not fit in 6 GB; BatchNorm uses micro-batch statistics).
    full_batch = a.optimizer == "batchgd"
    batch = 64 if full_batch else a.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    xtr_d, ytr_d = xtr.to(device), ytr.to(device)

    history, best, best_epoch = [], -1.0, 0
    t0 = time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr_d), device=device)
        tot, correct = 0.0, 0
        if full_batch:
            opt.zero_grad(set_to_none=True)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb = xtr_d[idx].float() / 255
            if not a.no_augment:
                xb = augment(xb)
            yb = ytr_d[idx]
            if not full_batch:
                opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = nn.functional.cross_entropy(logits, yb)
            if full_batch:
                (loss * len(idx) / len(perm)).backward()
            else:
                loss.backward(); opt.step()
            tot += loss.item() * len(idx); correct += (logits.argmax(1) == yb).sum().item()
        if full_batch:
            opt.step()
        sched.step()
        v = evaluate(model, xva, yva, device)
        row = {"epoch": epoch, "train_loss": tot / len(xtr_d), "train_accuracy": correct / len(xtr_d),
               "val_loss": v["loss"], "val_accuracy": v["accuracy"], "val_macro_f1": v["macro_f1"]}
        history.append(row)
        print(json.dumps({k: round(x, 4) if isinstance(x, float) else x for k, x in row.items()}), flush=True)
        if v["macro_f1"] > best:
            best, best_epoch = v["macro_f1"], epoch
            torch.save({"state_dict": model.state_dict(), "arch": a.arch, "classes": CLASSES, "epoch": epoch,
                        "bn": not a.no_bn}, out / "best.pt")
    train_seconds = time.time() - t0
    with (out / "history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0])); w.writeheader(); w.writerows(history)

    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True)["state_dict"])
    test = evaluate(model, xte, yte, device)
    val = evaluate(model, xva, yva, device)
    n_params = sum(p.numel() for p in model.parameters())
    result = {"arch": a.arch, "config": vars(a), "best_epoch": best_epoch, "train_seconds": round(train_seconds, 1),
              "parameters": n_params, "val": {k: val[k] for k in ("accuracy", "macro_f1")},
              "test": test, "final_train_accuracy": history[-1]["train_accuracy"],
              "generalization_gap": history[-1]["train_accuracy"] - test["accuracy"],
              "note": "test = NEU-DET 'validation' folder, never used for checkpoint selection"}
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    plot_confusion(test["confusion_matrix"], out / "confusion_matrix.png", f"{a.arch} - NEU test (acc {test['accuracy']:.3f})")
    print(f"TEST accuracy={test['accuracy']:.4f} macro_f1={test['macro_f1']:.4f} (best val epoch {best_epoch})", flush=True)

    if not a.no_export:
        model.eval().cpu()
        torch.onnx.export(model, (torch.rand(1, 1, SIZE, SIZE),), str(out / "classifier.onnx"),
                          input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False)
        (out / "classes.json").write_text(json.dumps(CLASSES, indent=2))
        import onnxruntime as ort
        s = ort.InferenceSession(str(out / "classifier.onnx"), providers=["CPUExecutionProvider"])
        xt = (xte[:16].float() / 255).numpy()
        ref = model(torch.from_numpy(xt)).detach().numpy()
        got = np.concatenate([s.run(None, {"image": xt[i:i + 1]})[0] for i in range(len(xt))])
        print("ONNX parity max |diff| =", float(np.abs(ref - got).max()), flush=True)


if __name__ == "__main__":
    main()
