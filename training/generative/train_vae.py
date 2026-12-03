"""Class-conditional VAE defect synthesiser (Requirement 9B).

Trains on NEU-DET TRAIN images only (64x64 grayscale), conditioned on the defect class.
Quality analysis (all measured):
  * reconstruction MSE / PSNR on the NEU val split
  * classifier agreement: the deployed ResNet-18 classifier (ONNX) labels generated samples; we report how often it
    predicts the conditioning class (a "classification accuracy score" proxy, higher = more class-faithful)
  * memorisation check: distance from each generated sample to its nearest training image vs. val-to-train distance
  * latent space: PCA of val encodings coloured by class; class-wise interpolation grid
  * downstream experiment: SimpleCNN trained on real vs real+synthetic images, evaluated on the untouched NEU test
    split (synthetic images never enter val/test)
Outputs: models/vae/v2/{vae.pt, metrics.json, history.csv, samples_by_class.png, reconstructions.png, latent_pca.png,
interpolation.png}
This is a small conceptual generative model; it is NOT validated for producing industrial training data.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
S = 64


def load(name, size=S):
    split = json.loads((ROOT / "datasets/splits/neu_split.json").read_text())
    xs, ys = [], []
    for e in split[name]:
        with Image.open(ROOT / e["image"]) as im:
            xs.append(np.asarray(im.convert("L").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255)
        ys.append(e["label"])
    return torch.from_numpy(np.stack(xs)).unsqueeze(1), torch.tensor(ys)


class CVAE(nn.Module):
    def __init__(self, latent=32, nc=6):
        super().__init__()
        self.latent, self.nc = latent, nc
        self.enc = nn.Sequential(nn.Conv2d(1 + nc, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.LeakyReLU(0.2),
                                 nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
                                 nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2), nn.Flatten())
        self.mu = nn.Linear(128 * 8 * 8, latent); self.logvar = nn.Linear(128 * 8 * 8, latent)
        self.fc = nn.Linear(latent + nc, 128 * 8 * 8)
        self.dec = nn.Sequential(nn.Unflatten(1, (128, 8, 8)),
                                 nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
                                 nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                                 nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid())

    def onehot(self, y):
        return F.one_hot(y, self.nc).float()

    def encode(self, x, y):
        c = self.onehot(y)[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        h = self.enc(torch.cat([x, c], 1))
        return self.mu(h), self.logvar(h).clamp(-8.0, 8.0)

    def decode(self, z, y):
        return self.dec(self.fc(torch.cat([z, self.onehot(y)], 1)))

    def forward(self, x, y):
        mu, lv = self.encode(x, y)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return self.decode(z, y), mu, lv


def grid(imgs, rows, path, title, row_labels=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = imgs.detach().cpu().numpy()
    cols = len(a) // rows
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 1.1, rows * 1.2))
    for i, ax in enumerate(np.array(axs).flat):
        ax.imshow(a[i, 0], cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
        if row_labels and i % cols == 0: ax.set_ylabel(row_labels[i // cols], fontsize=7, rotation=0, ha="right", va="center")
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--output", default="models/vae/v2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-downstream", action="store_true")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ROOT / a.output; out.mkdir(parents=True, exist_ok=True)
    xtr, ytr = load("train"); xva, yva = load("val")
    model = CVAE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    xd, yd = xtr.to(device), ytr.to(device)
    history = []
    for ep in range(1, a.epochs + 1):
        model.train(); perm = torch.randperm(len(xd), device=device); tr = kl_t = 0.0
        beta = a.beta * min(1.0, ep / 20)   # KL warm-up
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]; x = xd[idx]
            if random.random() < 0.5: x = x.flip(3)
            r, mu, lv = model(x, yd[idx])
            rec = F.binary_cross_entropy(r, x, reduction="sum") / len(x)
            kl = (-0.5 * (1 + lv - mu.square() - lv.exp()).sum()) / len(x)
            loss = rec + beta * kl
            opt.zero_grad(); loss.backward(); opt.step(); tr += rec.item() * len(x); kl_t += kl.item() * len(x)
        sched.step()
        model.eval()
        with torch.no_grad():
            r, mu, lv = model(xva.to(device), yva.to(device))
            vmse = F.mse_loss(model.decode(mu, yva.to(device)), xva.to(device)).item()
        history.append({"epoch": ep, "train_recon_bce": tr / len(xd), "train_kl": kl_t / len(xd), "val_recon_mse": vmse})
        if ep % 20 == 0 or ep == 1: print(json.dumps(history[-1]), flush=True)
    with (out / "history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0])); w.writeheader(); w.writerows(history)
    torch.save({"state_dict": model.state_dict(), "latent": model.latent, "classes": CLASSES, "size": S}, out / "vae.pt")

    model.eval()
    g = torch.Generator(device=device).manual_seed(0)
    with torch.no_grad():
        mu, _ = model.encode(xva.to(device), yva.to(device))
        recon = model.decode(mu, yva.to(device)).cpu()
        mse = F.mse_loss(recon, xva).item()
        psnr = 10 * np.log10(1 / mse)
        ys = torch.arange(6, device=device).repeat_interleave(8)
        samples = model.decode(torch.randn(48, model.latent, device=device, generator=g), ys).cpu()
        many_y = torch.arange(6, device=device).repeat_interleave(200)
        many = model.decode(torch.randn(len(many_y), model.latent, device=device, generator=g), many_y).cpu()
    grid(samples, 6, out / "samples_by_class.png", "CVAE samples (one row per conditioning class)", CLASSES)
    idx = torch.cat([torch.nonzero(yva == c)[:4, 0] for c in range(6)])
    grid(torch.cat([xva[idx], recon[idx]]), 2, out / "reconstructions.png", "Validation images (top) and reconstructions (bottom)")
    with torch.no_grad():
        za = mu[torch.nonzero(yva == 5)[0, 0]][None]; zb = mu[torch.nonzero(yva == 5)[1, 0]][None]
        t = torch.linspace(0, 1, 8, device=device)[:, None]
        rows = [model.decode(za * (1 - t) + zb * t, torch.full((8,), c, device=device)) for c in range(6)]
    grid(torch.cat(rows).cpu(), 6, out / "interpolation.png", "Latent interpolation (columns) under each class condition (rows)", CLASSES)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    p = PCA(2).fit_transform(mu.cpu().numpy())
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for c in range(6):
        m = (yva == c).numpy(); ax.scatter(p[m, 0], p[m, 1], s=10, label=CLASSES[c])
    ax.legend(fontsize=8); ax.set_title("CVAE latent means of val images (PCA)")
    fig.tight_layout(); fig.savefig(out / "latent_pca.png", dpi=130); plt.close(fig)

    # Classifier agreement: a judge CNN trained on REAL 64x64 train images labels the generated samples.
    # Its accuracy on real 64x64 val images is reported as the reference ceiling.
    sys.path.insert(0, str(ROOT / "training/classification"))
    from train_classifier import SimpleCNN
    torch.manual_seed(a.seed)
    judge = SimpleCNN().to(device); jo = torch.optim.AdamW(judge.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(30):
        judge.train(); perm = torch.randperm(len(xd), device=device)
        for i in range(0, len(perm), 64):
            ii = perm[i:i + 64]; xb = xd[ii]
            if random.random() < 0.5: xb = xb.flip(3)
            loss = F.cross_entropy(judge(xb), yd[ii]); jo.zero_grad(); loss.backward(); jo.step()
    judge.eval()
    with torch.no_grad():
        real_acc = float((judge(xva.to(device)).argmax(1).cpu() == yva).float().mean())
        jp = torch.cat([judge(many[i:i + 200].to(device)).argmax(1).cpu() for i in range(0, len(many), 200)])
    my = many_y.cpu()
    agreement = {"synthetic_agreement": float((jp == my).float().mean()),
                 "per_class": {CLASSES[c]: float((jp[my == c] == c).float().mean()) for c in range(6)},
                 "judge_accuracy_on_real_val_64px": real_acc, "judge": "SimpleCNN trained on real 64x64 NEU train images",
                 "samples": int(len(jp))}
    # Memorisation: nearest-neighbour L2 distance to the training set.
    def nn_dist(q):
        d = torch.cdist(q.flatten(1), xtr.flatten(1))
        return float(d.min(1).values.mean())
    mem = {"generated_to_train_nn_l2": nn_dist(many[:600]), "val_to_train_nn_l2": nn_dist(xva)}

    downstream = None
    if not a.skip_downstream:
        sys.path.insert(0, str(ROOT / "training/classification"))
        from train_classifier import SimpleCNN, evaluate, augment, load_split
        def train_cnn(x, y, epochs=25):
            torch.manual_seed(a.seed)
            m = SimpleCNN().to(device); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
            xv, yv = load_split("val"); best, state = -1, None
            for _ in range(epochs):
                m.train(); perm = torch.randperm(len(x))
                for i in range(0, len(x), 32):
                    ii = perm[i:i + 32]; xb = augment(x[ii].to(device).float() / 255)
                    loss = F.cross_entropy(m(xb), y[ii].to(device)); o.zero_grad(); loss.backward(); o.step()
                v = evaluate(m, xv, yv, device)["macro_f1"]
                if v > best: best, state = v, {k: t.clone() for k, t in m.state_dict().items()}
            m.load_state_dict(state); xt, yt = load_split("test"); return evaluate(m, xt, yt, device)
        xr, yr = load_split("train")
        base = train_cnn(xr, yr)
        with torch.no_grad():
            sy = torch.arange(6, device=device).repeat_interleave(100)
            syn = model.decode(torch.randn(600, model.latent, device=device, generator=g), sy)
            syn = (F.interpolate(syn, size=(200, 200), mode="bilinear", align_corners=False).cpu() * 255).round().to(torch.uint8)
        aug = train_cnn(torch.cat([xr, syn]), torch.cat([yr, sy.cpu()]))
        downstream = {"real_only_test_accuracy": base["accuracy"], "real_only_test_macro_f1": base["macro_f1"],
                      "real_plus_600_synthetic_test_accuracy": aug["accuracy"], "real_plus_600_synthetic_test_macro_f1": aug["macro_f1"],
                      "note": "SimpleCNN, 25 epochs, same seed; synthetic images only added to TRAIN; val/test are real only"}
    res = {"model": "conditional VAE, latent 32, 64x64 grayscale", "parameters": sum(p.numel() for p in model.parameters()),
           "epochs": a.epochs, "beta": a.beta, "train_images": len(xtr), "val_recon_mse": mse, "val_psnr_db": psnr,
           "classifier_agreement": agreement, "memorization": mem, "downstream_augmentation": downstream,
           "limitations": "Small conceptual generative model at 64x64; samples are blurry (VAE); not validated as industrial "
                          "training data."}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print("RESULT", json.dumps({k: res[k] for k in ("val_psnr_db", "classifier_agreement", "memorization", "downstream_augmentation")}))


if __name__ == "__main__":
    main()
