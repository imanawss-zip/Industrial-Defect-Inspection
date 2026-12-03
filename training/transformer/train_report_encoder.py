"""Transformer encoder for industrial inspection reports (Requirement 9A).

Corpus (documented as SEMI-SYNTHETIC): one short report is generated for every NEU-DET image from its
REAL annotation (number of boxes, their position and size) combined with an appearance description.
Appearance phrases are class-specific and split into disjoint pools:
    train/val reports use phrase pool A, test reports use the held-out pool B (different wording),
so test accuracy measures generalisation to unseen phrasings, not memorisation of sentences.
Reports never contain the class name. Splits follow datasets/splits/neu_split.json (image level).

Model: word-level tokenizer -> token + position embeddings -> 2 pre-norm Transformer blocks
(4-head self-attention, d=64) -> [CLS] representation -> 6-way defect-type head.
Outputs (models/transformer/v2): encoder.pt, vocab.json, history.csv, metrics.json,
attention_example.png, embeddings_pca.png, report_examples.json, report_encoder.onnx.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
POOL_A = {
    "crazing": ["fine interconnected cracks across the surface", "a network of hairline cracks", "branched thin cracking pattern",
                "web like fissures over the strip", "mesh of shallow cracks"],
    "inclusion": ["dark embedded particles in the steel", "foreign material trapped under the surface", "isolated dark specks embedded in metal",
                  "nonmetallic particles visible in the strip", "small dark elongated spots"],
    "patches": ["large irregular dark areas", "broad uneven discolouration", "blotchy regions of altered texture",
                "wide dark stains on the strip", "extended irregular shaded zones"],
    "pitted_surface": ["many small depressions in the surface", "scattered tiny pits and cavities", "rough area covered in shallow pits",
                       "clusters of small holes", "pockmarked texture with craters"],
    "rolled-in_scale": ["oxide scale pressed into the strip", "flaky oxide fragments rolled into the metal", "embedded scale flakes from rolling",
                        "rough oxidised flakes in the surface", "scale debris pushed into the steel"],
    "scratches": ["long narrow linear marks", "straight thin grooves along the strip", "parallel abrasion lines",
                  "fine linear scoring marks", "elongated straight scuff lines"],
}
POOL_B = {  # held-out wording, used only for the test split
    "crazing": ["crack network spreading over the plate", "hairline fissures forming a web"],
    "inclusion": ["dark foreign particles trapped in the metal", "embedded dark spots of nonmetallic material"],
    "patches": ["irregular stained areas of discolouration", "large blotchy dark zones"],
    "pitted_surface": ["surface covered with small pits", "shallow cavities and tiny holes"],
    "rolled-in_scale": ["oxide flakes embedded during rolling", "pressed in scale fragments"],
    "scratches": ["thin straight scoring along the plate", "narrow parallel grooves"],
}
SEVERITY = ["minor", "moderate", "significant", "severe"]
OPENERS = ["inspection report:", "operator note:", "qc log:", "visual check:"]


def describe_boxes(xml_path: Path, rng: random.Random) -> str:
    root = ET.parse(xml_path).getroot()
    w, h = int(root.findtext("size/width")), int(root.findtext("size/height"))
    objs = root.findall("object")
    areas, parts = [], []
    for o in objs:
        b = o.find("bndbox")
        x0, y0, x1, y1 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        areas.append((x1 - x0) * (y1 - y0) / (w * h))
        cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
        vert = "top" if cy < 0.33 else "bottom" if cy > 0.66 else "middle"
        horiz = "left" if cx < 0.33 else "right" if cx > 0.66 else "centre"
        parts.append(f"{vert} {horiz}")
    cover = sum(areas)
    size = "small" if cover < 0.1 else "medium" if cover < 0.35 else "large"
    sev = SEVERITY[min(3, int(cover * 4 + len(objs) / 4))]
    region = rng.choice(parts) if parts else "centre"
    return f"{len(objs)} region{'s' if len(objs) != 1 else ''} found, {size} affected area near the {region}, severity {sev}."


def make_report(entry: dict, pool: dict, rng: random.Random) -> str:
    phrase = rng.choice(pool[entry["class"]])
    geometry = describe_boxes(ROOT / entry["annotation"], rng)
    templates = [f"{rng.choice(OPENERS)} {phrase}. {geometry}", f"{geometry} observed {phrase}.",
                 f"{rng.choice(OPENERS)} {geometry} defect shows {phrase}."]
    return rng.choice(templates)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+|\d+|[.,:]", text.lower())


class Block(nn.Module):
    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        h = self.n1(x)
        a, w = self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=True, average_attn_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.ff(self.n2(x))), w


class ReportEncoder(nn.Module):
    def __init__(self, vocab, maxlen, d=64, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Embedding(maxlen, d)
        self.blocks = nn.ModuleList([Block(d, heads, 2 * d, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(CLASSES))

    def encode(self, x):
        pad = x.eq(0)
        h = self.tok(x) + self.pos(torch.arange(x.size(1), device=x.device))
        attns = []
        for b in self.blocks:
            h, w = b(h, pad)
            attns.append(w)
        return self.norm(h[:, 0]), attns   # [CLS] token at position 0

    def forward(self, x):
        return self.head(self.encode(x)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--output", default="models/transformer/v2")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = ROOT / a.output; out.mkdir(parents=True, exist_ok=True)
    split = json.loads((ROOT / "datasets/splits/neu_split.json").read_text())
    rng = random.Random(a.seed)
    data = {}
    for name in ("train", "val", "test"):
        pool = POOL_B if name == "test" else POOL_A
        reps = 2 if name == "train" else 1
        data[name] = [(make_report(e, pool, rng), e["label"]) for e in split[name] for _ in range(reps)]
    words = sorted({t for s, _ in data["train"] for t in tokenize(s)})
    vocab = {"<pad>": 0, "<unk>": 1, "<cls>": 2, **{w: i + 3 for i, w in enumerate(words)}}
    maxlen = 1 + max(len(tokenize(s)) for d in data.values() for s, _ in d)

    def encode(s):
        ids = [2] + [vocab.get(t, 1) for t in tokenize(s)]
        return ids + [0] * (maxlen - len(ids))

    tensors = {k: (torch.tensor([encode(s) for s, _ in v]), torch.tensor([y for _, y in v])) for k, v in data.items()}
    oov = np.mean([vocab.get(t, 1) == 1 for s, _ in data["test"] for t in tokenize(s)])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ReportEncoder(len(vocab), maxlen).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    history, best = [], -1.0

    def acc(name):
        model.eval()
        x, y = tensors[name]
        with torch.no_grad():
            p = model(x.to(device)).argmax(1).cpu()
        return float((p == y).float().mean()), p

    for epoch in range(1, a.epochs + 1):
        model.train()
        x, y = tensors["train"]
        perm = torch.randperm(len(x))
        tot = 0.0
        for i in range(0, len(x), 64):
            idx = perm[i:i + 64]
            xb = x[idx].to(device)
            # token dropout augmentation: randomly replace 10% of word tokens by <unk>
            drop = (torch.rand(xb.shape, device=device) < 0.1) & (xb > 2)
            xb = xb.masked_fill(drop, 1)
            loss = nn.functional.cross_entropy(model(xb), y[idx].to(device))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        va, _ = acc("val")
        tr, _ = acc("train")
        history.append({"epoch": epoch, "train_loss": tot / len(x), "train_accuracy": tr, "val_accuracy": va})
        if va > best:
            best = va
            torch.save({"state_dict": model.state_dict(), "vocab": vocab, "maxlen": maxlen, "classes": CLASSES}, out / "encoder.pt")
        if epoch % 5 == 0 or epoch == 1:
            print(json.dumps(history[-1]), flush=True)
    with (out / "history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0])); w.writeheader(); w.writerows(history)
    model.load_state_dict(torch.load(out / "encoder.pt", weights_only=False)["state_dict"])
    test_acc, pred = acc("test")
    conf = np.zeros((6, 6), int)
    for t, p in zip(tensors["test"][1].numpy(), pred.numpy()):
        conf[t, p] += 1
    rec = np.diag(conf) / conf.sum(1).clip(1); prec = np.diag(conf) / conf.sum(0).clip(1)
    f1 = 2 * prec * rec / (prec + rec).clip(1e-12)
    # Bag-of-words baseline (logistic regression) for context.
    from sklearn.linear_model import LogisticRegression
    def bow(name):
        m = np.zeros((len(data[name]), len(vocab)))
        for i, (s, _) in enumerate(data[name]):
            for t in tokenize(s): m[i, vocab.get(t, 1)] += 1
        return m
    lr = LogisticRegression(max_iter=2000).fit(bow("train"), [y for _, y in data["train"]])
    bow_acc = float(lr.score(bow("test"), [y for _, y in data["test"]]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    model.eval()
    with torch.no_grad():
        z, attns = model.encode(tensors["test"][0].to(device))
    pts = PCA(2).fit_transform(z.cpu().numpy())
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in range(6):
        m = tensors["test"][1].numpy() == c
        ax.scatter(pts[m, 0], pts[m, 1], s=12, label=CLASSES[c])
    ax.legend(fontsize=8); ax.set_title("Report-encoder [CLS] embeddings, held-out test reports (PCA)")
    fig.tight_layout(); fig.savefig(out / "embeddings_pca.png", dpi=130); plt.close(fig)
    i = 0
    toks = ["<cls>"] + tokenize(data["test"][i][0])
    w = attns[-1][i].mean(0)[: len(toks), : len(toks)].cpu().numpy()
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(w, cmap="viridis")
    ax.set_xticks(range(len(toks)), toks, rotation=90, fontsize=7); ax.set_yticks(range(len(toks)), toks, fontsize=7)
    ax.set_title(f"Last-layer self-attention (mean of 4 heads)\ntrue={CLASSES[data['test'][i][1]]} pred={CLASSES[int(pred[i])]}")
    fig.tight_layout(); fig.savefig(out / "attention_example.png", dpi=130); plt.close(fig)
    (out / "vocab.json").write_text(json.dumps(vocab, indent=0))
    (out / "report_examples.json").write_text(json.dumps({k: [s for s, _ in v[:6]] for k, v in data.items()}, indent=1))
    res = {"model": "2-layer pre-norm Transformer encoder, d=64, 4 heads, [CLS] pooling",
           "parameters": sum(p.numel() for p in model.parameters()), "vocab_size": len(vocab), "max_len": maxlen,
           "reports": {k: len(v) for k, v in data.items()}, "best_val_accuracy": best, "test_accuracy": test_acc,
           "test_macro_f1": float(f1.mean()), "test_confusion_matrix": conf.tolist(), "test_oov_token_rate": float(oov),
           "bag_of_words_logreg_test_accuracy": bow_acc,
           "corpus_note": "Semi-synthetic: geometry sentences come from real NEU annotations; appearance phrases are "
                          "hand-written per class. Test uses held-out phrasing (pool B). Not a validated NLP model for "
                          "real operator reports."}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    try:
        model.cpu().eval()
        class Export(nn.Module):
            def __init__(s, m): super().__init__(); s.m = m
            def forward(s, x): return s.m.encode(x)[0]
        torch.onnx.export(Export(model), (tensors["test"][0][:1],), str(out / "report_encoder.onnx"), input_names=["tokens"],
                          output_names=["embedding"], opset_version=17, dynamo=False)
    except Exception as e:  # export is optional for this experiment
        print("ONNX export skipped:", e)
    print("TEST", json.dumps({k: res[k] for k in ("test_accuracy", "test_macro_f1", "bag_of_words_logreg_test_accuracy", "test_oov_token_rate")}))


if __name__ == "__main__":
    main()
