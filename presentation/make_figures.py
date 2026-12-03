"""Presentation figures, generated from real data only (dark theme matching DefectScope).

  python presentation/make_figures.py   ->  presentation/assets/figs/*.png

  dataset_grid.png          real NEU-DET test images (one per class) + Severstal test images with ground-truth masks
  detection_examples.png    deployed YOLOv8n ONNX on NEU test images: ground truth (dashed) vs predictions (conf >= 0.25)
  segmentation_examples.png deployed ResNet18-U-Net ONNX on Severstal test images at the 75th/50th/25th percentile of
                            per-image IoU (representative, not cherry-picked): ground truth vs prediction
  training_curves.png       from models/*/history.csv and models/detection/yolov8n/results.csv
  confusion_matrix.png      from evaluation/cpp/cpp_evaluation.json (C++ evaluation of the deployed classifier)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation/assets/figs"
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
BG, PANEL, FG, MUTED, TEAL, CYAN, AMBER, RED = "#0B1622", "#112033", "#E6F1F7", "#8FB3C9", "#22D3C5", "#7FF7FF", "#F5B83D", "#FF5C6C"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG, "text.color": FG,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#24486A",
                     "font.family": "DejaVu Sans", "font.size": 11, "axes.titlecolor": FG, "axes.titleweight": "bold"})


def rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def overlay(img, mask, color=(255, 70, 90), alpha=0.5):
    out = img.copy().astype(np.float32)
    m = mask > 0
    out[m] = out[m] * (1 - alpha) + np.array(color, np.float32) * alpha
    return out.clip(0, 255).astype(np.uint8)


def dataset_grid():
    fig, axs = plt.subplots(1, 6, figsize=(13, 2.6))
    for ax, c in zip(axs, CLASSES):
        ax.imshow(rgb(ROOT / f"datasets/NEU-DET/validation/images/{c}/{c}_241.jpg"))
        ax.set_title(c.replace("_", " "), fontsize=13, color=CYAN)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.06, left=0.005, right=0.995, top=0.86, bottom=0.01)
    fig.savefig(OUT / "neu_grid.png", dpi=150)
    plt.close(fig)
    rows = list(csv.DictReader(open(ROOT / "datasets/Severstal-seg-test/test_list.csv")))
    picks = [r["image"] for r in rows if r["has_defect"] == "1"][:2] + [r["image"] for r in rows if r["has_defect"] == "0"][:1]
    fig, axs = plt.subplots(1, 3, figsize=(13, 2.55))
    for ax, name in zip(axs, picks):
        img = rgb(ROOT / "datasets/Severstal-seg-test/images" / name)
        m = cv2.imread(str(ROOT / "datasets/Severstal-seg-test/masks" / (Path(name).stem + ".png")), cv2.IMREAD_GRAYSCALE)
        ax.imshow(overlay(img, m, (34, 211, 197), 0.6))
        ax.set_title(("defect - ground-truth mask (teal)" if m.any() else "defect-free"), fontsize=12, color=MUTED)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.04, left=0.005, right=0.995, top=0.86, bottom=0.01)
    fig.savefig(OUT / "severstal_grid.png", dpi=150)
    plt.close(fig)


def letterbox(img, size=320):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
    return canvas, r, left, top


def detect(sess, bgr, conf=0.25, iou=0.45):
    lb, r, dx, dy = letterbox(bgr)
    x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    sc = out[4:].max(0); cl = out[4:].argmax(0); keep = sc >= conf
    b = out[:4].T[keep]; sc = sc[keep]; cl = cl[keep]
    boxes = np.stack([(b[:, 0] - b[:, 2] / 2 - dx) / r, (b[:, 1] - b[:, 3] / 2 - dy) / r, b[:, 2] / r, b[:, 3] / r], 1)
    res = []
    for c in np.unique(cl):
        m = cl == c
        idx = cv2.dnn.NMSBoxes(boxes[m].tolist(), sc[m].tolist(), conf, iou)
        for i in np.array(idx).reshape(-1):
            res.append((boxes[m][i], float(sc[m][i]), int(c)))
    return sorted(res, key=lambda t: -t[1])


def detection_examples():
    sess = ort.InferenceSession(str(ROOT / "models/deploy/detector.onnx"), providers=["CPUExecutionProvider"])
    names = ["scratches_241", "patches_241", "inclusion_270", "rolled-in_scale_241"]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.9))
    for ax, n in zip(axs, names):
        img = cv2.imread(str(ROOT / f"datasets/NEU-YOLO-split/images/test/{n}.jpg"))
        h, w = img.shape[:2]
        ax.imshow(img[:, :, ::-1]); ax.axis("off")
        for line in open(ROOT / f"datasets/NEU-YOLO-split/labels/test/{n}.txt").read().split("\n"):
            if line.strip():
                _, cx, cy, bw, bh = map(float, line.split())
                ax.add_patch(patches.Rectangle(((cx - bw / 2) * w, (cy - bh / 2) * h), bw * w, bh * h, fill=False, ec="#FFFFFF", lw=1.4, ls="--"))
        for (x, y, bw, bh), s, c in detect(sess, img):
            ax.add_patch(patches.Rectangle((x, y), bw, bh, fill=False, ec=TEAL, lw=2.2))
            ax.text(x + 2, max(y - 3, 8), f"{s:.2f}", color="#04211F", fontsize=8, weight="bold", bbox=dict(fc=TEAL, ec="none", pad=1))
        ax.set_title(n.rsplit("_", 1)[0].replace("_", " "), color=CYAN, fontsize=12)
    fig.subplots_adjust(wspace=0.05, left=0.005, right=0.995, top=0.9, bottom=0.01)
    fig.savefig(OUT / "detection_examples.png", dpi=150)
    plt.close(fig)


def segmentation_examples():
    sess = ort.InferenceSession(str(ROOT / "models/deploy/segmenter.onnx"), providers=["CPUExecutionProvider"])
    rows = [r for r in csv.DictReader(open(ROOT / "datasets/Severstal-seg-test/test_list.csv")) if r["has_defect"] == "1"]
    scored = []
    for r in rows:
        img = rgb(ROOT / "datasets/Severstal-seg-test/images" / r["image"])
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        x = cv2.resize(gray, (512, 256)).astype(np.float32)[None, None] / 255
        pred = (sess.run(None, {"image": x})[0][0, 0] >= 0).astype(np.uint8)
        pred = cv2.resize(pred, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        gt = cv2.imread(str(ROOT / "datasets/Severstal-seg-test/masks" / (Path(r["image"]).stem + ".png")), cv2.IMREAD_GRAYSCALE) > 0
        inter, union = np.logical_and(pred, gt).sum(), np.logical_or(pred, gt).sum()
        scored.append((inter / union if union else 1.0, r["image"], img, gt, pred))
    scored.sort(key=lambda t: t[0])
    n = len(scored)
    picks = [scored[int(n * q)] for q in (0.75, 0.5, 0.25)]
    fig, axs = plt.subplots(3, 2, figsize=(7.6, 5.0), gridspec_kw={"wspace": 0.03, "hspace": 0.08})
    for row, (iou, name, img, gt, pred) in enumerate(picks):
        axs[row, 0].imshow(overlay(img, gt, (34, 211, 197), 0.55)); axs[row, 0].axis("off")
        axs[row, 1].imshow(overlay(img, pred, (255, 70, 90), 0.55)); axs[row, 1].axis("off")
        axs[row, 1].text(1.01, 0.5, f"IoU {iou:.2f}", transform=axs[row, 1].transAxes, color=FG, fontsize=12, va="center", weight="bold")
    axs[0, 0].set_title("ground truth", color=TEAL, fontsize=12)
    axs[0, 1].set_title("ResNet18-U-Net prediction", color=RED, fontsize=12)
    fig.subplots_adjust(left=0.005, right=0.88, top=0.93, bottom=0.01)
    fig.savefig(OUT / "segmentation_examples.png", dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return {"defect_images": n, "percentile_ious": [round(p[0], 3) for p in picks], "images": [p[1] for p in picks]}


def read_csv(p):
    with open(ROOT / p) as f:
        return [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]


def training_curves():
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    h = read_csv("models/classification/googlenet/history.csv")
    e = [int(r["epoch"]) for r in h]
    axs[0].plot(e, [float(r["train_loss"]) for r in h], color=TEAL, lw=2, label="train loss")
    axs[0].plot(e, [float(r["val_loss"]) for r in h], color=AMBER, lw=2, label="val loss")
    axs[0].set_title("GoogLeNet classifier"); axs[0].set_xlabel("epoch"); axs[0].set_yscale("log")
    y = read_csv("models/detection/yolov8n/results.csv")
    e = [int(float(r["epoch"])) for r in y]
    axs[1].plot(e, [float(r["metrics/mAP50(B)"]) for r in y], color=TEAL, lw=2, label="val mAP@50")
    axs[1].plot(e, [float(r["metrics/mAP50-95(B)"]) for r in y], color=AMBER, lw=2, label="val mAP@50-95")
    axs[1].set_title("YOLOv8n detector"); axs[1].set_xlabel("epoch"); axs[1].set_ylim(0, 1)
    s = read_csv("models/segmentation/resnet18_unet/history.csv")
    e = [int(r["epoch"]) for r in s]
    axs[2].plot(e, [float(r["val_iou"]) for r in s], color=TEAL, lw=2, label="val IoU")
    axs[2].plot(e, [float(r["val_dice"]) for r in s], color=AMBER, lw=2, label="val Dice")
    axs[2].set_title("ResNet18-U-Net segmenter"); axs[2].set_xlabel("epoch"); axs[2].set_ylim(0, 1)
    for a in axs:
        a.grid(alpha=0.15); a.legend(fontsize=9, facecolor=PANEL, edgecolor="#24486A", labelcolor=FG)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def confusion():
    c = json.loads((ROOT / "evaluation/cpp/cpp_evaluation.json").read_text())["classification"]
    cm = np.array(c["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.6, 4.9))
    ax.imshow(cm, cmap="GnBu")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12, weight="bold",
                    color="#04211F" if cm[i, j] > cm.max() / 2 else ("#7C93A6" if cm[i, j] == 0 else "#D7263D"))
    short = ["crazing", "inclusion", "patches", "pitted", "rolled-in", "scratches"]
    ax.set_xticks(range(6), short, rotation=35, ha="right"); ax.set_yticks(range(6), short)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"GoogLeNet (C++), NEU test: {int(np.trace(cm))}/{int(cm.sum())} correct", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    dataset_grid(); detection_examples(); training_curves(); confusion()
    info = segmentation_examples()
    (OUT / "figure_provenance.json").write_text(json.dumps({"segmentation_examples": info}, indent=1))
    print("figures:", sorted(p.name for p in OUT.glob("*.png")), info)
