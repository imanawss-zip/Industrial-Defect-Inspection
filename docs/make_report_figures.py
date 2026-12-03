"""Collect / generate every figure used in the project report into docs/report_figures/.

New print-friendly figures are generated from real data only:
  architecture.png, dataflow.png      drawn from the actual module structure (src/, include/idi/)
  dataset_samples.png                 NEU-DET test images (one per class)
  annotation_examples.png             NEU VOC boxes + Severstal RLE mask decoded from the split files
  class_distribution.png, split_chart.png   from datasets/splits/dataset_stats.json
  yolov8n_training.png                from models/detection/yolov8n/results.csv
  segmentation_examples.png           deployed ResNet18-U-Net ONNX at 75/50/25th percentile per-image IoU
  exported_report.png                 page 1 of the PDF exported by the Qt application (capture mode)
Existing figures from evaluation/figures, experiments/fundamentals, presentation/assets are copied unchanged.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/report_figures"
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
NAVY, CYAN, YELLOW, GREY = "#0B2E6B", "#0A8FC4", "#E0A800", "#5B6B7F"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100, "savefig.dpi": 220})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def box(ax, x, y, w, h, title, sub="", fc="#EAF2FB", ec=NAVY, tc=NAVY, fs=9.5):
    ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h * (0.64 if sub else 0.5), title, ha="center", va="center", fontsize=fs, weight="bold", color=tc)
    if sub:
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=7.6, color=GREY)


def arrow(ax, x1, y1, x2, y2, c=CYAN):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6))


def architecture():
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.set_xlim(0, 11.4); ax.set_ylim(0, 5.6); ax.axis("off")
    ax.text(0.05, 5.4, "ONLINE: C++17 application (inspection_core library + Qt 6 GUI)", fontsize=10, weight="bold", color=NAVY)
    specs = [("Industrial\nimage", "cv::imread", 1.35), ("Preprocessing", "OpenCV letterbox,\ngrey, resize", 1.6), (None, None, 2.25),
             ("ONNX Runtime\nC++", "OnnxModel\nsessions (CPU)", 1.55), ("Qt 6\ndashboard", "MainWindow,\n7 pages", 1.45),
             ("Report", "JSON / CSV /\nPDF + history", 1.45)]
    x, y, h, gap = 0.05, 3.25, 1.45, 0.3
    centers = []
    for t, sub, w in specs:
        if t is None:
            ax.add_patch(patches.FancyBboxPatch((x, 2.85), w, 2.25, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=NAVY, lw=1.4))
            ax.text(x + w / 2, 4.88, "AI models (ONNX)", ha="center", fontsize=9, weight="bold", color=NAVY)
            for i, (tt, ss) in enumerate([("Classification", "GoogLeNet 1x1x200x200"), ("Detection", "YOLOv8n 1x3x320x320"),
                                          ("Segmentation", "ResNet18-U-Net 1x1x256x512")]):
                yy = 4.1 - i * 0.6
                ax.add_patch(patches.FancyBboxPatch((x + 0.08, yy), w - 0.16, 0.52, boxstyle="round,pad=0.01,rounding_size=0.06",
                                                    fc="#DFF3FB", ec=CYAN, lw=1.2))
                ax.text(x + w / 2, yy + 0.34, tt, ha="center", fontsize=8.3, weight="bold", color=NAVY)
                ax.text(x + w / 2, yy + 0.13, ss, ha="center", fontsize=6.8, color=GREY)
        else:
            ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#EAF2FB", ec=NAVY, lw=1.4))
            ax.text(x + w / 2, y + h * 0.68, t, ha="center", va="center", fontsize=8.8, weight="bold", color=NAVY)
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=7.2, color=GREY)
        centers.append((x, w))
        x += w + gap
    for (x0, w0), (x1, _) in zip(centers, centers[1:]):
        arrow(ax, x0 + w0 + 0.02, y + h / 2, x1 - 0.02, y + h / 2)
    ox, ow = centers[3]
    box(ax, ox, 2.2, 3.3, 0.7, "InspectionPipeline::decide()", "PASS / REVIEW / FAIL policy (app_config.yaml)", fc="#FFF6D6", ec=YELLOW)
    arrow(ax, ox + 0.5, y, ox + 0.5, 2.9)
    ax.plot([0.05, 11.35], [1.95, 1.95], color="#C9D8EA", lw=1, ls="--")
    ax.text(0.05, 1.7, "OFFLINE: Python 3.12 + PyTorch (CUDA, RTX 4050 6 GB)", fontsize=10, weight="bold", color=NAVY)
    off = [("prepare_datasets.py", "splits, duplicate checks"), ("train_*.py", "CNN / ResNet / GoogLeNet,\nYOLO, U-Net"),
           ("ONNX export", "+ parity check"), ("select_and_deploy.py", "validation-only selection"), ("models/deploy/", "*.onnx + manifest")]
    w, gap = 2.05, 0.27
    for i, (t, sub) in enumerate(off):
        xx = 0.05 + i * (w + gap)
        box(ax, xx, 0.2, w, 1.15, t, sub, fc="#F3F6FA", ec=GREY, fs=8.4)
        if i < 4:
            arrow(ax, xx + w + 0.02, 0.78, xx + w + gap - 0.02, 0.78, GREY)
    ax.text(11.35, 1.7, "models/deploy/*.onnx are loaded by OnnxModel at start-up", ha="right", fontsize=8, color=GREY, style="italic")
    save(fig, "architecture.png")


def dataflow():
    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.set_xlim(0, 10.1); ax.set_ylim(0, 2.5); ax.axis("off")
    steps = [("Select\nimage", "QFileDialog"), ("Run\ninspection", "QtConcurrent::run"), ("Detect,\nclassify,\nsegment", "inspection_core"),
             ("Decide\nverdict", "policy thresholds"), ("Render\nand save", "annotated PNG"), ("History\nand report", "JSONL / PDF")]
    w, gap = 1.45, 0.255
    for i, (t_, s_) in enumerate(steps):
        x = 0.05 + i * (w + gap)
        ax.add_patch(patches.FancyBboxPatch((x, 0.55), w, 1.6, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#EAF2FB", ec=NAVY, lw=1.4))
        ax.text(x + w / 2, 1.55, t_, ha="center", va="center", fontsize=9, weight="bold", color=NAVY)
        ax.text(x + w / 2, 0.8, s_, ha="center", va="center", fontsize=7.4, color=GREY)
        if i < 5:
            arrow(ax, x + w + 0.02, 1.35, x + w + gap - 0.02, 1.35)
    ax.text(5, 0.18, "Every step runs in C++; Python is never invoked at inspection time.", ha="center", fontsize=9, color=GREY)
    save(fig, "dataflow.png")


def dataset_samples():
    fig, axs = plt.subplots(1, 6, figsize=(10, 2.0))
    for ax, c in zip(axs, CLASSES):
        ax.imshow(cv2.imread(str(ROOT / f"datasets/NEU-DET/validation/images/{c}/{c}_241.jpg"))[:, :, ::-1])
        ax.set_title(c.replace("_", " "), fontsize=9, color=NAVY, weight="bold"); ax.axis("off")
    save(fig, "dataset_samples.png")


def rle_decode(enc, h, w):
    m = np.zeros(h * w, np.uint8)
    if enc:
        n = np.array(enc.split(), np.int64).reshape(-1, 2)
        for s_, l in n:
            m[s_ - 1:s_ - 1 + l] = 1
    return m.reshape((h, w), order="F")


def annotation_examples():
    split = json.loads((ROOT / "datasets/splits/neu_split.json").read_text())
    e = next(x for x in split["test"] if x["class"] == "scratches")
    img = cv2.imread(str(ROOT / e["image"]))[:, :, ::-1]
    sev = json.loads((ROOT / "datasets/splits/severstal_split.json").read_text())
    s_ = next(x for x in sev["test"] if x["has_defect"] and len(x["rle"]) >= 1)
    simg = cv2.imread(str(ROOT / sev["image_dir"] / s_["image"]))[:, :, ::-1]
    m = np.zeros(simg.shape[:2], np.uint8)
    for _, enc in s_["rle"]:
        m |= rle_decode(enc, *simg.shape[:2])
    fig = plt.figure(figsize=(10, 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.4], wspace=0.08)
    ax = fig.add_subplot(gs[0]); ax.imshow(img); ax.axis("off")
    for o in ET.parse(ROOT / e["annotation"]).getroot().findall("object"):
        b = o.find("bndbox"); x0, y0, x1, y1 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=YELLOW, lw=2))
        ax.text(x0 + 2, y0 + 10, o.findtext("name"), color="black", fontsize=7, bbox=dict(fc=YELLOW, ec="none", pad=1))
    ax.set_title(f"NEU-DET Pascal VOC boxes ({Path(e['image']).name})", fontsize=9, color=NAVY)
    ax2 = fig.add_subplot(gs[1])
    ov = simg.copy(); ov[m > 0] = (0.45 * ov[m > 0] + 0.55 * np.array([0, 168, 232])).astype(np.uint8)
    ax2.imshow(ov); ax2.axis("off")
    ax2.set_title(f"Severstal RLE mask decoded to pixels ({s_['image']}, classes {s_['classes']})", fontsize=9, color=NAVY)
    save(fig, "annotation_examples.png")


def distribution_and_split():
    st = json.loads((ROOT / "datasets/splits/dataset_stats.json").read_text())
    split = json.loads((ROOT / "datasets/splits/neu_split.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    x = np.arange(6); bottom = np.zeros(6)
    for name, col in (("train", NAVY), ("val", YELLOW), ("test", CYAN)):
        cnt = np.array([sum(1 for e in split[name] if e["class"] == c) for c in CLASSES])
        axs[0].bar(x, cnt, bottom=bottom, color=col, label=name); bottom += cnt
    axs[0].set_xticks(x, [c.replace("_", "\n") for c in CLASSES], fontsize=8); axs[0].set_ylabel("images")
    axs[0].set_title("NEU-DET images per class and split", fontsize=10, color=NAVY); axs[0].legend(fontsize=8)
    inst = st["severstal"]["instances_per_class_full_dataset"]
    b = axs[1].bar([f"class {k}" for k in inst], list(inst.values()), color=CYAN)
    axs[1].bar_label(b, fontsize=8); axs[1].set_title("Severstal defect instances per class (full set)", fontsize=10, color=NAVY)
    save(fig, "class_distribution.png")
    fig, ax = plt.subplots(figsize=(10, 1.9))
    rows = [("NEU-DET", st["neu"]["counts"]), ("Severstal subset", st["severstal"]["subset_counts"])]
    for i, (lab, cnt) in enumerate(rows):
        left = 0
        tot = sum(cnt.values())
        for part, col in (("train", NAVY), ("val", YELLOW), ("test", CYAN)):
            w = cnt[part] / tot
            ax.barh(i, w, left=left, color=col)
            ax.text(left + w / 2, i, f"{part}\n{cnt[part]:,} ({100 * w:.0f}%)", ha="center", va="center", fontsize=8,
                    color="white" if col != YELLOW else "black")
            left += w
    ax.set_yticks([0, 1], [r[0] for r in rows]); ax.set_xlim(0, 1); ax.set_xticks([]); ax.grid(False); ax.invert_yaxis()
    ax.spines["bottom"].set_visible(False)
    save(fig, "split_chart.png")


def yolo_training():
    rows = list(csv.DictReader(open(ROOT / "models/detection/yolov8n/results.csv")))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    e = [int(float(r["epoch"])) for r in rows]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    for k, c in (("train/box_loss", NAVY), ("train/cls_loss", CYAN), ("val/box_loss", YELLOW), ("val/cls_loss", GREY)):
        axs[0].plot(e, [float(r[k]) for r in rows], color=c, label=k)
    axs[0].set_title("YOLOv8n losses", fontsize=10, color=NAVY); axs[0].legend(fontsize=7); axs[0].set_xlabel("epoch")
    axs[1].plot(e, [float(r["metrics/mAP50(B)"]) for r in rows], color=NAVY, label="val mAP@50")
    axs[1].plot(e, [float(r["metrics/mAP50-95(B)"]) for r in rows], color=CYAN, label="val mAP@50-95")
    axs[1].set_title("YOLOv8n validation mAP", fontsize=10, color=NAVY); axs[1].legend(fontsize=8); axs[1].set_xlabel("epoch")
    save(fig, "yolov8n_training.png")


def segmentation_examples():
    import onnxruntime as ort
    sess = ort.InferenceSession(str(ROOT / "models/deploy/segmenter.onnx"), providers=["CPUExecutionProvider"])
    names = json.loads((ROOT / "presentation/assets/figs/figure_provenance.json").read_text())["segmentation_examples"]["images"]
    fig, axs = plt.subplots(3, 2, figsize=(9, 4.6))
    for row, n in enumerate(names):
        img = cv2.imread(str(ROOT / "datasets/Severstal-seg-test/images" / n))[:, :, ::-1]
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        x = cv2.resize(g, (512, 256)).astype(np.float32)[None, None] / 255
        pred = cv2.resize((sess.run(None, {"image": x})[0][0, 0] >= 0).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        gt = cv2.imread(str(ROOT / "datasets/Severstal-seg-test/masks" / (Path(n).stem + ".png")), 0) > 0
        iou = np.logical_and(pred, gt).sum() / np.logical_or(pred, gt).sum()
        for col, (m, c) in enumerate(((gt, (0, 168, 232)), (pred > 0, (220, 40, 70)))):
            ov = img.copy(); ov[m] = (0.45 * ov[m] + 0.55 * np.array(c)).astype(np.uint8)
            axs[row, col].imshow(ov); axs[row, col].axis("off")
        axs[row, 1].text(1.02, 0.5, f"IoU {iou:.2f}", transform=axs[row, 1].transAxes, fontsize=9, weight="bold", va="center")
    axs[0, 0].set_title("ground truth", color=CYAN, fontsize=10); axs[0, 1].set_title("ResNet18-U-Net prediction", color="#C8102E", fontsize=10)
    fig.subplots_adjust(wspace=0.03, hspace=0.06)
    save(fig, "segmentation_examples.png")


def exported_report():
    import pymupdf
    doc = pymupdf.open(ROOT / "presentation/assets/screens_hd/inspection_report.pdf")
    pix = doc[0].get_pixmap(dpi=110)
    pix.save(OUT / "exported_report.png")
    return doc.page_count


COPY = {
    "evaluation/figures/01_confusion_matrix_deployed_classifier.png": "confusion_matrix.png",
    "evaluation/figures/03_classification_model_comparison.png": "classification_comparison.png",
    "evaluation/figures/04_classification_training_curves.png": "classification_training.png",
    "evaluation/figures/05_detection_model_comparison.png": "detection_comparison.png",
    "evaluation/figures/06_detection_per_class_ap50.png": "detection_per_class_ap50.png",
    "evaluation/figures/08_robustness.png": "robustness.png",
    "evaluation/figures/09_latency.png": "latency.png",
    "evaluation/figures/10_segmentation_training_curves.png": "segmentation_training.png",
    "evaluation/figures/11_segmentation_reject_tradeoff.png": "reject_tradeoff.png",
    "evaluation/figures/12_optimizer_comparison_pytorch.png": "optimizer_pytorch.png",
    "evaluation/figures/13_ablation_generalization.png": "ablation_generalization.png",
    "evaluation/figures/14_optimizer_comparison_cpp_mlp.png": "optimizer_cpp_mlp.png",
    "evaluation/figures/15_overfitting_cpp_mlp.png": "overfitting_cpp_mlp.png",
    "evaluation/figures/16_learning_rules.png": "learning_rules.png",
    "experiments/fundamentals/svd_low_rank_neu.png": "svd_low_rank.png",
    "experiments/fundamentals/conv2d_feature_maps.png": "conv2d_feature_maps.png",
    "experiments/fundamentals/conv3d_volume.png": "conv3d_volume.png",
    "experiments/fundamentals/activations.png": "activations.png",
    "experiments/fundamentals/matrix_heatmaps.png": "matrix_heatmaps.png",
    "models/transformer/v2/embeddings_pca.png": "transformer_embeddings.png",
    "models/transformer/v2/attention_example.png": "transformer_attention.png",
    "models/vae/v2/samples_by_class.png": "vae_samples.png",
    "models/vae/v2/latent_pca.png": "vae_latent.png",
    "models/vae/v2/reconstructions.png": "vae_reconstructions.png",
    "presentation/assets/poster/neu_predictions.png": "yolo_predictions.png",
    "presentation/assets/screens_hd/dashboard.png": "screen_dashboard.png",
    "presentation/assets/screens_hd/inspection_focus.png": "screen_inspection.png",
    "presentation/assets/screens_hd/inspection_last.png": "screen_inspection_severstal.png",
    "presentation/assets/screens_hd/results_last.png": "screen_results.png",
    "presentation/assets/screens_hd/model_info.png": "screen_model_info.png",
    "presentation/assets/screens_hd/evaluation.png": "screen_evaluation.png",
    "presentation/assets/screens_hd/history.png": "screen_history.png",
    "presentation/assets/screens_hd/settings.png": "screen_settings.png",
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for src, dst in COPY.items():
        shutil.copyfile(ROOT / src, OUT / dst)
    architecture(); dataflow(); dataset_samples(); annotation_examples(); distribution_and_split(); yolo_training()
    segmentation_examples()
    print("exported report pages:", exported_report())
    print(len(list(OUT.glob("*.png"))), "figures in", OUT)
