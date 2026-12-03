"""Select the deployed models using VALIDATION metrics only, copy them to models/deploy/, choose the
segmentation reject threshold on the validation split, and write models/deploy/manifest.json plus
configs/app_config.yaml. Test metrics are recorded for information but never used for selection.

  python evaluation/select_and_deploy.py
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "models/deploy"
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def jload(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None


def pick_classifier():
    cands = []
    for arch in ("cnn", "resnet18", "googlenet"):
        m = jload(f"models/classification/{arch}/metrics.json")
        if m and (ROOT / f"models/classification/{arch}/classifier.onnx").exists():
            cands.append((m["val"]["macro_f1"], -m["parameters"], arch, m))
    best = max(cands)
    _, _, arch, m = best
    names = {"cnn": "4-block CNN (scratch)", "resnet18": "ResNet-18 (ImageNet-pretrained, fine-tuned)",
             "googlenet": "GoogLeNet (ImageNet-pretrained, fine-tuned)"}
    return arch, {
        "architecture": names[arch], "dataset": "NEU-DET (1224 train / 216 val / 360 test)",
        "selection_basis": f"highest val macro-F1 among {[c[2] for c in cands]}",
        "source": f"models/classification/{arch}/metrics.json",
        "test_metrics": {"accuracy": m["test"]["accuracy"], "macro_f1": m["test"]["macro_f1"],
                         "macro_precision": m["test"]["macro_precision"], "macro_recall": m["test"]["macro_recall"]},
        "val_metrics": m["val"], "parameters": m["parameters"]}


def best_val_map(name):
    p = ROOT / f"models/detection/{name}/results.csv"
    with p.open() as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    return max(float(r["metrics/mAP50-95(B)"]) for r in rows), max(float(r["metrics/mAP50(B)"]) for r in rows)


def pick_detector():
    cands = []
    for name in ("yolo11n", "yolov8n"):
        m = jload(f"models/detection/{name}/metrics.json")
        if m and (ROOT / f"models/detection/{name}/detector.onnx").exists():
            v95, v50 = best_val_map(name)
            cands.append((v95, name, m, v50))
    v95, name, m, v50 = max(cands)
    t = m["test_onnx_shared_metric"]
    return name, {
        "architecture": f"{name.upper()} (Ultralytics, COCO-pretrained, fine-tuned at {m['imgsz']} px)",
        "dataset": "NEU-DET boxes (1224 train / 216 val / 360 test)",
        "selection_basis": f"highest val mAP50-95 among {[c[1] for c in cands]} (Faster R-CNN is a benchmark only)",
        "source": f"models/detection/{name}/metrics.json",
        "test_metrics": {"mAP50": t["map50"], "mAP50-95": t["map50_95"], "precision@0.25": t["precision_at_conf"],
                         "recall@0.25": t["recall_at_conf"]},
        "val_metrics": {"mAP50": v50, "mAP50-95": v95}}


def pick_segmenter():
    cands = []
    for arch in ("unet", "resnet18_unet"):
        m = jload(f"models/segmentation/{arch}/metrics.json")
        if m and (ROOT / f"models/segmentation/{arch}/segmenter.onnx").exists():
            cands.append((m["val"]["foreground_iou"], arch, m))
    v, arch, m = max(cands)
    return arch, {
        "architecture": {"unet": "U-Net (3 levels, base 16, scratch)", "resnet18_unet": "U-Net with ResNet-18 encoder (ImageNet-pretrained)"}[arch],
        "dataset": "Severstal subset, binary any-defect mask (2800 train / 600 val / 600 test, 512x256)",
        "selection_basis": f"highest val pixel IoU among {[c[1] for c in cands]}",
        "source": f"models/segmentation/{arch}/metrics.json",
        "test_metrics": {"pixel_IoU": m["test"]["foreground_iou"], "Dice": m["test"]["dice"]},
        "val_metrics": {"pixel_IoU": m["val"]["foreground_iou"], "Dice": m["val"]["dice"]}}


PIXEL_THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.95)


def area_fractions(onnx_path, split_name):
    """Per image: fraction of pixels with probability >= t for each t in PIXEL_THRESHOLDS (same preprocessing as C++)."""
    import onnxruntime as ort
    split = json.loads((ROOT / "datasets/splits/severstal_split.json").read_text())
    s = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    fr, has = [], []
    for e in split[split_name]:
        with Image.open(ROOT / split["image_dir"] / e["image"]) as im:
            x = np.asarray(im.convert("L").resize((512, 256), Image.Resampling.BILINEAR), np.float32)[None, None] / 255
        logits = s.run(None, {"image": x})[0]
        fr.append([float((logits >= np.log(t / (1 - t))).mean()) for t in PIXEL_THRESHOLDS])
        has.append(e["has_defect"])
    return np.array(fr), np.array(has, bool)


def sweep(fr, has, thresholds):
    return [{"threshold": float(t), "false_reject_rate": float((fr[~has] >= t).mean()), "miss_rate": float((fr[has] < t).mean())}
            for t in thresholds]


def main():
    DEPLOY.mkdir(parents=True, exist_ok=True)
    cls, cinfo = pick_classifier()
    det, dinfo = pick_detector()
    seg, sinfo = pick_segmenter()
    shutil.copyfile(ROOT / f"models/classification/{cls}/classifier.onnx", DEPLOY / "classifier.onnx")
    shutil.copyfile(ROOT / f"models/detection/{det}/detector.onnx", DEPLOY / "detector.onnx")
    shutil.copyfile(ROOT / f"models/segmentation/{seg}/segmenter.onnx", DEPLOY / "segmenter.onnx")

    thresholds = np.unique(np.concatenate([[0.0005, 0.001, 0.002, 0.005], np.linspace(0.01, 0.2, 39)]))
    vall, vhas = area_fractions(DEPLOY / "segmenter.onnx", "val")
    from sklearn.metrics import roc_auc_score
    aucs = {t: float(roc_auc_score(vhas, vall[:, i])) for i, t in enumerate(PIXEL_THRESHOLDS)}
    k = int(np.argmax(list(aucs.values())))
    decision_t = PIXEL_THRESHOLDS[k]
    vfr = vall[:, k]
    thresholds = np.unique(np.concatenate([thresholds, np.quantile(vfr[~vhas], np.linspace(0.5, 0.99, 30))]))
    vs = sweep(vfr, vhas, thresholds)
    # Operating point: lowest threshold whose VAL false-reject rate <= 10%; else minimise FRR + miss.
    ok = [r for r in vs if r["false_reject_rate"] <= 0.10]
    op = ok[0] if ok else min(vs, key=lambda r: r["false_reject_rate"] + r["miss_rate"])
    tall, thas = area_fractions(DEPLOY / "segmenter.onnx", "test")
    tfr = tall[:, k]
    ts = sweep(tfr, thas, thresholds)
    top = next(r for r in ts if r["threshold"] == op["threshold"])
    (ROOT / "evaluation").mkdir(exist_ok=True)
    (ROOT / "evaluation/segmentation_threshold_sweep.json").write_text(json.dumps(
        {"rule": "decision pixel threshold = max val AUROC; area threshold = lowest with val FRR <= 10%",
         "decision_pixel_threshold": decision_t, "val_auroc_by_pixel_threshold": aucs, "operating_point_val": op, "operating_point_test": top,
         "val": vs, "test": ts}, indent=1))
    sinfo["image_level_reject_rule"] = f"reject if area with p >= {decision_t} is >= {op['threshold']:.5f} of the image (both chosen on val)"
    sinfo["test_metrics"].update({"false_reject_rate": top["false_reject_rate"], "miss_rate": top["miss_rate"]})

    tr = jload("models/transformer/v2/metrics.json")
    vae = jload("models/vae/v2/metrics.json")
    manifest = {"classifier": cinfo, "detector": dinfo, "segmenter": sinfo,
                "report_encoder_experiment": tr and {"test_accuracy": tr["test_accuracy"], "source": "models/transformer/v2/metrics.json"},
                "vae_experiment": vae and {"val_psnr_db": vae["val_psnr_db"], "source": "models/vae/v2/metrics.json"},
                "note": "Deployed models chosen on validation metrics; test metrics are reported once and were not used for selection."}
    (DEPLOY / "manifest.json").write_text(json.dumps(manifest, indent=2))
    cfg = f"""%YAML:1.0
---
# Industrial Surface Defect Inspection Platform - application configuration
# Relative paths are resolved against project_root (relative to this file's directory).
# Generated by evaluation/select_and_deploy.py (models chosen on validation metrics).
project_root: ".."
classes: [ {", ".join(CLASSES)} ]
detector:
   model: "models/deploy/detector.onnx"
   confidence_threshold: 0.25
   nms_threshold: 0.45
   version: "{det}-neu-split-v2"
classifier:
   enabled: 1
   model: "models/deploy/classifier.onnx"
   version: "{cls}-neu-v2"
segmenter:
   enabled: 1
   model: "models/deploy/segmenter.onnx"
   pixel_threshold: 0.5
   min_region_area: 30
   decision_threshold: {decision_t}
   version: "{seg}-severstal-v2"
# Prototype decision rule - NOT an industrial safety certification.
policy:
   fail_confidence: 0.5
   review_confidence: 0.25
   fail_area_fraction: {op['threshold']:.6f}
   # combined | segmentation | detection  (see docs/TECHNICAL_REPORT.md section 8)
   decision_source: "combined"
runtime:
   device: "cpu"
   threads: 4
paths:
   output_dir: "output"
   input_dir: "demo/samples"
   evaluation_dir: "evaluation"
"""
    (ROOT / "configs/app_config.yaml").write_text(cfg)
    print(json.dumps({"classifier": cls, "detector": det, "segmenter": seg, "decision_pixel_threshold": decision_t, "val_auroc": aucs, "reject_area_threshold": op, "test_at_threshold": top}, indent=1))


if __name__ == "__main__":
    main()
