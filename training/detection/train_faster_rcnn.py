"""Faster R-CNN (ResNet-50-FPN, COCO-pretrained, torchvision) on the same NEU split -- detection benchmark.

Evaluated with the SAME det_metrics code as the YOLO ONNX models (test split, 360 images).
This model is a comparative experiment; it is not exported to the C++ application.

Example: python training/detection/train_faster_rcnn.py --epochs 20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import det_metrics  # noqa: E402

D = ROOT / "datasets/NEU-YOLO-split"


def load(split):
    items = []
    for p in sorted((D / "images" / split).glob("*.jpg")):
        with Image.open(p) as im:
            a = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = a.shape[:2]
        g = det_metrics.load_yolo_labels(D / "labels" / split / (p.stem + ".txt"), w, h)
        items.append((torch.from_numpy(a).permute(2, 0, 1).contiguous(), g))
    return items


@torch.no_grad()
def predict(model, items, device):
    model.eval(); preds = []; lat = []
    for x, _ in items:
        t = time.perf_counter()
        o = model([x.to(device).float() / 255])[0]
        if device.type == "cuda": torch.cuda.synchronize()
        lat.append(time.perf_counter() - t)
        b = o["boxes"].cpu().numpy(); s = o["scores"].cpu().numpy(); c = o["labels"].cpu().numpy() - 1
        preds.append(np.concatenate([b, s[:, None], c[:, None]], 1).reshape(-1, 6))
    return preds, 1000 * float(np.mean(lat[5:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--output", default="models/detection/faster_rcnn_r50")
    a = ap.parse_args()
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ROOT / a.output; out.mkdir(parents=True, exist_ok=True)
    tr, va, te = load("train"), load("val"), load("test")
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1, min_size=320, max_size=320,
        box_detections_per_img=100, box_score_thresh=0.001)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 7)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    history, best, t0 = [], -1, time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); perm = np.random.permutation(len(tr)); tot = 0
        for i in range(0, len(perm), a.batch):
            xs, ts = [], []
            for k in perm[i:i + a.batch]:
                x, g = tr[k]; x = x.float() / 255; g = torch.tensor(g, dtype=torch.float32)
                if np.random.rand() < 0.5:
                    x = x.flip(2); W = x.shape[2]; g[:, [0, 2]] = W - g[:, [2, 0]]
                if np.random.rand() < 0.5:
                    x = x.flip(1); H = x.shape[1]; g[:, [1, 3]] = H - g[:, [3, 1]]
                xs.append(x.to(device)); ts.append({"boxes": g[:, :4].to(device), "labels": (g[:, 4].long() + 1).to(device)})
            loss = sum(model(xs, ts).values())
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        sched.step()
        vp, _ = predict(model, va, device)
        v = det_metrics.evaluate(vp, [g for _, g in va], 6)
        history.append({"epoch": ep, "train_loss": tot / (len(perm) / a.batch), "val_map50": v["map50"], "val_map50_95": v["map50_95"]})
        print(json.dumps(history[-1]), flush=True)
        if v["map50_95"] > best:
            best = v["map50_95"]; torch.save(model.state_dict(), out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True))
    tp, lat = predict(model, te, device)
    test = det_metrics.evaluate(tp, [g for _, g in te], 6)
    test["gpu_latency_ms_mean"] = lat
    res = {"name": "faster_rcnn_r50_fpn", "epochs": a.epochs, "train_seconds": round(time.time() - t0, 1),
           "parameters": sum(p.numel() for p in model.parameters()), "test_shared_metric": test, "history": history,
           "note": "COCO-pretrained, fine-tuned; checkpoint chosen on val mAP50-95; test reported once"}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print("TEST", json.dumps(test))


if __name__ == "__main__":
    main()
