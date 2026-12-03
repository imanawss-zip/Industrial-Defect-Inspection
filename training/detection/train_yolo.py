"""Train / evaluate / export an Ultralytics YOLO detector on the leakage-safe NEU split.

  train: datasets/NEU-YOLO-split/images/train   (1224 images)
  val  : images/val  (216, checkpoint selection by Ultralytics fitness)
  test : images/test (360 = NEU 'validation' folder, reported once)

Outputs in models/detection/<name>/: detector.onnx (input [1,3,320,320], output [1,4+6,2100]),
best.pt, metrics.json (Ultralytics test metrics + our shared det_metrics on the ONNX model), results.csv.

Example: python training/detection/train_yolo.py --model yolo11n.pt --epochs 100 --name yolo11n
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import det_metrics  # noqa: E402

DATA = ROOT / "datasets/NEU-YOLO-split/data.yaml"


def letterbox(img, size):
    import cv2
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, r, left, top


def onnx_eval(onnx_path, size, conf=0.001, iou_nms=0.6):
    """Evaluate the exported ONNX graph exactly the way the C++ application consumes it."""
    import cv2
    import onnxruntime as ort
    s = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    preds, gts, lat = [], [], []
    img_dir = ROOT / "datasets/NEU-YOLO-split/images/test"
    for p in sorted(img_dir.glob("*.jpg")):
        img = cv2.imread(str(p)); h, w = img.shape[:2]
        lb, r, dx, dy = letterbox(img, size)
        x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        t = time.perf_counter(); out = s.run(None, {s.get_inputs()[0].name: x})[0][0]; lat.append(time.perf_counter() - t)
        scores = out[4:].T; cls = scores.argmax(1); sc = scores.max(1); keep = sc >= conf
        b = out[:4].T[keep]; sc = sc[keep]; cls = cls[keep]
        xyxy = np.stack([(b[:, 0] - b[:, 2] / 2 - dx) / r, (b[:, 1] - b[:, 3] / 2 - dy) / r,
                         (b[:, 0] + b[:, 2] / 2 - dx) / r, (b[:, 1] + b[:, 3] / 2 - dy) / r], 1)
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w); xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
        dets = []
        for c in np.unique(cls):  # class-wise NMS
            m = cls == c
            bb = xyxy[m]; ss = sc[m]
            idx = cv2.dnn.NMSBoxes([[float(a), float(b_), float(c_ - a), float(d - b_)] for a, b_, c_, d in bb], ss.tolist(), conf, iou_nms)
            for i in np.array(idx).reshape(-1)[:300]:
                dets.append([*bb[i], ss[i], c])
        preds.append(np.array(dets, float).reshape(-1, 6))
        gts.append(det_metrics.load_yolo_labels(ROOT / "datasets/NEU-YOLO-split/labels/test" / (p.stem + ".txt"), w, h))
    res = det_metrics.evaluate(preds, gts, 6)
    res["onnx_cpu_latency_ms_mean"] = 1000 * float(np.mean(lat[5:]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", required=True)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    from ultralytics import YOLO
    out = ROOT / "models/detection" / a.name; out.mkdir(parents=True, exist_ok=True)
    run_dir = ROOT / "runs/detect_split" / a.name
    t0 = time.time()
    if not a.eval_only:
        model = YOLO(a.model)
        model.train(data=str(DATA), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=0, seed=42,
                    deterministic=True, workers=0, project=str(run_dir.parent), name=a.name, exist_ok=True,
                    patience=30, plots=True, verbose=False)
    train_seconds = time.time() - t0
    best = run_dir / "weights/best.pt"
    shutil.copyfile(best, out / "best.pt")
    if (run_dir / "results.csv").exists():
        shutil.copyfile(run_dir / "results.csv", out / "results.csv")
    model = YOLO(str(best))
    tm = model.val(data=str(DATA), split="test", imgsz=a.imgsz, batch=16, device=0, plots=True,
                   project=str(run_dir.parent), name=a.name + "_test", exist_ok=True, verbose=False)
    names = [model.names[i] for i in range(len(model.names))]
    ultra = {"map50": float(tm.box.map50), "map50_95": float(tm.box.map), "precision": float(tm.box.mp),
             "recall": float(tm.box.mr),
             "per_class_ap50": {names[int(c)]: float(v) for c, v in zip(tm.box.ap_class_index, tm.box.ap50)}}
    onnx_path = model.export(format="onnx", imgsz=a.imgsz, opset=17, simplify=True, dynamic=False)
    shutil.copyfile(onnx_path, out / "detector.onnx")
    ours = onnx_eval(out / "detector.onnx", a.imgsz)
    res = {"name": a.name, "base_weights": a.model, "epochs": a.epochs, "imgsz": a.imgsz,
           "train_seconds": round(train_seconds, 1), "classes": names,
           "test_ultralytics": ultra, "test_onnx_shared_metric": ours,
           "note": "test = NEU 'validation' folder (360 imgs), never used for checkpoint selection"}
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    for f in ("confusion_matrix_normalized.png", "BoxPR_curve.png"):
        src = run_dir.parent / (a.name + "_test") / f
        if src.exists():
            shutil.copyfile(src, out / ("test_" + f))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
