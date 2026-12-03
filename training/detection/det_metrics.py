"""Detection metrics shared by every detector benchmark (same algorithm as src/utilities/metrics.cpp).

COCO-style: per class, detections sorted by score are greedily matched to unmatched ground truth
with IoU >= t; AP = area under the monotone precision envelope sampled at 101 recall points.
mAP@50 uses t = 0.5; mAP@50-95 averages t = 0.50:0.05:0.95. Classes absent from the GT are skipped.
"""
from __future__ import annotations

import numpy as np


def iou(a, b):
    """a: [4], b: [N,4] in x1,y1,x2,y2."""
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(ua, 1e-12)


def average_precision(recall, precision):
    """COCO-style: precision envelope sampled at 101 recall thresholds; unreached thresholds count 0."""
    p = np.flip(np.maximum.accumulate(np.flip(np.asarray(precision, float))))
    r = np.asarray(recall, float)
    idx = np.searchsorted(r, np.linspace(0, 1, 101) - 1e-12, side="left")
    return float(np.mean([p[i] if i < len(p) else 0.0 for i in idx]))


def evaluate(preds, gts, num_classes, conf_for_pr=0.25):
    """preds/gts: list (per image) of arrays [N,6] (x1,y1,x2,y2,score,cls) / [M,5] (x1,y1,x2,y2,cls)."""
    thresholds = np.linspace(0.5, 0.95, 10)
    ap = np.full((num_classes, len(thresholds)), np.nan)
    tp_at_conf = fp_at_conf = 0
    n_gt_total = sum(len(g) for g in gts)
    for c in range(num_classes):
        n_gt = sum(int((g[:, 4] == c).sum()) for g in gts)
        if n_gt == 0:
            continue
        dets = [(img, d) for img, p in enumerate(preds) for d in p if int(d[5]) == c]
        dets.sort(key=lambda t: -t[1][4])
        for ti, t in enumerate(thresholds):
            used = [np.zeros(int((g[:, 4] == c).sum()), bool) for g in gts]
            tp = np.zeros(len(dets)); fp = np.zeros(len(dets))
            for k, (img, d) in enumerate(dets):
                g = gts[img][gts[img][:, 4] == c]
                if len(g):
                    ious = iou(d[:4], g[:, :4])
                    ious[used[img]] = -1
                    j = int(ious.argmax())
                    if ious[j] >= t:
                        used[img][j] = True; tp[k] = 1
                        continue
                fp[k] = 1
            if ti == 0:
                keep = np.array([d[4] >= conf_for_pr for _, d in dets], bool)
                tp_at_conf += int(tp[keep].sum()); fp_at_conf += int(fp[keep].sum())
            ctp, cfp = np.cumsum(tp), np.cumsum(fp)
            rec = ctp / n_gt
            prec = ctp / np.maximum(ctp + cfp, 1e-12)
            ap[c, ti] = average_precision(rec, prec) if len(dets) else 0.0
    valid = ~np.isnan(ap[:, 0])
    return {"map50": float(np.nanmean(ap[valid, 0])), "map50_95": float(np.nanmean(ap[valid])),
            "per_class_ap50": [None if np.isnan(v) else float(v) for v in ap[:, 0]],
            "precision_at_conf": tp_at_conf / max(tp_at_conf + fp_at_conf, 1),
            "recall_at_conf": tp_at_conf / max(n_gt_total, 1), "conf_threshold": conf_for_pr}


def load_yolo_labels(label_path, w, h):
    rows = []
    for line in open(label_path).read().split("\n"):
        if line.strip():
            c, cx, cy, bw, bh = map(float, line.split())
            rows.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, c])
    return np.array(rows, dtype=np.float64).reshape(-1, 5)


if __name__ == "__main__":
    # Self-test with a known answer: one perfect and one false detection -> AP@50 = 1.0 for class 0.
    g = [np.array([[0, 0, 10, 10, 0]], float)]
    p = [np.array([[0, 0, 10, 10, 0.9, 0], [50, 50, 60, 60, 0.3, 0]], float)]
    r = evaluate(p, g, 1)
    assert abs(r["map50"] - 1.0) < 1e-9, r
    p2 = [np.array([[50, 50, 60, 60, 0.9, 0], [0, 0, 10, 10, 0.3, 0]], float)]
    r2 = evaluate(p2, g, 1)
    assert abs(r2["map50"] - 0.5) < 1e-9, r2  # FP ranked first: precision envelope 0.5 at every recall
    print("det_metrics self-test passed", r["map50"], r2["map50"])
