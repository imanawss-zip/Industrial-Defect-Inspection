"""Aggregate every measured result into evaluation/summary.json (shown by the GUI Evaluation page)
and render the comparison figures into evaluation/figures/. Only reads files written by the training
scripts, idi_evaluate and fundamentals_demo -- nothing is typed in by hand.

  python evaluation/build_summary.py
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "evaluation/figures"
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
COL = ["#0f9d8f", "#3b6fd8", "#e08a1e", "#c2408f", "#6a9a1f", "#7a5af0", "#d64545"]


def J(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None


def rows_csv(p):
    p = ROOT / p
    if not p.exists():
        return []
    with p.open() as f:
        return [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def bars(ax, labels, series, names, ylabel, ylim=(0, 1)):
    x = np.arange(len(labels)); w = 0.8 / len(series)
    for i, (s, n) in enumerate(zip(series, names)):
        b = ax.bar(x + i * w - 0.4 + w / 2, s, w, label=n, color=COL[i % len(COL)])
        ax.bar_label(b, fmt="%.3f", fontsize=7, padding=1)
    ax.set_xticks(x, labels, rotation=15); ax.set_ylabel(ylabel); ax.set_ylim(*ylim); ax.legend(fontsize=8)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for old in FIG.glob("*.png"):
        old.unlink()
    sections = []
    cpp = J("evaluation/cpp/cpp_evaluation.json")
    manifest = J("models/deploy/manifest.json") or {}

    # ---------------------------------------------------------------- deployed pipeline (C++)
    if cpp:
        c, d, s, p = cpp["classification"], cpp["detection"], cpp["segmentation"], cpp["performance"]
        sections.append({"title": "Deployed C++ pipeline - held-out test sets (measured by idi_evaluate, ONNX Runtime CPU)",
                         "columns": ["Metric", "Value", "Test set"],
                         "rows": [["Classification accuracy", c["accuracy"], f"NEU test ({c['images']} images)"],
                                  ["Classification macro precision", c["macro_precision"], "NEU test"],
                                  ["Classification macro recall", c["macro_recall"], "NEU test"],
                                  ["Classification macro F1", c["macro_f1"], "NEU test"],
                                  ["Detection mAP@50", d["map50"], f"NEU test ({d['images']} images)"],
                                  ["Detection mAP@50-95", d["map50_95"], "NEU test"],
                                  ["Detection precision @ conf 0.25", d["precision_at_conf"], "NEU test"],
                                  ["Detection recall @ conf 0.25", d["recall_at_conf"], "NEU test"],
                                  ["Segmentation pixel IoU", s["iou"], f"Severstal test ({s['images']} images)"],
                                  ["Segmentation Dice", s["dice"], "Severstal test"],
                                  ["False-reject rate (defect-free parts rejected)", s["false_reject_rate"], f"{s['defect_free_images']} defect-free Severstal images"],
                                  ["Miss rate (defective parts accepted)", s["miss_rate"], f"{s['defect_images']} defective Severstal images"],
                                  ["End-to-end latency (ms, 200x200, 3 models)", p["end_to_end_in_memory"]["mean_ms"], f"CPU, {cpp['threads']} threads"],
                                  ["End-to-end throughput (FPS)", p["end_to_end_in_memory"]["fps"], "CPU"],
                                  ["Peak resident memory (MB)", p["memory_peak_mb"], "idi_evaluate process"]],
                         "note": f"Generated {cpp['generated']} with provider {cpp['provider']}. Image-level reject rule (chosen on val): "
                                 f"area of pixels with defect probability >= {s.get('decision_pixel_threshold', 0.5)} is >= "
                                 f"{s['reject_area_fraction']:.5f} of the image."})
        sections.append({"title": "Inference performance (C++, ONNX Runtime CPU)", "columns": ["Component", "Mean ms", "p95 ms", "FPS", "Runs"],
                         "rows": [[k, v["mean_ms"], v["p95_ms"], v["fps"], v["runs"]] for k, v in p.items() if isinstance(v, dict)]})
        rob = cpp["robustness"]
        rrows = []
        for k in rob["classification"]:
            rrows.append([k, rob["classification"][k]["accuracy"], rob["detection"].get(k, {}).get("map50"),
                          rob["segmentation"].get(k, {}).get("iou"), rob["segmentation"].get(k, {}).get("false_reject_rate")])
        sections.append({"title": "Robustness (C++ evaluation under input corruptions)",
                         "columns": ["Perturbation", "Cls accuracy", "Det mAP@50", "Seg IoU", "False-reject rate"], "rows": rrows})
        # figures
        cm = np.array(c["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        ax.imshow(cm, cmap="Blues"); ax.grid(False)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(6), CLASSES, rotation=35, ha="right"); ax.set_yticks(range(6), CLASSES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Deployed classifier (C++) - NEU test, acc {c['accuracy']:.3f}")
        save(fig, "01_confusion_matrix_deployed_classifier")
        fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
        names = list(rob["classification"])
        axs[0].barh(names, [rob["classification"][k]["accuracy"] for k in names], color=COL[0]); axs[0].set_title("Classification accuracy")
        axs[1].barh(names, [rob["detection"][k]["map50"] for k in names], color=COL[1]); axs[1].set_title("Detection mAP@50")
        axs[2].barh(names, [rob["segmentation"][k]["iou"] for k in names], color=COL[2]); axs[2].set_title("Segmentation IoU")
        for a in axs: a.set_xlim(0, 1); a.invert_yaxis()
        fig.suptitle("Robustness of the deployed C++ pipeline (held-out test sets)")
        save(fig, "08_robustness")
        comp = [k for k, v in p.items() if isinstance(v, dict)]
        fig, ax = plt.subplots(figsize=(8, 3.8))
        ax.barh(comp, [p[k]["mean_ms"] for k in comp], color=COL[1], label="mean"); ax.barh(comp, [p[k]["p95_ms"] - p[k]["mean_ms"] for k in comp],
                                                                                        left=[p[k]["mean_ms"] for k in comp], color=COL[2], alpha=0.6, label="to p95")
        ax.set_xlabel("ms per image"); ax.set_title(f"C++ inference latency ({cpp['provider']}, {cpp['threads']} threads)"); ax.legend(); ax.invert_yaxis()
        save(fig, "09_latency")
        pairs = Counter(m.split(" -> ")[0].rsplit("_", 1)[0] + " -> " + m.split(" -> ")[1].split(" (")[0] for m in c["misclassified"])
        sections.append({"title": "Failure analysis - classification confusions on the test set",
                         "columns": ["True -> predicted", "Count"], "rows": [[k, v] for k, v in pairs.most_common()],
                         "note": "Worst segmentation images (lowest per-image IoU): " + ", ".join(f"{w['image']} ({w['iou']:.2f})" for w in s["worst_images"][:5])})

    ds = J("evaluation/cpp/domain_shift_defect_free_severstal.json")
    if ds:
        sections.append({"title": "Domain shift - full pipeline on the 150 defect-free Severstal test images, by policy decision source",
                         "columns": ["Decision source", "PASS", "REVIEW", "FAIL", "False-reject rate (FAIL)", "Images with detector boxes"],
                         "rows": [[k, v["verdicts"].get("PASS", 0), v["verdicts"].get("REVIEW", 0), v["verdicts"].get("FAIL", 0),
                                   v["false_reject_rate_fail_only"], v["with_detector_boxes"]] for k, v in ds.items()],
                         "note": "The detector and classifier were trained on NEU-DET, which contains no defect-free images; on other imagery "
                                 "their confidences are not calibrated for pass/fail. Produced by evaluation/domain_shift_check.sh."})

    # ---------------------------------------------------------------- classification benchmark
    crow, hist = [], {}
    for arch in ("cnn", "resnet18", "googlenet"):
        m = J(f"models/classification/{arch}/metrics.json")
        if not m:
            continue
        t = m["test"]
        crow.append([arch, m["parameters"], m["val"]["macro_f1"], t["accuracy"], t["macro_precision"], t["macro_recall"], t["macro_f1"], m["train_seconds"]])
        hist[arch] = rows_csv(f"models/classification/{arch}/history.csv")
        if (ROOT / f"models/classification/{arch}/confusion_matrix.png").exists():
            shutil.copyfile(ROOT / f"models/classification/{arch}/confusion_matrix.png", FIG / f"02_confusion_matrix_{arch}_pytorch.png")
    if crow:
        sections.append({"title": "Classification benchmark (NEU-DET, PyTorch, test = 360 held-out images)",
                         "columns": ["Model", "Parameters", "Val macro-F1", "Test accuracy", "Test macro P", "Test macro R", "Test macro F1", "Train s"],
                         "rows": crow, "note": "Deployed model chosen by val macro-F1: " + manifest.get("classifier", {}).get("architecture", "?")})
        fig, ax = plt.subplots(figsize=(8, 4))
        bars(ax, ["accuracy", "macro P", "macro R", "macro F1"], [[r[3], r[4], r[5], r[6]] for r in crow], [r[0] for r in crow], "test score")
        ax.set_title("Classification model comparison (NEU test)")
        save(fig, "03_classification_model_comparison")
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        for i, (k, h) in enumerate(hist.items()):
            e = [int(r["epoch"]) for r in h]
            axs[0].plot(e, [float(r["train_loss"]) for r in h], color=COL[i], label=f"{k} train")
            axs[0].plot(e, [float(r["val_loss"]) for r in h], "--", color=COL[i], label=f"{k} val")
            axs[1].plot(e, [float(r["val_macro_f1"]) for r in h], color=COL[i], label=k)
        axs[0].set_title("Loss"); axs[0].set_xlabel("epoch"); axs[0].set_yscale("log"); axs[0].legend(fontsize=7)
        axs[1].set_title("Validation macro-F1"); axs[1].set_xlabel("epoch"); axs[1].legend(fontsize=8)
        save(fig, "04_classification_training_curves")

    # ---------------------------------------------------------------- detection benchmark
    drow, per_class = [], {}
    for name in ("yolo11n", "yolov8n"):
        m = J(f"models/detection/{name}/metrics.json")
        if m:
            t = m["test_onnx_shared_metric"]
            drow.append([name, t["map50"], t["map50_95"], t["precision_at_conf"], t["recall_at_conf"], m["test_ultralytics"]["map50"],
                         m["test_ultralytics"]["map50_95"], f"{t['onnx_cpu_latency_ms_mean']:.1f} ms (ONNX CPU, Python)", m["train_seconds"]])
            per_class[name] = t["per_class_ap50"]
    fr = J("models/detection/faster_rcnn_r50/metrics.json")
    if fr:
        t = fr["test_shared_metric"]
        drow.append(["faster_rcnn_r50_fpn", t["map50"], t["map50_95"], t["precision_at_conf"], t["recall_at_conf"], None, None,
                     f"{t['gpu_latency_ms_mean']:.1f} ms (PyTorch GPU)", fr["train_seconds"]])
        per_class["faster_rcnn_r50_fpn"] = t["per_class_ap50"]
    if drow:
        sections.append({"title": "Detection benchmark (NEU-DET boxes, test = 360 held-out images)",
                         "columns": ["Model", "mAP@50", "mAP@50-95", "P@0.25", "R@0.25", "Ultralytics mAP@50", "Ultralytics mAP@50-95", "Latency", "Train s"],
                         "rows": drow, "note": "mAP columns 2-5 use the shared COCO-style 101-point implementation (training/detection/det_metrics.py, "
                                               "identical to the C++ one); Ultralytics columns use its own evaluator."})
        fig, ax = plt.subplots(figsize=(8, 4))
        bars(ax, ["mAP@50", "mAP@50-95", "P@0.25", "R@0.25"], [[r[1], r[2], r[3], r[4]] for r in drow], [r[0] for r in drow], "test score")
        ax.set_title("Detection model comparison (NEU test, shared metric)")
        save(fig, "05_detection_model_comparison")
        fig, ax = plt.subplots(figsize=(9, 4))
        bars(ax, CLASSES, [[v or 0 for v in per_class[k]] for k in per_class], list(per_class), "AP@50")
        ax.set_title("Per-class AP@50 (NEU test)")
        save(fig, "06_detection_per_class_ap50")
        res = rows_csv("models/detection/yolo11n/results.csv")
        if res:
            fig, axs = plt.subplots(1, 2, figsize=(12, 4))
            e = [int(float(r["epoch"])) for r in res]
            for k, c in (("train/box_loss", COL[0]), ("train/cls_loss", COL[1]), ("val/box_loss", COL[2]), ("val/cls_loss", COL[3])):
                axs[0].plot(e, [float(r[k]) for r in res], label=k, color=c)
            axs[1].plot(e, [float(r["metrics/mAP50(B)"]) for r in res], label="val mAP@50", color=COL[0])
            axs[1].plot(e, [float(r["metrics/mAP50-95(B)"]) for r in res], label="val mAP@50-95", color=COL[1])
            axs[0].legend(fontsize=7); axs[0].set_title("YOLO11n losses"); axs[1].legend(); axs[1].set_title("YOLO11n validation mAP")
            save(fig, "07_detection_training_curves")

    # ---------------------------------------------------------------- segmentation benchmark
    srow, shist = [], {}
    for arch in ("unet", "resnet18_unet"):
        m = J(f"models/segmentation/{arch}/metrics.json")
        if m:
            srow.append([arch, m["parameters"], m["val"]["foreground_iou"], m["test"]["foreground_iou"], m["test"]["dice"],
                         m["test"]["mean_iou_defect_images"], m["train_seconds"]])
            shist[arch] = rows_csv(f"models/segmentation/{arch}/history.csv")
    if srow:
        sections.append({"title": "Segmentation benchmark (Severstal binary defect mask, test = 600 held-out images)",
                         "columns": ["Model", "Parameters", "Val IoU", "Test IoU", "Test Dice", "Mean per-image IoU", "Train s"], "rows": srow})
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        for i, (k, h) in enumerate(shist.items()):
            e = [int(r["epoch"]) for r in h]
            axs[0].plot(e, [float(r["train_loss"]) for r in h], color=COL[i], label=k)
            axs[1].plot(e, [float(r["val_iou"]) for r in h], color=COL[i], label=f"{k} IoU")
            axs[1].plot(e, [float(r["val_dice"]) for r in h], "--", color=COL[i], label=f"{k} Dice")
        axs[0].set_title("Training loss (BCE + Dice)"); axs[0].legend(); axs[1].set_title("Validation IoU / Dice"); axs[1].legend(fontsize=8)
        save(fig, "10_segmentation_training_curves")
    sw = J("evaluation/segmentation_threshold_sweep.json")
    if sw:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for split, c in (("val", COL[0]), ("test", COL[1])):
            ax.plot([r["false_reject_rate"] for r in sw[split]], [r["miss_rate"] for r in sw[split]], "o-", ms=3, color=c, label=split)
        op = sw["operating_point_test"]
        ax.scatter([op["false_reject_rate"]], [op["miss_rate"]], s=90, color="red", zorder=5, label=f"operating point (area >= {op['threshold']:.3f})")
        ax.set_xlabel("False-reject rate (defect-free images rejected)"); ax.set_ylabel("Miss rate (defective images accepted)")
        ax.set_title("Image-level reject threshold trade-off"); ax.legend(fontsize=8)
        save(fig, "11_segmentation_reject_tradeoff")

    # ---------------------------------------------------------------- ablations (PyTorch)
    arow, curves = [], {}
    for d in sorted((ROOT / "experiments/ablations").glob("*/metrics.json")):
        m = json.loads(d.read_text())
        n = d.parent.name
        arow.append([n, m["config"]["optimizer"], m["config"]["no_augment"] is False, m["config"]["no_bn"] is False, m["config"]["weight_decay"],
                     m["config"]["init"], m["config"]["train_fraction"], m["final_train_accuracy"], m["test"]["accuracy"], m["generalization_gap"]])
        curves[n] = rows_csv(f"experiments/ablations/{n}/history.csv")
    if arow:
        sections.append({"title": "Optimisation & generalisation ablations (PyTorch SimpleCNN on NEU, test = held-out)",
                         "columns": ["Run", "Optimizer", "Augment", "BatchNorm", "Weight decay", "Init", "Train fraction", "Final train acc", "Test acc", "Train-test gap"],
                         "rows": arow})
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        for i, n in enumerate([k for k in curves if k.startswith("opt_")]):
            h = curves[n]; e = [int(r["epoch"]) for r in h]
            axs[0].plot(e, [float(r["train_loss"]) for r in h], color=COL[i], label=n[4:])
            axs[1].plot(e, [float(r["val_accuracy"]) for r in h], color=COL[i], label=n[4:])
        axs[0].set_yscale("log"); axs[0].set_title("Training loss by optimiser (PyTorch CNN)"); axs[0].legend()
        axs[1].set_title("Validation accuracy by optimiser"); axs[1].legend()
        save(fig, "12_optimizer_comparison_pytorch")
        fig, ax = plt.subplots(figsize=(10, 4.2))
        names = [r[0] for r in arow]
        x = np.arange(len(names))
        ax.bar(x - 0.2, [r[7] for r in arow], 0.4, label="final train acc", color=COL[0])
        ax.bar(x + 0.2, [r[8] for r in arow], 0.4, label="test acc", color=COL[1])
        ax.set_xticks(x, names, rotation=35, ha="right"); ax.set_ylim(0, 1.05); ax.legend(); ax.set_title("Ablations: train vs test accuracy (gap = over-fitting)")
        save(fig, "13_ablation_generalization")

    # ---------------------------------------------------------------- C++ fundamentals
    fs = J("experiments/fundamentals/fundamentals_summary.json")
    if fs:
        runs = fs["mlp"]["runs"]
        sections.append({"title": "C++ from-scratch MLP on NEU (24x24 pixels -> 64 tanh -> softmax), backpropagation in C++",
                         "columns": ["Run", "Method", "Init", "L2", "Augment noise", "Train samples", "Train acc", "Val acc", "Test acc", "Seconds"],
                         "rows": [[k, v["hyperparameters"]["method"], v["init"], v["hyperparameters"]["l2"], v["hyperparameters"]["input_noise"],
                                   v["train_samples"], v["final_train_accuracy"], v["final_val_accuracy"], v["test_accuracy"], v["seconds"]] for k, v in runs.items()],
                         "note": f"Analytic vs numerical gradient max relative error: {fs['mlp']['gradient_check_max_relative_error']:.2e}. "
                                 f"SVD of a 100x100 NEU image: rank-15 relative error {fs['svd']['relative_error']['rank_15']:.3f}. "
                                 f"C++ conv2d vs OpenCV filter2D max |diff| = {fs['conv2d']['max_abs_diff_vs_opencv_filter2D']:.1e}. "
                                 f"Oja angle to 1st PC: {fs['learning_rules']['oja_angle_to_pc_deg']:.2f} deg."})
        mr = rows_csv("experiments/fundamentals/mlp_runs.csv")
        by = {}
        for r in mr:
            by.setdefault(r["run"], []).append(r)
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        for i, n in enumerate([k for k in by if k.startswith("optimizer_")]):
            h = by[n]; e = [int(r["epoch"]) for r in h]
            axs[0].plot(e, [float(r["train_loss"]) for r in h], color=COL[i], label=n[10:])
            axs[1].plot(e, [float(r["val_accuracy"]) for r in h], color=COL[i], label=n[10:])
        axs[0].set_title("C++ MLP training loss by optimiser"); axs[0].set_yscale("log"); axs[0].legend()
        axs[1].set_title("C++ MLP validation accuracy"); axs[1].legend()
        save(fig, "14_optimizer_comparison_cpp_mlp")
        fig, axs = plt.subplots(1, 2, figsize=(12, 4))
        for i, n in enumerate(["overfit_10pct_no_reg", "overfit_10pct_l2_aug"]):
            if n not in by: continue
            h = by[n]; e = [int(r["epoch"]) for r in h]
            axs[i].plot(e, [float(r["train_accuracy"]) for r in h], label="train", color=COL[0])
            axs[i].plot(e, [float(r["val_accuracy"]) for r in h], label="validation", color=COL[1])
            axs[i].set_title(n.replace("_", " ")); axs[i].set_ylim(0, 1.02); axs[i].legend()
        fig.suptitle("Over-fitting with 10% of the training data, without vs with L2 + augmentation (C++ MLP)")
        save(fig, "15_overfitting_cpp_mlp")
        heb = rows_csv("experiments/fundamentals/hebbian.csv")
        rbm = rows_csv("experiments/fundamentals/rbm.csv")
        per = rows_csv("experiments/fundamentals/perceptron.csv")
        comp = rows_csv("experiments/fundamentals/competitive.csv")
        fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
        e = [int(r["epoch"]) for r in heb]
        axs[0].semilogy(e, [float(r["hebb_weight_norm"]) for r in heb], label="Hebb |w|", color=COL[3])
        axs[0].semilogy(e, [float(r["oja_weight_norm"]) for r in heb], label="Oja |w|", color=COL[0]); axs[0].legend(); axs[0].set_title("Hebbian vs Oja weight norm")
        axs[1].plot([int(r["epoch"]) for r in comp], [float(r["quantization_error"]) for r in comp], color=COL[1]); axs[1].set_title("Competitive: quantisation error")
        axs[2].plot([int(r["epoch"]) for r in per], [int(r["errors"]) for r in per], "o-", color=COL[2]); axs[2].set_title("Perceptron (error-correction): errors")
        axs[3].plot([int(r["epoch"]) for r in rbm], [float(r["reconstruction_error"]) for r in rbm], color=COL[5]); axs[3].set_title("RBM (Boltzmann, CD-1): recon. error")
        for a in axs: a.set_xlabel("epoch")
        save(fig, "16_learning_rules")
        for f in ("svd_low_rank_neu.png", "conv2d_feature_maps.png", "conv3d_volume.png", "activations.png", "rbm_hidden_filters.png",
                  "competitive_prototypes.png", "matrix_heatmaps.png"):
            if (ROOT / "experiments/fundamentals" / f).exists():
                shutil.copyfile(ROOT / "experiments/fundamentals" / f, FIG / f"17_cpp_{f}")

    # ---------------------------------------------------------------- advanced models
    tr, vae = J("models/transformer/v2/metrics.json"), J("models/vae/v2/metrics.json")
    adv = []
    if tr:
        adv += [["Transformer report encoder: test accuracy (held-out phrasing)", tr["test_accuracy"]],
                ["Transformer report encoder: test macro-F1", tr["test_macro_f1"]],
                ["Bag-of-words logistic regression baseline: test accuracy", tr["bag_of_words_logreg_test_accuracy"]],
                ["Test out-of-vocabulary token rate", tr["test_oov_token_rate"]]]
        for f in ("attention_example.png", "embeddings_pca.png"):
            shutil.copyfile(ROOT / "models/transformer/v2" / f, FIG / f"18_transformer_{f}")
    if vae:
        ag = vae["classifier_agreement"] or {}
        adv += [["CVAE val reconstruction PSNR (dB)", vae["val_psnr_db"]],
                ["CVAE samples classified as their conditioning class (judge CNN)", ag.get("synthetic_agreement")],
                ["Judge CNN accuracy on real 64px val images (reference)", ag.get("judge_accuracy_on_real_val_64px")],
                ["Mean NN L2 distance generated->train (memorisation check)", vae["memorization"]["generated_to_train_nn_l2"]],
                ["Mean NN L2 distance real val->train (reference)", vae["memorization"]["val_to_train_nn_l2"]]]
        ds = vae.get("downstream_augmentation")
        if ds:
            adv += [["SimpleCNN test acc, real train only", ds["real_only_test_accuracy"]],
                    ["SimpleCNN test acc, real + 600 synthetic (train only)", ds["real_plus_600_synthetic_test_accuracy"]]]
        for f in ("samples_by_class.png", "reconstructions.png", "latent_pca.png", "interpolation.png"):
            if (ROOT / "models/vae/v2" / f).exists():
                shutil.copyfile(ROOT / "models/vae/v2" / f, FIG / f"19_vae_{f}")
    if adv:
        sections.append({"title": "Advanced models (Requirement 9) - conceptual experiments, not validated for industrial use",
                         "columns": ["Measurement", "Value"], "rows": adv,
                         "note": (tr or {}).get("corpus_note", "") + " " + (vae or {}).get("limitations", "")})

    stats = J("datasets/splits/dataset_stats.json")
    if stats:
        n, s = stats["neu"], stats["severstal"]
        sections.append({"title": "Datasets and leakage controls", "columns": ["Dataset", "Train", "Val", "Test", "Exact cross-split duplicates", "Near-duplicate pairs (dHash)"],
                         "rows": [["NEU-DET", n["counts"]["train"], n["counts"]["val"], n["counts"]["test"], len(n["duplicates"]["exact_duplicates_across_splits"]),
                                   n["duplicates"]["near_duplicates_across_splits"]],
                                  ["Severstal subset", s["subset_counts"]["train"], s["subset_counts"]["val"], s["subset_counts"]["test"],
                                   len(s["duplicates"]["exact_duplicates_across_splits"]), s["duplicates"]["near_duplicates_across_splits"]]]})
    out = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "sections": sections}
    (ROOT / "evaluation/summary.json").write_text(json.dumps(out, indent=1))
    # Markdown rendering of the same tables for the documentation (docs/RESULTS.md).
    def fmt(v):
        return "—" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)
    md = [f"# Measured Results\n\nAuto-generated by `evaluation/build_summary.py` on {out['generated']} from the files written by the "
          "training scripts, `idi_evaluate` and `fundamentals_demo`. Do not edit by hand.\n"]
    for s in sections:
        md.append(f"\n## {s['title']}\n\n| " + " | ".join(s["columns"]) + " |\n|" + "---|" * len(s["columns"]))
        md += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in s["rows"]]
        if s.get("note"):
            md.append(f"\n_{s['note']}_")
    md.append("\n## Figures\n")
    md += [f"- `evaluation/figures/{p.name}`" for p in sorted(FIG.glob("*.png"))]
    (ROOT / "docs/RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"summary.json: {len(sections)} sections; figures: {len(list(FIG.glob('*.png')))}")


if __name__ == "__main__":
    main()
