"""Generate presentation/Industrial_Defect_Inspection.pptx from measured results.
Every number comes from evaluation/summary.json, models/deploy/manifest.json or evaluation/cpp/cpp_evaluation.json;
images come from docs/screenshots and evaluation/figures.   python presentation/build_presentation.py
"""
from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
NAVY, PANEL, TEAL, TEXT, MUTED = RGBColor(0x0A, 0x14, 0x20), RGBColor(0x11, 0x20, 0x33), RGBColor(0x22, 0xD3, 0xC5), RGBColor(0xE6, 0xF1, 0xF7), RGBColor(0x8F, 0xB3, 0xC9)
FIG, SHOT = ROOT / "evaluation/figures", ROOT / "docs/screenshots"


def J(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else {}


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def slide(title, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = NAVY
    tb = s.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.8)).text_frame
    tb.text = title; p = tb.paragraphs[0]; p.font.size = Pt(30); p.font.bold = True; p.font.color.rgb = TEXT
    if subtitle:
        q = tb.add_paragraph(); q.text = subtitle; q.font.size = Pt(14); q.font.color.rgb = TEAL
    return s


def bullets(s, items, x=0.5, y=1.5, w=12.3, h=5.5, size=18):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("• " if not it.startswith("  ") else "    – ") + it.strip(); p.font.size = Pt(size if not it.startswith("  ") else size - 3)
        p.font.color.rgb = TEXT if not it.startswith("  ") else MUTED; p.space_after = Pt(6)


def image(s, path, x, y, w=None, h=None):
    if Path(path).exists():
        s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def table(s, columns, rows, x=0.5, y=1.5, w=12.3, size=11, maxrows=14):
    rows = rows[:maxrows]
    t = s.shapes.add_table(len(rows) + 1, len(columns), Inches(x), Inches(y), Inches(w), Inches(0.35 * (len(rows) + 1))).table
    for j, c in enumerate(columns):
        cell = t.cell(0, j); cell.text = str(c); cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(0x14, 0x28, 0x3D)
        cell.text_frame.paragraphs[0].font.size = Pt(size); cell.text_frame.paragraphs[0].font.bold = True; cell.text_frame.paragraphs[0].font.color.rgb = TEAL
    for i, r in enumerate(rows, 1):
        for j, v in enumerate(r):
            cell = t.cell(i, j)
            cell.text = f"{v:.4f}" if isinstance(v, float) else ("—" if v is None else str(v))
            cell.fill.solid(); cell.fill.fore_color.rgb = PANEL if i % 2 else RGBColor(0x0F, 0x1D, 0x2E)
            cell.text_frame.paragraphs[0].font.size = Pt(size); cell.text_frame.paragraphs[0].font.color.rgb = TEXT


summary = J("evaluation/summary.json")
sec = {x["title"].split(" (")[0].split(" - ")[0]: x for x in summary.get("sections", [])}
man = J("models/deploy/manifest.json")
cpp = J("evaluation/cpp/cpp_evaluation.json")

s = slide("Industrial Surface Defect Inspection Platform", "Project 02 · Manufacturing Quality Control · C++17 / Qt 6 / ONNX Runtime / OpenCV / PyTorch")
bullets(s, ["Automated steel-surface inspection: classify, detect, segment, decide, report",
            "Deep-learning models trained in Python on an RTX 4050, deployed as ONNX in a native C++ Qt application",
            "All metrics measured on held-out test sets; prototype decision policy, not a safety certification"], y=2.2)
image(s, SHOT / "02_inspection.png", 7.3, 4.0, w=5.6)

s = slide("Industry use case & requirements")
bullets(s, ["Stakeholders: QC operators, process engineers, plant management, maintenance",
            "Functional: load image/folder → defect type, boxes, masks, confidences → PASS/REVIEW/FAIL → annotated image + JSON/CSV/PDF report + history",
            "Non-functional: CPU-only deployment, < 100 ms per 200×200 image target, offline, reproducible configuration, graceful invalid-input handling",
            "Acceptance criteria (proposed targets): accuracy ≥ 0.90, mAP@50 ≥ 0.70, IoU ≥ 0.40, FRR ≤ 10 % on val-chosen threshold",
            "Risks: dataset licensing, domain shift between datasets, Severstal strip-frame leakage, false rejects cost throughput"], size=16)

s = slide("Datasets & leakage control")
d = sec.get("Datasets and leakage controls")
if d: table(s, d["columns"], d["rows"], y=1.4)
bullets(s, ["NEU-DET: 1,800 images, 200×200, 6 classes, VOC boxes (Song & Yan, Northeastern University)",
            "Severstal: 512×256 copy, RLE masks, 4 classes merged to one binary mask (Kaggle competition data)",
            "Selection only on validation; test evaluated once; synthetic images only ever in a training set",
            "Licences: academic / non-commercial use; images are not redistributed"], y=3.0, size=15)

s = slide("Architecture")
bullets(s, ["Offline (Python, GPU): prepare_datasets → train classifier / YOLO / U-Net / Transformer / CVAE → ONNX export + parity check",
            "Selection: evaluation/select_and_deploy.py chooses models on VAL → models/deploy + manifest + config",
            "Online (C++): inspection_core library = OnnxModel · YoloDetector · DefectClassifier · DefectSegmenter · InspectionPipeline · metrics · reports",
            "Apps: idi_gui (Qt 6 dashboard) · idi_inspect (batch CLI) · idi_evaluate (C++ evaluation) · fundamentals_demo",
            "Tests: 8 CTest suites incl. real-model integration test and an offscreen GUI acceptance test"], size=16)

for key, fig in (("Classification benchmark", "03_classification_model_comparison.png"), ("Detection benchmark", "05_detection_model_comparison.png"),
                 ("Segmentation benchmark", "10_segmentation_training_curves.png")):
    if key in sec:
        s = slide(key, sec[key]["title"])
        table(s, sec[key]["columns"], sec[key]["rows"], y=1.5, size=10)
        image(s, FIG / fig, 3.2, 3.6, h=3.7)

if "Deployed C++ pipeline" in sec:
    x = sec["Deployed C++ pipeline"]
    s = slide("Deployed C++ pipeline — test results", x["note"][:150])
    table(s, x["columns"], x["rows"], y=1.5, w=8.0, size=11, maxrows=15)
    image(s, FIG / "01_confusion_matrix_deployed_classifier.png", 8.7, 1.5, w=4.4)
for key, fig in (("Robustness", "08_robustness.png"), ("Inference performance", "09_latency.png")):
    if key in sec:
        s = slide(sec[key]["title"])
        table(s, sec[key]["columns"], sec[key]["rows"], y=1.4, size=10, maxrows=10)
        image(s, FIG / fig, 1.5, 5.0 if key == "Robustness" else 4.3, h=2.4 if key == "Robustness" else 3.0)

s = slide("Image-level decision: false rejects vs misses")
image(s, FIG / "11_segmentation_reject_tradeoff.png", 0.6, 1.4, h=5.5)
if cpp:
    sg = cpp["segmentation"]
    bullets(s, [f"Reject area threshold chosen on VAL: {sg['reject_area_fraction']}",
                f"Test false-reject rate: {sg['false_reject_rate']:.3f} ({sg['defect_free_images']} defect-free images)",
                f"Test miss rate: {sg['miss_rate']:.3f} ({sg['defect_images']} defective images)",
                "Lower threshold → fewer misses, more false rejects (throughput cost)"], x=7.8, y=2.0, w=5.2, size=15)

for key, figs in (("Optimisation & generalisation ablations", ["12_optimizer_comparison_pytorch.png", "13_ablation_generalization.png"]),
                  ("C++ from-scratch MLP on NEU", ["14_optimizer_comparison_cpp_mlp.png", "15_overfitting_cpp_mlp.png"])):
    if key in sec:
        s = slide(key, sec[key]["title"][:110])
        image(s, FIG / figs[0], 0.4, 1.4, w=6.3); image(s, FIG / figs[1], 6.8, 1.4, w=6.3)
        if sec[key].get("note"): bullets(s, [sec[key]["note"][:300]], y=5.6, size=12)

s = slide("C++ mathematical sandbox & learning rules")
image(s, FIG / "17_cpp_svd_low_rank_neu.png", 0.4, 1.4, w=7.5)
image(s, FIG / "17_cpp_conv2d_feature_maps.png", 0.4, 3.3, w=7.5)
image(s, FIG / "16_learning_rules.png", 0.4, 5.0, w=12.5)
bullets(s, ["Manual: tensors, broadcasting, matmul, one-sided-Jacobi SVD, 2D/3D convolution, MLP backprop, 4 optimisers",
            "Learning rules: Hebbian, Oja, competitive, perceptron, RBM (CD-1)"], x=8.2, y=1.5, w=4.9, size=13)

if "Advanced models" in sec:
    x = sec["Advanced models"]
    s = slide("Advanced models: Transformer report encoder & conditional VAE", "Conceptual experiments — not validated for industrial use")
    table(s, x["columns"], x["rows"], y=1.4, w=7.6, size=10)
    image(s, FIG / "19_vae_samples_by_class.png", 8.3, 1.4, w=4.8)
    image(s, FIG / "18_transformer_embeddings_pca.png", 8.3, 4.4, w=4.0)

s = slide("The application")
for i, n in enumerate(["01_dashboard", "02_inspection", "05_evaluation", "07_settings"]):
    image(s, SHOT / f"{n}.png", 0.4 + (i % 2) * 6.4, 1.3 + (i // 2) * 3.1, w=6.1)

s = slide("Deployment recommendation & limitations")
rec = []
if cpp:
    c, dd, sg, p = cpp["classification"], cpp["detection"], cpp["segmentation"], cpp["performance"]
    rec = [f"Defect-type classification is strong (test accuracy {c['accuracy']:.3f}) — suitable as an operator-assist tool on NEU-like imagery",
           f"Detection (mAP@50 {dd['map50']:.3f}, mAP@50-95 {dd['map50_95']:.3f}) localises defects but box extents are ambiguous for diffuse classes",
           f"Segmentation-based reject: FRR {sg['false_reject_rate']:.2f} / miss {sg['miss_rate']:.2f} — not yet acceptable for automatic rejection",
           f"CPU end-to-end {p['end_to_end_in_memory']['mean_ms']:.1f} ms per image ({p['end_to_end_in_memory']['fps']:.0f} FPS) — real-time capable without GPU"]
bullets(s, rec + ["Recommendation: deploy as decision support with human REVIEW, collect plant data, re-validate before any automatic rejection",
                  "Limitations: two public datasets with different domains, no defect-free NEU images, residual Severstal frame leakage, unverified mirror licences"], size=15)
out = ROOT / "presentation/Industrial_Defect_Inspection.pptx"
prs.save(out)
print("saved", out, len(prs.slides), "slides")
