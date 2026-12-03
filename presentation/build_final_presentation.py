"""Build presentation/DefectScope_Final_Presentation.pptx (exactly 8 slides).

Every number is read at build time from the project's measured outputs:
  evaluation/cpp/cpp_evaluation.json      deployed C++ pipeline on held-out test sets
  evaluation/cpp/domain_shift_*.json      defect-free Severstal behaviour
  datasets/splits/dataset_stats.json      dataset counts and duplicate checks
  models/*/metrics.json                   benchmark and research-experiment results
  experiments/fundamentals/*.json         C++ sandbox experiments
Images come from presentation/assets/screens (captured from the real Qt app by capture_screenshots.sh)
and presentation/assets/figs (make_figures.py, computed from the deployed ONNX models and logs).

  python presentation/build_final_presentation.py
"""
from __future__ import annotations

import json
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "presentation/assets"
OUT = ROOT / "presentation/DefectScope_Final_Presentation.pptx"

BG = RGBColor(0x0A, 0x14, 0x20)
PANEL = RGBColor(0x11, 0x20, 0x33)
PANEL2 = RGBColor(0x16, 0x2A, 0x40)
EDGE = RGBColor(0x24, 0x48, 0x6A)
TEXT = RGBColor(0xE6, 0xF1, 0xF7)
MUTED = RGBColor(0x8F, 0xB3, 0xC9)
TEAL = RGBColor(0x22, 0xD3, 0xC5)
CYAN = RGBColor(0x7F, 0xF7, 0xFF)
AMBER = RGBColor(0xF5, 0xB8, 0x3D)
RED = RGBColor(0xFF, 0x5C, 0x6C)
DARKTXT = RGBColor(0x04, 0x21, 0x1F)
FONT = "Calibri"


def J(p):
    return json.loads((ROOT / p).read_text())


cpp = J("evaluation/cpp/cpp_evaluation.json")
shift = J("evaluation/cpp/domain_shift_defect_free_severstal.json")
stats = J("datasets/splits/dataset_stats.json")
manifest = J("models/deploy/manifest.json")
cls_m = {a: J(f"models/classification/{a}/metrics.json") for a in ("cnn", "resnet18", "googlenet")}
det_m = {n: J(f"models/detection/{n}/metrics.json") for n in ("yolo11n", "yolov8n", "faster_rcnn_r50")}
seg_m = {a: J(f"models/segmentation/{a}/metrics.json") for a in ("unet", "resnet18_unet")}
tr_m = J("models/transformer/v2/metrics.json")
vae_m = J("models/vae/v2/metrics.json")
fund = J("experiments/fundamentals/fundamentals_summary.json")
segfig = J("presentation/assets/figs/figure_provenance.json")["segmentation_examples"]

C, D, S, P = cpp["classification"], cpp["detection"], cpp["segmentation"], cpp["performance"]


def pct(v, d=2):
    return f"{100 * v:.{d}f}%"


# ------------------------------------------------------------------------------------------------ helpers
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def new_slide(title, notes):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    if title:
        text(s, title, 0.5, 0.32, 12.3, 0.75, size=34, bold=True, color=TEXT, name="Title")
    s.notes_slide.notes_text_frame.text = notes
    return s


def text(slide, content, x, y, w, h, size=14, bold=False, color=TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         italic=False, name=None, margin=0.0, spacing=None):
    """content: str, or list of paragraphs; a paragraph is str or list of (text, {options}) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    paras = content if isinstance(content, list) else [content]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        runs = para if isinstance(para, list) else [(para, {})]
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = FONT
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = o.get("color", color)
    return tb


def box(slide, x, y, w, h, fill=PANEL, line=EDGE, radius=0.06, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None):
    sh = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        sh.name = name
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(1)
    sh.shadow.inherit = False
    sh.text_frame.text = ""
    return sh


def image(slide, rel, x, y, w=None, h=None, name=None, frame=True):
    path = ASSETS / rel
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    pic.name = name or Path(rel).stem
    if frame:
        pic.line.color.rgb = EDGE
        pic.line.width = Pt(1)
    return pic


def caption(slide, t, x, y, w, size=11, align=PP_ALIGN.LEFT):
    return text(slide, t, x, y, w, 0.3, size=size, color=MUTED, align=align, italic=False)


def badge(slide, label, x, y, w, h=0.34, fill=PANEL2, color=TEXT, size=12, bold=True):
    b = box(slide, x, y, w, h, fill=fill, line=EDGE if fill == PANEL2 else None, radius=0.5)
    tf = b.text_frame
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, FONT
    return b


def circle_num(slide, n, x, y, d=0.42, fill=TEAL, color=DARKTXT, size=14):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid()
    c.fill.fore_color.rgb = fill
    c.line.fill.background()
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), True, color, FONT
    return c


def arrow(slide, x1, y1, x2, y2, color=TEAL, width=2.0):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    ln.line.color.rgb = color
    ln.line.width = Pt(width)
    tail = etree.SubElement(ln.line._get_or_add_ln(), qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return ln


def no_fill(el):
    """Make a chart space / plot area transparent with no outline."""
    sppr = el.find(qn("c:spPr"))
    if sppr is None:
        sppr = etree.SubElement(el, qn("c:spPr"))
    for child in list(sppr):
        sppr.remove(child)
    etree.SubElement(sppr, qn("a:noFill"))
    ln = etree.SubElement(sppr, qn("a:ln"))
    etree.SubElement(ln, qn("a:noFill"))


def bar_chart(slide, x, y, w, h, cats, vals, title, number_format="0.00", colors=None, horizontal=True, max_val=None,
              label_size=11, name=None):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series(title, vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    if name:
        gf.name = name
    ch = gf.chart
    ch.has_legend = False
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    tp = ch.chart_title.text_frame.paragraphs[0]
    tp.runs[0].font.size, tp.runs[0].font.bold, tp.runs[0].font.color.rgb, tp.runs[0].font.name = Pt(13), True, TEXT, FONT
    ch.font.name = FONT
    ch.font.size = Pt(label_size)
    ch.font.color.rgb = MUTED
    plot = ch.plots[0]
    plot.gap_width = 45
    plot.vary_by_categories = False
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = number_format
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.bold, dl.font.color.rgb, dl.font.name = Pt(label_size), True, TEXT, FONT
    ser = plot.series[0]
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = TEAL
    if colors:
        for i, col in enumerate(colors):
            pt = ser.points[i]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = col
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0x1D, 0x35, 0x50)
    va.format.line.fill.background()
    va.tick_labels.font.size, va.tick_labels.font.color.rgb = Pt(10), MUTED
    va.tick_labels.number_format = number_format
    va.tick_labels.number_format_is_linked = False
    if max_val is not None:
        va.maximum_scale = max_val
        va.minimum_scale = 0
    ca.format.line.color.rgb = EDGE
    ca.tick_labels.font.size, ca.tick_labels.font.color.rgb = Pt(label_size), TEXT
    if horizontal:
        ca.reverse_order = True
        va.has_major_gridlines = False
        va.visible = False
    no_fill(ch._chartSpace)
    no_fill(ch._chartSpace.find(qn("c:chart")).find(qn("c:plotArea")))
    return gf


# ================================================================================================ SLIDE 1
s = new_slide(None, "Title slide. DefectScope is a native C++17 / Qt 6 inspection application that runs three deep-learning "
                    "models (classification, detection, segmentation) through ONNX Runtime. Screenshot: the real app inspecting a "
                    "held-out NEU test image.")
text(s, "AI-POWERED MANUFACTURING QUALITY CONTROL", 0.6, 0.95, 6.2, 0.35, size=13, bold=True, color=TEAL)
text(s, "Industrial Surface Defect Inspection Platform", 0.6, 1.35, 6.2, 1.75, size=40, bold=True, color=TEXT, name="Title")
text(s, [[("DefectScope", {"bold": True, "color": CYAN}), (" — AI-Powered Manufacturing Quality Control", {"color": TEXT})]],
     0.6, 3.15, 6.2, 0.8, size=20)
chips = [("C++17", 0.95), ("Qt 6", 0.85), ("ONNX Runtime", 1.55), ("OpenCV", 1.05), ("PyTorch", 1.1), ("Computer Vision", 1.75)]
cx = 0.6
for label, w in chips[:3]:
    badge(s, label, cx, 4.15, w); cx += w + 0.15
cx = 0.6
for label, w in chips[3:]:
    badge(s, label, cx, 4.6, w); cx += w + 0.15
text(s, [[("Presenter: ", {"color": MUTED}), ("[Your Name]", {"bold": True})],
         [("Roll No.: ", {"color": MUTED}), ("[Roll Number]", {"bold": True})],
         [("Institution: ", {"color": MUTED}), ("[Institution Name]", {"bold": True})],
         [("Academic Year 2026", {"color": MUTED})]], 0.6, 5.35, 6.0, 1.6, size=15, spacing=3)
image(s, "screens/inspection_focus.png", 7.05, 1.55, w=5.8, name="App screenshot - inspection")
caption(s, "Real DefectScope window: YOLOv8n boxes, classifier probabilities and decision on a NEU test image",
        7.05, 4.88, 5.8, size=11)

# ================================================================================================ SLIDE 2
s = new_slide("Problem Statement & Project Objectives",
              "Manual visual inspection is slow and inconsistent and small defects are easy to miss. The project builds an "
              "automated pipeline that classifies, localises and segments defects and produces traceable reports. "
              "The images at the bottom are real NEU-DET test images, one per defect class.")
box(s, 0.5, 1.3, 6.0, 3.5, name="Problem panel")
text(s, "THE PROBLEM", 0.8, 1.48, 5.4, 0.35, size=13, bold=True, color=TEAL)
problems = [("Manual inspection is time-consuming", "operators review every image by eye"),
            ("Results are inconsistent", "fatigue and subjectivity change decisions"),
            ("Small defects are easy to miss", "fine cracks and pits are low-contrast"),
            ("Automation adds repeatability", "same rule every time, with a logged trace")]
for i, (h, d) in enumerate(problems):
    yy = 1.9 + i * 0.7
    circle_num(s, i + 1, 0.8, yy + 0.02, d=0.4, size=13)
    text(s, [[(h, {"bold": True, "size": 15})], [(d, {"color": MUTED, "size": 12})]], 1.35, yy - 0.03, 5.0, 0.7)
box(s, 6.83, 1.3, 6.0, 3.5, name="Objectives panel")
text(s, "PROJECT OBJECTIVES", 7.13, 1.48, 5.4, 0.35, size=13, bold=True, color=TEAL)
objs = [("Classify", "defect type of each image"), ("Detect", "locate defects with boxes + confidence"),
        ("Segment", "mark defective pixels"), ("Visualise", "overlay predictions in a desktop app"),
        ("Report", "PASS / REVIEW / FAIL, JSON · CSV · PDF")]
for i, (h, d) in enumerate(objs):
    yy = 1.88 + i * 0.57
    badge(s, h, 7.13, yy, 1.35, h=0.4, fill=TEAL, color=DARKTXT, size=13)
    text(s, d, 8.65, yy, 4.0, 0.4, size=14, color=TEXT, anchor=MSO_ANCHOR.MIDDLE)
text(s, "REAL DEFECT EXAMPLES  ·  NEU-DET test split, 200 × 200 px grayscale", 0.5, 4.98, 12.3, 0.3, size=12, bold=True, color=TEAL)
image(s, "figs/neu_grid.png", (13.333 - 9.7) / 2, 5.33, w=9.7, name="NEU defect examples", frame=False)

# ================================================================================================ SLIDE 3
neu, sev = stats["neu"], stats["severstal"]
s = new_slide("Dataset Collection & Preprocessing",
              "Two real public datasets. NEU-DET (Northeastern University) for classification and detection; a 512 x 256 copy "
              "of the Severstal competition data for segmentation. The Magnetic Tile dataset was not used in this project. "
              "NEU split is 1224/216/360 (the NEU validation folder is the untouched test set); the Severstal subset is 70/15/15. "
              "Model selection used validation data only.")
text(s, "NEU-DET  ·  classification + detection", 0.5, 1.22, 7.6, 0.35, size=14, bold=True, color=CYAN)
image(s, "figs/neu_grid.png", 0.5, 1.6, w=7.6, name="NEU grid", frame=False)
text(s, "Severstal (512 × 256 copy)  ·  segmentation + reject decision", 0.5, 3.22, 7.6, 0.35, size=14, bold=True, color=CYAN)
image(s, "figs/severstal_grid.png", 0.5, 3.6, w=7.6, name="Severstal grid", frame=False)

# split diagram (proportional bars, numbers from dataset_stats.json)
text(s, "LEAKAGE-SAFE SPLITS (image level, seed 42)", 0.5, 5.25, 7.6, 0.3, size=12, bold=True, color=TEAL)
for row, (label, counts) in enumerate([("NEU-DET", neu["counts"]), ("Severstal subset", sev["subset_counts"])]):
    yy = 5.65 + row * 0.62
    text(s, label, 0.5, yy, 1.75, 0.45, size=13, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    total = sum(counts.values())
    xx = 2.3
    for part, col in (("train", TEAL), ("val", AMBER), ("test", RED)):
        ww = 5.8 * counts[part] / total
        b = box(s, xx, yy, ww - 0.04, 0.45, fill=col, line=None, radius=0.15)
        tf = b.text_frame
        tf.margin_left = tf.margin_right = Inches(0.03)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = f"{part} {counts[part]:,}"
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(12), True, DARKTXT, FONT
        xx += ww

# right column: dataset cards + class distribution
box(s, 8.45, 1.22, 4.4, 2.0, name="Dataset facts")
text(s, [[("NEU-DET", {"bold": True, "color": TEAL, "size": 14})],
         [(f"{sum(neu['counts'].values()):,} images · 6 classes · 300 per class", {})],
         [("200 × 200 px · Pascal VOC boxes", {"color": MUTED})],
         [("Severstal", {"bold": True, "color": TEAL, "size": 14})],
         [(f"{sev['images_available']:,} images · {sev['images_with_defect']:,} defective · {sev['defect_free']:,} clean", {})],
         [("4 classes → binary RLE mask · subset 3,000 + 1,000", {"color": MUTED})]],
     8.65, 1.32, 4.05, 1.85, size=12, spacing=1)
inst = sev["instances_per_class_full_dataset"]
bar_chart(s, 8.45, 3.35, 4.4, 1.75, [f"class {k}" for k in inst], [inst[k] for k in inst],
          "Severstal defect instances per class", number_format="#,##0", label_size=11, name="Class distribution chart")
dup_n, dup_s = neu["duplicates"], sev["duplicates"]
box(s, 8.45, 5.25, 4.4, 1.85, name="Preprocessing and leakage")
text(s, [[("Preprocessing & leakage control", {"bold": True, "color": TEAL, "size": 13})],
         [("Grey [0,1]; letterbox 320 px for YOLO; 512 × 256 for U-Net", {})],
         [(f"Exact cross-split duplicates (MD5): {len(dup_n['exact_duplicates_across_splits'])} NEU · "
           f"{len(dup_s['exact_duplicates_across_splits'])} Severstal", {})],
         [(f"Near-duplicate pairs (dHash): {dup_n['near_duplicates_across_splits']} NEU · "
           f"{dup_s['near_duplicates_across_splits']} Severstal (strip frames)", {})],
         [("Academic, non-commercial use; mirror licences unverified", {"color": AMBER})]],
     8.65, 5.33, 4.05, 1.75, size=11, spacing=1)

# ================================================================================================ SLIDE 4
s = new_slide("Proposed System Architecture & Technology Stack",
              "Online path: an image is preprocessed in C++ (OpenCV), three ONNX models run in-process through ONNX Runtime, "
              "a configurable policy decides PASS/REVIEW/FAIL, and the Qt dashboard shows results and exports reports. "
              "Offline path: PyTorch training on the RTX 4050, ONNX export with a parity check, and validation-based model selection.")
stages = [("Input image", "file · folder", None), ("Preprocessing", "OpenCV · letterbox\ngrey · resize", None),
          ("AI models", None, None), ("ONNX Runtime C++", "in-process · CPU\nsrc/inference", None),
          ("Qt 6 dashboard", "7 pages · history\nsrc/gui", None), ("Inspection report", "verdict · JSON\nCSV · PDF", None)]
xs = [0.5, 2.55, 4.6, 7.25, 9.3, 11.35]
ws = [1.6, 1.65, 2.25, 1.65, 1.65, 1.5]
for (t, d, _), x, w in zip(stages, xs, ws):
    box(s, x, 1.4, w, 2.05, fill=PANEL, name=f"Stage {t}")
    text(s, t, x + 0.08, 1.55, w - 0.16, 0.55, size=14, bold=True, color=CYAN, align=PP_ALIGN.CENTER)
    if d:
        text(s, d, x + 0.08, 2.2, w - 0.16, 1.2, size=12, color=MUTED, align=PP_ALIGN.CENTER)
for i in range(5):
    arrow(s, xs[i] + ws[i] + 0.04, 2.42, xs[i + 1] - 0.04, 2.42)
models = [("Classify", "GoogLeNet"), ("Detect", "YOLOv8n"), ("Segment", "ResNet18-U-Net")]
for i, (k, v) in enumerate(models):
    b = box(s, 4.7, 1.95 + i * 0.47, 2.06, 0.4, fill=PANEL2, radius=0.2)
    text(s, [[(k + "  ", {"color": MUTED, "size": 11}), (v, {"bold": True, "size": 12})]], 4.72, 1.95 + i * 0.47, 2.02, 0.4,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

box(s, 0.5, 3.8, 4.0, 3.05, name="Offline training panel")
text(s, "OFFLINE TRAINING (Python · GPU)", 0.75, 3.95, 3.6, 0.35, size=12, bold=True, color=TEAL)
text(s, [[("PyTorch 2.14 + CUDA on RTX 4050", {})], [("Ultralytics YOLO · torchvision backbones", {})],
         [("ONNX export + parity check (≈1e-6)", {})], [("Model selection on validation only", {})],
         [("training/  ·  evaluation/", {"color": MUTED})]], 0.75, 4.4, 3.6, 2.3, size=13, spacing=5)
box(s, 4.67, 3.8, 4.0, 3.05, name="Tech stack panel")
text(s, "TECHNOLOGY STACK", 4.92, 3.95, 3.6, 0.35, size=12, bold=True, color=TEAL)
stack = [("C++17", 0.8), ("CMake + Ninja", 1.45), ("OpenCV 4.10", 1.3), ("ONNX Runtime 1.23", 1.75), ("Qt 6.10", 1.0),
         ("PyTorch 2.14", 1.35), ("Ultralytics", 1.2), ("CTest · 8 suites", 1.6)]
cx, cy = 4.92, 4.45
for label, w in stack:
    if cx + w > 8.5:
        cx, cy = 4.92, cy + 0.5
    badge(s, label, cx, cy, w, size=12)
    cx += w + 0.12
box(s, 8.84, 3.8, 4.0, 3.05, name="Fundamentals panel")
text(s, "C++ FUNDAMENTALS SANDBOX", 9.09, 3.95, 3.6, 0.35, size=12, bold=True, color=TEAL)
text(s, [[("Tensors · broadcasting · matmul · SVD", {})], [("2D / 3D convolution (= OpenCV filter2D)", {})],
         [("MLP + backprop, gradient check", {})], [("BatchGD · SGD · Momentum · Nesterov", {})],
         [("Hebbian · Oja · competitive · perceptron · RBM", {})], [("src/fundamentals/", {"color": MUTED})]],
     9.09, 4.4, 3.6, 2.35, size=13, spacing=4)

# ================================================================================================ SLIDE 5
s = new_slide("Deep-Learning Models & Training",
              "Deployed models (top three table rows) were each chosen on validation metrics among the benchmarked candidates; "
              "test numbers were measured once. Research experiments (bottom rows) support the academic requirements but are "
              "not part of the product. Segmentation examples are at the 75th/50th/25th percentile of per-image IoU, not the best cases.")
rows = [("Classification", "GoogLeNet", f"CNN {cls_m['cnn']['test']['accuracy']:.3f} · ResNet-18 {cls_m['resnet18']['test']['accuracy']:.3f}",
         f"acc {cls_m['googlenet']['test']['accuracy']:.3f}"),
        ("Detection", "YOLOv8n", f"YOLO11n {det_m['yolo11n']['test_onnx_shared_metric']['map50']:.3f} · "
                                 f"Faster R-CNN {det_m['faster_rcnn_r50']['test_shared_metric']['map50']:.3f}",
         f"mAP50 {det_m['yolov8n']['test_onnx_shared_metric']['map50']:.3f}"),
        ("Segmentation", "ResNet18-U-Net", f"U-Net {seg_m['unet']['test']['foreground_iou']:.3f}",
         f"IoU {seg_m['resnet18_unet']['test']['foreground_iou']:.3f}"),
        ("Report encoder", "Transformer", f"bag-of-words {tr_m['bag_of_words_logreg_test_accuracy']:.3f}", f"acc {tr_m['test_accuracy']:.3f}"),
        ("Defect synthesis", "Conditional VAE", f"PSNR {vae_m['val_psnr_db']:.1f} dB",
         f"class match {vae_m['classifier_agreement']['synthetic_agreement']:.2f}"),
        ("C++ MLP", "Nesterov", "BatchGD " + f"{fund['mlp']['runs']['optimizer_BatchGD']['test_accuracy']:.3f}" + " · SGD "
         + f"{fund['mlp']['runs']['optimizer_SGD']['test_accuracy']:.3f}", f"acc {fund['mlp']['runs']['optimizer_Nesterov']['test_accuracy']:.3f}")]
tbl = s.shapes.add_table(len(rows) + 1, 4, Inches(0.5), Inches(1.3), Inches(6.45), Inches(0.36 * (len(rows) + 1))).table
tbl_el = tbl._tbl
style = tbl_el.tblPr.find(qn("a:tableStyleId"))
if style is None:
    style = etree.SubElement(tbl_el.tblPr, qn("a:tableStyleId"))
style.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"   # built-in "No Style, No Grid"
tbl.columns[0].width, tbl.columns[1].width, tbl.columns[2].width, tbl.columns[3].width = Inches(1.45), Inches(1.5), Inches(2.25), Inches(1.25)
for j, h in enumerate(["Task", "Model", "Compared with (test)", "Test result"]):
    c = tbl.cell(0, j)
    c.text = h
    c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0x14, 0x28, 0x3D)
    f = c.text_frame.paragraphs[0].runs[0].font
    f.size, f.bold, f.color.rgb, f.name = Pt(12), True, TEAL, FONT
for i, r in enumerate(rows, 1):
    for j, v in enumerate(r):
        c = tbl.cell(i, j)
        c.text = v
        c.margin_left = c.margin_right = Inches(0.06)
        c.fill.solid()
        c.fill.fore_color.rgb = PANEL if i <= 3 else RGBColor(0x0E, 0x19, 0x28)
        f = c.text_frame.paragraphs[0].runs[0].font
        f.size, f.name = Pt(11), FONT
        f.bold = j in (1, 3)
        f.color.rgb = (TEXT if i <= 3 else MUTED) if j != 3 else (CYAN if i <= 3 else MUTED)
text(s, [[("Rows 1–3: ", {"bold": True, "color": TEAL}), ("deployed in the C++ app (chosen on val)   ", {}),
          ("Rows 4–6: ", {"bold": True, "color": MUTED}), ("research experiments", {})]],
     0.5, 1.3 + 0.36 * 7 + 0.08, 6.45, 0.3, size=11, color=MUTED)
image(s, "figs/detection_examples.png", 7.25, 1.3, w=5.6, name="YOLO predictions")
caption(s, "YOLOv8n on NEU test images · dashed = ground truth · teal = prediction (conf ≥ 0.25)", 7.25, 3.03, 5.6, size=10)
image(s, "figs/training_curves.png", 0.5, 4.35, w=7.85, name="Training curves")
caption(s, "Real training logs (validation curves)", 0.5, 6.48, 7.85, size=10)
image(s, "figs/segmentation_examples.png", 8.6, 3.55, h=2.95, name="Segmentation overlay")
caption(s, "Severstal test images at the 75th / 50th / 25th percentile of IoU", 8.6, 6.55, 4.3, size=10)

# ================================================================================================ SLIDE 6
s = new_slide("DefectScope — C++ Qt Desktop Application",
              "All screenshots were captured from the running Qt application after it inspected the 18 valid demo-sample "
              "images (the 19th file is deliberately corrupt and is rejected gracefully). Main image: inspection page with "
              "YOLO boxes, segmentation overlay, classifier probabilities, decision and per-model timing.")
image(s, "screens/inspection_focus.png", 0.5, 1.25, w=7.45, name="Inspection page")
caption(s, "Image Inspection: boxes + confidences, segmentation overlay, defect type, PASS/REVIEW/FAIL, timing", 0.5, 5.47, 7.45, size=11)
image(s, "screens/dashboard.png", 8.2, 1.25, w=4.65, name="Dashboard page")
caption(s, "Dashboard: live statistics from the inspection history", 8.2, 3.9, 4.65, size=10)
image(s, "screens/evaluation.png", 8.2, 4.2, w=4.65, name="Evaluation page")
caption(s, "Evaluation dashboard: measured test results + figures", 8.2, 6.85, 4.65, size=10)
steps = ["Select image", "Run inspection", "View defects", "Save result", "Export report"]
sx = 0.5
for i, st in enumerate(steps):
    badge(s, st, sx, 5.88, 1.33, h=0.42, fill=TEAL if i == 1 else PANEL2, color=DARKTXT if i == 1 else TEXT, size=12)
    if i < 4:
        arrow(s, sx + 1.35, 6.09, sx + 1.51, 6.09, width=1.75)
    sx += 1.53
feats = [("Native C++17", 1.25), ("Qt 6 GUI", 0.95), ("ONNX Runtime", 1.3), ("Boxes + confidence", 1.6), ("History + JSON/CSV/PDF", 1.95)]
fx = 0.5
for label, w in feats:
    badge(s, label, fx, 6.55, w, h=0.36, size=11, bold=False)
    fx += w + 0.1

# ================================================================================================ SLIDE 7
s = new_slide("Experimental Results & Performance Evaluation",
              "All values from evaluation/cpp/cpp_evaluation.json, produced by idi_evaluate (the same C++ code as the GUI) on the "
              "held-out test sets: NEU-DET 360 images and Severstal 600 images, ONNX Runtime CPU with 4 threads. The C++ values equal "
              "the Python values for the same ONNX graphs. The 19.8% miss rate and 14% false-reject rate mean the system is a "
              "decision-support prototype, not ready for autonomous rejection.")
cards = [("Classification accuracy", pct(C["accuracy"]), "NEU test · 360"), ("Macro F1", pct(C["macro_f1"]), "NEU test"),
         ("Detection mAP@50", pct(D["map50"]), "NEU test · YOLOv8n"), ("mAP@50–95", pct(D["map50_95"]), "NEU test"),
         ("Segmentation IoU", pct(S["iou"]), "Severstal test · 600"), ("Dice", pct(S["dice"]), "Severstal test"),
         ("False-reject rate", pct(S["false_reject_rate"]), f"{S['defect_free_images']} defect-free images"),
         ("Defect miss rate", pct(S["miss_rate"]), f"{S['defect_images']} defective images"),
         ("End-to-end latency", f"{P['end_to_end_in_memory']['mean_ms']:.2f} ms", "3 models · CPU"),
         ("Throughput", f"{P['end_to_end_in_memory']['fps']:.2f} FPS", "in-memory · 4 threads")]
for i, (lab, val, sub) in enumerate(cards):
    col, row = i % 2, i // 2
    x, y = 0.5 + col * 2.08, 1.25 + row * 1.06
    warn = lab in ("False-reject rate", "Defect miss rate")
    box(s, x, y, 1.98, 0.96, fill=PANEL, line=AMBER if warn else EDGE, name=f"Card {lab}")
    text(s, lab, x + 0.12, y + 0.06, 1.8, 0.25, size=11, bold=True, color=MUTED)
    text(s, val, x + 0.12, y + 0.28, 1.8, 0.42, size=22, bold=True, color=AMBER if warn else CYAN)
    text(s, sub, x + 0.12, y + 0.67, 1.8, 0.25, size=10, color=MUTED)
ap = D["per_class_ap50"]
bar_chart(s, 4.85, 1.2, 4.35, 3.2, [k.replace("_", " ") for k in ap], [ap[k] for k in ap],
          "YOLOv8n AP@50 per class (NEU test)", max_val=1.0, name="Per-class AP chart")
image(s, "figs/confusion_matrix.png", 9.45, 1.2, h=3.3, name="Confusion matrix")
perf = [("Detector", P["detector"]["mean_ms"]), ("Classifier", P["classifier"]["mean_ms"]), ("Segmenter", P["segmenter"]["mean_ms"]),
        ("End-to-end", P["end_to_end_in_memory"]["mean_ms"])]
bar_chart(s, 4.85, 4.6, 4.35, 2.2, [k for k, _ in perf], [v for _, v in perf], "Mean CPU latency per image (ms)",
          number_format="0.0", colors=[TEAL, TEAL, TEAL, CYAN], name="Latency chart")
box(s, 9.45, 4.7, 3.4, 2.1, fill=PANEL, line=AMBER, name="Readiness note")
text(s, [[("Deployment readiness", {"bold": True, "color": AMBER, "size": 13})],
         [(f"{pct(S['miss_rate'], 1)} of defective images missed and {pct(S['false_reject_rate'], 1)} of good ones rejected", {})],
         [(f"Defect-free Severstal, combined policy: {shift['combined']['verdicts'].get('PASS', 0)}/"
           f"{shift['combined']['defect_free_images']} PASS (detector domain shift)", {"color": MUTED})],
         [("→ decision support with human review", {"bold": True, "color": TEXT})]],
     9.6, 4.78, 3.15, 2.0, size=11, spacing=3)
caption(s, f"Held-out test sets only · deployed ONNX models · ONNX Runtime CPU, {cpp['threads']} threads · "
           f"peak memory {P['memory_peak_mb']:.0f} MB · source: evaluation/cpp/cpp_evaluation.json", 0.5, 6.95, 12.3, size=10)

# ================================================================================================ SLIDE 8
s = new_slide("Conclusion, Limitations & Future Scope",
              "Summary of what was built and measured, the honest limitations, and the next steps needed before industrial use.")
cols = [("CONCLUSION", TEAL, ["Integrated classification, detection and segmentation in one pipeline",
                              "Native C++ Qt desktop inspection application",
                              "Automated inspection with annotated images and reports",
                              f"Evaluated on held-out real test data ({C['images']} + {S['images']} images)"]),
        ("LIMITATIONS", AMBER, [f"Detection errors: mAP@50–95 {D['map50_95']:.2f}; diffuse classes hardest",
                                f"False rejects {pct(S['false_reject_rate'], 0)} and missed defects {pct(S['miss_rate'], 0)}",
                                "Domain limits: two public datasets, no plant images",
                                "Needs further industrial validation"]),
        ("FUTURE SCOPE", CYAN, ["Live camera integration", "Higher-resolution inspection", "Improved detection recall",
                                "Edge-device deployment", "Larger industrial datasets", "Production-line testing"])]
for i, (head, col, items) in enumerate(cols):
    x = 0.5 + i * 4.18
    box(s, x, 1.3, 3.97, 3.45, name=f"{head} card")
    circle_num(s, i + 1, x + 0.25, 1.48, d=0.46, fill=col, size=15)
    text(s, head, x + 0.85, 1.5, 2.9, 0.42, size=16, bold=True, color=col, anchor=MSO_ANCHOR.MIDDLE)
    paras = []
    for it in items:
        paras.append([("•  ", {"color": col, "bold": True}), (it, {})])
    text(s, paras, x + 0.28, 2.15, 3.5, 3.2, size=14, spacing=7)
rec = box(s, 0.5, 4.95, 12.33, 0.62, fill=PANEL2, name="Recommendation")
text(s, [[("Recommendation:  ", {"bold": True, "color": TEAL}),
          ("deploy as operator-assist decision support with human review; validate on production-line data before any automatic rejection", {})]],
     0.75, 4.95, 11.9, 0.62, size=14, anchor=MSO_ANCHOR.MIDDLE)
text(s, "Thank You — Questions?", 0.5, 5.8, 12.33, 0.85, size=40, bold=True, color=TEAL, align=PP_ALIGN.CENTER,
     anchor=MSO_ANCHOR.MIDDLE, name="Closing")
text(s, "DefectScope · Industrial Surface Defect Inspection Platform · 2026", 0.5, 6.62, 12.33, 0.35, size=12, color=MUTED,
     align=PP_ALIGN.CENTER)

assert len(prs.slides) == 8, len(prs.slides)
prs.core_properties.title = "Industrial Surface Defect Inspection Platform — DefectScope"
prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
