"""Build the editable A3 portrait poster: presentation/DefectScope_Project_Poster_Editable.pptx (one slide).
All text, cards, icons-in-circles, charts and the screenshot are separate editable PowerPoint objects.
Metrics are read from evaluation/cpp/cpp_evaluation.json at build time.
Render to PDF/PNG with presentation/render_poster.ps1 (Microsoft PowerPoint).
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
from pptx.util import Inches, Mm, Pt

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "presentation/assets"
OUT = ROOT / "presentation/DefectScope_Project_Poster_Editable.pptx"

NAVY = RGBColor(0x0B, 0x2E, 0x6B)
NAVY2 = RGBColor(0x14, 0x3F, 0x8A)
CYAN = RGBColor(0x00, 0xA8, 0xE8)
SKY = RGBColor(0x8F, 0xD8, 0xFF)
YELLOW = RGBColor(0xFF, 0xC7, 0x2C)
LIGHT = RGBColor(0xEE, 0xF4, 0xFB)
LINE = RGBColor(0xC9, 0xD8, 0xEA)
INK = RGBColor(0x17, 0x22, 0x35)
MUTED = RGBColor(0x4F, 0x60, 0x76)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT, TITLE_FONT = "Calibri", "Arial Black"

cpp = json.loads((ROOT / "evaluation/cpp/cpp_evaluation.json").read_text())
C, D, S, P = cpp["classification"], cpp["detection"], cpp["segmentation"], cpp["performance"]

prs = Presentation()
prs.slide_width, prs.slide_height = Mm(297), Mm(420)
WIDTH = 297 / 25.4
s = prs.slides.add_slide(prs.slide_layouts[6])
s.background.fill.solid()
s.background.fill.fore_color.rgb = WHITE
M = 0.45                      # side margin (in)
CW = WIDTH - 2 * M            # content width


def text(content, x, y, w, h, size=11, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=FONT,
         name=None, spacing=None):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
    for i, para in enumerate(content if isinstance(content, list) else [content]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        for t, o in (para if isinstance(para, list) else [(para, {})]):
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.color.rgb = o.get("color", color)
    return tb


def rect(x, y, w, h, fill, line=None, radius=None, name=None, shape=None):
    shp = shape or (MSO_SHAPE.ROUNDED_RECTANGLE if radius is not None else MSO_SHAPE.RECTANGLE)
    r = s.shapes.add_shape(shp, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius is not None and shp == MSO_SHAPE.ROUNDED_RECTANGLE:
        r.adjustments[0] = radius
    r.fill.solid()
    r.fill.fore_color.rgb = fill
    if line is None:
        r.line.fill.background()
    else:
        r.line.color.rgb = line
        r.line.width = Pt(1)
    r.shadow.inherit = False
    if name:
        r.name = name
    return r


def icon(name, cx, cy, d, fill=NAVY, scale=0.6):
    rect(cx - d / 2, cy - d / 2, d, d, fill, shape=MSO_SHAPE.OVAL, name=f"icon circle {name}")
    k = d * scale
    pic = s.shapes.add_picture(str(A / "poster/icons" / f"{name}.png"), Inches(cx - k / 2), Inches(cy - k / 2), Inches(k), Inches(k))
    pic.name = f"icon {name}"


def pill(label, x, y, w, h, fill, color, size=11, bold=True, line=None):
    r = rect(x, y, w, h, fill, line=line, radius=0.5, name=f"pill {label}")
    tf = r.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = label
    run.font.size, run.font.bold, run.font.color.rgb, run.font.name = Pt(size), bold, color, FONT
    return r


def arrow(x1, y1, x2, y2, color=CYAN, width=2.25):
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    ln.line.color.rgb = color
    ln.line.width = Pt(width)
    tail = etree.SubElement(ln.line._get_or_add_ln(), qn("a:tailEnd"))
    tail.set("type", "triangle")


def no_fill(el):
    sp = el.find(qn("c:spPr"))
    if sp is None:
        sp = etree.SubElement(el, qn("c:spPr"))
    for c in list(sp):
        sp.remove(c)
    etree.SubElement(sp, qn("a:noFill"))
    ln = etree.SubElement(sp, qn("a:ln"))
    etree.SubElement(ln, qn("a:noFill"))


# Navy icons for the yellow section badges: create tinted copies once.
from PIL import Image  # noqa: E402

for p in (A / "poster/icons").glob("*.png"):
    if p.stem.endswith("_navy"):
        continue
    im = Image.open(p).convert("RGBA")
    alpha = im.split()[3]
    navy = Image.new("RGBA", im.size, (0x0B, 0x2E, 0x6B, 255))
    navy.putalpha(alpha)
    navy.save(p.with_name(p.stem + "_navy.png"))


def section(title, x, y, w, ico):  # yellow badge with navy icon
    rect(x, y, w, 0.42, NAVY, radius=0.5, name=f"header {title}")
    rect(x - 0.02, y - 0.05, 0.52, 0.52, YELLOW, shape=MSO_SHAPE.OVAL, name=f"badge {title}")
    k = 0.3
    pic = s.shapes.add_picture(str(A / "poster/icons" / f"{ico}_navy.png"), Inches(x + 0.24 - k / 2), Inches(y + 0.21 - k / 2), Inches(k), Inches(k))
    pic.name = f"header icon {ico}"
    text(title, x + 0.62, y, w - 0.7, 0.42, size=15, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE, name=f"title {title}")


# ================================================================ HEADER
rect(0, 0, WIDTH, 3.05, NAVY, name="Header background")
logo = rect(M, 0.3, 1.45, 0.66, WHITE, radius=0.12, name="UPES_LOGO_SLOT - replace with the official UPES logo")
text("UPES", M, 0.3, 1.45, 0.66, size=28, bold=True, color=NAVY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
     font=TITLE_FONT, name="UPES wordmark text")
text([[("School of Computer Science (SoCS)", {"bold": True, "size": 14})], [("UPES, Dehradun", {"size": 12, "color": SKY})]],
     M + 1.65, 0.33, 4.2, 0.66, color=WHITE, anchor=MSO_ANCHOR.MIDDLE, name="School")
pill("PROJECT BASED LEARNING (PBL)", WIDTH - M - 3.25, 0.42, 3.25, 0.42, YELLOW, NAVY, size=12.5)
text([[("DEFECT", {"color": WHITE}), ("SCOPE", {"color": YELLOW})]], M, 1.02, CW, 0.95, size=62, font=TITLE_FONT,
     align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, name="Project title")
text("Industrial Surface Defect Inspection Platform", M, 1.95, CW, 0.4, size=22, bold=True, color=SKY, align=PP_ALIGN.CENTER,
     name="Full title")
text("AI-Powered Manufacturing Quality Control Using C++ and Deep Learning", M, 2.32, CW, 0.3, size=13.5,
     color=RGBColor(0xD6, 0xE4, 0xF5), align=PP_ALIGN.CENTER, name="Subtitle")
pill("BUILT WITH   C++17  •  Qt6  •  Deep Learning", (WIDTH - 4.1) / 2, 2.66, 4.1, 0.3, YELLOW, NAVY, size=11)

# ================================================================ THE CHALLENGE  /  OUR APPROACH
y0 = 3.25
LW_ = 4.05
section("THE CHALLENGE", M, y0, LW_, "warning")
challenges = [("clock", "Manual surface inspection is time-consuming"), ("mixed", "Human inspection can give inconsistent results"),
              ("magnifier", "Small, low-contrast defects can be missed"), ("repeat", "Quality control needs repeatable detection")]
for i, (ic, t) in enumerate(challenges):
    yy = y0 + 0.62 + i * 0.4
    icon(ic, M + 0.2, yy + 0.16, 0.34, fill=CYAN)
    text(t, M + 0.48, yy, LW_ - 0.5, 0.34, size=11.5, anchor=MSO_ANCHOR.MIDDLE)

AX = M + LW_ + 0.2
AW = WIDTH - M - AX
section("OUR APPROACH", AX, y0, AW, "network")
stages = [("image", "Input Image", "steel surface photo"), ("sliders", "Preprocessing", "OpenCV resize · letterbox"),
          ("network", "AI Models", "3 ONNX models"), ("chip", "C++ Inference", "ONNX Runtime"),
          ("clipboard", "Inspection Results", "boxes · masks · verdict")]
step = AW / 5
for i, (ic, t, sub) in enumerate(stages):
    cx = AX + step * (i + 0.5)
    icon(ic, cx, y0 + 0.92, 0.6, fill=NAVY if i != 2 else CYAN)
    text(t, cx - step / 2, y0 + 1.27, step, 0.25, size=11, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    text(sub, cx - step / 2, y0 + 1.5, step, 0.22, size=8.5, color=MUTED, align=PP_ALIGN.CENTER)
    if i < 4:
        arrow(cx + 0.36, y0 + 0.92, cx + step - 0.36, y0 + 0.92)
rect(AX, y0 + 1.8, AW, 0.48, LIGHT, radius=0.15, name="Approach details")
text([[("AI models  ", {"bold": True, "color": NAVY}), ("CNN classifier (GoogLeNet) · YOLOv8n detector · U-Net segmenter (ResNet-18 encoder)", {})],
      [("Deployed app  ", {"bold": True, "color": NAVY}), ("ONNX Runtime C++ · OpenCV · Qt6 GUI  —  no Python at inspection time", {})]],
     AX + 0.15, y0 + 1.83, AW - 0.25, 0.44, size=9.5, anchor=MSO_ANCHOR.MIDDLE)

# ================================================================ CENTRAL VISUAL
y1 = 5.55
section("DEFECTSCOPE IN ACTION  —  REAL C++ / Qt APPLICATION", M, y1, CW, "dashboard")
SW = 7.3
shot = s.shapes.add_picture(str(A / "screens_hd/inspection_focus.png"), Inches(M), Inches(y1 + 0.55), Inches(SW))
shot.name = "Real application screenshot - Image Inspection"
shot.line.color.rgb = NAVY
shot.line.width = Pt(1.5)
SH = SW * 1800 / 3200
callouts = [(0.7375, 0.613), (0.625, 0.50), (0.965, 0.20), (0.975, 0.405), (0.975, 0.765)]
for n, (fx, fy) in enumerate(callouts, 1):
    d = 0.27
    c = rect(M + fx * SW - d / 2, y1 + 0.55 + fy * SH - d / 2, d, d, YELLOW, line=NAVY, shape=MSO_SHAPE.OVAL, name=f"callout {n}")
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(11), True, NAVY, FONT
legend = ["Boxes + confidence", "Segmentation overlay", "PASS / REVIEW / FAIL", "Defect-type probabilities", "Per-model timing"]
lx = M
ly = y1 + 0.62 + SH
for n, t in enumerate(legend, 1):
    w = 0.25 + 0.075 * len(t)
    rect(lx, ly + 0.02, 0.22, 0.22, YELLOW, line=NAVY, shape=MSO_SHAPE.OVAL, name=f"legend dot {n}")
    text(str(n), lx, ly + 0.02, 0.22, 0.22, size=9, bold=True, color=NAVY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(t, lx + 0.27, ly, w, 0.26, size=9.5, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    lx += 0.27 + w + 0.08
RX = M + SW + 0.2
RW = WIDTH - M - RX
pred = s.shapes.add_picture(str(A / "poster/neu_predictions.png"), Inches(RX), Inches(y1 + 0.55), Inches(RW))
pred.name = "Real YOLOv8n predictions on NEU test images"
ph = RW * 2.45 / 3.3
segp = s.shapes.add_picture(str(A / "poster/severstal_segmentation.png"), Inches(RX), Inches(y1 + 0.62 + ph), Inches(RW))
segp.name = "Real U-Net segmentation on a Severstal test image"
sh2 = RW * 0.95 / 3.3
text([[("Genuine model outputs on held-out test images: ", {"bold": True, "color": NAVY}),
       ("YOLOv8n boxes with confidences on NEU-DET (top); U-Net mask vs. ground truth on Severstal (bottom).", {})]],
     RX, y1 + 0.68 + ph + sh2, RW, 0.55, size=8.5, color=MUTED)

# ================================================================ CORE FEATURES
y2 = 10.62
section("CORE FEATURES", M, y2, CW, "star")
feats = [("tag", "Defect Classification", "Identifies defect categories"),
         ("target", "Object Detection", "Locates defects with bounding boxes"),
         ("segment", "Semantic Segmentation", "Highlights damaged pixels"),
         ("dashboard", "Inspection Dashboard", "Visualises model predictions"),
         ("report", "Automated Reporting", "Saves results and inspection records")]
gap = 0.15
fw = (CW - 4 * gap) / 5
for i, (ic, t, dsc) in enumerate(feats):
    x = M + i * (fw + gap)
    rect(x, y2 + 0.5, fw, 0.98, LIGHT, line=LINE, radius=0.1, name=f"feature card {t}")
    icon(ic, x + fw / 2, y2 + 0.8, 0.46, fill=NAVY if i % 2 == 0 else CYAN)
    text(t, x + 0.06, y2 + 1.08, fw - 0.12, 0.24, size=11.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    text(dsc, x + 0.08, y2 + 1.3, fw - 0.16, 0.2, size=9, color=MUTED, align=PP_ALIGN.CENTER)

# ================================================================ MODEL PERFORMANCE  /  TECHNOLOGY STACK
y3 = 12.25
PW = 6.55
section("MODEL PERFORMANCE", M, y3, PW, "chart")
cards = [(f"{100 * C['accuracy']:.2f}%", "Classification accuracy", f"GoogLeNet · NEU-DET test ({C['images']})"),
         (f"{100 * D['map50']:.2f}%", "Detection mAP@50", f"YOLOv8n · NEU-DET test ({D['images']})"),
         (f"{100 * S['iou']:.2f}%", "Segmentation IoU", f"U-Net · Severstal test ({S['images']})"),
         (f"{P['end_to_end_in_memory']['fps']:.2f} FPS", "End-to-end throughput", "3 models · CPU only")]
cw, ch = 1.6, 0.7
for i, (v, lab, sub) in enumerate(cards):
    x = M + (i % 2) * (cw + 0.1)
    y = y3 + 0.5 + (i // 2) * (ch + 0.1)
    rect(x, y, cw, ch, LIGHT, line=LINE, radius=0.12, name=f"metric {lab}")
    text(v, x + 0.1, y + 0.04, cw - 0.2, 0.32, size=19, bold=True, color=NAVY)
    text(lab, x + 0.1, y + 0.35, cw - 0.2, 0.17, size=8.5, bold=True, color=INK)
    text(sub, x + 0.1, y + 0.51, cw - 0.2, 0.16, size=7.5, color=MUTED)
perf = [("Detector", P["detector"]["mean_ms"]), ("Classifier", P["classifier"]["mean_ms"]),
        ("Segmenter", P["segmenter"]["mean_ms"]), ("End-to-end", P["end_to_end_in_memory"]["mean_ms"])]
cd = CategoryChartData()
cd.categories = [k for k, _ in perf]
cd.add_series("ms", [round(v, 1) for _, v in perf])
gx = M + 2 * cw + 0.25
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(gx), Inches(y3 + 0.45), Inches(PW - 2 * cw - 0.25), Inches(1.55), cd)
gf.name = "Latency chart (from cpp_evaluation.json)"
chart = gf.chart
chart.has_legend = False
chart.has_title = True
chart.chart_title.text_frame.text = "Mean CPU latency per image (ms)"
tr = chart.chart_title.text_frame.paragraphs[0].runs[0].font
tr.size, tr.bold, tr.color.rgb, tr.name = Pt(10), True, NAVY, FONT
chart.font.name, chart.font.size, chart.font.color.rgb = FONT, Pt(9), INK
pl = chart.plots[0]
pl.gap_width = 40
pl.has_data_labels = True
dl = pl.data_labels
dl.number_format, dl.number_format_is_linked, dl.position = "0.0", False, XL_LABEL_POSITION.OUTSIDE_END
dl.font.size, dl.font.bold, dl.font.color.rgb = Pt(9), True, NAVY
ser = pl.series[0]
ser.format.fill.solid()
ser.format.fill.fore_color.rgb = CYAN
last = ser.points[3]
last.format.fill.solid()
last.format.fill.fore_color.rgb = NAVY
chart.category_axis.reverse_order = True
chart.category_axis.tick_labels.font.size = Pt(9)
chart.category_axis.format.line.color.rgb = LINE
chart.value_axis.visible = False
chart.value_axis.has_major_gridlines = False
chart.value_axis.maximum_scale = 110
chart.value_axis.minimum_scale = 0
no_fill(chart._chartSpace)
no_fill(chart._chartSpace.find(qn("c:chart")).find(qn("c:plotArea")))
text(f"Held-out test sets · deployed ONNX models · ONNX Runtime CPU, {cpp['threads']} threads, Intel Core i5-13450HX (WSL2) · "
     "source: evaluation/cpp/cpp_evaluation.json", M, y3 + 2.06, PW, 0.2, size=7.5, color=MUTED)

TX = M + PW + 0.2
TW = WIDTH - M - TX
section("TECHNOLOGY STACK", TX, y3, TW, "stack")
tech = ["C++17", "Qt6", "OpenCV", "ONNX Runtime", "PyTorch", "YOLO", "ResNet", "U-Net", "CMake"]
tw_, th_ = (TW - 0.2) / 3, 0.42
for i, t in enumerate(tech):
    x = TX + (i % 3) * (tw_ + 0.1)
    y = y3 + 0.52 + (i // 3) * (th_ + 0.12)
    pill(t, x, y, tw_, th_, NAVY if i < 4 else WHITE, WHITE if i < 4 else NAVY, size=11.5, line=None if i < 4 else NAVY)
text("Python is used offline for training only.", TX, y3 + 2.06, TW, 0.2, size=7.5, color=MUTED, align=PP_ALIGN.CENTER)

# ================================================================ APPLICATIONS  /  LEARNING OUTCOMES
y4 = 14.6
HW = (CW - 0.2) / 2
section("INDUSTRIAL APPLICATIONS", M, y4, HW, "factory")
apps = [("steel", "Steel manufacturing"), ("magnifier", "Surface quality inspection"),
        ("chart", "Manufacturing defect analysis"), ("flask", "Automated QC research")]
for i, (ic, t) in enumerate(apps):
    x = M + (i % 2) * (HW / 2)
    y = y4 + 0.52 + (i // 2) * 0.34
    icon(ic, x + 0.16, y + 0.14, 0.3, fill=CYAN)
    text(t, x + 0.38, y, HW / 2 - 0.4, 0.28, size=10.5, anchor=MSO_ANCHOR.MIDDLE)
text("Research prototype for operator decision support — not certified for unsupervised deployment.",
     M, y4 + 1.2, HW, 0.18, size=7.5, color=MUTED)
OX = M + HW + 0.2
section("LEARNING OUTCOMES", OX, y4, HW, "cap")
outs = ["Neural-network fundamentals in C++", "Developed and evaluated CV models", "ONNX inference in a C++ application",
        "Built a Qt graphical interface", "Testing, optimisation and evaluation"]
for i, t in enumerate(outs):
    x = OX + (i % 2) * (HW / 2)
    y = y4 + 0.52 + (i // 2) * 0.27
    rect(x + 0.04, y + 0.06, 0.16, 0.16, YELLOW, shape=MSO_SHAPE.OVAL, name="outcome bullet")
    text(t, x + 0.28, y, HW / 2 - 0.3, 0.26, size=10, anchor=MSO_ANCHOR.MIDDLE)

# ================================================================ FOOTER
fy = 420 / 25.4 - 0.46
rect(0, fy, WIDTH, 0.46, NAVY, name="Footer")
text([[("Student Name: ", {"color": SKY}), ("Mohd Anas", {"bold": True}), ("      |      SAP ID: ", {"color": SKY}),
       ("590018607", {"bold": True}), ("      |      Batch: ", {"color": SKY}), ("22", {"bold": True})]],
     M, fy, CW, 0.46, size=13, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, name="Student details")

prs.core_properties.title = "DefectScope - Industrial Surface Defect Inspection Platform (A3 poster)"
prs.save(OUT)
print("saved", OUT, "shapes:", len(s.shapes))
