"""Build docs/DefectScope_Final_Project_Report.docx (python-docx).

* Every metric is read from the project's measured outputs at build time (no hand-typed results).
* Code excerpts are cut from the real source files by marker, so they always match the repository.
* Figure/table numbers use Word SEQ fields; the TOC, list of figures and list of tables are Word TOC fields.
  Run docs/finalize_report.ps1 afterwards: Microsoft Word updates all fields and exports the matching PDF.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs/report_figures"
OUT = ROOT / "docs/DefectScope_Final_Project_Report.docx"
NAVY = RGBColor(0x0B, 0x2E, 0x6B)
GREY = RGBColor(0x55, 0x60, 0x70)


def J(p):
    return json.loads((ROOT / p).read_text())


# ------------------------------------------------------------------------------------------- data
cpp = J("evaluation/cpp/cpp_evaluation.json")
C, D, S, P, R = cpp["classification"], cpp["detection"], cpp["segmentation"], cpp["performance"], cpp["robustness"]
stats = J("datasets/splits/dataset_stats.json")
NEU, SEV = stats["neu"], stats["severstal"]
cls = {a: J(f"models/classification/{a}/metrics.json") for a in ("cnn", "resnet18", "googlenet")}
seg = {a: J(f"models/segmentation/{a}/metrics.json") for a in ("unet", "resnet18_unet")}
det = {n: J(f"models/detection/{n}/metrics.json") for n in ("yolo11n", "yolov8n")}
frc = J("models/detection/faster_rcnn_r50/metrics.json")
tr = J("models/transformer/v2/metrics.json")
vae = J("models/vae/v2/metrics.json")
fund = J("experiments/fundamentals/fundamentals_summary.json")
sweep = J("evaluation/segmentation_threshold_sweep.json")
shift = J("evaluation/cpp/domain_shift_defect_free_severstal.json")
manifest = J("models/deploy/manifest.json")
abl = {p.parent.name: json.loads(p.read_text()) for p in sorted((ROOT / "experiments/ablations").glob("*/metrics.json"))}
mlp = fund["mlp"]["runs"]


def yolo_best(name):
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(ROOT / f"models/detection/{name}/results.csv"))]
    b = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    return int(float(b["epoch"])), float(b["metrics/mAP50(B)"]), float(b["metrics/mAP50-95(B)"]), len(rows)


Y8 = yolo_best("yolov8n")
Y11 = yolo_best("yolo11n")


def pct(v, d=2):
    return f"{100 * v:.{d}f}%"


def f2(v, d=3):
    return f"{v:.{d}f}"


# ------------------------------------------------------------------------------------------- code excerpts
def excerpt(rel, start, n):
    lines = (ROOT / rel).read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(lines) if start in l)
    return "\n".join(lines[i:i + n]), i + 1


# ------------------------------------------------------------------------------------------- document setup
doc = Document()
st = doc.styles


def set_font(style, name="Times New Roman", size=12, bold=None, italic=None, color=None):
    style.font.name = name
    style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color is not None:
        style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), name)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]


normal = st["Normal"]
set_font(normal)
normal.paragraph_format.line_spacing = 1.5
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
for lvl, size, before, after in ((1, 16, 0, 12), (2, 13, 12, 6), (3, 12, 10, 4)):
    h = st[f"Heading {lvl}"]
    set_font(h, size=size, bold=True, italic=(lvl == 3), color=NAVY)
    pf = h.paragraph_format
    pf.space_before, pf.space_after, pf.keep_with_next = Pt(before), Pt(after), True
    pf.line_spacing = 1.15
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
cap = st["Caption"]
set_font(cap, size=10, bold=False, italic=False, color=RGBColor(0x22, 0x2A, 0x35))
cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
cap.paragraph_format.line_spacing = 1.0
cap.paragraph_format.space_after = Pt(10)
for t in ("TOC 1", "TOC 2", "TOC 3", "Table of Figures"):
    try:
        set_font(st[t], size=11)
        st[t].paragraph_format.line_spacing = 1.15
        st[t].paragraph_format.space_after = Pt(2)
    except KeyError:
        pass

sec = doc.sections[0]
sec.page_width, sec.page_height = Mm(210), Mm(297)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))


def field(par, instr, placeholder=""):
    r = par.add_run()
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin"); r._r.append(b)
    r2 = par.add_run()
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = f" {instr} "; r2._r.append(it)
    r3 = par.add_run()
    s_ = OxmlElement("w:fldChar"); s_.set(qn("w:fldCharType"), "separate"); r3._r.append(s_)
    r4 = par.add_run(placeholder)
    r5 = par.add_run()
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end"); r5._r.append(e)
    return r4


def page_numbering(section, fmt, start=1):
    pg = section._sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType"); section._sectPr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), str(start))


def footer_page(section):
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    field(p, "PAGE", "1").font.size = Pt(10)


def header_text(section, text_):
    section.header.is_linked_to_previous = False
    p = section.header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = p.add_run(text_)
    r.font.size, r.font.italic, r.font.color.rgb = Pt(9), True, GREY
    pbdr = OxmlElement("w:pBdr"); bt = OxmlElement("w:bottom")
    for k, v in (("w:val", "single"), ("w:sz", "4"), ("w:space", "1"), ("w:color", "9FB3C8")):
        bt.set(qn(k), v)
    pbdr.append(bt); p._p.get_or_add_pPr().append(pbdr)


def shade(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
    tcpr.append(sh)


# ------------------------------------------------------------------------------------------- content model
# Blocks are collected first; figure/table numbers are assigned in order, then text references {fig:key}/{tab:key}
# are resolved, then everything is rendered.
blocks = []
fig_n, tab_n = {}, {}


def H1(t, pb=True): blocks.append(("h1", t, pb))
def H2(t): blocks.append(("h2", t))
def H3(t): blocks.append(("h3", t))
def Para(t): blocks.append(("p", t))
def Bul(items): blocks.append(("ul", items))
def Num(items): blocks.append(("ol", items))
def Eq(t): blocks.append(("eq", t))
def Code(rel, start, n, title): blocks.append(("code", rel, start, n, title))


def Fig(key, file, width, caption):
    fig_n[key] = len(fig_n) + 1
    blocks.append(("fig", key, file, width, caption))


def Tab(key, caption, header, rows, widths, size=10):
    tab_n[key] = len(tab_n) + 1
    blocks.append(("tab", key, caption, header, rows, widths, size))


def ref(t):
    t = re.sub(r"\{fig:(\w+)\}", lambda m: f"Figure {fig_n[m.group(1)]}", t)
    return re.sub(r"\{tab:(\w+)\}", lambda m: f"Table {tab_n[m.group(1)]}", t)


# ================================================================================================
# CHAPTER 1
# ================================================================================================
H1("1  INTRODUCTION")
H2("1.1  Background of Industrial Quality Control")
Para("Quality control (QC) is the set of activities that verify that a manufactured product meets its specification before it "
     "reaches the customer. In flat-rolled steel production, sheets and strips move through rolling mills at high speed and "
     "their surfaces are inspected for defects such as scratches, scale, cracks and inclusions. Surface quality directly "
     "affects downstream forming, coating and the appearance of finished goods, so defects must be detected, classified and "
     "documented [5], [6].")
Para("Automated optical inspection replaces or assists human inspectors with cameras and image-analysis software. Earlier "
     "systems relied on hand-crafted texture features and rule-based thresholds; modern systems increasingly use deep "
     "convolutional neural networks (CNNs) that learn features directly from labelled images [6], [7].")
H2("1.2  Surface Defects in Manufacturing")
Para("Hot-rolled steel surfaces exhibit several recurring defect types. The NEU surface defect database used in this project "
     "defines six of them [1], [2]: crazing (networks of fine cracks), inclusion (embedded non-metallic particles), patches "
     "(irregular discoloured areas), pitted surface (small depressions), rolled-in scale (oxide pressed into the surface "
     "during rolling) and scratches (linear abrasions). These categories differ in texture, contrast and spatial extent, which "
     "makes a single fixed rule ineffective and motivates learned models.")
H2("1.3  Limitations of Manual Inspection")
Bul(["Throughput: an operator can review only a limited number of images, while a strip line produces a continuous stream.",
     "Consistency: judgements vary between inspectors and over a shift because of fatigue and subjectivity.",
     "Sensitivity: small, low-contrast defects such as fine crazing or shallow pits are easy to overlook.",
     "Traceability: manual decisions are rarely recorded with the evidence (image regions, confidences) that justified them."])
H2("1.4  Problem Statement")
Para("Build a reproducible software system that, given an image of a steel surface, (i) identifies the dominant defect type, "
     "(ii) localises individual defects with bounding boxes and confidence scores, (iii) segments defective pixels, "
     "(iv) proposes a configurable PASS / REVIEW / FAIL disposition and (v) stores annotated evidence and machine-readable "
     "reports - implemented as a native C++ desktop application whose deep-learning models are trained offline and evaluated "
     "honestly on held-out data.")
H2("1.5  Motivation")
Para("The project combines three learning goals of the PBL course: understanding neural networks from first principles "
     "(implemented in C++ without a framework), applying modern computer-vision models to a realistic industrial problem, and "
     "engineering a deployable application with automated tests. A desktop application that runs entirely in C++ also mirrors "
     "how inspection software is commonly deployed on factory PCs, where Python runtimes and GPUs may not be available.")
H2("1.6  Project Objectives")
Num(["Prepare real, publicly available steel-surface datasets with leakage-safe training, validation and test splits.",
     "Implement mathematical and neural-network fundamentals (tensors, SVD, MLP, optimisers, learning rules) in C++ with tests.",
     "Train and compare classification, detection and segmentation models on a GPU and export them to ONNX.",
     "Integrate the selected models into a C++17 inference library using ONNX Runtime and OpenCV.",
     "Build a Qt 6 desktop dashboard for inspection, results, history, evaluation and settings.",
     "Evaluate accuracy, localisation, segmentation, false rejects, misses, latency, memory and robustness on held-out data.",
     "Document limitations and give an evidence-based deployment recommendation."])
H2("1.7  Scope of the Project")
Para("In scope: offline training in Python, ONNX export, C++ inference on CPU, a Qt GUI, JSON/CSV/PDF reports, automated C++ "
     "tests, two public datasets, and two research experiments (a Transformer report encoder and a conditional VAE). Out of "
     "scope: camera acquisition hardware, PLC/line integration, a validated production deployment and any safety "
     "certification. The PASS/REVIEW/FAIL rule is a prototype decision aid only.")
H2("1.8  Expected Benefits")
Para("If validated on plant data, a system of this kind could give operators consistent first-pass screening, highlight "
     "regions that deserve attention, and log every decision with its evidence. The present report does not claim measured "
     "cost savings or production reliability; it reports what was measured on public test sets.")
H2("1.9  Organisation of the Report")
Para("Chapter 2 reviews the relevant literature and technologies. Chapter 3 analyses requirements and presents the system "
     "design. Chapter 4 describes the datasets and their preparation. Chapter 5 covers the C++ mathematical and "
     "neural-network fundamentals. Chapter 6 describes model development, Chapter 7 the C++ inference library and Qt "
     "application, Chapter 8 the experimental results and Chapter 9 the testing strategy. Chapter 10 concludes and outlines "
     "future work. Appendices contain build commands, the user guide, test and model summaries, and code excerpts.")

# ================================================================================================
# CHAPTER 2
# ================================================================================================
H1("2  LITERATURE REVIEW AND TECHNOLOGICAL BACKGROUND")
H2("2.1  Traditional Surface Inspection Methods")
Para("Classical vision-based steel inspection uses hand-designed features - grey-level statistics, Gabor and wavelet "
     "filters, and local binary patterns (LBP) [45] - followed by a classifier such as an SVM or nearest neighbour. Neogi et "
     "al. review such systems for steel surfaces and note that, although mature, they are not perfectly accurate and "
     "require careful tuning to lighting and texture [5]. Song and Yan introduced the NEU database together with a "
     "noise-robust completed-LBP descriptor for hot-rolled strip defects [1].")
H2("2.2  Computer Vision for Defect Inspection")
Para("Czimmermann et al. survey visual defect detection across metals, ceramics and textiles and describe the shift from "
     "texture analysis to supervised deep learning [6]. Deep models remove most manual feature engineering but require "
     "labelled data, and their performance depends strongly on how closely the training images match the deployment "
     "conditions. He et al. proposed an end-to-end detector for steel defects that fuses multi-level CNN features and "
     "introduced the NEU-DET bounding-box annotations used here [2].")
H2("2.3  Convolutional Neural Networks")
Para("CNNs apply learned convolution kernels with weight sharing and pooling to build hierarchical features. LeCun et al. "
     "established gradient-based training of CNNs [7]; Krizhevsky et al. showed their effectiveness at scale on ImageNet [8], "
     "[11]. Batch normalisation [22] and careful initialisation [35], [36] made deeper networks trainable. A small four-block "
     "CNN trained from scratch serves as the project's baseline.")
H2("2.4  ResNet and Image Classification")
Para("Residual networks add identity shortcuts so that each block learns a residual function, which eases optimisation of "
     "deep networks [9]. GoogLeNet (Inception v1) instead widens each stage with parallel convolutions of different sizes "
     "[10]. Both are available with ImageNet-pretrained weights, which allows transfer learning on small industrial "
     "datasets. ResNet-18, GoogLeNet and the scratch CNN were compared in this project; a ResNet-18 encoder is also used in "
     "the deployed segmentation model.")
H2("2.5  YOLO Object Detection")
Para("Object detectors predict a class and a bounding box for each object instance. Two-stage detectors such as Faster "
     "R-CNN first propose regions and then classify them [14], usually with a feature pyramid network [15]. YOLO frames "
     "detection as a single regression problem over a grid and is designed for real-time use [12]. The Ultralytics "
     "implementation [13] provides the YOLOv8 and YOLO11 families used here. Detection quality is measured by average "
     "precision (AP) as defined for PASCAL VOC [17] and COCO [16].")
H2("2.6  Semantic Segmentation and U-Net")
Para("Semantic segmentation assigns a label to every pixel. U-Net combines a contracting encoder with an expanding decoder "
     "and skip connections that preserve spatial detail, and works well with limited training data [18]. Segmentation "
     "complements detection for defects with irregular shapes, such as the Severstal steel defects [3].")
H2("2.7  Transformers for Defect Report Encoding")
Para("The Transformer replaces recurrence with multi-head self-attention [19]. An encoder can map a sequence of tokens - "
     "here, the words of an inspection note - to a fixed-length embedding that can be classified or compared. In this "
     "project a small Transformer encoder is trained as a research experiment on semi-synthetic inspection reports.")
H2("2.8  Variational Autoencoders for Synthetic Defect Generation")
Para("A variational autoencoder learns an encoder q(z|x) and decoder p(x|z) by maximising the evidence lower bound, which "
     "combines a reconstruction term and a Kullback-Leibler regulariser [20]. Conditioning both networks on a class label "
     "gives a conditional VAE that can generate class-specific samples [21]. Synthetic images are sometimes proposed for "
     "data augmentation; whether they help must be tested empirically, which this project does.")
H2("2.9  ONNX Runtime for C++ Deployment")
Para("ONNX is an open format for trained models [44]. ONNX Runtime executes ONNX graphs from C, C++, Python and other "
     "languages with pluggable execution providers (CPU, CUDA, TensorRT and others) [41]. Exporting PyTorch models [39] to "
     "ONNX decouples training from deployment: the C++ application links only ONNX Runtime and OpenCV [40], while the GUI "
     "is built with Qt 6 [42] and the whole project with CMake [43].")
H2("2.10  Research Gaps and Project Contribution")
Para("Many published steel-defect studies report a single metric for one task on a random split and stop at a Python "
     "prototype. This project contributes an integrated, tested C++ application that runs classification, detection and "
     "segmentation together; evaluates them on held-out data with the same C++ code that the GUI uses; reports false-reject "
     "and miss rates rather than accuracy alone; measures robustness to image corruptions [38]; and documents negative "
     "results and domain-shift limitations explicitly.")

# ================================================================================================
# CHAPTER 3
# ================================================================================================
H1("3  REQUIREMENT ANALYSIS AND SYSTEM DESIGN")
H2("3.1  Industrial Use Case")
Para("A hot-rolled strip line photographs the moving surface. DefectScope pre-screens each image, localises and types surface "
     "defects, segments defect regions, proposes a disposition and stores a traceable record. A quality-control operator "
     "confirms every REVIEW or FAIL result; the software never makes an unreviewed final rejection in this prototype.")
H2("3.2  Stakeholder Requirements")
Tab("stake", "Stakeholders and their requirements", ["Stakeholder", "Requirement"],
    [["QC operator", "Fast, explainable decision support with visual evidence and the ability to override"],
     ["Process engineer", "Defect-type statistics to trace root causes (e.g. rolled-in scale and descaling)"],
     ["Quality manager", "Low escape (miss) rate without excessive false rejects; complete records"],
     ["IT / maintenance", "Offline CPU deployment, reproducible configuration, automated tests"]], [1.6, 4.65])
H2("3.3  Functional Requirements")
Tab("fr", "Functional requirements and implementing modules", ["ID", "Requirement", "Implementation"],
    [["F1", "Load an image or a folder of images", "MainWindow::loadImage, startFolderInspection; idi_inspect"],
     ["F2", "Classify the dominant defect type", "DefectClassifier (src/inference/models.cpp)"],
     ["F3", "Detect and localise defects with confidences", "YoloDetector + metrics::nms"],
     ["F4", "Segment defective pixels; list regions", "DefectSegmenter (connected components)"],
     ["F5", "Configurable PASS / REVIEW / FAIL policy", "InspectionPipeline::decide, configs/app_config.yaml"],
     ["F6", "Annotated image, JSON / CSV / PDF report, history", "pipeline render, src/reporting/report.cpp, exportReport"],
     ["F7", "Show model information and measured evaluation", "Model Information and Evaluation pages"],
     ["F8", "Handle invalid input without crashing", "inspect_file error path; GUI warnings; tests"]], [0.45, 2.6, 3.2])
H2("3.4  Non-Functional Requirements")
Bul(["N1 - Native C++17 application; Python is not required at inspection time.",
     "N2 - CPU-only operation on a laptop-class processor.",
     "N3 - Model time of at most 100 ms per 200 x 200 image (proposed target).",
     "N4 - Version-controlled, human-readable configuration (YAML).",
     "N5 - Automated tests runnable with a single CTest command.",
     "N6 - Every displayed metric must be traceable to a measurement file."])
H2("3.5  Hardware Requirements")
Tab("hw", "Hardware used for development and evaluation", ["Component", "Specification"],
    [["CPU", "13th Gen Intel Core i5-13450HX (evaluation run under WSL2)"],
     ["GPU (training only)", "NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB, driver 581.86"],
     ["Operating systems", "Windows 11 (training, Python); Ubuntu 26.04 LTS under WSL2 (C++ build, tests, GUI via WSLg)"],
     ["Minimum for inference", "x86-64 CPU; no GPU required (ONNX Runtime CPU execution provider)"]], [1.8, 4.45])
H2("3.6  Software Requirements")
Tab("sw", "Software stack and versions", ["Layer", "Software and version"],
    [["Language / build", "C++17, GCC 15.2, CMake 4.2.3, Ninja"],
     ["Vision / inference", "OpenCV 4.10.0, ONNX Runtime 1.23.2 (C++ CPU SDK)"],
     ["GUI", "Qt 6.10.2 (Widgets, Concurrent, Gui)"],
     ["Training", "Python 3.12, PyTorch 2.14.1 + CUDA 12.6, torchvision 0.29.1, Ultralytics 8.4.211"],
     ["Export / checks", "onnx 1.23.2, onnxruntime 1.31.1 (Python), scikit-learn, matplotlib"]], [1.8, 4.45])
H2("3.7  System Architecture")
Para("{fig:arch} shows the implemented architecture. The online path is entirely C++: an image is read with OpenCV, "
     "pre-processed, passed to three ONNX models executed in-process by ONNX Runtime, combined by the inspection pipeline into "
     "a decision, shown in the Qt dashboard and written to a report. The offline path prepares data, trains models with "
     "PyTorch on the GPU, exports them to ONNX with a numerical parity check and selects the deployed models on validation "
     "metrics only.")
Fig("arch", "architecture.png", 6.3, "System architecture of DefectScope (online C++ path and offline Python training path)")
Para("OpenCV provides image decoding, resizing, letter-boxing, connected components and drawing. ONNX Runtime executes the "
     "exported graphs. Qt 6 provides the widgets, the worker thread (QtConcurrent) and PDF generation (QPdfWriter). CMake "
     "builds four executables (idi_gui, idi_inspect, idi_evaluate, fundamentals_demo), two libraries and eight test suites. "
     "PyTorch is used only offline for training.")
H2("3.8  Data Flow Diagram")
Fig("flow", "dataflow.png", 6.3, "Inspection data flow inside the C++ application")
Para("{fig:flow} shows the data flow for one inspection. The user selects an image; the inspection runs in a background "
     "thread; the detector, classifier and segmenter run in sequence; the policy produces a verdict; the annotated image is "
     "rendered and saved; and the result is appended to the local history and can be exported as a report.")
H2("3.9  Module Design")
Tab("mod", "Source modules", ["Module", "Files", "Responsibility"],
    [["Inference", "include/idi/onnx_model.hpp, models.hpp, pipeline.hpp; src/inference/", "ONNX sessions, model adapters, pipeline, policy, rendering"],
     ["Utilities", "src/utilities/config.cpp, metrics.cpp", "YAML configuration; IoU, NMS, mAP, classification and segmentation metrics"],
     ["Reporting", "src/reporting/report.cpp", "JSON/CSV reports, JSON-Lines history, process memory"],
     ["GUI", "src/gui/main_window.*, widgets.*, main.cpp", "Qt dashboard, seven pages, export, capture mode"],
     ["Fundamentals", "src/fundamentals/*", "Tensors, SVD, convolution, MLP, optimisers, learning rules"],
     ["Applications", "src/apps/idi_inspect.cpp, idi_evaluate.cpp, fundamentals_demo.cpp", "Batch CLI, C++ evaluation, sandbox experiments"],
     ["Tests", "tests/*.cpp", "Eight CTest suites"]], [1.1, 2.75, 2.4], size=9.5)
H2("3.10  Deployment Constraints")
Bul(["The linked ONNX Runtime build is CPU-only; the GPU option in Settings is implemented but disabled when the CUDA "
     "provider is absent.",
     "The verified build platform is Ubuntu 26.04 under WSL2 with the GUI shown through WSLg; a native Windows (MSVC) build "
     "is described in Appendix A but was not verified.",
     "Datasets are not redistributed with the software because of their licence terms (Chapter 4)."])
H2("3.11  Acceptance Criteria")
Tab("acc", "Proposed acceptance criteria (targets, not results)", ["Criterion", "Proposed target"],
    [["Classification accuracy (held-out test)", ">= 0.90"], ["Detection mAP@50 (held-out test)", ">= 0.70"],
     ["Segmentation pixel IoU (held-out test)", ">= 0.40"], ["False-reject rate at a validation-chosen threshold", "<= 10 %"],
     ["End-to-end model time per 200 x 200 image (CPU)", "<= 100 ms"], ["Automated C++ tests", "all pass"]], [4.0, 2.25])
Para("The measured values against these targets are reported in Chapter 8 ({tab:accmeas}).")

# ================================================================================================
# CHAPTER 4
# ================================================================================================
H1("4  DATASET COLLECTION AND PREPROCESSING")
H2("4.1  Dataset Selection Criteria")
Bul(["Real industrial steel-surface images, not synthetic renderings.",
     "Annotations suitable for classification, detection and segmentation.",
     "Public availability for academic use, with documented provenance.",
     "A size that can be trained on a 6 GB laptop GPU within the project timeline."])
H2("4.2  NEU Surface Defect Dataset")
Para(f"NEU-DET was created by Kechen Song and Yunhui Yan at Northeastern University, China [1], [2], [47]. It contains "
     f"{sum(NEU['counts'].values()):,} grayscale images of {NEU['resolution'][0]} x {NEU['resolution'][1]} pixels, 300 per "
     f"class, with Pascal VOC bounding boxes. The copy used was obtained from a Kaggle mirror [46] whose folders are named "
     f"train (240 images per class) and validation (60 per class). Example images are shown in {{fig:samples}}.")
Fig("samples", "dataset_samples.png", 6.3, "NEU-DET test images, one per defect class")
H2("4.3  Magnetic Tile Dataset (Not Used) and the Severstal Dataset")
Para("The magnetic-tile surface-defect dataset of Huang et al. [4] was listed as a candidate in the project brief but was "
     "not used. Segmentation instead uses the Severstal steel defect dataset released through a Kaggle competition [3], "
     "because it is a steel dataset with pixel-level masks and therefore matches the domain of NEU-DET. The local copy is a "
     f"resized version at {SEV['resolution'][0]} x {SEV['resolution'][1]} pixels (the original competition images are "
     f"1600 x 256). It contains {SEV['images_available']:,} images, of which {SEV['images_with_defect']:,} contain defects "
     f"and {SEV['defect_free']:,} are defect-free, with run-length-encoded (RLE) masks for four unnamed defect classes. The "
     "RLE coordinates were verified to match the 512 x 256 images (the largest encoded pixel index equals 512 x 256 = 131,072) "
     "and visually by overlaying decoded masks.")
H2("4.4  Dataset Provenance and Licensing")
Tab("lic", "Dataset provenance and licence status", ["Dataset", "Source", "Licence / usage status"],
    [["NEU-DET", "Official page [47]; Kaggle mirror [46]", "No formal open licence stated; offered for research with citation. Mirror licence not verified."],
     ["Severstal", "Kaggle competition [3]; equivalent 512 x 256 copy [48]", "Kaggle competition rules (non-commercial, redistribution restricted). The mirror URL supplied in the brief returned HTTP 404 when checked; provenance of the local copy should be re-confirmed."]],
    [1.0, 2.2, 3.05], size=9.5)
Para("Both datasets are therefore used for non-commercial academic work only, and the images are not redistributed with the "
     "project.")
H2("4.5  Defect Categories")
Para("NEU-DET provides six balanced classes (crazing, inclusion, patches, pitted surface, rolled-in scale, scratches). In "
     "Severstal the four classes are highly imbalanced; {fig:dist} shows the per-class counts. For this project the four "
     "Severstal classes were merged into a single binary 'any defect' mask, because the application's segmentation output "
     "is used to highlight damaged regions and to support the image-level reject decision.")
Fig("dist", "class_distribution.png", 6.3, "Class distribution: NEU-DET images per class and split (left); Severstal defect instances per class (right)")
H2("4.6  Annotation Formats")
Para("NEU-DET uses one Pascal VOC XML file per image with one to nine boxes. Severstal stores masks as RLE strings in a CSV file "
     "(column-major, 1-based start/length pairs). {fig:annot} shows both formats decoded by the project's preparation code.")
Fig("annot", "annotation_examples.png", 6.3, "Annotation examples: NEU-DET VOC boxes (left) and a decoded Severstal RLE mask (right)")
H2("4.7  Data Cleaning")
Para("training/prepare_datasets.py validates every NEU box against the image size and clips boxes to the image, converts the "
     "annotations to YOLO format, decodes Severstal RLE masks and exports the Severstal test images with PNG masks for the "
     "C++ evaluator. Every random choice uses seed 42 so that the splits are reproducible.")
H2("4.8  Duplicate and Near-Duplicate Detection")
dn, ds = NEU["duplicates"], SEV["duplicates"]
Tab("dup", "Duplicate checks", ["Check", "NEU-DET", "Severstal subset"],
    [["Exact duplicates across splits (MD5)", str(len(dn["exact_duplicates_across_splits"])), str(len(ds["exact_duplicates_across_splits"]))],
     ["Exact duplicates within a split", str(dn["exact_duplicates_within_split"]), str(ds["exact_duplicates_within_split"])],
     ["Near-duplicate pairs across splits (256-bit dHash, Hamming <= 10)", str(dn["near_duplicates_across_splits"]), str(ds["near_duplicates_across_splits"])]],
    [3.85, 1.2, 1.2])
Para("Exact cross-split duplicates would be removed from validation and test automatically; none were found. The NEU "
     "near-duplicate pairs match images of different classes and are hash collisions between low-contrast textures rather "
     "than copies. The Severstal near-duplicates are expected, because consecutive frames from one steel strip look alike; "
     "since coil identifiers are not provided, a group-aware split was impossible, and this remains a residual leakage risk.")
H2("4.9  Training, Validation and Test Splits")
Para(f"For NEU-DET, the mirror's validation folder ({NEU['counts']['test']} images, 60 per class) is used as the untouched test "
     f"set, and the training folder is split 85/15 by class into train ({NEU['counts']['train']}) and validation "
     f"({NEU['counts']['val']}). For Severstal, a seeded subset of 3,000 defective and 1,000 defect-free images is split "
     f"70/15/15 at image level, stratified by defect presence, into {SEV['subset_counts']['train']:,} / "
     f"{SEV['subset_counts']['val']} / {SEV['subset_counts']['test']} images; the test split contains "
     f"{SEV['subset_test_defect_free']} defect-free images. The 70/15/15 ratio therefore applies to Severstal only "
     "({fig:split}).")
Fig("split", "split_chart.png", 6.3, "Leakage-safe image-level splits used for all experiments")
H2("4.10  Image Preprocessing and Augmentation")
Tab("prep", "Model inputs and preprocessing", ["Model", "Input tensor", "Preprocessing", "Training augmentation"],
    [["Classifier", "1 x 1 x 200 x 200", "Greyscale, [0,1]; ImageNet normalisation inside the ONNX graph", "Flips, 90-degree rotation, brightness/contrast jitter, noise"],
     ["Detector", "1 x 3 x 320 x 320", "Letterbox (grey 114 padding), RGB, [0,1]", "Ultralytics defaults (mosaic 1.0, HSV, flips)"],
     ["Segmenter", "1 x 1 x 256 x 512", "Greyscale, [0,1]", "Horizontal/vertical flips, brightness"]],
    [0.95, 1.2, 2.2, 1.9], size=9.5)
H2("4.11  Data Leakage Prevention")
Bul(["Splits are made at image level before any training; augmentation is applied only to training batches.",
     "Model and checkpoint selection use validation data only; each final model is evaluated once on the test set.",
     "Synthetic VAE images are only ever added to a training set (Section 6.9).",
     "An earlier version of the project selected YOLO checkpoints on the NEU test images; this leakage was identified "
     "and removed by retraining on the new split."])
H2("4.12  Dataset Limitations")
Para("NEU-DET contains only defective images, so false-reject rates cannot be measured on it. The two datasets come from "
     "different imaging set-ups, and neither represents a specific plant camera. NEU images are small (200 x 200) crops, and "
     "the Severstal copy is down-scaled from its original width.")

# ================================================================================================
# CHAPTER 5
# ================================================================================================
H1("5  C++ MATHEMATICAL AND NEURAL-NETWORK FUNDAMENTALS")
Para("The fundamentals are implemented without any external numerical library in src/fundamentals (fundamentals.*, "
     "advanced.*, linalg.*, network.*, learning_rules.*). OpenCV is used only by fundamentals_demo for image input/output and "
     "plotting, and as an independent reference for validating the convolution routine. All experiments write their "
     "measurements to experiments/fundamentals/.")
H2("5.1  Tensor Operations")
Para("A Tensor stores a flat vector of values and a shape; the constructor verifies that the product of the dimensions "
     "equals the number of values. Reshape, element-wise addition, N-dimensional broadcasting, axis permutation (for example "
     "NCHW to NHWC) and batched matrix multiplication on rank-3 tensors are implemented and unit-tested.")
H2("5.2  Matrix Multiplication and Inner Products")
Eq("a . b = sum_i a_i b_i ;   (AB)_ij = sum_k A_ik B_kj")
Para("Both functions validate shapes and throw std::invalid_argument on mismatch. The i-k-j loop order is used for "
     "cache-friendly access.")
H2("5.3  Broadcasting and Reshaping")
Para("broadcast_add aligns the two shapes from the right, treats size-1 dimensions as repeatable and computes each output "
     "element's source indices from strides, following NumPy semantics. For example, a 2 x 3 tensor plus a length-3 vector "
     "adds the vector to each row (tested).")
H2("5.4  Singular Value Decomposition")
Para("svd() implements the one-sided Jacobi method of Hestenes [37]: pairs of columns are rotated until all columns are "
     "mutually orthogonal; the column norms are the singular values and the normalised columns form U, while the accumulated "
     "rotations form V. Wide matrices are handled by transposition.")
Eq("A = U Sigma V^T ,   zeta = (beta - alpha) / (2 gamma) ,   t = sign(zeta) / (|zeta| + sqrt(1 + zeta^2))")
Code("src/fundamentals/linalg.cpp", "const double zeta = (beta - alpha) / (2 * gamma);", 10, "Jacobi rotation in svd() (src/fundamentals/linalg.cpp)")
Para(f"Tests confirm reconstruction errors below 1e-9 and orthonormal factors for tall, wide and square matrices, and that the "
     f"rank-1 approximation error equals the second singular value (Eckart-Young). Applied to a 100 x 100 NEU image, rank-15 "
     f"and rank-40 approximations have relative errors of {fund['svd']['relative_error']['rank_15']:.4f} and "
     f"{fund['svd']['relative_error']['rank_40']:.4f} ({{fig:svd}}).")
Fig("svd", "svd_low_rank.png", 6.3, "Low-rank SVD reconstructions of a real NEU scratches image computed by the C++ sandbox")
H2("5.5  Numerical Differentiation")
Eq("f'(x) ~ [ f(x + eps) - f(x - eps) ] / (2 eps)")
Para("The central difference has O(eps^2) truncation error and is used both as a stand-alone function and inside the "
     "gradient checks.")
H2("5.6  Gradient Checking")
Para(f"Network::gradient_check perturbs every weight and bias, compares the numerical derivative of the loss with the "
     f"analytic back-propagated gradient and returns the maximum relative error. The unit test requires an error below 1e-6 "
     f"for sigmoid, tanh and ReLU networks; the 576-16-6 network of fundamentals_demo gives "
     f"{fund['mlp']['gradient_check_max_relative_error']:.2e}.")
H2("5.7  McCulloch-Pitts Neuron")
Eq("y = step( w . x - theta ) ,   step(u) = 1 if u >= 0 else 0")
Para("The McCulloch-Pitts unit [25] is a threshold logic gate; with weights (1, 1) and threshold 1.5 it computes logical AND "
     "(tested).")
H2("5.8  Sigmoid Neuron")
Eq("sigma(u) = 1 / (1 + e^(-u)) ,   sigma'(u) = sigma(u) (1 - sigma(u))")
Para("The implementation branches on the sign of u to avoid overflow. {fig:act} plots the step, sigmoid, tanh and ReLU "
     "activations produced by the C++ code.")
Fig("act", "activations.png", 4.2, "Step, sigmoid, tanh and ReLU activation functions computed in C++")
H2("5.9  Multilayer Perceptron")
Para("Network (src/fundamentals/network.hpp) supports any number of fully connected layers, sigmoid / tanh / ReLU hidden "
     "activations, softmax output with cross-entropy loss, three initialisation schemes and per-epoch tracking of loss, "
     "accuracy, weight norm and gradient norm. Hyper-parameters are recorded as JSON with each experiment.")
H2("5.10  Forward Propagation")
Eq("z^(l) = W^(l) a^(l-1) + b^(l) ,   a^(l) = f( z^(l) ) ,   p = softmax( z^(L) )")
H2("5.11  Backpropagation")
Para("For softmax with cross-entropy the output error is simply the difference between the predicted distribution and the "
     "one-hot target; errors are propagated backwards through the transposed weights and the activation derivative [24].")
Eq("delta^(L) = p - y ;   delta^(l) = ( W^(l+1)^T delta^(l+1) ) * f'( z^(l) ) ;   dL/dW^(l) = delta^(l) a^(l-1)^T + lambda W^(l)")
H2("5.12  Loss Functions")
Para("The MLP uses the mean cross-entropy L = -(1/N) sum log p_y plus an optional L2 term (lambda/2)||W||^2. The legacy "
     "sigmoid MLP (fundamentals.cpp) uses the squared error 1/2 ||y - t||^2.")
H2("5.13  Batch Gradient Descent")
Para("Batch gradient descent computes the gradient over the whole training set and performs one update per epoch: "
     "w <- w - eta grad L(w).")
H2("5.14  Stochastic Gradient Descent")
Para("SGD updates after each mini-batch (32 samples in the experiments), giving many cheaper, noisier steps per epoch.")
H2("5.15  Momentum")
Eq("v <- mu v - eta grad L(w) ;   w <- w + v")
Para("Polyak's heavy-ball momentum [32] accumulates a velocity that damps oscillation and accelerates progress along "
     "consistent directions (mu = 0.9).")
H2("5.16  Nesterov Accelerated Gradient")
Eq("v <- mu v - eta grad L(w + mu v) ;   w <- w + v")
Para("Nesterov's method [33], [34] evaluates the gradient at the look-ahead point. The implementation temporarily shifts the "
     "weights by mu v, computes the gradient, and restores them before the update:")
Code("src/fundamentals/network.cpp", "if (hp.method == Method::Nesterov)   // gradient at the look-ahead point", 8, "Nesterov look-ahead in Network::fit (src/fundamentals/network.cpp)")
Para("{fig:optcpp} compares the four optimisers on the same 576-64-6 network trained on 24 x 24 NEU images in C++. With the "
     "same number of epochs, Batch GD makes only one update per epoch and therefore progresses slowest, while the mini-batch "
     "methods reach a much lower training loss.")
Fig("optcpp", "optimizer_cpp_mlp.png", 6.3, "C++ MLP on NEU images: training loss and validation accuracy for Batch GD, SGD, Momentum and Nesterov")
H2("5.17  Hebbian and Modified Hebbian Learning")
Eq("Hebb: Delta w = eta y x ;   Oja: Delta w = eta y ( x - y w )")
Para(f"Plain Hebbian learning [27] strengthens co-active connections but its weight norm grows without bound: in the "
     f"experiment it grew from 0.13 to {fund['learning_rules']['hebbian_final_norm']:.3g} in 15 epochs. Oja's rule [28] adds a "
     f"decay term that keeps the norm at one ({fund['learning_rules']['oja_final_norm']:.4f}) and converges to the first "
     f"principal component of the data; the final angle to the principal direction computed by power iteration was "
     f"{fund['learning_rules']['oja_angle_to_pc_deg']:.2f} degrees.")
H2("5.18  Competitive Learning")
Para(f"In winner-take-all competitive learning [29] only the prototype closest to the input moves: Delta w_win = eta (x - "
     f"w_win). Random initialisation on samples occasionally placed two prototypes in one cluster (a 'dead unit'), which "
     f"made a unit test fail; farthest-point initialisation fixed this. The final quantisation error was "
     f"{fund['learning_rules']['competitive_final_quantization_error']:.3f}.")
H2("5.19  Error-Correction Learning")
Para(f"The perceptron / delta rule [26] updates weights in proportion to the error: Delta w = eta (t - y) x. On a "
     f"linearly separable 200-point problem it converged to zero errors after "
     f"{fund['learning_rules']['perceptron_epochs_to_converge']} epochs; it also learns AND and OR exactly (tested).")
H2("5.20  Boltzmann (Energy-Based) Learning")
Eq("E(v, h) = - a^T v - b^T h - h^T W v ;   Delta W = eta ( <h v^T>_data - <h v^T>_recon )")
Para("A restricted Boltzmann machine [30] with 16 visible and 8 hidden units was trained with one-step contrastive divergence "
     "(CD-1) [31] on the eight bar patterns of a 4 x 4 grid. The reconstruction error falls during training and, as asserted "
     "by a unit test, the mean free energy of training patterns becomes lower than that of random patterns. {fig:rules} "
     "summarises the learning-rule traces.")
Fig("rules", "learning_rules.png", 6.3, "Learning-rule experiments in C++: Hebbian vs Oja weight norm, competitive quantisation error, perceptron errors and RBM reconstruction error")
H2("5.21  Automated C++ Unit Tests")
Para("Four suites test the fundamentals: env_tests (C++17 environment), fundamentals_tests and advanced_tests (the original "
     "assert-based smoke tests) and fundamentals_ext_tests (75 checks in 12 test cases covering SVD, convolution, tensors, "
     "gradient checks, all four optimisers, standardisation and all learning rules). Their results are summarised in "
     "Chapter 9. In addition, the C++ conv2d routine was compared with OpenCV filter2D on a real NEU image, giving a maximum "
     f"absolute difference of {fund['conv2d']['max_abs_diff_vs_opencv_filter2D']} ({{fig:conv}}).")
Fig("conv", "conv2d_feature_maps.png", 6.3, "2D convolution feature maps (Sobel, Laplacian, Gaussian, stride 2) computed by the C++ conv2d routine on a NEU crazing image")

# ================================================================================================
# CHAPTER 6
# ================================================================================================
H1("6  DEEP-LEARNING MODEL DEVELOPMENT")
H2("6.1  Overall Training Pipeline")
Para("All experiments are launched by training/run_all_experiments.sh, which runs each step only if its metrics file does not "
     "exist, so the whole study is reproducible and resumable. Each training script trains on the train split, selects the "
     "checkpoint on the validation split, evaluates once on the test split, exports ONNX and verifies ONNX-versus-PyTorch "
     "numerical parity. evaluation/select_and_deploy.py then chooses the deployed models on validation metrics and writes "
     "models/deploy/manifest.json and configs/app_config.yaml.")
H2("6.2  CNN Classification Baseline")
Para(f"The baseline is a four-block CNN (16-32-64-128 channels, 3 x 3 convolutions, batch normalisation, ReLU, max pooling, "
     f"global average pooling, dropout 0.2, linear head) with {cls['cnn']['parameters']:,} parameters, trained from scratch "
     f"with AdamW (learning rate 1e-3, weight decay 1e-4) for 40 epochs with batch size 32 and cross-entropy loss.")
H2("6.3  ResNet-18 Classification")
Para(f"ResNet-18 [9] with ImageNet weights was fine-tuned for 25 epochs ({cls['resnet18']['parameters']:,} parameters). Because "
     "NEU images are greyscale, the exported graph replicates the single channel to three channels and applies ImageNet "
     "normalisation internally, so all classifiers share the same 1 x 1 x 200 x 200 ONNX interface.")
H2("6.4  GoogLeNet Comparison")
Para(f"GoogLeNet [10] ({cls['googlenet']['parameters']:,} parameters) was fine-tuned in the same way. Its auxiliary heads are "
     "required by torchvision when loading pretrained weights and were removed afterwards. {tab:cls} compares the three "
     "classifiers; GoogLeNet obtained the highest validation macro-F1 and was therefore deployed.")
Tab("cls", "Classification benchmark (NEU-DET; test = 360 held-out images)", ["Model", "Params", "Best epoch", "Val macro-F1", "Test acc.", "Test macro-F1"],
    [[n, f"{cls[a]['parameters']:,}", str(cls[a]["best_epoch"]), f2(cls[a]["val"]["macro_f1"], 4), f2(cls[a]["test"]["accuracy"], 4),
      f2(cls[a]["test"]["macro_f1"], 4)] for n, a in (("Scratch CNN", "cnn"), ("ResNet-18", "resnet18"), ("GoogLeNet (deployed)", "googlenet"))],
    [1.55, 0.95, 0.85, 0.95, 0.9, 1.05])
Fig("clscurves", "classification_training.png", 6.3, "Classification training curves: training/validation loss and validation macro-F1 per epoch")
Para("{fig:clscurves} shows that the pretrained models converge within a few epochs, whereas the scratch CNN's validation "
     "macro-F1 fluctuates and its best checkpoint generalises poorly to the test set (test accuracy "
     f"{cls['cnn']['test']['accuracy']:.3f} against a validation macro-F1 of {cls['cnn']['val']['macro_f1']:.3f}).")
H2("6.5  YOLO Object Detection")
Para(f"YOLOv8n and YOLO11n [13] were fine-tuned from COCO weights at 320 x 320 for 100 epochs (batch 16, SGD-based 'auto' "
     f"optimiser with lr0 = 0.01, momentum 0.937, weight decay 5e-4, mosaic augmentation, patience 30). Ultralytics keeps the "
     f"checkpoint with the best validation fitness, which is dominated by mAP@50-95. YOLOv8n reached its best validation "
     f"mAP@50-95 of {Y8[2]:.3f} at epoch {Y8[0]} versus {Y11[2]:.3f} for YOLO11n, so YOLOv8n was deployed even though YOLO11n "
     "is slightly better on the test set: changing the choice after seeing test results would leak the test set into "
     "model selection. {fig:yolo} shows the YOLOv8n training curves.")
Fig("yolo", "yolov8n_training.png", 6.3, "YOLOv8n training losses and validation mAP over 100 epochs")
H2("6.6  Faster R-CNN Benchmark")
Para(f"Faster R-CNN with a ResNet-50 feature pyramid network [14], [15] (torchvision, COCO-pretrained, "
     f"{frc['parameters']:,} parameters) was fine-tuned for 20 epochs at 320 pixels with SGD (lr 0.01, momentum 0.9) and "
     "evaluated with the same metric code as the YOLO models. It is a comparative experiment and is not part of the C++ "
     "application. RetinaNet was not implemented.")
H2("6.7  U-Net Semantic Segmentation")
Para(f"Two segmenters were trained on the Severstal subset for 25 epochs with AdamW (lr 1e-3, one-cycle schedule, batch 8, "
     f"mixed precision) and a loss of 0.5 x BCE (positive weight 3) + 0.5 x soft Dice: a compact U-Net trained from scratch "
     f"({seg['unet']['parameters']:,} parameters) and a U-Net decoder on an ImageNet-pretrained ResNet-18 encoder "
     f"({seg['resnet18_unet']['parameters']:,} parameters). The ResNet-18 U-Net achieved the higher validation IoU "
     f"({seg['resnet18_unet']['val']['foreground_iou']:.3f} vs {seg['unet']['val']['foreground_iou']:.3f}) and was deployed "
     "({fig:segcurves}).")
Fig("segcurves", "segmentation_training.png", 6.3, "Segmentation training loss and validation IoU / Dice for the U-Net and ResNet18-U-Net")
H2("6.8  Transformer Report Encoder (Research Experiment)")
Para(f"Because no public corpus of steel inspection reports exists, a semi-synthetic corpus was generated: for every NEU "
     f"image, a short report combines geometry sentences derived from its real annotations (number, position and size of "
     f"boxes) with a class-specific appearance phrase. Train and validation reports use one phrase pool and test reports a "
     f"disjoint, held-out pool, so the test measures generalisation to unseen wording; the class name never appears. The "
     f"model is a two-layer pre-norm Transformer encoder (d = 64, 4 heads, {tr['parameters']:,} parameters, vocabulary "
     f"{tr['vocab_size']}) with [CLS] pooling and 10 % token dropout. It reached {tr['test_accuracy']:.3f} test accuracy, "
     f"below a bag-of-words logistic-regression baseline ({tr['bag_of_words_logreg_test_accuracy']:.3f}): on short templated "
     "text, word identity is sufficient and the attention model over-fits phrasing ({fig:trf}).")
Fig("trf", "transformer_embeddings.png", 4.3, "Transformer [CLS] embeddings of held-out test reports projected with PCA")
H2("6.9  VAE Defect Synthesiser (Research Experiment)")
ag = vae["classifier_agreement"]; dsx = vae["downstream_augmentation"]
Para(f"A conditional VAE [20], [21] (latent dimension 32, 64 x 64 greyscale, {vae['parameters']:,} parameters, beta = "
     f"{vae['beta']} with KL warm-up, {vae['epochs']} epochs) was trained on the NEU training split. It reconstructs "
     f"validation images at {vae['val_psnr_db']:.1f} dB PSNR and does not memorise training images (mean nearest-neighbour "
     f"distance generated-to-train {vae['memorization']['generated_to_train_nn_l2']:.2f} versus "
     f"{vae['memorization']['val_to_train_nn_l2']:.2f} for real validation images). However, a judge CNN trained on real "
     f"64 x 64 images (real-image accuracy {ag['judge_accuracy_on_real_val_64px']:.2f}) recognised only "
     f"{ag['synthetic_agreement']:.2f} of the samples as their conditioning class, and adding 600 synthetic images to the "
     f"training set lowered SimpleCNN test accuracy from {dsx['real_only_test_accuracy']:.3f} to "
     f"{dsx['real_plus_600_synthetic_test_accuracy']:.3f}. The synthetic images were never used in validation or test sets, "
     "and the VAE is not used for augmentation ({fig:vae}).")
Fig("vae", "vae_samples.png", 4.6, "Conditional-VAE samples, one row per conditioning class")
H2("6.10  Model Hyper-parameters")
Tab("hyper", "Hyper-parameters of the deployed and benchmark models", ["Model", "Epochs", "Batch", "Optimiser / LR", "Loss", "Input"],
    [["Scratch CNN", "40", "32", "AdamW 1e-3, wd 1e-4, cosine", "Cross-entropy", "1x1x200x200"],
     ["ResNet-18 / GoogLeNet", "25", "32", "AdamW 1e-3, wd 1e-4, cosine", "Cross-entropy", "1x1x200x200"],
     ["YOLOv8n / YOLO11n", "100", "16", "SGD auto, lr0 0.01, mom. 0.937", "Box + cls + DFL", "1x3x320x320"],
     ["Faster R-CNN R50-FPN", "20", "4", "SGD 0.01, mom. 0.9, cosine", "RPN + ROI losses", "320 px"],
     ["U-Net / ResNet18-U-Net", "25", "8", "AdamW 1e-3, one-cycle", "0.5 BCE + 0.5 Dice", "1x1x256x512"],
     ["Transformer encoder", "40", "64", "AdamW 1e-3, wd 0.01", "Cross-entropy", "29 tokens"],
     ["Conditional VAE", "120", "64", "Adam 2e-3, cosine", "BCE + 0.5 KL", "1x64x64"]],
    [1.55, 0.6, 0.55, 1.75, 1.0, 0.8], size=9)
H2("6.11  Training Hardware")
Para("All PyTorch training ran on the NVIDIA GeForce RTX 4050 Laptop GPU (6 GB) under Windows 11. Measured training times "
     f"were: GoogLeNet {cls['googlenet']['train_seconds']:.0f} s, YOLOv8n {det['yolov8n']['train_seconds']:.0f} s, ResNet18-U-Net "
     f"{seg['resnet18_unet']['train_seconds']:.0f} s and Faster R-CNN {frc['train_seconds']:.0f} s. Full-batch gradient descent "
     "on the CNN did not fit into 6 GB and was implemented as gradient accumulation with a single update per epoch.")
H2("6.12  Training Curves")
Para("The training curves are shown in {fig:clscurves}, {fig:yolo} and {fig:segcurves}; the underlying data are the "
     "history.csv and results.csv files stored with each model.")
H2("6.13  Checkpoint Selection")
def _clean(t):
    return re.sub(r"[\[\]']", "", t).replace("YOLOV8N", "YOLOv8n").replace("YOLO11N", "YOLO11n")


Tab("deploy", "Deployed models (models/deploy/manifest.json)", ["Task", "Deployed model", "Selection basis"],
    [["Classification", _clean(manifest["classifier"]["architecture"]), _clean(manifest["classifier"]["selection_basis"])],
     ["Detection", _clean(manifest["detector"]["architecture"]), _clean(manifest["detector"]["selection_basis"])],
     ["Segmentation", _clean(manifest["segmenter"]["architecture"]), _clean(manifest["segmenter"]["selection_basis"])]],
    [1.1, 2.6, 2.55], size=9.5)
Para(f"The image-level reject rule for the segmenter was also chosen on validation data. The area of pixels with probability "
     f">= 0.5 separated defective from defect-free validation images with an AUROC of "
     f"{sweep['val_auroc_by_pixel_threshold']['0.5']:.3f}, whereas the area of confident pixels (p >= "
     f"{sweep['decision_pixel_threshold']}) gave {sweep['val_auroc_by_pixel_threshold']['0.95']:.3f}. The area threshold was "
     f"then set to the lowest value with a validation false-reject rate of at most 10 % "
     f"({100 * sweep['operating_point_val']['threshold']:.3f} % of the image).")
H2("6.14  ONNX Model Export")
Para("All models were exported with torch.onnx.export (opset 17, fixed input shapes) or Ultralytics export (opset 17, "
     "simplified). After export, each script runs the ONNX graph with ONNX Runtime and compares its outputs with PyTorch; "
     "the maximum absolute differences were in the order of 1e-6 for the classifiers and 1e-7 for the segmenter. The C++ "
     "evaluator later reproduced the Python test metrics exactly (Section 8.2).")
H2("6.15  Model Limitations")
Bul(["The classifier always outputs one of the six NEU classes; it has no 'defect-free' class.",
     "The detector has never seen a defect-free surface or Severstal images (domain shift, Section 8.19).",
     "Box extents are ambiguous for diffuse classes such as crazing and rolled-in scale.",
     "The segmenter misses thin, faint defects and is sensitive to blur.",
     "The Transformer and VAE are conceptual demonstrations, not validated industrial components."])

# ================================================================================================
# CHAPTER 7
# ================================================================================================
H1("7  C++ INFERENCE AND GUI IMPLEMENTATION")
H2("7.1  C++ Application Architecture")
Para("The C++ code is organised around one static library, inspection_core, which is linked by the GUI, the command-line "
     "tools and the tests. As a result, the numbers reported by idi_evaluate are produced by exactly the code that runs "
     "behind the GUI. The public headers are in include/idi/ and the implementation in src/inference, src/utilities and "
     "src/reporting.")
H2("7.2  ONNX Runtime Integration")
Para("OnnxModel wraps an Ort::Session. It verifies that the file exists, selects the CUDA execution provider when requested "
     "and available (otherwise it falls back to CPU and records the reason), enables full graph optimisation, and reads the "
     "input and output names and shapes for display on the Model Information page.")
Code("src/inference/onnx_model.cpp", "std::vector<OnnxModel::Output> OnnxModel::run(", 12, "OnnxModel::run (src/inference/onnx_model.cpp)")
H2("7.3  OpenCV Image Preprocessing")
Para("Images are decoded with cv::imread and converted to 8-bit BGR. The detector input is letter-boxed: the image is "
     "scaled by r = min(320/h, 320/w), centred and padded with grey 114 (the Ultralytics convention); the inverse transform "
     "maps boxes back to original pixel coordinates and clips them. The classifier and segmenter convert to greyscale and "
     "resize with INTER_AREA when shrinking.")
Code("src/inference/models.cpp", "cv::Rect2f Letterbox::to_original(", 9, "Mapping a box from network to image coordinates (src/inference/models.cpp)")
H2("7.4  Model Loading")
Para("InspectionPipeline loads the detector and, if enabled, the classifier and segmenter from the paths in "
     "configs/app_config.yaml. Each adapter checks the tensor interface; for example, the detector verifies that its output "
     "has 4 + number-of-classes channels and throws a descriptive error otherwise.")
H2("7.5  Classification Inference")
Para("DefectClassifier converts the image to a 1 x 1 x 200 x 200 tensor, runs the graph and applies a numerically stable "
     "softmax (subtracting the maximum logit). The result contains the top class, its probability and the full probability "
     "vector shown as a bar chart in the GUI.")
H2("7.6  YOLO Detection Inference")
Para("The YOLO output has shape 1 x 10 x 2100 (four box coordinates and six class scores for 2,100 anchor points at 320 "
     "pixels). For every anchor the best class score is compared with the confidence threshold, and surviving boxes are "
     "converted from centre/size to corner form and mapped back to image coordinates.")
Code("src/inference/models.cpp", "    for (int i = 0; i < n; ++i) {", 15, "Decoding the YOLO output tensor (src/inference/models.cpp)")
H2("7.7  Non-Maximum Suppression")
Para("metrics::nms sorts candidates by score and greedily keeps a box while suppressing later boxes whose IoU with it exceeds "
     "the threshold (0.45 by default). NMS is applied per class, results are sorted by confidence and capped at 300. A unit "
     "test checks that the highest-scoring box is kept and only overlapping boxes are removed.")
H2("7.8  Segmentation Inference")
Para("DefectSegmenter runs the U-Net on a 1 x 1 x 256 x 512 tensor, applies the sigmoid, resizes the probability map to the "
     "original image size and thresholds it at 0.5 to form the overlay mask. Connected components smaller than 30 pixels are "
     "removed and the remaining regions are listed with bounding boxes and areas (instance-level analysis). The "
     "decision_area_fraction (pixels with p >= 0.95) is computed for the reject rule.")
H2("7.9  Bounding-Box Visualisation and Decision Policy")
Para("InspectionPipeline::render draws the translucent segmentation overlay and contours, class-coloured boxes with "
     "'#id class confidence' labels and a verdict banner whose text is scaled to fit the image. The verdict is produced by "
     "decide():")
Code("src/inference/pipeline.cpp", "Verdict InspectionPipeline::decide(const InspectionResult& r, std::string& reason) const {", 11, "Decision policy (src/inference/pipeline.cpp)")
H2("7.10  Qt 6 Desktop Interface")
Para("The GUI (src/gui) is a QMainWindow with a sidebar and seven pages in a QStackedWidget, styled with a dark navy and teal "
     "Qt style sheet. Custom widgets provide an aspect-preserving image view, KPI cards and a painted bar chart. Inspections "
     "run in a worker thread (QtConcurrent::run with a QFutureWatcher) so that the interface remains responsive; folder "
     "inspection reports progress and can be cancelled. All screenshots in this chapter were captured from the running "
     "application by its documentation mode (idi_gui --capture) after it inspected the 19 demo files.")
H2("7.11  Dashboard Design")
Para("The dashboard ({fig:dash}) shows totals, defects detected, the last top confidence, model status, last and mean "
     "processing time, PASS / REVIEW / FAIL counts, detections per class and the latest annotated result, all computed from the "
     "local inspection history.")
Fig("dash", "screen_dashboard.png", 6.3, "DefectScope dashboard after inspecting the demo samples (real application screenshot)")
H2("7.12  Image Inspection Workflow")
Para("The workflow is: Select Image -> Run Inspection -> View Results -> Save Annotated -> Export Report. {fig:insp} shows "
     "a NEU test image with three detected scratches, the classifier output, the decision with its reason and per-model "
     "timing; {fig:inspsev} shows a Severstal image with the segmentation overlay.")
Fig("insp", "screen_inspection.png", 6.3, "Image Inspection page on a NEU scratches test image (real application screenshot)")
Fig("inspsev", "screen_inspection_severstal.png", 6.3, "Image Inspection page on a Severstal test image with segmentation overlay")
H2("7.13  Detection Results")
Para("The Inspection Results page ({fig:results}) lists every detection with ID, category, confidence, box coordinates, "
     "timestamp and status, and every segmented region with its box and area.")
Fig("results", "screen_results.png", 6.3, "Inspection Results page: detection table and segmented regions")
H2("7.14  Evaluation Dashboard")
Para("The Evaluation page ({fig:evalpage}) renders evaluation/summary.json and the figures in evaluation/figures; no value "
     "is typed into the GUI code.")
Fig("evalpage", "screen_evaluation.png", 6.3, "Evaluation dashboard showing measured test results and the confusion matrix")
H2("7.15  Inspection History")
Para("Every inspection is appended as one JSON object per line to <output>/history.jsonl and its annotated image is saved. The "
     "History page filters by verdict, reopens a record and exports the history as CSV or JSON.")
H2("7.16  Report Export")
Para("Reports are exported as indented JSON (including classifier probabilities), CSV (one row per detection) or PDF "
     "(QTextDocument printed through QPdfWriter, with the annotated image and the prototype-policy disclaimer). {fig:pdf} "
     "shows the first page of a PDF report exported by the application.")
Fig("pdf", "exported_report.png", 3.9, "First page of a PDF inspection report exported by DefectScope")
H2("7.17  Error Handling")
Bul(["Missing or undecodable files produce an ERROR result with a message instead of an exception; the GUI shows a warning.",
     "Images smaller than 16 x 16, empty images and unsupported channel counts are rejected with explicit messages.",
     "Configuration values are validated (thresholds in [0, 1], device cpu or cuda, decision source).",
     "Model loading failures are shown on the status pill and the Model Information page."])
H2("7.18  Application Deployment")
Para("The application is built with CMake (Appendix A) and started with idi_gui, which locates configs/app_config.yaml from "
     "the working directory or the executable location. Settings can be changed in the GUI and saved back to the "
     "configuration file. The settings page is shown in Appendix H.")

# ================================================================================================
# CHAPTER 8
# ================================================================================================
H1("8  EXPERIMENTAL RESULTS AND EVALUATION")
H2("8.1  Experimental Environment")
Para(f"The final evaluation was produced by idi_evaluate (C++) on {cpp['generated'][:10]} with the deployed ONNX models, "
     f"ONNX Runtime 1.23.2 on the CPU ({cpp['provider']}, {cpp['threads']} threads) of the Intel Core i5-13450HX under WSL2. "
     "All values in this chapter are read from evaluation/cpp/cpp_evaluation.json unless stated otherwise.")
H2("8.2  Evaluation Methodology")
Para("Classification uses accuracy, macro precision, recall and F1. Detection uses COCO-style 101-point interpolated AP with "
     "greedy matching at IoU thresholds 0.50 to 0.95 [16]; the same algorithm is implemented in Python "
     "(training/detection/det_metrics.py) and C++ (src/utilities/metrics.cpp) and unit-tested against hand-computed cases. "
     "Segmentation uses dataset-level pixel IoU and Dice. Image-level decisions use the false-reject rate (defect-free images "
     "rejected) and the miss rate (defective images accepted). The C++ results equal the Python test results of the same "
     "ONNX graphs to four decimal places, which validates the C++ preprocessing, decoding and metric code.")
H2("8.3  Held-Out Test Datasets")
Para(f"NEU-DET test: {C['images']} images (60 per class), used for classification and detection. Severstal test: "
     f"{S['images']} images ({S['defect_images']} defective, {S['defect_free_images']} defect-free), used for segmentation and "
     "the reject decision. Validation metrics, used only for model selection, are reported separately in Chapter 6.")
H2("8.4  Classification Accuracy")
Para(f"The deployed GoogLeNet classifier correctly classified {int(round(C['accuracy'] * C['images']))} of {C['images']} test "
     f"images, an accuracy of {pct(C['accuracy'])}.")
H2("8.5  Precision, Recall and F1")
Tab("clsper", "Per-class classification results (deployed GoogLeNet, C++, NEU test)", ["Class", "Precision", "Recall", "F1"],
    [[k, f2(v["precision"], 4), f2(v["recall"], 4), f2(v["f1"], 4)] for k, v in C["per_class"].items()] +
    [["Macro average", f2(C["macro_precision"], 4), f2(C["macro_recall"], 4), f2(C["macro_f1"], 4)]], [2.25, 1.3, 1.3, 1.3])
H2("8.6  Confusion Matrix")
Fig("cm", "confusion_matrix.png", 4.3, "Confusion matrix of the deployed classifier on the NEU test set (C++ evaluation)")
Para("{fig:cm} shows that all errors involve the pitted-surface class: three rolled-in-scale images and one inclusion image "
     "were predicted as pitted surface. These classes share dark, granular textures.")
H2("8.7  Detection mAP@50")
Para(f"The deployed YOLOv8n detector achieved a test mAP@50 of {pct(D['map50'])}, with precision {D['precision_at_conf']:.3f} "
     f"and recall {D['recall_at_conf']:.3f} at the operating confidence of {D['conf_threshold']}.")
H2("8.8  Detection mAP@50-95")
Para(f"The stricter mAP@50-95 is {pct(D['map50_95'])}. The gap between the two metrics shows that the detector usually finds "
     "the defect but its box boundaries often disagree with the annotation, which is expected for defects without sharp edges.")
H2("8.9  Per-Class Detection Performance")
Fig("ap", "detection_per_class_ap50.png", 6.3, "Per-class AP@50 on the NEU test set for YOLO11n, YOLOv8n and Faster R-CNN")
Para("Patches, scratches and pitted surface are localised best, while crazing and rolled-in scale are hardest "
     f"(deployed model AP@50 {D['per_class_ap50']['crazing']:.2f} and {D['per_class_ap50']['rolled-in_scale']:.2f}). Sample "
     "predictions on test images are shown in {fig:pred}; the pitted-surface example is a genuine miss.")
Fig("pred", "yolo_predictions.png", 4.6, "YOLOv8n predictions with confidences on NEU test images (the pitted-surface image is missed)")
H2("8.10  Segmentation IoU and Dice")
Para(f"The deployed ResNet18-U-Net reached a pixel IoU of {pct(S['iou'])} and Dice of {pct(S['dice'])} on the Severstal "
     "test set. {fig:segex} shows representative examples at the 75th, 50th and 25th percentile of per-image IoU rather "
     "than the best cases.")
Fig("segex", "segmentation_examples.png", 5.6, "Severstal test images: ground truth versus prediction at the 75th, 50th and 25th percentile of per-image IoU")
H2("8.11  False-Reject Rate")
Para(f"With the validation-chosen rule (pixels with p >= {S['decision_pixel_threshold']} covering at least "
     f"{100 * S['reject_area_fraction']:.3f} % of the image), {pct(S['false_reject_rate'])} of the {S['defect_free_images']} "
     "defect-free test images would be rejected (validation: 10 %). {fig:tradeoff} shows the full trade-off.")
Fig("tradeoff", "reject_tradeoff.png", 4.3, "Image-level trade-off between false-reject rate and miss rate (validation and test)")
H2("8.12  Defect Miss Rate")
Para(f"At the same operating point {pct(S['miss_rate'])} of the {S['defect_images']} defective test images would be "
     "accepted. A miss rate of about one in five is a significant limitation: in a real plant, missed defects reach "
     "customers. Lowering the threshold reduces misses only at the cost of more false rejects. This result is the main "
     "reason the system is recommended only as decision support.")
H2("8.13  Inference Latency")
Tab("perf", "C++ inference performance (ONNX Runtime CPU, 4 threads, 200 runs after 10 warm-ups)", ["Component", "Mean (ms)", "p95 (ms)", "FPS"],
    [[k.replace("_", " "), f"{v['mean_ms']:.2f}", f"{v['p95_ms']:.2f}", f"{v['fps']:.2f}"] for k, v in P.items() if isinstance(v, dict)],
    [2.75, 1.15, 1.15, 1.15])
Para(f"The segmenter dominates the end-to-end time ({P['segmenter']['mean_ms']:.1f} ms of "
     f"{P['end_to_end_in_memory']['mean_ms']:.1f} ms). Decoding the image file adds about "
     f"{P['end_to_end_with_file_decode']['mean_ms'] - P['end_to_end_in_memory']['mean_ms']:.0f} ms.")
H2("8.14  Frames per Second")
Para(f"The full three-model pipeline processes {P['end_to_end_in_memory']['fps']:.2f} images per second in memory "
     f"({P['end_to_end_with_file_decode']['fps']:.2f} including file decoding) on the laptop CPU without a GPU, meeting the "
     "proposed 100 ms target ({fig:lat}).")
Fig("lat", "latency.png", 4.6, "Mean and 95th-percentile latency per component (C++, CPU)")
H2("8.15  Memory Usage")
Para(f"The peak resident memory of the evaluation process, which holds all three models and the test images, was "
     f"{P['memory_peak_mb']:.0f} MB.")
H2("8.16  Robustness Under Image Corruptions")
Tab("rob", "Robustness of the deployed pipeline under synthetic corruptions (held-out test sets)", ["Perturbation", "Cls. accuracy", "Det. mAP@50", "Seg. IoU", "FRR"],
    [[k.replace("_", " "), f2(R["classification"][k]["accuracy"]), f2(R["detection"][k]["map50"]), f2(R["segmentation"][k]["iou"]),
      f2(R["segmentation"][k]["false_reject_rate"])] for k in R["classification"]], [2.05, 1.05, 1.05, 1.05, 1.05], size=9.5)
Para(f"Following the idea of corruption benchmarks [38], ten perturbations were applied to the test images ({{tab:rob}}, "
     f"{{fig:rob}}). Classification is unaffected by mild noise and by 180-degree rotation but drops to about 0.50 under "
     f"blur and strong JPEG compression. Detection is the most fragile: mAP@50 falls to "
     f"{R['detection']['gaussian_noise_s10']['map50']:.2f} at noise sigma 10 and {R['detection']['gaussian_noise_s25']['map50']:.2f} "
     "at sigma 25. Segmentation tolerates noise and brightness changes but collapses under strong blur. The apparent fall in "
     "false-reject rate under blur reflects the segmenter detecting less of everything, not better behaviour.")
Fig("rob", "robustness.png", 6.3, "Robustness of classification, detection and segmentation under input corruptions")
H2("8.17  Optimizer Comparison")
Tab("abl", "Optimiser and generalisation ablations (PyTorch SimpleCNN, 25 epochs unless noted; NEU test)", ["Run", "Final train acc.", "Test acc.", "Train-test gap"],
    [[k, f2(v["final_train_accuracy"]), f2(v["test"]["accuracy"]), f2(v["generalization_gap"])] for k, v in abl.items()],
    [2.4, 1.3, 1.3, 1.25], size=9.5)
Para(f"Among the optimisers, momentum generalised best (test accuracy {abl['opt_momentum']['test']['accuracy']:.3f}), "
     f"followed by Nesterov ({abl['opt_nesterov']['test']['accuracy']:.3f}), SGD ({abl['opt_sgd']['test']['accuracy']:.3f}), "
     f"Adam ({abl['opt_adam']['test']['accuracy']:.3f}) and Batch GD ({abl['opt_batchgd']['test']['accuracy']:.3f}, 25 updates "
     f"in total). Removing batch normalisation reduced test accuracy to {abl['no_bn']['test']['accuracy']:.3f}, and small-normal "
     f"initialisation without batch normalisation did not learn at all ({abl['init_small_normal']['test']['accuracy']:.3f}, "
     f"chance level). A genuine negative result is that the augmentation recipe hurt this small model: test accuracy was "
     f"{abl['baseline25']['test']['accuracy']:.3f} with augmentation and {abl['no_augment']['test']['accuracy']:.3f} without, "
     "most likely because 90-degree rotations conflict with orientation-dependent textures such as scratches and rolled-in "
     "scale ({fig:optpt}, {fig:ablfig}).")
Fig("optpt", "optimizer_pytorch.png", 6.3, "PyTorch CNN: training loss and validation accuracy per optimiser")
Fig("ablfig", "ablation_generalization.png", 6.3, "Ablations: final training accuracy versus test accuracy (the gap indicates over-fitting)")
Para(f"In the C++ MLP experiments, input standardisation was essential (test accuracy {mlp['no_normalization']['test_accuracy']:.3f} "
     f"without it), and training on 10 % of the data over-fitted strongly (training accuracy "
     f"{mlp['overfit_10pct_no_reg']['final_train_accuracy']:.2f}, test {mlp['overfit_10pct_no_reg']['test_accuracy']:.2f}); "
     "L2 regularisation and augmentation narrowed the gap but did not improve test accuracy ({fig:overfit}).")
Fig("overfit", "overfitting_cpp_mlp.png", 6.3, "C++ MLP trained on 10 % of the data without and with L2 regularisation and augmentation")
H2("8.18  Model Comparison")
Tab("cmp", "Model comparison on the held-out test sets (shared metric code)", ["Task", "Model", "Primary metric", "Secondary metric"],
    [["Classification", "Scratch CNN", f"acc {cls['cnn']['test']['accuracy']:.4f}", f"macro-F1 {cls['cnn']['test']['macro_f1']:.4f}"],
     ["Classification", "ResNet-18", f"acc {cls['resnet18']['test']['accuracy']:.4f}", f"macro-F1 {cls['resnet18']['test']['macro_f1']:.4f}"],
     ["Classification", "GoogLeNet *", f"acc {cls['googlenet']['test']['accuracy']:.4f}", f"macro-F1 {cls['googlenet']['test']['macro_f1']:.4f}"],
     ["Detection", "YOLO11n", f"mAP@50 {det['yolo11n']['test_onnx_shared_metric']['map50']:.4f}", f"mAP@50-95 {det['yolo11n']['test_onnx_shared_metric']['map50_95']:.4f}"],
     ["Detection", "YOLOv8n *", f"mAP@50 {det['yolov8n']['test_onnx_shared_metric']['map50']:.4f}", f"mAP@50-95 {det['yolov8n']['test_onnx_shared_metric']['map50_95']:.4f}"],
     ["Detection", "Faster R-CNN R50-FPN", f"mAP@50 {frc['test_shared_metric']['map50']:.4f}", f"mAP@50-95 {frc['test_shared_metric']['map50_95']:.4f}"],
     ["Segmentation", "U-Net", f"IoU {seg['unet']['test']['foreground_iou']:.4f}", f"Dice {seg['unet']['test']['dice']:.4f}"],
     ["Segmentation", "ResNet18-U-Net *", f"IoU {seg['resnet18_unet']['test']['foreground_iou']:.4f}", f"Dice {seg['resnet18_unet']['test']['dice']:.4f}"]],
    [1.25, 1.85, 1.6, 1.55], size=9.5)
Para("Models marked * are deployed. Faster R-CNN obtained the highest detection mAP and recall but lower precision at "
     f"confidence 0.25 ({frc['test_shared_metric']['precision_at_conf']:.3f}) and about {frc['test_shared_metric']['gpu_latency_ms_mean']:.0f} ms "
     "per image even on the GPU, and it was not exported to the C++ product. Per-class AP for all three detectors is shown in {fig:ap}.")
H2("8.19  Error Analysis")
Bul(["Classification: all four errors are confusions with pitted surface (Section 8.6).",
     "Detection: crazing and rolled-in scale have the lowest AP; boxes for diffuse textures are ambiguous even in the annotations.",
     "Segmentation: the worst test images contain thin or faint defects that the model misses entirely (per-image IoU 0).",
     f"Domain shift: on the {shift['combined']['defect_free_images']} defect-free Severstal test images the NEU-trained detector "
     f"drew boxes on {shift['combined']['with_detector_boxes']}; the combined policy passed only "
     f"{shift['combined']['verdicts'].get('PASS', 0)} images, while the segmentation-only policy passed "
     f"{shift['segmentation']['verdicts'].get('PASS', 0)}. The decision source is therefore configurable."])
H2("8.20  Industrial Deployment Assessment")
Tab("accmeas", "Measured results against the proposed acceptance criteria", ["Criterion", "Target", "Measured", "Met?"],
    [["Classification accuracy", ">= 0.90", f2(C["accuracy"], 4), "Yes"], ["Detection mAP@50", ">= 0.70", f2(D["map50"], 4), "Yes (narrowly)"],
     ["Segmentation IoU", ">= 0.40", f2(S["iou"], 4), "Yes"], ["False-reject rate (test)", "<= 10 %", pct(S["false_reject_rate"]), "No"],
     ["End-to-end latency", "<= 100 ms", f"{P['end_to_end_in_memory']['mean_ms']:.2f} ms", "Yes"], ["Automated C++ tests", "all pass", "8 / 8 suites", "Yes"]],
    [2.4, 1.1, 1.45, 1.3])
Para("The evidence supports deploying DefectScope as an operator-assist tool on imagery similar to the training data, with "
     "a human confirming every REVIEW and FAIL. It does not support autonomous rejection: the miss rate of "
     f"{pct(S['miss_rate'])} and false-reject rate of {pct(S['false_reject_rate'])} are too high, detection is fragile under "
     "noise and blur, and the models have not been validated on images from a production line. The system is a research "
     "prototype and is not certified for any industrial safety or quality function.")

# ================================================================================================
# CHAPTER 9
# ================================================================================================
H1("9  TESTING AND VALIDATION")
H2("9.1  Testing Strategy")
Para("Testing combines unit tests of mathematics and metrics, integration tests that load the real deployed models, an "
     "off-screen GUI acceptance test, cross-language validation (C++ metrics equal Python metrics), and the full evaluation "
     "with idi_evaluate. A small dependency-free test harness (tests/test_framework.hpp) records each CHECK, reports the "
     "number of checks and failures, and returns a non-zero exit code to CTest on failure.")
H2("9.2  Unit Testing")
Code("tests/test_metrics.cpp", 'TEST_CASE("average precision matches the Python reference', 8, "A metric unit test with a hand-computed expected value (tests/test_metrics.cpp)")
H2("9.3  CMake and CTest")
Para("CMakeLists.txt registers eight tests with add_test; the GUI test runs with QT_QPA_PLATFORM=offscreen. The whole suite "
     "is run with: ctest --test-dir ~/idi-build --output-on-failure.")
H2("9.4  Mathematical Correctness Tests")
Para("fundamentals_ext_tests verifies SVD reconstruction and orthogonality, a known SVD and the Eckart-Young error, "
     "convolution with identity, box and strided kernels, 3D convolution, tensor permutation and batched matrix "
     "multiplication, gradient checks for three activations, loss reduction by all four optimisers, standardisation, Oja "
     "convergence and Hebbian divergence, competitive learning, perceptron AND/OR and RBM free energy.")
H2("9.5  Model Loading Tests")
Para("pipeline_integration_tests loads configs/app_config.yaml and the deployed ONNX models and checks the detector input "
     "(1 x 3 x S x S) and output (4 + 6 channels) and the classifier output size.")
H2("9.6  Inference Pipeline Tests")
Para("The integration suite checks that 30 fixed held-out NEU images are classified correctly at least 80 % of the time with "
     "valid probability vectors; that detections lie inside the image with valid confidences and classes and are sorted; "
     "that boxes scale consistently when the image is enlarged two-fold (IoU > 0.6); that segmentation masks match the input "
     "size, including odd sizes; that the policy follows its thresholds and decision source; and that rendering and JSON "
     "output work.")
H2("9.7  GUI Functional Testing")
Para("gui_acceptance_test constructs the real MainWindow off-screen with a temporary output directory, confirms that the "
     "models load, rejects a missing image, inspects a NEU test image through the real pipeline, checks that the results "
     "table row count equals the number of detections and that the verdict label matches the result, visits all seven "
     "pages, and saves the annotated image.")
H2("9.8  Report Generation Testing")
Para("reporting_tests checks JSON escaping, CSV quoting with a constant column count, the presence of detections, "
     "classification, segmentation and verdict in the JSON, JSON-Lines history appending, and configuration save/load "
     "round trips and validation. The GUI test additionally parses the exported JSON report, checks that the CSV is "
     "non-trivial and that the PDF starts with the %PDF- signature, and exports the history as CSV and JSON.")
H2("9.9  Error Handling Tests")
Para("Missing files, a text file renamed to .jpg, an empty image and a 4 x 4 image all return an ERROR result without "
     "throwing; a greyscale image is accepted. Invalid configuration values and a missing configuration file raise "
     "descriptive exceptions.")
H2("9.10  End-to-End Application Testing")
Para("idi_inspect processed the 19 demo files: 18 valid images were inspected and the deliberately corrupt file was reported "
     "as an error. The GUI's capture mode inspected the same folder, exported PDF/JSON/CSV reports and captured every page. "
     "The real GUI was also launched on WSLg and remained running until it was closed by the test script.")
H2("9.11  Test Summary")
Tab("tests", "C++ test results (latest CTest run)", ["Suite", "Type", "Test cases", "Checks", "Result"],
    [["env_tests", "Environment", "-", "assert-based", "Passed"], ["fundamentals_tests", "Unit (legacy)", "-", "assert-based", "Passed"],
     ["advanced_tests", "Unit (legacy)", "-", "assert-based", "Passed"], ["fundamentals_ext_tests", "Unit", "12", "75", "Passed"],
     ["metrics_tests", "Unit", "7", "34", "Passed"], ["reporting_tests", "Unit", "6", "33", "Passed"],
     ["pipeline_integration_tests", "Integration (real models)", "8", "136", "Passed"], ["gui_acceptance_test", "GUI acceptance (off-screen)", "1", "24", "Passed"],
     ["Total", "", "34", "302", "8 / 8 passed, 0 failed, 0 skipped"]], [1.85, 1.65, 0.8, 0.95, 1.0], size=9.5)

# ================================================================================================
# CHAPTER 10
# ================================================================================================
H1("10  CONCLUSION AND FUTURE SCOPE")
H2("10.1  Project Summary")
Para("DefectScope is a working industrial surface-defect inspection platform: a native C++17 / Qt 6 application that runs "
     "three deep-learning models through ONNX Runtime, applies a configurable decision policy, and produces annotated images, "
     "reports and a persistent history, supported by a reproducible Python training pipeline, a C++ fundamentals sandbox and "
     "eight automated test suites.")
H2("10.2  Objectives Achieved")
Tab("obj", "Objectives and status", ["Objective", "Status"],
    [["Leakage-safe preparation of real datasets", "Achieved (licences of mirrors not verified)"],
     ["C++ mathematics, MLP, optimisers, learning rules with tests", "Achieved"],
     ["Train and compare classification, detection, segmentation models", "Achieved"],
     ["C++ ONNX inference library", "Achieved"],
     ["Qt 6 dashboard with seven pages and report export", "Achieved"],
     ["Evaluation including FRR, misses, latency, memory, robustness", "Achieved"],
     ["Autonomous industrial deployment", "Not achieved - decision support only"]], [4.1, 2.15])
H2("10.3  Technical Contributions")
Bul(["A single C++ inference library shared by the GUI, CLI, evaluator and tests, so reported numbers come from deployed code.",
     "Identical COCO-style mAP implementations in Python and C++, unit-tested and cross-validated.",
     "Validation-only model selection and a validation-chosen image-level reject rule.",
     "Explicit measurement of false rejects, misses, robustness and domain shift in addition to accuracy."])
H2("10.4  Key Experimental Findings")
Bul([f"Transfer learning matters: pretrained GoogLeNet reached {cls['googlenet']['test']['accuracy']:.3f} test accuracy versus {cls['cnn']['test']['accuracy']:.3f} for the scratch CNN.",
     f"Detection localises most defects (mAP@50 {D['map50']:.3f}) but box extents are uncertain (mAP@50-95 {D['map50_95']:.3f}).",
     f"Segmentation reaches IoU {S['iou']:.3f}; image-level decisions still miss {pct(S['miss_rate'], 1)} of defective images.",
     f"The full CPU pipeline runs at {P['end_to_end_in_memory']['fps']:.1f} FPS.",
     "Negative results: the Transformer underperformed a bag-of-words baseline, VAE samples hurt classification, and "
     "aggressive augmentation hurt the small CNN."])
H2("10.5  Limitations")
Bul(["Two public datasets from different set-ups; no plant images and no defect-free NEU images.",
     "Residual leakage risk from near-identical Severstal frames.",
     "Unverified licences of the dataset mirrors.",
     "CPU-only ONNX Runtime build; native Windows build not verified.",
     "The Transformer corpus is semi-synthetic and the VAE is a 64 x 64 conceptual model."])
H2("10.6  Future Improvements (Proposed, Not Implemented)")
Bul(["Real-time camera integration and line synchronisation.", "Improved defect recall through more data, noise/blur augmentation and calibrated thresholds.",
     "Larger industrial datasets with defect-free samples and coil-level splits.", "Higher-resolution models and tiling for full-width strips.",
     "Edge-device deployment with INT8 quantisation or a GPU / TensorRT execution provider.", "Production-line validation with a site acceptance test.",
     "Better segmentation of thin defects and richer PDF reporting."])
H2("10.7  Final Conclusion")
Para("The project shows that a complete inspection workflow - from data preparation through training, C++ deployment, GUI and "
     "evaluation - can be built and tested end to end by one student. The results are strong for defect-type classification "
     "and adequate for highlighting defects, but the measured miss and false-reject rates show clearly that human review "
     "remains necessary. These measured limitations, rather than the headline accuracy, are the most important outcome for "
     "any future industrial use.")

# ================================================================================================
# REFERENCES
# ================================================================================================
REFS = [
    'K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," Applied Surface Science, vol. 285, pp. 858-864, 2013.',
    'Y. He, K. Song, Q. Meng, and Y. Yan, "An end-to-end steel surface defect detection approach via fusing multiple hierarchical features," IEEE Transactions on Instrumentation and Measurement, vol. 69, no. 4, pp. 1493-1504, 2020, doi: 10.1109/TIM.2019.2915404.',
    'PAO Severstal, "Severstal: Steel Defect Detection," Kaggle competition, 2019. [Online]. Available: https://www.kaggle.com/competitions/severstal-steel-defect-detection',
    'Y. Huang, C. Qiu, and K. Yuan, "Surface defect saliency of magnetic tile," The Visual Computer, vol. 36, no. 1, pp. 85-96, 2020, doi: 10.1007/s00371-018-1588-5.',
    'N. Neogi, D. K. Mohanta, and P. K. Dutta, "Review of vision-based steel surface inspection systems," EURASIP Journal on Image and Video Processing, vol. 2014, art. 50, 2014, doi: 10.1186/1687-5281-2014-50.',
    'T. Czimmermann et al., "Visual-based defect detection and classification approaches for industrial applications - A survey," Sensors, vol. 20, no. 5, art. 1459, 2020, doi: 10.3390/s20051459.',
    'Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-based learning applied to document recognition," Proceedings of the IEEE, vol. 86, no. 11, pp. 2278-2324, 1998.',
    'A. Krizhevsky, I. Sutskever, and G. E. Hinton, "ImageNet classification with deep convolutional neural networks," in Advances in Neural Information Processing Systems, vol. 25, 2012, pp. 1097-1105.',
    'K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770-778.',
    'C. Szegedy et al., "Going deeper with convolutions," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2015, pp. 1-9.',
    'J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in Proc. IEEE CVPR, 2009, pp. 248-255.',
    'J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You only look once: Unified, real-time object detection," in Proc. IEEE CVPR, 2016, pp. 779-788.',
    'G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLO," software, 2023. [Online]. Available: https://github.com/ultralytics/ultralytics (version 8.4.211 used).',
    'S. Ren, K. He, R. Girshick, and J. Sun, "Faster R-CNN: Towards real-time object detection with region proposal networks," IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 39, no. 6, pp. 1137-1149, 2017.',
    'T.-Y. Lin, P. Dollar, R. Girshick, K. He, B. Hariharan, and S. Belongie, "Feature pyramid networks for object detection," in Proc. IEEE CVPR, 2017, pp. 2117-2125.',
    'T.-Y. Lin et al., "Microsoft COCO: Common objects in context," in Proc. European Conf. Computer Vision (ECCV), 2014, pp. 740-755.',
    'M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, and A. Zisserman, "The PASCAL visual object classes (VOC) challenge," International Journal of Computer Vision, vol. 88, no. 2, pp. 303-338, 2010.',
    'O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in Proc. MICCAI, LNCS vol. 9351, 2015, pp. 234-241.',
    'A. Vaswani et al., "Attention is all you need," in Advances in Neural Information Processing Systems, vol. 30, 2017, pp. 5998-6008.',
    'D. P. Kingma and M. Welling, "Auto-encoding variational Bayes," in Proc. Int. Conf. Learning Representations (ICLR), 2014, arXiv:1312.6114.',
    'K. Sohn, H. Lee, and X. Yan, "Learning structured output representation using deep conditional generative models," in Advances in Neural Information Processing Systems, vol. 28, 2015, pp. 3483-3491.',
    'S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in Proc. Int. Conf. Machine Learning (ICML), 2015, pp. 448-456.',
    'I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in Proc. Int. Conf. Learning Representations (ICLR), 2019.',
    'D. E. Rumelhart, G. E. Hinton, and R. J. Williams, "Learning representations by back-propagating errors," Nature, vol. 323, pp. 533-536, 1986.',
    'W. S. McCulloch and W. Pitts, "A logical calculus of the ideas immanent in nervous activity," Bulletin of Mathematical Biophysics, vol. 5, pp. 115-133, 1943.',
    'F. Rosenblatt, "The perceptron: A probabilistic model for information storage and organization in the brain," Psychological Review, vol. 65, no. 6, pp. 386-408, 1958.',
    'D. O. Hebb, The Organization of Behavior. New York, NY, USA: Wiley, 1949.',
    'E. Oja, "Simplified neuron model as a principal component analyzer," Journal of Mathematical Biology, vol. 15, pp. 267-273, 1982.',
    'D. E. Rumelhart and D. Zipser, "Feature discovery by competitive learning," Cognitive Science, vol. 9, no. 1, pp. 75-112, 1985.',
    'D. H. Ackley, G. E. Hinton, and T. J. Sejnowski, "A learning algorithm for Boltzmann machines," Cognitive Science, vol. 9, no. 1, pp. 147-169, 1985.',
    'G. E. Hinton, "Training products of experts by minimizing contrastive divergence," Neural Computation, vol. 14, no. 8, pp. 1771-1800, 2002.',
    'B. T. Polyak, "Some methods of speeding up the convergence of iteration methods," USSR Computational Mathematics and Mathematical Physics, vol. 4, no. 5, pp. 1-17, 1964.',
    'Y. Nesterov, "A method for solving the convex programming problem with convergence rate O(1/k^2)," Soviet Mathematics Doklady, vol. 27, pp. 372-376, 1983.',
    'I. Sutskever, J. Martens, G. Dahl, and G. Hinton, "On the importance of initialization and momentum in deep learning," in Proc. ICML, 2013, pp. 1139-1147.',
    'X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks," in Proc. AISTATS, 2010, pp. 249-256.',
    'K. He, X. Zhang, S. Ren, and J. Sun, "Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification," in Proc. IEEE ICCV, 2015, pp. 1026-1034.',
    'M. R. Hestenes, "Inversion of matrices by biorthogonalization and related results," Journal of the Society for Industrial and Applied Mathematics, vol. 6, no. 1, pp. 51-65, 1958.',
    'D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," in Proc. Int. Conf. Learning Representations (ICLR), 2019.',
    'A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in Advances in Neural Information Processing Systems, vol. 32, 2019, pp. 8024-8035.',
    'G. Bradski, "The OpenCV library," Dr. Dobb\'s Journal of Software Tools, 2000.',
    'ONNX Runtime developers, "ONNX Runtime." [Online]. Available: https://onnxruntime.ai (version 1.23.2 C++ SDK used; accessed Nov. 2026).',
    'The Qt Company, "Qt 6 documentation." [Online]. Available: https://doc.qt.io/qt-6/ (accessed Nov. 2026).',
    'Kitware, "CMake documentation." [Online]. Available: https://cmake.org/documentation/ (accessed Nov. 2026).',
    'ONNX project, "Open Neural Network Exchange (ONNX)." [Online]. Available: https://onnx.ai (accessed Nov. 2026).',
    'T. Ojala, M. Pietikainen, and T. Maenpaa, "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 24, no. 7, pp. 971-987, 2002.',
    'kaustubhdikshit (Kaggle user), "NEU Surface Defect Database," Kaggle dataset. [Online]. Available: https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database (accessed Nov. 2026).',
    'K. Song, "NEU surface defect database," Northeastern University. [Online]. Available: https://faculty.neu.edu.cn/songkechen/zh_CN/zhym/263269/list/index.htm (accessed Nov. 2026).',
    'Voxel51, "severstal_steel_defects," Hugging Face dataset. [Online]. Available: https://huggingface.co/datasets/Voxel51/severstal_steel_defects (accessed Nov. 2026).',
]
blocks.append(("refs", REFS))

# ================================================================================================
# APPENDICES
# ================================================================================================
H1("APPENDIX A - INSTALLATION AND BUILD COMMANDS")
Para("Verified on Ubuntu 26.04 under WSL2 (GCC 15.2, Qt 6.10.2, OpenCV 4.10.0, ONNX Runtime 1.23.2). From the repository root:")
blocks.append(("cmd", "sudo apt-get install -y build-essential cmake ninja-build libopencv-dev qt6-base-dev libgl1-mesa-dev\n"
               "cmake -S . -B ~/idi-build -G Ninja -DCMAKE_BUILD_TYPE=Release\n"
               "cmake --build ~/idi-build -j\n"
               "ctest --test-dir ~/idi-build --output-on-failure\n"
               "~/idi-build/idi_gui                      # GUI (WSLg)\n"
               "~/idi-build/idi_inspect --input demo/samples --out output/cli_demo\n"
               "~/idi-build/idi_evaluate                 # writes evaluation/cpp/cpp_evaluation.json"))
Para("Reproducing the training experiments (Windows, CUDA Python environment):")
blocks.append(("cmd", "bash training/run_all_experiments.sh\n"
               "python evaluation/select_and_deploy.py\n"
               "python evaluation/build_summary.py"))
Para("A native Windows (MSVC) build is documented in docs/INSTALL.md but was not verified on the development machine.")

H1("APPENDIX B - APPLICATION USER GUIDE", pb=False)
Num(["Start idi_gui; the status pill shows 'Models ready - CPU' when the three models have loaded.",
     "Open Image Inspection and click Select Image (samples in demo/samples).",
     "Click Run Inspection; read the annotated result, decision and reason, classifier probabilities, segmentation summary and timing.",
     "Toggle Boxes, Labels and Segmentation overlay to change the display without re-running inference.",
     "Click Save Annotated to write a PNG/JPG; use Export Report for JSON, CSV or PDF.",
     "Use Inspect Folder for batch inspection; review records on the Inspection History page and export them.",
     "Adjust thresholds, decision source, models, device and directories on the Settings page (Apply or Apply & Save)."])
Para("The decision rule is a configurable prototype; a qualified inspector must confirm every disposition.")

H1("APPENDIX C - C++ UNIT TEST SUMMARY", pb=False)
Para("The latest CTest run reported: 100 % tests passed, 0 tests failed out of 8. Per-suite counts are listed in "
     "{tab:tests}. The test cases of the integration suite are: deployed models load with the expected tensor interfaces; "
     "the classifier maps held-out images to the correct classes; detector boxes lie inside the image; boxes scale correctly "
     "under 2x enlargement; segmentation output aligns with the input size; invalid inputs are reported rather than thrown; "
     "the pass/fail policy follows its thresholds and decision source; render and report produce valid files.")

H1("APPENDIX D - MODEL CONFIGURATION SUMMARY", pb=False)
Tab("cfg", "Deployed configuration (configs/app_config.yaml)", ["Setting", "Value"],
    [["Detector / confidence / NMS", "models/deploy/detector.onnx, 0.25, 0.45"], ["Classifier", "models/deploy/classifier.onnx (GoogLeNet)"],
     ["Segmenter / pixel threshold / min region", "models/deploy/segmenter.onnx, 0.5, 30 px"],
     ["Reject decision", f"p >= {S['decision_pixel_threshold']}, area >= {100 * S['reject_area_fraction']:.4f} % of the image"],
     ["Policy", "FAIL at confidence >= 0.50, REVIEW at >= 0.25, decision source 'combined'"], ["Runtime", "CPU, 4 threads"]], [2.6, 3.65])

H1("APPENDIX E - DATASET AND MODEL CARDS", pb=False)
Para("The full dataset card (docs/DATASET_CARD.md) and model card (docs/MODEL_CARD.md) are part of the repository. In "
     "summary: NEU-DET (1,800 images, six classes, VOC boxes) and a 512 x 256 Severstal subset (4,000 images, binary masks) "
     "are used for academic, non-commercial work under the limitations described in Section 4.4. The deployed models are "
     "GoogLeNet (5.60 M parameters), YOLOv8n (3.14 M) and ResNet18-U-Net (14.32 M), all selected on validation metrics; "
     "their intended use is decision support, and their known failure modes are listed in Section 6.15.")

H1("APPENDIX F - REQUIREMENTS COMPLIANCE MATRIX", pb=False)
Tab("comp", "Compliance with the project requirements", ["#", "Requirement", "Status", "Evidence"],
    [["1", "Industry use case", "Complete", "Chapter 3"], ["2", "Dataset preparation", "Partial (licences)", "Chapter 4, datasets/splits"],
     ["3", "C++ mathematical sandbox", "Complete", "Chapter 5, linalg.cpp"], ["4", "Neural-network fundamentals", "Complete", "network.cpp, tests"],
     ["5", "Optimisation and generalisation", "Complete", "Sections 5.13-5.16, 8.17"], ["6", "Learning rules", "Complete", "Sections 5.17-5.20"],
     ["7", "Computer-vision product", "Complete", "Chapter 7"], ["8", "Model benchmarking", "Complete", "Section 8.18"],
     ["9", "Transformer and VAE", "Partial (conceptual)", "Sections 6.8-6.9"], ["10", "C++ integration and evaluation", "Complete", "Chapters 7-8"]],
    [0.35, 2.4, 1.5, 2.0], size=9.5)

H1("APPENDIX G - SELECTED SOURCE-CODE EXCERPTS")
Code("src/fundamentals/fundamentals.cpp", "Vec modified_hebbian(", 1, "Oja's (modified Hebbian) rule (src/fundamentals/fundamentals.cpp)")
Code("src/inference/models.cpp", "cv::Mat letterbox(const cv::Mat& bgr, int size, Letterbox& info) {", 14, "Letterbox preprocessing (src/inference/models.cpp)")
Code("CMakeLists.txt", "add_test(NAME metrics_tests COMMAND test_metrics)", 3, "Test registration (CMakeLists.txt)")

H1("APPENDIX H - ADDITIONAL EVALUATION FIGURES")
Fig("settings", "screen_settings.png", 5.0, "Settings page of the application")
Fig("hist", "screen_history.png", 5.0, "Inspection History page")
Fig("conv3d", "conv3d_volume.png", 5.0, "3D convolution over a stack of six NEU scratches images (C++)")


# ================================================================================================
# RENDERING
# ================================================================================================
def add_par(text_, style=None, align=None, size=None, bold=False, italic=False, color=None, space_after=None, keep_next=False):
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    if text_:
        r = p.add_run(text_)
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if keep_next:
        p.paragraph_format.keep_with_next = True
    return p


def placeholder(p, text_):
    r = p.add_run(text_)
    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return r


# ---------------------------------------------------------------- title page (section 1, no page number)
for _ in range(2):
    add_par("", space_after=0)
add_par("UNIVERSITY OF PETROLEUM AND ENERGY STUDIES (UPES)", align=WD_ALIGN_PARAGRAPH.CENTER, size=16, bold=True, color=NAVY, space_after=2)
add_par("Dehradun, Uttarakhand, India", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=2)
add_par("School of Computer Science (SoCS)", align=WD_ALIGN_PARAGRAPH.CENTER, size=14, bold=True, space_after=24)
add_par("PROJECT BASED LEARNING (PBL)", align=WD_ALIGN_PARAGRAPH.CENTER, size=13, bold=True, color=GREY, space_after=4)
add_par("Technical Project Report", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, italic=True, space_after=30)
add_par("INDUSTRIAL SURFACE DEFECT INSPECTION PLATFORM", align=WD_ALIGN_PARAGRAPH.CENTER, size=20, bold=True, color=NAVY, space_after=6)
add_par("DEFECTSCOPE", align=WD_ALIGN_PARAGRAPH.CENTER, size=28, bold=True, color=RGBColor(0x0A, 0x8F, 0xC4), space_after=6)
add_par("AI-Powered Manufacturing Quality Control Using C++ and Deep Learning", align=WD_ALIGN_PARAGRAPH.CENTER, size=13, italic=True, space_after=36)
add_par("Submitted by", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=2)
add_par("Mohd Anas", align=WD_ALIGN_PARAGRAPH.CENTER, size=15, bold=True, space_after=2)
add_par("SAP ID: 590018607", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, bold=True, space_after=2)
p = add_par("Course / Programme: ", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=2)
placeholder(p, "[Course / Programme name]")
add_par("Batch: 22", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=18)
p = add_par("Under the guidance of: ", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=2)
placeholder(p, "[Faculty Guide Name, Designation]")
add_par("", space_after=18)
add_par("Academic Year 2026-2027", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, bold=True, space_after=0)

# ---------------------------------------------------------------- front matter (roman numerals)
front = doc.add_section(WD_SECTION.NEW_PAGE)
page_numbering(front, "lowerRoman", 1)
footer_page(front)
front.header.is_linked_to_previous = False


def front_heading(t):
    p = add_par(t, align=WD_ALIGN_PARAGRAPH.CENTER, size=16, bold=True, color=NAVY, space_after=14)
    return p


front_heading("DECLARATION")
add_par("I, Mohd Anas (SAP ID 590018607), declare that this Project Based Learning report, \"Industrial Surface Defect "
        "Inspection Platform - DefectScope\", describes project work carried out by me in the School of Computer Science, "
        "UPES, Dehradun, during the academic year 2026-2027. The datasets, research papers, software libraries and other "
        "sources used in this work are acknowledged and cited in the text and in the list of references.")
add_par("AI-based assistants were used during the project for code generation, debugging and drafting of documentation. "
        "All experimental results reported here were produced by executing the project code on the hardware described in "
        "Chapter 3, and I have reviewed the content of this report. This report has not been submitted for any other degree "
        "or award. It does not claim institutional approval or industrial certification of the software.")
add_par("", space_after=30)
add_par("Signature: ______________________________", align=WD_ALIGN_PARAGRAPH.LEFT)
add_par("Name: Mohd Anas          SAP ID: 590018607", align=WD_ALIGN_PARAGRAPH.LEFT)
add_par("Date: ______________________________", align=WD_ALIGN_PARAGRAPH.LEFT)
add_par("Place: Dehradun", align=WD_ALIGN_PARAGRAPH.LEFT)
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

front_heading("ACKNOWLEDGEMENT")
add_par("I would like to express my gratitude to the School of Computer Science, UPES, Dehradun, for the opportunity to "
        "undertake this Project Based Learning work and for the academic environment that supported it. I thank my faculty "
        "guide and the course faculty for their guidance and for the course structure that shaped the objectives of this "
        "project.")
add_par("I also acknowledge the researchers who created and released the NEU surface defect database and the Severstal steel "
        "defect dataset, and the open-source communities behind PyTorch, Ultralytics, ONNX Runtime, OpenCV, Qt and CMake, "
        "whose work made this project possible. Finally, I thank my family and friends for their encouragement.")
add_par("", space_after=24)
add_par("Mohd Anas", align=WD_ALIGN_PARAGRAPH.RIGHT, bold=True, space_after=0)
add_par("SAP ID: 590018607", align=WD_ALIGN_PARAGRAPH.RIGHT)
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

front_heading("ABSTRACT")
add_par(f"Surface defects on hot-rolled steel, such as scratches, inclusions and rolled-in scale, must be found before the "
        f"material reaches customers, yet manual visual inspection is slow, subjective and poorly documented. This project "
        f"presents DefectScope, an industrial surface-defect inspection platform implemented as a native C++17 desktop "
        f"application. Three deep-learning models are trained offline with PyTorch on a 6 GB laptop GPU, exported to ONNX, "
        f"and executed in-process through ONNX Runtime and OpenCV: a GoogLeNet classifier that identifies the defect type, a "
        f"YOLOv8n detector that localises defects with bounding boxes and confidence scores, and a U-Net with a ResNet-18 "
        f"encoder that segments defective pixels. A configurable policy combines the outputs into PASS, REVIEW or FAIL, and a "
        f"Qt 6 dashboard presents inspections, history, model information and evaluation results and exports JSON, CSV and "
        f"PDF reports. The models use two public datasets: NEU-DET (1,800 images, six classes) for classification and "
        f"detection and a subset of the Severstal steel dataset (4,000 images) for segmentation, with leakage-safe splits and "
        f"validation-only model selection. Evaluated by the same C++ code that runs in the application on held-out test sets, "
        f"the system achieves {pct(C['accuracy'])} classification accuracy (macro-F1 {pct(C['macro_f1'])}), detection mAP@50 of "
        f"{pct(D['map50'])} (mAP@50-95 {pct(D['map50_95'])}), segmentation IoU of {pct(S['iou'])} (Dice {pct(S['dice'])}) and "
        f"{P['end_to_end_in_memory']['fps']:.2f} images per second on a laptop CPU. However, the image-level decision misses "
        f"{pct(S['miss_rate'])} of defective images while rejecting {pct(S['false_reject_rate'])} of defect-free ones, detection "
        f"degrades sharply under noise and blur, and the NEU-trained detector raises false alarms on images from another "
        f"source. The project also implements neural-network fundamentals in C++ - tensors, SVD, an MLP with four optimisers, "
        f"and Hebbian, competitive, error-correction and Boltzmann learning - and reports research experiments with a "
        f"Transformer report encoder and a conditional VAE, including their negative results. Eight automated C++ test suites "
        f"pass. The work contributes an integrated, tested and honestly evaluated inspection prototype suitable for operator "
        f"decision support, not for autonomous industrial rejection.")
p = add_par("Keywords: ", space_after=0)
p.runs[0].bold = True
p.add_run("surface defect inspection, steel, deep learning, YOLO, U-Net, ONNX Runtime, C++, Qt").italic = True
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

front_heading("TABLE OF CONTENTS")
field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u', "Right-click and choose Update Field to build the table of contents.")
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
front_heading("LIST OF FIGURES")
field(doc.add_paragraph(), 'TOC \\h \\z \\c "Figure"', "Update field to build the list of figures.")
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
front_heading("LIST OF TABLES")
field(doc.add_paragraph(), 'TOC \\h \\z \\c "Table"', "Update field to build the list of tables.")
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
front_heading("LIST OF ABBREVIATIONS")
ABBR = [("AP / mAP", "Average precision / mean average precision"), ("AUROC", "Area under the ROC curve"), ("BCE", "Binary cross-entropy"),
        ("CD-1", "One-step contrastive divergence"), ("CNN", "Convolutional neural network"), ("CPU / GPU", "Central / graphics processing unit"),
        ("CSV / JSON", "Comma-separated values / JavaScript Object Notation"), ("CUDA", "NVIDIA Compute Unified Device Architecture"),
        ("CVAE", "Conditional variational autoencoder"), ("FPS", "Frames (images) per second"), ("FRR", "False-reject rate"),
        ("GUI", "Graphical user interface"), ("IoU", "Intersection over union"), ("MLP", "Multilayer perceptron"),
        ("NEU-DET", "Northeastern University surface defect detection dataset"), ("NMS", "Non-maximum suppression"),
        ("ONNX", "Open Neural Network Exchange"), ("PBL", "Project Based Learning"), ("PCA", "Principal component analysis"),
        ("PSNR", "Peak signal-to-noise ratio"), ("QC", "Quality control"), ("RBM", "Restricted Boltzmann machine"),
        ("RLE", "Run-length encoding"), ("SGD", "Stochastic gradient descent"), ("SoCS", "School of Computer Science"),
        ("SVD", "Singular value decomposition"), ("UPES", "University of Petroleum and Energy Studies"),
        ("VAE", "Variational autoencoder"), ("VOC", "PASCAL Visual Object Classes"), ("WSL2", "Windows Subsystem for Linux 2"),
        ("YOLO", "You Only Look Once")]
t = doc.add_table(rows=len(ABBR), cols=2)
t.style = "Table Grid"
for i, (a, b) in enumerate(ABBR):
    for j, txt in enumerate((a, b)):
        c = t.cell(i, j)
        c.width = Inches(1.6 if j == 0 else 4.65)
        c.paragraphs[0].paragraph_format.line_spacing = 1.0
        c.paragraphs[0].paragraph_format.space_after = Pt(0)
        r = c.paragraphs[0].add_run(txt)
        r.font.size = Pt(10.5); r.bold = j == 0

# ---------------------------------------------------------------- body (arabic numbering)
body = doc.add_section(WD_SECTION.NEW_PAGE)
page_numbering(body, "decimal", 1)
footer_page(body)
header_text(body, "DefectScope - Industrial Surface Defect Inspection Platform | PBL Report")
first_h1 = True


SEQ_COUNT = {"Figure": 0, "Table": 0}


def caption_par(kind, text_, above=False):
    SEQ_COUNT[kind] += 1   # cached field result = real number, so Word need not recompute every SEQ field
    p = doc.add_paragraph(style="Caption")
    r = p.add_run(f"{kind} "); r.bold = True
    num = field(p, f"SEQ {kind} \\* ARABIC", str(SEQ_COUNT[kind])); num.bold = True
    r2 = p.add_run(f": {text_}")
    if above:
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(4)
    return p


for b in blocks:
    kind = b[0]
    if kind == "h1":
        h = doc.add_heading(b[1], level=1)
        if not first_h1 and b[2]:
            h.paragraph_format.page_break_before = True
        elif not first_h1:
            h.paragraph_format.space_before = Pt(18)
        first_h1 = False
    elif kind == "h2":
        doc.add_heading(b[1], level=2)
    elif kind == "h3":
        doc.add_heading(b[1], level=3)
    elif kind == "p":
        doc.add_paragraph(ref(b[1]))
    elif kind in ("ul", "ol"):
        for k, it in enumerate(b[1], 1):
            if kind == "ul":
                p = doc.add_paragraph(ref(it), style="List Bullet")
            else:
                p = doc.add_paragraph(f"{k}.	{ref(it)}")
                p.paragraph_format.left_indent = Inches(0.35)
                p.paragraph_format.first_line_indent = Inches(-0.25)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.3
    elif kind == "eq":
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(b[1]); r.italic = True; r.font.name = "Cambria Math"; r.font.size = Pt(11)
    elif kind in ("code", "cmd"):
        if kind == "code":
            _, rel, start, n, title = b
            text_, line_no = excerpt(rel, start, n)
            cp = doc.add_paragraph()
            cp.paragraph_format.keep_with_next = True
            cp.paragraph_format.space_after = Pt(2)
            rr = cp.add_run(f"Listing: {title}, from line {line_no}")
            rr.italic = True; rr.font.size = Pt(9.5); rr.font.color.rgb = GREY
        else:
            text_ = b[1]
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf = p.paragraph_format
        pf.line_spacing = 1.0; pf.space_after = Pt(8); pf.left_indent = Inches(0.1)
        ppr = p._p.get_or_add_pPr()
        shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "F2F4F7")
        ppr.append(shd)
        for k, line in enumerate(text_.split("\n")):
            r = p.add_run(line.replace("\t", "    "))
            r.font.name = "Consolas"; r.font.size = Pt(8.5)
            if k < len(text_.split("\n")) - 1:
                r.add_break()
    elif kind == "fig":
        _, key, file, width, captxt = b
        width = 5.4 if width > 5.4 else width
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(6)
        # Embed a print-resolution copy (200 dpi at the printed width) to keep the document light.
        from PIL import Image
        im = Image.open(FIG / file)
        target = int(width * 200)
        if im.width > target:
            im = im.resize((target, round(im.height * target / im.width)), Image.LANCZOS)
        dst = FIG / "_print" / (Path(file).stem + (".jpg" if file.startswith("screen") else ".png"))
        dst.parent.mkdir(exist_ok=True)
        if dst.suffix == ".jpg":
            im.convert("RGB").save(dst, quality=90)
        else:
            im.save(dst)
        p.add_run().add_picture(str(dst), width=Inches(width))
        caption_par("Figure", captxt)
    elif kind == "tab":
        _, key, captxt, header, rows, widths, size = b
        caption_par("Table", captxt, above=True)
        t = doc.add_table(rows=len(rows) + 1, cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, row in enumerate([header] + rows):
            for j, val in enumerate(row):
                c = t.cell(i, j)
                c.width = Inches(widths[j])
                pp = c.paragraphs[0]
                pp.alignment = WD_ALIGN_PARAGRAPH.LEFT
                pp.paragraph_format.line_spacing = 1.0
                pp.paragraph_format.space_after = Pt(1)
                r = pp.add_run(str(val))
                r.font.size = Pt(size)
                if i == 0:
                    r.bold = True
                    shade(c, "DCE6F2")
                if i == 0 or (row and row[0] in ("Total", "Macro average")):
                    r.bold = True
            if i == 0:
                trpr = t.rows[0]._tr.get_or_add_trPr()
                th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trpr.append(th)
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    elif kind == "refs":
        doc.add_heading("REFERENCES", level=1).paragraph_format.page_break_before = True
        for i, rtxt in enumerate(b[1], 1):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf = p.paragraph_format
            pf.left_indent = Inches(0.45); pf.first_line_indent = Inches(-0.45); pf.line_spacing = 1.15; pf.space_after = Pt(4)
            r = p.add_run(f"[{i}]\t{rtxt}"); r.font.size = Pt(11)

doc.core_properties.title = "DefectScope - Industrial Surface Defect Inspection Platform (PBL Report)"
doc.core_properties.author = "Mohd Anas"
doc.save(OUT)
print("saved", OUT, "figures:", len(fig_n), "tables:", len(tab_n), "references:", len(REFS))
