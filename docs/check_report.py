"""QA for the exported report PDF: page size/count, required chapters, metric values vs. the evaluation JSON,
caption numbering, student details, unresolved placeholders, and contact sheets of every page for visual review.
  python docs/check_report.py <out_dir_for_page_images>
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "docs/DefectScope_Final_Project_Report.pdf"
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/_qa"
out.mkdir(parents=True, exist_ok=True)

doc = pymupdf.open(PDF)
w_mm, h_mm = doc[0].rect.width / 72 * 25.4, doc[0].rect.height / 72 * 25.4
text = "\n".join(p.get_text() for p in doc)
flat = re.sub(r"\s+", " ", text)
print(f"pages={doc.page_count} size={w_mm:.0f}x{h_mm:.0f} mm")

chapters = ["INTRODUCTION", "LITERATURE REVIEW", "REQUIREMENT ANALYSIS", "DATASET COLLECTION", "MATHEMATICAL AND NEURAL-NETWORK",
            "DEEP-LEARNING MODEL DEVELOPMENT", "C++ INFERENCE AND GUI", "EXPERIMENTAL RESULTS", "TESTING AND VALIDATION",
            "CONCLUSION AND FUTURE SCOPE", "REFERENCES", "APPENDIX A", "APPENDIX H", "DECLARATION", "ACKNOWLEDGEMENT", "ABSTRACT",
            "TABLE OF CONTENTS", "LIST OF FIGURES", "LIST OF TABLES", "LIST OF ABBREVIATIONS"]
missing = [c for c in chapters if c not in flat]
print("missing sections:", missing or "none")

c = json.loads((ROOT / "evaluation/cpp/cpp_evaluation.json").read_text())
C, D, S, P = c["classification"], c["detection"], c["segmentation"], c["performance"]
metrics = {"accuracy": f"{100 * C['accuracy']:.2f}%", "macro F1": f"{100 * C['macro_f1']:.2f}%", "mAP@50": f"{100 * D['map50']:.2f}%",
           "mAP@50-95": f"{100 * D['map50_95']:.2f}%", "IoU": f"{100 * S['iou']:.2f}%", "Dice": f"{100 * S['dice']:.2f}%",
           "FRR": f"{100 * S['false_reject_rate']:.2f}%", "miss": f"{100 * S['miss_rate']:.2f}%",
           "latency": f"{P['end_to_end_in_memory']['mean_ms']:.2f}", "FPS": f"{P['end_to_end_in_memory']['fps']:.2f}"}
for k, v in metrics.items():
    print(f"metric {k:10s} {v:8s} present={v in flat}")

for who in ("Mohd Anas", "590018607", "School of Computer Science", "2026-2027"):
    print(f"detail {who!r} present={who in flat}")
figs = sorted({int(n) for n in re.findall(r"Figure (\d+):", flat)})
tabs = sorted({int(n) for n in re.findall(r"Table (\d+):", flat)})
print("figure captions:", len(figs), "contiguous" if figs == list(range(1, len(figs) + 1)) else f"GAPS {figs}")
print("table captions:", len(tabs), "contiguous" if tabs == list(range(1, len(tabs) + 1)) else f"GAPS {tabs}")
for bad in ("Update field", "Error! Bookmark", "Error! Reference", "{fig:", "{tab:", "lorem"):
    if bad.lower() in flat.lower():
        print("PROBLEM text found:", bad)
print("placeholders:", sorted(set(re.findall(r"\[[A-Z][^\]]{3,40}\]", flat))))

# contact sheets: 6 pages per sheet
thumbs = [Image.frombytes("RGB", (pm.width, pm.height), pm.samples) for pm in (p.get_pixmap(dpi=60) for p in doc)]
for s in range(0, len(thumbs), 6):
    group = thumbs[s:s + 6]
    tw, th = group[0].size
    sheet = Image.new("RGB", (3 * tw + 40, 2 * th + 30), (120, 120, 120))
    for i, im in enumerate(group):
        sheet.paste(im, (10 + (i % 3) * (tw + 10), 10 + (i // 3) * (th + 10)))
    sheet.save(out / f"sheet_{s // 6 + 1:02d}.png")
print("contact sheets:", len(range(0, len(thumbs), 6)), "in", out)
