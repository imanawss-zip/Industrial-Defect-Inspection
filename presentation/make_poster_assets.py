"""Assets for the A3 poster (presentation/assets/poster/):
  icons/*.png               simple white line icons drawn here with Pillow (no third-party logos)
  neu_predictions.png       deployed YOLOv8n ONNX predictions on six NEU-DET *test* images (real boxes + confidences)
  severstal_segmentation.png deployed ResNet18-U-Net ONNX on a Severstal *test* image (median per-image IoU): GT vs prediction
  latency_chart data is read by the poster builder directly from evaluation/cpp/cpp_evaluation.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation/assets/poster"
ICONS = OUT / "icons"
S = 512
W = (255, 255, 255, 255)
LW = 30


def canvas():
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    return im, ImageDraw.Draw(im)


def font(size):
    import matplotlib
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"), size)


def icon_image(d):
    d.rounded_rectangle((70, 110, 442, 402), 36, outline=W, width=LW)
    d.ellipse((150, 160, 220, 230), fill=W)
    d.line([(100, 370), (200, 270), (270, 330), (340, 230), (420, 330)], fill=W, width=LW, joint="curve")


def icon_sliders(d):
    for i, (y, x) in enumerate([(150, 330), (256, 180), (362, 290)]):
        d.line([(80, y), (432, y)], fill=W, width=LW)
        d.ellipse((x - 42, y - 42, x + 42, y + 42), fill=W)


def icon_network(d):
    layers = [[180, 332], [130, 256, 382], [180, 332]]
    xs = [110, 256, 402]
    pts = [[(x, y) for y in ys] for x, ys in zip(xs, layers)]
    for a, b in zip(pts, pts[1:]):
        for p in a:
            for q in b:
                d.line([p, q], fill=W, width=12)
    for col in pts:
        for x, y in col:
            d.ellipse((x - 36, y - 36, x + 36, y + 36), fill=W)


def icon_chip(d):
    d.rounded_rectangle((140, 140, 372, 372), 24, outline=W, width=LW)
    d.rectangle((205, 205, 307, 307), fill=W)
    for t in (195, 256, 317):
        d.line([(t, 70), (t, 140)], fill=W, width=22); d.line([(t, 372), (t, 442)], fill=W, width=22)
        d.line([(70, t), (140, t)], fill=W, width=22); d.line([(372, t), (442, t)], fill=W, width=22)


def icon_clipboard(d):
    d.rounded_rectangle((110, 100, 402, 450), 30, outline=W, width=LW)
    d.rounded_rectangle((185, 62, 327, 138), 20, fill=W)
    d.line([(170, 290), (235, 355), (350, 220)], fill=W, width=36, joint="curve")


def icon_tag(d):
    d.polygon([(90, 110), (270, 110), (430, 270), (270, 430), (90, 250)], outline=W, width=LW)
    d.ellipse((150, 160, 210, 220), fill=W)


def icon_target(d):
    for (x0, y0, sx, sy) in [(80, 80, 1, 1), (432, 80, -1, 1), (80, 432, 1, -1), (432, 432, -1, -1)]:
        d.line([(x0, y0), (x0 + 90 * sx, y0)], fill=W, width=LW)
        d.line([(x0, y0), (x0, y0 + 90 * sy)], fill=W, width=LW)
    d.ellipse((176, 176, 336, 336), outline=W, width=26)
    d.ellipse((236, 236, 276, 276), fill=W)


def icon_segment(d):
    d.rounded_rectangle((80, 80, 432, 432), 30, outline=W, width=LW)
    d.polygon([(170, 330), (150, 240), (210, 170), (300, 180), (360, 250), (340, 340), (260, 370)], fill=W)


def icon_dashboard(d):
    d.rounded_rectangle((60, 90, 452, 360), 26, outline=W, width=LW)
    d.line([(256, 360), (256, 420)], fill=W, width=LW)
    d.line([(170, 430), (342, 430)], fill=W, width=LW)
    for x, h in ((140, 70), (220, 140), (300, 100), (380, 180)):
        d.rectangle((x - 22, 320 - h, x + 22, 320), fill=W)


def icon_report(d):
    d.polygon([(120, 60), (320, 60), (400, 140), (400, 452), (120, 452)], outline=W, width=LW)
    d.line([(320, 60), (320, 140), (400, 140)], fill=W, width=22)
    for y in (220, 290, 360):
        d.line([(175, y), (345, y)], fill=W, width=24)


def icon_clock(d):
    d.ellipse((70, 70, 442, 442), outline=W, width=LW)
    d.line([(256, 256), (256, 140)], fill=W, width=LW)
    d.line([(256, 256), (345, 310)], fill=W, width=LW)
    d.ellipse((236, 236, 276, 276), fill=W)


def icon_mixed(d):  # inconsistent results: diverging arrows
    d.line([(90, 380), (256, 256)], fill=W, width=LW)
    for ang in (-50, 0, 50):
        a = math.radians(ang - 45)
        x, y = 256 + 170 * math.cos(a), 256 + 170 * math.sin(a)
        d.line([(256, 256), (x, y)], fill=W, width=LW)
        d.ellipse((x - 30, y - 30, x + 30, y + 30), fill=W)


def icon_magnifier(d):
    d.ellipse((80, 80, 330, 330), outline=W, width=LW)
    d.line([(305, 305), (430, 430)], fill=W, width=48)
    d.ellipse((190, 190, 222, 222), fill=W)


def icon_repeat(d):
    d.arc((90, 90, 422, 422), 200, 520 - 40, fill=W, width=LW)
    d.polygon([(80, 230), (170, 230), (125, 300)], fill=W)
    d.polygon([(432, 282), (342, 282), (387, 212)], fill=W)


def icon_warning(d):
    d.polygon([(256, 60), (460, 430), (52, 430)], outline=W, width=LW)
    d.line([(256, 190), (256, 320)], fill=W, width=36)
    d.ellipse((236, 355, 276, 395), fill=W)


def icon_star(d):
    pts = []
    for i in range(10):
        r = 200 if i % 2 == 0 else 85
        a = math.radians(-90 + i * 36)
        pts.append((256 + r * math.cos(a), 270 + r * math.sin(a)))
    d.polygon(pts, fill=W)


def icon_chart(d):
    d.line([(80, 80), (80, 432), (440, 432)], fill=W, width=LW)
    for x, h in ((150, 120), (240, 200), (330, 280)):
        d.rectangle((x - 30, 432 - h, x + 30, 432), fill=W)
    d.line([(120, 250), (230, 180), (300, 210), (420, 100)], fill=W, width=20)


def icon_stack(d):
    for y in (130, 230, 330):
        d.polygon([(256, y - 60), (440, y), (256, y + 60), (72, y)], outline=W, width=24)


def icon_factory(d):
    d.polygon([(60, 440), (60, 250), (170, 320), (170, 250), (280, 320), (280, 250), (390, 320), (390, 120), (452, 120), (452, 440)],
              outline=W, width=LW)
    for x in (110, 220, 330):
        d.rectangle((x - 18, 370, x + 18, 405), fill=W)


def icon_flask(d):
    d.polygon([(200, 70), (312, 70), (312, 200), (440, 430), (72, 430), (200, 200)], outline=W, width=LW)
    d.polygon([(150, 330), (362, 330), (405, 410), (107, 410)], fill=W)


def icon_cap(d):
    d.polygon([(256, 110), (480, 210), (256, 310), (32, 210)], fill=W)
    d.polygon([(140, 270), (140, 370), (256, 420), (372, 370), (372, 270), (256, 330)], fill=W)
    d.line([(440, 225), (440, 360)], fill=W, width=18)


def icon_steel(d):  # steel coil / sheet
    d.ellipse((70, 120, 260, 392), outline=W, width=LW)
    d.ellipse((130, 210, 200, 302), fill=W)
    d.line([(165, 120), (440, 120)], fill=W, width=LW)
    d.line([(165, 392), (440, 392)], fill=W, width=LW)
    d.line([(440, 120), (440, 392)], fill=W, width=LW)


def icon_people(d):
    d.ellipse((196, 70, 316, 190), fill=W)
    d.pieslice((116, 220, 396, 500), 180, 360, fill=W)


ALL = {k[5:]: v for k, v in globals().items() if k.startswith("icon_") and k != "icon_image"} | {"image": icon_image}


def make_icons():
    ICONS.mkdir(parents=True, exist_ok=True)
    for name, fn in ALL.items():
        im, d = canvas()
        fn(d)
        im.save(ICONS / f"{name}.png")


def figures():
    sys.path.insert(0, str(ROOT / "presentation"))
    import make_figures as mf
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import onnxruntime as ort
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white", "savefig.facecolor": "white"})
    navy, cyan, yellow = "#0B2E6B", "#00A8E8", "#FFC72C"
    sess = ort.InferenceSession(str(ROOT / "models/deploy/detector.onnx"), providers=["CPUExecutionProvider"])
    classes = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
    fig, axs = plt.subplots(2, 3, figsize=(3.3, 2.45))
    found = {}
    for ax, c in zip(axs.flat, classes):
        img = cv2.imread(str(ROOT / f"datasets/NEU-YOLO-split/images/test/{c}_241.jpg"))
        dets = mf.detect(sess, img)
        found[c] = [(classes[k], round(s, 3)) for _, s, k in dets]
        ax.imshow(img[:, :, ::-1]); ax.axis("off")
        for (x, y, bw, bh), s, k in dets[:3]:
            ax.add_patch(patches.Rectangle((x, y), bw, bh, fill=False, ec=yellow, lw=1.1))
            ax.text(x + 1, max(y - 2, 9), f"{s:.2f}", color=navy, fontsize=4.2, weight="bold",
                    bbox=dict(fc=yellow, ec="none", pad=0.6))
        if not dets:   # honest: show the model's miss instead of picking another image
            ax.text(100, 185, "missed (no box ≥ 0.25)", ha="center", fontsize=4.4, color="white", weight="bold",
                    bbox=dict(fc="#C8102E", ec="none", pad=0.8))
        ax.set_title(c.replace("_", " "), fontsize=6.2, color=navy, weight="bold", pad=1.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01, wspace=0.05, hspace=0.16)
    fig.savefig(OUT / "neu_predictions.png", dpi=600)
    plt.close(fig)

    seg = ort.InferenceSession(str(ROOT / "models/deploy/segmenter.onnx"), providers=["CPUExecutionProvider"])
    name = json.loads((ROOT / "presentation/assets/figs/figure_provenance.json").read_text())["segmentation_examples"]["images"][1]
    img = mf.rgb(ROOT / "datasets/Severstal-seg-test/images" / name)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    x = cv2.resize(gray, (512, 256)).astype(np.float32)[None, None] / 255
    pred = (seg.run(None, {"image": x})[0][0, 0] >= 0).astype(np.uint8)
    gt = cv2.imread(str(ROOT / "datasets/Severstal-seg-test/masks" / (Path(name).stem + ".png")), cv2.IMREAD_GRAYSCALE) > 0
    iou = np.logical_and(pred, gt).sum() / np.logical_or(pred, gt).sum()
    fig, axs = plt.subplots(1, 2, figsize=(3.3, 0.95))
    axs[0].imshow(mf.overlay(img, gt, (0, 168, 232), 0.55)); axs[0].set_title("ground truth", fontsize=6, color=navy, weight="bold", pad=1.5)
    axs[1].imshow(mf.overlay(img, pred, (230, 40, 70), 0.55)); axs[1].set_title(f"U-Net prediction (IoU {iou:.2f})", fontsize=6, color=navy,
                                                                               weight="bold", pad=1.5)
    for a in axs: a.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.01, wspace=0.04)
    fig.savefig(OUT / "severstal_segmentation.png", dpi=600)
    plt.close(fig)
    (OUT / "provenance.json").write_text(json.dumps({"neu_predictions": found, "severstal_image": name, "severstal_iou": float(iou)}, indent=1))
    return found, name, iou


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    make_icons()
    print("icons:", sorted(p.stem for p in ICONS.glob("*.png")))
    print(figures())
