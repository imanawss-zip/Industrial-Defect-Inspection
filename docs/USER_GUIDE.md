# User Guide — DefectScope Inspection Application (`idi_gui`)

Launch (see `docs/INSTALL.md`): `~/idi-build/idi_gui` from the project root, or
`~/idi-build/idi_gui --config configs/app_config.yaml`. The window title is *Industrial Surface Defect Inspection Platform*.
The pill at the top right shows **● Models ready · CPU** when the three ONNX models loaded.

Screenshots of every page are in `docs/screenshots/` (captured automatically by the GUI test).

## Inspecting an image

1. Open **Image Inspection** in the sidebar.
2. **Select Image…** — choose a JPG/PNG/BMP/TIFF (samples: `demo/samples/`).
3. **▶ Run Inspection** — the C++ pipeline runs in a background thread:
   YOLO detection → defect-type classifier → U-Net segmentation → pass/fail policy.
4. Read the result:
   - *Annotated Result*: boxes with `#id class confidence`, red segmentation overlay, verdict banner.
   - *Decision*: PASS / REVIEW / FAIL with the reason.
   - *Defect type*: classifier probabilities for the six NEU classes.
   - *Segmentation*: number of defect regions and defect-area share.
   - *Timing*: per-model latency measured on this run.
5. Toggle **Boxes / Labels / Segmentation overlay** to change the display (no re-inference).
6. **Save Annotated…** writes a PNG/JPG. **Export Report ▾** writes JSON, CSV or PDF for this inspection.

**Inspect Folder…** runs every image in a folder (progress in the status bar, *Cancel batch* to stop).

Every inspection is appended to `<output>/history.jsonl` and its annotated image is saved to `<output>/annotated/`.

## Other pages

| Page | Content (all from real data) |
|---|---|
| Dashboard | Totals, defects detected, last top confidence, model status, last/mean processing time and FPS, PASS/REVIEW/FAIL counts, detections per class, latest annotated image, recent inspections |
| Inspection Results | Table of detections (ID, category, confidence, x, y, w, h, timestamp, status) and segmentation regions |
| Model Information | Path, architecture, version, tensor shapes and provider read from the live ONNX Runtime sessions; held-out test metrics from `models/deploy/manifest.json` |
| Evaluation | Tables from `evaluation/summary.json` and figures from `evaluation/figures/` (confusion matrices, PR/mAP, losses, comparisons, robustness, latency) |
| Inspection History | Filterable list of all stored inspections; double-click to reopen; export CSV/JSON; clear |
| Settings | Confidence/NMS thresholds, REVIEW/FAIL policy, segmentation thresholds, model files, CPU/GPU device, threads, input/output directories; *Apply* or *Apply & Save to config file* |

## Decision policy (prototype)

- **FAIL** if any detection confidence ≥ *FAIL at confidence* (default 0.50) or segmented area ≥ *FAIL at defect area*.
- **REVIEW** if any detection confidence ≥ *REVIEW at confidence* (default 0.25).
- **PASS** otherwise.

This rule is a configurable prototype. **It is not an industrial safety certification**; a qualified inspector must
confirm every disposition. The detector and classifier were trained on NEU images (200 × 200 crops of hot-rolled
strip); the segmenter on Severstal strip images. On images from other sources the outputs are unvalidated.

## Command-line tools

- `idi_inspect --input <image|folder> [--out dir]` — headless batch inspection: annotated images, per-image JSON, CSV summary.
- `idi_evaluate [--quick]` — full C++ evaluation on the held-out test sets → `evaluation/cpp/cpp_evaluation.json`.
- `fundamentals_demo --root .` — C++ mathematics / neural-network experiments → `experiments/fundamentals/`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Configuration not found" | Start from the project root or pass `--config configs/app_config.yaml` |
| "Model error" pill | Check the paths in Settings; `models/deploy/*.onnx` must exist |
| GPU option disabled | The linked ONNX Runtime build is CPU-only; the app runs on CPU |
| Invalid image | A warning is shown; nothing is recorded as a pass |
