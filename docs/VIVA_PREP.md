# DefectScope — Viva / Presentation Preparation

## 0. Tonight (15 minutes)

1. Open PowerShell and launch the app once to make sure it starts:
   `wsl -- bash -lc 'cd "/mnt/c/Users/Anas/OneDrive/Desktop/Industrial-Defect-Inspection" && bash demo/run_demo.sh'`
2. Run the tests once so you can show the result live:
   `wsl -- bash -lc 'ctest --test-dir ~/idi-build'`  → expect **100% tests passed, 0 tests failed out of 8**
3. Keep these open in tabs: `presentation/DefectScope_Final_Presentation.pptx`, `docs/DefectScope_Final_Project_Report.pdf`,
   VS Code on the repository.
4. If WSL is slow to start, run `wsl -- echo ok` a minute before presenting (first start takes a few seconds).

## 1. Two-minute pitch (say this first)

> "DefectScope inspects steel-surface images for manufacturing defects. It runs three deep-learning models — a
> **GoogLeNet classifier** that says which defect type it is, a **YOLOv8n detector** that draws boxes with confidence
> scores, and a **U-Net** that marks the defective pixels. The models are trained in Python with PyTorch on my RTX 4050,
> exported to **ONNX**, and run inside a native **C++17 / Qt 6** desktop application using **ONNX Runtime** and
> **OpenCV** — no Python is needed at inspection time. The app gives a PASS / REVIEW / FAIL decision, saves annotated
> images and exports JSON, CSV and PDF reports. I evaluated everything on held-out test data with the same C++ code the
> app uses: **98.89 % classification accuracy, 70.94 % detection mAP@50, 50.37 % segmentation IoU, 11.6 images per second
> on a CPU**. The main limitation is that it still misses about **20 %** of defective images, so I recommend it as
> decision support for an inspector, not for automatic rejection."

## 2. Live demo (3–4 minutes)

| Step | What to do | What to say |
|---|---|---|
| 1 | Run `ctest` | "8 automated C++ test suites, including tests that load the real models and an off-screen GUI test." |
| 2 | Launch the app (`demo/run_demo.sh`) | "Native C++ Qt application; the green pill shows the three ONNX models loaded on the CPU." |
| 3 | Image Inspection → **Select Image** → `demo/samples/scratches_241.jpg` → **Run Inspection** | Point at boxes + confidences, classifier probabilities, FAIL reason, timing (~80 ms). |
| 4 | Toggle **Segmentation overlay** off/on | "Toggling only re-draws; it does not re-run the models." |
| 5 | Select `demo/samples/severstal_defect_f32454873.jpg` → Run | "Segmentation model trained on Severstal steel images." |
| 6 | Select `demo/samples/invalid_file_example.jpg` | "Invalid input is handled gracefully — no crash." |
| 7 | **Export Report ▾ → PDF**, open it | "Reports contain the real results and a disclaimer." |
| 8 | Inspection Results, History, Evaluation, Settings pages | "Evaluation page reads measured results from files — nothing hard-coded." |

## 3. Code map — "show me where X is"

| Question | File | What to point at |
|---|---|---|
| Where is ONNX Runtime used? | `src/inference/onnx_model.cpp` | `OnnxModel` constructor (session, CPU/CUDA fallback) and `run()` |
| How is YOLO output decoded? | `src/inference/models.cpp` → `YoloDetector::detect` | output `[1,10,2100]`: 4 box values + 6 class scores per anchor; threshold; class-wise NMS |
| Letterbox / box scaling? | `src/inference/models.cpp` → `letterbox`, `Letterbox::to_original` | scale `r = min(320/h, 320/w)`, grey-114 padding, inverse mapping + clipping |
| NMS? | `src/utilities/metrics.cpp` → `nms` | sort by score, suppress IoU > 0.45 |
| Classifier? | `models.cpp` → `DefectClassifier::classify` | grey 200×200, softmax |
| Segmentation? | `models.cpp` → `DefectSegmenter::segment` | sigmoid, resize, threshold 0.5, connected components |
| PASS/REVIEW/FAIL? | `src/inference/pipeline.cpp` → `InspectionPipeline::decide` | FAIL ≥ 0.50 conf or confident area; REVIEW ≥ 0.25 |
| GUI? | `src/gui/main_window.cpp` | pages built in `buildDashboard`, `buildInspection` …; inference in a worker thread (`QtConcurrent::run`) |
| Reports / history? | `src/reporting/report.cpp`; PDF in `MainWindow::exportReport` | JSON, CSV, `history.jsonl`; PDF via `QPdfWriter` |
| Config? | `configs/app_config.yaml`, `src/utilities/config.cpp` | thresholds, model paths, decision source |
| mAP calculation? | `src/utilities/metrics.cpp` → `evaluate_detections` (same as `training/detection/det_metrics.py`) | COCO 101-point AP, IoU 0.50:0.95 |
| C++ evaluation? | `src/apps/idi_evaluate.cpp` | accuracy, mAP, IoU, FRR, latency, memory, robustness |
| Neural-network fundamentals | `src/fundamentals/network.cpp` | `forward_all`, `gradients` (backprop), `fit` (BatchGD/SGD/Momentum/Nesterov) |
| SVD | `src/fundamentals/linalg.cpp` → `svd` | one-sided Jacobi rotations |
| Learning rules | `src/fundamentals/learning_rules.cpp`, `fundamentals.cpp` | Hebbian, Oja, competitive, perceptron, RBM (CD-1) |
| Tests | `tests/*.cpp`, registered in `CMakeLists.txt` | `TEST_CASE` / `CHECK` harness in `tests/test_framework.hpp` |
| Training | `training/classification/train_classifier.py`, `training/detection/train_yolo.py`, `training/segmentation/train_segmentation.py` | train → val selection → test once → ONNX export + parity check |
| Model selection | `evaluation/select_and_deploy.py` | chooses models on **validation** only, writes `models/deploy/` + config |

## 4. Dataset answers

**NEU-DET** (Northeastern University, China — Song & Yan)
- 1,800 grey images, 200 × 200 px, **6 classes × 300**: crazing, inclusion, patches, pitted surface, rolled-in scale, scratches.
- Bounding boxes in Pascal VOC XML (1–9 boxes per image). Used for **classification and detection**.
- Split: **train 1,224 / val 216 / test 360**. The Kaggle copy's "validation" folder (60 per class) is my untouched **test**
  set; I split the train folder 85/15 into train/val.

**Severstal** (Kaggle competition 2019, PAO Severstal)
- My copy: 12,568 images at **512 × 256** (original competition images are 1600 × 256); 6,666 with defects, 5,902 defect-free.
- Masks are **run-length encoded (RLE)** in `train.csv`; 4 classes, merged into one binary "defect" mask. Used for **segmentation**.
- Subset of 3,000 defective + 1,000 clean images, split **70/15/15 → 2,800 / 600 / 600** (test has 150 defect-free images).

**Preparation** — `training/prepare_datasets.py`, seed 42
- Exact duplicate check with **MD5**: 0 duplicates across splits.
- Near-duplicate check with a **256-bit difference hash**: NEU hits were hash collisions between different classes;
  Severstal hits are neighbouring frames from the same strip (a known residual leakage risk — no coil IDs available).
- **Leakage prevention**: split at image level before training; augmentation only on training batches; models chosen on
  validation only; test evaluated once; VAE synthetic images never in val/test.
- **Licence**: NEU has no formal open licence (research use with citation); Severstal is Kaggle competition data
  (non-commercial). Used for academic work only, not redistributed.
- Magnetic Tile dataset: **not used** (Severstal chosen because it is steel and has pixel masks).

## 5. Numbers to remember (held-out test, C++ evaluation)

| Metric | Value |
|---|---|
| Classification accuracy / macro-F1 (GoogLeNet, 360 images) | **98.89 % / 98.89 %** (356 of 360 correct) |
| Detection mAP@50 / mAP@50-95 (YOLOv8n) | **70.94 % / 34.55 %** |
| Segmentation IoU / Dice (ResNet18-U-Net, 600 images) | **50.37 % / 66.99 %** |
| False-reject rate (150 clean images) | **14.00 %** |
| Miss rate (450 defective images) | **19.78 %** |
| Latency / throughput (CPU, 3 models) | **86.4 ms / 11.6 FPS** |
| Peak memory | **643 MB** |
| Tests | **8 / 8 suites passed** (302 checks in the harness suites) |

Benchmarks: classifier — scratch CNN 0.747, ResNet-18 0.981, GoogLeNet 0.989. Detector — YOLO11n 0.734, YOLOv8n 0.709,
Faster R-CNN 0.759 (mAP@50). Segmenter — U-Net 0.464 vs ResNet18-U-Net 0.504 IoU.

## 6. Likely questions and short answers

- **Why C++?** Factory PCs often have no Python or GPU; C++ gives a single native application, lower latency, and the
  course requires C++. Python is used only offline for training.
- **Why ONNX?** It decouples training (PyTorch) from deployment (C++). I verified the ONNX output matches PyTorch to ~1e-6,
  and the C++ evaluation reproduces the Python test metrics exactly.
- **Why YOLOv8n and not YOLO11n, which scored higher on test?** I selected on **validation** mAP@50-95, where YOLOv8n won.
  Switching after looking at test results would be test-set leakage.
- **Why not deploy Faster R-CNN (best mAP)?** Two-stage, ~13× more parameters, ~28 ms on a GPU, lower precision; YOLO is
  single-stage and real-time on a CPU.
- **Why is mAP@50-95 so much lower than mAP@50?** Defects like crazing have fuzzy edges, so boxes rarely match the
  annotation tightly at high IoU thresholds.
- **What is NMS?** Removes duplicate boxes: keep the highest score, drop overlapping boxes with IoU > 0.45, per class.
- **What is letterboxing?** Resize keeping the aspect ratio and pad to 320 × 320, so boxes can be mapped back exactly.
- **Why is the miss rate a problem?** One in five defective parts would pass; in a plant those reach customers. So the
  system is decision support with human review, not certified for automatic rejection.
- **How did you choose the reject threshold?** On validation: area of pixels with probability ≥ 0.95 (AUROC 0.94 vs
  0.90 for p ≥ 0.5), threshold set so validation false rejects ≤ 10 %.
- **Weak results?** The Transformer (0.90) lost to a bag-of-words baseline (0.99); VAE images lowered accuracy
  (0.764 → 0.639); heavy augmentation hurt the small CNN. I report these honestly.
- **Domain shift?** The detector never saw defect-free images; on clean Severstal images it raised false alarms (only
  19/150 pass with the combined policy, 129/150 with segmentation-only). That's why the decision source is configurable.
- **Did you use AI tools?** Yes — AI assistants helped with code and documentation; all results come from running the code,
  and I can explain each module. (Answer honestly; this is stated in the report's declaration.)
- **Backpropagation in one line?** Output error = prediction − target; multiply backwards by the transposed weights and
  the activation derivative; gradient = error × previous activation.
- **Momentum vs Nesterov?** Momentum keeps a velocity of past gradients; Nesterov computes the gradient at the look-ahead
  point (w + μv), usually converging a little more smoothly.

## 7. If something goes wrong during the demo

- App does not open → use the screenshots in `presentation/assets/screens_hd/` and the slides; show `ctest` output.
- Model error pill → run from the repository folder (the app finds `configs/app_config.yaml` there).
- WSL hangs → `wsl --shutdown` in PowerShell, then launch again.
