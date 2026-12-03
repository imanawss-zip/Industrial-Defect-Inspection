# Requirements Compliance Checklist

Status legend: ✅ complete and verified by execution · 🟡 partially complete / with documented limitation · ❌ missing.
"Evidence" points to code and to the files the code produced. Measured values are in [RESULTS.md](RESULTS.md).

## Mandatory university requirements

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Industry use case, stakeholder/functional/non-functional requirements, acceptance criteria, risks | ✅ | [TECHNICAL_REPORT.md §1](TECHNICAL_REPORT.md) — proposed targets kept separate from achieved results |
| 2 | Real datasets, exact URLs, licence, counts, resolution, classes, annotation, preprocessing, duplicates, splits, leakage | 🟡 | [DATASET_CARD.md](DATASET_CARD.md), `training/prepare_datasets.py`, `datasets/splits/*`. Limitation: formal licences of the Kaggle mirrors could not be verified; the supplied Severstal mirror URL returns 404; Severstal frame-level leakage cannot be excluded (no coil IDs) |
| 3 | C++ maths sandbox: tensors, broadcasting, inner product, matmul, reshape, SVD, numerical gradient check, visualisations, tests | ✅ | `src/fundamentals/{fundamentals,advanced,linalg}.*`, `tests/test_fundamentals*.cpp`, `experiments/fundamentals/{svd_low_rank_neu,matrix_heatmaps,conv2d_feature_maps}.png`. All implemented manually (no Eigen); OpenCV is used only for image I/O and plotting, and as a reference to validate `conv2d` |
| 4 | C++ McCulloch-Pitts, sigmoid neuron, MLP, forward/backprop, loss, updates, parameter & hyper-parameter tracking, tests | ✅ | `src/fundamentals/network.*` (`EpochRecord`, `Hyperparameters::to_json`), gradient check < 1e-6 in `test_fundamentals_ext`, `experiments/fundamentals/mlp_runs.csv` |
| 5 | BatchGD / SGD / Momentum / Nesterov; initialisation, normalisation, regularisation, augmentation, over-fitting, generalisation, ablations; real metrics and plots | ✅ | C++: `fundamentals_demo` MLP runs on real NEU images; PyTorch: `experiments/ablations/*`; figures 12–15 in `evaluation/figures/` |
| 6 | Hebbian, modified Hebbian, competitive, error-correction, Boltzmann learning with maths, code, tests, visualisations | ✅ | `src/fundamentals/learning_rules.*` (Hebb, Oja, competitive, perceptron/delta, RBM CD-1), tests in `test_fundamentals_ext`, figure 16, maths in [TECHNICAL_REPORT.md §4](TECHNICAL_REPORT.md) |
| 7 | Integrated CV product: classify, detect, segment, boxes, overlays, confidences, user images, save results; YOLO + ResNet; 2D/3D convolution visualisation | ✅ | `idi_gui`, `inspection_core`; deployed ResNet-18 classifier + YOLO11n + U-Net family; `conv2d_feature_maps.png`, `conv3d_volume.png` |
| 8 | Benchmark classification, segmentation, instance-level analysis, detection with justified candidates and real results | ✅ | Classification: CNN / ResNet-18 / GoogLeNet. Detection: YOLO11n / YOLOv8n / Faster R-CNN (R-CNN family). Segmentation: U-Net / ResNet18-U-Net. Instance level: connected-component regions + per-instance boxes. One shared metric implementation |
| 9A | Transformer report encoder with tokenisation, attention, embeddings, training, evaluation, visualisation | 🟡 | `training/transformer/train_report_encoder.py`, attention and embedding figures. Limitation: semi-synthetic report corpus (geometry from real annotations, phrasing hand-written); a bag-of-words baseline is reported alongside |
| 9B | GAN/VAE synthesiser with generation, latent visualisation, quality analysis | 🟡 | Conditional VAE `training/generative/train_vae.py`: samples, reconstructions, latent PCA, interpolation, judge-CNN agreement, memorisation check, downstream experiment. Conceptual model, not industrially validated |
| 9C | Step / sigmoid / tanh activation behaviour | ✅ | `experiments/fundamentals/activations.{png,csv}`, tests in `test_fundamentals` |
| 10 | Final C++ integration; accuracy, P, R, macro-F1, mAP50, mAP50-95, IoU, Dice, FRR, FPS, latency, memory, robustness, failure analysis, deployment recommendation | ✅ | `idi_evaluate` → `evaluation/cpp/cpp_evaluation.json`; [RESULTS.md](RESULTS.md); recommendation in [TECHNICAL_REPORT.md §8](TECHNICAL_REPORT.md) |

## GUI requirements (§5)

| Section | Status | Notes |
|---|---|---|
| A Dashboard | ✅ | totals, defects, top confidence, model status, processing time, verdict counts, per-class chart, recent table |
| B Image Inspection | ✅ | select, run, original + annotated, boxes, labels, confidences, segmentation overlay, save |
| C Results table | ✅ | ID, category, confidence, box, timestamp, status (+ segmentation regions) |
| D Model Information | ✅ | read from live ONNX sessions + `models/deploy/manifest.json` |
| E Evaluation Dashboard | ✅ | confusion matrix, comparisons, loss curves, mAP, IoU, robustness, latency — from files |
| F History | ✅ | `history.jsonl`, filter, reopen, export CSV/JSON, clear |
| G Settings | ✅ | confidence, NMS, policy, model selection, input/output dirs, CPU/GPU (GPU disabled when the ORT build lacks CUDA) |
| H Export | ✅ | JSON, CSV, **PDF** |
| Dark navy / teal design, responsive | ✅ | see `docs/screenshots/` |

## Deliverables (§7)

| # | Deliverable | Status |
|---|---|---|
| 1 | Working C++ Qt application | ✅ built and tested in WSL2 (offscreen acceptance test + manual launch via WSLg) |
| 2 | CMake build | ✅ |
| 3 | C++ fundamentals module | ✅ |
| 4 | Automated C++ tests | ✅ 8 CTest suites, 100 % passing |
| 5–9 | CNN classifier, YOLO detector, segmentation model, transformer, VAE | ✅ (`models/`) |
| 10 | ONNX inference integration | ✅ |
| 11 | Saved weights | ✅ `.pt` + `.onnx` per model |
| 12–14 | Evaluation scripts, real results, confusion matrices, comparisons, robustness, FPS | ✅ |
| 15–16 | Dataset card, model card | ✅ |
| 17–19 | Technical report, user guide, installation instructions | ✅ |
| 20 | PowerPoint | ✅ generated from measured data: `presentation/Industrial_Defect_Inspection.pptx` |
| 21 | Demo video | 🟡 reproducible recording workflow (`docs/DEMO_SCRIPT.md`, `demo/run_demo.sh`); the video must be recorded on your machine |
| 22 | Clean build & run procedure | ✅ WSL2; 🟡 native Windows MSVC build documented but not verified |

## Acceptance tests (§11)

| Test | Status | How verified |
|---|---|---|
| CMake configures and builds | ✅ | Ninja build, GCC 15, no errors |
| GUI launches | ✅ | `gui_acceptance_test` (offscreen) |
| C++ detector loads the ONNX model | ✅ | `pipeline_integration_tests` |
| Input image produces a real prediction | ✅ | integration + GUI tests |
| Boxes correctly scaled | ✅ | letterbox round-trip unit test; 2× upscaling consistency test; C++ mAP equals Python ONNX mAP |
| Classes mapped correctly | ✅ | 30 fixed held-out images; C++ accuracy equals PyTorch test accuracy |
| Segmentation aligned with input | ✅ | mask size test (incl. odd sizes); C++ IoU equals Python IoU |
| Save Result produces a valid file | ✅ | GUI test re-reads the PNG |
| Reports contain actual results | ✅ | GUI test parses the JSON and checks detections; PDF header checked |
| C++ unit tests pass | ✅ | `ctest` 8/8 |
| Metrics reproducible | ✅ | fixed seeds, `run_all_experiments.sh`, cross-language agreement |
| Invalid inputs handled gracefully | ✅ | missing / corrupt / empty / tiny / grayscale inputs tested |
| No required file missing | ✅ | `models/deploy/*` + config; datasets must be downloaded separately (licence) |
| Documentation matches software | ✅ | screenshots and result tables are generated by the software itself |
