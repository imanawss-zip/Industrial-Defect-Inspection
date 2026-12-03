# Industrial Surface Defect Inspection Platform

**Project 02 — Manufacturing Quality Control.** A native **C++17 / Qt 6** inspection application that classifies,
detects and segments steel-surface defects with **ONNX Runtime** and **OpenCV**, applies a configurable
PASS / REVIEW / FAIL policy, and produces annotated images and JSON / CSV / PDF reports. Models are trained in
**PyTorch** (CUDA, RTX 4050) and exported to ONNX; normal inspection never runs Python.

![Inspection page](docs/screenshots/02_inspection.png)

## Quick start (WSL2 / Ubuntu)

```bash
cd "/mnt/c/Users/Anas/OneDrive/Desktop/Industrial-Defect-Inspection"
cmake -S . -B ~/idi-build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build ~/idi-build -j
ctest --test-dir ~/idi-build --output-on-failure          # 8 test suites
bash demo/run_demo.sh                                     # launches the GUI with a sample image
```
Full instructions: [docs/INSTALL.md](docs/INSTALL.md). How to use the app: [docs/USER_GUIDE.md](docs/USER_GUIDE.md).

## What is in the box

| Area | Implementation |
|---|---|
| GUI | `src/gui/` — Dashboard, Image Inspection, Results, Model Information, Evaluation, History, Settings; PDF/JSON/CSV export |
| Inference core | `include/idi/`, `src/inference/` — ONNX Runtime sessions, YOLO decoding + letterbox + class-wise NMS, classifier, U-Net segmenter + connected components, pipeline, policy, rendering |
| Reporting / utilities | `src/reporting/`, `src/utilities/` — JSON/CSV reports, history (JSON Lines), YAML config, COCO-style mAP, IoU/Dice, memory usage |
| Apps | `idi_gui`, `idi_inspect` (batch CLI), `idi_evaluate` (C++ evaluation incl. robustness, FPS, memory), `fundamentals_demo` |
| C++ fundamentals | `src/fundamentals/` — tensors, broadcasting, matmul, permute, SVD (one-sided Jacobi), 2D/3D convolution, McCulloch-Pitts, sigmoid neuron, MLP with backprop, BatchGD/SGD/Momentum/Nesterov, init, normalisation, L2, augmentation, Hebbian/Oja/competitive/perceptron/RBM |
| Tests | `tests/` — 8 CTest suites: env, fundamentals, advanced, fundamentals_ext, metrics, reporting, real-model pipeline integration, offscreen GUI acceptance |
| Training | `training/` — dataset preparation & splits, classification (CNN / ResNet-18 / GoogLeNet), detection (YOLO11n / YOLOv8n / Faster R-CNN), segmentation (U-Net / ResNet18-U-Net), transformer report encoder, conditional VAE, `run_all_experiments.sh` |
| Evaluation | `evaluation/select_and_deploy.py` (val-based selection), `evaluation/build_summary.py` (summary + figures), `evaluation/cpp/` |
| Documents | [Dataset card](docs/DATASET_CARD.md) · [Model card](docs/MODEL_CARD.md) · [Technical report](docs/TECHNICAL_REPORT.md) · [Requirements checklist](docs/REQUIREMENTS_CHECKLIST.md) · [Demo script](docs/DEMO_SCRIPT.md) · [Presentation](presentation/Industrial_Defect_Inspection.pptx) |

## Repository layout

```text
CMakeLists.txt  configs/  include/idi/  src/{inference,gui,reporting,utilities,fundamentals,apps}
tests/  training/{classification,detection,segmentation,transformer,generative,legacy}
models/{deploy,classification,detection,segmentation,transformer,vae}  datasets/{splits,...}
evaluation/{cpp,figures}  experiments/{ablations,fundamentals}  docs/  presentation/  demo/
```

## Honesty notes

- Every number in the GUI, reports, documents and slides is read from files produced by the scripts above.
- Deployed models are selected on **validation** data; **test** sets are evaluated once.
- The PASS/FAIL rule is a prototype and **not an industrial safety certification**.
- Datasets are used for academic, non-commercial purposes and are not redistributed (see the dataset card).
- The Windows-native MSVC build is described but was not verified; the verified build is WSL2/Ubuntu.
