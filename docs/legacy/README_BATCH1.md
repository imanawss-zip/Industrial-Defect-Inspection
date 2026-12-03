# Industrial Surface Defect Inspection — Batch 1

This is a partial implementation, not the complete assignment. Core C++17 mathematical/neural-network fundamentals and a GPU-trainable six-class CNN baseline are included.

## Dataset

Keep your NEU-DET data in `datasets/NEU-DET/` with `train/images/<class>` and `validation/images/<class>`. No dataset is bundled. The Kaggle reupload has unknown licensing; do not claim unrestricted reuse.

## C++ build (Visual Studio / CMake)

From the repository root:

```powershell
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

If Smart App Control blocks local executables, do not disable security policies. Run tests only in an authorized environment. The bundled CMakeLists is standalone; **merge its target definitions** with your existing CMakeLists instead of overwriting your working project.

## Python GPU training

Python 3.12, torch, numpy, pillow, onnx and (for legacy exporter) onnxscript may be required. This script deliberately avoids torchvision because your installed torchvision currently has an import-order issue.

```powershell
.\venv312\Scripts\python.exe -m pip install onnx onnxscript
.\venv312\Scripts\python.exe training\train_classifier.py --epochs 15 --batch-size 32
```

A quick test: `--smoke-test --batch-size 8 --output models/smoke`.

Expected output files: `models/classifier/best.pt`, `classifier.onnx`, `classes.json`, `history.csv`, `validation_metrics.json`. The script evaluates on the supplied validation split and selects the best epoch using validation macro-F1. Do not present that split as an untouched test set. A separate leakage-safe test partition and held-out evaluation are still required.

## Limitations

- C++ tensor broadcasting is limited to same-shape, scalar, and 2D+row-vector cases. SVD and 2D/3D convolution visualizations are not yet implemented.
- C++ MLP currently supports per-sample SGD and sigmoid/MSE; optimizer comparisons are demonstrations on a quadratic, not yet a full MLP optimizer benchmark.
- This classifier does **not** detect boxes or produce segmentation masks. Detection, segmentation, ResNet comparisons, transformer, VAE, C++ ONNX inference, and documentation remain pending.
- C++ code and Python scripts must be executed and tested on your machine before claiming they work there.
