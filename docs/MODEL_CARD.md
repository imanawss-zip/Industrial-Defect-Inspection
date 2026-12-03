# Model Card — Deployed Inspection Models (v2, 2026-11-20)

Source of truth: `models/deploy/manifest.json` (written by `evaluation/select_and_deploy.py`) and
`evaluation/cpp/cpp_evaluation.json` (written by `idi_evaluate`). All three models were **selected on validation
metrics**; test metrics were computed once afterwards.

| | Classifier | Detector | Segmenter |
|---|---|---|---|
| File | `models/deploy/classifier.onnx` | `models/deploy/detector.onnx` | `models/deploy/segmenter.onnx` |
| Architecture | GoogLeNet (Inception v1), ImageNet-pretrained, fine-tuned | YOLOv8n (Ultralytics 8.4.211), COCO-pretrained, fine-tuned | U-Net decoder on ResNet-18 encoder (ImageNet-pretrained) |
| Parameters (ONNX initialisers) | 5.60 M | 3.14 M | 14.32 M |
| Training data | NEU-DET train (1,224) / val (216) | NEU-DET boxes, same split | Severstal subset 2,800 / 600, binary mask |
| Input | `image` [1,1,200,200] grey, [0,1] | `images` [1,3,320,320] RGB letterbox, [0,1] | `image` [1,1,256,512] grey, [0,1] |
| Output | `logits` [1,6] | `output0` [1,10,2100] (cx, cy, w, h, 6 class scores) | `logits` [1,1,256,512] |
| Post-processing (C++) | softmax | confidence 0.25, class-wise NMS IoU 0.45, letterbox inverse | sigmoid; mask p ≥ 0.5; connected components ≥ 30 px; decision area p ≥ 0.95 |
| Test result (C++) | accuracy 0.9889, macro-F1 0.9889 | mAP@50 0.7094, mAP@50-95 0.3455 | IoU 0.5037, Dice 0.6699; FRR 0.140, miss 0.198 |
| CPU latency (4 threads) | 7.3 ms | 10.9 ms | 63.8 ms |
| Selection basis | best val macro-F1 of CNN / ResNet-18 / GoogLeNet | best val mAP@50-95 of YOLO11n / YOLOv8n | best val IoU of U-Net / ResNet18-U-Net |

Training details: AdamW (classifier, segmenter, cosine / one-cycle schedules), Ultralytics defaults with 100 epochs
and patience 30 (detector), seed 42, RTX 4050 6 GB. Reproduce with `training/run_all_experiments.sh`.
ONNX parity with PyTorch was checked after export (max |Δ| ≈ 1e-6 for the classifier and segmenter); the C++
evaluator reproduces the Python test metrics exactly.

## Intended use

Decision support for visual inspection of hot-rolled steel strip surfaces similar to NEU-DET (classifier, detector)
and Severstal (segmenter). Outputs must be confirmed by a qualified operator.

## Out-of-scope / known failure modes

- **Not a certified safety or quality function.** The PASS/REVIEW/FAIL rule is a configurable prototype.
- The detector and classifier never saw a defect-free surface: on 150 defect-free Severstal images the detector drew
  boxes on 128, and the classifier always outputs one of the six defect types (there is no "OK" class).
- Strong blur, heavy noise and strong JPEG compression degrade all models (see robustness table in RESULTS.md).
- Confusions: rolled-in scale / inclusion → pitted surface.
- Segmenter misses thin, faint defects (per-image IoU 0 on the worst test images).
- Domain shift to other mills, cameras or lighting is untested.

## Ethical and data considerations

Public research datasets used under academic, non-commercial terms (see DATASET_CARD.md). No personal data.
False rejects cost material and throughput; misses let defects reach customers — thresholds must be set with the
plant's quality engineers using the plant's own validation data.
