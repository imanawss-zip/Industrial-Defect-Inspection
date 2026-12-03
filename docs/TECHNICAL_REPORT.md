# Technical Report — Industrial Surface Defect Inspection Platform

*Project 02 · Manufacturing Quality Control · submission 20 November 2026*

All quantitative statements in this report are taken from files produced by the code
(`evaluation/summary.json` → [RESULTS.md](RESULTS.md)). Values marked *(target)* are proposals, not results.

---

## 1. Industry use case

**Scenario.** A hot-rolled steel strip line photographs the strip surface. Today operators review images manually.
The platform pre-screens each image, localises and types surface defects, segments defect regions, proposes a
PASS / REVIEW / FAIL disposition and logs a traceable report.

**Stakeholders and needs.**

| Stakeholder | Need |
|---|---|
| QC operator | fast, explainable decision support; clear visual evidence; easy override |
| Process engineer | defect-type statistics to trace root causes (e.g. rolled-in scale → descaling) |
| Plant management | lower escape rate (missed defects) without excessive false rejects |
| IT / maintenance | offline CPU deployment, reproducible configuration, logs |

**Functional requirements.** F1 load an image or folder; F2 classify the dominant defect type; F3 detect and
localise defect instances with confidence; F4 segment defect pixels; F5 configurable decision policy; F6 annotated
image, JSON / CSV / PDF report, persistent history; F7 show model information and measured evaluation results;
F8 handle invalid inputs without crashing.

**Non-functional requirements.** N1 native C++ application, Python not required at inspection time; N2 CPU-only
operation; N3 ≤ 100 ms model time per 200 × 200 image *(target)*; N4 deterministic, version-controlled configuration;
N5 automated tests; N6 every displayed metric traceable to a measurement.

**Acceptance criteria (proposed targets).** Classification accuracy ≥ 0.90; detection mAP@50 ≥ 0.70; segmentation
IoU ≥ 0.40; false-reject rate ≤ 10 % at an operating point chosen on validation data; all C++ tests pass.

**Quality-control workflow.** Image → inspection pipeline → verdict → operator confirms REVIEW/FAIL → report stored.
The software never makes an unreviewed final rejection in this prototype.

**Risks.** (R1) licensing of public datasets; (R2) domain shift between NEU crops and Severstal strip images and
plant cameras; (R3) near-duplicate Severstal frames inflating scores; (R4) false rejects reduce throughput, misses
let defects escape; (R5) hardware limits (6 GB GPU) bound model size; (R6) a prototype policy being mistaken for a
certified safety function — mitigated by explicit labelling in the UI and reports.

## 2. Data

See [DATASET_CARD.md](DATASET_CARD.md). NEU-DET (1,800 images, 6 classes, boxes) is used for classification and
detection with a stratified train/val/test = 1,224/216/360 split; the mirror's `validation` folder is the untouched
test set. A Severstal subset (4,000 images, binary any-defect masks, 512 × 256) is used for segmentation and for the
image-level reject decision (2,800/600/600; the test split contains 150 defect-free images). Exact duplicates across
splits: 0. The previous project version selected YOLO checkpoints on the NEU test images; this leakage was removed.

## 3. Architecture

```
            OFFLINE (Python, CUDA)                                   ONLINE (C++17, CPU)
 prepare_datasets.py ─► splits ─► train_* ─► ONNX + parity ─┐   configs/app_config.yaml
 select_and_deploy.py (validation only) ───────────────────┴─► models/deploy/*.onnx + manifest.json
                                                                        │
                       inspection_core (OpenCV + ONNX Runtime) ◄────────┘
     OnnxModel → YoloDetector (letterbox, decode, class-wise NMS) → DefectClassifier (softmax)
              → DefectSegmenter (sigmoid, resize, connected components) → InspectionPipeline (policy, render)
              → reports (JSON/CSV/PDF), history (JSON Lines), metrics (mAP, IoU, Dice)
     Apps: idi_gui (Qt 6 Widgets)  ·  idi_inspect (CLI)  ·  idi_evaluate  ·  fundamentals_demo
```

Design choices: a single shared library is used by the GUI, the CLI, the evaluator and the tests, so the numbers in the
evaluation are produced by exactly the code that runs in the GUI. All exported ONNX graphs have fixed, documented
interfaces (classifier `[1,1,200,200]→[1,6]`, detector `[1,3,320,320]→[1,10,2100]`, segmenter `[1,1,256,512]→[1,1,256,512]`);
normalisation is baked into the graph. Inference runs in a worker thread (`QtConcurrent`) so the UI stays responsive.

## 4. Neural-network fundamentals in C++ (Requirements 3–6)

**Sandbox (manual implementations).** Tensors with shape checking, reshape, permute, N-d broadcasting, inner
product, matrix and batched matrix multiplication, SVD by one-sided Jacobi rotations (any m × n), power iteration,
2D convolution (stride, padding) and 3D convolution. Verified by tests: SVD reconstruction error < 1e-9 with
orthonormal factors on tall/wide/square matrices; the Eckart–Young rank-1 error equals σ₂; C++ `conv2d` equals
OpenCV `filter2D` with max |difference| = 0 on a real NEU image.

**Neurons and MLP.** McCulloch–Pitts unit `y = step(w·x − θ)`; sigmoid neuron; a general MLP
(`src/fundamentals/network.*`) with softmax–cross-entropy output. Backpropagation:
δᴸ = p − onehot(t); δˡ = (Wˡ⁺¹)ᵀ δˡ⁺¹ ⊙ f′(zˡ); ∂L/∂Wˡ = δˡ (aˡ⁻¹)ᵀ + λWˡ. The analytic gradient matches the
central-difference estimate (relative error < 1e-6 for sigmoid, tanh and ReLU — unit test).

**Optimisers.** Batch GD (one step per epoch on the full gradient), SGD (mini-batch), Momentum
`v ← μv − η∇L(w); w ← w + v`, Nesterov `v ← μv − η∇L(w + μv); w ← w + v`. Also implemented: Xavier/He/small-normal
initialisation, feature standardisation (fitted on train only), L2 weight decay, and input augmentation (Gaussian
noise, horizontal flip). Experiments train a 576-64-6 MLP on 24 × 24 NEU images entirely in C++ and log
loss/accuracy/weight-norm/gradient-norm per epoch (`experiments/fundamentals/mlp_runs.csv`).

**Learning rules.**
- *Hebbian* Δw = η y x — the weight norm grows without bound (0.13 → 1.03 × 10⁵ over 15 epochs in our run).
- *Oja (modified Hebbian)* Δw = η y (x − y w) — converges to the unit-norm first principal component
  (final angle 1.86°, test asserts < 3°).
- *Competitive (winner-take-all)* Δw_win = η (x − w_win), farthest-point initialisation to avoid dead units —
  prototypes converge to the cluster centres.
- *Error-correction (perceptron/delta)* Δw = η (t − y) x — converges to zero errors on linearly separable data
  (12 epochs on our 200-point problem; AND/OR in tests).
- *Boltzmann learning* — restricted Boltzmann machine with energy E(v,h) = −aᵀv − bᵀh − hᵀWv trained by
  contrastive divergence (CD-1) on 4 × 4 bar patterns; reconstruction error falls and the free energy of training
  patterns becomes lower than that of random patterns (test).

## 5. Deep-learning models

| Task | Candidates (all trained on the same split) | Deployed (chosen on val) |
|---|---|---|
| Classification | 4-block CNN (scratch), ResNet-18 and GoogLeNet (ImageNet-pretrained, fine-tuned) | GoogLeNet |
| Detection | YOLO11n, YOLOv8n (COCO-pretrained, 320 px, 100 epochs), Faster R-CNN ResNet-50-FPN (COCO-pretrained, 20 epochs) | YOLOv8n (best val mAP@50-95 among exportable YOLO models) |
| Segmentation | U-Net (scratch, 0.49 M params), U-Net with ResNet-18 encoder (14.3 M params) | ResNet18-U-Net |
| Report encoder | 2-layer pre-norm Transformer (d = 64, 4 heads, [CLS] pooling) + bag-of-words baseline | experiment |
| Generative | Conditional VAE (latent 32, 64 × 64) | experiment |

The image-level reject decision is derived from the segmenter. On validation data, total predicted area (p ≥ 0.5)
separated defective from defect-free images less well (val AUROC 0.897); the area of *confident* pixels (p ≥ 0.95) was better
(val AUROC 0.941), so the decision pixel threshold and the area threshold are both selected on validation data
(`evaluation/segmentation_threshold_sweep.json`).

## 6. Evaluation method

- Classification: accuracy, macro precision/recall/F1, confusion matrix (C++ `idi_evaluate` on the 360 test images).
- Detection: COCO-style 101-point AP with greedy matching, mAP@50 and mAP@50-95, plus P/R at confidence 0.25.
  The same algorithm is implemented in Python (`det_metrics.py`) and C++ (`metrics.cpp`) and unit-tested against
  hand-computed cases. Ultralytics' own numbers are reported alongside.
- Segmentation: dataset-level pixel IoU and Dice; image-level false-reject rate (defect-free images rejected) and
  miss rate (defective images accepted).
- Performance: per-model and end-to-end latency (mean, p95, FPS over 200 runs after 10 warm-ups), peak resident
  memory, ONNX Runtime CPU, 4 threads.
- Robustness: Gaussian noise σ = 10/25, Gaussian blur 5×5/9×9, brightness ±40, contrast ×0.6, JPEG quality 15, 180°
  rotation (labels transformed accordingly).
- Cross-check: the C++ pipeline reproduces the Python test metrics of the same ONNX models to four decimals
  (classification accuracy, detection mAP@50, segmentation IoU), validating pre-processing, decoding and metrics.

## 7. Results

Complete tables: [RESULTS.md](RESULTS.md) (generated). Figures: `evaluation/figures/`.

**7.1 Deployed C++ pipeline (held-out test sets, `idi_evaluate`, ONNX Runtime CPU, 4 threads).**

| Metric | Result | Proposed target | Met? |
|---|---|---|---|
| Classification accuracy / macro-F1 (GoogLeNet, NEU test, 360) | 0.9889 / 0.9889 | ≥ 0.90 | yes |
| Classification macro precision / recall | 0.9896 / 0.9889 | — | — |
| Detection mAP@50 / mAP@50-95 (YOLOv8n, NEU test) | 0.7094 / 0.3455 | mAP@50 ≥ 0.70 | yes (narrowly) |
| Detection P / R at confidence 0.25 | 0.6825 / 0.6721 | — | — |
| Segmentation pixel IoU / Dice (ResNet18-U-Net, Severstal test, 600) | 0.5037 / 0.6699 | IoU ≥ 0.40 | yes |
| False-reject rate (150 defect-free images, segmentation rule) | 0.140 | ≤ 0.10 | **no** (val: 0.10) |
| Miss rate (450 defective images, segmentation rule) | 0.198 | — | — |
| End-to-end latency, 3 models, 200 × 200 image | 86.4 ms (11.6 FPS) | ≤ 100 ms | yes |
| Per model: detector / classifier / segmenter | 10.9 / 7.3 / 63.8 ms | — | — |
| Peak resident memory (evaluation process) | 643 MB | — | — |

The C++ numbers equal the Python test numbers of the same ONNX graphs (0.9889, 0.7094, 0.5037).

**7.2 Benchmarks.** Classification: GoogLeNet 0.989, ResNet-18 0.981, scratch CNN 0.747 test accuracy — ImageNet
pre-training is the decisive factor. Detection (shared metric): Faster R-CNN R50-FPN 0.759 / 0.383, YOLO11n
0.734 / 0.367, YOLOv8n 0.709 / 0.346 (mAP@50 / mAP@50-95). Faster R-CNN has the best recall (0.82) but much lower
precision at 0.25 and ~3× the latency on a GPU; it is not exported to the C++ product. **Selection was done on
validation mAP@50-95, which preferred YOLOv8n; on test YOLO11n is slightly better. We keep the validation-based choice
because switching on test results would leak the test set into model selection.** Per-class AP shows crazing and
rolled-in scale are hardest to localise (diffuse texture, ambiguous box extents). Segmentation: the pretrained
ResNet-18 encoder improves test IoU from 0.464 to 0.504 at 29× the parameters. Instance-level analysis is provided by
connected components of the mask (region boxes and areas in the Results page and reports).

**7.3 Image-level decision and domain shift.** Using the area of confident pixels (p ≥ 0.95) instead of p ≥ 0.5
raised the validation AUROC from 0.897 to 0.941 (ResNet18-U-Net). The val-chosen threshold (val FRR = 10 %) gives
FRR 14.0 % / miss 19.8 % on test. On the 150 defect-free Severstal test images the *combined* policy passes only 19
images (99 FAIL, 32 REVIEW) because the NEU-trained detector draws boxes on 128 of them; the *segmentation-only*
policy passes 129 (FRR 14 %). NEU contains no defect-free images, so the detector's confidence is not a calibrated
pass/fail signal outside NEU-like imagery. The decision source is therefore configurable
(`policy.decision_source`).

**7.4 Robustness (C++).** Classification is robust to mild noise (σ = 10: unchanged) and 180° rotation (0.981) but
degrades under blur (0.50), JPEG q15 (0.50) and contrast reduction (0.61). Detection is the most fragile: mAP@50 falls
to 0.37 at σ = 10 noise and 0.10 at σ = 25. Segmentation tolerates noise and brightness (IoU ≥ 0.43) but collapses under
strong blur (0.02). Training-time noise/blur augmentation and camera focus monitoring are needed before deployment.

**7.5 Failure analysis.** Only 4 of 360 test images are misclassified: rolled-in scale → pitted surface (3) and
inclusion → pitted surface (1), visually similar dark granular textures. The worst segmentation cases are thin or
faint defects the model misses entirely (per-image IoU 0). Detection errors concentrate on crazing and rolled-in
scale, where annotation boxes are themselves ambiguous.

**7.6 Optimisation and generalisation.** PyTorch SimpleCNN ablations (25 epochs): Momentum gave the best test accuracy
(0.867, gap 0.03) ahead of Nesterov 0.786, SGD 0.756, Adam 0.697 and Batch GD 0.533 (25 updates only). Removing
BatchNorm dropped test accuracy to 0.489; small-normal initialisation without BatchNorm did not learn at all (0.167 =
chance), He initialisation trained best without BatchNorm (0.661). Our augmentation recipe (90° rotations + contrast
jitter + noise) *hurt* this small model (0.742 with vs 0.953 without) — a genuine negative result showing that
orientation-changing augmentation conflicts with orientation-dependent defect texture. Training on 15 % of the data
produced a 0.17 train–test gap. The C++ MLP on raw 24 × 24 pixels reached ~0.49–0.54 test accuracy; standardisation
was essential (0.389 without), Batch GD was slowest per epoch of progress, and on 10 % of the data the MLP over-fitted
(train 0.98 vs val 0.47) while L2 + augmentation reduced the gap but not the test error — showing the capacity limit
of a pixel MLP, which motivates convolutional models.

**7.7 Advanced models.** The Transformer report encoder reached 0.900 test accuracy on held-out phrasing (OOV rate
2.4 %), *below* a bag-of-words logistic regression (0.994): on short templated reports word identity is sufficient and
the attention model over-fits phrasing. The conditional VAE reconstructs validation images at 25.1 dB PSNR and does not
memorise (generated→train nearest-neighbour distance 4.86 vs real val→train 4.79), but only 18 % of samples are
recognised as their conditioning class (judge accuracy on real 64 px images: 61 %), and adding 600 synthetic images to
training reduced SimpleCNN test accuracy from 0.764 to 0.639. The VAE is therefore a conceptual demonstration and is not
used for data augmentation.

## 8. Deployment recommendation

**Evidence-based recommendation: deploy as an operator-assist (decision-support) system, not as an autonomous
rejection system.**

1. *Defect-type classification* (0.989 test accuracy, 7 ms) is ready for pilot use on NEU-like imagery to support
   root-cause statistics, with periodic re-validation.
2. *Localisation* (mAP@50 0.71) is adequate for highlighting regions to an operator but not for measurements;
   collect plant data and re-train with noise/blur augmentation before relying on box geometry.
3. *Automatic pass/fail* is **not yet acceptable**: on Severstal the best rule rejects 14 % of good images and misses
   20 % of defective ones, and detector-based rules false-alarm heavily on defect-free surfaces from another source.
   Use `decision_source: segmentation` for strip imagery similar to Severstal, keep REVIEW for every non-PASS, and
   recalibrate thresholds on the plant's own validation set (the software supports this without code changes).
4. *Throughput*: 86 ms end-to-end on a laptop CPU (11.6 FPS) meets the ≤ 100 ms target without a GPU; the segmenter
   dominates (64 ms) and is the first candidate for optimisation (INT8, smaller encoder, GPU provider).
5. *Before production*: a site acceptance test with defect-free and defective parts from the real line, group-aware
   (coil-level) data splits, monitoring of image sharpness and brightness, and a formal safety/quality review — this
   prototype is not certified.

## 9. Limitations and future work

- Two public datasets with different imaging conditions; NEU has no defect-free images, so false-reject rates can
  only be measured on Severstal, and the detector/classifier are unvalidated on plant imagery.
- Severstal near-duplicate frames (no coil IDs) may make segmentation scores slightly optimistic.
- Licences of the Kaggle mirrors could not be verified; data are used for non-commercial academic work only.
- The transformer corpus is semi-synthetic and the VAE is a 64 × 64 conceptual model.
- The ONNX Runtime build used is CPU-only; the GPU option is implemented but could not be exercised.
- Native Windows/MSVC build documented but not verified; verified platform is Ubuntu 26.04 under WSL2.
- Future work: plant data collection with defect-free samples, group-aware splits, noise/blur augmentation for the
  detector (largest robustness gap), INT8 quantisation, CUDA/TensorRT execution provider, operator feedback loop.
