# Dataset Card

Two real industrial steel-surface datasets are used. No synthetic image ever enters a validation or test split.
All splits are produced by `training/prepare_datasets.py` (seed 42) and stored in `datasets/splits/`.

## 1. NEU Surface Defect Database (NEU-DET)

| Field | Value |
|---|---|
| Original creator | Kechen Song, Yunhui Yan — Northeastern University (China) |
| Official page | https://faculty.neu.edu.cn/songkechen/zh_CN/zhym/263269/list/index.htm (English profile: https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm) |
| Other host | IEEE DataPort, DOI 10.21227/j84r-f770 — https://ieee-dataport.org/documents/neu-det (subscriber access) |
| Copy used in this project | Kaggle mirror https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database (folder layout `train/` + `validation/`, Pascal VOC XML) |
| License / usage | The official page offers the data for research and asks users to cite the authors' papers; **no formal open licence is stated**. The Kaggle mirror's licence could not be read from this environment (JavaScript page) and is **not verified**. Treat as *academic, non-commercial use with citation*; do not redistribute the images. |
| Images | 1,800 grayscale JPEG, 300 per class |
| Resolution | 200 × 200 px |
| Classes | crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches |
| Annotation | Image-level class (folder) + bounding boxes (Pascal VOC XML, 1–9 boxes per image) |

**Split (image level, stratified by class):**

| Split | Images | Source | Used for |
|---|---|---|---|
| train | 1,224 | 85 % of mirror `train/` | optimisation |
| val | 216 | 15 % of mirror `train/` | checkpoint / model selection only |
| test | 360 | mirror `validation/` (60 per class) | reported **once**; never used for selection |

Detection uses the same split converted to YOLO format in `datasets/NEU-YOLO-split/` (boxes clipped to the image).
The older project folder `datasets/NEU-YOLO/` used the test images as the YOLO validation set (selection leakage) and is kept only for history.

## 2. Severstal: Steel Defect Detection

| Field | Value |
|---|---|
| Original creator | PAO Severstal, released through the Kaggle competition (2019) |
| Official page | https://www.kaggle.com/competitions/severstal-steel-defect-detection/data |
| Copy used in this project | A resized community mirror (512 × 256 px). The URL supplied with the brief, https://www.kaggle.com/datasets/icebergj/severstal-steel-defection-dataset, **returned HTTP 404 when checked on 2026-11-20**; the provenance of the local copy should be re-confirmed. An equivalent public 512 × 256 copy is Voxel51's https://huggingface.co/datasets/Voxel51/severstal_steel_defects |
| License / usage | Governed by the Kaggle competition rules (competition data; redistribution outside Kaggle is restricted). Use is limited to **non-commercial academic work**; images are not redistributed with this repository. |
| Images available locally | 12,568 grayscale-looking RGB JPEG (6,666 with defects, 5,902 defect-free) |
| Resolution | 512 × 256 px (the original competition images are 1600 × 256; this copy is resized) |
| Classes | 4 unnamed defect classes (instances in the full set: 1→897, 2→247, 3→5,150, 4→801) |
| Annotation | Run-length-encoded pixel masks (`train.csv`, column-major, 1-based) in 512 × 256 coordinates — verified: max RLE pixel = 131,072 = 512 × 256, and overlays align with visible defects |

**Subset and split (image level, stratified by defect presence):** 3,000 defect + 1,000 defect-free images, 70/15/15 →
2,800 train / 600 val / 600 test (450 defective + 150 defect-free in test). Masks are merged into one binary
"any defect" mask. The test images and PNG masks are exported to `datasets/Severstal-seg-test/` for the C++ evaluator.

## Preprocessing

- Classification: grayscale, 200 × 200, scaled to [0, 1]; ImageNet normalisation is inside the exported ONNX graph for pretrained backbones.
- Detection: letterbox to 320 × 320 (grey 114 padding), RGB, [0, 1].
- Segmentation: grayscale, 512 × 256, [0, 1].
- Augmentation (train only): flips, 90° rotations, brightness/contrast jitter, Gaussian noise (classification); flips + brightness (segmentation); Ultralytics defaults (detection).

## Duplicate detection and leakage prevention

| Check | NEU-DET | Severstal subset |
|---|---|---|
| Exact duplicates across splits (MD5) | 0 | 0 |
| Exact duplicates within a split | 1 | 0 |
| Near-duplicate pairs across splits (256-bit dHash, Hamming ≤ 10) | 13 | 195 |

- Exact cross-split duplicates would be removed from val/test automatically (none found).
- NEU near-duplicate hits pair **different classes** (e.g. scratches vs pitted_surface): they are hash collisions between low-contrast textures, not copies.
- Severstal near-duplicates are expected: consecutive frames of the same steel strip look alike. Strip/coil IDs are not provided, so a group-aware split is impossible; **this is a residual leakage risk** and segmentation scores may be slightly optimistic.
- Model selection uses only validation data; test sets are evaluated once per final model. Synthetic VAE images are only ever added to a training set (separate experiment).

Statistics are in `datasets/splits/dataset_stats.json`.
