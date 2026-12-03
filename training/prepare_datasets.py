"""Reproducible, leakage-safe dataset preparation for the inspection platform.

Outputs (all paths relative to the repository root):
  datasets/splits/neu_split.json             NEU-DET train/val/test lists (classification + detection)
  datasets/splits/severstal_split.json       Severstal subset train/val/test lists (segmentation)
  datasets/splits/dataset_stats.json         counts, resolutions, duplicate report
  datasets/NEU-YOLO-split/                   YOLO layout with images/{train,val,test} + data.yaml
  datasets/Severstal-seg-test/               held-out test images + binary masks (for C++ evaluation)

Split policy
  * NEU-DET "validation" folder (360 images) is the HELD-OUT TEST set. It is never used for
    model selection or early stopping.
  * NEU-DET "train" folder (1440 images) is split 85/15 (stratified by class, seed 42) into
    train / val. Val is used for checkpoint selection only.
  * Severstal: a seeded subset of 3000 defect + 1000 defect-free images, split 70/15/15
    at the image level, stratified by has_defect.
  * Exact duplicates (MD5) and near-duplicates (256-bit dHash, Hamming <= 10) are
    reported across splits; exact cross-split duplicates are removed from val/test.

Usage:  python training/prepare_datasets.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NEU = ROOT / "datasets" / "NEU-DET"
SEV = ROOT / "datasets" / "Severstal"
SPLITS = ROOT / "datasets" / "splits"
YOLO_OUT = ROOT / "datasets" / "NEU-YOLO-split"
SEG_TEST = ROOT / "datasets" / "Severstal-seg-test"
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
SEED = 42


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


NEAR_DUP_BITS = 10  # Hamming threshold on a 256-bit difference hash (~4%)


def dhash(p: Path) -> np.ndarray:
    """256-bit difference hash (16x16 horizontal gradients sign)."""
    with Image.open(p) as im:
        a = np.asarray(im.convert("L").resize((17, 16), Image.Resampling.BILINEAR), dtype=np.float32)
    return (a[:, 1:] > a[:, :-1]).flatten()


def duplicate_report(groups: dict[str, list[Path]]) -> dict:
    """Exact (md5) and near (ahash) duplicates across named groups."""
    md5_owner: dict[str, tuple[str, Path]] = {}
    exact_cross, exact_within = [], 0
    hashes: list[tuple[str, Path, int]] = []
    for name, files in groups.items():
        for f in files:
            h = md5(f)
            if h in md5_owner:
                other_split, other = md5_owner[h]
                if other_split != name:
                    exact_cross.append([rel(other), rel(f)])
                else:
                    exact_within += 1
            else:
                md5_owner[h] = (name, f)
            hashes.append((name, f, dhash(f)))
    near_cross = 0
    near_examples = []
    by_split = defaultdict(list)
    for name, f, h in hashes:
        by_split[name].append((f, h))
    names = list(groups)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if not by_split[names[i]] or not by_split[names[j]]:
                continue
            a = np.stack([h for _, h in by_split[names[i]]]).astype(np.uint8)
            for f, h in by_split[names[j]]:
                dist = (a != h.astype(np.uint8)).sum(axis=1)
                k = int(dist.argmin())
                if dist[k] <= NEAR_DUP_BITS:
                    near_cross += 1
                    if len(near_examples) < 10:
                        near_examples.append([rel(by_split[names[i]][k][0]), rel(f), int(dist[k])])
    return {"exact_duplicates_across_splits": exact_cross, "exact_duplicates_within_split": exact_within,
            "near_duplicate_method": "256-bit dHash, Hamming <= %d" % NEAR_DUP_BITS, "near_duplicates_across_splits": near_cross, "near_duplicate_examples": near_examples}


def prepare_neu() -> dict:
    rng = random.Random(SEED)
    train, val, test = [], [], []
    for ci, c in enumerate(CLASSES):
        files = sorted((NEU / "train" / "images" / c).glob("*.jpg"))
        rng.shuffle(files)
        n_val = round(len(files) * 0.15)
        val += [(f, ci) for f in files[:n_val]]
        train += [(f, ci) for f in files[n_val:]]
        test += [(f, ci) for f in sorted((NEU / "validation" / "images" / c).glob("*.jpg"))]
    report = duplicate_report({"train": [f for f, _ in train], "val": [f for f, _ in val], "test": [f for f, _ in test]})
    bad = {b for _, b in report["exact_duplicates_across_splits"]}
    val = [(f, c) for f, c in val if rel(f) not in bad]
    test = [(f, c) for f, c in test if rel(f) not in bad]
    with Image.open(train[0][0]) as im:
        res = im.size
    split = {name: [{"image": rel(f), "label": c, "class": CLASSES[c],
                     "annotation": rel(f.parents[2] / "annotations" / (f.stem + ".xml"))} for f, c in items]
             for name, items in (("train", train), ("val", val), ("test", test))}
    split["classes"] = CLASSES
    split["seed"] = SEED
    (SPLITS / "neu_split.json").write_text(json.dumps(split, indent=1))
    build_yolo(split)
    return {"name": "NEU-DET", "resolution": list(res), "counts": {k: len(split[k]) for k in ("train", "val", "test")},
            "per_class_test": dict(Counter(e["class"] for e in split["test"])), "duplicates": report}


def build_yolo(split: dict) -> None:
    import xml.etree.ElementTree as ET
    if YOLO_OUT.exists():
        shutil.rmtree(YOLO_OUT)
    boxes = 0
    for name in ("train", "val", "test"):
        (YOLO_OUT / "images" / name).mkdir(parents=True)
        (YOLO_OUT / "labels" / name).mkdir(parents=True)
        for e in split[name]:
            img = ROOT / e["image"]
            root = ET.parse(ROOT / e["annotation"]).getroot()
            w, h = int(root.findtext("size/width")), int(root.findtext("size/height"))
            lines = []
            for obj in root.findall("object"):
                b = obj.find("bndbox")
                x0, y0, x1, y1 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
                x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
                if x1 <= x0 or y1 <= y0:
                    continue
                cls = CLASSES.index(obj.findtext("name"))
                lines.append(f"{cls} {(x0+x1)/2/w:.6f} {(y0+y1)/2/h:.6f} {(x1-x0)/w:.6f} {(y1-y0)/h:.6f}")
                boxes += 1
            shutil.copyfile(img, YOLO_OUT / "images" / name / img.name)
            (YOLO_OUT / "labels" / name / (img.stem + ".txt")).write_text("\n".join(lines) + "\n")
    names = "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
    (YOLO_OUT / "data.yaml").write_text(
        f"path: '{YOLO_OUT.as_posix()}'\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}")
    print(f"NEU-YOLO-split: {boxes} boxes written")


def rle_decode(enc: str, h: int, w: int) -> np.ndarray:
    m = np.zeros(h * w, dtype=np.uint8)
    if enc:
        n = np.array(enc.split(), dtype=np.int64).reshape(-1, 2)
        for s, l in n:
            m[s - 1:s - 1 + l] = 1
    return m.reshape((h, w), order="F")


def read_severstal() -> dict[str, list[tuple[int, str]]]:
    ann: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with (SEV / "train.csv").open(newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        for row in r:
            if "ImageId_ClassId" in row:
                img, cid = row["ImageId_ClassId"].rsplit("_", 1)
            else:
                img, cid = row["ImageId"], row["ClassId"]
            enc = (row["EncodedPixels"] or "").strip()
            ann.setdefault(img, [])
            if enc:
                ann[img].append((int(cid), enc))
    return ann


def prepare_severstal() -> dict:
    ann = read_severstal()
    present = {p.name for p in (SEV / "train_images").glob("*.jpg")}
    names = sorted(n for n in ann if n in present)
    defect = [n for n in names if ann[n]]
    clean = [n for n in names if not ann[n]]
    rng = random.Random(SEED)
    rng.shuffle(defect); rng.shuffle(clean)
    defect, clean = defect[:3000], clean[:1000]
    split = {"train": [], "val": [], "test": []}
    for group in (defect, clean):
        n = len(group); a, b = int(n * 0.70), int(n * 0.85)
        split["train"] += group[:a]; split["val"] += group[a:b]; split["test"] += group[b:]
    files = {k: [SEV / "train_images" / n for n in v] for k, v in split.items()}
    report = duplicate_report(files)
    bad = {Path(b).name for _, b in report["exact_duplicates_across_splits"]}
    split["val"] = [n for n in split["val"] if n not in bad]
    split["test"] = [n for n in split["test"] if n not in bad]
    out = {k: [{"image": n, "has_defect": bool(ann[n]), "classes": sorted({c for c, _ in ann[n]}),
                "rle": [[c, e] for c, e in ann[n]]} for n in v] for k, v in split.items()}
    out["seed"] = SEED
    out["image_dir"] = rel(SEV / "train_images")
    (SPLITS / "severstal_split.json").write_text(json.dumps(out))
    # Held-out test material for the C++ evaluator.
    if SEG_TEST.exists():
        shutil.rmtree(SEG_TEST)
    (SEG_TEST / "images").mkdir(parents=True); (SEG_TEST / "masks").mkdir(parents=True)
    with (SEG_TEST / "test_list.csv").open("w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["image", "has_defect"])
        for e in out["test"]:
            src = SEV / "train_images" / e["image"]
            with Image.open(src) as im:
                w, h = im.size
            m = np.zeros((h, w), dtype=np.uint8)
            for _, enc in e["rle"]:
                m |= rle_decode(enc, h, w)
            shutil.copyfile(src, SEG_TEST / "images" / e["image"])
            Image.fromarray(m * 255).save(SEG_TEST / "masks" / (Path(e["image"]).stem + ".png"))
            wr.writerow([e["image"], int(e["has_defect"])])
    with Image.open(SEV / "train_images" / names[0]) as im:
        res = im.size
    class_counts = Counter(c for n in names for c, _ in ann[n])
    return {"name": "Severstal", "resolution": list(res), "images_available": len(names),
            "images_with_defect": sum(1 for n in names if ann[n]), "defect_free": sum(1 for n in names if not ann[n]),
            "instances_per_class_full_dataset": {str(k): v for k, v in sorted(class_counts.items())},
            "subset_counts": {k: len(out[k]) for k in ("train", "val", "test")},
            "subset_test_defect_free": sum(1 for e in out["test"] if not e["has_defect"]),
            "duplicates": report}


def main() -> None:
    SPLITS.mkdir(parents=True, exist_ok=True)
    stats = {"neu": prepare_neu()}
    print(json.dumps({k: v for k, v in stats["neu"].items() if k != "duplicates"}, indent=1))
    stats["severstal"] = prepare_severstal()
    print(json.dumps({k: v for k, v in stats["severstal"].items() if k != "duplicates"}, indent=1))
    for k in ("neu", "severstal"):
        d = stats[k]["duplicates"]
        print(k, "exact cross-split duplicates:", len(d["exact_duplicates_across_splits"]),
              "within-split:", d["exact_duplicates_within_split"], "near cross-split:", d["near_duplicates_across_splits"])
    (SPLITS / "dataset_stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
