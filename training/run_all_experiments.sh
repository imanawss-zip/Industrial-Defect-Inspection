#!/usr/bin/env bash
# Reproduces every training experiment in priority order. Resumable: a step is skipped when its
# metrics.json already exists. Run from the repository root (Git Bash on Windows or WSL with a CUDA venv):
#   bash training/run_all_experiments.sh 2>&1 | tee experiments/run_all.log
set -u
PY="${PY:-./venv312/Scripts/python.exe}"
[ -x "$PY" ] || PY=python
run() {  # run <metrics.json> <command...>
  local marker="$1"; shift
  if [ -f "$marker" ]; then echo "[skip] $marker exists"; return; fi
  echo "[run ] $*  ($(date +%H:%M:%S))"
  "$@" || echo "[FAIL] $*"
}
CLS=training/classification/train_classifier.py
SEG=training/segmentation/train_segmentation.py

[ -f datasets/splits/neu_split.json ] || $PY training/prepare_datasets.py

# --- Priority 1: product models --------------------------------------------------------------
run models/classification/cnn/metrics.json        $PY $CLS --arch cnn       --epochs 40 --output models/classification/cnn
run models/classification/resnet18/metrics.json   $PY $CLS --arch resnet18  --epochs 25 --output models/classification/resnet18
run models/segmentation/unet/metrics.json         $PY $SEG --arch unet          --epochs 25 --output models/segmentation/unet
run models/detection/yolo11n/metrics.json         $PY training/detection/train_yolo.py --model yolo11n.pt --epochs 100 --name yolo11n
# --- Priority 2: benchmarks ------------------------------------------------------------------
run models/classification/googlenet/metrics.json  $PY $CLS --arch googlenet --epochs 25 --output models/classification/googlenet
run models/segmentation/resnet18_unet/metrics.json $PY $SEG --arch resnet18_unet --epochs 25 --output models/segmentation/resnet18_unet
# --- Optimisation / generalisation ablations (SimpleCNN, 25 epochs) ---------------------------
A=experiments/ablations
run $A/no_augment/metrics.json   $PY $CLS --arch cnn --epochs 25 --no-augment --no-export --output $A/no_augment
run $A/no_bn/metrics.json        $PY $CLS --arch cnn --epochs 25 --no-bn --no-export --output $A/no_bn
run $A/baseline25/metrics.json   $PY $CLS --arch cnn --epochs 25 --no-export --output $A/baseline25
run $A/overfit_small/metrics.json $PY $CLS --arch cnn --epochs 60 --no-augment --weight-decay 0 --train-fraction 0.15 --no-export --output $A/overfit_small
run $A/regularized_small/metrics.json $PY $CLS --arch cnn --epochs 60 --weight-decay 5e-4 --train-fraction 0.15 --no-export --output $A/regularized_small
for o in batchgd sgd momentum nesterov adam; do
  run $A/opt_$o/metrics.json $PY $CLS --arch cnn --epochs 25 --optimizer $o --no-export --output $A/opt_$o
done
for i in small_normal xavier kaiming; do
  run $A/init_$i/metrics.json $PY $CLS --arch cnn --epochs 25 --init $i --no-bn --optimizer momentum --no-export --output $A/init_$i
done
run models/detection/faster_rcnn_r50/metrics.json $PY training/detection/train_faster_rcnn.py --epochs 20
run models/detection/yolov8n/metrics.json         $PY training/detection/train_yolo.py --model yolov8n.pt --epochs 100 --name yolov8n
# --- Advanced models -------------------------------------------------------------------------
run models/transformer/v2/metrics.json $PY training/transformer/train_report_encoder.py --output models/transformer/v2
run models/vae/v2/metrics.json         $PY training/generative/train_vae.py --output models/vae/v2
echo "[done] $(date +%H:%M:%S)"
