#!/usr/bin/env bash
# Capture real application screenshots for the presentation (run inside WSL from the repository root):
#   bash presentation/capture_screenshots.sh [build_dir]
# Uses a copy of the config whose output directory is output/presentation_capture, so the inspection
# history shown on the dashboard contains exactly the demo-sample batch inspected here.
set -euo pipefail
BUILD="${1:-$HOME/idi-build}"
ROOT="$(pwd)"
OUT="$ROOT/output/presentation_capture"
rm -rf "$OUT"
mkdir -p "$OUT"
CFG_DIR="$(mktemp -d)/configs"
mkdir -p "$CFG_DIR"
sed "s|^project_root:.*|project_root: \"$ROOT\"|; s|^   output_dir:.*|   output_dir: \"output/presentation_capture\"|" \
    configs/app_config.yaml > "$CFG_DIR/app_config.yaml"
QT_SCALE_FACTOR="${QT_SCALE_FACTOR:-1}" QT_QPA_PLATFORM=offscreen "$BUILD/idi_gui" --config "$CFG_DIR/app_config.yaml" \
    --capture "$ROOT/presentation/assets/${SCREEN_DIR:-screens}" --batch "$ROOT/demo/samples" \
    --focus "$ROOT/demo/samples/scratches_241.jpg" --size 1600x900 2>&1 | grep -v onnxruntime || true
ls -1 "$ROOT/presentation/assets/screens"
