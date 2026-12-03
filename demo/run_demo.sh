#!/usr/bin/env bash
# Launch the inspection GUI with a sample image pre-loaded (run inside WSL/Ubuntu from any directory).
#   bash demo/run_demo.sh [build_dir]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${1:-$HOME/idi-build}"
if [ ! -x "$BUILD/idi_gui" ]; then
  echo "Building into $BUILD ..."
  cmake -S "$ROOT" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release
  cmake --build "$BUILD" -j
fi
cd "$ROOT"
exec "$BUILD/idi_gui" --config "$ROOT/configs/app_config.yaml" --image "$ROOT/demo/samples/scratches_241.jpg"
