#!/usr/bin/env bash
# Measures how the deployed pipeline behaves on the 150 DEFECT-FREE Severstal test images under each policy
# decision source (combined / segmentation / detection): verdict counts and images that receive detector boxes.
# The NEU-trained detector never saw defect-free surfaces, so this quantifies its domain-shift false alarms.
# Run inside WSL from the repository root:  bash evaluation/domain_shift_check.sh [build_dir]
set -euo pipefail
BUILD="${1:-$HOME/idi-build}"
TMP="$(mktemp -d)"
mkdir -p "$TMP/img"
awk -F, 'NR>1 && $2==0 {print $1}' datasets/Severstal-seg-test/test_list.csv | while read -r f; do
  cp "datasets/Severstal-seg-test/images/$f" "$TMP/img/"
done
OUT=evaluation/cpp/domain_shift_defect_free_severstal.json
echo "{" > "$OUT.tmp"
sep=""
for src in combined segmentation detection; do
  mkdir -p "$TMP/configs"
  sed "s|^project_root:.*|project_root: \"$(pwd)\"|; s|^   decision_source:.*|   decision_source: \"$src\"|" configs/app_config.yaml > "$TMP/configs/app_config.yaml"
  "$BUILD/idi_inspect" --config "$TMP/configs/app_config.yaml" --input "$TMP/img" --out "$TMP/out_$src" --no-history 2>/dev/null > "$TMP/$src.tsv"
  json=$(awk -F'\t' '{split($2, a, " "); v[$1]++; n++; if (a[1] > 0) d++}
    END {printf "{\"defect_free_images\": %d, \"with_detector_boxes\": %d, \"false_reject_rate_fail_only\": %.4f, \"verdicts\": {", n, d, v["FAIL"]/n;
         s=""; for (k in v) {printf "%s\"%s\": %d", s, k, v[k]; s=", "} printf "}}"}' "$TMP/$src.tsv")
  printf '%s "%s": %s' "$sep" "$src" "$json" >> "$OUT.tmp"
  sep=","
done
echo "}" >> "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
cat "$OUT"; echo
rm -rf "$TMP"
