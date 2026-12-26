#!/bin/bash
# Build the Android trial app: android/build.sh <folder with the DjVuLibre and Tesseract wheels>
# The wheels are made with flet-dev/mobile-forge from android/recipes (see android/README.md).
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
wheels=$(cd "$1" && pwd)
# (the compiled files keep the path they were built in: a release uses a neutral one)
stage="${SCAN_REFLOW_STAGE:-$root/android/build}"
mkdir -p "$stage/page_segmentation" "$stage/models/pp_doclayout_s" "$stage/models/words" "$stage/models/tessdata"
cp "$root"/android/app/{main.py,library.py,pyproject.toml} "$stage/"
cp "$root"/android/LICENSE.GPL-3.0 "$stage/"
cp "$root"/page_segmentation/*.py "$stage/page_segmentation/"
cp "$root"/models/pp_doclayout_s/pp_doclayout_s.onnx "$stage/models/pp_doclayout_s/"
cp "$root"/models/words/*.txt "$stage/models/words/"
cp "$root"/models/tessdata/{rus,eng}.traineddata "$stage/models/tessdata/"
cd "$stage"
export ANDROID_HOME="${ANDROID_HOME:-$HOME/Android/sdk}"
export PIP_FIND_LINKS="$wheels"
flet build apk . --arch arm64-v8a --yes --no-rich-output "${@:2}"
