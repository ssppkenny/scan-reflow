#!/bin/bash
# Nothing to compile: the ready-built library for arm64, with a fixed checksum,
# and the licences of all its parts.
set -eu
[ "$ANDROID_ABI" = arm64-v8a ] || { echo "only arm64-v8a is packaged"; exit 1; }
echo "99c450307e1f381c27bd5690f5aa5b7a3fcda8ba678433402a1613810a97a644  lib/libpdfium.so" | shasum -a 256 -c -
mkdir -p "$PREFIX/lib"
cp lib/libpdfium.so "$PREFIX/lib/"
for f in licenses/*; do cp "$f" "LICENSE-$(basename "$f")"; done
