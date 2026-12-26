#!/bin/bash
# Build the signed release: android/release.sh  (pixi run release-android)
# The key stays outside the repository: a file that sets the four variables
# FLET_ANDROID_SIGNING_KEY_STORE, _KEY_ALIAS, _KEY_STORE_PASSWORD and
# _KEY_PASSWORD; its place is in SCAN_REFLOW_SIGNING.
# The files to publish are put into android/build/release/.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
signing="${SCAN_REFLOW_SIGNING:-$HOME/.android-keys/scan-reflow/signing.env}"
# the certificate every release has to have: Android updates an app only then
certificate=af49093d85d89ac99a0c5090b0f3aca5e95e4aa10a967f67b8697133c49f71a0
djvulibre=djvulibre-3.5.29.tar.gz
cd "$root"
if [ -n "$(git status --porcelain)" ]; then
    echo "There are changes that are not committed: a release is built from a commit." >&2
    exit 1
fi
version=$(sed -n 's/^version = "\(.*\)"/\1/p' android/app/pyproject.toml)
number=$(sed -n 's/^build_number = \([0-9]*\).*/\1/p' android/app/pyproject.toml)
. "$signing"
export ANDROID_HOME="${ANDROID_HOME:-$HOME/Android/sdk}"
export SCAN_REFLOW_STAGE="${SCAN_REFLOW_STAGE:-/tmp/scan-reflow-build}"
bash android/build.sh android/wheels --build-version "$version" --build-number "$number"

out="$root/android/build/release"
rm -rf "$out"
mkdir -p "$out"
apk="$out/scan-reflow-$version-arm64-v8a.apk"
cp "$SCAN_REFLOW_STAGE/build/apk/scan-reflow.apk" "$apk"
tools=$(ls -d "$ANDROID_HOME"/build-tools/* | tail -1)
"$tools/apksigner" verify --print-certs "$apk" | grep -q "SHA-256 digest: $certificate" || {
    echo "The APK is not signed with the release key." >&2
    exit 1
}
python android/private.py "$apk" "$HOME"
python android/licenses.py "$apk" "$out/THIRD_PARTY_LICENSES.txt"
cp android/LICENSE.GPL-3.0 "$out/"
# the GPL asks for the source of DjVuLibre beside the app
source="${DJVULIBRE_SOURCE:-$root/android/wheels/$djvulibre}"
[ -f "$source" ] || curl -fsSL -o "$source" "https://downloads.sourceforge.net/project/djvu/DjVuLibre/3.5.29/$djvulibre"
cp "$source" "$out/$djvulibre"
(cd "$out" && shasum -a 256 -- * > SHA256SUMS)
echo "Release $version ($number) of $(git rev-parse --short HEAD) in $out"
