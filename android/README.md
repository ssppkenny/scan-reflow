# Android trial app

`android/app/main.py` opens a DjVu book and shows it page by page, reflowed to
the screen, with words broken at syllables. The logic is `page_segmentation/`,
unchanged; DjVuLibre and Tesseract are called through `ctypes`
(`djvu_native.py`, `tesseract_native.py`).

## Build

1. Once: `pixi run get-model`, `pixi run get-words`, `pixi run get-tessdata`.
2. Once: the two native libraries, with a checkout of
   [mobile-forge](https://github.com/flet-dev/mobile-forge) (it brings its own
   build environment) and the Android NDK:

       export NDK_HOME=~/Android/sdk/ndk/28.2.13676358 ANDROID_ABIS=arm64-v8a
       source ./setup.sh 3.14 android
       forge android:24:arm64-v8a <this repository>/android/recipes/flet-libdjvulibre
       forge android:24:arm64-v8a <this repository>/android/recipes/flet-libtesseract
       cp dist/flet_lib{djvulibre,tesseract}-*.whl <this repository>/android/wheels/

3. `pixi run build-android`, then
   `adb install -r android/build/build/apk/scan-reflow.apk`.

NumPy, OpenCV and ONNX Runtime come ready-made from Flet's package server.
Timings: `adb logcat -s flet.python`.

## Licences

DjVuLibre is GPL-2.0-or-later: an app that contains it has to be distributed
under the GPL as a whole (version 3, which goes together with the Apache-2.0
code here). The Python binding `djvulibre-python` is GPL-2.0-only and is
therefore not part of the app. Tesseract is Apache-2.0, Leptonica BSD-2-Clause.
