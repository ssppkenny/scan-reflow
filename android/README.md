# Android trial app

`android/app/main.py` opens a DjVu or PDF book and shows it page by page, reflowed to
the screen, with words broken at syllables. The logic is `page_segmentation/`,
unchanged; DjVuLibre, PDFium and Tesseract are called through
`ctypes` (`djvu_native.py`, `pdf_native.py`, `tesseract_native.py`). Other languages than
Russian and English are downloaded when chosen for a book (`languages.py`).

## Build

1. Once: `pixi run get-model`, `pixi run get-words`, `pixi run get-tessdata`.
2. Once: the three native libraries, with a checkout of
   [mobile-forge](https://github.com/flet-dev/mobile-forge) (it brings its own
   build environment) and the Android NDK:

       export NDK_HOME=~/Android/sdk/ndk/28.2.13676358 ANDROID_ABIS=arm64-v8a
       source ./setup.sh 3.14 android
       forge android:24:arm64-v8a <this repository>/android/recipes/flet-libdjvulibre
       forge android:24:arm64-v8a <this repository>/android/recipes/flet-libtesseract
       forge android:24:arm64-v8a <this repository>/android/recipes/flet-libpdfium
       cp dist/flet_lib{djvulibre,tesseract,pdfium}-*.whl <this repository>/android/wheels/

3. `pixi run build-android`, then
   `adb install -r android/build/build/apk/scan-reflow.apk`.

NumPy, OpenCV and ONNX Runtime come ready-made from Flet's package server.
Timings: `adb logcat -s flet.python`.

## Licences

DjVuLibre is GPL-2.0-or-later: an app that contains it has to be distributed
under the GPL as a whole (version 3, which goes together with the Apache-2.0
code here). The Python binding `djvulibre-python` is GPL-2.0-only and is
therefore not part of the app. Tesseract is Apache-2.0, Leptonica BSD-2-Clause,
PDFium BSD-3-Clause and Apache-2.0 (ready-built by bblanchon/pdfium-binaries).
