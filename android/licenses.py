"""Collect the licence texts of everything inside the APK in one file.

Usage: python android/licenses.py <app.apk> <output.txt>
"""
from __future__ import annotations

import gzip
import io
import sys
import sysconfig
import zipfile
from pathlib import Path

HEAD = """Scan Reflow - licences of the parts of the Android app
=======================================================

The app as a whole is distributed under the GNU General Public License,
version 3 (LICENSE.GPL-3.0), because it contains DjVuLibre (GPL-2.0-or-later).
Its own source code is under the Apache License 2.0:
https://github.com/ssppkenny/scan-reflow

Data without a licence text of its own in the packages below:
- PP-DocLayout-S, the page layout model (PaddlePaddle, Apache-2.0; ONNX export
  stefanj0/PP-DocLayout-S-ONNX, Apache-2.0)
- tessdata_fast 4.1.0, language data of Tesseract, and the word lists made
  from it (Apache-2.0)
"""


def texts(apk: Path):
    """(name, text) of every licence file in the APK."""
    with zipfile.ZipFile(apk) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read("assets/sitepackages.zip"))) as packages:
            for name in sorted(packages.namelist()):
                folder, _, rest = name.partition(".dist-info/")
                if rest and not name.endswith("/") and any(
                        word in rest.upper() for word in ("LICEN", "COPY", "NOTICE")):
                    yield f"{folder}: {rest.removeprefix('licenses/')}", packages.read(name).decode("utf-8", "replace")
        for name in outer.namelist():
            if name.endswith("flutter_assets/NOTICES.Z"):
                yield "Flutter and its packages", gzip.decompress(outer.read(name)).decode("utf-8", "replace")
    python = Path(sysconfig.get_path("stdlib")) / "LICENSE.txt"
    yield "Python", python.read_text(encoding="utf-8")


def main() -> None:
    apk, target = Path(sys.argv[1]), Path(sys.argv[2])
    found = list(texts(apk))
    for part in ("djvulibre", "tesseract", "pdfium", "numpy", "opencv", "onnxruntime", "Flutter", "Python"):
        if not any(part in name for name, _ in found):
            raise SystemExit(f"no licence text of {part} found")
    with target.open("w", encoding="utf-8") as out:
        out.write(HEAD)
        for name, text in found:
            out.write(f"\n\n{'=' * 78}\n{name}\n{'=' * 78}\n\n{text.strip()}\n")
    print(f"{len(found)} licence texts in {target}")


if __name__ == "__main__":
    main()
