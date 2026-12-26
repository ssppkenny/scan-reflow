"""Stop when an APK contains a path of the computer it was built on.

Usage: python android/private.py <app.apk> <text that must not be in it>
"""
from __future__ import annotations

import io
import sys
import zipfile


def places(data: bytes, text: bytes, name: str = ""):
    """The names of the files in the zip `data`, zips inside it too, that contain `text`."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in z.namelist():
            content = z.read(n)
            if n.endswith(".zip"):
                yield from places(content, text, f"{name}{n}!")
            elif text in content:
                yield name + n


if __name__ == "__main__":
    with open(sys.argv[1], "rb") as f:
        found = list(places(f.read(), sys.argv[2].encode()))
    if found:
        raise SystemExit(f"{len(found)} files contain {sys.argv[2]}, such as {found[0]}")
