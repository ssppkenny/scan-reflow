"""Make the word lists models/words/ru.txt and en.txt from Tesseract's own data.

Tesseract's language files hold the word list their reader uses. The reflow
needs them to tell a hyphen that belongs to a word from one printed only
because the line ended. Each line: a word in lower case and in how many
ways it is listed (lower case, capitalised, capitals): common words have
more. Needs combine_tessdata and dawg2wordlist (part of Tesseract).

Usage: pixi run get-words
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    from page_segmentation.syllables import WORDS

    out = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, check=True)
    folder = (out.stdout + out.stderr).split('"')[1]
    for lang, target in WORDS.items():
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            subprocess.run(["combine_tessdata", "-u", str(Path(folder) / f"{lang}.traineddata"), str(t / f"{lang}.")],
                           check=True, capture_output=True)
            subprocess.run(["dawg2wordlist", str(t / f"{lang}.lstm-unicharset"), str(t / f"{lang}.lstm-word-dawg"),
                            str(t / "words")], check=True, capture_output=True)
            words = Counter(w.strip().lower() for w in (t / "words").read_text(encoding="utf-8").splitlines())
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(f"{w} {n}\n" for w, n in sorted(words.items()) if w and " " not in w),
                          encoding="utf-8")
        print(f"{len(words)} words in {target}")


if __name__ == "__main__":
    main()
