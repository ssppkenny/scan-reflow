"""The languages a book can be in: hyphenation patterns (pyphen, all of them
installed) and Tesseract's reading data, fetched when a language is chosen.
"""

from __future__ import annotations

import hashlib
import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Language", "BookLanguage", "LANGUAGES", "DEFAULT", "BUNDLED", "book_language", "missing", "fetch"]

# tessdata_fast, Apache-2.0; a fixed release, so that the checksums hold
SOURCE = "https://github.com/tesseract-ocr/tessdata_fast/raw/4.1.0/{code}.traineddata"
BUNDLED = ("rus", "eng")
_LETTERS = {"latin": "a-z\u00df-\u00f6\u00f8-\u024f", "cyrillic": "\u0400-\u04ff",
            "greek": "\u0370-\u03ff\u1f00-\u1fff"}


@dataclass(frozen=True)
class Language:
    code: str      # Tesseract's name
    name: str      # in the language itself
    patterns: str  # pyphen's name
    script: str
    size: int      # bytes of reading data
    sha256: str


LANGUAGES = {language.code: language for language in (
    Language("afr", "Afrikaans", "af", "latin", 2652786, "126d480bfae95be2a911ed4916465e27bde75fea2da631e21b96762e5f239646"),
    Language("bel", "Беларуская", "be", "cyrillic", 3692098, "9c6668a0b202f3dcfe074b64620d108e1902ca7498a40b5a11b4a3da6112d58f"),
    Language("bul", "Български", "bg", "cyrillic", 1675212, "aebc9b0fcc8cfaf8a9f38a02bb7b85052bd850744696a2c11cf0081820e5b21e"),
    Language("cat", "Català", "ca", "latin", 1146012, "250db73cd5b380d2798581295dc12f20d0828cdb335a65d833d12dfdbf57117d"),
    Language("ces", "Čeština", "cs", "latin", 3795684, "934bcaf97ef3348413263331131c9fa7f55f30db333c711929c124fb635f7e1b"),
    Language("dan", "Dansk", "da", "latin", 2580059, "acb1fd074487a31d1294fcdfd7d7c673467ffd8aeacb2ccd61ebcbf04eb4e2fa"),
    Language("deu", "Deutsch", "de", "latin", 1525436, "19d219bbb6672c869d20a9636c6816a81eb9a71796cb93ebe0cb1530e2cdb22d"),
    Language("ell", "Ελληνικά", "el", "greek", 1419514, "4fba8a0b461038d51f1c20d043d4f2ac38c4e778f1b90830847f7bd8fa3ba726"),
    Language("eng", "English", "en_US", "latin", 4113088, "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"),
    Language("epo", "Esperanto", "eo", "latin", 4728393, "71181a6a07af3812aeedfa1aa993623424f4b8a6aac3e271b36ec11774e674d9"),
    Language("est", "Eesti", "et", "latin", 4458101, "515d4a773682b286369511e83fe412bcff16a92a886f99c761c1d760a7e30456"),
    Language("eus", "Euskara", "eu", "latin", 5175921, "40e7418296c355d9fd9ca843d115c51e740089e576e887443e61704823cd6624"),
    Language("fra", "Français", "fr", "latin", 1130365, "ced037562e8c80c13122dece28dd477d399af80911a28791a66a63ac1e3445ca"),
    Language("glg", "Galego", "gl", "latin", 2554555, "7947619c5544d86849f563bd737ad90dbea9f5319fbd838c4747a7a1cd40b260"),
    Language("hrv", "Hrvatski", "hr", "latin", 4103348, "9e515d9832ce259dbab550b1cc6b998f8b929faf2edacaaca981b05adb130571"),
    Language("hun", "Magyar", "hu", "latin", 5296273, "35067e7cfe102dcdc953f9a758fdfaa6296b17a1ee6d874ee780fa306430b9fb"),
    Language("ind", "Indonesia", "id", "latin", 1122661, "69786901da87ab8766c1ea7fbb10b28f2110c14da3f6c8f2735df131fba95d88"),
    Language("isl", "Íslenska", "is", "latin", 2278973, "5ec828c363f3f0062c3caf08216677cf5f3c0c981b05fab445123a16b98f10a9"),
    Language("ita", "Italiano", "it", "latin", 2701314, "b8f89e1e785118dac4d51ae042c029a64edb5c3ee42ef73027a6d412748d8827"),
    Language("lav", "Latviešu", "lv", "latin", 2717247, "7d9eaf22254b381f18b806cd6cb647862a397a7221adbce3e22cc421793a8847"),
    Language("lit", "Lietuvių", "lt", "latin", 3154896, "1e383df5b055583bc01cb5764ecdf74c540753f2cb3f8205e7105361da4bc989"),
    Language("mon", "Монгол", "mn", "cyrillic", 2137042, "a151a3806d61ac43619cd383896d551ba5c3b07388ffec6fc83c8c604d677570"),
    Language("nld", "Nederlands", "nl", "latin", 6050296, "ced0e5e046a84c908a6aa7accbef9a232c4a5d9a8276691b81c6ee64d02963f6"),
    Language("nor", "Norsk", "nb", "latin", 3610079, "0451eb4f8049ae78196806bf878a389a2f40f1386fe038568cf4441226ba6ef2"),
    Language("pol", "Polski", "pl", "latin", 4765518, "c4476cdbc0e33d898d32345122b7be1cbf85ace15f920f06c7714756e1ef79b2"),
    Language("por", "Português", "pt", "latin", 1982756, "c4932b937207a9514b7514d518b931a99938c02a28a5a5a553f8599ed58b7deb"),
    Language("ron", "Română", "ro", "latin", 2376323, "9adfde6b51ba4b97efd10ea37c3070fd3fc2bad7815e81f5c3c198cd96216cc9"),
    Language("rus", "Русский", "ru_RU", "cyrillic", 3861738, "e16e5e036cce1d9ec2b00063cf8b54472625b9e14d893a169e2b0dedeb4df225"),
    Language("slk", "Slovenčina", "sk", "latin", 4427661, "fbcc400a9c74c6a13d922fcb1211b655d1b165387b675ed75cd2dbd756b974a5"),
    Language("slv", "Slovenščina", "sl", "latin", 3003829, "b937632c17ce5fdf20535d25feec044da10a0c4c8234f4302d5606fd671cf60d"),
    Language("spa", "Español", "es", "latin", 2294433, "6f2e04d02774a18f01bed44b1111f2cd7f3ba7ac9dc4373cd3f898a40ea6b464"),
    Language("sqi", "Shqip", "sq", "latin", 1874705, "1d89621d9afe8ddf35b403ecf8951edea52c3a960d241f287b1a7b2c5ba8daac"),
    Language("srp", "Српски", "sr", "cyrillic", 2149931, "aa41ae3d9cc705e60d398ab38a5c3cc8b772c0d420c7d4f0859beb13d0e321b6"),
    Language("srp_latn", "Srpski", "sr_Latn", "latin", 3281787, "54b2e001bd8a336bdffc249c1487b8b7cb712f0a031f2551930ba050ebefa2a0"),
    Language("swe", "Svenska", "sv", "latin", 4167034, "f7304988d41f833efebcc2d529df54b1903ecebbc3da1faabd19a0fddd4fe586"),
    Language("ukr", "Українська", "uk", "cyrillic", 3825102, "d59e53e2bded32f4445f124b4b00240fcac7e8044c003ab822ccb94f0b3db59b"),
)}


@dataclass(frozen=True)
class BookLanguage:
    """How the words of a book are read and broken."""

    code: str
    tesseract: str                        # languages to read with, "rus+eng"
    patterns: tuple[tuple[str, str], ...]  # (letters, pyphen's name), one for each script

    @property
    def codes(self) -> list[str]:
        return self.tesseract.split("+")

    @property
    def has_word_list(self) -> bool:
        """Only Russian and English come with a list of known words."""
        return set(self.codes) <= set(BUNDLED)

    def patterns_for(self, word: str) -> str | None:
        """The patterns for a word written in one script, else None."""
        for letters, name in self.patterns:
            if re.fullmatch(f"[{letters}]+", word, re.I):
                return name
        return None


# Russian and English books, and books that mix them
DEFAULT = BookLanguage("rus+eng", "rus+eng", (("а-яё", "ru_RU"), ("a-z", "en_US")))


def book_language(code: str | None) -> BookLanguage:
    """The book language for a code of `LANGUAGES`; `DEFAULT` for Russian,
    English and unknown codes. Latin words in a book with another script are
    taken for English."""
    language = LANGUAGES.get(code or "")
    if language is None or code in BUNDLED:
        return DEFAULT
    own = (_LETTERS[language.script], language.patterns)
    if language.script == "latin":
        return BookLanguage(code, code, (own,))
    return BookLanguage(code, f"{code}+eng", (own, ("a-z", "en_US")))


def missing(language: BookLanguage, folder: str | os.PathLike) -> list[Language]:
    """Reading data the language still needs in `folder`."""
    return [LANGUAGES[c] for c in language.codes if not (Path(folder) / f"{c}.traineddata").exists()]


def fetch(language: Language, folder: str | os.PathLike, progress=None, source: str = SOURCE) -> Path:
    """Download a language's reading data into `folder`; `progress` is called
    with the part done (0 to 1). A file that arrives broken is not kept."""
    try:
        import certifi
        import ssl

        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = None
    target = Path(folder) / f"{language.code}.traineddata"
    part = target.with_suffix(".part")
    digest, done = hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(source.format(code=language.code), timeout=30, context=context) as r, \
                open(part, "wb") as f:
            while chunk := r.read(1 << 16):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(min(1.0, done / language.size))
        if digest.hexdigest() != language.sha256:
            raise OSError(f"the data for {language.name} arrived broken")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    return target
