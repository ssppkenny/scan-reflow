"""Run the reflow checks on several books and compare with saved baselines.

For each book, runs check-lost, check-neighbours and (when <book>.epub
exists next to it) check-epub, check-phone and check-order, one after another, and keeps each check's
per-page results in reports/check_all/<book>/<check>.json. A page's
badness is the number of lost groups, the number of torn pairs plus
overlaps, the EPUB score, or the number of loose rows at phone width. The report lists only the pages whose
badness changed against the baseline (reports/baselines/<book>/), worst
regression first; --save-baseline makes this run the new baseline.

Usage: pixi run check-all [--books a.djvu,b.djvu] [--checks lost,neighbours,epub,phone,order]
                          [--pages 1-50] [--jobs 1] [--save-baseline]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
BOOKS = ["archimedes.djvu", "dvurog.djvu", "dvurog1.djvu", "Journey.djvu"]

# check name -> (script, its results.json, badness of one page's result)
CHECKS = {
    "lost": ("check_lost.py", REPORTS / "lost_check" / "results.json",
             lambda r: len(r.get("lost", [])) + (1 if r.get("error") else 0)),
    "neighbours": ("check_neighbours.py", REPORTS / "neighbour_check" / "results.json",
                   lambda r: len(r.get("tight", [])) + len(r.get("overlap", [])) + (1 if r.get("error") else 0)),
    "epub": ("check_epub.py", REPORTS / "epub_check" / "results.json",
             lambda r: r.get("score", 0)),
    "phone": ("check_phone.py", REPORTS / "phone_check" / "results.json",
              lambda r: len(r.get("loose", []))),
    "order": ("check_order.py", REPORTS / "order_check" / "results.json",
              lambda r: len(r.get("moved", [])) + (1 if r.get("error") else 0)),
}

# further counts read from the same results, compared on their own lines
# (splits and merges hide each other in one score)
PARTS = {
    "neighbours": {"word splits": lambda r: len(r.get("split", [])),
                   "word merges": lambda r: len(r.get("merge", []))},
    "phone": {"shrunk or cut at phone width": lambda r: (len(r.get("words", [])) + len(r.get("formulas", []))
                                                         + r.get("outside", 0) + r.get("missing", 0) + (1 if r.get("error") else 0))},
    "order": {"paragraphs joined": lambda r: len(r.get("joined", [])),
              "paragraphs parted": lambda r: len(r.get("parted", []))},
}


def _per_page(name: str, data, score=None) -> dict[int, float]:
    """Badness per 1-based page from a check's results.json."""
    score = score or CHECKS[name][2]
    if isinstance(data, dict):  # check-epub: {"page": result}
        return {int(p): score(r) for p, r in data.items()}
    return {int(r["page"]): score(r) for r in data}


def _run(name: str, book: Path, pages: str | None, jobs: int) -> dict | list | None:
    script, results, _ = CHECKS[name]
    cmd = [sys.executable, str(ROOT / "tools" / script), "--book", str(book), "--jobs", str(jobs)]
    if name == "epub":
        # --fresh: check-epub's OCR cache is keyed by page number only, so it
        # would return results of older layout code (or of another book)
        cmd += ["--epub", str(book.with_suffix(".epub")), "--fresh"]
    if pages:
        cmd += ["--pages", pages]
    print(f"== {book.name}: {name}", flush=True)
    done = subprocess.run(cmd, cwd=ROOT)
    if done.returncode != 0 or not results.exists():
        print(f"   {name} failed on {book.name} (exit {done.returncode})", flush=True)
        return None
    return json.loads(results.read_text())


def _compare(name: str, now: dict[int, float], base: dict[int, float] | None) -> list[str]:
    bad = sum(1 for v in now.values() if v)
    head = f"- {name}: {len(now) - bad}/{len(now)} pages clean, total {sum(now.values()):g}"
    if base is None:
        return [head + " (no baseline)"]
    shared = now.keys() & base.keys()
    worse = sorted((p for p in shared if now[p] > base[p]), key=lambda p: base[p] - now[p])
    better = sorted(p for p in shared if now[p] < base[p])
    bad_base = sum(1 for p in shared if base[p])
    lines = [head + f" (baseline {len(shared) - bad_base}/{len(shared)}, total "
             f"{sum(base[p] for p in shared):g}); {len(worse)} worse, {len(better)} better"]
    if worse:
        lines.append("  - worse: " + ", ".join(f"{p} ({base[p]:g}→{now[p]:g})" for p in worse))
    if better:
        lines.append("  - better: " + ", ".join(f"{p} ({base[p]:g}→{now[p]:g})" for p in better))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--books", help="comma-separated, default: " + ",".join(BOOKS))
    ap.add_argument("--checks", default="lost,neighbours,epub,phone,order")
    ap.add_argument("--pages")
    ap.add_argument("--jobs", type=int, default=1, help="workers per check (default 1: quiet)")
    ap.add_argument("--save-baseline", action="store_true")
    args = ap.parse_args()

    books = [ROOT / b for b in (args.books.split(",") if args.books else BOOKS)]
    checks = [c for c in args.checks.split(",") if c]
    unknown = set(checks) - CHECKS.keys()
    if unknown:
        ap.error(f"unknown checks: {', '.join(sorted(unknown))}")
    report = ["# All checks", ""]
    for book in books:
        if not book.exists():
            report.append(f"## {book.name}: missing")
            continue
        report += [f"## {book.name}", ""]
        out = REPORTS / "check_all" / book.stem
        base_dir = REPORTS / "baselines" / book.stem
        out.mkdir(parents=True, exist_ok=True)
        for name in checks:
            if name == "epub" and not book.with_suffix(".epub").exists():
                continue
            data = _run(name, book, args.pages, args.jobs)
            if data is None:
                report.append(f"- {name}: FAILED")
                continue
            (out / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
            base_file = base_dir / f"{name}.json"
            old_data = json.loads(base_file.read_text()) if base_file.exists() else None
            report += _compare(name, _per_page(name, data),
                               _per_page(name, old_data) if old_data is not None else None)
            for part, score in PARTS.get(name, {}).items():
                report += _compare(part, _per_page(name, data, score),
                                   _per_page(name, old_data, score) if old_data is not None else None)
            if args.save_baseline:
                base_dir.mkdir(parents=True, exist_ok=True)
                if args.pages and base_file.exists():  # merge a partial run into the baseline
                    old = json.loads(base_file.read_text())
                    if isinstance(data, dict):
                        old.update(data)
                    else:
                        keep = {r["page"] for r in data}
                        old = sorted([r for r in old if r["page"] not in keep] + data, key=lambda r: r["page"])
                    base_file.write_text(json.dumps(old, ensure_ascii=False, indent=1))
                else:
                    shutil.copy(out / f"{name}.json", base_file)
        report.append("")
    (REPORTS / "check_all" / "report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
