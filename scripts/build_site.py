#!/usr/bin/env python3
"""Builds the GitHub Pages site: docs/site/index.html with the walk-forward numbers filled in.

The page's chart comes only from the committed results file, and the build stops if that file
does not add up.

usage: python scripts/build_site.py [OUT_DIR]        (default _site, no dependencies)
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "walkforward-2026-12-14.txt"


def walkforward(text):
    row = re.compile(r"^(\d{4}-\d{4})\s+(\d{4})\s+\|.*?\|\s+([-\d.]+)\s+\d+\s+\|\s+([-\d.]+)\s+\d+\s+\|\s+([-\d.]+)\s*$", re.M)
    years = [dict(train=m[1], test=m[2], picked=float(m[3]), winner=float(m[4]), median=float(m[5]))
             for m in row.finditer(text)]
    total = re.search(r"stitched out-of-sample: ([-\d.]+) R over \d+ trades in (\d+) windows; the median variant: ([-+\d.]+) R", text)
    beat = re.search(r"beat the median variant out of sample in (\d+) of", text)
    data = dict(years=years, stitched=float(total[1]), medianTotal=float(total[3]), beat=int(beat[1]))
    assert len(years) == int(total[2]), f"read {len(years)} years, the file says {total[2]}"
    for key, want in (("winner", data["stitched"]), ("median", data["medianTotal"])):
        got = sum(y[key] for y in years)
        assert abs(got - want) < 0.3, f"{key}: years add up to {got:.1f}, the file says {want}"
    assert sum(y["winner"] > y["median"] for y in years) == data["beat"]
    return data


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "_site"
    page = (ROOT / "docs" / "site" / "index.html").read_text(encoding="utf-8")
    assert page.count("__DATA__") == 1
    out.mkdir(parents=True, exist_ok=True)
    html = page.replace("__DATA__", json.dumps(walkforward(RESULTS.read_text(encoding="utf-8"))))
    (out / "index.html").write_text(html, encoding="utf-8", newline="\n")
    print(f"{out / 'index.html'}: {len(html)} bytes")


if __name__ == "__main__":
    main()
