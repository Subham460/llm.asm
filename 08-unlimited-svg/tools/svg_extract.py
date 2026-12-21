#!/usr/bin/env python3
"""Extract the first complete <svg ...>...</svg> from a text file and verify
that it is well-formed XML."""
import argparse
import re
import sys
import xml.etree.ElementTree as ET


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    text = open(a.inp, encoding="utf-8", errors="replace").read()
    m = re.search(r"<svg\b.*?</svg>", text, re.DOTALL)
    if not m:
        sys.stderr.write("svg_extract: no complete <svg>...</svg> found\n")
        return 1
    svg = m.group(0)
    try:
        ET.fromstring(svg)
    except ET.ParseError as e:
        sys.stderr.write(f"svg_extract: malformed XML: {e}\n")
        return 1
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        f.write(svg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
