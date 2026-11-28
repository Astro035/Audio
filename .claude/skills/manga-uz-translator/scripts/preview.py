#!/usr/bin/env python3
"""Cut a (possibly very tall) image into viewable tiles.

    python preview.py IMAGE [-o OUTDIR] [--width 1100] [--height 1400]

Useful for checking a finished manhwa strip, which is too tall to look at in
one piece without the text becoming unreadable.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def tile_image(path, outdir, width=1100, height=1400, overlap=120):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    im = Image.open(path).convert("RGB")
    s = min(1.0, width / im.width)
    if s < 1:
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    paths, t, k = [], 0, 1
    while True:
        b = min(im.height, t + height)
        p = outdir / f"tile_{k:02d}.png"
        im.crop((0, t, im.width, b)).save(p)
        paths.append(p)
        if b >= im.height:
            break
        t, k = b - overlap, k + 1
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("-o", "--outdir", default=None)
    ap.add_argument("--width", type=int, default=1100)
    ap.add_argument("--height", type=int, default=1400)
    a = ap.parse_args()
    out = a.outdir or Path(a.image).with_suffix("").as_posix() + "_tiles"
    for p in tile_image(a.image, out, a.width, a.height):
        print(p)
