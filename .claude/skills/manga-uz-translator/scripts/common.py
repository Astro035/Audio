"""Shared helpers for the manga/manhwa Uzbek typesetting scripts.

Coordinates everywhere are original-image pixels, boxes are [x, y, w, h].
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFont

SKILL_DIR = Path(__file__).resolve().parent.parent
FONT_DIR = SKILL_DIR / "assets" / "fonts"

# Named fonts the job file can refer to. Any other value is treated as a path.
FONTS = {
    "dialogue": FONT_DIR / "ComicNeue-Bold.ttf",     # default: classic comic lettering, good in CAPS
    "hand": FONT_DIR / "Pangolin-Regular.ttf",       # softer handwritten look (manhwa, lowercase)
    "sfx": FONT_DIR / "Bangers-Regular.ttf",          # shouting, SFX, titles
}
# Used per region when the chosen font lacks a glyph (e.g. Cyrillic Uzbek ҳ).
FALLBACK_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


# ---------------------------------------------------------------- image io
def load_rgb(path: str | os.PathLike) -> np.ndarray:
    """Load any image as an RGB uint8 array (alpha is flattened onto white)."""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.array(im.convert("RGB"))


def save_rgb(arr: np.ndarray, path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(arr)
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        im.save(path, quality=95, subsampling=0)
    elif ext == ".webp":
        im.save(path, quality=95)
    else:
        im.save(path)


def list_images(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTS)
        elif p.suffix.lower() in IMAGE_EXTS:
            out.append(p)
    return out


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------- geometry
def clamp_box(box, W, H):
    x, y, w, h = [int(round(v)) for v in box]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    return [x0, y0, max(0, x1 - x0), max(0, y1 - y0)]


def expand_box(box, dx, dy, W, H):
    x, y, w, h = box
    return clamp_box([x - dx, y - dy, w + 2 * dx, h + 2 * dy], W, H)


def box_iou(a, b):
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    ix = max(0, min(ax1, bx1) - max(a[0], b[0]))
    iy = max(0, min(ay1, by1) - max(a[1], b[1]))
    inter = ix * iy
    if inter == 0:
        return 0.0
    return inter / float(a[2] * a[3] + b[2] * b[3] - inter)


def box_overlap_frac(a, b):
    """Fraction of box a covered by box b."""
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    ix = max(0, min(ax1, bx1) - max(a[0], b[0]))
    iy = max(0, min(ay1, by1) - max(a[1], b[1]))
    return ix * iy / float(max(1, a[2] * a[3]))


# ---------------------------------------------------------------- bubbles
def find_bubble(gray: np.ndarray, box, tol: int = 32):
    """Find the speech bubble (uniform-colour region) that encloses `box`.

    Returns (mask, bubble_box, bg_value) with `mask` a full-size bool array of
    the bubble interior (text holes filled), or None when the text does not sit
    inside a closed, roughly uniform region (free text on art / open page).
    """
    H, W = gray.shape
    x, y, w, h = box
    if w < 2 or h < 2:
        return None
    m = int(max(w, h) * 1.6) + 20
    win = clamp_box([x - m, y - m, w + 2 * m, h + 2 * m], W, H)
    wx, wy, ww, wh = win
    crop = gray[wy:wy + wh, wx:wx + ww]
    inner = gray[y:y + h, x:x + w]

    # Background of the text = the dominant tone inside its box.
    bg = float(np.median(inner))  # letters cover well under half of the box
    if bg < 200:
        tol = min(tol, 20)  # coloured/dark bubbles sit next to similar art tones
    similar = (np.abs(crop.astype(np.int16) - bg) < tol).astype(np.uint8)
    # Treat the text itself as part of the bubble.
    bx, by = x - wx, y - wy
    similar[by:by + h, bx:bx + w] = 1
    # Opening cuts thin art lines of the same tone that would otherwise connect
    # the bubble to the rest of the page.
    k = 5 if bg < 200 else 3
    similar = cv2.morphologyEx(similar, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    similar[by:by + h, bx:bx + w] = 1

    n, labels = cv2.connectedComponents(similar, connectivity=4)
    lab = labels[by + h // 2, bx + w // 2]
    if lab == 0:
        return None
    comp = (labels == lab).astype(np.uint8)

    # Must not leak out of the search window (unless that edge is the image edge).
    leaks = (
        (comp[0, :].any() and wy > 0)
        or (comp[-1, :].any() and wy + wh < H)
        or (comp[:, 0].any() and wx > 0)
        or (comp[:, -1].any() and wx + ww < W)
    )
    if leaks:
        return None
    area = int(comp.sum())
    if area > 25 * w * h or area < 1.05 * w * h:
        return None

    # An "open" bubble that merges into the white page around it is not a
    # usable shape: treat the text as free text instead.
    xs_c = np.nonzero(comp.any(axis=0))[0]
    if xs_c.size and (xs_c[-1] - xs_c[0] + 1) >= 0.95 * W and w < 0.6 * W:
        return None
    # Fill holes (the letters) with the outer contour.
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
    full = np.zeros((H, W), bool)
    full[wy:wy + wh, wx:wx + ww] = filled.astype(bool)
    ys, xs = np.nonzero(full)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
    return full, bbox, bg


# ---------------------------------------------------------------- uzbek text
_OG = re.compile(r"(?<=[oOgG])['‘’`ʼ´](?=\w|$)")
_TUTUQ = re.compile(r"(?<=\w)['’`´‘](?=\w)")


def normalize_uzbek(text: str) -> str:
    """Use the proper Uzbek Latin apostrophes: oʻ gʻ (U+02BB) and tutuq ʼ (U+02BC)."""
    text = _OG.sub("ʻ", text)
    text = _TUTUQ.sub("ʼ", text)
    return text


def font_has(font_path, text: str) -> bool:
    try:
        from fontTools.ttLib import TTFont  # optional, precise
        cmap = _cmap_cache.get(str(font_path))
        if cmap is None:
            cmap = set(TTFont(str(font_path)).getBestCmap().keys())
            _cmap_cache[str(font_path)] = cmap
        return all(ord(c) in cmap for c in text if not c.isspace())
    except ImportError:
        f = ImageFont.truetype(str(font_path), 20)
        notdef = f.getmask("\uFFFF").getbbox()
        return all(f.getmask(c).getbbox() != notdef for c in set(text) if not c.isspace())


_cmap_cache: dict[str, set] = {}

_SUBST = {"ʻ": "‘", "ʼ": "’"}


def display_apostrophes(text: str) -> str:
    """oʻ/gʻ -> o‘/g‘ and ʼ -> ’ for drawing.

    The modifier letters U+02BB/U+02BC are the "correct" code points, but most
    comic fonts either lack them or space them badly (``bo ʻ ldi``). The
    typographic quotes look identical on the page and every font has them.
    """
    return "".join(_SUBST.get(c, c) for c in text)


def resolve_font(name_or_path: str | None, text: str):
    """Return (font_path, text) — text may get apostrophe substitutes if needed."""
    if name_or_path == "bold":  # old alias
        name_or_path = "dialogue"
    path = FONTS.get(name_or_path or "dialogue", name_or_path)
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Font not found: {name_or_path}")
    if font_has(path, text):
        return path, text
    alt = "".join(_SUBST.get(c, c) for c in text)
    if font_has(path, alt):
        return path, alt
    for fb in FALLBACK_FONTS:
        if Path(fb).exists() and font_has(fb, text):
            return Path(fb), text
    return path, alt
