"""Optional OCR backend (RapidOCR, ONNX models bundled in the pip wheel).

    pip install rapidocr_onnxruntime

If it is not installed, available() returns False and detect.py falls back to
the classical detector (then the text must be read from the crop sheets).
"""
from __future__ import annotations

import re

import numpy as np

_engine = None
UNSURE = 0.6  # recognition score below which a line is shown as [??]

# Scanlation credits / ads / watermarks: never translated.
WATERMARK = re.compile(
    r"(scans?\b|scans?\.|\.com|\.net|\.org|\.gg|discord|patreon|ko-?fi|fast\s*updates?|"
    r"high\s*quality|read\s*(it\s*)?(at|on)|join\s*us|translat(or|ed by)|proofread|"
    r"typeset|cleaner|raw\s*provider|www\.|https?:)",
    re.I,
)


def available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def _get():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
    return _engine


def read_lines(rgb: np.ndarray, tile=1100, overlap=250, min_score=0.0):
    """OCR text lines of a page of any height.

    Returns dicts {bbox:[x,y,w,h], text, score} in page coordinates. Tall
    webtoon pages are processed in overlapping tiles; a line belongs to the
    tile that contains its centre, so nothing is duplicated or cut.
    """
    eng = _get()
    H = rgb.shape[0]
    lines = []
    y0 = 0
    while True:
        y1 = min(H, y0 + tile + overlap)
        # Comic text is never upside down: skip the angle classifier (faster,
        # and it sometimes flips slanted lettering into gibberish).
        res, _ = eng(np.ascontiguousarray(rgb[y0:y1]), use_cls=False, text_score=0.0)
        last = y1 >= H
        for box, txt, sc in res or []:
            xs = [p[0] for p in box]; ys = [p[1] for p in box]
            cy = (min(ys) + max(ys)) / 2
            own = (cy >= overlap / 2 or y0 == 0) and (cy < tile + overlap / 2 or last)
            if not own or float(sc) < min_score or not txt.strip():
                continue
            x, y = int(min(xs)), int(min(ys)) + y0
            lines.append({"bbox": [x, y, int(max(xs)) - x, int(max(ys)) + y0 - y],
                          "text": txt.strip(), "score": float(sc)})
        if last:
            break
        y0 += tile
    lines.sort(key=lambda l: (l["bbox"][1], l["bbox"][0]))
    return lines


def group_lines(lines):
    """Merge OCR lines into text blocks (one per speech bubble / caption)."""
    blocks: list[list[dict]] = []
    for ln in lines:
        x, y, w, h = ln["bbox"]
        cx = x + w / 2
        host = None
        for b in reversed(blocks[-6:]):
            last = b[-1]
            lx, ly, lw, lh = last["bbox"]
            gap = y - (ly + lh)
            bx0 = min(l["bbox"][0] for l in b); bx1 = max(l["bbox"][0] + l["bbox"][2] for l in b)
            hor = min(x + w, bx1) - max(x, bx0)
            centred = abs(cx - (bx0 + bx1) / 2) < 0.45 * max(w, bx1 - bx0)
            if -0.5 * h < gap < 0.85 * max(h, lh) and 0.6 < h / lh < 1.6 and (hor > 0.3 * min(w, bx1 - bx0) or centred):
                host = b
                break
        if host is not None:
            host.append(ln)
        else:
            blocks.append([ln])
    out = []
    for b in blocks:
        if max(l["score"] for l in b) < 0.5:
            continue  # nothing readable: art texture, not lettering
        x0 = min(l["bbox"][0] for l in b); y0 = min(l["bbox"][1] for l in b)
        x1 = max(l["bbox"][0] + l["bbox"][2] for l in b); y1 = max(l["bbox"][1] + l["bbox"][3] for l in b)
        # Unsure lines stay in the block (so a bubble is not split in two) but
        # are marked, and the block is flagged for a look at its crop.
        text = " ".join(l["text"] if l["score"] >= UNSURE else "[??]" for l in b)
        out.append({
            "bbox": [x0, y0, x1 - x0, y1 - y0],
            "en": text,
            "line_h": float(np.median([l["bbox"][3] for l in b])),
            "ocr_score": round(min(l["score"] for l in b), 2),
            "watermark": bool(WATERMARK.search(text)),
        })
    return out
