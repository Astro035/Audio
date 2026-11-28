#!/usr/bin/env python3
"""Find lettering on manga / manhwa pages and write a translation job skeleton.

    python detect.py PAGE_OR_FOLDER [...] -o WORKDIR [--rtl] [--no-light]

For every page it writes into WORKDIR:
  job.json                    all pages + candidate text regions (fill "en"/"uz")
  <page>/preview_NN.png       page tiles with numbered boxes and pixel rulers
  <page>/sheet_NN.png         enlarged crops of every region, for reading the text

The detector is a classical computer-vision heuristic (no OCR model), so it
can miss text or flag non-text. Look at the previews and fix the job file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import (FONTS, box_iou, box_overlap_frac, clamp_box, expand_box,
                    find_bubble, list_images, load_rgb, save_json)


# ------------------------------------------------------------ components
def char_components(gray: np.ndarray, light: bool):
    """Connected components that look like letters of one polarity."""
    H, W = gray.shape
    src = 255 - gray if light else gray
    binv = cv2.adaptiveThreshold(src, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 35, 18)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binv, connectivity=8)
    max_h = min(180, int(0.12 * W) + 10)
    comps, tiny = [], []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if 2 <= h < 6 and 2 <= w <= 14 and a / float(w * h) > 0.3:
            tiny.append((x, y, w, h, a, i))   # dots, commas: never start a group
            continue
        if h < 6 or h > max_h or w > 3.2 * h + 4 or w < 1:
            continue
        fill = a / float(w * h)
        if fill < 0.08:
            continue
        if fill > 0.88 and w > 0.6 * h and h > 10:   # solid blobs, not letters
            continue
        comps.append((x, y, w, h, a, i))
    return comps, tiny


def group_components(comps, shape):
    """Merge letters into text blocks by dilating each box by its own height."""
    H, W = shape
    if not comps:
        return []
    med = float(np.median([c[3] for c in comps]))
    canvas = np.zeros((H, W), np.uint8)
    for x, y, w, h, a, i in comps:
        eh = max(h, 0.6 * med)
        dx, dy = int(0.55 * eh) + 1, int(0.42 * eh) + 1
        cv2.rectangle(canvas, (x - dx, y - dy), (x + w + dx, y + h + dy), 1, -1)
    n, lab = cv2.connectedComponents(canvas, connectivity=8)
    groups: dict[int, list] = {}
    for c in comps:
        x, y, w, h = c[:4]
        g = lab[y + h // 2, x + w // 2]
        groups.setdefault(g, []).append(c)
    return list(groups.values())


def attach_punctuation(members, tiny):
    """Add dots/commas (too small to start a group) that sit on a text line."""
    if len(tiny) == 0:
        return members
    T = tiny if isinstance(tiny, np.ndarray) else np.array([t[:5] for t in tiny])
    x0 = min(m[0] for m in members); y0 = min(m[1] for m in members)
    x1 = max(m[0] + m[2] for m in members); y1 = max(m[1] + m[3] for m in members)
    mh = max(m[3] for m in members)
    sel = (T[:, 0] < x1 + mh) & (T[:, 0] + T[:, 2] > x0 - mh) & (T[:, 1] < y1 + mh) & (T[:, 1] + T[:, 3] > y0 - mh)
    out = list(members)
    for t in T[sel]:
        tx, ty, tw, th = t[:4]
        for m in members:
            x, y, w, h = m[:4]
            near_x = (tx - (x + w)) < 0.9 * h and (x - (tx + tw)) < 0.9 * h
            on_line = y - 0.2 * h <= ty and ty + th <= y + h * 1.25
            if near_x and on_line:
                out.append(t)
                break
    return out


def score_group(gray, members, light):
    xs = [m[0] for m in members]; ys = [m[1] for m in members]
    x0, y0 = min(xs), min(ys)
    x1 = max(m[0] + m[2] for m in members); y1 = max(m[1] + m[3] for m in members)
    box = [x0, y0, x1 - x0, y1 - y0]
    letters = [m for m in members if m[3] >= 6] or members  # ignore attached dots
    hs = np.array([m[3] for m in letters], float)
    big = hs[hs >= 0.5 * np.median(hs)]
    # 85th percentile ~ capital / ascender height, robust to lowercase-heavy text.
    mh = float(np.percentile(big, 85))
    cv_h = float(np.std(big) / (np.mean(big) + 1e-6))
    crop = gray[y0:y1, x0:x1].astype(np.int16)
    # Background uniformity: pixels away from the letters should be one tone.
    bgv = np.percentile(crop, 8 if light else 92)
    uni = float((np.abs(crop - bgv) < 28).mean())
    ink = float(sum(m[4] for m in members)) / max(1, box[2] * box[3])
    n = len(letters)
    # Letters sit on shared lines with similar-height neighbours; random art
    # strokes don't. This is the strongest text/non-text signal we have.
    cy = np.array([m[1] + m[3] / 2 for m in letters], float)
    hh = np.array([m[3] for m in letters], float)
    align = float(np.mean([
        sum(1 for j in range(n) if j != i and abs(cy[j] - cy[i]) < 0.3 * hh[i]
            and 0.6 < hh[j] / hh[i] < 1.6) >= 2
        for i in range(n)]))
    if align < 0.6:
        return box, mh, 0.0, n
    score = 0.0
    score += min(n, 12) / 12 * 0.35
    score += max(0.0, 1 - cv_h) * 0.2
    score += max(0.0, (uni - 0.45) / 0.5) * 0.35
    score += 0.1 if 0.06 < ink < 0.45 else 0.0
    if light:
        score -= 0.12
    return box, mh, score, n


def detect_page(rgb: np.ndarray, rtl: bool, light_too: bool, min_score: float):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape
    cands = []
    for light in ([False, True] if light_too else [False]):
        comps, tiny = char_components(gray, light)
        for g in group_components(comps, gray.shape):
            if len(g) < 2:
                continue
            g = attach_punctuation(g, tiny)
            box, mh, score, n = score_group(gray, g, light)
            if box[2] < 1.2 * mh and n < 3:
                continue
            if box[3] > 0.6 * H and box[2] > 0.6 * W:
                continue
            if score < min_score:
                continue
            cands.append({"bbox": box, "char_h": mh, "score": score, "light": light})

    # Drop duplicates / boxes nested in better ones.
    cands.sort(key=lambda c: -c["score"])
    kept = []
    for c in cands:
        if any(box_iou(c["bbox"], k["bbox"]) > 0.3 or box_overlap_frac(c["bbox"], k["bbox"]) > 0.6
               for k in kept):
            continue
        kept.append(c)

    regions = []
    for c in kept:
        pad = max(3, int(0.3 * c["char_h"]))
        box = expand_box(c["bbox"], pad, pad, W, H)
        b = find_bubble(gray, box)
        reg = {
            "bbox": box,
            "type": "bubble" if b else "free",
            "en": "",
            "uz": "",
            "orig_font_px": int(round(c["char_h"] / 0.70)),  # estimated original lettering size
            "score": round(c["score"], 2),
        }
        if c["light"]:
            reg["color"] = "#ffffff"
        if b:
            reg["bubble_bbox"] = b[1]
        regions.append(reg)

    # Merge several text blocks that sit in the same bubble.
    merged = []
    for r in regions:
        host = None
        if r.get("bubble_bbox"):
            for m in merged:
                if m.get("bubble_bbox") and box_iou(m["bubble_bbox"], r["bubble_bbox"]) > 0.8:
                    # Only glue blocks that are close: joined double-bubbles
                    # (common in manhwa) keep their text blocks separate.
                    a, b2 = m["bbox"], r["bbox"]
                    f = max(m["orig_font_px"], r["orig_font_px"])
                    gy = max(0, b2[1] - (a[1] + a[3]), a[1] - (b2[1] + b2[3]))
                    gx = max(0, b2[0] - (a[0] + a[2]), a[0] - (b2[0] + b2[2]))
                    if gy < 1.3 * f and gx < 1.3 * f:
                        host = m
                        break
        if host:
            a, b2 = host["bbox"], r["bbox"]
            x0, y0 = min(a[0], b2[0]), min(a[1], b2[1])
            x1, y1 = max(a[0] + a[2], b2[0] + b2[2]), max(a[1] + a[3], b2[1] + b2[3])
            host["bbox"] = [x0, y0, x1 - x0, y1 - y0]
            host["score"] = max(host["score"], r["score"])
        else:
            merged.append(r)

    # Reading order: rows top-to-bottom, then left-to-right (right-to-left for manga).
    if merged:  # lettering much bigger than the page's dialogue is probably SFX
        med = float(np.median([r["orig_font_px"] for r in merged]))
        for r in merged:
            if r["orig_font_px"] > 2.2 * med:
                r["type"] = "sfx"
                r.pop("bubble_bbox", None)
    unit = max(40.0, float(np.median([r["orig_font_px"] for r in merged])) * 3) if merged else 40.0

    def key(r):
        x, y, w, h = r["bbox"]
        row = int((y + h / 2) // unit)
        return (row, -(x + w) if rtl else x)
    merged.sort(key=key)
    for i, r in enumerate(merged, 1):
        r["id"] = i
    return [{"id": r.pop("id"), **r} for r in merged]


# ------------------------------------------------------------ previews
def _font(size):
    return ImageFont.truetype(str(FONTS["sfx"]), size)


def make_previews(rgb, regions, outdir: Path, tile_w=1100, tile_h=1400):
    """Tiles of the page, boxes drawn, with rulers in ORIGINAL pixel coordinates."""
    outdir.mkdir(parents=True, exist_ok=True)
    H, W = rgb.shape[:2]
    s = min(1.0, tile_w / W)
    small = Image.fromarray(rgb).resize((max(1, int(W * s)), max(1, int(H * s))), Image.LANCZOS)
    dr = ImageDraw.Draw(small)
    f = _font(max(16, int(22)))
    for r in regions:
        x, y, w, h = [v * s for v in r["bbox"]]
        col = (0, 170, 0) if r["score"] >= 0.6 else (255, 140, 0)
        if r.get("bubble_bbox"):
            bx, by, bw, bh = [v * s for v in r["bubble_bbox"]]
            dr.rectangle([bx, by, bx + bw, by + bh], outline=(60, 120, 255), width=1)
        dr.rectangle([x, y, x + w, y + h], outline=col, width=3)
        lab = f"#{r['id']}"
        tw = dr.textlength(lab, font=f)
        dr.rectangle([x, y - 24, x + tw + 8, y], fill=col)
        dr.text((x + 4, y - 23), lab, font=f, fill="white")

    paths = []
    sh = small.height
    step = tile_h - 150
    starts = list(range(0, max(1, sh - 150), step)) if sh > tile_h else [0]
    rf = _font(14)
    for k, t0 in enumerate(starts):
        t1 = min(sh, t0 + tile_h)
        tile = small.crop((0, t0, small.width, t1))
        M = 46
        canvas = Image.new("RGB", (tile.width + M, tile.height + 22), (235, 235, 235))
        canvas.paste(tile, (M, 22))
        d = ImageDraw.Draw(canvas)
        step_px = 100 if max(W, H) < 3000 else 200
        for yo in range(0, H + 1, step_px):
            yy = yo * s - t0 + 22
            if 22 <= yy <= canvas.height:
                d.line([M - 8, yy, M, yy], fill=(200, 0, 0), width=1)
                d.text((2, yy - 7), str(yo), font=rf, fill=(200, 0, 0))
        for xo in range(0, W + 1, step_px):
            xx = xo * s + M
            d.line([xx, 14, xx, 22], fill=(200, 0, 0), width=1)
            if xo % (step_px * 2) == 0:
                d.text((xx + 2, 0), str(xo), font=rf, fill=(200, 0, 0))
        p = outdir / f"preview_{k + 1:02d}.png"
        canvas.save(p)
        paths.append((p, int(t0 / s), int(t1 / s)))
    return paths


def make_sheets(rgb, regions, outdir: Path, max_w=1000, max_h=1600):
    """Enlarged crops of each region so the original text is easy to read."""
    H, W = rgb.shape[:2]
    f = _font(26)
    items = []
    for r in regions:
        box = expand_box(r["bbox"], 10, 10, W, H)
        x, y, w, h = box
        crop = Image.fromarray(rgb[y:y + h, x:x + w])
        sc = min(4.0, max(1.0, 40.0 / max(8, r["orig_font_px"] * 0.7)))
        sc = min(sc, (max_w - 90) / max(1, w))
        crop = crop.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.LANCZOS)
        items.append((r["id"], crop))
    sheets, cur, cur_h = [], [], 0
    for it in items:
        hh = it[1].height + 16
        if cur and cur_h + hh > max_h:
            sheets.append(cur); cur, cur_h = [], 0
        cur.append(it); cur_h += hh
    if cur:
        sheets.append(cur)
    paths = []
    for k, sheet in enumerate(sheets):
        hgt = sum(c.height + 16 for _, c in sheet) + 8
        wid = max(c.width for _, c in sheet) + 100
        canvas = Image.new("RGB", (wid, hgt), (225, 225, 225))
        d = ImageDraw.Draw(canvas)
        yy = 8
        for rid, c in sheet:
            d.text((8, yy + max(0, c.height // 2 - 14)), f"#{rid}", font=f, fill=(200, 0, 0))
            canvas.paste(c, (90, yy))
            yy += c.height + 16
        p = outdir / f"sheet_{k + 1:02d}.png"
        canvas.save(p)
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="image files and/or folders")
    ap.add_argument("-o", "--workdir", required=True)
    ap.add_argument("--rtl", action="store_true", help="manga reading order (right-to-left)")
    ap.add_argument("--no-light", action="store_true", help="skip white-on-dark text detection")
    ap.add_argument("--min-score", type=float, default=0.45)
    ap.add_argument("--outdir", default=None, help="where render.py writes results (default WORKDIR/out)")
    a = ap.parse_args()

    work = Path(a.workdir)
    outdir = Path(a.outdir) if a.outdir else work / "out"
    pages = []
    for img in list_images(a.inputs):
        rgb = load_rgb(img)
        regs = detect_page(rgb, a.rtl, not a.no_light, a.min_score)
        pdir = work / img.stem
        prevs = make_previews(rgb, regs, pdir)
        sheets = make_sheets(rgb, regs, pdir) if regs else []
        pages.append({
            "image": str(img.resolve()),
            "output": str((outdir / f"{img.stem}_uz{img.suffix}").resolve()),
            "size": [int(rgb.shape[1]), int(rgb.shape[0])],
            "regions": regs,
        })
        print(f"{img.name}: {rgb.shape[1]}x{rgb.shape[0]}, {len(regs)} regions")
        for p, y0, y1 in prevs:
            print(f"   preview {p}  (y {y0}-{y1})")
        for p in sheets:
            print(f"   sheet   {p}")
    if not pages:
        raise SystemExit("No images found.")
    save_json({"pages": pages}, work / "job.json")
    print(f"job: {work / 'job.json'}")


if __name__ == "__main__":
    main()
