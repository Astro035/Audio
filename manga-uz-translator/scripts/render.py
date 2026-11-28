#!/usr/bin/env python3
"""Erase the original lettering and typeset the Uzbek text into the image.

    python render.py WORKDIR/job.json [--only PAGE_STEM] [--debug] [--preview]

Reads every page in job.json, and for each region with a non-empty "uz":
  1. erases the original text (fill with bubble colour, or inpaint over art),
  2. fits the Uzbek text into the bubble shape (word wrap, auto font size),
  3. saves the page to its "output" path.

Region fields (only bbox + uz are required):
  bbox        [x,y,w,h]  box around the ORIGINAL text (what gets erased)
  uz          Uzbek text. "\\n" forces a line break.
  type        bubble | free | sfx | caption        (default: auto)
  erase       auto | fill | inpaint | box | none   (default: auto)
  text_box    [x,y,w,h]  where to write; default = bubble interior or bbox
  font        dialogue | hand | sfx | path/to/font.ttf
  size        fixed font size in px (default: auto-fit)
  max_size    upper bound for auto-fit (default from orig_font_px)
  color       text colour, e.g. "#000000"
  stroke      outline width in px (default 0; sfx/free on art: auto)
  stroke_color outline colour (default: white for dark text, black for light)
  uppercase   true/false (default true for sfx)
  align       center | left | right
  angle       rotate text by degrees (counter-clockwise), for slanted SFX
  bg          colour used by fill/box erase (default: sampled)
  skip        true = leave this region untouched
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import (clamp_box, display_apostrophes, expand_box, find_bubble, load_json, load_rgb,
                    normalize_uzbek, resolve_font, save_rgb)


def hex2rgb(c):
    if isinstance(c, (list, tuple)):
        return tuple(int(v) for v in c[:3])
    c = c.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


# ------------------------------------------------------------ erasing
def text_mask(gray, box, bg, region_mask=None, thr=45, grow=2):
    """Pixels inside box that differ clearly from the background tone."""
    H, W = gray.shape
    x, y, w, h = box
    m = np.zeros((H, W), np.uint8)
    sub = np.abs(gray[y:y + h, x:x + w].astype(np.int16) - bg) > thr
    m[y:y + h, x:x + w] = sub
    if region_mask is not None:
        m &= region_mask.astype(np.uint8)
    if grow:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        m = cv2.dilate(m, k)
    return m.astype(bool)


def erase_region(img, gray, reg, bubble):
    H, W = gray.shape
    mode = reg.get("erase", "auto")
    if mode == "none":
        return
    box = clamp_box(reg["bbox"], W, H)
    x, y, w, h = box
    if w == 0 or h == 0:
        return

    if bubble is not None:
        bmask, _, bgv = bubble
        interior = cv2.erode(bmask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
        pix = img[interior]
        bb = bubble[1]
        tm = text_mask(gray, bb, bgv, interior)
        rest = pix[~tm[interior]] if tm[interior].any() else pix
        bg = np.median(rest.reshape(-1, 3), axis=0) if rest.size else np.array([255, 255, 255])
        uniform = float(np.std(gray[interior & ~tm])) < 14 if (interior & ~tm).any() else True
        if mode in ("auto", "fill") and uniform:
            col = hex2rgb(reg["bg"]) if reg.get("bg") else bg.astype(np.uint8)
            # Only paint where text was, plus a soft ring, so the outline stays intact.
            img[tm] = col
            return
        mask = tm
    else:
        bgv = float(np.median(gray[y:y + h, x:x + w]))
        ring = np.zeros((H, W), bool)
        rb = expand_box(box, 6, 6, W, H)
        ring[rb[1]:rb[1] + rb[3], rb[0]:rb[0] + rb[2]] = True
        ring[y:y + h, x:x + w] = False
        ring_pix = img[ring]
        raw = text_mask(gray, box, bgv, grow=0)
        mask = cv2.dilate(raw.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        ring_std = float(np.std(gray[ring])) if ring.any() else 0
        if mode == "box":
            col = hex2rgb(reg["bg"]) if reg.get("bg") else np.median(ring_pix, axis=0).astype(np.uint8)
            img[y:y + h, x:x + w] = col
            return
        if mode == "fill" or (mode == "auto" and ring_std < 12):
            col = hex2rgb(reg["bg"]) if reg.get("bg") else np.median(ring_pix, axis=0).astype(np.uint8)
            img[mask] = col
            return
        mask = raw
        # Drop screentone dots / specks so only real lettering gets erased.
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        min_area = max(14, int(0.0004 * w * h))
        keep = np.zeros(n, bool)
        keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
        mask = keep[lab]
        mask = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(bool)
    # Text sits on artwork: inpaint.
    if mask.any():
        radius = max(3, int(min(w, h) * 0.04))
        out = cv2.inpaint(img, mask.astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA)
        img[:] = out


# ------------------------------------------------------------ layout
def area_center(area):
    dist = cv2.distanceTransform(area.astype(np.uint8), cv2.DIST_L2, 5)
    mx = dist.max()
    ys, xs = np.nonzero(dist >= 0.92 * mx)
    return float(xs.mean()), float(ys.mean()), mx


def band_span(area, y0, y1, cx):
    """Horizontal free span [L, R] common to all rows y0..y1 that contains cx."""
    H, W = area.shape
    y0, y1 = max(0, int(y0)), min(H, int(np.ceil(y1)))
    if y1 <= y0:
        return None
    cx = int(round(cx))
    L, R = 0, W - 1
    for yy in range(y0, y1):
        row = area[yy]
        if not row[cx]:
            # try to find nearest free pixel to the centre
            free = np.nonzero(row)[0]
            if free.size == 0:
                return None
            c = free[np.argmin(np.abs(free - cx))]
        else:
            c = cx
        l = c
        while l > 0 and row[l - 1]:
            l -= 1
        r = c
        while r < W - 1 and row[r + 1]:
            r += 1
        L, R = max(L, l), min(R, r)
        if R <= L:
            return None
    return L, R


def split_word(word, font, width):
    """Break an over-long word with hyphens."""
    parts, cur = [], ""
    for ch in word:
        if cur and font.getlength(cur + ch + "-") > width:
            parts.append(cur + "-")
            cur = ch
        else:
            cur += ch
    parts.append(cur)
    return parts


def wrap(paragraphs, font, spans, extra, hyphen):
    """Greedy wrap into len(spans) lines; returns list of lines or None."""
    lines, li = [], 0
    for para in paragraphs:
        words = para.split()
        if not words:
            continue
        cur = ""
        queue = list(words)
        while queue:
            if li >= len(spans):
                return None
            width = spans[li][1] - spans[li][0] - extra
            wd = queue[0]
            cand = (cur + " " + wd) if cur else wd
            if font.getlength(cand) <= width:
                cur = cand
                queue.pop(0)
                continue
            if not cur:
                if not hyphen or len(wd) < 6:
                    return None
                parts = split_word(wd, font, width)
                if len(parts) < 2 or len(parts[0]) < 3 or len(parts[-1]) < 2:
                    return None
                queue[0:1] = parts
                cur = queue.pop(0)
                continue
            lines.append(cur)
            li += 1
            cur = ""
        if cur:
            if li >= len(spans):
                return None
            lines.append(cur)
            li += 1
    return lines


def balance(paragraphs, font, spans, extra):
    """Re-break into exactly len(spans) lines with even fill (DP); None if impossible."""
    toks = []
    for para in paragraphs:
        ws = para.split()
        if ws:
            toks += [(w, False) for w in ws[:-1]] + [(ws[-1], True)]
    n, m = len(spans), len(toks)
    if m == 0 or m < n:
        return None
    widths = [sp[1] - sp[0] - extra for sp in spans]
    INF = float("inf")
    best = [[INF] * (n + 1) for _ in range(m + 1)]
    back = [[-1] * (n + 1) for _ in range(m + 1)]
    best[0][0] = 0.0
    for l in range(n):
        for i in range(m):
            if best[i][l] == INF:
                continue
            for j in range(i + 1, m + 1):
                if any(toks[k][1] for k in range(i, j - 1)):
                    break  # forced paragraph break inside the line
                line = " ".join(t[0] for t in toks[i:j])
                lw = font.getlength(line)
                if lw > widths[l]:
                    break
                c = best[i][l] + ((widths[l] - lw) / widths[l]) ** 2
                if c < best[j][l + 1]:
                    best[j][l + 1] = c
                    back[j][l + 1] = i
    if best[m][n] == INF:
        return None
    lines, j = [], m
    for l in range(n, 0, -1):
        i = back[j][l]
        lines.append(" ".join(t[0] for t in toks[i:j]))
        j = i
    return lines[::-1]


def fit_text(text, font_path, area, max_size, min_size, spacing, stroke, fixed=None):
    """Find the largest size whose wrapped text fits inside the boolean `area`."""
    cx, cy, _ = area_center(area)
    paragraphs = text.split("\n")
    sizes = [fixed] if fixed else list(range(int(max_size), int(min_size) - 1, -1))
    for hyphen in (False, True):
        for s in sizes:
            font = ImageFont.truetype(str(font_path), s)
            asc, desc = font.getmetrics()
            lh = (asc + desc) * spacing
            sw = stroke(s)
            for n in range(1, 40):
                top = cy - n * lh / 2
                spans = [band_span(area, top + i * lh, top + (i + 1) * lh, cx) for i in range(n)]
                if any(sp is None for sp in spans):
                    break
                lines = wrap(paragraphs, font, spans, 2 * sw + 2, hyphen)
                if lines is not None and len(lines) <= n:
                    if len(lines) < n:   # re-centre for the real line count
                        n2 = len(lines)
                        top = cy - n2 * lh / 2
                        spans2 = [band_span(area, top + i * lh, top + (i + 1) * lh, cx) for i in range(n2)]
                        if all(sp is not None for sp in spans2) and wrap(paragraphs, font, spans2, 2 * sw + 2, hyphen):
                            lines, spans, top = wrap(paragraphs, font, spans2, 2 * sw + 2, hyphen), spans2, top
                    if not hyphen and len(lines) > 1:
                        lines = balance(paragraphs, font, spans[:len(lines)], 2 * sw + 2) or lines
                    return font, lines, spans, top, lh, sw, s
        if fixed:
            break
    return None


def render_region(img, gray, reg, debug=False):
    H, W = gray.shape
    text = reg.get("uz", "")
    if reg.get("normalize", True):
        text = normalize_uzbek(text)
    if not reg.get("keep_modifier_apostrophes"):
        text = display_apostrophes(text)
    rtype = reg.get("type", "auto")
    sfx = rtype == "sfx"
    upper = reg.get("uppercase", sfx)
    if upper:
        text = text.upper()
    font_name = reg.get("font", "sfx" if sfx else "dialogue")
    font_path, text = resolve_font(font_name, text)

    box = clamp_box(reg["bbox"], W, H)
    bubble = None
    if rtype in ("auto", "bubble") and not reg.get("text_box"):
        bubble = find_bubble(gray, box)

    # Writable area.
    if reg.get("text_box"):
        tb = clamp_box(reg["text_box"], W, H)
        area = np.zeros((H, W), bool)
        area[tb[1]:tb[1] + tb[3], tb[0]:tb[0] + tb[2]] = True
        if rtype in ("auto", "bubble"):
            b2 = find_bubble(gray, box)
            if b2 is not None:
                area &= b2[0]
    elif bubble is not None:
        bm = bubble[0]
        d = cv2.distanceTransform(bm.astype(np.uint8), cv2.DIST_L2, 5)
        bb = bubble[1]
        margin = max(3.0, 0.07 * min(bb[2], bb[3]))
        area = d > margin
    else:
        grow_x = int(box[2] * 0.12) + 4
        grow_y = int(box[3] * 0.12) + 4
        tb = expand_box(box, grow_x, grow_y, W, H)
        area = np.zeros((H, W), bool)
        area[tb[1]:tb[1] + tb[3], tb[0]:tb[0] + tb[2]] = True
    if not area.any():
        area = np.zeros((H, W), bool)
        area[box[1]:box[1] + box[3], box[0]:box[0] + box[2]] = True

    # Erase first (uses the original pixels).
    erase_region(img, gray, reg, bubble)

    # Colours.
    color = hex2rgb(reg.get("color", "#000000"))
    lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
    stroke_color = hex2rgb(reg.get("stroke_color", "#ffffff" if lum < 128 else "#000000"))
    on_art = bubble is None and rtype in ("sfx", "free")
    st = reg.get("stroke")
    if st is None:
        stroke = (lambda s: max(2, int(round(s * 0.09)))) if (sfx or (on_art and reg.get("erase") == "inpaint")) else (lambda s: 0)
    else:
        stroke = lambda s, st=st: int(st)

    # Font size bounds.
    ys, xs = np.nonzero(area)
    ah = ys.max() - ys.min() + 1
    orig = reg.get("orig_font_px")
    if orig and (orig < 9 or sfx):
        orig = None  # SFX lettering varies wildly; tiny estimates are detector noise
    max_size = reg.get("max_size") or (int(orig * 1.15) if orig else int(ah * (0.9 if sfx else 0.5)))
    max_size = int(max(10, min(max_size, ah * 0.9)))
    min_size = int(reg.get("min_size") or max(8, min(max_size, (orig * 0.5) if orig else 10)))
    spacing = float(reg.get("line_spacing", 1.05 if sfx else 1.12))

    res = fit_text(text, font_path, area, max_size, min_size, spacing, stroke, reg.get("size"))
    if res is None:
        # Last resort: relax to the full bubble / expanded box and smaller sizes.
        loose = area | (bubble[0] if bubble is not None else area)
        loose = cv2.dilate(loose.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=2).astype(bool)
        res = fit_text(text, font_path, loose, max(min_size, 8), 7, 1.0, stroke)
        if res is None:
            print(f"   ! region {reg.get('id')}: text does not fit, shorten it or set text_box")
            return False
        print(f"   ~ region {reg.get('id')}: fitted only at a small size; consider a shorter translation")

    font, lines, spans, top, lh, sw, s = res
    align = reg.get("align", "center")
    asc, desc = font.getmetrics()

    angle = float(reg.get("angle", 0) or 0)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for i, line in enumerate(lines):
        L, R = spans[i]
        base = top + i * lh + (lh - (asc + desc)) / 2 + asc
        if align == "left":
            xx, anchor = L + sw + 1, "ls"
        elif align == "right":
            xx, anchor = R - sw - 1, "rs"
        else:
            xx, anchor = (L + R) / 2, "ms"
        d.text((xx, base), line, font=font, fill=color + (255,), anchor=anchor,
               stroke_width=sw, stroke_fill=stroke_color + (255,))
    if angle:
        cx, cy, _ = area_center(area)
        layer = layer.rotate(angle, resample=Image.BICUBIC, center=(cx, cy))
    base_img = Image.fromarray(img).convert("RGBA")
    base_img.alpha_composite(layer)
    if debug:
        dd = ImageDraw.Draw(base_img)
        cnts, _ = cv2.findContours(area.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            pts = [tuple(p[0]) for p in c]
            if len(pts) > 1:
                dd.line(pts + [pts[0]], fill=(255, 0, 255, 255), width=1)
        x, y, w, h = box
        dd.rectangle([x, y, x + w, y + h], outline=(0, 200, 255, 255), width=1)
    img[:] = np.array(base_img.convert("RGB"))
    reg["_used_size"] = s
    return True


def render_page(page, debug=False):
    img = load_rgb(page["image"])
    gray0 = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ok = 0
    regions = [r for r in page.get("regions", []) if not r.get("skip") and (r.get("uz") or "").strip()]
    # Erase/draw each region against the ORIGINAL grayscale so earlier edits
    # don't confuse bubble detection of later ones.
    for reg in regions:
        if render_region(img, gray0, reg, debug):
            ok += 1
    # Regions marked erase-only (uz empty but erase requested).
    for reg in page.get("regions", []):
        if not reg.get("skip") and not (reg.get("uz") or "").strip() and reg.get("erase_only"):
            box = clamp_box(reg["bbox"], img.shape[1], img.shape[0])
            erase_region(img, gray0, reg, find_bubble(gray0, box))
    save_rgb(img, page["output"])
    sizes = ", ".join(f"#{r.get('id')}:{r.get('_used_size')}px" for r in regions if r.get("_used_size"))
    print(f"{Path(page['image']).name} -> {page['output']}  ({ok}/{len(regions)} regions)  {sizes}")
    return page["output"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job")
    ap.add_argument("--only", help="render only the page whose file stem matches")
    ap.add_argument("--debug", action="store_true", help="draw the writable area and boxes")
    ap.add_argument("--preview", action="store_true", help="also write tiled previews of the result")
    a = ap.parse_args()
    job = load_json(a.job)
    for page in job["pages"]:
        if a.only and Path(page["image"]).stem != a.only:
            continue
        out = render_page(page, a.debug)
        if a.preview:
            from preview import tile_image
            for p in tile_image(out, Path(out).parent / "previews" / Path(out).stem):
                print(f"   preview {p}")


if __name__ == "__main__":
    main()
