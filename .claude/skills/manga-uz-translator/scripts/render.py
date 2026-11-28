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
  uppercase   true/false (default: true for sfx or when "en" is in CAPS)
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

from common import (box_iou, clamp_box, display_apostrophes, expand_box, find_bubble, load_json, load_rgb,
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
        interior = cv2.erode(bmask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3).astype(bool)
        pix = img[interior]
        bb = bubble[1]
        # Low threshold + wider grow: JPEG ringing around letters is faint but visible.
        tm = text_mask(gray, bb, bgv, interior, thr=22, grow=3)
        rest = pix[~tm[interior]] if tm[interior].any() else pix
        bg = np.median(rest.reshape(-1, 3), axis=0) if rest.size else np.array([255, 255, 255])
        uniform = float(np.std(gray[interior & ~tm])) < 14 if (interior & ~tm).any() else True
        if mode in ("auto", "fill") and uniform:
            col = hex2rgb(reg["bg"]) if reg.get("bg") else bg.astype(np.uint8)
            # Uniform bubble: repaint everything around the old text (within the
            # eroded interior, so the outline stays). This also removes faint
            # JPEG ghosts of the letters that no threshold catches, without
            # touching dashed/open bubble edges far from the text.
            pad = max(8, int(0.35 * (reg.get("orig_font_px") or 30)))
            ex, ey, ew, eh = expand_box(box, pad, pad, W, H)
            zone = np.zeros((H, W), bool)
            zone[ey:ey + eh, ex:ex + ew] = True
            img[zone & interior] = col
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
        soft = text_mask(gray, box, bgv, thr=18, grow=0)  # incl. faint JPEG halo
        mask = cv2.dilate(soft.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        ring_std = float(np.std(gray[ring])) if ring.any() else 0
        if mode == "box":
            col = hex2rgb(reg["bg"]) if reg.get("bg") else np.median(ring_pix, axis=0).astype(np.uint8)
            img[y:y + h, x:x + w] = col
            return
        # Mostly flat light background (open bubble, dashed bubble, page
        # gutter): blank the whole text zone, but keep dark strokes that run
        # out of it (bubble outlines, dashes, panel borders).
        flat_ring = float((np.abs(gray[ring].astype(np.int16) - bgv) < 25).mean()) if ring.any() else 0
        if mode in ("auto", "fill") and bgv > 170 and flat_ring > 0.7:
            fs = reg.get("orig_font_px") or 30
            pad = max(6, int(0.3 * fs))
            zx, zy, zw, zh = expand_box(box, pad, pad, W, H)
            ox, oy, ow, oh = expand_box([zx, zy, zw, zh], pad * 3, pad * 3, W, H)
            g = gray[oy:oy + oh, ox:ox + ow].astype(np.int16)
            dark = (np.abs(g - bgv) > 40).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
            keep = np.zeros(n, bool)
            lx0, ly0, lx1, ly1 = zx - ox, zy - oy, zx - ox + zw, zy - oy + zh
            for i in range(1, n):
                x0, y0, w0, h0 = st[i, :4]
                if x0 < lx0 or y0 < ly0 or x0 + w0 > lx1 or y0 + h0 > ly1:
                    keep[i] = True
            kmask = cv2.dilate(keep[lab].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            zone = np.zeros((oh, ow), bool)
            zone[ly0:ly1, lx0:lx1] = True
            light = ring_pix[np.abs(gray[ring].astype(np.int16) - bgv) < 25]
            col = hex2rgb(reg["bg"]) if reg.get("bg") else np.median(light, axis=0).astype(np.uint8)
            sub = img[oy:oy + oh, ox:ox + ow]
            sub[zone & ~kmask] = col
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
    reg["_inpainted"] = True
    if mask.any():
        radius = max(3, int(min(w, h) * 0.04))
        ys, xs = np.nonzero(mask)
        m = radius * 3 + 4
        x0, y0 = max(0, xs.min() - m), max(0, ys.min() - m)
        x1, y1 = min(W, xs.max() + m + 1), min(H, ys.max() + m + 1)
        sub = np.ascontiguousarray(img[y0:y1, x0:x1])
        msk = mask[y0:y1, x0:x1].astype(np.uint8) * 255
        img[y0:y1, x0:x1] = cv2.inpaint(sub, msk, radius, cv2.INPAINT_TELEA)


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
    # Keep every line centred on the same vertical axis: lines that wander
    # left/right with an irregular bubble shape look sloppy.
    half = min(cx - L, R - cx)
    if half <= 0:
        return None
    return cx - half, cx + half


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


def fit_text(text, font_path, area, max_size, min_size, spacing, stroke, fixed=None, center=None):
    """Find the largest size whose wrapped text fits inside the boolean `area`.

    `center` (x, y): axis to centre the lines on; defaults to the middle of the
    largest circle that fits in `area`.
    """
    if center is not None and area[int(center[1]), int(center[0])]:
        cx, cy = center
    else:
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


def _union(*boxes):
    bs = [b for b in boxes if b]
    x0 = min(b[0] for b in bs); y0 = min(b[1] for b in bs)
    x1 = max(b[0] + b[2] for b in bs); y1 = max(b[1] + b[3] for b in bs)
    return [x0, y0, x1 - x0, y1 - y0]


def region_bubble(gray, reg):
    """Bubble (mask, bbox, bg) for a region, cached on the region dict."""
    if "_bubble" not in reg:
        rtype = reg.get("type", "auto")
        H, W = gray.shape
        b = None
        if rtype in ("auto", "bubble", "caption"):
            b = find_bubble(gray, clamp_box(reg["bbox"], W, H))
        reg["_bubble"] = b
    return reg["_bubble"]


def render_region(img, gray, reg, debug=False, others=()):
    """Typeset one region. `others` = bboxes of other regions sharing its bubble."""
    H, W = gray.shape
    text = reg.get("uz", "")
    if reg.get("normalize", True):
        text = normalize_uzbek(text)
    if not reg.get("keep_modifier_apostrophes"):
        text = display_apostrophes(text)
    rtype = reg.get("type", "auto")
    sfx = rtype == "sfx"
    en = "".join(c for c in (reg.get("en") or "") if c.isalpha())
    caps = len(en) >= 3 and sum(c.isupper() for c in en) / len(en) > 0.8  # source lettered in CAPS
    upper = reg.get("uppercase", sfx or caps)
    if upper:
        text = text.upper()
    font_name = reg.get("font", "sfx" if sfx else "dialogue")
    font_path, text = resolve_font(font_name, text)

    box = clamp_box(reg["bbox"], W, H)
    bubble = region_bubble(gray, reg)
    tb = clamp_box(reg["text_box"], W, H) if reg.get("text_box") else None

    # Work inside a window around the region: pages can be 800 x 15000 px.
    win = _union(box, bubble[1] if bubble is not None else None, tb)
    win = expand_box(win, int(box[2] * 0.45) + 40, int(box[3] * 0.5) + 40, W, H)
    wx, wy, ww, wh = win
    sl = (slice(wy, wy + wh), slice(wx, wx + ww))

    def local_rect(b):
        m = np.zeros((wh, ww), bool)
        m[b[1] - wy:b[1] - wy + b[3], b[0] - wx:b[0] - wx + b[2]] = True
        return m

    # Writable area (local coordinates).
    if tb:
        area = local_rect(tb)
        if bubble is not None:
            area &= bubble[0][sl]
    elif bubble is not None:
        bm = bubble[0][sl]
        d = cv2.distanceTransform(bm.astype(np.uint8), cv2.DIST_L2, 5)
        bb = bubble[1]
        margin = max(3.0, 0.07 * min(bb[2], bb[3]))
        if others:
            margin = max(3.0, 0.05 * min(bb[2], bb[3]))
        area = d > margin
    else:
        grow_x = int(box[2] * 0.12) + 4
        grow_y = int(box[3] * 0.12) + 4
        area = local_rect(expand_box(box, grow_x, grow_y, W, H))
        # Open bubble / text on a flat background: also allow the flat area
        # around the text (same tone, connected), up to ~40% bigger each way.
        if rtype != "sfx":
            g = gray[sl].astype(np.int16)
            bx, by = box[0] - wx, box[1] - wy
            bgv = float(np.median(gray[box[1]:box[1] + box[3], box[0]:box[0] + box[2]]))
            flat = (np.abs(g - bgv) < 22).astype(np.uint8)
            flat[by:by + box[3], bx:bx + box[2]] = 1
            lim = local_rect(expand_box(box, int(box[2] * 0.4) + 10, int(box[3] * 0.45) + 10, W, H))
            flat &= lim.astype(np.uint8)
            n, lab = cv2.connectedComponents(flat, connectivity=4)
            c = lab[by + box[3] // 2, bx + box[2] // 2]
            if c:
                comp = (lab == c).astype(np.uint8)
                d = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
                margin = max(6.0, 0.6 * (reg.get("orig_font_px") or 30))
                ok = d > margin
                ok[by:by + box[3], bx:bx + box[2]] = True
                # Grow a rectangle symmetrically around the original text
                # (keeps lines centred where the old text was) while the new
                # strips stay on the flat background.
                x0, y0, x1, y1 = bx, by, bx + box[2], by + box[3]
                mx, my = int(box[2] * 0.4), int(box[3] * 0.45)
                step = 3
                gx = gy = True
                while gx or gy:
                    if gx:
                        if (x1 - x0) - box[2] >= 2 * mx or x0 - step < 0 or x1 + step > ww or \
                                not ok[y0:y1, x0 - step:x0].all() or not ok[y0:y1, x1:x1 + step].all():
                            gx = False
                        else:
                            x0 -= step; x1 += step
                    if gy:
                        if (y1 - y0) - box[3] >= 2 * my or y0 - step < 0 or y1 + step > wh or \
                                not ok[y0 - step:y0, x0:x1].all() or not ok[y1:y1 + step, x0:x1].all():
                            gy = False
                        else:
                            y0 -= step; y1 += step
                rect = np.zeros((wh, ww), bool)
                rect[y0:y1, x0:x1] = True
                area = rect
    if others and not tb:
        # Several text blocks share one (merged) bubble: each gets the part of
        # the bubble that is closer to its own original text than to the others.
        own = (~local_rect(box)).astype(np.uint8)
        d_own = cv2.distanceTransform(own, cv2.DIST_L2, 3)
        for ob in others:
            d_o = cv2.distanceTransform((~local_rect(clamp_box(ob, W, H))).astype(np.uint8), cv2.DIST_L2, 3)
            area &= d_own <= d_o
    if not area.any():
        area = local_rect(box)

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

    # Letterers centre the text in its balloon, so the old text's centre is
    # the best axis (more reliable than the shape of open/odd balloons).
    tcx, tcy = box[0] - wx + box[2] / 2, box[1] - wy + box[3] / 2
    if reg.get("text_box"):
        tcx, tcy = tb[0] - wx + tb[2] / 2, tb[1] - wy + tb[3] / 2
    res = fit_text(text, font_path, area, max_size, min_size, spacing, stroke, reg.get("size"),
                   center=(tcx, tcy))
    if res is None and not reg.get("size"):  # the old centre may be cramped: try the shape's own centre
        res = fit_text(text, font_path, area, max_size, min_size, spacing, stroke)
    if res is None:
        # Last resort: relax to the full bubble / expanded box and smaller sizes.
        loose = area | (bubble[0][sl] if (bubble is not None and not others) else area)
        loose = cv2.dilate(loose.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=2).astype(bool)
        res = fit_text(text, font_path, loose, max(min_size, 8), 7, 1.0, stroke)
        if res is None:
            print(f"   ! region {reg.get('id')}: text does not fit, shorten it or set text_box")
            reg["_qa"] = ["DOES NOT FIT"]
            return False
        print(f"   ~ region {reg.get('id')}: fitted only at a small size; consider a shorter translation")
        reg["_fallback"] = True

    font, lines, spans, top, lh, sw, s = res
    qa = []
    if reg.get("_fallback"):
        qa.append("squeezed")
    if orig and s < 0.7 * orig:
        qa.append(f"small {s}px vs {orig}px")
    if reg.get("erase") == "inpaint" or (bubble is None and rtype in ("free", "sfx", "auto")
                                         and reg.get("erase", "auto") == "auto" and reg.get("_inpainted")):
        qa.append("inpainted on art")
    reg["_qa"] = qa
    align = reg.get("align", "center")
    asc, desc = font.getmetrics()

    angle = float(reg.get("angle", 0) or 0)
    layer = Image.new("RGBA", (ww, wh), (0, 0, 0, 0))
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
    base_img = Image.fromarray(img[sl]).convert("RGBA")
    base_img.alpha_composite(layer)
    if debug:
        dd = ImageDraw.Draw(base_img)
        cnts, _ = cv2.findContours(area.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            pts = [tuple(p[0]) for p in c]
            if len(pts) > 1:
                dd.line(pts + [pts[0]], fill=(255, 0, 255, 255), width=1)
        x, y, w, h = box
        dd.rectangle([x - wx, y - wy, x - wx + w, y - wy + h], outline=(0, 200, 255, 255), width=1)
    img[sl] = np.array(base_img.convert("RGB"))
    return True


def qa_sheet(orig, img, regs, path, max_h=1600):
    """Before | after crops of the flagged regions, so only they need a look."""
    from PIL import ImageFont as _IF
    from common import FONTS
    H, W = img.shape[:2]
    f = _IF.truetype(str(FONTS["dialogue"]), 22)
    tiles = []
    for r in regs:
        b = r["_bubble"][1] if r.get("_bubble") is not None else r["bbox"]
        bx = clamp_box(r["bbox"], W, H)
        x, y, w, h = expand_box(_union(clamp_box(b, W, H), bx), int(bx[2] * 0.4) + 20, int(bx[3] * 0.4) + 20, W, H)
        sc = min(1.0, 380 / max(1, w), 360 / max(1, h))
        a = Image.fromarray(orig[y:y + h, x:x + w]).resize((max(1, int(w * sc)), max(1, int(h * sc))))
        c = Image.fromarray(img[y:y + h, x:x + w]).resize(a.size)
        t = Image.new("RGB", (a.width * 2 + 30, a.height + 30), (230, 230, 230))
        t.paste(a, (0, 30)); t.paste(c, (a.width + 30, 30))
        ImageDraw.Draw(t).text((4, 2), f"#{r['id']}: " + ", ".join(r["_qa"]), font=f, fill=(200, 0, 0))
        tiles.append(t)
    paths, cur, k = [], [], 1

    def flush(cur, k):
        wid = max(t.width for t in cur); hgt = sum(t.height + 10 for t in cur)
        can = Image.new("RGB", (wid, hgt), "white"); yy = 0
        for t in cur:
            can.paste(t, (0, yy)); yy += t.height + 10
        p = Path(str(path).replace(".png", f"_{k:02d}.png"))
        p.parent.mkdir(parents=True, exist_ok=True)
        can.save(p)
        return p
    hh = 0
    for t in tiles:
        if cur and hh + t.height > max_h:
            paths.append(flush(cur, k)); k += 1; cur, hh = [], 0
        cur.append(t); hh += t.height + 10
    if cur:
        paths.append(flush(cur, k))
    return paths


def render_page(page, debug=False):
    img = load_rgb(page["image"])
    orig = img.copy()
    gray0 = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    H, W = gray0.shape
    ok = 0
    regions = [r for r in page.get("regions", []) if not r.get("skip") and (r.get("uz") or "").strip()]
    erase_only = [r for r in page.get("regions", [])
                  if not r.get("skip") and not (r.get("uz") or "").strip() and r.get("erase_only")]
    # Everything is measured on the ORIGINAL grayscale. All erasing happens
    # before any drawing, so one region's cleanup can't wipe another's new text.
    for reg in regions + erase_only:
        erase_region(img, gray0, reg, region_bubble(gray0, reg))
    for reg in regions:
        others = []
        b = reg["_bubble"]
        if b is not None:
            for o in regions:
                if o is reg:
                    continue
                ox, oy, ow, oh = clamp_box(o["bbox"], W, H)
                same = o["_bubble"] is not None and box_iou(o["_bubble"][1], b[1]) > 0.8
                inside = b[0][min(H - 1, oy + oh // 2), min(W - 1, ox + ow // 2)]
                if same or inside:
                    others.append(o["bbox"])
        if render_region(img, gray0, reg, debug, others):
            ok += 1
    save_rgb(img, page["output"])
    flagged = [r for r in regions if r.get("_qa")]
    print(f"{Path(page['image']).name} -> {page['output']}  ({ok}/{len(regions)} regions, {len(flagged)} flagged)")
    if flagged:
        out = Path(page["output"])
        for p in qa_sheet(orig, img, flagged, out.parent / "qa" / f"{out.stem}_qa.png"):
            print(f"   qa sheet {p}")
    for reg in page.get("regions", []):
        for k in ("_bubble", "_qa", "_fallback", "_inpainted", "_used_size"):
            reg.pop(k, None)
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
