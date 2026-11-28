#!/usr/bin/env python3
"""Merge a plain-text translation file into job.json.

    python apply_uz.py WORKDIR/job.json WORKDIR/uz.txt

uz.txt uses the same layout as en.txt that detect.py writes:

    ## page_01
    3: To'xta!
    4: To'xta dedim-ku, mishiqi! Eshitmadingmi?
    5: -                                   <- "-" = skip this region
    7: Tushunaman. {"type": "free", "text_box": [25, 8598, 270, 82]}
    +13: Tushunaman. {"bbox": [32, 8608, 145, 62], "erase": "inpaint"}   <- new region

A trailing JSON object sets/overrides any region field (see render.py).
"\\n" inside the text forces a line break. Regions not mentioned are left as
they are; regions auto-skipped by detect.py stay skipped unless given a text.
"""
from __future__ import annotations

import json
import re
import sys

from common import load_json, save_json

LINE = re.compile(r"^(\+?)(\d+)\s*:\s*(.*)$")


def parse(path):
    pages, cur = {}, None
    for raw in open(path, encoding="utf-8"):
        line = raw.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#") and not line.startswith("##"):
            continue
        if line.startswith("##"):
            cur = line[2:].strip()
            pages.setdefault(cur, [])
            continue
        m = LINE.match(line.strip())
        if not m or cur is None:
            print(f"   ? ignored line: {line}")
            continue
        new, rid, rest = m.group(1) == "+", int(m.group(2)), m.group(3).strip()
        opts = {}
        j = rest.rfind(" {")
        if rest.endswith("}") and (j >= 0 or rest.startswith("{")):
            js = rest[j + 1:] if j >= 0 else rest
            try:
                opts = json.loads(js)
                rest = rest[:j].strip() if j >= 0 else ""
            except json.JSONDecodeError:
                pass
        pages[cur].append((new, rid, rest.replace("\\n", "\n"), opts))
    return pages


def main():
    job_path, uz_path = sys.argv[1], sys.argv[2]
    job = load_json(job_path)
    by_stem = {p["image"].rsplit("/", 1)[-1].rsplit(".", 1)[0]: p for p in job["pages"]}
    n_set = n_skip = n_new = 0
    for stem, items in parse(uz_path).items():
        page = by_stem.get(stem)
        if page is None:
            print(f"   ! unknown page {stem}")
            continue
        regs = {r["id"]: r for r in page["regions"]}
        for new, rid, text, opts in items:
            if new or rid not in regs:
                if "bbox" not in opts:
                    print(f"   ! {stem} #{rid}: new region needs a bbox")
                    continue
                r = {"id": rid, "type": "free", "en": "", "uz": ""}
                page["regions"].append(r)
                regs[rid] = r
                n_new += 1
            r = regs[rid]
            if text in ("-", "SKIP", "skip"):
                r["skip"] = True
                n_skip += 1
                continue
            if text:
                r["uz"] = text
                r.pop("skip", None)
                n_set += 1
            r.update(opts)
    save_json(job, job_path)
    print(f"applied: {n_set} texts, {n_skip} skipped, {n_new} new regions")


if __name__ == "__main__":
    main()
