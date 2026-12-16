"""Read HTML tables (from Wikipedia's parse API) with only the standard library:
rowspan and colspan are expanded so every row has one cell per column."""

import re
from html.parser import HTMLParser


class _Tables(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self._stack = [], []      # stack of open tables (nested tables happen)
        self._skip = 0                          # inside <sup>/<style>: footnote marks, CSS

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("sup", "style", "script") or "display:none" in (a.get("style") or "").replace(" ", ""):
            self._skip += 1
            self._skip_tag = getattr(self, "_skip_tag", []) + [tag]
            return
        if tag == "table":
            self._stack.append({"cls": a.get("class") or "", "rows": [], "row": None, "cell": None})
        elif not self._stack:
            return
        elif tag == "tr":
            self._stack[-1]["row"] = []
        elif tag in ("td", "th") and self._stack[-1]["row"] is not None:
            self._stack[-1]["cell"] = {"text": "", "th": tag == "th",
                                       "rowspan": int(re.sub(r"\D", "", a.get("rowspan") or "1") or 1),
                                       "colspan": int(re.sub(r"\D", "", a.get("colspan") or "1") or 1)}
        elif tag == "br" and self._stack[-1]["cell"] is not None:
            self._stack[-1]["cell"]["text"] += " "

    def handle_endtag(self, tag):
        if self._skip and getattr(self, "_skip_tag", []) and tag == self._skip_tag[-1]:
            self._skip -= 1
            self._skip_tag.pop()
            return
        if not self._stack:
            return
        t = self._stack[-1]
        if tag in ("td", "th") and t["cell"] is not None:
            t["cell"]["text"] = re.sub(r"\s+", " ", t["cell"]["text"]).strip()
            t["row"].append(t["cell"])
            t["cell"] = None
        elif tag == "tr" and t["row"] is not None:
            t["rows"].append(t["row"])
            t["row"] = None
        elif tag == "table":
            self.tables.append(self._stack.pop())

    def handle_data(self, data):
        if self._skip or not self._stack:
            return
        if self._stack[-1]["cell"] is not None:
            self._stack[-1]["cell"]["text"] += data


def _expand(rows):
    grid, pending = [], {}   # pending[(col)] = (cell, rows_left)
    for row in rows:
        out, col, cells = [], 0, list(row)
        while cells or col in pending:
            if col in pending:
                cell, left = pending[col]
                out.append(cell)
                pending[col] = (cell, left - 1)
                if left - 1 == 0:
                    del pending[col]
                col += 1
                continue
            cell = cells.pop(0)
            for _ in range(cell["colspan"]):
                out.append(cell)
                if cell["rowspan"] > 1:
                    pending[col] = (cell, cell["rowspan"] - 1)
                col += 1
        grid.append(out)
    return grid


def tables(html, cls="wikitable"):
    """[[ [text, ...] per row ] per table] for tables whose class contains cls,
    plus a parallel flag per row: whether every cell is a header cell."""
    p = _Tables()
    p.feed(html)
    out = []
    for t in p.tables:
        if cls and cls not in t["cls"]:
            continue
        grid = _expand(t["rows"])
        out.append([{"cells": [c["text"] for c in r], "header": all(c["th"] for c in r)} for r in grid])
    return out
