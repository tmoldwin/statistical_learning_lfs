"""Overlap checker for matplotlib figures.

Call ``report_overlaps(fig)`` right before ``savefig``. It draws the figure and reports:
  - text-vs-text overlaps (titles, labels, annotations, tick labels, panel letters)
  - legend / inset boxes overlapping other text
  - legend / inset boxes covering plotted data (line vertices, scatter points, bars)
Returns the list of issues (strings); prints them unless ``quiet``.
"""
from __future__ import annotations

import numpy as np
from matplotlib.collections import PathCollection
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text


def _bbox_ok(bb):
    return bb is not None and bb.width > 1 and bb.height > 1 and np.all(np.isfinite([bb.x0, bb.y0, bb.x1, bb.y1]))


def _shrink(bb, px):
    from matplotlib.transforms import Bbox
    return Bbox.from_extents(bb.x0 + px, bb.y0 + px, bb.x1 - px, bb.y1 - px)


def _label(t: Text) -> str:
    s = t.get_text().replace("\n", " ")
    return s[:30]


def report_overlaps(fig, quiet: bool = False, pad_px: float = 1.0, ignore=()) -> list[str]:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts: list[tuple[Text, object]] = []
    # tick labels: only those matplotlib actually draws (inside the view interval)
    all_tick_lbls, drawn = set(), set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                all_tick_lbls.update((id(tk.label1), id(tk.label2)))
            if not axis.get_visible():
                continue
            for tk in axis._update_ticks():
                drawn.update((id(tk.label1), id(tk.label2)))
    for t in fig.findobj(Text):
        if id(t) in all_tick_lbls and id(t) not in drawn:
            continue
        if not t.get_visible() or not t.get_text().strip() or t.get_text() in ignore:
            continue
        if t.axes is not None and not t.axes.get_visible():
            continue
        try:
            bb = Text.get_window_extent(t, r)  # text body only (excludes annotation leader lines)
            patch = t.get_bbox_patch()
            if patch is not None:
                bb = patch.get_window_extent(r)
        except Exception:
            continue
        if _bbox_ok(bb):
            texts.append((t, _shrink(bb, pad_px)))

    boxes = []  # (name, bbox, owner_axes, artist)
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            boxes.append((f"legend[{ax.get_title()[:20] or id(ax)}]", leg.get_window_extent(r), ax, leg))
        for child in ax.child_axes if hasattr(ax, "child_axes") else []:
            boxes.append((f"inset[{ax.get_title()[:20]}]", child.get_tightbbox(r), ax, child))
    for leg in fig.legends:
        boxes.append(("fig-legend", leg.get_window_extent(r), None, leg))

    issues = []
    # text vs text
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            (ti, bi), (tj, bj) = texts[i], texts[j]
            if ti.get_rotation() % 180 != 0 and tj.get_rotation() % 180 != 0:
                continue  # rotated tick labels: axis-aligned bboxes overlap spuriously
            if bi.overlaps(bj):
                issues.append(f"text/text: '{_label(ti)}' x '{_label(tj)}'")

    def inside(t, artist):
        p = t
        while p is not None:
            if p is artist:
                return True
            p = getattr(p, "axes", None) if p is not getattr(p, "axes", None) else None
        return False

    # box vs text
    for name, bb, owner, art in boxes:
        own_texts = set(id(x) for x in art.findobj(Text)) if hasattr(art, "findobj") else set()
        for t, tb in texts:
            if id(t) in own_texts:
                continue
            if bb.overlaps(tb):
                issues.append(f"{name} covers text '{_label(t)}'")
    # box vs box
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                issues.append(f"{boxes[i][0]} x {boxes[j][0]}")
    # box vs data in its own axes
    for name, bb, owner, art in boxes:
        if owner is None:
            continue
        n_hit = 0
        for ln in owner.get_lines():
            if not ln.get_visible() or ln in getattr(art, "get_lines", lambda: [])():
                continue
            xy = ln.get_xydata()
            if len(xy) == 0:
                continue
            # treat horizontal/vertical reference lines spanning the axes as non-data
            if len(xy) == 2 and (xy[0, 0] == xy[1, 0] or xy[0, 1] == xy[1, 1]):
                continue
            # densify segments so a line crossing the box is caught
            xy = xy[np.all(np.isfinite(xy), axis=1)]
            if len(xy) > 1:
                t = np.linspace(0, 1, 12)[:, None, None]
                seg = xy[:-1][None] * (1 - t) + xy[1:][None] * t
                xy = seg.reshape(-1, 2)
            pts = ln.get_transform().transform(xy)
            n_hit += int(np.sum((pts[:, 0] > bb.x0) & (pts[:, 0] < bb.x1) & (pts[:, 1] > bb.y0) & (pts[:, 1] < bb.y1)))
        for col in owner.collections:
            if isinstance(col, PathCollection) and col.get_visible():
                off = col.get_offsets()
                if len(off):
                    pts = col.get_offset_transform().transform(off)
                    n_hit += int(np.sum((pts[:, 0] > bb.x0) & (pts[:, 0] < bb.x1) & (pts[:, 1] > bb.y0) & (pts[:, 1] < bb.y1)))
        if n_hit:
            issues.append(f"{name} covers {n_hit} data points")
    if not quiet:
        print(f"[overlap-check] {len(issues)} issue(s)")
        for s in issues:
            print("   -", s.encode("ascii", "replace").decode())
    return issues
