"""Build a compact vector PDF atlas of affine line and pseudoline arrangements.

Reads only the canonical data stored in data/le7/ and data/n8/:
  * Cover & summary tables (counts for n = 0..8 and region counts for n = 0..7)
  * All combinatorial types for n = 0..5 (64 straight-line drawings)
  * All combinatorial types for n = 6 (791 straight-line drawings)
  * All 5 affine types in the Q(sqrt(5)) family for n = 8 (exact straight lines)
  * One representative wiring diagram for each of the 274 non-stretchable
    families for n = 8 (annotated with type count, projective multiple points,
    and final-polynomial inequality count)

Requires reportlab (not listed in requirements.txt, since reproduce.py does
not need it).

usage: python make_atlas.py [OUT=gallery/atlas.pdf]
       python make_atlas.py --n7 [OUT=gallery/atlas_n7.pdf]
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from arrangements import vertices
from projective import Sphere
from store import dec, enc, unpack

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LE7 = DATA / "le7"
N8 = DATA / "n8"

PW, PH = letter
MARGIN = 40
INK = colors.HexColor("#1a1a1a")
MUTED = colors.HexColor("#666666")
RULE = colors.HexColor("#d8d8d8")
BG_TILE = colors.HexColor("#ffffff")
BORDER_TILE = colors.HexColor("#cccccc")
PALETTE = [
    colors.HexColor("#257de0"),  # parallel class 1
    colors.HexColor("#e06c1f"),  # parallel class 2
    colors.HexColor("#00997a"),  # parallel class 3
    colors.HexColor("#7c4dff"),  # parallel class 4
]
A090338 = [1, 1, 1, 1, 1, 6, 43, 922]


def _parallel_colors(lines_ab):
    """Map each line index to (color, dashed) based on its parallel class."""
    dirs = []
    for a, b in lines_ab:
        if b == 0:
            dirs.append((1, Fraction(0)))
        else:
            dirs.append((0, Fraction(a, b)))
    counts = Counter(dirs)
    shared = sorted([d for d, k in counts.items() if k >= 2])
    cls = {d: i for i, d in enumerate(shared)}
    out = []
    for d in dirs:
        if d not in cls:
            out.append((INK, False))
        else:
            i = cls[d]
            out.append((PALETTE[i % len(PALETTE)], i >= len(PALETTE)))
    return out


def _clip_line(a: float, b: float, c: float):
    """Clip a*x + b*y = c to the unit square [0, 1]^2."""
    pts = []
    if abs(b) > 1e-15:
        for x in (0.0, 1.0):
            y = (c - a * x) / b
            if -1e-9 <= y <= 1.0 + 1e-9:
                pts.append((x, min(1.0, max(0.0, y))))
    if abs(a) > 1e-15:
        for y in (0.0, 1.0):
            x = (c - b * y) / a
            if -1e-9 <= x <= 1.0 + 1e-9:
                pts.append((min(1.0, max(0.0, x)), y))
    uniq = []
    for p in pts:
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 1e-7 for q in uniq):
            uniq.append(p)
    if len(uniq) < 2:
        return None
    return uniq[0], uniq[1]


def _draw_lines_in_box(cv, x0, y0, w, h, lines, lw=0.65, dot_r=1.5):
    """Draw straight lines a*x + b*y = c inside (x0, y0, w, h)."""
    if not lines:
        return
    V = vertices(lines)
    # Use anisotropic scaling to keep every intersection point clearly separated.
    if V:
        xs = [float(p[0]) for p in V]
        ys = [float(p[1]) for p in V]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        dx = xmax - xmin
        dy = ymax - ymin
        if dx == 0 and dy == 0:
            dx = dy = 2.0
            xmin -= 1.0
            ymin -= 1.0
        else:
            if dx == 0:
                dx = dy
                xmin -= dx / 2
            if dy == 0:
                dy = dx
                ymin -= dy / 2
            px = dx * 0.22
            py = dy * 0.22
            xmin -= px
            xmax += px
            ymin -= py
            ymax += py
            dx = xmax - xmin
            dy = ymax - ymin
    else:
        # All parallel: spread evenly across the box.
        a0, b0, _ = lines[0]
        if abs(b0) >= abs(a0):
            offs = sorted(float(c) / float(b0) for _, _, c in lines)
            lo, hi = offs[0], offs[-1]
            span = (hi - lo) or 1.0
            ymin, ymax = lo - 0.35 * span, hi + 0.35 * span
            xmin, xmax = 0.0, 1.0
        else:
            offs = sorted(float(c) / float(a0) for _, _, c in lines)
            lo, hi = offs[0], offs[-1]
            span = (hi - lo) or 1.0
            xmin, xmax = lo - 0.35 * span, hi + 0.35 * span
            ymin, ymax = 0.0, 1.0
        dx, dy = xmax - xmin, ymax - ymin

    styles = _parallel_colors([(a, b) for a, b, _ in lines])
    cv.saveState()
    path = cv.beginPath()
    path.rect(x0, y0, w, h)
    cv.clipPath(path, stroke=0, fill=0)
    cv.setLineWidth(lw)
    cv.setLineCap(1)
    for (a, b, c), (col, dashed) in zip(lines, styles):
        # Substitute x = xmin + dx*u, y = ymin + dy*v into a*x + b*y = c.
        A = float(a) * dx
        B = float(b) * dy
        C = float(c) - float(a) * xmin - float(b) * ymin
        seg = _clip_line(A, B, C)
        if seg is None:
            continue
        (u1, v1), (u2, v2) = seg
        cv.setStrokeColor(col)
        cv.setDash([2.2, 1.6] if dashed else [])
        cv.line(x0 + u1 * w, y0 + v1 * h, x0 + u2 * w, y0 + v2 * h)
    cv.setDash([])
    cv.setFillColor(INK)
    cv.setStrokeColor(BG_TILE)
    cv.setLineWidth(0.35)
    for (px, py), inc in V.items():
        if len(inc) >= 3:
            u = (float(px) - xmin) / dx
            v = (float(py) - ymin) / dy
            r = dot_r * (1.0 + 0.15 * min(len(inc) - 3, 4))
            cv.circle(x0 + u * w, y0 + v * h, r, stroke=1, fill=1)
    cv.restoreState()


def _to_sweep(struct):
    """Turn (blocks, seqs) into a sequence of adjacent-wire reversal events."""
    blocks, seqs = struct
    n = len(seqs)
    ptr = [0] * n
    events = []
    while True:
        ready = []
        seen = set()
        for i in range(n):
            if ptr[i] < len(seqs[i]):
                v = seqs[i][ptr[i]]
                if v not in seen and all(ptr[j] < len(seqs[j]) and seqs[j][ptr[j]] == v for j in v):
                    seen.add(v)
                    ready.append(v)
        if not ready:
            break
        # Fire non-overlapping ready events simultaneously into the same layer.
        events.append(sorted(ready))
        for v in ready:
            for j in v:
                ptr[j] += 1
    assert all(ptr[i] == len(seqs[i]) for i in range(n))
    return events


def _draw_wiring_in_box(cv, x0, y0, w, h, struct, lw=0.6, dot_r=1.35):
    """Draw a pseudoline arrangement as a layered wiring diagram."""
    blocks, seqs = struct
    n = len(seqs)
    layers = _to_sweep(struct)
    k = len(layers)
    block_of = [bi for bi, s in enumerate(blocks) for _ in range(s)]
    shared = {bi for bi, s in enumerate(blocks) if s >= 2}
    shared_idx = {bi: i for i, bi in enumerate(sorted(shared))}

    # Track polylines for each wire in normalized (u, v) in [0, 1]^2.
    order = list(range(n))
    wire_pts = [[(0.04, 0.90 - 0.80 * pos / (n - 1))] for pos in range(n)]
    dots = []
    step_w = 0.92 / (k + 0.2) if k else 0.92

    for li, layer in enumerate(layers):
        u_mid = 0.04 + (li + 0.6) * step_w
        u_l = u_mid - 0.22 * step_w
        u_r = u_mid + 0.22 * step_w
        # Process crossings from the current wire order.
        revs = []
        for v in layer:
            pos = sorted(order.index(j) for j in v)
            p, q = pos[0], pos[-1]
            assert pos == list(range(p, q + 1))
            revs.append((p, q, v))
        for p, q, v in revs:
            v_mid = 0.90 - 0.80 * ((p + q) / 2.0) / (n - 1)
            for idx in range(p, q + 1):
                wid = order[idx]
                v_cur = 0.90 - 0.80 * idx / (n - 1)
                wire_pts[wid].append((u_l, v_cur))
                wire_pts[wid].append((u_mid, v_mid))
            if len(v) >= 3:
                dots.append((u_mid, v_mid, len(v)))
        for p, q, _ in revs:
            order[p:q + 1] = order[p:q + 1][::-1]
        for p, q, _ in revs:
            for idx in range(p, q + 1):
                wid = order[idx]
                v_new = 0.90 - 0.80 * idx / (n - 1)
                wire_pts[wid].append((u_r, v_new))

    for pos, wid in enumerate(order):
        wire_pts[wid].append((0.96, 0.90 - 0.80 * pos / (n - 1)))

    cv.saveState()
    path = cv.beginPath()
    path.rect(x0, y0, w, h)
    cv.clipPath(path, stroke=0, fill=0)
    cv.setLineWidth(lw)
    cv.setLineJoin(1)
    cv.setLineCap(1)
    for wid, pts in enumerate(wire_pts):
        bi = block_of[wid]
        if bi in shared_idx:
            si = shared_idx[bi]
            cv.setStrokeColor(PALETTE[si % len(PALETTE)])
            cv.setDash([2.0, 1.5] if si >= len(PALETTE) else [])
        else:
            cv.setStrokeColor(INK)
            cv.setDash([])
        p = cv.beginPath()
        p.moveTo(x0 + pts[0][0] * w, y0 + pts[0][1] * h)
        for u, v in pts[1:]:
            p.lineTo(x0 + u * w, y0 + v * h)
        cv.drawPath(p, stroke=1, fill=0)
    cv.setDash([])
    cv.setFillColor(INK)
    cv.setStrokeColor(BG_TILE)
    cv.setLineWidth(0.3)
    for u, v, mult in dots:
        r = dot_r * (1.0 + 0.14 * min(mult - 3, 4))
        cv.circle(x0 + u * w, y0 + v * h, r, stroke=1, fill=1)
    cv.restoreState()


def _region_count(struct):
    blocks, seqs = struct
    n = len(seqs)
    verts = {v for sq in seqs for v in sq}
    return 1 + n + sum(len(v) - 1 for v in verts)


def _mult_points_proj(struct):
    blocks, seqs = struct
    verts = {v for sq in seqs for v in sq}
    # A parallel class of size s means s affine lines + the line at infinity meet (multiplicity s + 1).
    return sum(1 for v in verts if len(v) >= 3) + sum(1 for s in blocks if s >= 2)


def _sqrt5_affine_lines():
    """Return list of (struct, lines_float, proj_idx) for all 5 affine types over Q(sqrt(5))."""
    a = (math.sqrt(5.0) - 1.0) / 2.0
    b = a * a
    hom = [
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 1.0), (a, b, 1.0),
        (a, b, b), (1.0, b, 1.0), (a, 0.0, 1.0), (0.0, a - b, a - 1.0),
    ]
    # Exact canonical records for the 5 affine types from sqrt5_family.bin.
    s5_rec = next(iter(unpack((N8 / "sqrt5_family.bin").read_bytes())))
    want = sorted({enc(m) for m in Sphere(dec(s5_rec)).family()})

    def float_lines_for_inf(j):
        lj = hom[j]
        # Build invertible 3x3 matrix P with last row lj.
        piv = max(range(3), key=lambda t: abs(lj[t]))
        rows = [tuple(float(t == u) for t in range(3)) for u in range(3) if u != piv] + [lj]
        # Invert 3x3 matrix.
        (r0, r1, r2) = rows
        det = (r0[0] * (r1[1] * r2[2] - r1[2] * r2[1])
               - r0[1] * (r1[0] * r2[2] - r1[2] * r2[0])
               + r0[2] * (r1[0] * r2[1] - r1[1] * r2[0]))
        inv = [
            [(r1[1] * r2[2] - r1[2] * r2[1]) / det, (r0[2] * r2[1] - r0[1] * r2[2]) / det, (r0[1] * r1[2] - r0[2] * r1[1]) / det],
            [(r1[2] * r2[0] - r1[0] * r2[2]) / det, (r0[0] * r2[2] - r0[2] * r2[0]) / det, (r0[2] * r1[0] - r0[0] * r1[2]) / det],
            [(r1[0] * r2[1] - r1[1] * r2[0]) / det, (r0[1] * r2[0] - r0[0] * r2[1]) / det, (r0[0] * r1[1] - r0[1] * r1[0]) / det],
        ]
        out = []
        for idx, l in enumerate(hom):
            if idx == j:
                continue
            x = sum(l[u] * inv[u][0] for u in range(3))
            y = sum(l[u] * inv[u][1] for u in range(3))
            z = sum(l[u] * inv[u][2] for u in range(3))
            out.append((x, y, -z))  # a*x + b*y = c
        return out

    # Match each of the 9 projective choices to its exact canonical record.
    from arrangements import canon
    found = {}
    for j in range(9):
        fl = float_lines_for_inf(j)
        # Reconstruct combinatorial structure using float tolerances (safe: Q(sqrt5) is well separated).
        t = 0
        while any(abs(x * t + y) < 1e-6 for x, y, _ in fl):
            t += 1
        m = [-x / (x * t + y) for x, y, _ in fl]
        q = [c / (x * t + y) for x, y, c in fl]
        # Cluster equal slopes and intercepts with tolerance 1e-7.
        def cluster_key(vals):
            reps = []
            out = []
            for val in vals:
                hit = next((k for k, r in enumerate(reps) if abs(val - r) < 1e-7), None)
                if hit is None:
                    hit = len(reps)
                    reps.append(val)
                out.append((hit, reps[hit]))
            return out
        mc = cluster_key(m)
        m_reps = {k: v for k, v in mc}
        m_rank = {v: i for i, v in enumerate(sorted(m_reps.values()))}
        m_idx = [m_rank[v] for _, v in mc]
        order = sorted(range(8), key=lambda i: (m_idx[i], -q[i]))
        lab = [0] * 8
        for pos, i in enumerate(order):
            lab[i] = pos
        blocks = []
        prev = None
        for i in order:
            if m_idx[i] == prev:
                blocks[-1] += 1
            else:
                blocks.append(1)
                prev = m_idx[i]
        seqs = [None] * 8
        for i in range(8):
            pts = []
            for k in range(8):
                if m_idx[k] != m_idx[i]:
                    xv = (q[k] - q[i]) / (m[i] - m[k])
                    pts.append((xv, lab[k]))
            pts.sort()
            groups = []
            for xv, lk in pts:
                if groups and abs(xv - groups[-1][0]) < 1e-7:
                    groups[-1][1].append(lk)
                else:
                    groups.append([xv, [lk]])
            seqs[lab[i]] = tuple(tuple(sorted(g[1] + [lab[i]])) for g in groups)
        rec = enc(canon((tuple(blocks), tuple(seqs))))
        if rec not in found:
            found[rec] = (dec(rec), fl, j)
    assert sorted(found) == want, f"sqrt5 float match failed: {len(found)} vs {len(want)}"
    return [found[r] for r in want]


def _float_vertices(lines):
    pts = []
    n = len(lines)
    for i in range(n):
        a1, b1, c1 = lines[i]
        for j in range(i + 1, n):
            a2, b2, c2 = lines[j]
            det = a1 * b2 - a2 * b1
            if abs(det) > 1e-9:
                x = (c1 * b2 - c2 * b1) / det
                y = (a1 * c2 - a2 * c1) / det
                hit = next((g for g in pts if math.hypot(x - g[0], y - g[1]) < 1e-6), None)
                if hit is None:
                    pts.append([x, y, {i, j}])
                else:
                    hit[2].add(i)
                    hit[2].add(j)
    return [(p[0], p[1], len(p[2])) for p in pts]


def _draw_float_lines_in_box(cv, x0, y0, w, h, lines, lw=0.95, dot_r=2.3):
    V = _float_vertices(lines)
    xs = [p[0] for p in V]
    ys = [p[1] for p in V]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    dx, dy = xmax - xmin, ymax - ymin
    xmin -= 0.16 * dx
    xmax += 0.16 * dx
    ymin -= 0.16 * dy
    ymax += 0.16 * dy
    dx, dy = xmax - xmin, ymax - ymin

    # Cluster slopes for coloring parallel classes.
    dirs = []
    for a, b, _ in lines:
        if abs(b) < 1e-9:
            dirs.append((1, 0.0))
        else:
            dirs.append((0, a / b))
    reps = []
    grp = []
    for d in dirs:
        hit = next((k for k, r in enumerate(reps) if d[0] == r[0] and abs(d[1] - r[1]) < 1e-6), None)
        if hit is None:
            hit = len(reps)
            reps.append(d)
        grp.append(hit)
    cnt = Counter(grp)
    shared = sorted([k for k, c in cnt.items() if c >= 2])
    smap = {k: i for i, k in enumerate(shared)}

    cv.saveState()
    path = cv.beginPath()
    path.rect(x0, y0, w, h)
    cv.clipPath(path, stroke=0, fill=0)
    cv.setLineWidth(lw)
    cv.setLineCap(1)
    for (a, b, c), g in zip(lines, grp):
        A = a * dx
        B = b * dy
        C = c - a * xmin - b * ymin
        seg = _clip_line(A, B, C)
        if seg is None:
            continue
        (u1, v1), (u2, v2) = seg
        if g in smap:
            i = smap[g]
            cv.setStrokeColor(PALETTE[i % len(PALETTE)])
            cv.setDash([3.0, 2.0] if i >= len(PALETTE) else [])
        else:
            cv.setStrokeColor(INK)
            cv.setDash([])
        cv.line(x0 + u1 * w, y0 + v1 * h, x0 + u2 * w, y0 + v2 * h)
    cv.setDash([])
    cv.setFillColor(INK)
    cv.setStrokeColor(BG_TILE)
    cv.setLineWidth(0.5)
    for px, py, mult in V:
        if mult >= 3:
            u = (px - xmin) / dx
            v = (py - ymin) / dy
            r = dot_r * (1.0 + 0.16 * min(mult - 3, 4))
            cv.circle(x0 + u * w, y0 + v * h, r, stroke=1, fill=1)
    cv.restoreState()


def _header(cv, title, right_note, page_num):
    cv.setFont("Helvetica-Bold", 10)
    cv.setFillColor(INK)
    cv.drawString(MARGIN, PH - MARGIN + 12, title)
    cv.setFont("Helvetica", 8)
    cv.setFillColor(MUTED)
    cv.drawRightString(PW - MARGIN, PH - MARGIN + 12, right_note)
    cv.setStrokeColor(RULE)
    cv.setLineWidth(0.5)
    cv.line(MARGIN, PH - MARGIN + 6, PW - MARGIN, PH - MARGIN + 6)
    cv.drawCentredString(PW / 2, MARGIN - 20, str(page_num))


def _tile_frame(cv, x, y, w, h, left_lbl, right_lbl, font_sz=5.6):
    cv.setStrokeColor(BORDER_TILE)
    cv.setFillColor(BG_TILE)
    cv.setLineWidth(0.4)
    cv.rect(x, y, w, h, stroke=1, fill=1)
    cv.setStrokeColor(RULE)
    cv.setLineWidth(0.3)
    cv.line(x, y + 10, x + w, y + 10)
    cv.setFont("Helvetica", font_sz)
    cv.setFillColor(MUTED)
    cv.drawString(x + 2.5, y + 3.0, left_lbl)
    cv.drawRightString(x + w - 2.5, y + 3.0, right_lbl)


def build(out_path: Path):
    # Load level 0..7 metadata (draw 0..6, summarize 0..7).
    levels = {}
    for n in range(8):
        rows = json.loads((LE7 / f"level_{n}.json").read_text())
        levels[n] = rows

    # Load n = 8 non-stretchable family representatives and final polynomials.
    fp = json.loads((N8 / "final_polynomials.json").read_text())
    ns_reps = list(unpack((N8 / "nonstretch_274.bin").read_bytes()))
    ns_items = []
    for r in ns_reps:
        st = dec(r)
        info = fp[r.hex()]
        ineq_n = len(info["certificate"]["ineq"])
        n_mem = len(info["members"])
        mp = _mult_points_proj(st)
        ns_items.append((mp, -n_mem, ineq_n, r, st))
    ns_items.sort(key=lambda t: (t[0], t[1], t[2], t[3]))

    # Precompute page counts for table of contents.
    n05_count = sum(len(levels[n]) for n in range(6))  # 64
    n6_count = len(levels[6])                          # 791
    n6_per_page = 64                                   # 8 x 8
    n6_pages = math.ceil(n6_count / n6_per_page)       # 13
    ns_per_page = 42                                   # 6 x 7
    ns_pages = math.ceil(len(ns_items) / ns_per_page)  # 7

    p_n05 = 2
    p_n6 = p_n05 + 1
    p_s5 = p_n6 + n6_pages
    p_ns = p_s5 + 1
    total_pages = p_ns + ns_pages - 1

    cv = canvas.Canvas(str(out_path), pagesize=letter)
    cv.setTitle("Atlas of Affine Line Arrangements")
    cv.setAuthor("Shankar Sivarajan")

    # ---- Page 1: Cover & Summary ----
    y = PH - 82
    cv.setFont("Helvetica-Bold", 20)
    cv.setFillColor(INK)
    cv.drawString(MARGIN, y, "Atlas of Affine Line Arrangements")
    y -= 20
    cv.setFont("Helvetica", 10.5)
    cv.setFillColor(MUTED)
    cv.drawString(MARGIN, y, "Companion to \"The number of arrangements of eight lines in the affine plane\" by Shankar Sivarajan")
    y -= 14
    cv.setStrokeColor(INK)
    cv.setLineWidth(1.0)
    cv.line(MARGIN, y, PW - MARGIN, y)

    # Counts summary table
    y -= 28
    cv.setFont("Helvetica-Bold", 11)
    cv.setFillColor(INK)
    cv.drawString(MARGIN, y, "Summary of counts")
    y -= 18
    cols_x = [MARGIN, MARGIN + 50, MARGIN + 135, MARGIN + 230, MARGIN + 330, MARGIN + 425]
    headers = ["n", "Pseudolines", "Straight lines", "General pos.*", "Non-stretch.", "Families"]
    cv.setFont("Helvetica-Bold", 8.5)
    cv.setFillColor(MUTED)
    for cx, hd in zip(cols_x, headers):
        if hd == "n":
            cv.drawString(cx, y, hd)
        else:
            cv.drawRightString(cx + 68, y, hd)
    y -= 5
    cv.setStrokeColor(RULE)
    cv.setLineWidth(0.6)
    cv.line(MARGIN, y, PW - MARGIN, y)
    cv.setFont("Helvetica", 9)
    cv.setFillColor(INK)
    for n in range(9):
        y -= 14
        if n < 8:
            tot = f"{len(levels[n]):,}"
            sl = tot
            gp = f"{A090338[n]:,}"
            ns = "0"
            fam = "—"
        else:
            tot = "4,134,940"
            sl = "4,132,609"
            gp = "—"
            ns = "2,331"
            fam = "461,054"
        row = [str(n), tot, sl, gp, ns, fam]
        for cx, val in zip(cols_x, row):
            if cx == MARGIN:
                cv.drawString(cx, y, val)
            else:
                cv.drawRightString(cx + 68, y, val)
    y -= 12
    cv.setFont("Helvetica", 7.8)
    cv.setFillColor(MUTED)
    cv.drawString(MARGIN, y, "*General position = no parallel lines and no three lines through a point (OEIS A090338). For n = 8, 4,132,604 types have rational")
    y -= 10
    cv.drawString(MARGIN, y, "coordinates and 5 require Q(sqrt(5)). All 37,830 integer realizations for n = 7 are stored in data/le7/level_7.json.")

    # Region count table for n = 0..7
    y -= 28
    cv.setFont("Helvetica-Bold", 11)
    cv.setFillColor(INK)
    cv.drawString(MARGIN, y, "Contents")
    y -= 18
    toc = [
        ("Section 1.  All arrangements of n = 0, ..., 5 lines (64 types, exact straight lines)", f"p. {p_n05}"),
        ("Section 2.  All arrangements of n = 6 lines (791 types, exact straight lines)", f"pp. {p_n6}–{p_n6 + n6_pages - 1}"),
        ("Section 3.  The Q(sqrt(5)) family for n = 8 (5 types, exact straight lines)", f"p. {p_s5}"),
        ("Section 4.  The 274 non-stretchable families for n = 8 (1 representative per family, wiring diagrams)", f"pp. {p_ns}–{total_pages}"),
    ]
    cv.setFont("Helvetica", 9.5)
    for label, pg in toc:
        cv.setFillColor(INK)
        cv.drawString(MARGIN + 6, y, label)
        cv.setFillColor(MUTED)
        cv.drawRightString(PW - MARGIN, y, pg)
        y -= 16

    # Legend
    y -= 20
    cv.setFont("Helvetica-Bold", 11)
    cv.setFillColor(INK)
    cv.drawString(MARGIN, y, "Visual legend")
    y -= 18
    leg_items = [
        (INK, False, False, "Line with a unique slope (black)"),
        (PALETTE[0], False, False, "Parallel family 1 (blue), 2 (orange), 3 (teal), 4 (violet)"),
        (PALETTE[0], True, False, "5th+ parallel family (dashed)"),
        (INK, False, True, "Intersection point on three or more lines (larger dot = higher multiplicity)"),
    ]
    cv.setFont("Helvetica", 8.8)
    for col, dashed, is_dot, desc in leg_items:
        if is_dot:
            cv.setFillColor(INK)
            cv.circle(MARGIN + 18, y + 3, 2.8, stroke=0, fill=1)
        elif desc.startswith("Parallel"):
            for k in range(4):
                cv.setStrokeColor(PALETTE[k])
                cv.setLineWidth(1.2)
                cv.setDash([])
                cv.line(MARGIN + 2 + k * 9, y + 1, MARGIN + 8 + k * 9, y + 1)
                cv.line(MARGIN + 2 + k * 9, y + 5, MARGIN + 8 + k * 9, y + 5)
        else:
            cv.setStrokeColor(col)
            cv.setLineWidth(1.2)
            cv.setDash([3, 2] if dashed else [])
            cv.line(MARGIN + 4, y + 3, MARGIN + 32, y + 3)
            cv.setDash([])
        cv.setFillColor(INK)
        cv.drawString(MARGIN + 44, y, desc)
        y -= 16

    # Regions distribution summary for n = 0..7
    y -= 20
    cv.setFont("Helvetica-Bold", 11)
    cv.setFillColor(INK)
    cv.drawString(MARGIN, y, "Number of regions for n = 0, ..., 7")
    y -= 16
    cv.setFont("Helvetica", 8.2)
    cv.setFillColor(MUTED)
    for n in range(8):
        rc = Counter(_region_count((tuple(r["key"][0]), tuple(tuple(tuple(v) for v in sq) for sq in r["key"][1])))
                     for r in levels[n])
        lo, hi = min(rc), max(rc)
        mode_r, mode_c = rc.most_common(1)[0]
        rng = f"{lo} region" if lo == hi == 1 else f"{lo} to {hi} regions"
        rw = "region" if mode_r == 1 else "regions"
        tw_lbl = "type" if mode_c == 1 else "types"
        cv.setFillColor(INK)
        cv.drawString(MARGIN + 4, y, f"n = {n}:")
        cv.setFillColor(MUTED)
        cv.drawString(MARGIN + 36, y, f"{rng}  (mode: {mode_r} {rw}, {mode_c:,} {tw_lbl})")
        y -= 12.5

    # Footer note on page 1
    cv.setFont("Helvetica", 7.8)
    cv.setFillColor(MUTED)
    cv.drawString(MARGIN, MARGIN + 8, "Generated directly from data/le7/ and data/n8/ by src/make_atlas.py.  Affine views use anisotropic scaling to keep every crossing visible.")
    cv.drawCentredString(PW / 2, MARGIN - 20, "1")
    cv.showPage()

    # ---- Page 2: All arrangements for n = 0..5 (64 types, 8 x 8) ----
    items05 = []
    for n in range(6):
        for k, row in enumerate(levels[n], 1):
            st = (tuple(row["key"][0]), tuple(tuple(tuple(v) for v in sq) for sq in row["key"][1]))
            items05.append((f"{n}.{k}", f"r={_region_count(st)}", [tuple(l) for l in row["lines"]]))
    assert len(items05) == 64
    _header(cv, "Section 1.  All arrangements of n = 0, ..., 5 lines", "64 types  (r = regions)", p_n05)
    gw, gh = PW - 2 * MARGIN, PH - 2 * MARGIN - 12
    cols, rows_g = 8, 8
    gap = 4.5
    tw = (gw - (cols - 1) * gap) / cols
    th = (gh - (rows_g - 1) * gap) / rows_g
    for idx, (lbl, rlbl, lines) in enumerate(items05):
        r, c = divmod(idx, cols)
        x = MARGIN + c * (tw + gap)
        y = PH - MARGIN - 4 - (r + 1) * th - r * gap
        _tile_frame(cv, x, y, tw, th, lbl, rlbl)
        _draw_lines_in_box(cv, x + 2, y + 11.5, tw - 4, th - 13.5, lines, lw=0.65, dot_r=1.5)
    cv.showPage()

    # ---- Pages 3..15: All arrangements for n = 6 (791 types, 8 x 8 per page) ----
    for pi in range(n6_pages):
        start = pi * n6_per_page
        chunk = levels[6][start:start + n6_per_page]
        pnum = p_n6 + pi
        _header(cv, "Section 2.  All arrangements of n = 6 lines",
                f"Types 6.{start + 1}–6.{start + len(chunk)} of {n6_count}", pnum)
        for idx, row in enumerate(chunk):
            r, c = divmod(idx, cols)
            x = MARGIN + c * (tw + gap)
            y = PH - MARGIN - 4 - (r + 1) * th - r * gap
            st = (tuple(row["key"][0]), tuple(tuple(tuple(v) for v in sq) for sq in row["key"][1]))
            _tile_frame(cv, x, y, tw, th, f"6.{start + idx + 1}", f"r={_region_count(st)}")
            _draw_lines_in_box(cv, x + 2, y + 11.5, tw - 4, th - 13.5,
                               [tuple(l) for l in row["lines"]], lw=0.55, dot_r=1.35)
        cv.showPage()

    # ---- Section 3: Q(sqrt(5)) family (5 affine types) ----
    s5_items = _sqrt5_affine_lines()
    _header(cv, "Section 3.  The Q(sqrt(5)) family for n = 8",
            "5 affine types (one projective family; exact straight lines)", p_s5)
    cv.setFont("Helvetica", 8.8)
    cv.setFillColor(MUTED)
    cv.drawString(MARGIN, PH - MARGIN - 16,
                  "Configuration (2) of Lemma 4.2 with a = (sqrt(5) - 1)/2 and b = a^2, sending each orbit representative line to infinity.")
    # Arrange 3 on top row, 2 centered on bottom row.
    bw = (gw - 2 * 14) / 3
    bh = bw + 26
    positions = [
        (MARGIN, PH - MARGIN - 42 - bh),
        (MARGIN + bw + 14, PH - MARGIN - 42 - bh),
        (MARGIN + 2 * (bw + 14), PH - MARGIN - 42 - bh),
        (MARGIN + (gw - 2 * bw - 14) / 2, PH - MARGIN - 64 - 2 * bh),
        (MARGIN + (gw - 2 * bw - 14) / 2 + bw + 14, PH - MARGIN - 64 - 2 * bh),
    ]
    for i, ((st, fl, j), (x, y)) in enumerate(zip(s5_items, positions), 1):
        blk = ",".join(str(s) for s in st[0])
        _tile_frame(cv, x, y, bw, bh, f"8.sqrt5.{i}  (inf = v{j}, slopes [{blk}])", f"r={_region_count(st)}", font_sz=7.2)
        cv.setStrokeColor(RULE)
        cv.line(x, y + 10, x + bw, y + 10)
        _draw_float_lines_in_box(cv, x + 4, y + 14, bw - 8, bh - 18, fl, lw=0.95, dot_r=2.5)
    cv.showPage()

    # ---- Section 4: 274 non-stretchable families (wiring diagrams, 6 x 7 per page) ----
    cols_ns, rows_ns = 6, 7
    gap_ns = 5.0
    tw_ns = (gw - (cols_ns - 1) * gap_ns) / cols_ns
    th_ns = (gh - (rows_ns - 1) * gap_ns) / rows_ns
    for pi in range(ns_pages):
        start = pi * ns_per_page
        chunk = ns_items[start:start + ns_per_page]
        pnum = p_ns + pi
        _header(cv, "Section 4.  The 274 non-stretchable families for n = 8",
                f"Families {start + 1}–{start + len(chunk)} of 274  (mp=proj. mult. pts, c=types, bfp=ineqs)", pnum)
        for idx, (mp, neg_nmem, ineq_n, _, st) in enumerate(chunk):
            r, c = divmod(idx, cols_ns)
            x = MARGIN + c * (tw_ns + gap_ns)
            y = PH - MARGIN - 4 - (r + 1) * th_ns - r * gap_ns
            fam_no = start + idx + 1
            _tile_frame(cv, x, y, tw_ns, th_ns, f"F{fam_no}  (mp={mp})", f"c={-neg_nmem}  bfp={ineq_n}", font_sz=5.4)
            _draw_wiring_in_box(cv, x + 2, y + 11.5, tw_ns - 4, th_ns - 13.5, st, lw=0.58, dot_r=1.35)
        cv.showPage()

    cv.save()
    print(f"Wrote {out_path} ({total_pages} pages, {out_path.stat().st_size / 1024:.0f} KB)")


def build_n7(out_path: Path):
    """Build a standalone vector PDF of all 37,830 types for n = 7."""
    rows7 = json.loads((LE7 / "level_7.json").read_text())
    cols, rows_g = 10, 12
    per_page = cols * rows_g  # 120
    n_pages = math.ceil(len(rows7) / per_page)  # 316

    cv = canvas.Canvas(str(out_path), pagesize=letter)
    cv.setTitle("Atlas of Affine Line Arrangements (n = 7)")
    cv.setAuthor("Shankar Sivarajan")

    # Page 1: cover & summary
    y = PH - 82
    cv.setFont("Helvetica-Bold", 20)
    cv.setFillColor(INK)
    cv.drawString(MARGIN, y, "Atlas of Affine Line Arrangements: n = 7")
    y -= 20
    cv.setFont("Helvetica", 10.5)
    cv.setFillColor(MUTED)
    cv.drawString(MARGIN, y, "All 37,830 combinatorial types of seven lines in the affine plane (exact straight lines)")
    y -= 14
    cv.setStrokeColor(INK)
    cv.setLineWidth(1.0)
    cv.line(MARGIN, y, PW - MARGIN, y)

    y -= 28
    cv.setFont("Helvetica", 9.5)
    cv.setFillColor(INK)
    cv.drawString(MARGIN, y, f"Source: data/le7/level_7.json  ({len(rows7):,} types, {n_pages} grid pages, {per_page} types per page).")
    y -= 16
    cv.setFillColor(MUTED)
    cv.drawString(MARGIN, y, "922 types are in general position (OEIS A090338). Affine views use anisotropic scaling to keep every crossing visible.")

    rc = Counter(
        _region_count((tuple(r["key"][0]), tuple(tuple(tuple(v) for v in sq) for sq in r["key"][1])))
        for r in rows7
    )
    y -= 28
    cv.setFont("Helvetica-Bold", 11)
    cv.setFillColor(INK)
    cv.drawString(MARGIN, y, "Counts by number of regions")
    y -= 16
    cv.setFont("Helvetica", 8.5)
    for k in sorted(rc):
        cv.setFillColor(INK)
        cv.drawString(MARGIN + 4, y, f"{k:2d} regions:")
        cv.setFillColor(MUTED)
        cv.drawRightString(MARGIN + 100, y, f"{rc[k]:,}")
        y -= 12.5

    cv.setFont("Helvetica", 7.8)
    cv.setFillColor(MUTED)
    cv.drawString(MARGIN, MARGIN + 8, "Generated directly from data/le7/level_7.json by src/make_atlas.py --n7.")
    cv.drawCentredString(PW / 2, MARGIN - 20, "1")
    cv.showPage()

    gw, gh = PW - 2 * MARGIN, PH - 2 * MARGIN - 12
    gap = 3.0
    tw = (gw - (cols - 1) * gap) / cols
    th = (gh - (rows_g - 1) * gap) / rows_g
    for pi in range(n_pages):
        start = pi * per_page
        chunk = rows7[start:start + per_page]
        _header(cv, "Arrangements of n = 7 lines",
                f"Types 7.{start + 1:,}–7.{start + len(chunk):,} of {len(rows7):,}", pi + 2)
        for idx, row in enumerate(chunk):
            r, c = divmod(idx, cols)
            x = MARGIN + c * (tw + gap)
            y = PH - MARGIN - 4 - (r + 1) * th - r * gap
            st = (tuple(row["key"][0]), tuple(tuple(tuple(v) for v in sq) for sq in row["key"][1]))
            _tile_frame(cv, x, y, tw, th, f"7.{start + idx + 1}", f"r={_region_count(st)}", font_sz=4.6)
            _draw_lines_in_box(cv, x + 1.5, y + 10.8, tw - 3.0, th - 12.3,
                               [tuple(l) for l in row["lines"]], lw=0.45, dot_r=1.05)
        cv.showPage()

    cv.save()
    print(f"Wrote {out_path} ({n_pages + 1} pages, {out_path.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build vector PDF atlas of affine line arrangements.")
    ap.add_argument("--n7", action="store_true", help="build standalone PDF of all 37,830 types for n = 7")
    ap.add_argument("out", nargs="?", help="output PDF path")
    args = ap.parse_args()
    default_name = "atlas_n7.pdf" if args.n7 else "atlas.pdf"
    out = Path(args.out) if args.out else ROOT / "gallery" / default_name
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.n7:
        build_n7(out)
    else:
        build(out)
