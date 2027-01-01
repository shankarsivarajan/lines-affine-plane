"""Enumerate arrangements of n lines in the affine plane (OEIS A241600).

Two independent routes to the same canonical form:

1. ``wiring_classes(n)``  -- purely combinatorial.  Sweep the plane with a
   vertical line; the lines appear as wires, every vertex is a reversal of a
   block of adjacent wires.  This enumerates *pseudoline* arrangements, so it
   is exhaustive (an upper bound on the straight-line count).

2. ``geometric_classes(...)`` -- exact rational geometry.  Start from the empty
   arrangement and add one straight line at a time in every combinatorially
   distinct position.  Every class found comes with integer line coordinates,
   so it is a certified lower bound.

When the two sets coincide the count is proved (up to the identification of
combinatorial type with isotopy class, which holds for small n).

A *structure* is ``(blocks, seqs)`` in a frame where no line is vertical:
lines are labelled 0..n-1 by increasing slope, ties broken top-to-bottom;
``blocks`` are the sizes of the parallel classes in that order and ``seqs[i]``
lists, left to right, the vertices on line i (each a sorted tuple of the labels
of all lines through it).
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd

# --------------------------------------------------------------------------
# canonical form
# --------------------------------------------------------------------------


def _rot(blocks, seqs):
    """Rotate the frame until the steepest parallel class passes vertical."""
    n = len(seqs)
    s = blocks[-1]
    perm = [i + s for i in range(n - s)] + [s - 1 - j for j in range(s)]
    new = [None] * n
    for i in range(n):
        sq = tuple(tuple(sorted(perm[x] for x in v)) for v in seqs[i])
        if i >= n - s:
            sq = sq[::-1]
        new[perm[i]] = sq
    return blocks[-1:] + blocks[:-1], tuple(new)


def _flipx(blocks, seqs):
    """Mirror image x -> -x."""
    n = len(seqs)
    perm = [0] * n
    a = 0
    for s in blocks:
        for j in range(s):
            perm[a + j] = n - a - s + j
        a += s
    new = [None] * n
    for i in range(n):
        new[perm[i]] = tuple(tuple(sorted(perm[x] for x in v)) for v in seqs[i])[::-1]
    return blocks[::-1], tuple(new)


def canon(struct):
    """Minimum of the structure over all 4c frames (c = number of slopes)."""
    blocks, seqs = struct
    if not blocks:
        return struct
    c = len(blocks)
    # only frames whose block tuple is minimal can win; find that tuple first
    cands = []
    b = blocks
    for _ in range(c):
        cands.append(b)
        cands.append(b[::-1])
        b = b[-1:] + b[:-1]
    target = min(cands)
    best = None
    cur = struct
    for _ in range(2 * c):
        if cur[0] == target and (best is None or cur < best):
            best = cur
        if cur[0][::-1] == target:
            f = _flipx(*cur)
            if best is None or f < best:
                best = f
        cur = _rot(*cur)
    return best


# --------------------------------------------------------------------------
# route 1: wiring diagrams
# --------------------------------------------------------------------------


def _compositions(n):
    if n == 0:
        yield ()
        return
    for first in range(1, n + 1):
        for rest in _compositions(n - first):
            yield (first,) + rest


def _bracelet_min(comp):
    c = len(comp)
    alts = [comp]
    for k in range(c):
        r = comp[k:] + comp[:k]
        alts.append(r)
        alts.append(r[::-1])
    return comp == min(alts)


def wiring_classes(n, stats=None):
    """All pseudoline arrangement classes of n lines, as canonical structures."""
    out = set()
    words = 0
    for comp in _compositions(n):
        if not _bracelet_min(comp):
            continue
        block_of = [k for k, s in enumerate(comp) for _ in range(s)]
        order = list(range(n))
        seqs = [[] for _ in range(n)]

        def dfs(last_p, last_q):
            nonlocal words
            any_move = False
            p = 0
            while p < n - 1:
                q = p
                while q < n - 1 and block_of[order[q]] < block_of[order[q + 1]]:
                    q += 1
                    any_move = True
                    # a move disjoint from the previous one must lie below it
                    if q < last_p:
                        continue
                    seg = order[p:q + 1]
                    v = tuple(sorted(seg))
                    for x in seg:
                        seqs[x].append(v)
                    order[p:q + 1] = seg[::-1]
                    dfs(p, q)
                    order[p:q + 1] = seg
                    for x in seg:
                        seqs[x].pop()
                p += 1
            if not any_move:
                words += 1
                out.add(canon((comp, tuple(tuple(s) for s in seqs))))

        dfs(-1, -1)
    if stats is not None:
        stats["words"] = words
    return out


# --------------------------------------------------------------------------
# geometry: lines are integer triples (a, b, c) meaning a*x + b*y = c
# --------------------------------------------------------------------------


def norm_line(a, b, c):
    """Primitive integer triple with a canonical sign."""
    a, b, c = Fraction(a), Fraction(b), Fraction(c)
    den = a.denominator * b.denominator * c.denominator
    a, b, c = int(a * den), int(b * den), int(c * den)
    g = gcd(gcd(a, b), c) or 1
    a, b, c = a // g, b // g, c // g
    if a < 0 or (a == 0 and b < 0):
        a, b, c = -a, -b, -c
    return a, b, c


def structure(lines, with_labels=False):
    """Combinatorial structure of an arrangement of distinct lines.

    With ``with_labels`` also return the label given to each input line.
    """
    n = len(lines)
    if n == 0:
        return ((), (), []) if with_labels else ((), ())
    t = 0  # shear x = x' + t*y' so that no line is vertical
    while any(a * t + b == 0 for a, b, _ in lines):
        t += 1
    m, q = [], []
    for a, b, c in lines:
        bb = a * t + b
        m.append(Fraction(-a, bb))
        q.append(Fraction(c, bb))
    order = sorted(range(n), key=lambda i: (m[i], -q[i]))
    lab = [0] * n
    for pos, i in enumerate(order):
        lab[i] = pos
    blocks = []
    prev = None
    for i in order:
        if m[i] == prev:
            blocks[-1] += 1
        else:
            blocks.append(1)
            prev = m[i]
    seqs = [None] * n
    for i in range(n):
        pts = {}
        for j in range(n):
            if m[j] != m[i]:
                x = (q[j] - q[i]) / (m[i] - m[j])
                pts.setdefault(x, []).append(lab[j])
        seqs[lab[i]] = tuple(tuple(sorted(pts[x] + [lab[i]])) for x in sorted(pts))
    if with_labels:
        return tuple(blocks), tuple(seqs), lab
    return tuple(blocks), tuple(seqs)


def vertices(lines):
    """Map each intersection point (x, y) to the sorted list of line indices."""
    pts = {}
    n = len(lines)
    for i in range(n):
        a1, b1, c1 = lines[i]
        for j in range(i + 1, n):
            a2, b2, c2 = lines[j]
            det = a1 * b2 - a2 * b1
            if det:
                p = (Fraction(c1 * b2 - c2 * b1, det), Fraction(a1 * c2 - a2 * c1, det))
                s = pts.setdefault(p, set())
                s.add(i)
                s.add(j)
    return {p: sorted(s) for p, s in pts.items()}


def _norm_dir(dx, dy):
    dx, dy = Fraction(dx), Fraction(dy)
    den = dx.denominator * dy.denominator
    dx, dy = int(dx * den), int(dy * den)
    g = gcd(dx, dy)
    dx, dy = dx // g, dy // g
    if dx < 0 or (dx == 0 and dy < 0):
        dx, dy = -dx, -dy
    return dx, dy


def _dir_key(d):
    return (1, 0) if d[0] == 0 else (0, Fraction(d[1], d[0]))


def extensions(lines):
    """Yield one new line for every combinatorial way of adding a line.

    The space of candidate lines is cut up by "passes through vertex v" and
    "is parallel to an existing line"; one representative is produced for each
    face of that subdivision (plus some harmless duplicates).
    """
    if not lines:
        yield (0, 1, 0)
        return
    existing = set(lines)
    V = list(vertices(lines))
    class_dirs = {_norm_dir(b, -a) for a, b, _ in lines}
    special = set(class_dirs)
    for i in range(len(V)):
        for j in range(i + 1, len(V)):
            special.add(_norm_dir(V[j][0] - V[i][0], V[j][1] - V[i][1]))
    special = sorted(special, key=_dir_key)
    if len(special) == 1:
        d = special[0]
        generic = [_norm_dir(-d[1], d[0])]
    else:
        generic = []
        k = len(special)
        for i in range(k):
            u = special[i]
            w = special[(i + 1) % k]
            if i == k - 1:
                w = (-w[0], -w[1])
            generic.append(_norm_dir(u[0] + w[0], u[1] + w[1]))

    def emit(d, offs, at_points, in_gaps):
        dx, dy = d
        offs = sorted(offs)
        if at_points:
            for c in offs:
                ln = norm_line(dy, -dx, c)
                if ln not in existing:
                    yield ln
        if in_gaps:
            if not offs:
                yield norm_line(dy, -dx, 0)
                return
            span = offs[-1] - offs[0]
            pad = span / (len(offs) - 1) if span else Fraction(1)
            cs = [offs[0] - pad] + [(offs[i] + offs[i + 1]) / 2 for i in range(len(offs) - 1)] + [offs[-1] + pad]
            for c in cs:
                yield norm_line(dy, -dx, c)

    for d in special:
        dx, dy = d
        offs = {dy * x - dx * y for x, y in V}
        is_class = d in class_dirs
        if is_class:
            for a, b, c in lines:
                if _norm_dir(b, -a) == d:
                    # rescale a*x + b*y = c to dy*x - dx*y = c'
                    offs.add(Fraction(c * dy, a) if a else Fraction(-c * dx, b))
        yield from emit(d, offs, True, is_class)
    for d in generic:
        dx, dy = d
        offs = {dy * x - dx * y for x, y in V}
        yield from emit(d, offs, True, True)


def delete_line(struct, l):
    """The structure with line l removed."""
    blocks, seqs = struct
    sh = lambda x: x if x < l else x - 1
    new = []
    for i, sq in enumerate(seqs):
        if i == l:
            continue
        out = []
        for v in sq:
            w = tuple(sh(x) for x in v if x != l)
            if len(w) >= 2:
                out.append(w)
        new.append(tuple(out))
    b = list(blocks)
    acc = 0
    for k, s in enumerate(b):
        if l < acc + s:
            b[k] -= 1
            break
        acc += s
    return tuple(x for x in b if x), tuple(new)
