"""Connectivity proofs from log-convexity plus walls (pure sign computations).

Sign tables may contain STAR = 'this bracket is not constrained'.

Triangle step (logconv.py): for a triangle x, y, z all conditions except a few leftover
brackets cut out a convex set C in log-coordinates (an open convex subset of an affine space V).

Wall step.  Let A be a connected open subset of V and f the bracket of a leftover triple
T = (p, q, r), non-zero in the table.  If f restricted to V has non-zero differential wherever
it vanishes in A, then Z = A n {f = 0} is a smooth hypersurface, and if Z is connected or empty
then A n {f > 0} is connected or empty: A minus Z has at most two components, one on each side
of Z, and f has opposite signs on the two sides.

The differential condition is guaranteed by `mobile`: some point p of T lies on at most one
line of the table (the zero brackets containing p all sit on one line l), so p can be moved
alone, freely or along l, without leaving V; f is linear in p, and non-constant along l because
some point of l is off the line qr.

With leftovers T1..Tk on one triangle:  A_0 = C,  A_j = A_{j-1} n {f_j has its sign}.  A_j is
connected or empty if A_{j-1} is and Z_j = A_{j-1} n {f_j = 0} is; Z_j is the realization space
of the table with T_j = 0 and T_{j+1..k} = STAR, handled recursively.

Every statement is 'connected or empty', so tables that are not realizable do no harm.

This module is the search; prove_rest.py drives it, certcheck.py checks its output independently.
"""
from itertools import combinations, permutations


N = 9
STAR = 7
MAXLEFT = 5
BUDGET = 3000           # tables examined per family
TRIPLES = list(combinations(range(N), 3))


_PERM3 = [((0, 1, 2), 1), ((1, 2, 0), 1), ((2, 0, 1), 1), ((0, 2, 1), -1), ((2, 1, 0), -1), ((1, 0, 2), -1)]


def _coords(sg, tri):
    """Coordinate signs of every point when the triangle is moved to e1, e2, e3, and the variable
    index of every non-zero coordinate of a point off the triangle."""
    x, y, z = tri
    c = sg[x][y][z]
    co, var = {}, {}
    for p in range(N):
        if p in tri:
            co[p] = tuple(1 if p == v else 0 for v in tri)
        else:
            co[p] = (sg[p][y][z] * c, sg[x][p][z] * c, sg[x][y][p] * c)
            for i in range(3):
                if co[p][i]:
                    var[(p, i)] = len(var)
    return c, co, var


def _monomials(t, co, var):
    """The non-zero monomials of det(t) in the coordinates: list of (sign, exponent vector)."""
    out = []
    for perm, par in _PERM3:
        sgn = par
        vec = [0] * len(var)
        for row, col in zip(t, perm):
            v = co[row][col]
            if v == 0:
                sgn = 0
                break
            sgn *= v
            if (row, col) in var:
                vec[var[(row, col)]] = 1
        if sgn:
            out.append((sgn, tuple(vec)))
    return out


class _Span:
    """Row space of integer vectors over Q, in reduced echelon form; reduce() gives a canonical
    representative of a vector modulo the span."""

    def __init__(self):
        self.rows = []                                      # (pivot, row), row[pivot] == 1

    def reduce(self, vec):
        if not self.rows:
            return vec
        v = list(vec)
        for piv, row in self.rows:
            f = v[piv]
            if f:
                for i, r in enumerate(row):
                    if r:
                        v[i] -= f * r
        return tuple(v)

    def add(self, vec):
        from fractions import Fraction
        v = [Fraction(x) for x in self.reduce(vec)]
        piv = next((i for i, x in enumerate(v) if x), None)
        if piv is None:
            return False
        v = [x / v[piv] for x in v]
        self.rows = [(q, tuple(a - row[piv] * b for a, b in zip(row, v))) for q, row in self.rows]
        self.rows.append((piv, tuple(v)))
        return True


def _classes(mons, span):
    """Monomials that agree wherever the equations of span hold are added up: (#positive, #negative, classes)."""
    acc = {}
    for sgn, vec in mons:
        k = span.reduce(vec)
        acc[k] = acc.get(k, 0) + sgn
    acc = {k: v for k, v in acc.items() if v}
    return sum(1 for v in acc.values() if v > 0), sum(1 for v in acc.values() if v < 0), acc


def closure(sg, tri):
    """(known, leftover) for a table that may contain STAR; None if the triangle is unusable.

    With the triangle at e1, e2, e3 every bracket is a signed sum of monomials in the absolute
    values of the coordinates.  A zero bracket with two monomials of opposite sign is a LINEAR
    equation between the logarithms; monomials that such equations make equal are added up
    before a bracket is classified (so degenerate configurations lose most of their monomials).
    A non-zero bracket is convex in the logarithms if at most one class of monomials has the
    required sign, or none has the other sign.
    """
    if sg[tri[0]][tri[1]][tri[2]] in (0, STAR):
        return None
    ts = set(tri)
    stars = {t for t in TRIPLES if sg[t[0]][t[1]][t[2]] == STAR}
    if any(len(ts & set(t)) >= 2 for t in stars):
        return None                                         # a coordinate sign would be unknown
    c, co, var = _coords(sg, tri)
    known = {t for t in TRIPLES if len(ts & set(t)) >= 2}
    span = _Span()
    mons = {}
    pend = []
    for t in TRIPLES:
        if t in stars or t in known:
            continue
        m = _monomials(t, co, var)
        mons[t] = m
        if len(ts & set(t)) == 1:
            known.add(t)                                    # two monomials: sign forced, or linear
            if sg[t[0]][t[1]][t[2]] == 0 and len(m) == 2 and m[0][0] != m[1][0]:
                span.add(tuple(a - b for a, b in zip(m[0][1], m[1][1])))
        else:
            pend.append(t)
    changed = True
    while changed and pend:
        changed = False
        rest = []
        for t in pend:
            v = sg[t[0]][t[1]][t[2]]
            pos, neg, acc = _classes(mons[t], span)
            if v == 0:
                if pos == 0 or neg == 0:
                    known.add(t)                            # identically zero, or impossible
                    changed = True
                elif pos == 1 and neg == 1:
                    known.add(t)                            # linear
                    changed = True
                    (k1, v1), (k2, v2) = acc.items()
                    if v1 == -v2:
                        span.add(tuple(a - b for a, b in zip(k1, k2)))
                elif any(sg[w][t[0]][t[1]] == 0 and sg[w][t[0]][t[2]] == 0 for w in tri):
                    known.add(t)                            # the line passes through a triangle point
                    changed = True
                else:
                    rest.append(t)
            else:
                h, o = (pos, neg) if v * c > 0 else (neg, pos)
                if h <= 1 or o == 0:
                    known.add(t)
                    changed = True
                else:
                    rest.append(t)
        pend = rest
    todo = pend
    if todo:
        K = [[[True] * N for _ in range(N)] for _ in range(N)]         # settled (or a repeated index)
        for a, b, c in TRIPLES:
            if (a, b, c) not in known:
                K[a][b][c] = K[a][c][b] = K[b][a][c] = K[b][c][a] = K[c][a][b] = K[c][b][a] = False
        base = [t for t in TRIPLES if t in known and sg[t[0]][t[1]][t[2]] != 0]
    changed = True
    while changed and todo:
        changed = False
        rest = []
        for t in todo:
            if sg[t[0]][t[1]][t[2]] != 0 and _forced(sg, t, K, base):
                known.add(t)
                base.append(t)
                a, b, c = t
                K[a][b][c] = K[a][c][b] = K[b][a][c] = K[b][c][a] = K[c][a][b] = K[c][b][a] = True
                changed = True
            else:
                rest.append(t)
        todo = rest
    return known, todo


def _forced(sg, t, K, base):
    """Is the sign of the bracket t forced by settled brackets through
    [a b c][V s u] = [V b c][a s u] + [a V c][b s u] + [a b V][c s u]  (terms of one sign, not all zero)?"""
    for V, s, u in ((t[0], t[1], t[2]), (t[1], t[2], t[0]), (t[2], t[0], t[1])):
        KV, sV = K[V], sg[V]
        for a, b, c in base:
            if not (KV[b][c] and K[a][s][u] and KV[a][c] and K[b][s][u] and KV[a][b] and K[c][s][u]):
                continue
            t1 = sV[b][c] * sg[a][s][u]
            t2 = sg[a][V][c] * sg[b][s][u]
            t3 = sg[a][b][V] * sg[c][s][u]
            if (t1 or t2 or t3) and ((t1 >= 0 and t2 >= 0 and t3 >= 0) or (t1 <= 0 and t2 <= 0 and t3 <= 0)):
                return True
    return False


def _two_term(p1, p2):
    """Sign of p1 + p2 when it is determined by the signs alone, else None (0 if both vanish)."""
    if p1 * p2 < 0:
        return None
    return p1 or p2


def chart_sign(sg, ch):
    """Sign of det(n1, n2, n3) for the normals n_i = a_i x b_i of the three lines of the chart,
    when the bracket signs determine it and it is not zero; else None.

    n1 . (n2 x n3) = [a2 b2 b3][a1 b1 a3] - [a2 b2 a3][a1 b1 b3], and the same with the lines
    permuted cyclically; n2 x n3 can also be expanded on the points of line 2."""
    for i in range(3):
        (a1, b1), (a2, b2), (a3, b3) = ch[i], ch[(i + 1) % 3], ch[(i + 2) % 3]
        for v in (_two_term(sg[a2][b2][b3] * sg[a1][b1][a3], -sg[a2][b2][a3] * sg[a1][b1][b3]),
                  _two_term(-sg[a3][b3][b2] * sg[a1][b1][a2], sg[a3][b3][a2] * sg[a1][b1][b2])):
            if v:
                return v
    return None


def _classify_lines(sg, ch):
    """Classification in the chart whose coordinate lines are three spanned lines
    ch = ((a1, b1), (a2, b2), (a3, b3)):  u_p = ([p a1 b1], [p a2 b2], [p a3 b3]).

    The signs of the coordinates are bracket signs, det(u_p, u_q, u_r) = det(n1, n2, n3) [p q r],
    and every bracket is classified as in closure().  Returns None if the chart is unusable, else
    a dict with the settled brackets, the pending ones, the variables, the monomials, the span of
    the equations used to merge monomials and the list of all linear equations."""
    co, var = {}, {}
    for p in range(N):
        co[p] = tuple(sg[p][a][b] for a, b in ch)
        if STAR in co[p]:
            return None
        for i in range(3):
            if co[p][i]:
                var[(p, i)] = len(var)
    c = chart_sign(sg, ch)
    if c is None:
        return None
    known = set()
    span = _Span()
    linear = []
    mons = {}
    pend = []
    for t in TRIPLES:
        if sg[t[0]][t[1]][t[2]] != STAR:
            mons[t] = _monomials(t, co, var)
            pend.append(t)
    changed = True
    while changed and pend:
        changed = False
        rest = []
        for t in pend:
            v = sg[t[0]][t[1]][t[2]]
            pos, neg, acc = _classes(mons[t], span)
            ok = False
            if v == 0:
                if pos == 0 or neg == 0:
                    ok = True
                elif pos == 1 and neg == 1:
                    ok = True
                    (k1, v1), (k2, v2) = acc.items()
                    linear.append(tuple(x - y for x, y in zip(k1, k2)))
                    if v1 == -v2:
                        span.add(linear[-1])
            else:
                h, o = (pos, neg) if v * c > 0 else (neg, pos)
                ok = h <= 1 or o == 0
            if ok:
                known.add(t)
                changed = True
            else:
                rest.append(t)
        pend = rest
    return dict(known=known, pend=pend, var=var, mons=mons, span=span, linear=linear)


def closure_lines(sg, ch):
    """(known, leftover) in a chart of three spanned lines; None if the chart is unusable."""
    d = _classify_lines(sg, ch)
    if d is None:
        return None
    return d["known"], _force(sg, d["known"], d["pend"])


def sides(chart):
    """A chart as three lines: a triangle x, y, z stands for its sides yz, zx, xy."""
    if isinstance(chart[0], int):
        x, y, z = chart
        return ((y, z), (z, x), (x, y))
    return tuple(tuple(l) for l in chart)


def monotone(sg, chart, T):
    """A direction w in logarithmic coordinates, tangent to all linear equations of the chart,
    along which the bracket T is strictly increasing:  every class of monomials c exp(mu . x)
    of T has c (mu . w) >= 0, and one of them > 0.  Returned as [[p, i, w_pi], ...] with integer
    entries, or None.  (A linear program in floating point; the result is verified exactly.)"""
    from fractions import Fraction
    d = _classify_lines(sg, sides(chart))
    if d is None or T not in d["mons"]:
        return None
    nv = len(d["var"])
    _, _, acc = _classes(d["mons"][T], d["span"])
    rows = [[Fraction(x) * (1 if cf > 0 else -1) for x in k] for k, cf in acc.items()]
    if not rows or nv == 0:
        return None
    try:
        import numpy as np
        from scipy.optimize import linprog
    except ImportError:
        return None
    m = len(rows)

    def lp(eqs, need):
        A_ub = [[-float(x) for x in r] + [1.0 if j == i else 0.0 for j in range(m)] for i, r in enumerate(rows)]
        A_eq = [[float(x) for x in e] + [0.0] * m for e in eqs]
        res = linprog([0.0] * nv + [-1.0] * m, A_ub=A_ub, b_ub=[0.0] * m, A_eq=A_eq or None,
                      b_eq=[0.0] * len(A_eq) if A_eq else None,
                      bounds=[(-50, 50)] * nv + [((1, 1) if i in need else (0, 1)) for i in range(m)])
        return res.x if res.status == 0 else None
    x = lp(d["linear"], ())
    if x is None or sum(x[nv:]) < 0.5:
        return None
    strict = [i for i in range(m) if x[nv + i] > 0.5]
    tight = [i for i in range(m) if i not in strict]
    eqs = [list(e) for e in d["linear"]] + [rows[i] for i in tight]
    x = lp(eqs, set(strict))
    if x is None:
        return None
    # exact: project the floating-point direction onto the rational solution space of the equations
    span = _Span()
    for e in eqs:
        span.add(tuple(e))
    piv = {q for q, _ in span.rows}
    for den in (1, 2, 4, 12, 60, 720):
        w = [Fraction(0)] * nv
        for i in range(nv):
            if i not in piv:
                w[i] = Fraction(round(float(x[i]) * den), den)
        for q, row in span.rows:                            # pivot variables are determined by the free ones
            w[q] = -sum(row[i] * w[i] for i in range(nv) if i != q)
        vals = [sum(a * b for a, b in zip(r, w)) for r in rows]
        if all(sum(a * b for a, b in zip(e, w)) == 0 for e in d["linear"]) and all(v >= 0 for v in vals) and any(v > 0 for v in vals):
            import math
            mult = 1
            for f in w:
                mult = mult * f.denominator // math.gcd(mult, f.denominator)
            inv = {i: k for k, i in d["var"].items()}
            return [[inv[i][0], inv[i][1], int(w[i] * mult)] for i in range(nv) if w[i]]
    return None


def _force(sg, known, todo):
    """Add to known the non-zero brackets forced by the three-term identity; return the rest."""
    if todo:
        K = [[[True] * N for _ in range(N)] for _ in range(N)]         # settled (or a repeated index)
        for a, b, c in TRIPLES:
            if (a, b, c) not in known:
                K[a][b][c] = K[a][c][b] = K[b][a][c] = K[b][c][a] = K[c][a][b] = K[c][b][a] = False
        base = [t for t in TRIPLES if t in known and sg[t[0]][t[1]][t[2]] in (1, -1)]
    changed = True
    while changed and todo:
        changed = False
        rest = []
        for t in todo:
            if sg[t[0]][t[1]][t[2]] in (1, -1) and _forced(sg, t, K, base):
                known.add(t)
                base.append(t)
                a, b, c = t
                K[a][b][c] = K[a][c][b] = K[b][a][c] = K[b][c][a] = K[c][a][b] = K[c][b][a] = True
                changed = True
            else:
                rest.append(t)
        todo = rest
    return todo


def line_charts(sg):
    """Charts whose coordinate lines are lines of the table with at least three points."""
    from connect import _flats
    if any(STAR in row for plane in sg for row in plane):
        tab = [[[0 if v == STAR else v for v in row] for row in plane] for plane in sg]
    else:
        tab = sg
    fl = [(x, y) for x, y, pts in _flats(tab, list(range(N))) if len(pts) >= 3 and
          all(sg[x][y][q] == 0 for q in pts if q not in (x, y))]
    return [ch for ch in combinations(fl, 3)]


def mobile(sg, T):
    """Can some point of T be moved alone, with the bracket of T changing to first order?"""
    for p in T:
        q, r = [x for x in T if x != p]
        others = [a for a in range(N) if a != p]
        L = {a for a, b in permutations(others, 2) if sg[p][a][b] == 0}
        if not L:
            return True
        if any(sg[p][a][b] != 0 for a, b in combinations(sorted(L), 2)):
            continue                                        # p on two lines (or an inconsistent table)
        if any(sg[a][q][r] not in (0, STAR) for a in L):
            return True
    return False


def with_values(sg, assign):
    out = [[row[:] for row in plane] for plane in sg]
    for T, val in assign:
        for a, b, c in permutations(T):
            if val in (0, STAR):
                out[a][b][c] = val
            else:
                raise ValueError(val)
    return out


UNPROVEN = None            # set of family keys (bytes) not yet proven connected; None = no lookup


def lookup(sg):
    """For a table without STAR: a certificate if its realization space is already known to be
    connected or empty.  'empty': the table is not the chirotope of any arrangement.  'known':
    its projective family is not in UNPROVEN (so it is non-realizable, or proven connected)."""
    import famkey
    k = famkey.family_key(sg)
    if k is None or (ALLFAM is not None and k not in ALLFAM):
        return ["empty"]
    if k in (NONREAL or ()):
        return ["empty"]
    if k not in UNPROVEN:
        return ["known", k.hex()]
    return None


NONREAL = None             # family keys known to have no straight-line realization
ALLFAM = None              # every family key of the enumeration (pseudoline arrangements); None = not checked


def set_sign(sg, T, v):
    """Copy of the table with the bracket of the sorted triple T set to v (0, +1, -1 or STAR)."""
    out = [[row[:] for row in plane] for plane in sg]
    for a, b, c in permutations(T):
        if v in (0, STAR):
            out[a][b][c] = v
        else:
            inv = (a > b) + (a > c) + (b > c)
            out[a][b][c] = v if inv % 2 == 0 else -v
    return out


def glue(sg):
    """Gluing rule for a table with unconstrained brackets U1..Um.

    Its realization space is the union of the spaces of the 3^m tables obtained by giving each
    U the value +, 0 or -.  Each of those is empty (not an arrangement, or a non-stretchable
    family) or already known to be connected.  Two non-empty pieces that differ only in one U,
    with value 0 in one and + or - in the other, touch: at a point of the 0-piece a mobile
    point of U can be moved alone so that the bracket becomes positive or negative while every
    other condition is kept.  If the pieces form a connected graph under 'touch', the union is
    connected.  Returns a certificate or None.
    """
    import famkey
    from itertools import product
    stars = [t for t in TRIPLES if sg[t[0]][t[1]][t[2]] == STAR]
    pieces = {}
    for vals in product((1, 0, -1), repeat=len(stars)):
        tab = sg
        for U, v in zip(stars, vals):
            tab = set_sign(tab, U, v)
        k = famkey.family_key(tab)
        if k is None or k in NONREAL or (ALLFAM is not None and k not in ALLFAM):
            continue
        if k in UNPROVEN:
            return None
        pieces[vals] = (tab, k.hex())
    if len(pieces) > 1:
        comp = {v: v for v in pieces}

        def find(v):
            while comp[v] != v:
                v = comp[v]
            return v
        for v, (tab, _) in pieces.items():
            for j, U in enumerate(stars):
                if v[j] == 0:
                    continue
                w = v[:j] + (0,) + v[j + 1:]
                if w in pieces and mobile(tab, U):
                    comp[find(v)] = find(w)
        if len({find(v) for v in pieces}) > 1:
            return None
    return ["glue", [list(U) for U in stars], [[list(v), k] for v, (_, k) in sorted(pieces.items())]]


LINE_CHARTS = True


def _plain(chart):
    return list(chart) if isinstance(chart[0], int) else [list(l) for l in chart]


def _search(sg, walls, memo, charts):
    cands = []
    zero_cands = []
    res = None
    for tri in charts:
        cl = closure(sg, tri) if isinstance(tri[0], int) else closure_lines(sg, tri)
        if cl is None:
            continue
        todo = cl[1]
        if not todo:
            res = ["convex", _plain(tri)]
            break
        if len(todo) == 1 and sg[todo[0][0]][todo[0][1]][todo[0][2]] == 0:
            zero_cands.append((tri, todo[0]))
            continue
        if len(todo) <= MAXLEFT and all(sg[t[0]][t[1]][t[2]] != 0 for t in todo):
            wit = {t: None if mobile(sg, t) else monotone(sg, tri, t) for t in todo}
            if all(mobile(sg, t) or wit[t] is not None for t in todo):
                cands.append((len(todo), tri, todo, wit))
    if res is None and walls > 0:
        # one leftover equation f = 0 on the convex set C of the triangle: look at its two sides
        seen = set()
        for tri, T in zero_cands:
            if T in seen:
                continue
            seen.add(T)
            plus, minus = set_sign(sg, T, 1), set_sign(sg, T, -1)
            cp = conn(plus, walls - 1, memo, False)
            cm = conn(minus, walls - 1, memo, False) if cp is not None else None
            if cp is None or cm is None:
                continue
            if mobile(plus, T):
                res = ["zero", _plain(tri), list(T), cp, cm]      # f changes sign at each of its zeros in C
                break
            w = monotone(sg, tri, T)
            if w is not None:
                res = ["zero", _plain(tri), list(T), cp, cm, w]   # f is increasing along w
                break
    if res is None and walls > 0:
        cands.sort(key=lambda x: (x[0], str(x[1])))
        tried = set()
        for k, tri, todo, wit in cands:
            if k > walls:
                break
            for order in permutations(todo):
                if order in tried:
                    continue
                tried.add(order)
                subs = []
                wits = []
                budget = walls - k
                ok = True
                for j, T in enumerate(order):
                    if mobile(with_values(sg, [(U, STAR) for U in order[j + 1:]]), T):
                        wits.append(None)                   # the witness bracket holds on the wall
                    elif wit[T] is not None:
                        wits.append(wit[T])                 # the bracket is increasing along a direction
                    else:
                        ok = False
                        break
                    sub = conn(with_values(sg, [(T, 0)] + [(U, STAR) for U in order[j + 1:]]), budget, memo, False)
                    if sub is None:
                        ok = False
                        break
                    subs.append(sub)
                if ok:
                    res = ["walls", _plain(tri), [list(t) for t in order], subs] + ([wits] if any(wits) else [])
                    break
            if res is not None:
                break
    return res


def conn(sg, walls, memo, root=True):
    """Certificate that the realization space of the table is connected or empty, or None."""
    key = tuple(sg[a][b][c] for a, b, c in TRIPLES)
    hit = memo.get(key)
    if hit is not None and (hit[1] is not None or hit[0] >= walls):
        return hit[1]
    import famkey
    if not famkey.separated(sg):
        memo[key] = (walls, None)                           # two points could coincide: no rule applies
        return None
    if UNPROVEN is not None and not root and STAR not in key:
        res = lookup(sg)
        if res is not None:
            memo[key] = (walls, res)
            return res
    if UNPROVEN is not None and NONREAL is not None and STAR in key:
        res = glue(sg)
        if res is not None:
            memo[key] = (walls, res)
            return res
    memo["#"] = memo.get("#", 0) + 1                        # tables examined: bounds time and memory
    if memo["#"] > BUDGET:
        return None
    res = _search(sg, walls, memo, TRIPLES)
    if res is None and LINE_CHARTS:
        res = _search(sg, walls, memo, line_charts(sg))
    memo[key] = (walls, res)
    return res
