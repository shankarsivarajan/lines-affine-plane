r"""Connectivity of realization spaces by one-line reduction.

Usage: python connect.py selftest
       python connect.py small                        (at most seven lines, from data/le7)
       python connect.py big WORKDIR OUT.bin [WORKERS=16]  (eight lines: WORKDIR/families.bin; writes the families without an anchor)

Setting.  An arrangement of n lines plus the line at infinity is a configuration
of n+1 vectors in R^3 (the dual points); its type is the chirotope chi.  The
realization space R(chi) is the set of vector configurations with those bracket
signs.  The affine classes are connected (up to mirror image) when R(chi) is.

Reduction lemma.  Let e be an element and v an "anchor": either another element
g, or the crossing point  v = [yzw] x - [xzw] y  of two spanned lines xy, zw.
Suppose that for every pair s,t of other elements the sign of [v s t] is forced
by the chirotope of the others, and that e has those same signs (up to one
global sign) wherever they are non-zero.  Then in EVERY realization of chi \ e
the cell of positions for e is non-empty: it contains points next to v.  The
cell is convex, so R(chi) -> R(chi \ e) is onto with connected fibres and local
sections, and R(chi) is connected whenever R(chi \ e) is.

"Forced" means: [v s t] = [yzw][xst] - [xzw][yst] = -[xyw][zst] + [xyz][wst]
= [xyt][zws] - [xys][zwt], and in one of the three forms both terms have the
same sign (or vanish).
"""
import sys
import time
from fractions import Fraction
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

from arrangements import canon, delete_line
from levels7 import load_levels
from bfp import chirotope

HERE = Path(__file__).resolve().parent


def sign_table(chi, N):
    """sg[a][b][c] for all orderings (0 when indices repeat)."""
    sg = [[[0] * N for _ in range(N)] for _ in range(N)]
    for (a, b, c), s in chi.items():
        sg[a][b][c] = sg[b][c][a] = sg[c][a][b] = s
        sg[a][c][b] = sg[c][b][a] = sg[b][a][c] = -s
    return sg


def _matches(D, tgt):
    """Is tgt = eps * D on the non-zero entries of D, for one global sign eps?"""
    eps = 0
    for d, t in zip(D, tgt):
        if d:
            if t == 0:
                return False
            if eps == 0:
                eps = d * t
            elif eps != d * t:
                return False
    return True


def anchor(sg, N, e):
    """An anchor for element e, or None.  ('pt', g) or ('x', x, y, z, w)."""
    oth = [i for i in range(N) if i != e]
    pairs = list(combinations(oth, 2))
    row_e = sg[e]
    tgt = [row_e[s][t] for s, t in pairs]
    for g in oth:
        rg = sg[g]
        if _matches([rg[s][t] for s, t in pairs], tgt):
            return ("pt", g)
    for (x, y), (z, w) in combinations(pairs, 2):
        if x == z or x == w or y == z or y == w:
            continue
        a, b = sg[y][z][w], sg[x][z][w]
        if a == 0 and b == 0:
            continue                                   # same spanned line
        c, d = -sg[x][y][w], sg[x][y][z]
        rx, ry, rz, rw = sg[x], sg[y], sg[z], sg[w]
        eps = 0
        ok = True
        for i, (s, t) in enumerate(pairs):
            p, q = a * rx[s][t], -b * ry[s][t]
            if p * q < 0:
                p, q = c * rz[s][t], d * rw[s][t]
                if p * q < 0:
                    p, q = rx[y][t] * rz[w][s], -rx[y][s] * rz[w][t]
                    if p * q < 0:
                        ok = False
                        break
            dv = p or q
            if dv == 0:
                on_xy = rx[s][t] == 0 and ry[s][t] == 0
                on_zw = rz[s][t] == 0 and rw[s][t] == 0
                if not (on_xy or on_zw):
                    ok = False                         # v lies on a third line: skip this anchor
                    break
                continue
            tv = tgt[i]
            if tv == 0:
                ok = False
                break
            if eps == 0:
                eps = dv * tv
            elif eps != dv * tv:
                ok = False
                break
        if ok:
            return ("x", x, y, z, w)
    return None


def reducible(key, proven_below):
    """Some line e with an anchor whose deletion is a proven class?"""
    n = len(key[1])
    if key[0] == (n,):
        return True                                    # all parallel: ordered points on a line
    sg = sign_table(chirotope(key), n + 1)
    for e in range(n):
        child = canon(delete_line(key, e))
        if child in proven_below and anchor(sg, n + 1, e) is not None:
            return True
    return False


# ---- self-test against exact geometry -------------------------------------

def _det(a, b, c):
    return (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]))


def selftest():
    levels = load_levels()
    sgn = lambda x: (x > 0) - (x < 0)
    checked = anchors = 0
    for n in (4, 5, 6, 7):
        items = list(levels[n].items())
        for key, reals in items[:: max(1, len(items) // 300)]:
            lines = reals[0][1]
            vec = [(Fraction(a), Fraction(b), Fraction(-c)) for a, b, c in lines] + [(Fraction(0), Fraction(0), Fraction(1))]
            N = n + 1
            chi = {t: sgn(_det(vec[t[0]], vec[t[1]], vec[t[2]])) for t in combinations(range(N), 3)}
            sg = sign_table(chi, N)
            for e in range(N):
                checked += 1
                an = anchor(sg, N, e)
                if an is None:
                    continue
                anchors += 1
                if an[0] == "pt":
                    v = vec[an[1]]
                else:
                    _, x, y, z, w = an
                    a, b = _det(vec[y], vec[z], vec[w]), _det(vec[x], vec[z], vec[w])
                    v = tuple(a * vec[x][i] - b * vec[y][i] for i in range(3))
                oth = [i for i in range(N) if i != e]
                eps = set()
                for s, t in combinations(oth, 2):
                    dv = sgn(_det(v, vec[s], vec[t]))
                    if dv:
                        eps.add(dv * sgn(_det(vec[e], vec[s], vec[t])))
                assert len(eps) <= 1 and 0 not in eps, (key, e, an)
    print(f"selftest: {checked} (arrangement, element) pairs, {anchors} anchors found, all geometrically consistent")


# ---- n <= 7 ----------------------------------------------------------------

def small(nmax=7):
    from projective import Sphere
    levels = load_levels()
    levels = {n: set(levels[n]) for n in levels}
    proven = {n: set(levels[n]) for n in (0, 1, 2)}
    for n in range(3, nmax + 1):
        t0 = time.time()
        keys = list(levels[n])
        direct = {k for k in keys if reducible(k, proven[n - 1])}
        done = set(direct)
        for k in keys:                                 # a family is settled by any one member
            if k not in done and any(m in direct for m in Sphere(k).family()):
                done.add(k)
        proven[n] = done
        print(f"n={n}: {len(keys)} classes, {len(direct)} reduced directly, {len(done) - len(direct)} via another line at infinity, "
              f"{len(keys) - len(done)} open  [{time.time() - t0:.0f}s]", flush=True)
    return proven


# ---- n = 8 ------------------------------------------------------------------

_P7 = None


def _init(p7):
    global _P7
    _P7 = p7


def _shard(blob):
    from projective import Sphere
    from store import dec, pack, unpack
    fams = members = 0
    open_ = []
    for rec in unpack(blob):
        fams += 1
        fam = set(Sphere(dec(rec)).family())
        members += len(fam)
        if not any(reducible(m, _P7) for m in fam):
            open_.append(rec)
    return fams, members, pack(open_)


def big(workdir, out, workers=16):
    from store import pack, unpack
    work = Path(workdir)
    t0 = time.time()
    p7 = small(7)[7]
    recs = list(unpack((work / "families.bin").read_bytes()))
    chunks = [pack(recs[i:i + 2000]) for i in range(0, len(recs), 2000)]
    fams = members = 0
    open_ = []
    with Pool(int(workers), initializer=_init, initargs=(p7,)) as pool:
        for i, (f, m, blob) in enumerate(pool.imap_unordered(_shard, chunks), 1):
            fams += f
            members += m
            open_.extend(unpack(blob))
            if i % 20 == 0 or i == len(chunks):
                print(f"  {fams} families, {len(open_)} without an anchor  [{time.time() - t0:.0f}s]", flush=True)
    Path(out).write_bytes(pack(sorted(open_)))
    print(f"{fams} families ({members} types); {fams - len(open_)} reduced, {len(open_)} without an anchor -> {out}")


# ---- lines spanned by the other points (used by logwall.line_charts) -------

def _flats(sg, oth):
    """Spanned lines of the points oth: list of (x, y, points) with x < y the first two points."""
    seen, out = set(), []
    for x, y in combinations(oth, 2):
        if (x, y) in seen:
            continue
        pts = [p for p in oth if p == x or p == y or sg[x][y][p] == 0]
        seen.update(combinations(pts, 2))
        out.append((x, y, pts))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    elif sys.argv[1] == "small":
        small()
    else:
        big(*sys.argv[2:])
