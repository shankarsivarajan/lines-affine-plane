"""Checks of the enumeration that do not rely on any known count.

Usage: python verify.py [NMAX=7]

A. Mass count.  Enumerate sweep structures for *every* ordering of the
   parallel families (and, for small n, without the commuting-move pruning).
   Each unlabelled class must then appear exactly 4c/|stabiliser| times, where
   c is its number of directions and the stabiliser is the set of frames that
   map the canonical structure to itself.

B. Second canonical form.  From exact coordinates, build the arrangement as a
   map on the sphere (plane plus one point at infinity): darts, rotation at
   each vertex from exact angle comparisons, and a rooted-traversal code
   minimised over roots at infinity and both orientations.  It shares no code
   with canon().  Over many realizations, "same sweep code" and "same map
   code" must be the same equivalence relation.  Euler's formula is checked
   on every map as a guard on the construction itself.

C. Deletion closure.  Removing any line from a class must give a class of the
   previous level.
"""
from __future__ import annotations

import json
import random
import sys
import time
from fractions import Fraction
from functools import cmp_to_key
from math import gcd
from multiprocessing import Pool
from pathlib import Path

from arrangements import (_compositions, _flipx, _rot, canon, extensions, norm_line, structure,
                          vertices, wiring_classes)

from levels7 import load_levels

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# A. mass count
# --------------------------------------------------------------------------


def raw_structures(args):
    """All sweep structures for one ordered composition, without canon()."""
    comp, prune = args
    n = sum(comp)
    block_of = [k for k, s in enumerate(comp) for _ in range(s)]
    order = list(range(n))
    seqs = [[] for _ in range(n)]
    out = set()
    words = 0

    def dfs(last_p):
        nonlocal words
        any_move = False
        for p in range(n - 1):
            q = p
            while q < n - 1 and block_of[order[q]] < block_of[order[q + 1]]:
                q += 1
                any_move = True
                if prune and q < last_p:
                    continue
                seg = order[p:q + 1]
                v = tuple(sorted(seg))
                for x in seg:
                    seqs[x].append(v)
                order[p:q + 1] = seg[::-1]
                dfs(p)
                order[p:q + 1] = seg
                for x in seg:
                    seqs[x].pop()
        if not any_move:
            words += 1
            out.add((comp, tuple(tuple(s) for s in seqs)))

    dfs(-1)
    return out, words


def stabiliser(key):
    c = len(key[0])
    cur, k = key, 0
    for _ in range(2 * c):
        k += (cur == key) + (_flipx(*cur) == key)
        cur = _rot(*cur)
    return k


def mass_check(n, pool, prune):
    t = time.time()
    raw = set()
    words = 0
    for part, w in pool.imap_unordered(raw_structures, [(c, prune) for c in _compositions(n)]):
        raw |= part
        words += w
    classes = {}
    for st in raw:
        k = canon(st)
        classes[k] = classes.get(k, 0) + 1
    bad = 0
    for k, cnt in classes.items():
        c = len(k[0])
        if c and cnt * stabiliser(k) != 4 * c:
            bad += 1
    ref = wiring_classes(n)
    ok = bad == 0 and set(classes) == ref
    sym = sum(1 for k in classes if len(k[0]) and stabiliser(k) > 1)
    print(f"A  n={n}: {words} words ({'pruned' if prune else 'unpruned'}), {len(raw)} framed structures, "
          f"{len(classes)} classes, {sym} with a nontrivial symmetry, orbit sizes wrong for {bad} "
          f"-> {'OK' if ok else 'FAIL'}  [{time.time() - t:.0f}s]", flush=True)
    return ok


# --------------------------------------------------------------------------
# B. map on the sphere
# --------------------------------------------------------------------------


def _half(v):
    return 0 if (v[1] > 0 or (v[1] == 0 and v[0] > 0)) else 1


def _cmp_dir(u, v):
    hu, hv = _half(u), _half(v)
    if hu != hv:
        return -1 if hu < hv else 1
    cr = u[0] * v[1] - u[1] * v[0]
    return -1 if cr > 0 else (1 if cr < 0 else 0)


def sphere_map(lines):
    """Return (sigma, alpha, at_infinity, n_vertices) on darts 0..2E-1."""
    n = len(lines)
    V = vertices(lines)
    on_line = [[] for _ in range(n)]
    for p, inc in V.items():
        for i in inc:
            a, b, _ = lines[i]
            on_line[i].append((b * p[0] - a * p[1], p))   # parameter along direction (b, -a)
    dart = {}
    alpha = []
    at_inf = []
    stars = {}          # finite vertex -> [(direction, dart)]
    inf_star = []       # [(direction, offset, dart)]
    for i in range(n):
        a, b, c = lines[i]
        d = (b, -a)
        c = Fraction(c, gcd(a, b))      # parallel lines need offsets on a common scale
        pts = [p for _, p in sorted(on_line[i])]
        k = len(pts)
        for e in range(k + 1):          # edge e joins stop e and stop e+1 of [inf-, pts..., inf+]
            lo, hi = len(alpha), len(alpha) + 1
            alpha += [hi, lo]
            at_inf += [e == 0, e == k]
            if e == 0:
                inf_star.append(((-d[0], -d[1]), -c, lo))
            else:
                stars.setdefault(pts[e - 1], []).append((d, lo))
            if e == k:
                inf_star.append((d, c, hi))
            else:
                stars.setdefault(pts[e], []).append(((-d[0], -d[1]), hi))
    sigma = [None] * len(alpha)
    for star in stars.values():
        star.sort(key=cmp_to_key(lambda s, t: _cmp_dir(s[0], t[0])))
        for j, (_, x) in enumerate(star):
            sigma[x] = star[(j + 1) % len(star)][1]

    def cmp_inf(s, t):
        r = _cmp_dir(s[0], t[0])
        return r if r else (-1 if s[1] < t[1] else (1 if s[1] > t[1] else 0))

    inf_star.sort(key=cmp_to_key(cmp_inf))
    inf_star.reverse()                  # seen from the sphere, infinity is circled the other way
    for j, (_, _, x) in enumerate(inf_star):
        sigma[x] = inf_star[(j + 1) % len(inf_star)][2]
    return sigma, alpha, at_inf, len(stars) + (1 if n else 0)


def _faces(sigma, alpha):
    seen = [False] * len(sigma)
    f = 0
    for x in range(len(sigma)):
        if not seen[x]:
            f += 1
            y = x
            while not seen[y]:
                seen[y] = True
                y = sigma[alpha[y]]
    return f


def map_code(lines):
    """Canonical code of the sphere map; also asserts Euler's formula."""
    n = len(lines)
    if n == 0:
        return ()
    sigma, alpha, at_inf, nv = sphere_map(lines)
    nd = len(sigma)
    faces = _faces(sigma, alpha)
    assert nv - nd // 2 + faces == 2, "Euler characteristic is not 2"
    V = vertices(lines)
    assert faces == 1 + n + sum(len(inc) - 1 for inc in V.values()), "face count != region count"
    inv = [0] * nd
    for x, y in enumerate(sigma):
        inv[y] = x
    best = None
    for perm in (sigma, inv):
        for root in range(nd):
            if not at_inf[root]:
                continue
            num = {root: 0}
            queue = [root]
            code = []
            i = 0
            while i < len(queue):
                x = queue[i]
                i += 1
                row = []
                for y in (perm[x], alpha[x]):
                    if y not in num:
                        num[y] = len(queue)
                        queue.append(y)
                    row.append(num[y])
                row.append(1 if at_inf[x] else 0)
                code.append(tuple(row))
            code = tuple(code)
            if best is None or code < best:
                best = code
    return best


def _random_affine(lines, rng):
    while True:
        p, q, r, s = (rng.randint(-5, 5) for _ in range(4))
        if p * s - q * r:
            break
    e, f = rng.randint(-3, 3), rng.randint(-3, 3)
    out = [norm_line(a * p + b * r, a * q + b * s, c - a * e - b * f) for a, b, c in lines]
    rng.shuffle(out)
    return out


def _pair_worker(lines):
    lines = [tuple(l) for l in lines]
    return canon(structure(lines)), map_code(lines)


def _ext_worker(lines):
    out = set()
    for new in extensions(lines):
        cand = lines + [new]
        out.add((canon(structure(cand)), map_code(cand)))
    return out


def bijection(pairs, label):
    k2m, m2k = {}, {}
    split = merged = 0
    for k, m in pairs:
        if k2m.setdefault(k, m) != m:
            merged += 1                 # canon() says equal, the map says different
        if m2k.setdefault(m, k) != k:
            split += 1                  # the map says equal, canon() says different
    ok = split == 0 and merged == 0
    print(f"B  {label}: {len(k2m)} sweep codes, {len(m2k)} map codes, "
          f"conflicts {merged}+{split} -> {'OK' if ok else 'FAIL'}", flush=True)
    return ok, len(k2m)


def map_check(nmax, pool):
    ok = True
    rng = random.Random(7)
    levels = load_levels()
    for n in range(nmax + 1):
        t = time.time()
        samples = []
        for row in json.loads((HERE.parent / "data" / "le7" / f"level_{n}.json").read_text()):
            samples.append([tuple(l) for l in row["lines"]])
        for reals in levels.get(n, {}).values():
            for _, lines in reals:
                samples.append(lines)
                samples.append(_random_affine(lines, rng))
        pairs = set(pool.imap_unordered(_pair_worker, samples, chunksize=64))
        good, classes = bijection(pairs, f"n={n}, {len(samples)} stored/transformed realizations")
        ok &= good and classes == len(wiring_classes(n)) if n < 7 else good
        if 1 <= n <= 6:
            # every one-line extension of every stored (n-1)-line realization
            parents = [lines for reals in levels[n - 1].values() for _, lines in reals]
            pairs = set()
            cands = 0
            for part in pool.imap_unordered(_ext_worker, parents, chunksize=1):
                pairs |= part
            good, _ = bijection(pairs, f"n={n}, all one-line extensions of {len(parents)} parents")
            ok &= good
        print(f"   [{time.time() - t:.0f}s]", flush=True)
    return ok


# --------------------------------------------------------------------------
# C. deletion closure
# --------------------------------------------------------------------------


def _delete_worker(lines):
    lines = [tuple(l) for l in lines]
    return {canon(structure(lines[:i] + lines[i + 1:])) for i in range(len(lines))}


def deletion_check(nmax, pool):
    ok = True
    prev = None
    for n in range(nmax + 1):
        rows = json.loads((HERE.parent / "data" / "le7" / f"level_{n}.json").read_text())
        keys = {(tuple(r["key"][0]), tuple(tuple(tuple(v) for v in sq) for sq in r["key"][1])) for r in rows}
        if prev is not None:
            got = set()
            for part in pool.imap_unordered(_delete_worker, [r["lines"] for r in rows], chunksize=64):
                got |= part
            good = got == prev          # closed, and every smaller class is a deletion of a larger one
            ok &= good
            print(f"C  n={n}: deletions give {len(got)} classes of {len(prev)} at n={n - 1} "
                  f"-> {'OK' if good else 'FAIL'}", flush=True)
        prev = keys
    return ok


def main(nmax=7):
    with Pool() as pool:
        ok = True
        for n in range(nmax + 1):
            if n <= 6:
                ok &= mass_check(n, pool, prune=False)
            ok &= mass_check(n, pool, prune=True)
        ok &= map_check(nmax, pool)
        ok &= deletion_check(nmax, pool)
    print("ALL CHECKS PASSED" if ok else "SOME CHECK FAILED")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
