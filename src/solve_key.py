"""Realize a given combinatorial class directly.

Write the lines as y = m_i x + q_i.  Every condition of a class is bilinear:

  * three lines i, j, k through one point:
        q_i (m_j - m_k) + q_j (m_k - m_i) + q_k (m_i - m_j) = 0
  * on line i the crossing with j comes before the crossing with k:
        sgn * [ (q_k - q_j) m_i - (q_k - q_i) m_j + (q_j - q_i) m_k ] > 0

so for fixed slopes they are linear in the intercepts and vice versa.

``exact_from_slopes`` solves the intercepts exactly for given rational slopes
(exact null space, LP for an interior point, rounding, exact verification).
``solve_key`` tries random slopes.  ``solve_alt`` alternates the two linear
programs to climb to a feasible point first, then finishes exactly.
"""
from __future__ import annotations

import random
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from arrangements import canon, norm_line, structure


def nullspace(rows, n):
    """Exact basis of {q : rows q = 0} by Gauss-Jordan elimination."""
    M = [[Fraction(x) for x in r] for r in rows]
    pivots = []
    r = 0
    for col in range(n):
        if r == len(M):
            break
        piv = next((i for i in range(r, len(M)) if M[i][col]), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv = 1 / M[r][col]
        M[r] = [x * inv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][col]:
                f = M[i][col]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        pivots.append(col)
        r += 1
    basis = []
    for free in (c for c in range(n) if c not in pivots):
        v = [Fraction(0)] * n
        v[free] = Fraction(1)
        for i, pc in enumerate(pivots):
            v[pc] = -M[i][free]
        basis.append(v)
    return basis


class Problem:
    """Constraint lists of a class, in index form."""

    def __init__(self, key):
        self.key = key
        blocks, seqs = key
        self.n = n = len(seqs)
        self.c = len(blocks)
        self.block_of = [k for k, s in enumerate(blocks) for _ in range(s)]
        verts = sorted({v for sq in seqs for v in sq})
        self.triples = [(v[0], v[1], v[t]) for v in verts for t in range(2, len(v))]
        self.orders = []            # (i, j, k, sgn): on line i, crossing j before crossing k
        for i, sq in enumerate(seqs):
            for u, w in zip(sq, sq[1:]):
                j = next(x for x in u if x != i)
                k = next(x for x in w if x != i)
                sgn = (1 if j < i else -1) * (1 if k < i else -1)
                self.orders.append((i, j, k, sgn))
        self.same_block = [(i, i + 1) for i in range(n - 1) if self.block_of[i] == self.block_of[i + 1]]

    # ---- rows linear in q for fixed m (m indexed by line) ----
    def eq_q(self, m):
        rows = []
        for i, j, k in self.triples:
            r = [0] * self.n
            r[i], r[j], r[k] = m[j] - m[k], m[k] - m[i], m[i] - m[j]
            rows.append(r)
        return rows

    def ineq_q(self, m):
        rows = []
        for i, j, k, sgn in self.orders:
            r = [0] * self.n
            r[k] += sgn * (m[i] - m[j])
            r[j] += -sgn * (m[i] - m[k])
            r[i] += sgn * (m[j] - m[k])
            rows.append(r)
        for i, j in self.same_block:
            r = [0] * self.n
            r[i], r[j] = 1, -1
            rows.append(r)
        return rows

    # ---- rows linear in the block slopes for fixed q ----
    def eq_m(self, q):
        b = self.block_of
        rows = []
        for i, j, k in self.triples:
            r = [0.0] * self.c
            r[b[i]] += q[k] - q[j]
            r[b[j]] += q[i] - q[k]
            r[b[k]] += q[j] - q[i]
            rows.append(r)
        return rows

    def ineq_m(self, q):
        b = self.block_of
        rows = []
        for i, j, k, sgn in self.orders:
            r = [0.0] * self.c
            r[b[i]] += sgn * (q[k] - q[j])
            r[b[j]] += -sgn * (q[k] - q[i])
            r[b[k]] += sgn * (q[j] - q[i])
            rows.append(r)
        for t in range(self.c - 1):
            r = [0.0] * self.c
            r[t + 1], r[t] = 1.0, -1.0
            rows.append(r)
        return rows


def _max_margin(ineq, eq, dim):
    """max s  s.t.  (row/|row|) . z >= s,  eq z = 0,  |z| <= 1.  Returns (z, s)."""
    A = np.array(ineq, dtype=float).reshape(-1, dim)
    norm = np.abs(A).sum(axis=1)
    keep = norm > 1e-12
    if not keep.all():
        return None, -1.0          # an order condition degenerated to 0 > 0
    A = A / norm[:, None]
    A_ub = np.hstack([-A, np.ones((len(A), 1))])
    kw = {}
    if len(eq):
        E = np.array(eq, dtype=float).reshape(-1, dim)
        en = np.abs(E).sum(axis=1)
        E = E[en > 1e-12] / en[en > 1e-12][:, None]
        if len(E):
            kw = {"A_eq": np.hstack([E, np.zeros((len(E), 1))]), "b_eq": np.zeros(len(E))}
    res = linprog(c=[0.0] * dim + [-1.0], A_ub=A_ub, b_ub=np.zeros(len(A)),
                  bounds=[(-1, 1)] * dim + [(-1, 1)], method="highs", **kw)
    if not res.success:
        return None, -1.0
    return res.x[:dim], res.x[-1]


def exact_from_slopes(P, m):
    """Exact rational intercepts for rational slopes m (per line), or None."""
    n = P.n
    basis = nullspace(P.eq_q(m), n) if P.triples else [[Fraction(int(i == j)) for i in range(n)] for j in range(n)]
    d = len(basis)
    if d == 0:
        return None
    ineq = P.ineq_q(m)
    if ineq:
        A = [[float(sum(r[i] * basis[c][i] for i in range(n))) for c in range(d)] for r in ineq]
        t, s = _max_margin(A, [], d)
        if t is None or s < 1e-9:
            return None
        t = [Fraction(float(x)).limit_denominator(10 ** 6) for x in t]
    else:
        t = [Fraction(1)] * d
    q = [sum(basis[c][i] * t[c] for c in range(d)) for i in range(n)]
    lines = [norm_line(-m[i], 1, q[i]) for i in range(n)]
    if len(set(lines)) == n and canon(structure(lines)) == P.key:
        return lines
    return None


def solve_key(key, trials=2000, seed=0, verbose=False):
    """Random rational slopes, exact intercepts."""
    P = Problem(key)
    rng = random.Random(seed)
    for trial in range(trials):
        grid = (40, 8) if trial % 2 == 0 else (400, 64)
        ms = sorted(rng.sample(range(-grid[0], grid[0] + 1), P.c))
        m = [Fraction(ms[P.block_of[i]], grid[1]) for i in range(P.n)]
        lines = exact_from_slopes(P, m)
        if lines:
            if verbose:
                print(f"  solved on slope trial {trial}")
            return lines
    return None


def _hinge(ineq, eq, dim, box, extra=None):
    """min sum(xi)  s.t.  row . z >= 1 - xi,  xi >= 0,  eq z = 0,  |z| <= box.

    ``extra`` are hard rows  row . z >= rhs.  Returns (z, total violation).
    """
    A = np.array(ineq, dtype=float).reshape(-1, dim)
    R = len(A)
    A_ub = np.hstack([-A, -np.eye(R)])
    b_ub = -np.ones(R)
    if extra:
        H = np.array([r for r, _ in extra], dtype=float)
        A_ub = np.vstack([A_ub, np.hstack([-H, np.zeros((len(H), R))])])
        b_ub = np.concatenate([b_ub, -np.array([v for _, v in extra], dtype=float)])
    kw = {}
    if len(eq):
        E = np.array(eq, dtype=float).reshape(-1, dim)
        kw = {"A_eq": np.hstack([E, np.zeros((len(E), R))]), "b_eq": np.zeros(len(E))}
    res = linprog(c=[0.0] * dim + [1.0] * R, A_ub=A_ub, b_ub=b_ub,
                  bounds=[(-box, box)] * dim + [(0, None)] * R, method="highs", **kw)
    if not res.success:
        return None, float("inf")
    return res.x[:dim], float(res.x[dim:].sum())


def solve_alt(key, starts=8, iters=40, seed=0, info=None, qbox=1000.0, gap=0.02):
    """Alternating linear programs in intercepts and slopes, then an exact finish.

    Both half-steps minimise the same total hinge violation of the bilinear
    order conditions, so the violation decreases monotonically; zero means a
    floating-point realization, which is then made exact.
    """
    P = Problem(key)
    rng = random.Random(seed)
    best = float("inf")
    gaps = []
    for t in range(P.c - 1):
        r = [0.0] * P.c
        r[t + 1], r[t] = 1.0, -1.0
        gaps.append((r, gap))
    n_order = len(P.orders)
    for start in range(starts):
        mb = np.sort(np.array([rng.uniform(-1, 1) for _ in range(P.c)]))
        prev = float("inf")
        for it in range(iters):
            m = [mb[b] for b in P.block_of]
            q, viol = _hinge(P.ineq_q(m), P.eq_q(m), P.n, qbox)
            if q is None:
                break
            best = min(best, viol)
            if viol < 1e-7:
                for den in (64, 1024, 2 ** 16, 2 ** 24):
                    fr = [Fraction(float(x)).limit_denominator(den) for x in mb]
                    if all(fr[t] < fr[t + 1] for t in range(P.c - 1)):
                        lines = exact_from_slopes(P, [fr[b] for b in P.block_of])
                        if lines:
                            if info is not None:
                                info.update(start=start, it=it, den=den)
                            return lines
                break                       # feasible in floats but slopes are not free: needs algebra
            if P.c < 2 or viol > prev - 1e-9:
                break
            prev = viol
            mb2, _ = _hinge(P.ineq_m(q)[:n_order], P.eq_m(q), P.c, 1.0, extra=gaps)
            if mb2 is None:
                break
            mb = mb2
    if info is not None:
        info.update(best_violation=best)
    return None


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    if len(sys.argv) < 2:
        raise SystemExit("usage: python solve_key.py KEYS.json")
    for k in json.loads(Path(sys.argv[1]).read_text()):
        key = (tuple(k[0]), tuple(tuple(tuple(v) for v in sq) for sq in k[1]))
        info = {}
        print(solve_alt(key, info=info), info)
