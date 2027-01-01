"""Non-stretchability proofs by biquadratic final polynomials.

For three lines y = m x + q write [ijk] = det of the rows (m, 1, q); the line
at infinity is the row (0, 0, 1).  The sign of every bracket is determined by
the combinatorial class (``chirotope``).  For a line a and four others b,c,d,e

    [abc][ade] - [abd][ace] + [abe][acd] = 0        (Grassmann-Pluecker)

If all three products are non-zero, the one whose sign differs from the other
two is larger in absolute value than each of them; if exactly one vanishes the
other two are equal in absolute value.  With L = log|bracket| these are linear
conditions.  A non-negative combination of the strict inequalities (plus any
combination of the equalities) that sums to zero is a contradiction, hence a
proof that no straight-line realization exists.  Certificates are stored and
checked in exact integer arithmetic.

Usage: python bfp.py prove WORKDIR      (one representative per open family)
       python bfp.py check WORKDIR      (re-verify stored certificates only)
       python bfp.py selftest
"""
from __future__ import annotations

import json
import random
import sys
from fractions import Fraction
from itertools import combinations
from math import gcd
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from solve_key import nullspace
from store import dec, enc, unpack


def chirotope(struct):
    """Signs of all brackets [ijk], i<j<k, with index n = line at infinity."""
    blocks, seqs = struct
    n = len(seqs)
    block_of = [k for k, s in enumerate(blocks) for _ in range(s)]
    pos = [{} for _ in range(n)]              # pos[i][j] = index on line i of its crossing with j
    for i, sq in enumerate(seqs):
        for t, v in enumerate(sq):
            for j in v:
                if j != i:
                    pos[i][j] = t

    def base(i, j, k):
        """sign det(i, j, k) for i, j not parallel (any order), finite lines."""
        s_ij = -1 if i < j else 1             # sign(m_i - m_j)
        if k in pos[i]:
            p, v, ref = pos[i][j], pos[i][k], i
        else:
            p, v, ref = pos[j][i], pos[j][k], j
        if p == v:
            return 0
        above = (p < v) == (k < ref)
        return s_ij * (1 if above else -1)

    chi = {}
    for i, j, k in combinations(range(n + 1), 3):
        if k == n:
            chi[(i, j, k)] = 0 if block_of[i] == block_of[j] else -1
        elif block_of[i] != block_of[j]:
            chi[(i, j, k)] = base(i, j, k)
        elif block_of[i] != block_of[k]:
            chi[(i, j, k)] = -base(i, k, j)
        else:
            chi[(i, j, k)] = 0
    return chi


def _sgn(chi, t):
    """Bracket sign for an arbitrary ordering of three distinct indices."""
    a, b, c = t
    s = 1
    if a > b:
        a, b, s = b, a, -s
    if b > c:
        b, c, s = c, b, -s
    if a > b:
        a, b, s = b, a, -s
    return s * chi[(a, b, c)], (a, b, c)


def relations(chi, n1):
    """Linear conditions on L = log|bracket|.

    Returns (ineqs, eqs, bad): each condition is a dict bracket -> integer
    coefficient, meaning  sum >  0  (ineqs)  or  sum = 0  (eqs).  ``bad``
    counts relations violating the oriented-matroid axioms (must be 0).
    """
    ineqs, eqs, bad = [], [], 0
    for a in range(n1):
        rest = [x for x in range(n1) if x != a]
        for b, c, d, e in combinations(rest, 4):
            terms = []
            for sign, t1, t2 in ((1, (a, b, c), (a, d, e)), (-1, (a, b, d), (a, c, e)), (1, (a, b, e), (a, c, d))):
                s1, k1 = _sgn(chi, t1)
                s2, k2 = _sgn(chi, t2)
                terms.append((sign * s1 * s2, k1, k2))
            nz = [t for t in terms if t[0]]
            if len(nz) == 3:
                tot = sum(t[0] for t in nz)
                if abs(tot) == 3:
                    bad += 1
                    continue
                odd = next(t for t in nz if t[0] != tot)       # the sign that occurs once
                for t in nz:
                    if t is not odd:
                        row = {}
                        for k in (odd[1], odd[2]):
                            row[k] = row.get(k, 0) + 1
                        for k in (t[1], t[2]):
                            row[k] = row.get(k, 0) - 1
                        row = {k: v for k, v in row.items() if v}
                        if row:
                            ineqs.append(row)
                        else:
                            bad += 1                            # would need x > x
            elif len(nz) == 2:
                if nz[0][0] == nz[1][0]:
                    bad += 1
                    continue
                row = {}
                for k in (nz[0][1], nz[0][2]):
                    row[k] = row.get(k, 0) + 1
                for k in (nz[1][1], nz[1][2]):
                    row[k] = row.get(k, 0) - 1
                row = {k: v for k, v in row.items() if v}
                if row:
                    eqs.append(row)
            elif len(nz) == 1:
                bad += 1
    return ineqs, eqs, bad


def _dense(rows, cols):
    idx = {k: i for i, k in enumerate(cols)}
    M = np.zeros((len(rows), len(cols)))
    for r, row in enumerate(rows):
        for k, v in row.items():
            M[r, idx[k]] = v
    return M


def find_certificate(struct):
    """Return ('feasible', None) or ('infeasible', certificate) or ('unknown', None).

    certificate = {"ineq": [[row index, multiplier]...], "eq": [[row index, multiplier]...]}
    with positive integer multipliers on inequalities and integer ones on equalities.
    """
    chi = chirotope(struct)
    n1 = len(struct[1]) + 1
    ineqs, eqs, bad = relations(chi, n1)
    assert bad == 0, "sign pattern violates the 3-term Grassmann-Pluecker relations"
    if not ineqs:
        return "feasible", None
    cols = sorted({k for r in ineqs + eqs for k in r})
    A, B = _dense(ineqs, cols), _dense(eqs, cols)
    # primal: A L >= 1, B L = 0
    kw = {"A_eq": B, "b_eq": np.zeros(len(B))} if len(B) else {}
    res = linprog(np.zeros(len(cols)), A_ub=-A, b_ub=-np.ones(len(A)), bounds=[(None, None)] * len(cols),
                  method="highs", **kw)
    if res.status == 0:
        return "feasible", None
    # dual: lam >= 0, mu free, A^T lam + B^T mu = 0, sum lam = 1; prefer small support
    nA, nB = len(A), len(B)
    Aeq = np.vstack([np.hstack([A.T, B.T, -B.T]) if nB else A.T,
                     np.concatenate([np.ones(nA), np.zeros(2 * nB)])[None, :]])
    beq = np.concatenate([np.zeros(len(cols)), [1.0]])
    rng = np.random.default_rng(0)
    for attempt in range(6):
        cost = np.concatenate([1 + rng.random(nA), 0.01 * (1 + rng.random(2 * nB))])
        res = linprog(cost, A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * (nA + 2 * nB), method="highs-ds")
        if res.status != 0:
            continue
        lam = res.x[:nA]
        S = [r for r in range(nA) if lam[r] > 1e-9]
        mu = res.x[nA:nA + nB] - res.x[nA + nB:] if nB else np.zeros(0)
        T = [e for e in range(nB) if abs(mu[e]) > 1e-9]
        # exact: combination of the selected rows that vanishes
        rows = [ineqs[r] for r in S] + [eqs[e] for e in T]
        M = [[Fraction(row.get(k, 0)) for row in rows] for k in cols]      # columns = selected rows
        M = [r for r in M if any(r)]
        basis = nullspace(M, len(rows))
        if not basis:
            continue
        approx = np.concatenate([lam[S], mu[T]])
        if len(basis) == 1:
            v = basis[0]
        else:
            Bm = np.array([[float(x) for x in b] for b in basis]).T
            coef = np.linalg.lstsq(Bm, approx, rcond=None)[0]
            cf = [Fraction(float(c)).limit_denominator(10 ** 6) for c in coef]
            v = [sum(cf[t] * basis[t][i] for t in range(len(basis))) for i in range(len(rows))]
        if sum(v[:len(S)]) < 0:
            v = [-x for x in v]
        den = 1
        for x in v:
            den = den * x.denominator // gcd(den, x.denominator)
        iv = [int(x * den) for x in v]
        g = 0
        for x in iv:
            g = gcd(g, x)
        iv = [x // g for x in iv] if g else iv
        cert = {"ineq": [[S[t], iv[t]] for t in range(len(S)) if iv[t]],
                "eq": [[T[t], iv[len(S) + t]] for t in range(len(T)) if iv[len(S) + t]]}
        if check_certificate(struct, cert):
            return "infeasible", cert
    return "unknown", None


def check_certificate(struct, cert):
    """Exact check: positive multiples of strict inequalities plus equalities sum to zero."""
    chi = chirotope(struct)
    ineqs, eqs, bad = relations(chi, len(struct[1]) + 1)
    if bad or not cert["ineq"]:
        return False
    if any(type(r) is not int or type(m) is not int or m <= 0 for r, m in cert["ineq"]):
        return False
    if any(type(r) is not int or type(m) is not int for r, m in cert["eq"]):
        return False
    total = {}
    for r, m in cert["ineq"]:
        for k, v in ineqs[r].items():
            total[k] = total.get(k, 0) + m * v
    for r, m in cert["eq"]:
        for k, v in eqs[r].items():
            total[k] = total.get(k, 0) + m * v
    return all(v == 0 for v in total.values())


def families(work):
    from projective import Sphere
    fams = {}
    for rec in unpack((work / "types_without_realization.bin").read_bytes()):
        f = sorted(enc(x) for x in Sphere(dec(rec)).family())
        fams.setdefault(f[0], sorted(set(f)))
    return fams


def prove(workdir):
    work = Path(workdir)
    fams = families(work)
    out = {}
    tally = {}
    for rep, members in sorted(fams.items()):
        status, cert = find_certificate(dec(rep))
        tally[status] = tally.get(status, 0) + 1
        out[rep.hex()] = {"members": [m.hex() for m in members], "status": status, "certificate": cert}
    (work / "final_polynomials.json").write_text(json.dumps(out))
    sizes = sorted(len(v["certificate"]["ineq"]) for v in out.values() if v["certificate"])
    print(f"{len(fams)} families: {tally}")
    if sizes:
        print(f"certificate sizes (number of inequalities used): min {sizes[0]}, median {sizes[len(sizes) // 2]}, max {sizes[-1]}")
    for k, v in out.items():
        if v["status"] != "infeasible":
            print("  not proved:", v["status"], "family of", len(v["members"]), k)


def check(workdir):
    work = Path(workdir)
    data = json.loads((work / "final_polynomials.json").read_text())
    ok = bad = classes = 0
    for rep, v in data.items():
        if v["certificate"] is None:
            continue
        if check_certificate(dec(bytes.fromhex(rep)), v["certificate"]):
            ok += 1
            classes += len(v["members"])
        else:
            bad += 1
    print(f"certificates verified exactly: {ok} families ({classes} classes); failed: {bad}")
    if bad:
        sys.exit(1)


def selftest():
    # 1. the Grassmann-Pluecker identity as used
    rng = random.Random(1)
    for _ in range(200):
        v = [[rng.randint(-9, 9) for _ in range(3)] for _ in range(5)]
        det = lambda i, j, k: (v[i][0] * (v[j][1] * v[k][2] - v[j][2] * v[k][1])
                               - v[i][1] * (v[j][0] * v[k][2] - v[j][2] * v[k][0])
                               + v[i][2] * (v[j][0] * v[k][1] - v[j][1] * v[k][0]))
        assert det(0, 1, 2) * det(0, 3, 4) - det(0, 1, 3) * det(0, 2, 4) + det(0, 1, 4) * det(0, 2, 3) == 0
    # 2. chirotope from the structure equals determinant signs from coordinates; LP must be feasible
    from arrangements import structure
    here = Path(__file__).resolve().parent
    for n in (5, 6, 7):
        rows = json.loads((here.parent / "data" / "le7" / f"level_{n}.json").read_text())
        rng.shuffle(rows)
        mism = infeasible = 0
        sample = rows[:400]
        for r in sample:
            lines = [tuple(l) for l in r["lines"]]
            b, s, lab = structure(lines, with_labels=True)
            t = 0
            while any(a * t + bb == 0 for a, bb, _ in lines):
                t += 1
            vec = [None] * (n + 1)
            for idx, (a, bb, c) in enumerate(lines):
                d = a * t + bb
                vec[lab[idx]] = (Fraction(-a, d), Fraction(1), Fraction(c, d))
            vec[n] = (Fraction(0), Fraction(0), Fraction(1))
            chi = chirotope((b, s))
            for (i, j, k), sg in chi.items():
                x, y, z = vec[i], vec[j], vec[k]
                det = (x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0])
                       + x[2] * (y[0] * z[1] - y[1] * z[0]))
                if (det > 0) - (det < 0) != sg:
                    mism += 1
            if find_certificate((b, s))[0] != "feasible":
                infeasible += 1
        print(f"n={n}: {len(sample)} realized classes, bracket sign mismatches {mism}, wrongly infeasible {infeasible}")


if __name__ == "__main__":
    {"prove": prove, "check": check, "selftest": lambda: selftest()}[sys.argv[1]](*sys.argv[2:])
