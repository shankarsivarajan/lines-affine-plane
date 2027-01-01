"""The family that needs sqrt(5) (Lemma 4.2 of the paper).

For both roots a of a^2 + a - 1 = 0 the nine vectors of the lemma are built, all 84 brackets
are computed exactly in Q(sqrt 5), and it is checked that
  * exactly the twelve triples inside the nine listed lines vanish,
  * the reorientation-invariant product [127][017][013][123] has the sign of a,
  * an explicit relabeling exchanges the two reorientation classes,
  * both sign tables belong to the same family, the one stored in data/n8/sqrt5_family.bin,
  * and that family consists of five distinct types of arrangements of eight lines.

usage: python sqrt5_family.py [WORKDIR=data/n8]
"""
import sys
from itertools import combinations
from pathlib import Path

import sympy as sp

import famkey
from projective import Sphere
from store import dec, enc, unpack

N = 9
LINES = [(0, 2, 7), (0, 3, 5), (0, 4, 6), (1, 2, 8), (1, 3, 6), (1, 4, 7), (2, 4, 5), (3, 4, 8), (5, 6, 7, 8)]
EXCHANGE_PERM = [2, 3, 1, 0, 4, 7, 5, 8, 6]
EXCHANGE_GLOBAL_SIGN = -1
EXCHANGE_SIGNS = [1, -1, 1, -1, -1, -1, -1, 1, 1]


def sign(d):
    """Exact sign of d = p + q sqrt(5) with rational p, q."""
    q = d.coeff(sp.sqrt(5))
    p = sp.expand(d - q * sp.sqrt(5))
    assert p.is_Rational and q.is_Rational
    sp_ = 1 if p > 0 else -1 if p < 0 else 0
    sq = 1 if q > 0 else -1 if q < 0 else 0
    if sp_ * sq >= 0:
        return sp_ or sq
    return sp_ if p * p > 5 * q * q else sq                  # opposite signs; p^2 = 5 q^2 is impossible


def table(a):
    b = sp.expand(a * a)
    v = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (a, b, 1), (a, b, b), (1, b, 1), (a, 0, 1), (0, a - b, a - 1)]
    sg = [[[0] * N for _ in range(N)] for _ in range(N)]
    for i, j, k in combinations(range(N), 3):
        s = sign(sp.expand(sp.Matrix([v[i], v[j], v[k]]).det()))
        sg[i][j][k] = sg[j][k][i] = sg[k][i][j] = s
        sg[i][k][j] = sg[k][j][i] = sg[j][i][k] = -s
    return sg


def main(workdir="data/n8"):
    stored = {r.hex() for r in unpack((Path(workdir) / "sqrt5_family.bin").read_bytes())}
    expected = {t for line in LINES for t in combinations(line, 3)}
    r5 = sp.sqrt(5)
    tables = []
    for a in ((r5 - 1) / 2, -(r5 + 1) / 2):
        sg = table(a)
        tables.append(sg)
        zeros = {t for t in combinations(range(N), 3) if sg[t[0]][t[1]][t[2]] == 0}
        assert zeros == expected, "vanishing brackets differ from the nine lines"
        inv = sg[1][2][7] * sg[0][1][7] * sg[0][1][3] * sg[1][2][3]
        assert inv == (1 if a > 0 else -1), "invariant does not have the sign of a"
        key = famkey.family_key(sg)
        assert key is not None and key.hex() in stored, "not the stored family"
        print(f"a = {float(a):+.6f}: 12 vanishing brackets, invariant {inv:+d}, family = stored sqrt(5) family")
    t_pos, t_neg = tables
    p, gs, s = EXCHANGE_PERM, EXCHANGE_GLOBAL_SIGN, EXCHANGE_SIGNS
    assert all(t_pos[p[i]][p[j]][p[k]] == gs * s[i] * s[j] * s[k] * t_neg[i][j][k]
               for i, j, k in combinations(range(N), 3)), "relabeling does not exchange the two reorientation classes"
    members = {enc(m) for h in stored for m in Sphere(dec(bytes.fromhex(h))).family()}
    assert len(members) == 5, f"expected 5 affine types, got {len(members)}"
    print(f"explicit relabeling exchanges the two reorientation classes; {len(members)} distinct affine types")
    print("sqrt(5) family: OK")


if __name__ == "__main__":
    main(*sys.argv[1:])
