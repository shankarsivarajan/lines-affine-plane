"""Change of the line at infinity, combinatorially and geometrically.

An affine arrangement of n lines is a projective arrangement of n+1 lines
with one marked.  Lifted to the sphere it is a centrally symmetric
arrangement of n+1 closed curves ("circles"); the marked one is the equator.
Choosing a different circle as equator gives the sibling affine classes.

``Sphere(struct)`` builds the lifted arrangement from a framed structure
without coordinates, so it also works for non-stretchable classes.
``Sphere.affine(k)`` reads off the framed structure with circle k at infinity.
``send_to_infinity(lines, j)`` does the same on coordinates.
"""
from __future__ import annotations

from fractions import Fraction

from arrangements import canon, norm_line


class Sphere:
    def __init__(self, struct):
        blocks, seqs = struct
        self.n = n = len(seqs)
        c = len(blocks)
        block_of = [k for k, s in enumerate(blocks) for _ in range(s)]
        members = [[i for i in range(n) if block_of[i] == b] for b in range(c)]
        # vertex names: ("N", v), ("S", v), ("R", b), ("L", b)
        self.cyc = cyc = []                       # cyclic vertex sequence of every circle
        for i in range(n):
            b = block_of[i]
            cyc.append([("L", b)] + [("N", v) for v in seqs[i]] + [("R", b)] + [("S", v) for v in seqs[i]])
        cyc.append([("R", b) for b in range(c)] + [("L", b) for b in range(c)])
        self.pos = pos = [{v: p for p, v in enumerate(cy)} for cy in cyc]
        E = n                                     # id of the equator
        # rotation (counterclockwise) at every vertex, as (circle, +1 forward / -1 backward)
        self.rot = rot = {}
        for v in {v for sq in seqs for v in sq}:
            fw = [(i, 1) for i in v]
            bw = [(i, -1) for i in v]
            rot[("N", v)] = fw + bw
            rot[("S", v)] = (fw + bw)[::-1]
        for b in range(c):
            m = members[b]
            rot[("R", b)] = [(E, 1)] + [(i, -1) for i in m] + [(E, -1)] + [(i, 1) for i in m]
            rot[("L", b)] = [(E, 1)] + [(i, 1) for i in m[::-1]] + [(E, -1)] + [(i, -1) for i in m[::-1]]
        self.circles_at = {v: sorted({d[0] for d in r}) for v, r in rot.items()}

    def step(self, circle, v, direction):
        cy = self.cyc[circle]
        return cy[(self.pos[circle][v] + direction) % len(cy)]

    def euler(self):
        """V - E + F of the lifted map (must be 2)."""
        darts = [(v, d) for v, r in self.rot.items() for d in r]
        idx = {}
        for v, r in self.rot.items():
            for t, d in enumerate(r):
                idx[(v, d)] = (v, r[(t + 1) % len(r)])
        seen = set()
        faces = 0
        for x in darts:
            if x in seen:
                continue
            faces += 1
            y = x
            while y not in seen:
                seen.add(y)
                v, (circle, direction) = y
                w = self.step(circle, v, direction)
                y = idx[(w, (circle, -direction))]
        return len(self.rot) - len(darts) // 2 + faces

    def affine(self, k):
        """Framed structure of the affine arrangement with circle k at infinity."""
        cy = self.cyc[k]
        half = len(cy) // 2
        order = []                                 # lines by increasing slope, top to bottom
        ends = []                                  # (right end vertex, left end vertex)
        blocks = []
        for t in range(half):
            w = cy[t]
            r = self.rot[w]
            a = r.index((k, 1))
            inside = []
            j = (a + 1) % len(r)
            while r[j] != (k, -1):
                inside.append(r[j])
                j = (j + 1) % len(r)
            blocks.append(len(inside))
            for d in inside:
                order.append(d)
                ends.append((w, cy[t + half]))
        label = {d[0]: i for i, d in enumerate(order)}
        seqs = []
        for (circle, direction), (right, left) in zip(order, ends):
            path = []
            v = self.step(circle, right, direction)
            while v != left:
                path.append(tuple(sorted(label[x] for x in self.circles_at[v] if x != k)))
                v = self.step(circle, v, direction)
            seqs.append(tuple(path[::-1]))
        return tuple(blocks), tuple(seqs)

    def family(self):
        """Canonical structures of all n+1 choices of the line at infinity."""
        return [canon(self.affine(k)) for k in range(self.n + 1)]


def send_to_infinity(lines, j):
    """Projective image of the arrangement in which line j becomes the line at infinity.

    Returns the n lines: the images of the others and of the old line at infinity.
    """
    hom = [(Fraction(a), Fraction(b), Fraction(-c)) for a, b, c in lines] + [(Fraction(0), Fraction(0), Fraction(1))]
    lj = hom[j]
    # P has rows r1, r2, lj with r1, r2 unit vectors making it invertible; new = old * P^-1
    piv = max(range(3), key=lambda t: abs(lj[t]))
    rows = [tuple(Fraction(int(t == u)) for t in range(3)) for u in range(3) if u != piv] + [lj]
    inv = _inv3(rows)
    out = []
    for t, l in enumerate(hom):
        if t == j:
            continue
        a, b, c = (sum(l[u] * inv[u][col] for u in range(3)) for col in range(3))
        out.append(norm_line(a, b, -c))
    return out


def _inv3(m):
    (a, b, c), (d, e, f), (g, h, i) = m
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    adj = [[e * i - f * h, c * h - b * i, b * f - c * e],
           [f * g - d * i, a * i - c * g, c * d - a * f],
           [d * h - e * g, b * g - a * h, a * e - b * d]]
    return [[x / det for x in row] for row in adj]


if __name__ == "__main__":
    # validation on every stored realization for n <= 7
    import json
    import sys
    from pathlib import Path

    from arrangements import structure

    here = Path(__file__).resolve().parent
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    for n in range(1, nmax + 1):
        rows = json.loads((here.parent / "data" / "le7" / f"level_{n}.json").read_text())
        keys = {(tuple(r["key"][0]), tuple(tuple(tuple(v) for v in sq) for sq in r["key"][1])) for r in rows}
        bad = checked = 0
        for r in rows:
            lines = [tuple(l) for l in r["lines"]]
            *st, lab = structure(lines, with_labels=True)
            st = tuple(st)
            key = canon(st)
            S = Sphere(st)
            assert S.euler() == 2, "lifted map is not a sphere"
            fam = S.family()
            assert fam[n] == key, "equator does not give back the class"
            assert all(f in keys for f in fam), "sibling is not a known class"
            for j in range(n):
                checked += 1
                if canon(structure(send_to_infinity(lines, j))) != fam[lab[j]]:
                    bad += 1
        print(f"n={n}: {len(rows)} classes, {checked} changes of the line at infinity, mismatches {bad}")
