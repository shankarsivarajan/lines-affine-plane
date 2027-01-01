"""Independent verification of the connectivity certificates (Propositions A.15 and A.16 of the paper).

Shares no code with the search (logwall.py, prove_rest.py); the only shared parts are the decoding
of a stored family into its sign table (bfp.chirotope, store) and famkey.family_key, which
assigns a full sign table to its family.  Certificate kinds and the paper's names:

  convex  [chart]                                     (C1)  no leftover triple in the chart
  walls   [chart, order, subs, directions]            (C2)  leftover inequalities, imposed in order
  zero    [chart, T, cert+, cert-, direction]         (C3)  one leftover equation
  empty                                               (C4)  full table, not realizable
  known   [family]                                    (C5)  full table of a family proved before
  glue    [triples, pieces]                           (C6)  table with unconstrained triples

A reference to a family is accepted only if the anchor lemma covers the family or the family was
certified in an earlier round.

usage: python certcheck.py WORKDIR [WORKERS=6]
"""
import json
import sys
from itertools import combinations, permutations
from pathlib import Path

N = 9
FREE = "*"
ALL3 = list(combinations(range(N), 3))


def parity(seq):
    s = 1
    seq = list(seq)
    for i in range(3):
        for j in range(i + 1, 3):
            if seq[i] > seq[j]:
                s = -s
    return s


class Table:
    """Bracket signs on sorted triples; value FREE = unconstrained."""

    def __init__(self, chi):
        self.chi = dict(chi)

    def get(self, a, b, c):
        if len({a, b, c}) < 3:
            return 0
        v = self.chi[tuple(sorted((a, b, c)))]
        return v if v == FREE else v * parity((a, b, c))

    def changed(self, assign):
        chi = dict(self.chi)
        for T, v in assign:
            chi[tuple(sorted(T))] = v
        return Table(chi)

    def has_free(self):
        return FREE in self.chi.values()

    def nested(self):
        return [[[0 if len({a, b, c}) < 3 else self.get(a, b, c) for c in range(N)] for b in range(N)] for a in range(N)]


def nullspace(rows, n):
    """Basis of {u in Q^n : row . u = 0 for all rows}, by Gauss-Jordan elimination."""
    from fractions import Fraction
    m = [[Fraction(x) for x in r] for r in rows]
    piv = []
    r = 0
    for c in range(n):
        k = next((i for i in range(r, len(m)) if m[i][c]), None)
        if k is None:
            continue
        m[r], m[k] = m[k], m[r]
        m[r] = [x / m[r][c] for x in m[r]]
        for i in range(len(m)):
            if i != r and m[i][c]:
                m[i] = [x - m[i][c] * y for x, y in zip(m[i], m[r])]
        piv.append(c)
        r += 1
    basis = []
    for c in range(n):
        if c in piv:
            continue
        u = [Fraction(0)] * n
        u[c] = Fraction(1)
        for i, pc in enumerate(piv):
            u[pc] = -m[i][c]
        basis.append(u)
    return basis


def chart_lines(chart):
    """A chart is three lines, each given by two points; a triangle x, y, z stands for yz, zx, xy."""
    if isinstance(chart[0], int):
        x, y, z = chart
        return ((y, z), (z, x), (x, y))
    assert len(chart) == 3 and all(len(l) == 2 and l[0] != l[1] for l in chart)
    return tuple(tuple(l) for l in chart)


def orientation(tab, lines):
    """Sign of det(n1, n2, n3), n_i = a_i x b_i, read off the table; raises if it is not determined.

    n_i . (n_j x n_k) = [a_j b_j b_k][a_i b_i a_k] - [a_j b_j a_k][a_i b_i b_k]  for (i, j, k) cyclic."""
    for i in range(3):
        (a1, b1), (a2, b2), (a3, b3) = lines[i], lines[(i + 1) % 3], lines[(i + 2) % 3]
        t1 = tab.get(a2, b2, b3) * tab.get(a1, b1, a3)
        t2 = -tab.get(a2, b2, a3) * tab.get(a1, b1, b3)
        if t1 * t2 >= 0 and (t1 or t2):
            return t1 or t2
        t1 = -tab.get(a3, b3, b2) * tab.get(a1, b1, a2)
        t2 = tab.get(a3, b3, a2) * tab.get(a1, b1, b2)
        if t1 * t2 >= 0 and (t1 or t2):
            return t1 or t2
    raise AssertionError("the three lines of the chart are not known to be in general position")


def classify(tab, chart):
    """(settled, leftover, info) for a chart; raises if the chart is not allowed.

    Coordinates: u_p = ([p a1 b1], [p a2 b2], [p a3 b3]) for the three lines (a_i, b_i) of the
    chart; their signs are entries of the table, and det(u_p, u_q, u_r) = c [p q r] with
    c = orientation.  A bracket is a signed sum of monomials in the absolute values of the
    non-zero coordinates.  A zero bracket with one positive and one negative monomial is a linear
    equation in the logarithms; monomials are identified when they agree on the solution space
    of the equations found so far (they are evaluated on a basis of that space), and their
    signs are added.
    """
    lines = chart_lines(chart)
    coord, var = {}, {}
    for p in range(N):
        coord[p] = tuple(tab.get(p, a, b) for a, b in lines)
        assert FREE not in coord[p], "a coordinate sign is unconstrained"
        for i in range(3):
            if coord[p][i]:
                var[(p, i)] = len(var)
    c = orientation(tab, lines)
    nv = len(var)

    def monomials(t):
        out = []
        for perm in permutations(range(3)):
            sgn = parity(perm)
            used = []
            for row, col in zip(t, perm):
                sgn *= coord[row][col]
                if (row, col) in var:
                    used.append(var[(row, col)])
            if sgn:
                out.append((sgn, used))
        return out

    equations = []                                           # between equal monomials: these merge classes
    linear = []                                              # linear parts of all equations
    state = {"kernel": nullspace(equations, nv)}

    def classes(t):
        """key -> [coefficient, a representative monomial]"""
        acc = {}
        for sgn, used in monomials(t):
            key = tuple(sum(k[v] for v in used) for k in state["kernel"])
            if key in acc:
                acc[key][0] += sgn
            else:
                acc[key] = [sgn, used]
        return {k: v for k, v in acc.items() if v[0]}

    def equation(m1, m2):
        row = [0] * nv
        for v in m1:
            row[v] += 1
        for v in m2:
            row[v] -= 1
        return row

    settled = set()
    pending = [t for t in ALL3 if tab.chi[t] != FREE]
    grew = True
    while grew:
        grew = False
        for t in list(pending):
            acc = classes(t)
            pos = sum(1 for v, _ in acc.values() if v > 0)
            neg = sum(1 for v, _ in acc.values() if v < 0)
            want = tab.chi[t] * c
            ok = False
            if want == 0:
                if pos == 0 or neg == 0:
                    ok = True
                elif pos == 1 and neg == 1:
                    ok = True
                    (c1, m1), (c2, m2) = acc.values()
                    linear.append(equation(m1, m2))
                    if c1 == -c2:
                        equations.append(linear[-1])
                        state["kernel"] = nullspace(equations, nv)
            else:
                helping, opposing = (pos, neg) if want > 0 else (neg, pos)
                ok = helping <= 1 or opposing == 0
            if ok:
                settled.add(t)
                pending.remove(t)
                grew = True
    grew = True
    while grew:
        grew = False
        for t in list(pending):
            if tab.chi[t] in (1, -1) and forced(tab, t, settled):
                settled.add(t)
                pending.remove(t)
                grew = True
    return settled, pending, dict(var=var, linear=linear, classes=classes, monomials=monomials)


def increasing(info, T, witness):
    """Is the bracket T strictly increasing along the direction given by the witness?

    The direction must satisfy every linear equation of the chart, so that it is tangent to the
    affine space V; then each class c exp(mu . x) of T must have c (mu . w) >= 0, one of them > 0."""
    var = info["var"]
    w = [0] * len(var)
    for p, i, val in witness:
        assert isinstance(val, int) and (p, i) in var
        w[var[(p, i)]] = val
    assert all(sum(x * y for x, y in zip(row, w)) == 0 for row in info["linear"]), "direction not tangent"
    # every monomial of a class has the same value of mu . w, because w satisfies the equations
    vals = [coef * sum(w[v] for v in used) for coef, used in info["classes"](tuple(T)).values()]
    assert all(v >= 0 for v in vals) and any(v > 0 for v in vals), "bracket not increasing along the direction"
    return True


def forced(tab, t, settled):
    """[a b c][V s u] = [V b c][a s u] + [a V c][b s u] + [a b V][c s u] with settled brackets, terms of one sign."""
    for r in range(3):
        V, s, u = t[r], t[(r + 1) % 3], t[(r + 2) % 3]
        for a, b, c in ALL3:
            if (a, b, c) not in settled or tab.chi[(a, b, c)] == 0:
                continue
            terms = []
            for first, second in (((V, b, c), (a, s, u)), ((a, V, c), (b, s, u)), ((a, b, V), (c, s, u))):
                vals = []
                for trip in (first, second):
                    if len(set(trip)) < 3:
                        vals.append(0)
                    elif tuple(sorted(trip)) in settled:
                        vals.append(tab.get(*trip))
                    else:
                        vals = None
                        break
                if vals is None:
                    terms = None
                    break
                terms.append(vals[0] * vals[1])
            if terms and any(terms) and (min(terms) >= 0 or max(terms) <= 0):
                return True
    return False


def mobile(tab, T):
    for p in T:
        q, r = [v for v in T if v != p]
        rest = [a for a in range(N) if a != p]
        line = {a for a in rest for b in rest if a != b and tab.get(p, a, b) == 0}
        if not line:
            return True
        if all(tab.get(p, a, b) == 0 for a, b in combinations(sorted(line), 2)) and \
                any(tab.get(a, q, r) in (1, -1) for a in line):
            return True
    return False


def verify(tab, cert, allowed):
    """Raise AssertionError unless cert proves 'connected or empty' for tab.  Returns node count."""
    import famkey
    kind = cert[0]
    assert all(any(tab.get(a, b, c) in (1, -1) for c in range(N)) for a, b in combinations(range(N), 2)), \
        "two points are not separated by a non-zero bracket"
    if kind == "convex":
        _, left, _ = classify(tab, cert[1])
        assert not left, "leftover brackets under a 'convex' certificate"
        return 1
    if kind == "walls":
        order = [tuple(t) for t in cert[2]]
        _, left, info = classify(tab, cert[1])
        assert sorted(left) == sorted(order), "leftover brackets differ from the certificate"
        assert len(set(order)) == len(order)
        wits = cert[4] if len(cert) > 4 else [None] * len(order)
        n = 1
        for j, T in enumerate(order):
            assert tab.chi[T] in (1, -1), "wall on a zero or unconstrained bracket"
            if wits[j] is None:
                assert mobile(tab.changed([(U, FREE) for U in order[j + 1:]]), T), "wall bracket is not mobile"
            else:
                increasing(info, T, wits[j])
            sub = tab.changed([(T, 0)] + [(U, FREE) for U in order[j + 1:]])
            n += verify(sub, cert[3][j], allowed)
        return n
    if kind == "zero":
        T = tuple(cert[2])
        _, left, info = classify(tab, cert[1])
        assert left == [T] and tab.chi[T] == 0, "the chart must leave exactly this zero bracket"
        plus, minus = tab.changed([(T, 1)]), tab.changed([(T, -1)])
        n = 1 + verify(plus, cert[3], allowed) + verify(minus, cert[4], allowed)
        if len(cert) > 5:
            increasing(info, T, cert[5])
        else:
            assert mobile(plus, T), "the equation is not mobile"
        return n
    if kind == "known":
        assert not tab.has_free()
        k = famkey.family_key(tab.nested())
        assert k is not None and k.hex() == cert[1], "family key mismatch"
        assert allowed(cert[1]), "refers to a family not proven earlier"
        return 1
    if kind == "glue":
        from itertools import product
        stars = [tuple(t) for t in cert[1]]
        assert sorted(stars) == sorted(t for t in ALL3 if tab.chi[t] == FREE), "unconstrained brackets differ"
        listed = {tuple(v): k for v, k in cert[2]}
        pieces = {}
        for vals in product((1, 0, -1), repeat=len(stars)):
            piece = tab.changed(list(zip(stars, vals)))
            k = famkey.family_key(piece.nested())
            if k is None or k in _STATE["nonreal"] or (_STATE.get("allfam") is not None and k not in _STATE["allfam"]):
                assert vals not in listed, "an empty piece is listed"
                continue
            assert listed.get(vals) == k.hex(), "a non-empty piece is missing or has the wrong family"
            assert allowed(k.hex()), "a piece refers to a family not proven earlier"
            pieces[vals] = piece
        if len(pieces) > 1:
            group = {v: {v} for v in pieces}
            for v, piece in pieces.items():
                for j, U in enumerate(stars):
                    w = v[:j] + (0,) + v[j + 1:]
                    if v[j] != 0 and w in pieces and mobile(piece, U) and group[v] is not group[w]:
                        merged = group[v] | group[w]
                        for u in merged:
                            group[u] = merged
            assert len(next(iter(group.values()))) == len(pieces), "pieces do not form a connected graph"
        return 1
    if kind == "empty":
        assert not tab.has_free()
        k = famkey.family_key(tab.nested())
        assert k is None or k in _STATE["nonreal"] or (_STATE.get("allfam") is not None and k not in _STATE["allfam"]), \
            "table is a realizable arrangement"
        return 1
    raise AssertionError(("unknown certificate", kind))


_STATE = {}


def _init_rest(state):
    _STATE.update(state)


def _job_rest(args):
    rnd, mode, hexrec, cert = args
    from bfp import chirotope
    from store import dec
    tab = Table(chirotope(dec(bytes.fromhex(hexrec))))
    when = _STATE["when"]

    def allowed(key):
        if key in _STATE["anchor"]:
            return True                                     # a realizable family covered by the anchor lemma
        return key in when and when[key] < rnd             # certified in an earlier round
    try:
        return hexrec, verify(tab, cert, allowed), None
    except AssertionError as ex:
        return hexrec, 0, str(ex)


def rest(workdir, workers=6):
    """Check WORKDIR/connectivity_certificates.txt: one certificate for every realizable family
    without an anchor, other than the family that needs sqrt(5)."""
    from collections import Counter
    from multiprocessing import get_context
    from store import unpack
    work = Path(workdir)
    nonreal = set(unpack((work / "nonstretch_274.bin").read_bytes()))
    sqrt5 = {r.hex() for r in unpack((work / "sqrt5_family.bin").read_bytes())}
    allfam = set(unpack((work / "families.bin").read_bytes()))
    assert len(allfam) == 461054 and len(nonreal) == 274 and nonreal <= allfam
    outside = {r.hex() for r in unpack((work / "families_without_anchor.bin").read_bytes()) if r not in nonreal} - sqrt5
    jobs, when = [], {}
    for l in (work / "connectivity_certificates.txt").read_text().splitlines():
        rnd, mode, h, c = l.split(" ", 3)
        assert h in outside and h not in when and mode == "P"
        when[h] = int(rnd)
        jobs.append((int(rnd), mode, h, json.loads(c)))
    print(len(outside), "families without an anchor;", len(jobs), "certificates", flush=True)
    good = bad = nodes = 0
    kinds = Counter()

    def count(c):
        kinds[c[0]] += 1
        for sub in (c[3] if c[0] == "walls" else c[3:5] if c[0] == "zero" else []):
            count(sub)
    anchor = {r.hex() for r in allfam - nonreal} - sqrt5 - {r.hex() for r in unpack((work / "families_without_anchor.bin").read_bytes())}
    state = dict(when=when, nonreal=nonreal, allfam=allfam, anchor=anchor)
    with get_context("fork").Pool(int(workers), initializer=_init_rest, initargs=(state,)) as pool:
        for i, (h, n, err) in enumerate(pool.imap_unordered(_job_rest, jobs, chunksize=4)):
            if err is None:
                good += 1
                nodes += n
            else:
                bad += 1
                print("FAILED", h[:30], err, flush=True)
            if (i + 1) % 2000 == 0:
                print(f"  {i + 1} / {len(jobs)}: {good} verified, {bad} failed", flush=True)
    for _, _, _, c in jobs:
        count(c)
    missing = outside - set(when)
    print(f"{good} certificates verified ({nodes} steps: {dict(sorted(kinds.items()))}), {bad} failed")
    print(f"without a certificate: {len(missing)}")
    if bad or missing:
        sys.exit(1)


if __name__ == "__main__":
    rest(*sys.argv[1:])
