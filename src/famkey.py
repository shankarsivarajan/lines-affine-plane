"""From a sign table (chirotope in the conventions of bfp.chirotope, element n = line at
infinity) back to the arrangement structure and its projective-family key.

rebuild(sg) returns the structure, or None when the table is not consistent with any
arrangement of pseudolines in these conventions.  It is exact for every table that is the
chirotope of an arrangement, with the finite lines labelled in any order (selftest).

usage: python famkey.py selftest WORKDIR [COUNT=3000]
       python famkey.py geomtest WORKDIR [PER_SHARD=30]
"""
import random
import sys
from functools import cmp_to_key
from itertools import combinations
from pathlib import Path

from bfp import chirotope
from connect import sign_table

N = 9


class Bad(Exception):
    pass


def _sorted(items, cmp):
    """Sort by a comparator that must be a consistent weak order; raise Bad otherwise."""
    out = sorted(items, key=cmp_to_key(cmp))
    for a, b in combinations(range(len(out)), 2):
        c = cmp(out[a], out[b])
        if c > 0:
            raise Bad
        if c == 0 and any(cmp(out[a], out[t]) != 0 for t in range(a, b + 1)):
            raise Bad
    return out


def rebuild(sg, n1=N):
    n = n1 - 1                                               # element n is the line at infinity
    try:
        lines = list(range(n))
        # slope order: [i j inf] = -1 exactly when slope(i) < slope(j); 0 when parallel
        by_slope = _sorted(lines, lambda i, j: sg[i][j][n])
        classes = []
        for i in by_slope:
            if classes and sg[classes[-1][0]][i][n] == 0:
                classes[-1].append(i)
            else:
                classes.append([i])
        rank = {i: b for b, cl in enumerate(classes) for i in cl}
        order = []
        for b, cl in enumerate(classes):
            if len(cl) > 1:
                # parallel i, j and a transversal k: [i j k] = (q_j - q_i)(m_k - m); order by decreasing q
                def cmpq(i, j, b=b):
                    vals = {sg[i][j][k] * (1 if rank[k] > b else -1) for k in lines if rank[k] != b}
                    if len(vals) != 1:
                        raise Bad
                    v = vals.pop()
                    if v == 0:
                        raise Bad
                    return v                                 # v < 0  <=>  q_i > q_j  <=>  i first
                cl = _sorted(cl, cmpq)
            order.extend(cl)
        new = {old: t for t, old in enumerate(order)}
        new[n] = n
        s2 = [[[0] * n1 for _ in range(n1)] for _ in range(n1)]
        for a in range(n1):
            for b in range(n1):
                for c in range(n1):
                    s2[new[a]][new[b]][new[c]] = sg[a][b][c]
        blk = [rank[i] for i in order]
        seqs = []
        for i in range(n):
            oth = [j for j in range(n) if blk[j] != blk[i]]

            def cmpx(j, k, i=i):
                s = s2[i][j][k]
                if s == 0:
                    return 0
                sij = -1 if i < j else 1
                before = (s * sij > 0) == (k < i)
                return -1 if before else 1
            srt = _sorted(oth, cmpx)
            groups = []
            for j in srt:
                if groups and cmpx(groups[-1][0], j) == 0:
                    groups[-1].append(j)
                else:
                    groups.append([j])
            seqs.append(tuple(tuple(sorted(g + [i])) for g in groups))
        struct = (tuple(len(cl) for cl in classes), tuple(seqs))
        chi = chirotope(struct)
        if any(chi[t] != s2[t[0]][t[1]][t[2]] for t in chi):
            raise Bad
        # every vertex must be listed identically on all its lines
        for i, sq in enumerate(seqs):
            for v in sq:
                if any(v not in seqs[j] for j in v):
                    raise Bad
        return struct
    except (Bad, KeyError, IndexError):
        return None


def _plain_key(sg):
    """Key of a table that is already in the conventions of bfp.chirotope, else None."""
    from projective import Sphere
    from store import enc
    st = rebuild(sg)
    if st is None:
        return None
    sp = Sphere(st)                                          # no exception is caught here: a failure must not
    if sp.euler() != 2:                                      # be mistaken for "not an arrangement"
        return None
    return min(enc(x) for x in sp.family())


def _reoriented(sg, s):
    return [[[sg[a][b][c] * s[a] * s[b] * s[c] for c in range(N)] for b in range(N)] for a in range(N)]


def orientations(sg):
    """Sign vectors s (one per element) under which the brackets with the line at infinity
    could be those of lines written as (slope, -1, intercept) up to one global sign: some
    line i0 has the smallest slope.  Every table realized by nine vectors has such an s."""
    n = N - 1
    out = []
    for i0 in range(n):
        for s0 in (1, -1):
            s = [0] * N
            s[i0] = s0
            s[n] = 1
            ok = True
            for j in range(n):
                if j != i0 and sg[i0][j][n] != 0:
                    s[j] = -sg[i0][j][n] * s0                # [i0 j inf] must become -1
            for j in range(n):
                if s[j] == 0:                                # parallel to i0
                    v = {-sg[j][k][n] * s[k] for k in range(n) if s[k] != 0 and sg[i0][k][n] != 0}
                    v.discard(0)
                    if len(v) != 1:
                        ok = False
                        break
                    s[j] = v.pop()
            if ok and s not in out:
                out.append(s)
    return out


def separated(sg):
    """Every pair of elements lies in a bracket that the table requires to be non-zero."""
    return all(any(sg[a][b][c] in (1, -1) for c in range(N)) for a, b in combinations(range(N), 2))


def family_key(sg):
    """Projective-family key of a table of bracket signs, for ANY orientation of the nine
    vectors and any labelling; None if the table is not the chirotope of an arrangement of
    pseudolines (in particular, if it is not the chirotope of nine pairwise non-parallel vectors).
    """
    k = _plain_key(sg)
    if k is not None:
        return k
    keys = set()
    for s in orientations(sg):
        k = _plain_key(_reoriented(sg, s))
        if k is not None:
            keys.add(k)
    if len(keys) > 1:
        raise RuntimeError("one table, two families")
    return keys.pop() if keys else None


def geomtest(workdir, per_shard=30, seed=1):
    """Family keys from exact coordinates: every stored realization, with the nine vectors
    relabelled and reoriented at random, must give the key of its family."""
    import lzma
    from levels7 import rows as rows7
    from projective import Sphere
    from store import dec, enc
    rnd = random.Random(int(seed))
    parents = [lines for _, lines in rows7(7)]
    ok = plain = 0
    for sh in range(64):
        rows = lzma.open(Path(workdir) / "realizations" / f"real_{sh:02d}.txt.xz", "rt").read().splitlines()
        for row in rnd.sample(rows, min(int(per_shard), len(rows))):
            f = row.split()
            lines = parents[int(f[1])] + [(int(f[2]), int(f[3]), int(f[4]))]
            want = min(enc(x) for x in Sphere(dec(bytes.fromhex(f[0]))).family())
            vec = [(a, b, -c) for a, b, c in lines] + [(0, 0, 1)]
            perm = list(range(N))
            rnd.shuffle(perm)
            sign = [rnd.choice((1, -1)) for _ in range(N)]
            w = [None] * N
            for i in range(N):
                w[perm[i]] = tuple(sign[i] * x for x in vec[i])
            sg = [[[0] * N for _ in range(N)] for _ in range(N)]
            for a in range(N):
                for b in range(N):
                    for c in range(N):
                        if len({a, b, c}) == 3:
                            (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = w[a], w[b], w[c]
                            d = x1 * (y2 * z3 - z2 * y3) - y1 * (x2 * z3 - z2 * x3) + z1 * (x2 * y3 - y2 * x3)
                            sg[a][b][c] = (d > 0) - (d < 0)
            assert separated(sg)
            plain += _plain_key(sg) is not None
            got = family_key(sg)
            assert got == want, (row, perm, sign)
            ok += 1
    print(ok, "realizations: family key recovered from the determinants of relabelled, reoriented vectors;",
          plain, "of them already in the standard orientation")


def selftest(workdir, count=3000):
    from projective import Sphere
    from store import dec, unpack
    rnd = random.Random(5)
    recs = rnd.sample(list(unpack((Path(workdir) / "families.bin").read_bytes())), 4 * int(count))
    recs += list(unpack((Path(workdir) / "families_without_anchor.bin").read_bytes()))[:500]
    rnd.shuffle(recs)
    ok = 0
    for rec in recs[:int(count)]:
        st = dec(rec)
        fam = [x for x in Sphere(st).family()]
        member = rnd.choice(fam)                             # any affine view of the family
        sg = sign_table(chirotope(member), N)
        perm = list(range(N - 1))
        rnd.shuffle(perm)
        perm.append(N - 1)
        s2 = [[[0] * N for _ in range(N)] for _ in range(N)]
        for a in range(N):
            for b in range(N):
                for c in range(N):
                    s2[perm[a]][perm[b]][perm[c]] = sg[a][b][c]
        assert family_key(s2) == rec, rec.hex()
        ok += 1
    print(ok, "families: key recovered from a relabelled chirotope of a random member")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest(*sys.argv[2:])
    if sys.argv[1] == "geomtest":
        geomtest(*sys.argv[2:])
