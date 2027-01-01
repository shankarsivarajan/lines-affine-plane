"""Check the count of types of arrangements of eight lines from the stored coordinates (Proposition 4.1).

For every stored realization the canonical structure is recomputed from the integer coefficients
of its eight lines and compared with the record it is filed under.  Then:

  realized      distinct records with a verified realization                 (4132604 expected)
  unrealized    records of data/n8/types_without_realization.bin              (2336 expected)

The unrealized records must be exactly the members, under change of the line at infinity, of the
274 families with a final polynomial and of the family that needs sqrt(5), and none of them may
be realized.  With WORKDIR/work/classes_XX.bin present (written by sweep_big.py), the union of
both lists is also compared with the full enumeration.

A realization is stored as  "record parent a b c": the lines are those of arrangement number
`parent` of data/le7/level_7.json and the line a x + b y = c; or, in extra.jsonl.xz, as a
record with all eight lines.

usage: python check_realizations.py WORKDIR [WORKERS=8]
"""
import json
import lzma
import sys
from multiprocessing import get_context
from pathlib import Path

from arrangements import canon, structure
from levels7 import rows
from store import NSHARD, dec, digest, enc, unpack

WORK = PARENTS = EXTRA = None


def shard(s):
    good = set()
    bad = 0
    with lzma.open(WORK / "realizations" / f"real_{s:02d}.txt.xz", "rt") as fh:
        for line in fh:
            f = line.split()
            lines = PARENTS[int(f[1])] + [(int(f[2]), int(f[3]), int(f[4]))]
            if len(set(lines)) == 8 and enc(canon(structure(lines))).hex() == f[0]:
                good.add(bytes.fromhex(f[0]))
            else:
                bad += 1
    for r, lines in EXTRA:
        if digest(r) % NSHARD != s:
            continue
        if len(set(lines)) == 8 and enc(canon(structure(lines))) == r:
            good.add(r)
        else:
            bad += 1
    unreal = {r for r in UNREAL if digest(r) % NSHARD == s}
    full = WORK / "work" / f"classes_{s:02d}.bin"
    same = (set(unpack(full.read_bytes())) == good | unreal) if full.exists() else None
    return len(good), bad, len(good & unreal), same


def main(workdir, workers=8):
    global WORK, PARENTS, EXTRA, UNREAL
    from projective import Sphere
    WORK = Path(workdir)
    PARENTS = [lines for _, lines in rows(7)]
    EXTRA = []
    with lzma.open(WORK / "realizations" / "extra.jsonl.xz", "rt") as fh:
        for line in fh:
            o = json.loads(line)
            EXTRA.append((bytes.fromhex(o["rec"]), [tuple(l) for l in o["lines"]]))
    UNREAL = set(unpack((WORK / "types_without_realization.bin").read_bytes()))
    reps = list(unpack((WORK / "nonstretch_274.bin").read_bytes())) + list(unpack((WORK / "sqrt5_family.bin").read_bytes()))
    members = {enc(m) for r in reps for m in Sphere(dec(r)).family()}
    fam_ok = members == UNREAL
    real = bad = both = 0
    compared = []
    with get_context("fork").Pool(int(workers)) as pool:
        for g, b, x, same in pool.imap_unordered(shard, range(NSHARD)):
            real += g
            bad += b
            both += x
            compared.append(same)
    print(f"realizations verified from coordinates: {real} types; failed: {bad}")
    print(f"types without realization: {len(UNREAL)}; equal to the members of the 274 + 1 families: {fam_ok}; also realized: {both}")
    print(f"total: {real + len(UNREAL)} types")
    if all(c is not None for c in compared):
        print("equal to the full enumeration in work/classes_XX.bin:", all(compared))
    ok = bad == 0 and both == 0 and fam_ok and all(c is not False for c in compared)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(*sys.argv[1:])
