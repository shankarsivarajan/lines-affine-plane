"""Closure of the class list under change of the line at infinity.

Usage: python projcheck.py WORKDIR [WORKERS=16]

For every class, all siblings (other choices of the line at infinity) must be
in the list.  Also counts projective families (= rank-3 oriented matroids on
n+1 elements up to isomorphism).  Memory-bounded: hashes are routed to shard
files and compared one shard at a time.
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from projective import Sphere
from store import NSHARD, dec, digest, enc, pack, unpack

WORK = None


def init(work):
    global WORK
    WORK = Path(work)


def shard(s):
    sib = [[] for _ in range(NSHARD)]
    fam = [[] for _ in range(NSHARD)]
    n = 0
    for rec in unpack((WORK / f"classes_{s:02d}.bin").read_bytes()):
        n += 1
        f = {enc(x) for x in Sphere(dec(rec)).family()}
        for r in f:
            d = digest(r)
            sib[d % NSHARD].append(d)
        m = min(f)
        if m == rec:                       # emit each family once, from its smallest member
            fam[s].append(rec)
    tmp = WORK / "projcheck"
    for t in range(NSHARD):
        if sib[t]:
            np.array(sorted(set(sib[t])), dtype=np.uint64).tofile(tmp / f"sib_{t:02d}_{s:02d}.u64")
    (tmp / f"fam_{s:02d}.bin").write_bytes(pack(fam[s]))
    return n, len(fam[s])


def compare(t):
    # Compares 64-bit blake2b digests (collision probability ~5e-7 across 4.13M records).
    have = np.array(sorted(digest(r) for r in unpack((WORK / f"classes_{t:02d}.bin").read_bytes())), dtype=np.uint64)
    missing = 0
    for f in sorted((WORK / "projcheck").glob(f"sib_{t:02d}_*.u64")):
        want = np.fromfile(f, dtype=np.uint64)
        missing += int((~np.isin(want, have)).sum())
        f.unlink()
    return missing


if __name__ == "__main__":
    work = Path(sys.argv[1])
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    (work / "projcheck").mkdir(exist_ok=True)
    t0 = time.time()
    with Pool(workers, initializer=init, initargs=(work,)) as pool:
        tot = fams = 0
        for i, (n, f) in enumerate(pool.imap_unordered(shard, range(NSHARD)), 1):
            tot += n
            fams += f
            if i % 8 == 0:
                print(f"  {i}/{NSHARD} shards  [{time.time() - t0:.0f}s]", flush=True)
        missing = sum(pool.imap_unordered(compare, range(NSHARD)))
    print(f"{tot} classes; siblings missing from the list: {missing}; projective families: {fams}  [{time.time() - t0:.0f}s]")
    if missing:
        sys.exit(1)
