"""Sweep enumeration for larger n with bounded memory.

Usage: python sweep_big.py N WORKDIR [WORKERS=20] [DEPTH=5]

Work is split into (composition, first DEPTH moves) tasks.  Each worker
returns its canonical records grouped into hash shards; the parent only
appends them to WORKDIR/raw_XX.bin.  A second pass removes duplicates one
shard at a time and writes WORKDIR/classes_XX.bin.
"""
from __future__ import annotations

import sys
import time
from multiprocessing import Pool
from pathlib import Path

from arrangements import _bracelet_min, _compositions, canon
from store import NSHARD, enc, pack, shard_of, unpack


def _moves(order, block_of, n):
    for p in range(n - 1):
        q = p
        while q < n - 1 and block_of[order[q]] < block_of[order[q + 1]]:
            q += 1
            yield p, q


def prefixes(comp, depth):
    """All normal-form move prefixes of the given depth (shorter if the word ends)."""
    n = sum(comp)
    block_of = [k for k, s in enumerate(comp) for _ in range(s)]
    order = list(range(n))
    path = []

    def rec(last_p):
        if len(path) == depth:
            yield tuple(path)
            return
        any_move = False
        for p, q in list(_moves(order, block_of, n)):
            any_move = True
            if q < last_p:
                continue
            seg = order[p:q + 1]
            order[p:q + 1] = seg[::-1]
            path.append((p, q))
            yield from rec(p)
            path.pop()
            order[p:q + 1] = seg
        if not any_move:
            yield tuple(path)

    yield from rec(-1)


def task(args):
    comp, prefix = args
    n = sum(comp)
    block_of = [k for k, s in enumerate(comp) for _ in range(s)]
    order = list(range(n))
    seqs = [[] for _ in range(n)]
    last = -1
    for p, q in prefix:
        seg = order[p:q + 1]
        v = tuple(sorted(seg))
        for x in seg:
            seqs[x].append(v)
        order[p:q + 1] = seg[::-1]
        last = p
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
                if q < last_p:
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
            out.add(enc(canon((comp, tuple(tuple(s) for s in seqs)))))

    dfs(last)
    groups = [[] for _ in range(NSHARD)]
    for r in out:
        groups[shard_of(r)].append(r)
    return words, [pack(g) for g in groups]


def main(n, workdir, workers=20, depth=5):
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks = [(comp, pre) for comp in _compositions(n) if _bracelet_min(comp) for pre in prefixes(comp, depth)]
    print(f"n={n}: {len(tasks)} tasks, {workers} workers", flush=True)
    files = [(work / f"raw_{s:02d}.bin").open("wb") for s in range(NSHARD)]
    words = recs = done = 0
    with Pool(workers, maxtasksperchild=200) as pool:
        for w, blobs in pool.imap_unordered(task, tasks, chunksize=4):
            words += w
            for f, b in zip(files, blobs):
                if b:
                    f.write(b)
                    recs += 1
            done += 1
            if done % 5000 == 0:
                print(f"  {done}/{len(tasks)} tasks, {words} words  [{time.time() - t0:.0f}s]", flush=True)
    for f in files:
        f.close()
    total = 0
    for s in range(NSHARD):
        raw = work / f"raw_{s:02d}.bin"
        uniq = set(unpack(raw.read_bytes()))
        (work / f"classes_{s:02d}.bin").write_bytes(pack(sorted(uniq)))
        raw.unlink()
        total += len(uniq)
    print(f"n={n}: {words} sweep words -> {total} classes  [{time.time() - t0:.0f}s]", flush=True)
    (work / "count.txt").write_text(f"{total}\n")


if __name__ == "__main__":
    a = sys.argv
    main(int(a[1]), a[2], *(int(x) for x in a[3:]))
