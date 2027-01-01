"""Search for the connectivity certificates of Proposition A.16.

The search runs in rounds, one per number of vanishing brackets, in decreasing order, and then
over everything still open until a round finds nothing new.  A certificate found in round r may
refer to another family only if the anchor lemma covers it or it received a certificate in an
earlier round, so the references are well founded.

usage: python prove_rest.py WORKDIR OUT.txt [WALLS=4] [WORKERS=8]
output: OUT.txt, lines "round P hexrecord certificate"
"""
import json
import sys
import time
from pathlib import Path

import logwall as lw

N = 9


def _job(args):
    rec, walls = args
    from bfp import chirotope
    from connect import sign_table
    from store import dec
    sg = sign_table(chirotope(dec(rec)), N)
    memo = {}
    return rec, lw.conn(sg, walls, memo)


def main(workdir, outfile, walls=4, workers=8):
    from multiprocessing import get_context
    from bfp import chirotope
    from store import dec, unpack
    work = Path(workdir)
    walls, workers = int(walls), int(workers)
    nonreal = set(unpack((work / "nonstretch_274.bin").read_bytes()))
    sqrt5 = set(unpack((work / "sqrt5_family.bin").read_bytes()))
    lw.ALLFAM = set(unpack((work / "families.bin").read_bytes()))
    lw.NONREAL = nonreal
    open_ = {r for r in unpack((work / "families_without_anchor.bin").read_bytes()) if r not in nonreal} - sqrt5
    level = {r: sum(1 for v in chirotope(dec(r)).values() if v == 0) for r in open_}
    print(len(open_), "families without an anchor", flush=True)
    t0 = time.time()
    rnd = 0
    fh = Path(outfile).open("w")

    def do_round(todo, unproven, mode, label):
        nonlocal rnd
        rnd += 1
        lw.UNPROVEN = set(unproven)                         # workers are forked: they see these globals
        found = {}
        with get_context("fork").Pool(workers, maxtasksperchild=200) as pool:
            for rec, cert in pool.imap_unordered(_job, [(r, walls) for r in sorted(todo)], chunksize=2):
                if cert is not None:
                    found[rec] = cert
                    fh.write(f"{rnd} {mode} {rec.hex()} {json.dumps(cert)}\n")
        fh.flush()
        kinds = {}
        for c in found.values():
            kinds[c[0]] = kinds.get(c[0], 0) + 1
        print(f"round {rnd:2d} ({label}): {len(todo)} tried, {len(found)} certified {kinds}  [{time.time() - t0:.0f}s]", flush=True)
        return set(found)

    for z in sorted(set(level[r] for r in open_), reverse=True):
        open_ -= do_round({r for r in open_ if level[r] == z}, open_, "P", f"{z} vanishing brackets")
    while True:
        new = do_round(open_, open_, "P", "all open")
        open_ -= new
        if not new:
            break
    fh.close()
    print(f"without a certificate: {len(open_)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
