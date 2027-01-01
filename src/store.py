"""Compact on-disk encoding of canonical structures, sharded by hash.

A record is  [n][c][block sizes...] then for each line [k][k vertex bitmasks].
Files hold length-prefixed records (one byte length).
"""
from __future__ import annotations

from hashlib import blake2b

NSHARD = 64


def enc(key) -> bytes:
    blocks, seqs = key
    out = bytearray([len(seqs), len(blocks)])
    out += bytes(blocks)
    for sq in seqs:
        out.append(len(sq))
        for v in sq:
            m = 0
            for x in v:
                m |= 1 << x
            out.append(m)
    return bytes(out)


def dec(rec: bytes):
    n, c = rec[0], rec[1]
    blocks = tuple(rec[2:2 + c])
    pos = 2 + c
    seqs = []
    for _ in range(n):
        k = rec[pos]
        pos += 1
        seqs.append(tuple(tuple(x for x in range(n) if m >> x & 1) for m in rec[pos:pos + k]))
        pos += k
    return blocks, tuple(seqs)


def digest(rec: bytes) -> int:
    return int.from_bytes(blake2b(rec, digest_size=8).digest(), "big")


def shard_of(rec: bytes) -> int:
    return digest(rec) % NSHARD


def pack(recs) -> bytes:
    out = bytearray()
    for r in recs:
        out.append(len(r))
        out += r
    return bytes(out)


def unpack(blob: bytes):
    pos = 0
    n = len(blob)
    while pos < n:
        k = blob[pos]
        yield blob[pos + 1:pos + 1 + k]
        pos += 1 + k
