"""Arrangements of at most seven lines: canonical structure and integer coordinates of every type."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "le7"


def _tup(k):
    return (tuple(k[0]), tuple(tuple(tuple(v) for v in sq) for sq in k[1]))


def rows(n):
    """[(key, lines)] for the types of n lines, in the order of the file (the order matters for n = 7)."""
    return [(_tup(r["key"]), [tuple(l) for l in r["lines"]]) for r in json.loads((DATA / f"level_{n}.json").read_text())]


def load_levels(nmax=7):
    """{n: {key: [(None, lines)]}}"""
    return {n: {k: [(None, lines)] for k, lines in rows(n)} for n in range(nmax + 1)}
