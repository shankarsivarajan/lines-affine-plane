"""Checks for arrangements.py.  Run: python test_arrangements.py"""
import random
import time

from arrangements import canon, structure, wiring_classes, norm_line

A241600 = [1, 1, 2, 4, 9, 47, 791, 37830]
A090338 = [1, 1, 1, 1, 1, 6, 43, 922]


def is_simple(struct):
    blocks, seqs = struct
    return all(s == 1 for s in blocks) and all(len(v) == 2 for sq in seqs for v in sq)


def test_affine_invariance(trials=3000, seed=1):
    """canon() must not change under invertible affine maps (incl. reflections)."""
    rng = random.Random(seed)
    for _ in range(trials):
        n = rng.randint(1, 7)
        lines = set()
        while len(lines) < n:
            # small coefficients => plenty of parallels and multiple points
            a, b, c = rng.randint(-2, 2), rng.randint(-2, 2), rng.randint(-2, 2)
            if a or b:
                lines.add(norm_line(a, b, c))
        lines = list(lines)
        key = canon(structure(lines))
        while True:
            p, q, r, s = (rng.randint(-4, 4) for _ in range(4))
            if p * s - q * r:
                break
        e, f = rng.randint(-3, 3), rng.randint(-3, 3)
        # substitute x = p x' + q y' + e, y = r x' + s y' + f
        mapped = [norm_line(a * p + b * r, a * q + b * s, c - a * e - b * f) for a, b, c in lines]
        rng.shuffle(mapped)
        assert canon(structure(mapped)) == key, (lines, mapped)
    print(f"affine invariance: {trials} random arrangements OK")


def test_wiring_counts(nmax=6):
    for n in range(nmax + 1):
        t = time.time()
        st = {}
        cls = wiring_classes(n, st)
        simple = sum(is_simple(c) for c in cls)
        print(f"n={n}: {len(cls)} classes ({simple} simple) from {st['words']} sweep words, {time.time() - t:.1f}s")
        assert len(cls) == A241600[n], (n, len(cls))
        assert simple == A090338[n], (n, simple)


if __name__ == "__main__":
    import sys
    test_affine_invariance()
    test_wiring_counts(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
