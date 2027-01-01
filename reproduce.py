"""Re-check the computational statements of the paper from the stored data and certificates.

    python reproduce.py [WORKERS=4]

About ten minutes (depends on worker count and disk speed) and under 2 GB of memory.  Every check prints what it found and is compared
with the number stated in the paper.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
WORK = str(HERE / "data" / "n8")
WORKERS = sys.argv[1] if len(sys.argv) > 1 else "4"

CHECKS = [
    ("types of eight lines, from integer coordinates (Proposition 4.1)",
     ["check_realizations.py", WORK, WORKERS],
     ["realizations verified from coordinates: 4132604 types; failed: 0",
      "types without realization: 2336; equal to the members of the 274 + 1 families: True; also realized: 0",
      "total: 4134940 types"]),
    ("final polynomials for the 274 families that are not stretchable (Proposition 4.1)",
     ["bfp.py", "check", WORK],
     ["certificates verified exactly: 274 families (2331 classes); failed: 0"]),
    ("the family that needs sqrt(5) (Lemma 4.2)",
     ["sqrt5_family.py", WORK],
     ["sqrt(5) family: OK"]),
    ("anchor lemma for at most seven lines (Proposition A.3(a))",
     ["connect.py", "small"],
     ["n=7: 37830 classes, 37792 reduced directly, 38 via another line at infinity, 0 open"]),
    ("connectivity certificates (Propositions A.15 and A.16)",
     ["certcheck.py", WORK, WORKERS],
     ["12832 families without an anchor; 12832 certificates", "12832 certificates verified (43526 steps", "0 failed", "without a certificate: 0"]),
]


def main():
    passed = 0
    for title, args, expect in CHECKS:
        print(f"== {title}\n$ python src/{' '.join(a.replace(str(HERE) + '/', '') for a in args)}", flush=True)
        out = subprocess.run([sys.executable, *args], cwd=SRC, capture_output=True, text=True)
        text = out.stdout + out.stderr
        for line in text.strip().splitlines()[-5:]:
            print("   ", line)
        ok = out.returncode == 0 and all(e in text for e in expect)
        passed += ok
        print("    ->", "OK" if ok else "FAILED", flush=True)
    print(f"{passed} of {len(CHECKS)} checks passed")
    sys.exit(0 if passed == len(CHECKS) else 1)


if __name__ == "__main__":
    main()
