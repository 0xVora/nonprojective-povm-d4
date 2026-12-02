r"""
Master end-to-end verification suite for all theorems in the repository.

Runs every independent symbolic and interval-arithmetic verifier from scratch:
  1. proofs/exact_fsic3_algebra.py               — Theorem 1b (exact closed-form quadratic for all d,
                                                   degree-6 minimal polynomial of v_4^*, breakdown at d >= 24)
  2. proofs/verify_symbolic_derivatives.py       — Theorem 1 Derivative Audit (9 y, 32 J, 64 H in SymPy)
  3. proofs/certify_local_hesse_d4.py            — Theorem 1 Local (50-digit mpmath.iv around all 81 Hesse fiducials)
  4. proofs/verify_global_d4_certificate.py      — Theorem 1 Global (zero-solver, zero-inversion 25-digit mpmath.iv)
  5. proofs/prove_ancilla_and_directsum.py       — Theorems 2 & 3 (noncommutative tracial SOS, Cobucci Eq. (3)
                                                   blind spots, exact all-d fSIC2 phase transition d* = 13(2+sqrt(3)),
                                                   and lossless direct-sum SIC2^{\oplus K})
  6. src/verify_sic2_tensor_theorem.py           — Theorem 2 Supplement (4-line 2-copy operator proof in d = 4)
  7. proofs/prove_fsic3_alld_and_collinearity.py — Theorem 4 (exact all-d fSIC3 solution & C^1 transition d_3* = 12.097,
                                                   rational v*(d) = (2d+9)/(3(d+3)) for all d >= 13, universal 2/3
                                                   limit for all 3D WH3-SICs, and Collinearity Barrier Theorem
                                                   including exact fSIC4 limit 0.564597 and Fano-7 limit 0.601936)
  8. proofs/certify_unrestricted_local_fsic3_d4.py — Theorem 5 (zero-solver mpmath.iv Banach-contraction proof of
                                                   UNRESTRICTED local strict optimality of E_fSIC3 in the full 144D
                                                   10-outcome d = 4 POVM cone, arbitrary ranks, r <= 2e-8)
  9. proofs/prove_d3_unrestricted.py             — Theorem 6 (universal v_d >= 2/d - (2-sqrt(2))/(2(d-1)) breaking
                                                   v_3 > 1/2, Cauchy-Binet DPP-PGM exactness, complete exact global
                                                   resolution of ALL 4-outcome rank-1 and ALL unrestricted 3-outcome
                                                   d = 3 POVMs with v* >= (16+18*sqrt(2))/49 > v_Hesse)
"""

import os
import sys
import time
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON = sys.executable

VERIFIERS = [
    ("Theorem 1b (Exact Closed-Form Algebra of fSIC3 for all d)", os.path.join(ROOT, "proofs/exact_fsic3_algebra.py")),
    ("Theorem 1 Derivative Audit (Exact SymPy check of 9 y, 32 J, 64 H)", os.path.join(ROOT, "proofs/verify_symbolic_derivatives.py")),
    ("Theorem 1 Local (50-digit iv around all 81 Hesse fiducials)", os.path.join(ROOT, "proofs/certify_local_hesse_d4.py")),
    ("Theorem 1 Global (Zero-Solver 25-digit iv Global Certificate)", os.path.join(ROOT, "proofs/verify_global_d4_certificate.py")),
    ("Theorems 2 & 3 (Symbolic SOS, All-d fSIC2 Phase Transition & Direct-Sum)", os.path.join(ROOT, "proofs/prove_ancilla_and_directsum.py")),
    ("Theorem 2 Supplement (4-line 2-copy operator proof in d=4)", os.path.join(ROOT, "src/verify_sic2_tensor_theorem.py")),
    ("Theorem 4 (All-d fSIC3 Exact Solution, d_3*=12.097 & Collinearity Barrier)", os.path.join(ROOT, "proofs/prove_fsic3_alld_and_collinearity.py")),
    ("Theorem 5 (Unrestricted 144D Local Strict Optimality of fSIC3 in d=4)", os.path.join(ROOT, "proofs/certify_unrestricted_local_fsic3_d4.py")),
    ("Theorem 6 (Unrestricted d=3 Universal Bounds & Exact n=3,4 Resolution)", os.path.join(ROOT, "proofs/prove_d3_unrestricted.py")),
]


def main():
    t_all = time.time()
    print("=" * 84)
    print("  MASTER VERIFICATION SUITE — OQP N22 & PROJECTIVE SIMULABILITY IN d >= 4")
    print("=" * 84)
    for idx, (label, path) in enumerate(VERIFIERS, 1):
        rel_path = os.path.relpath(path, ROOT)
        print(f"\n[{idx}/{len(VERIFIERS)}] Running {label} ...")
        print(f"    Script: {rel_path}")
        t0 = time.time()
        res = subprocess.run([PYTHON, "-u", path], capture_output=True, text=True)
        dt = time.time() - t0
        if res.returncode != 0:
            print(f"    FAILED in {dt:.1f}s (exit code {res.returncode})!")
            print(res.stdout)
            print(res.stderr)
            sys.exit(res.returncode)
        lines = [ln for ln in res.stdout.strip().splitlines() if ln.strip()]
        print(f"    PASSED in {dt:.1f}s! Last output lines:")
        for ln in lines[-4:]:
            print(f"      | {ln}")
    print("\n" + "=" * 84)
    print(f"  ALL {len(VERIFIERS)} INDEPENDENT PROOF VERIFIERS PASSED IN {time.time() - t_all:.1f}s!!")
    print("=" * 84)


if __name__ == "__main__":
    main()
