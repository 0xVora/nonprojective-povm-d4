"""
Step 2: Reproduce Cobucci et al. (PRL 136, 060201, 2026) benchmarks in d=2, 3, 4
AND immediately probe our first structured d=4 candidate families!
"""

import time
import numpy as np
from sdp_engine import (
    make_sic_d2,
    make_hesse_sic_d3,
    make_norrell_sic_d3,
    make_sic_d4,
    make_flagged_povm,
    verify_povm,
)
from mosek_fast_sdp import fast_solve_depol_sdp as solve_depol_sdp


def make_direct_sum(E1, E2):
    d1, d2 = E1[0].shape[0], E2[0].shape[0]
    d = d1 + d2
    out = []
    for E in E1:
        M = np.zeros((d, d), dtype=np.complex128)
        M[:d1, :d1] = E
        out.append(M)
    for E in E2:
        M = np.zeros((d, d), dtype=np.complex128)
        M[d1:, d1:] = E
        out.append(M)
    return out


def make_tensor_product(E1, E2):
    return [np.kron(A, B) for A in E1 for B in E2]


def make_d4_mub_povm(k_bases=5):
    """Uniform mixture of k_bases mutually unbiased bases in d=4 (4*k_bases outcomes)."""
    # Standard 5 MUBs in C^4 = C^2 x C^2
    I = np.eye(2, dtype=np.complex128)
    H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    # 5 MUBs for 2 qubits (Lawrence-Brukner-Zeilinger / Bandyopadhyay)
    # Basis 0: computational
    B0 = np.eye(4, dtype=np.complex128)
    # Basis 1: H x H
    B1 = np.kron(H, H)
    # Basis 2: (SH) x (SH)
    B2 = np.kron(S @ H, S @ H)
    # Basis 3 & 4: entangled MUBs
    B3 = 0.5 * np.array([
        [1,  1,  1,  1],
        [1,  1, -1, -1],
        [1, -1,  1j, -1j],
        [1, -1, -1j,  1j],
    ], dtype=np.complex128).T  # columns are basis states? Let's verify unitarity & MUBness
    # Use clean standard 5 MUBs in C^4:
    # B3: eigenstates of {XZ, ZX, YY}, B4: eigenstates of {XY, YZ, ZX?}
    # Compute directly as eigenvectors of commuting Pauli triples:
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    triples = [
        (np.kron(Z, I), np.kron(I, Z)),
        (np.kron(X, I), np.kron(I, X)),
        (np.kron(Y, I), np.kron(I, Y)),
        (np.kron(X, Y), np.kron(Y, Z)),
        (np.kron(Y, X), np.kron(Z, Y)),
    ]
    bases = []
    for A, B in triples[:k_bases]:
        # Joint eigenbasis via generic linear combo
        M = A + 1.7320508 * B
        _, vecs = np.linalg.eigh(M)
        bases.append(vecs)
    # Verify MUB property
    for i in range(len(bases)):
        for j in range(i + 1, len(bases)):
            ov = np.abs(bases[i].conj().T @ bases[j]) ** 2
            assert np.allclose(ov, 0.25, atol=1e-10), f"Not MUB ({i},{j}): {ov}"
    E = []
    for B in bases:
        for col in range(4):
            v = B[:, col]
            E.append((1.0 / len(bases)) * np.outer(v, v.conj()))
    return E


def make_icosahedron_d3():
    """6-outcome real ETF in R^3 (diametral pairs of regular icosahedron)."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    vecs = np.array([
        [0, 1, phi],
        [0, 1, -phi],
        [1, phi, 0],
        [1, -phi, 0],
        [phi, 0, 1],
        [-phi, 0, 1],
    ], dtype=np.complex128)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    return [0.5 * np.outer(v, v.conj()) for v in vecs]


def make_simplex_d4():
    """5-outcome regular simplex ETF in R^4."""
    # Vertices of regular 4-simplex in R^4:
    vecs = np.array([
        [1, 1, 1, -1 / np.sqrt(5)],
        [1, -1, -1, -1 / np.sqrt(5)],
        [-1, 1, -1, -1 / np.sqrt(5)],
        [-1, -1, 1, -1 / np.sqrt(5)],
        [0, 0, 0, 4 / np.sqrt(5)],
    ], dtype=np.complex128)
    # Center and normalize
    vecs = vecs - vecs.mean(axis=0, keepdims=True)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    return [(4.0 / 5.0) * np.outer(v, v.conj()) for v in vecs]


def make_24cell_d4():
    """12-outcome tight frame from the 24-cell vertices (diametral pairs) in R^4."""
    vecs = []
    # 4 coordinate axes + 8 half-integer vectors (+-1,+-1,+-1,+-1)/2 up to sign
    for i in range(4):
        v = np.zeros(4, dtype=np.complex128)
        v[i] = 1.0
        vecs.append(v)
    for s1 in (1, -1):
        for s2 in (1, -1):
            for s3 in (1, -1):
                vecs.append(0.5 * np.array([1, s1, s2, s3], dtype=np.complex128))
    return [(4.0 / 12.0) * np.outer(v, v.conj()) for v in vecs]


def main():
    benchmarks = [
        ("d=2 SIC2 (exact sqrt(2/3)=0.81649658)", make_sic_d2()),
        ("d=3 Hesse SIC (exact 0.79311815)", make_hesse_sic_d3()),
        ("d=3 Norrell SIC (paper: 0.8058)", make_norrell_sic_d3()),
        ("d=3 Icosahedron real ETF (6 outcomes)", make_icosahedron_d3()),
        ("d=3 fSIC2 (paper: 0.7985)", make_flagged_povm(make_sic_d2(), 3)),
        ("d=4 fSIC2 (paper: 0.7856)", make_flagged_povm(make_sic_d2(), 4)),
        ("d=4 fSIC3 [Flagged Hesse SIC] (paper: 0.78233002)", make_flagged_povm(make_hesse_sic_d3(), 4)),
        ("d=4 SIC4 [4a] (paper: 0.8255)", make_sic_d4()),
        # Structured d=4 probes
        ("d=4 PROBE: SIC2 (+) SIC2 (8 outcomes)", make_direct_sum(make_sic_d2(), make_sic_d2())),
        ("d=4 PROBE: SIC2 (x) SIC2 (16 outcomes)", make_tensor_product(make_sic_d2(), make_sic_d2())),
        ("d=4 PROBE: Flagged Norrell SIC3 (10 outcomes)", make_flagged_povm(make_norrell_sic_d3(), 4)),
        ("d=4 PROBE: Flagged Icosahedron d=3 (7 outcomes)", make_flagged_povm(make_icosahedron_d3(), 4)),
        ("d=4 PROBE: Regular 4-Simplex (5 outcomes)", make_simplex_d4()),
        ("d=4 PROBE: 24-cell tight frame (12 outcomes)", make_24cell_d4()),
        ("d=4 SANITY: 3 MUBs mixture (must be 1.0)", make_d4_mub_povm(3)),
    ]

    print(f"{'Name':<52} | {'n':>2} | {'v_SDP':>11} | {'dual_chk':>11} | {'proj?':>5} | {'time':>6}")
    print("-" * 105)
    for name, E in benchmarks:
        verify_povm(E)
        t0 = time.time()
        res = solve_depol_sdp(E)
        dt = time.time() - t0
        print(
            f"{name:<52} | {len(E):>2} | {res['v']:>11.8f} | {res.get('dual_check_v', np.nan):>11.8f} | "
            f"{str(res.get('is_exact_projective', False)):>5} | {dt:>5.2f}s"
        )


if __name__ == "__main__":
    main()
