# Global and Unrestricted Local Optimality of Flagged SIC-POVMs, Exact All-Dimension Phase Transitions, Collinearity Barriers, and Universal Projective Simulability Bounds

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24740534.svg)](https://doi.org/10.5281/zenodo.24740534)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release: v1.1.0](https://img.shields.io/badge/Release-v1.1.0-brightgreen.svg)](https://github.com/0xVora/nonprojective-povm-d4/releases/tag/v1.1.0)

**Author:** 0xVora (Independent Researcher)  
**Full Manuscript (23-page REVTeX 4.2 PDF):** [`paper/manuscript.pdf`](paper/manuscript.pdf)  
**Permanent Archive (Zenodo):** [10.5281/zenodo.24740534](https://doi.org/10.5281/zenodo.24740534) (Version `v1.1.0`: [10.5281/zenodo.24744541](https://doi.org/10.5281/zenodo.24744541); `v1.0.0`: [10.5281/zenodo.24740535](https://doi.org/10.5281/zenodo.24740535))

Complete, independently machine-verified mathematical proofs and interval-arithmetic certificates addressing **Open Quantum Problems N22** (*The most non-projective qutrit and ququart measurements*, originating from Cobucci *et al.*, *Phys. Rev. Lett.* **136**, 060201 (2026), `arXiv:2508.03652`).

## Main Rigorous Results (9 Independent Proof Verifiers)

1. **Theorem 1 — Global Optimality of the Flagged Hesse SIC over All $d = 4$ Flagged 3D Weyl–Heisenberg Covariant POVMs (`proofs/certify_local_hesse_d4.py`, `proofs/verify_global_d4_certificate.py`, `proofs/verify_symbolic_derivatives.py`):**
   For every unit fiducial vector $|\psi\rangle \in \mathbb{C}^3$, $v^*(\mathbf{E}_f(\psi)) \ge v_4^* = 0.782330022833055619\dots$, with equality **if and only if** $|\psi\rangle$ belongs to the **81-element Hesse SIC fiducial set** (Orbit 1 of size 9, Orbit 2 of size 72 under $\mathrm{PC}(3)$). Certified by 50-digit `mpmath.iv` Krawczyk local proofs and a **zero-solver, zero-matrix-inversion 25-digit `mpmath.iv` verifier** over `31,585` leaf boxes (`29.3 MB` certificate, min slack $\ge 1.936\times 10^{-5} > 0$, all 9 coordinates / 32 Jacobian / 64 Hessian entries symbolically audited).

2. **Theorem 1b — Exact Closed-Form Algebraic Solution of Cobucci Appendix E.2 Eq. (65) for All $d \ge 3$ and Breakdown at $d \ge 24$ (`proofs/exact_fsic3_algebra.py`):**
   Symbolic elimination over $\mathbb{Q}(2\cos(\pi/18))$ collapses Cobucci Eq. (64)–(65) to an explicit quadratic over $\mathbb{Q}(\cos(\pi/9))$ for every $d \ge 3$, yields the irreducible degree-6 rational minimal polynomial of $v_4^*$, corrects a phase sign typo in Eq. (55), and proves the ansatz admits **no real solution for any $d \ge 24$** ($d_{\mathrm{crit}} = 23.1867596\dots$).

3. **Theorem 2 — Infinite Blind-Spot Families of Cobucci Eq. (3) & Level-2 Moment-SDP, and Universal Noncommutative Tracial SOS Bounds (`proofs/prove_ancilla_and_directsum.py`, `src/verify_sic2_tensor_theorem.py`, `src/track_a_d4_blindspot_search.py`):**
   - Single-operator Hermitian square proves $v^*(\mathbf{E}_{\mathrm{SIC2}} \otimes I_m) \le \sqrt{3}/2$ for all $m \ge 1$, saturated for every even $m = 2r$ ($d = 4r \ge 4$) with exact Eq. (3) gap $1 - \sqrt{3}/2 \approx 0.133975$ ($v_{\mathrm{SDP}} = 1$). Splitting one rank-2 effect yields a 5-outcome `[1,1,2,2,2]` blind spot ($v_{\mathrm{SDP}} = 0.888798$, $v_{\mathrm{L2}} = 0.878982$, $v^* \le \sqrt{3}/2$) where even Level-2 Moment-SDP leaves a residual gap $\ge 0.012957$.
   - Three-operator tracial SOS proves $v^*(\mathbf{E}_{\mathrm{Trine2}} \otimes I_m) = \sqrt{3}/2$ for all $m \ge 1$, with maximal Eq. (3) failure $v_{\mathrm{SDP}} = 1$ for every $m = 3r$ ($d = 6r \ge 6$, only 3 outcomes).

4. **Theorem 3 — Complete All-$d$ Exact Solution of Flagged Qubit SIC $\mathbf{E}_{\mathrm{fSIC2}}^{(d)}$, $C^1$ Phase Transition at $d^* = 13(2+\sqrt{3}) \approx 48.52$, and Lossless Direct-Sum Simulation (`proofs/prove_ancilla_and_directsum.py`):**
   Both $(d-2)$-flag and single-flag versions coincide identically for all $d \ge 3$: Cobucci Eq. (48) is exact for $3 \le d \le 48$, undergoes a $C^1$ phase transition at $d^* = 13(2+\sqrt{3}) \approx 48.5167$, and **strictly fails for all $d \ge 49$**, where $v^*(\mathbf{E}_{\mathrm{fSIC2}}^{(d)}) = \frac{2}{3} + \frac{9-4\sqrt{3}}{3((2\sqrt{3}-3)d + 9-4\sqrt{3})} \to \frac{2}{3} > \frac{3-\sqrt{3}}{2}$. Skew-Hadamard unitaries and a 3-block Naimark+Rank-1 primitive lift exact lossless equality $v^*(\mathbf{E}_{\mathrm{SIC2}}^{\oplus K}) = v^*(\mathbf{E}_{\mathrm{fSIC2}}^{(2K)})$ across both regimes with limit $\frac{2}{3}$.

5. **Theorem 4 — Complete All-$d$ Exact Solution of Flagged Hesse SIC $\mathbf{E}_{\mathrm{fSIC3}}^{(d)}$, Universal $\frac{2}{3}$ Qutrit SIC Limit, and the High-Dimensional Collinearity Barrier (`proofs/prove_fsic3_alld_and_collinearity.py`):**
   - **Flagged Hesse SIC ($\forall\, d \ge 4$, both single-flag & $(d-3)$-flag):** Cobucci Eq. (65) is exact for $4 \le d \le 12$, undergoes an exact $C^1$ transition at $d_3^* = \frac{6\cos(\pi/9)+5}{2\cos(\pi/9)-1} = 12.09726434\dots$ ($3x^3 - 27x^2 - 111x - 17 = 0$), and **strictly fails for all $d \ge 13$**, collapsing to the exact rational law $v^*(\mathbf{E}_{\mathrm{fSIC3}}^{(d)}) = \frac{2d+9}{3(d+3)} = \frac{2}{3} + \frac{1}{d+3} \to \frac{2}{3}$.
   - **All 3D WH3-SICs ($\forall\, \theta \in [0,\pi/6]$, $\forall\, d \ge 4$):** $\frac{2(d-3)}{3(d-2)} \le v^*(\mathbf{E}_{\mathrm{fSIC3}(\theta)}^{(d)}) \le \frac{2d+9}{3(d+3)} \to \frac{2}{3}$.
   - **Collinearity Barrier & Breaking $\frac{2}{3}$:** Every $d_0$-SIC satisfies $\frac{2}{d_0+1} \le v_\infty(\mathbf{E}_{\mathrm{fSIC}_{d_0}}) \le \frac{d_0+1}{2d_0}$ (proving all $d_0 \ge 4$ SICs strictly break $\frac{2}{3}$): $\mathbf{E}_{\mathrm{fSIC4}}^{(d)}$ has exact degree-8 limit $0.56459658\dots < \frac{5}{8} < \frac{2}{3}$. Even in $d_0 = 3$, the non-collinear Fano-7 complex ETF breaks $\frac{2}{3}$ with limit $\frac{10-\sqrt{21}}{9} = 0.60193603\dots$ (certified finite-$d$ bound $v^*(\mathbf{E}_{\mathrm{fFano7}}^{(120)}) \le 0.666549 < \frac{2}{3}$), contrasted with the 3D icosahedron real ETF ($\frac{5-\sqrt{5}}{4} = 0.690983 > \frac{2}{3}$).

6. **Theorem 5 — Unrestricted 144D Local Strict Optimality of $\mathbf{E}_{\mathrm{fSIC3}}$ in $d = 4$ (`proofs/certify_unrestricted_local_fsic3_d4.py`):**
   Dropping **all** symmetry, flagging, and rank-1 assumptions, a zero-solver, zero-`float()` `mpmath.iv` Banach-contraction proof ($\kappa_T \le 0.0801 < 0.5$) via the 432-element $\mathrm{PC}(3)\times\mathbb{Z}_2$ orbit, two polar-enclosed boundary flag-trace PVMs, and exact 54D curvature-corrected Hessian spectrum (14 gauge zeros + 40 positive eigenvalues $\lambda_{\min} \ge 0.102022$) certifies $v^*(\mathbf{E}) > v_4^*$ for every 10-outcome $d=4$ POVM (arbitrary ranks!) within $0 < \operatorname{dist}_{U(4)}(\mathbf{E}, \mathbf{E}_{\mathrm{fSIC3}}) \le 2 \times 10^{-8}$.

7. **Theorem 6 — Unrestricted $d = 3$ Universal Analytical Lower Bounds & Exact Global Resolution of $n = 3, 4$ (`proofs/prove_d3_unrestricted.py`):**
   - **Universal lower bound ($\forall\, d \ge 2$):** 5-line Bootstrap Schur-Complement + Pairwise-Hodge proves $v_d \ge \frac{2}{d} - \frac{2-\sqrt{2}}{2(d-1)}$, giving **$v_3 \ge \frac{2+3\sqrt{2}}{12} = 0.520220\dots > \frac{1}{2}$** ($+56.1\%$ over $1/3$) and **$v_4 \ge \frac{1+\sqrt{2}}{6} = 0.402369\dots$** ($+60.9\%$ over $1/4$).
   - **Exact $n = 3, 4$ resolution in $d = 3$:** Every 4-outcome rank-1 and every unrestricted 3-outcome $d=3$ POVM (arbitrary ranks) satisfies $v^*(\mathbf{E}) \ge \frac{16+18\sqrt{2}}{49} = 0.846037635\dots > v_{\mathrm{Hesse}}$ (unique rank-1 equality at Flagged Qubit Trine), certified via SymPy + $\mathbb{Q}(\sqrt{2},\sqrt{3})$ + 20–25 digit `mpmath.iv` over 2,738 exact `Fraction` leaves.
   - **Cauchy–Binet `DPP-PGM` exactness & 8-line Double-Cone SIC benchmark:** `DPP-PGM` is exact on both Tetrahedron ($8/9$) and Hesse SIC ($v_{\mathrm{Hesse}}$ to `2.49e-56`), and our analytical 8-line Double-Cone Qubit SIC tight frame achieves $v^* = 0.803272$, strictly beating Norrell SIC ($0.805764$).

## Repository Layout

- `proofs/` — 9 self-contained symbolic and interval-arithmetic proof/verification scripts:
  - `exact_fsic3_algebra.py` — Theorem 1b.
  - `verify_symbolic_derivatives.py` — SymPy audit of all 9 coordinates, 32 Jacobian, and 64 Hessian entries in `verify_global_d4_certificate.py`.
  - `certify_local_hesse_d4.py` — Theorem 1 Local (50-digit `mpmath.iv`, all 81 Hesse fiducials).
  - `generate_global_d4_certificate.py` — 8-core branch-and-certify generator for Theorem 1.
  - `verify_global_d4_certificate.py` — Theorem 1 Global (zero-solver, zero-inversion 25-digit `mpmath.iv`).
  - `prove_ancilla_and_directsum.py` — Theorems 2 & 3 (tracial SOS, blind spots, all-$d$ $\mathbf{E}_{\mathrm{fSIC2}}^{(d)}$ phase transition & direct-sum).
  - `prove_fsic3_alld_and_collinearity.py` — Theorem 4 (all-$d$ $\mathbf{E}_{\mathrm{fSIC3}}^{(d)}$, universal $\frac{2}{3}$ qutrit SIC limit, Collinearity Barrier).
  - `certify_unrestricted_local_fsic3_d4.py` — Theorem 5 (zero-solver `mpmath.iv` 144D unrestricted local optimality in $d = 4$).
  - `prove_d3_unrestricted.py` — Theorem 6 (universal $v_d$ bounds, `DPP-PGM`, exact $n = 3, 4$ $d = 3$ global resolution).
- `certificates/` — Self-contained binary certificates (`global_d4_flagged_wh3_certificate.npz`, `d4_pvm_generators_warm.npz`).
- `tests/run_all_verifications.py` — End-to-end master runner executing all 9 proof verifiers from scratch.
- `paper/` — Complete 23-page self-contained REVTeX 4.2 manuscript (`manuscript.pdf`, `manuscript.tex`, `references.bib`, `manuscript.bbl`), vector figure generator (`generate_figures.py`), 4 vector PDF figures (`figures/`), and Markdown summary (`manuscript.md`).
- `results/` — Detailed track summaries (`track_a_summary.md`, `track_b_summary.md`, `track_c_summary.md`) and full verification log (`verification_summary.txt`).
- `src/` — Exploratory SDP engines, projective oracles, track discovery scripts (`track_a_*`, `track_b_*`, `track_c_*`), and 2-copy operator verification (`verify_sic2_tensor_theorem.py`).

## Reproducing All 9 Proofs

```bash
python tests/run_all_verifications.py
```

Note that `certify_local_hesse_d4.py`, `verify_global_d4_certificate.py`, and `certify_unrestricted_local_fsic3_d4.py` require **only** `numpy` and `mpmath` (zero LP/SDP solvers needed).

## License

This repository is released under the [MIT License](LICENSE).

## Citation

If you use these proofs, certificates, or scripts in your research, please cite this repository via [`CITATION.cff`](CITATION.cff) or the Zenodo archive:

- Concept DOI (latest version): `10.5281/zenodo.24740534` (https://doi.org/10.5281/zenodo.24740534)
- Version `v1.1.0` DOI: `10.5281/zenodo.24744541` (https://doi.org/10.5281/zenodo.24744541)
- Version `v1.0.0` DOI: `10.5281/zenodo.24740535` (https://doi.org/10.5281/zenodo.24740535)
