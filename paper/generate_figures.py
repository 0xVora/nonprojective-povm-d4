r"""
Generate publication-quality vector PDF figures for the REVTeX 4.2 manuscript.

Outputs in paper/figures/:
  - fig1_phase_transitions.pdf             (Theorems 1b, 3, 4a: all-d C^1 phase transitions of fSIC3 & fSIC2)
  - fig2_collinearity_barrier.pdf          (Theorem 4c: d_0-SIC collinearity sandwich & Fano-7 breaking 2/3)
  - fig3_universal_bounds_and_d3.pdf       (Theorem 6: universal v_d lower-bound ladder & d=3 landscape)
  - fig4_d4_certificates_and_blindspots.pdf (Theorems 1, 2, 5: d=4 global/local certificates & SDP blind spots)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 8.5,
    "axes.labelsize": 8.8,
    "axes.titlesize": 9.1,
    "legend.fontsize": 7.0,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.35,
})

PDF_META = {
    "Title": "",
    "Author": "0xVora",
    "Subject": "",
    "Keywords": "",
    "Creator": "TeX",
    "Producer": "pdfTeX",
    "CreationDate": None,
}


def v_cob65(d_arr):
    C = np.cos(np.pi / 9.0)
    d = np.asarray(d_arr, dtype=float)
    A = d**2 * (1440 * C**2 - 1008 * C - 207) + d * (-864 * C**2 + 432 * C + 162) + 81
    B = d**2 * (-2064 * C**2 + 1416 * C + 330) + d * (4464 * C**2 - 3096 * C - 648) - 162
    D = d**2 * (880 * C**2 - 640 * C - 119) + d * (-3600 * C**2 + 2664 * C + 486) + 81
    disc = B**2 - 4 * A * D
    out = np.full_like(d, np.nan)
    m = disc >= 0
    r1 = (-B[m] + np.sqrt(disc[m])) / (2 * A[m])
    r2 = (-B[m] - np.sqrt(disc[m])) / (2 * A[m])
    out[m] = np.maximum(r1, r2)
    return out


def v_eq48(d_arr):
    d = np.asarray(d_arr, dtype=float)
    eps = 1.0 / (4.0 + d + (d - 2.0) * np.sqrt(3.0) + 2.0 * np.sqrt(6.0 + 2.0 * np.sqrt(3.0) * (d - 2.0)))
    return 1.0 - d * eps


def v_fsic2_reg2(d_arr):
    d = np.asarray(d_arr, dtype=float)
    return 2.0 / 3.0 + (9.0 - 4.0 * np.sqrt(3.0)) / (3.0 * ((2.0 * np.sqrt(3.0) - 3.0) * d + 9.0 - 4.0 * np.sqrt(3.0)))


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.95))
    fig.subplots_adjust(left=0.085, right=0.988, bottom=0.165, top=0.895, wspace=0.25)

    C = np.cos(np.pi / 9.0)
    d3_star = (6.0 * C + 5.0) / (2.0 * C - 1.0)
    v_d3_star = (2.0 * d3_star + 9.0) / (3.0 * (d3_star + 3.0))

    c_d2 = 436 * C**2 - 334 * C - 71
    c_d1 = -2296 * C**2 + 1756 * C + 374
    c_d0 = -3372 * C**2 + 2586 * C + 549
    d_crit = (-c_d1 + np.sqrt(c_d1**2 - 4 * c_d2 * c_d0)) / (2 * c_d2)
    v_dcrit = float(v_cob65(np.array([d_crit - 1e-12]))[0])

    # Panel (a): E_fSIC3^(d)
    d_r1 = np.linspace(4.0, d3_star, 200)
    d_r2 = np.linspace(d3_star, 52.0, 300)
    d_sub = np.linspace(d3_star, d_crit, 300)
    ax1.axvspan(12.5, d_crit, color="#fbeee6", alpha=0.75, zorder=0)
    ax1.axvspan(d_crit, 52.0, color="#f2f3f4", alpha=0.65, zorder=0)

    ax1.plot(d_r1, v_cob65(d_r1), color="#1f4e79", lw=1.6, label=r"Regime I ($4\leq d\leq 12$): Eq. (65)")
    ax1.plot(d_r2, (2.0 * d_r2 + 9.0) / (3.0 * (d_r2 + 3.0)), color="#b02a37", lw=1.6,
             label=r"Regime II ($d\geq 13$): $(2d+9)/[3(d+3)]$")
    ax1.plot(d_sub, v_cob65(d_sub), color="#d97706", ls="--", lw=1.25,
             label=r"Cobucci Eq. (65) ($13\leq d\leq 23$, suboptimal)")
    ax1.axhline(2.0 / 3.0, color="#4b5563", ls=":", lw=1.0, label=r"Asymptotic limit $2/3$")

    ints_r1 = np.arange(4, 13)
    ints_r2 = np.array([13, 14, 16, 20, 23, 24, 30, 40, 50])
    ax1.scatter(ints_r1, v_cob65(ints_r1), s=14, color="#1f4e79", zorder=4)
    ax1.scatter(ints_r2, (2.0 * ints_r2 + 9.0) / (3.0 * (ints_r2 + 3.0)), s=14, color="#b02a37", zorder=4)
    ax1.scatter([d3_star], [v_d3_star], s=42, marker="D", color="#eab308", edgecolor="black", lw=0.6, zorder=5)
    ax1.scatter([d_crit], [v_dcrit], s=28, marker="X", color="#d97706", edgecolor="black", lw=0.5, zorder=5)

    ax1.axvline(d3_star, color="#6b7280", ls="--", lw=0.75, alpha=0.7)
    ax1.axvline(d_crit, color="#d97706", ls="-.", lw=0.75, alpha=0.7)
    ax1.annotate(r"$d_3^* \approx 12.10$" + "\n" + r"($C^1$ transition)",
                 xy=(d3_star, v_d3_star), xytext=(4.3, 0.696),
                 fontsize=6.9, arrowprops=dict(arrowstyle="->", lw=0.65, color="#374151"))
    ax1.annotate(r"$d_{\mathrm{crit}} \approx 23.19$" + "\n" + r"(no real root $d\geq 24$)",
                 xy=(d_crit, v_dcrit), xytext=(25.8, 0.671),
                 fontsize=6.8, arrowprops=dict(arrowstyle="->", lw=0.65, color="#b45309"))

    ax1.set_xlim(3.2, 52.0)
    ax1.set_ylim(0.658, 0.806)
    ax1.set_xlabel(r"Hilbert-space dimension $d$")
    ax1.set_ylabel(r"Critical visibility $v^*(\mathbf{E}_{\mathrm{fSIC3}}^{(d)})$")
    ax1.set_title(r"(a) Flagged Hesse SIC $\mathbf{E}_{\mathrm{fSIC3}}^{(d)}$ ($d\geq 4$)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, edgecolor="#d1d5db", fontsize=6.6)

    # Clean inset using ax1.inset_axes (in axes fraction coordinates)
    ax_in = ax1.inset_axes([0.58, 0.30, 0.38, 0.27])
    di = np.linspace(11.0, 23.186, 200)
    v_true_i = np.where(di <= d3_star, v_cob65(di), (2.0 * di + 9.0) / (3.0 * (di + 3.0)))
    ax_in.plot(di, v_true_i - v_cob65(di), color="#b02a37", lw=1.2)
    ax_in.axvline(d3_star, color="#6b7280", ls="--", lw=0.6)
    ax_in.set_xlim(11.0, 23.5)
    ax_in.set_ylim(-0.001, 0.032)
    ax_in.set_title(r"Gap $v^* - v_{\mathrm{Eq.(65)}}$", fontsize=6.4, pad=2)
    ax_in.tick_params(labelsize=5.9)

    # Panel (b): E_fSIC2^(d) and direct sum SIC2^{\oplus K}
    d2_star = 13.0 * (2.0 + np.sqrt(3.0))
    v_d2_star = (15.0 + 13.0 * np.sqrt(3.0)) / 54.0
    d_a = np.linspace(3.0, d2_star, 250)
    d_b = np.linspace(d2_star, 130.0, 300)
    ax2.axvspan(d2_star, 130.0, color="#eef2ff", alpha=0.65, zorder=0)

    ax2.plot(d_a, v_eq48(d_a), color="#1f4e79", lw=1.6, label=r"Regime I ($3\leq d\leq 48$): Eq. (48)")
    ax2.plot(d_b, v_fsic2_reg2(d_b), color="#0f766e", lw=1.6, label=r"Regime II ($d\geq 49$): exact $v_{\mathrm{II}}(d)$")
    ax2.plot(d_b, v_eq48(d_b), color="#d97706", ls="--", lw=1.2, label=r"Cobucci Eq. (48) ($d\geq 49$, suboptimal)")
    ax2.axhline(2.0 / 3.0, color="#0f766e", ls=":", lw=1.0, label=r"True limit $2/3 \approx 0.6667$")
    ax2.axhline((3.0 - np.sqrt(3.0)) / 2.0, color="#d97706", ls="-.", lw=0.9,
                label=r"Eq. (48) limit $(3-\sqrt{3})/2 \approx 0.6340$")

    K_r1 = np.array([2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24])
    K_r2 = np.array([48, 60])
    ax2.scatter(2 * K_r1, v_eq48(2 * K_r1), s=21, facecolors="none", edgecolors="#1f4e79", lw=1.0,
                zorder=5, label=r"Direct sum $\mathbf{E}_{\mathrm{SIC2}}^{\oplus K}$ ($d=2K$)")
    ax2.scatter(2 * K_r2, v_fsic2_reg2(2 * K_r2), s=23, facecolors="none", edgecolors="#0f766e", lw=1.1, zorder=5)
    ax2.scatter([d2_star], [v_d2_star], s=42, marker="D", color="#eab308", edgecolor="black", lw=0.6, zorder=6)
    ax2.axvline(d2_star, color="#6b7280", ls="--", lw=0.75, alpha=0.7)
    ax2.annotate(r"$d^* = 13(2+\sqrt{3}) \approx 48.52$" + "\n" + r"($C^1$ transition)",
                 xy=(d2_star, v_d2_star), xytext=(54.0, 0.703),
                 fontsize=6.8, arrowprops=dict(arrowstyle="->", lw=0.65, color="#374151"))

    ax2.set_xlim(1.0, 130.0)
    ax2.set_ylim(0.625, 0.812)
    ax2.set_xlabel(r"Hilbert-space dimension $d$")
    ax2.set_ylabel(r"Critical visibility $v^*(\mathbf{E}_{\mathrm{fSIC2}}^{(d)})$")
    ax2.set_title(r"(b) Flagged Qubit SIC $\mathbf{E}_{\mathrm{fSIC2}}^{(d)}$ & $\mathbf{E}_{\mathrm{SIC2}}^{\oplus K}$")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, edgecolor="#d1d5db", fontsize=6.5)

    out_pdf = os.path.join(FIG_DIR, "fig1_phase_transitions.pdf")
    fig.savefig(out_pdf, metadata=PDF_META)
    plt.close(fig)
    return out_pdf


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.95))
    fig.subplots_adjust(left=0.088, right=0.988, bottom=0.165, top=0.895, wspace=0.25)

    # Panel (a): Collinearity sandwich for d0-SICs
    d0_cont = np.linspace(2.0, 12.0, 300)
    ub_cont = (d0_cont + 1.0) / (2.0 * d0_cont)
    lb_cont = 2.0 / (d0_cont + 1.0)
    ax1.fill_between(d0_cont, lb_cont, ub_cont, color="#dbeafe", alpha=0.7,
                     label=r"Universal $d_0$-SIC sandwich")
    ax1.plot(d0_cont, ub_cont, color="#1d4ed8", lw=1.5, label=r"Welch/CS upper $(d_0+1)/(2d_0)$")
    ax1.plot(d0_cont, lb_cont, color="#047857", lw=1.5, ls="--", label=r"Naimark lower $2/(d_0+1)$")
    ax1.axhline(2.0 / 3.0, color="#b91c1c", ls=":", lw=1.15, label=r"Qutrit/qubit floor $2/3$")

    d0_ints = np.arange(4, 13)
    ax1.scatter(d0_ints, (d0_ints + 1.0) / (2.0 * d0_ints), s=15, color="#1d4ed8", zorder=4)

    v_fsic4_inf = 0.564596579868661
    ax1.scatter([2, 3], [2.0 / 3.0, 2.0 / 3.0], s=42, color="#b91c1c", edgecolor="black", lw=0.6, zorder=5,
                label=r"Exact $v_\infty$ ($d_0=2,3,4$)")
    ax1.scatter([4], [v_fsic4_inf], s=48, marker="*", color="#b91c1c", edgecolor="black", lw=0.6, zorder=6)

    ax1.annotate(r"$d_0=2$: lower tight ($2/3$)", xy=(2.0, 2.0 / 3.0), xytext=(2.18, 0.742),
                 fontsize=6.6, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax1.annotate(r"$d_0=3$ (all WH$_3$-SICs):" + "\ncollinear trines ($2/3$)",
                 xy=(3.0, 2.0 / 3.0), xytext=(6.25, 0.684),
                 fontsize=6.6, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax1.annotate(r"Zauner $\mathbf{E}_{\mathrm{fSIC4}}$:" + "\n" + r"$v_\infty \approx 0.5646 < 5/8$",
                 xy=(4.0, v_fsic4_inf), xytext=(5.6, 0.470),
                 fontsize=6.9, arrowprops=dict(arrowstyle="->", lw=0.65, color="#991b1b"))

    ax1.set_xlim(1.7, 12.2)
    ax1.set_ylim(0.13, 0.795)
    ax1.set_xticks(range(2, 13))
    ax1.set_xlabel(r"Seed SIC dimension $d_0$")
    ax1.set_ylabel(r"Asymptotic visibility $\lim_{d\to\infty} v^*(\mathbf{E}_{\mathrm{fSIC}_{d_0}}^{(d)})$")
    ax1.set_title(r"(a) Collinearity Barrier Across $d_0$-SICs")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.93, edgecolor="#d1d5db", fontsize=6.5)

    # Panel (b): Breaking 2/3 in d0=3 via Fano-7 complex ETF vs Hesse SIC vs Icosahedron
    s_fano = np.array([1, 2, 3, 4, 5, 6, 7])
    f_fano = np.array([1.0, 2.0 / (1.0 + np.sqrt(2.0) / 3.0), 1.71042, (9.0 - np.sqrt(21.0)) / 2.0, 2.6599, 3.0, 3.0])
    s_ico = np.array([1, 2, 3, 4, 5, 6])
    f_ico = np.array([1.0, 2.0 / (1.0 + 1.0 / np.sqrt(5.0)), 3.0 * (5.0 - np.sqrt(5.0)) / 4.0, 2.23607, 3.0, 3.0])
    s_hesse = np.array([1, 2, 3, 4, 5, 6, 7])
    f_hesse = np.array([1.0, 1.33333, 2.0, 2.3106, 2.75, 3.0, 3.0])

    s_line = np.linspace(1.0, 7.0, 100)
    L_fano = 1.0 + ((7.0 - np.sqrt(21.0)) / 6.0) * (s_line - 1.0)

    ax2.plot(s_ico, f_ico / 3.0, "s-", color="#6d28d9", ms=4.2, lw=1.25,
             label=r"3D Icosahedron ($c=1/5$): $v_\infty \approx 0.6910$")
    ax2.plot(s_hesse, f_hesse / 3.0, "^-", color="#1f4e79", ms=4.5, lw=1.25,
             label=r"3D Hesse SIC ($c=1/4$): $v_\infty = 2/3$")
    ax2.plot(s_fano, f_fano / 3.0, "o-", color="#b91c1c", ms=4.5, lw=1.45,
             label=r"3D Fano-7 ETF ($c=2/9$): $v_\infty \approx 0.6019$")
    ax2.plot(s_line, L_fano / 3.0, "--", color="#b91c1c", lw=1.0, alpha=0.8,
             label=r"Fano-7 dual line $L_{\mathrm{Fano}}(s)/3$")
    ax2.axhline(2.0 / 3.0, color="#4b5563", ls=":", lw=1.0)
    ax2.axvline(3.0, color="#6b7280", ls="--", lw=0.75, alpha=0.7)

    v_fano_inf = (10.0 - np.sqrt(21.0)) / 9.0
    ax2.scatter([3.0], [v_fano_inf], s=46, marker="D", color="#eab308", edgecolor="black", lw=0.6, zorder=6)
    ax2.annotate(r"$\frac{10-\sqrt{21}}{9} \approx 0.6019 < \frac{2}{3}$" + "\n" + r"($d=120$: $\leq 0.66655$)",
                 xy=(3.0, v_fano_inf), xytext=(0.92, 0.725),
                 fontsize=6.8, arrowprops=dict(arrowstyle="->", lw=0.65, color="#991b1b"))

    ax2.set_xlim(0.75, 7.25)
    ax2.set_ylim(0.28, 1.06)
    ax2.set_xticks(range(1, 8))
    ax2.set_xlabel(r"Active subset cardinality $s = |S|$")
    ax2.set_ylabel(r"Normalized subset capacity $f_{\max}(s) / 3$")
    ax2.set_title(r"(b) Breaking $2/3$ ($d_0=3$): Fano-7 vs. Hesse", fontsize=8.5)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.93, edgecolor="#d1d5db", fontsize=6.4)

    out_pdf = os.path.join(FIG_DIR, "fig2_collinearity_barrier.pdf")
    fig.savefig(out_pdf, metadata=PDF_META)
    plt.close(fig)
    return out_pdf


def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.95))
    fig.subplots_adjust(left=0.085, right=0.988, bottom=0.165, top=0.895, wspace=0.25)

    # Panel (a): Universal unrestricted lower-bound ladder v_d
    d_vals = np.arange(2, 11)
    b_osz = 1.0 / d_vals
    b_b1a = 1.0 / np.sqrt(d_vals * (d_vals - 1.0))
    b_b1c = 2.0 / d_vals - (2.0 - np.sqrt(2.0)) / (2.0 * (d_vals - 1.0))

    # Best combined recursion (seeding d -> d-1 projection cancellation with max(B1c, prev))
    b_comb = np.zeros_like(d_vals, dtype=float)
    b_comb[0] = np.sqrt(2.0 / 3.0)
    for idx in range(1, len(d_vals)):
        dv = float(d_vals[idx])
        vp = max(b_comb[idx - 1], b_b1c[idx - 1])
        b_comb[idx] = (1.0 + (dv - 2.0) * vp) / (dv + (dv - 2.0) * vp)

    ax1.plot(d_vals, b_b1c, "o-", color="#b91c1c", ms=4.5, lw=1.55,
             label=r"Thm. 6.1(c): $\frac{2}{d}-\frac{2-\sqrt{2}}{2(d-1)}$")
    ax1.plot(d_vals[1:], b_comb[1:], "s--", color="#0f766e", ms=4.0, lw=1.25,
             label=r"Thm. 6.1(b): recursive projection")
    ax1.plot(d_vals, b_b1a, "^-.", color="#1d4ed8", ms=4.2, lw=1.2,
             label=r"Thm. 6.1(a): $1/\sqrt{d(d-1)}$")
    ax1.plot(d_vals, b_osz, "v:", color="#6b7280", ms=4.0, lw=1.1,
             label=r"Oszmaniec et al. (2017): $1/d$")

    v_hesse = (1.0 + 4.0 * np.cos(np.pi / 9.0)) / 6.0
    v4_star = float(v_cob65(np.array([4.0]))[0])
    ax1.scatter([2, 3, 4], [np.sqrt(2.0 / 3.0), v_hesse, v4_star], s=36, marker="D",
                color="#eab308", edgecolor="black", lw=0.6, zorder=5,
                label=r"Best known $v_d$ upper ($d=2,3,4$)")
    ax1.axhline(0.5, color="#9ca3af", ls=":", lw=0.85)
    ax1.annotate(r"$v_3 \geq 0.5202$" + "\n" + r"($> 1/2$)",
                 xy=(3, b_b1c[1]), xytext=(3.18, 0.565),
                 fontsize=6.8, arrowprops=dict(arrowstyle="->", lw=0.65, color="#991b1b"))
    ax1.annotate(r"$v_4 \geq 0.4024$",
                 xy=(4, b_b1c[2]), xytext=(4.85, 0.438),
                 fontsize=6.9, arrowprops=dict(arrowstyle="->", lw=0.65, color="#991b1b"))

    ax1.set_xlim(1.7, 10.3)
    ax1.set_ylim(0.08, 0.895)
    ax1.set_xticks(range(2, 11))
    ax1.set_xlabel(r"Hilbert-space dimension $d$")
    ax1.set_ylabel(r"Universal visibility bound $v_d$")
    ax1.set_title(r"(a) Universal Unrestricted Lower Bounds ($\forall\, d\geq 2$)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, edgecolor="#d1d5db", fontsize=6.4)

    # Panel (b): Unrestricted d=3 landscape vs outcome count n = 2..9
    V_FT = (16.0 + 18.0 * np.sqrt(2.0)) / 49.0
    v_fsic2_3 = 1.0 - 3.0 / (7.0 + np.sqrt(3.0) + 2.0 * np.sqrt(6.0 + 2.0 * np.sqrt(3.0)))
    v_norrell = 0.805763880016
    v_dc8 = 0.803271780160

    ax2.scatter([2, 3, 4], [1.0, 1.0, V_FT], s=42, color="#1f4e79", edgecolor="black", lw=0.6, zorder=5,
                label=r"Proven global rank-1 min ($n=2,3,4$)")
    ax2.plot([3, 3], [V_FT, 0.877605], color="#0f766e", lw=1.4, zorder=3)
    ax2.scatter([3], [0.877605], s=34, facecolors="white", edgecolors="#0f766e", lw=1.3, zorder=5,
                label=r"Num. unres. min ($n=3,4$, rk $[2,1,\dots]$)")
    ax2.scatter([4], [0.830796], s=34, facecolors="white", edgecolors="#0f766e", lw=1.3, zorder=5)

    n_nondeg = [5, 6, 7, 8, 9]
    v_nondeg = [v_fsic2_3, 0.828619, 0.816306, v_dc8, v_hesse]
    ax2.plot(n_nondeg, v_nondeg, "o--", color="#b91c1c", ms=4.8, lw=1.25,
             label=r"Best non-degenerate frame ($n=5\dots 9$)")
    ax2.plot([5, 6, 7, 8], [v_fsic2_3] * 4, ":", color="#b91c1c", lw=1.0, alpha=0.8)
    ax2.scatter([9], [v_norrell], s=34, marker="^", color="#6d28d9", zorder=5,
                label=r"Norrell SIC ($0.8058$) & Tet ($8/9$)")
    ax2.scatter([4], [8.0 / 9.0], s=34, marker="^", color="#6d28d9", zorder=5)

    ax2.axhline(v_hesse, color="#374151", ls=":", lw=1.0)
    ax2.annotate(r"Flagged Trine $V_{\mathrm{FT}} \approx 0.8460$" + "\n(Thm. 6.2 exact global min)",
                 xy=(4.0, V_FT), xytext=(4.65, 0.868),
                 fontsize=6.6, arrowprops=dict(arrowstyle="->", lw=0.6, color="#1f4e79"))
    ax2.annotate(r"Double-Cone SIC$_8$ ($0.8033$)" + "\n" + r"$<$ Norrell SIC ($0.8058$)",
                 xy=(8.0, v_dc8), xytext=(3.95, 0.761),
                 fontsize=6.6, arrowprops=dict(arrowstyle="->", lw=0.6, color="#b91c1c"))
    ax2.annotate(r"Hesse SIC ($0.7931$)", xy=(9.0, v_hesse), xytext=(6.85, 0.838),
                 fontsize=6.6, arrowprops=dict(arrowstyle="->", lw=0.6, color="#374151"))

    ax2.set_xlim(1.7, 9.45)
    ax2.set_ylim(0.752, 1.022)
    ax2.set_xticks(range(2, 10))
    ax2.set_xlabel(r"Outcome count $n$ in $d = 3$")
    ax2.set_ylabel(r"Critical visibility $v^*(\mathbf{E})$")
    ax2.set_title(r"(b) Unrestricted $d = 3$ Landscape ($n = 2\dots 9$)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, edgecolor="#d1d5db", fontsize=6.2)

    out_pdf = os.path.join(FIG_DIR, "fig3_universal_bounds_and_d3.pdf")
    fig.savefig(out_pdf, metadata=PDF_META)
    plt.close(fig)
    return out_pdf


def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 3.05))
    fig.subplots_adjust(left=0.085, right=0.988, bottom=0.205, top=0.895, wspace=0.25)

    # Panel (a): Real slice of the 31,585-leaf d=4 certificate around Hesse Orbit 1
    cert_path = os.path.join(REPO_ROOT, "certificates", "global_d4_flagged_wh3_certificate.npz")
    dat = np.load(cert_path)
    boxes = dat["boxes"]
    btypes = dat["box_types"]

    h1_boxes = boxes[btypes == 1]
    a2_s = float(np.median(0.5 * (h1_boxes[:, 4] + h1_boxes[:, 5])))
    b2_s = float(np.median(0.5 * (h1_boxes[:, 6] + h1_boxes[:, 7])))

    in_slice = (boxes[:, 4] <= a2_s) & (a2_s <= boxes[:, 5]) & (boxes[:, 6] <= b2_s) & (b2_s <= boxes[:, 7])
    s_boxes = boxes[in_slice]
    s_types = btypes[in_slice]

    cmap_fill = {0: "#e5e7eb", 5: "#bfdbfe", 1: "#fde68a", 2: "#fde68a", 3: "#fde68a", 4: "#fde68a"}
    cmap_edge = {0: "#9ca3af", 5: "#3b82f6", 1: "#b45309", 2: "#b45309", 3: "#b45309", 4: "#b45309"}
    for bx, bt in zip(s_boxes, s_types):
        bt_i = int(bt)
        rect = Rectangle((bx[0], bx[2]), bx[1] - bx[0], bx[3] - bx[2],
                         facecolor=cmap_fill[bt_i], edgecolor=cmap_edge[bt_i], lw=0.35, alpha=0.9)
        ax1.add_patch(rect)

    ax1.add_patch(Rectangle((0, 0), 0, 0, facecolor="#bfdbfe", edgecolor="#3b82f6", lw=0.6,
                            label=r"$\mathtt{TAYLOR\_16}$ ($22{,}262$ leaves)"))
    ax1.add_patch(Rectangle((0, 0), 0, 0, facecolor="#fde68a", edgecolor="#b45309", lw=0.6,
                            label=r"Hesse balls ($330$ leaves)"))
    ax1.add_patch(Rectangle((0, 0), 0, 0, facecolor="#e5e7eb", edgecolor="#9ca3af", lw=0.6,
                            label=r"Pruned outside $\mathcal{F}$ ($8{,}993$)"))

    ax1.set_xlim(0.0, 0.71)
    ax1.set_ylim(0.0, 0.62)
    ax1.set_xlabel(r"Coordinate $a_1 = \mathrm{Re}\,\psi_1$ (slice at Hesse rep.)")
    ax1.set_ylabel(r"Coordinate $b_1 = \mathrm{Im}\,\psi_1$")
    ax1.set_title(r"(a) Certified $31{,}585$-Leaf Partition of $B_{\mathrm{root}} \supset \mathcal{F}$")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, edgecolor="#d1d5db", fontsize=6.5)

    # Clean inset using ax1.inset_axes with generous bottom padding
    ax_in4 = ax1.inset_axes([0.55, 0.14, 0.41, 0.34])
    eps_grid = np.logspace(-8, -2.3, 100)
    dv_rk1 = 0.061 * eps_grid**2
    dv_hrk = 0.83 * eps_grid
    ax_in4.loglog(eps_grid, dv_hrk, color="#b91c1c", lw=1.15, label=r"Higher-rk $\propto\varepsilon$")
    ax_in4.loglog(eps_grid, dv_rk1, color="#1d4ed8", lw=1.15, label=r"Rank-1 $\propto\varepsilon^2$")
    ax_in4.axvline(2e-8, color="#047857", ls="--", lw=0.8)
    ax_in4.set_title(r"Thm. 5: $v^*-v_4^*$", fontsize=6.3, pad=2)
    ax_in4.tick_params(labelsize=5.6)
    ax_in4.legend(loc="lower right", frameon=False, fontsize=5.5)

    # Panel (b): Mixed-rank to rank-1 SDP blind-spot transition for SIC2 (x) I2
    splits = np.array([0, 1, 2, 3, 4])
    v_sdp_orth = np.array([1.000000, 0.888798, 0.846797, 0.814284, 0.785583])
    v_sdp_tw = np.array([1.000000, 0.888798, 0.862782, 0.846978, 0.841660])
    v_l2 = np.array([np.sqrt(3.0) / 2.0, 0.878982])
    v_true_ub = np.array([np.sqrt(3.0) / 2.0, np.sqrt(3.0) / 2.0, 0.846797, 0.814284, 0.785583])

    ax2.axhspan(np.sqrt(3.0) / 2.0, 1.02, color="#fef2f2", alpha=0.7, zorder=0)
    ax2.plot(splits, v_sdp_orth, "o-", color="#b91c1c", ms=4.8, lw=1.45,
             label=r"Cobucci Eq. (3) $v_{\mathrm{SDP}}$ (orth. split)")
    ax2.plot(splits[1:], v_sdp_tw[1:], "s--", color="#d97706", ms=4.2, lw=1.2,
             label=r"Cobucci Eq. (3) $v_{\mathrm{SDP}}$ (twisted split)")
    ax2.scatter([0, 1], v_l2, s=46, marker="D", color="#6d28d9", edgecolor="black", lw=0.6, zorder=5,
                label=r"Level-2 Moment-SDP $v_{\mathrm{L2}}$")
    ax2.plot(splits, v_true_ub, "^-", color="#047857", ms=4.5, lw=1.35,
             label=r"Proven upper / exact $v^*$ (orth.)")
    ax2.axhline(np.sqrt(3.0) / 2.0, color="#047857", ls=":", lw=1.1,
                label=r"Tracial SOS ceiling $\sqrt{3}/2 \approx 0.8660$")

    ax2.annotate(r"Gap $1 - \sqrt{3}/2 \approx 0.1340$",
                 xy=(0, 1.0), xytext=(0.48, 0.968),
                 fontsize=6.9, arrowprops=dict(arrowstyle="->", lw=0.6, color="#991b1b"))
    ax2.annotate(r"Rank $[1,1,2,2,2]$ L2 gap" + "\n" + r"$v_{\mathrm{L2}} - v^* \geq +0.0130$",
                 xy=(1, 0.878982), xytext=(1.60, 0.908),
                 fontsize=6.8, arrowprops=dict(arrowstyle="->", lw=0.6, color="#6d28d9"))

    ax2.set_xlim(-0.3, 4.35)
    ax2.set_ylim(0.768, 1.020)
    ax2.set_xticks(splits)
    ax2.set_xticklabels(["0\n[2,2,2,2]", "1\n[1,1,2,2,2]", "2\n[1$^4$,2,2]", "3\n[1$^6$,2]", "4\n[1$^8$]"])
    ax2.set_xlabel(r"Rank-2 effects split into rank-1 pairs ($n = 4 + k$)")
    ax2.set_ylabel(r"Visibility threshold")
    ax2.set_title(r"(b) SDP & Level-2 Blind Spots ($\mathbf{E}_{\mathrm{SIC2}}\otimes\mathbb{I}_2$)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.93, edgecolor="#d1d5db", fontsize=6.3)

    out_pdf = os.path.join(FIG_DIR, "fig4_d4_certificates_and_blindspots.pdf")
    fig.savefig(out_pdf, metadata=PDF_META)
    plt.close(fig)
    return out_pdf


def main():
    for fn in (make_fig1, make_fig2, make_fig3, make_fig4):
        p = fn()
        print("Generated:", os.path.relpath(p, REPO_ROOT))


if __name__ == "__main__":
    main()
