"""Figures 1-5 of "Rational Fourier series on the real line".

Run: python3 make_figures.py      (writes ../figures/*.pdf)

Each figure is 5.125 in wide, the text width of the article, and no line in it is thinner than 1 pt.

Every expansion is computed from the closed forms derived in the paper, or by the
mapped FFT of Section 4 with many samples where no closed form is used (the
three functions named in the caption of Figure 2, and Figure 5).  Needs numpy, scipy, matplotlib.
"""

import logging
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rfb import cauchy_c, mapped_fft, midpoint_grid, phi, psi, trig_a

logging.getLogger("fontTools").setLevel(logging.ERROR)  # no notes on the time stamps of the bundled fonts

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
W = 5.125  # width of every figure, in inches: the text width of the article (370.38 pt)
THIN = 1.0  # axes, ticks, reference curves and marker edges, in points: the thinnest lines
INK = "#222222"
GREY = "#6B6B6B"
C1, C2, C3, C4 = "#1f5fa8", "#c4501b", "#1a8a5e", "#7a4fa0"  # blue, vermilion, green, purple


def style():
    """Plain-matplotlib settings: serif text matching the paper, sizes 9/8/7 pt, curves 1.5 pt, other lines 1 pt,
    a fixed page size (no trimming), TrueType fonts in PDF."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": THIN, "xtick.major.width": THIN, "ytick.major.width": THIN,
        "xtick.minor.width": THIN, "ytick.minor.width": THIN,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "lines.linewidth": 1.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "standard", "savefig.dpi": 400,
        "figure.constrained_layout.use": True, "figure.constrained_layout.w_pad": 0.02,
        "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.wspace": 0.03,
    })


def partial(x, a0, a, b, N):
    """S_N = a0/2 + sum_{n=1}^N (a_n phi_n + b_n psi_n)."""
    s = a0 / 2.0 * np.ones_like(x)
    for n in range(1, N + 1):
        s += a[n] * phi(n, x) + b[n] * psi(n, x)
    return s


# ---------------------------------------------------------------------------
def fig_basis():
    x = np.linspace(-5, 5, 4001)
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.04), sharey=True)
    for ax, fam, sym in [(axs[0], phi, r"\varphi"), (axs[1], psi, r"\psi")]:
        for n, c, ls in [(1, C1, "-"), (2, C2, "--"), (3, C3, "-.")]:
            ax.plot(x, fam(n, x), color=c, ls=ls, label=rf"${sym}_{n}$")
        ax.set_xlabel(r"$x$")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=2.4)
        ax.set_ylim(-1.15, 1.15)
    return fig


def fig_arctan_heaviside():
    NMAX = 20
    a = np.zeros(NMAX + 1)
    b_at = np.array([0.0] + [(-1) ** (n + 1) / n for n in range(1, NMAX + 1)])
    b_h = np.array([0.0] + [2 / (np.pi * n) if n % 2 else 0.0 for n in range(1, NMAX + 1)])
    x = np.linspace(-40, 40, 8001)
    fig, axs = plt.subplots(1, 2, figsize=(W, 1.86))
    ax = axs[0]
    ax.plot(x, np.arctan(x), color=INK, lw=THIN, label=r"$\arctan x$")
    ax.plot(x, partial(x, 0, a, b_at, 5), color=C1, label=r"$S_5$")
    ax.plot(x, partial(x, 0, a, b_at, 20), color=C2, ls="--", label=r"$S_{20}$")
    ax.set_xlabel(r"$x$")
    ax.legend(loc="upper left", handlelength=2.4)
    ax = axs[1]
    ax.plot(x, (x >= 0).astype(float), color=INK, lw=THIN, label=r"$H(x)$")
    ax.plot(x, partial(x, 1.0, a, b_h, 5), color=C1, label=r"$S_5$")
    ax.plot(x, partial(x, 1.0, a, b_h, 20), color=C2, ls="--", label=r"$S_{20}$")
    ax.set_xlabel(r"$x$")
    ax.legend(loc="upper left", handlelength=2.4)
    return fig


def decay_data():
    """|c_n| for the five regimes of Table 1 (c_n = coefficient on gamma_n, n >= 1)."""
    n = np.arange(1, 1001)
    alg = {
        r"$\arctan x$": 1 / (2 * n),
        r"$(1+x^2)^{-1/2}$": 2 / (np.pi * (4 * n**2 - 1)),
        r"$\cos x$": np.abs(trig_a(n, 1.0)) / 2,
    }
    m = np.arange(1, 121)
    M = 2**15
    fast = {
        r"$5/(25+x^2)$": (m, np.abs(cauchy_c(m, 5.0))),
        r"$1/(1+x^4)$": (m[m % 2 == 1], np.abs(mapped_fft(lambda x: 1 / (1 + x**4), M)(m[m % 2 == 1]))),
        r"$e^{-x^2}$": (m, np.abs(mapped_fft(lambda x: np.exp(-x**2), M)(m))),
        r"$\mathrm{sech}\,x$": (m, np.abs(mapped_fft(lambda x: 1 / np.cosh(np.clip(x, -700, 700)), M)(m))),
    }
    return n, alg, fast


def fig_decay():
    n, alg, fast = decay_data()
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.38))
    ax = axs[0]
    ax.loglog(n, alg[r"$\arctan x$"], color=C1, ls="-", label=r"$\arctan x$: $1/(2n)$")
    ax.loglog(n, alg[r"$(1+x^2)^{-1/2}$"], color=C3, ls="--", label=r"$(1+x^2)^{-1/2}$: $\sim n^{-2}/(2\pi)$")
    ax.loglog(n, alg[r"$\cos x$"], ls="none", marker=".", ms=1.5, color=C2, label=r"$\cos x$")
    env = 2**0.25 / (2 * np.sqrt(np.pi)) * n**-0.75
    ax.loglog(n, env, color=C2, lw=THIN, ls=":", label=r"envelope $\propto n^{-3/4}$")
    ax.set_ylim(1e-9, 1)
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"$|c_n|$")
    ax.set_title("Algebraic decay (log-log axes)")
    ax.legend(loc="lower left", handlelength=2.0, fontsize=7, markerscale=4)
    ax = axs[1]
    for (lab, (m, c)), col, ls, mk in zip(fast.items(), [C1, C4, C3, C2], ["-", "none", "--", "-."], [None, "o", None, None]):
        keep = c > 1e-16
        ax.semilogy(m[keep], c[keep], color=col, ls=ls, marker=mk, ms=2.2, mfc="none", mew=THIN, label=lab)
    ax.set_ylim(1e-16, 1)
    ax.set_xlim(0, 120)
    ax.set_xlabel(r"$n$")
    ax.set_title("Faster than any power (log $y$ axis)")
    ax.legend(loc="upper right", handlelength=2.4)
    return fig


def fig_trig():
    NMAX = 40
    zero = np.zeros(NMAX + 1)
    at = np.concatenate([[2 * np.exp(-1.0)], trig_a(np.arange(1, NMAX + 1), 1.0)])
    x = np.linspace(-20, 20, 8001)
    fig, axs = plt.subplots(1, 2, figsize=(W, 1.86), sharey=True)
    for ax, f, lab, a0, a, b in [(axs[0], np.cos, r"$\cos x$", at[0], at, zero),
                                 (axs[1], np.sin, r"$\sin x$", 0.0, zero, at)]:
        ax.plot(x, f(x), color=INK, lw=THIN, label=lab)
        ax.plot(x, partial(x, a0, a, b, 10), color=C1, label=r"$S_{10}$")
        ax.plot(x, partial(x, a0, a, b, 40), color=C2, ls="--", label=r"$S_{40}$")
        ax.set_xlabel(r"$x$")
        ax.set_ylim(-1.75, 1.75)
        ax.legend(loc="lower left", ncol=3, handlelength=2.4)
    return fig


def fft_data(beta=5.0, Nfix=12):
    """Data for Figure 5: sup errors of the mapped FFT for beta/(beta^2+x^2)."""
    f = lambda x: beta / (beta**2 + x**2)
    xe = np.concatenate([np.linspace(-200, 200, 40001), [-1e12, 1e12]])
    fe = f(xe)
    w = (1 + 1j * xe) / (1 - 1j * xe)
    out = {}
    # (b) error against N at M = 256 for L = 1, 5
    Ns = np.arange(0, 41)
    for L in (1.0, 5.0):
        c = mapped_fft(f, 256, L)
        wl = (1 + 1j * xe / L) / (1 - 1j * xe / L)
        S = np.full_like(xe, c(0), dtype=complex)
        errs = [np.max(np.abs(fe - S))]
        for N in Ns[1:]:
            S = S + c(N) * wl**N + c(-N) * wl ** (-N)
            errs.append(np.max(np.abs(fe - S)))
        out[L] = (Ns, np.array(errs))
    # (c) L = 1, N = 12, varying M
    Ms = np.arange(2 * Nfix + 2, 130, 2)
    ns = np.arange(-Nfix, Nfix + 1)
    cerr, serr = [], []
    for M in Ms:
        c = mapped_fft(f, M, 1.0)
        cerr.append(np.max(np.abs(c(ns) - cauchy_c(ns, beta, 1.0))))
        S = sum(c(k) * w**k for k in ns)
        serr.append(np.max(np.abs(fe - S)))
    r = (beta - 1) / (beta + 1)
    T = 2 / (beta + 1) ** 2 * r**Nfix / (1 - r)
    exact = [1 / (beta + 1) ** 2 * r ** (M - 1) / (1 + r**M) * (r**Nfix + r**-Nfix) for M in Ms]
    out["M"] = (Ms, np.array(cerr), np.array(serr), np.array(exact), T)
    return out


def fig_fft():
    d = fft_data()
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.01))
    ax = axs[0]
    th = np.linspace(-0.985, 0.985, 600)
    ax.plot(th, np.tan(np.pi * th / 2), color=GREY, lw=THIN)
    for M, col, mk, ms in [(16, C1, "o", 3.0), (32, C2, "x", 3.0)]:
        t, xj = midpoint_grid(M)
        ax.plot(t, xj, ls="none", marker=mk, ms=ms, color=col, mfc="none", mew=THIN, label=rf"$M={M}$")
    ax.set_ylim(-25, 25)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel(r"$\theta_j$")
    ax.set_ylabel(r"$x_j=\tan(\pi\theta_j/2)$")
    ax.legend(loc="upper left", handlelength=1.0)
    ax = axs[1]
    for L, col, ls, mk in [(1.0, C1, "-", "o"), (5.0, C2, "none", "s")]:
        Ns, e = d[L]
        ax.semilogy(Ns, np.maximum(e, 1e-17), color=col, ls=ls, marker=mk, ms=2.2, mfc="none", mew=THIN, label=rf"$L={L:g}$")
    ax.set_ylim(1e-17, 1)
    ax.set_xlabel(r"$N$ ($M=256$)")
    ax.set_ylabel("sup error")
    ax.legend(loc="center left", handlelength=1.6)
    ax = axs[2]
    Ms, cerr, serr, exact, T = d["M"]
    ax.semilogy(Ms, exact, color=C1, lw=THIN)
    ax.semilogy(Ms, cerr, ls="none", marker="o", ms=2.0, mfc="none", mew=THIN, color=C1)
    ax.axhline(T, color=GREY, lw=THIN, ls=":")
    ax.semilogy(Ms, serr, color=C2, ls="--")
    ax.text(128, T * 25, r"sup error $\to E^{\mathrm{tr}}_{12}$", color=C2, fontsize=7, ha="right")
    ax.text(29, 3e-23, "coefficient error:\nexact (line),\nfloat64 (circles)", color=C1, fontsize=7, ha="left", va="bottom")
    ax.set_ylim(1e-24, 1)
    ax.set_xlabel(r"$M$ ($L=1$, $N=12$)")
    return fig


FIGURES = {
    "basis.pdf": fig_basis,
    "arctan_heaviside.pdf": fig_arctan_heaviside,
    "decay.pdf": fig_decay,
    "trig.pdf": fig_trig,
    "fft.pdf": fig_fft,
}


def main():
    style()
    os.makedirs(OUT, exist_ok=True)
    for name, make in FIGURES.items():
        fig = make()
        fig.savefig(os.path.join(OUT, name), metadata={"CreationDate": None})  # no date: the same run gives the same file
        plt.close(fig)
    print("figures written to", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
