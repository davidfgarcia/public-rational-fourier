"""Every number quoted in the paper that is not a closed form, printed with its source.

Run: python3 paper_numbers.py > ../outputs/paper_numbers.txt
Needs numpy, scipy, mpmath.
"""

import mpmath as mp
import numpy as np
from scipy.special import dawsn

from rfb import cauchy_c, hilbert_fft, mapped_fft, phi, psi, trig_a

np.set_printoptions(linewidth=120)


def window_max(c, n0, width=8):
    return np.max(np.abs(c[n0:n0 + width]))


# ---------------------------------------------------------------------------
print("== Table 1 (Section 3.2): coefficient decay in five regimes, weighted basis, L = 1 ==")
M = 2**15
n = np.arange(0, 400)
targets = {
    "5/(25+x^2)": lambda x: 5 / (25 + x**2),
    "1/(1+x^4)": lambda x: 1 / (1 + x**4),
    "exp(-x^2)": lambda x: np.exp(-x**2),
    "sech x": lambda x: 1 / np.cosh(np.clip(x, -700, 700)),
    "(1+x^2)^(-1/2)": lambda x: 1 / np.sqrt(1 + x**2),
    "exp(-|x|)": lambda x: np.exp(-np.abs(x)),
}
coef = {k: np.abs(mapped_fft(f, M)(n)) for k, f in targets.items()}

# geometric
c = coef["1/(1+x^4)"]
print(f"1/(1+x^4): even coefficients n = 2..20 max {np.max(c[2:21:2]):.1e}")
print("1/(1+x^4): ratios |c_(n+2)/c_n| for odd n = 1..11:", ", ".join(f"{v:.8f}" for v in c[3:14:2] / c[1:12:2]), f" (3 - 2 sqrt 2 = {3 - 2 * np.sqrt(2):.8f})")
# stretched exponential: fit log|c| = -A n^(2/3) + B log n + C on window maxima
for name, p in [("exp(-x^2)", 2 / 3), ("sech x", 1 / 2)]:
    c = coef[name]
    ns = np.arange(4, 200, 4)
    ys = np.array([np.log(window_max(c, k, 4)) for k in ns])
    keep = ys > np.log(1e-13)
    X = np.column_stack([ns[keep] ** p, np.log(ns[keep]), np.ones(keep.sum())])
    A = np.linalg.lstsq(X, ys[keep], rcond=None)[0]
    print(f"{name}: fit log|c_n| = -{-A[0]:.3f} n^{p:.3f} + {A[1]:.2f} log n + {A[2]:.2f}  (n from 4 to {ns[keep][-1]})")
# algebraic n^-2
for name in ["(1+x^2)^(-1/2)", "exp(-|x|)"]:
    c = coef[name]
    print(f"{name}: n^2 |c_n| (window max) at n = 50, 100, 200, 300:",
          ", ".join(f"{window_max(c, k, 2) * k**2:.4f}" for k in (50, 100, 200, 300)))

# closed forms: arctan b_n = (-1)^(n+1)/n; cos x: a_n(1)
# window of one oscillation period 2 pi sqrt(n/2) of cos(2 sqrt(2n) - 3 pi/4)
print("cos x: n^(3/4)|a_n(1)| max over one period from n = 100, 1000:",
      ", ".join(f"{np.max(np.abs(trig_a(np.arange(k, k + int(2 * np.pi * np.sqrt(k / 2)) + 1), 1.0))) * k**0.75:.4f}" for k in (100, 1000)),
      f" (2^(1/4)/sqrt(pi) = {2**0.25 / np.sqrt(np.pi):.4f})")

# ---------------------------------------------------------------------------
print("\n== Remark 3.3 (Section 3.3): arctan, rational basis vs Boyd's half-angle cosines (sup over x) ==")
xs = np.concatenate([np.linspace(-200, 200, 400001), [-1e8, 1e8]])
t = np.arctan2(1.0, xs)  # arccot x in (0, pi)
for N in (5, 20, 80):
    Sr = sum((-1) ** (k + 1) / k * np.sin(2 * k * np.arctan(xs)) for k in range(1, N + 1))
    # arctan x = pi/2 - t = (4/pi) sum_{m odd} cos(m t)/m^2  on (0, pi)
    Sh = sum(4 / np.pi * np.cos(m * t) / m**2 for m in range(1, N + 1, 2))
    print(f"N = {N:3d}: sup|arctan - S_N| rational {np.max(np.abs(np.arctan(xs) - Sr)):.4f}, "
          f"half-angle (odd m <= N) {np.max(np.abs(np.arctan(xs) - Sh)):.4f}")

# ---------------------------------------------------------------------------
print("\n== Figure 3 caption: largest value of S_20 on x > 0 (the overshoot near x = 13) ==")
xo = np.linspace(1, 60, 590001)
S_at = sum((-1) ** (k + 1) / k * psi(k, xo) for k in range(1, 21))
S_h = 0.5 + sum(2 / (np.pi * k) * psi(k, xo) for k in range(1, 21, 2))
for name, S, lim in [("arctan x", S_at, np.pi / 2), ("H(x)", S_h, 1.0)]:
    print(f"{name}: max S_20 = {S.max():.4f} at x = {xo[np.argmax(S)]:.2f}  (limit of the function at +infinity: {lim:.4f})")

# ---------------------------------------------------------------------------
print("\n== Figure 4 caption: cos x, smallest |x| at which |cos x - S_N| reaches 0.1 ==")
xc = np.linspace(0, 20, 200001)
for N in (10, 40):
    S = np.exp(-1.0) + sum(trig_a(k, 1.0) * phi(k, xc) for k in range(1, N + 1))
    print(f"N = {N}: |x| = {xc[np.argmax(np.abs(np.cos(xc) - S) >= 0.1)]:.3f}")

# ---------------------------------------------------------------------------
print("\n== Table 2 (Section 4.3): Cauchy beta = 5, N = 12; exact formulas in mpmath, and float64 ==")
mp.mp.dps = 50
beta, N = mp.mpf(5), 12


def exact_terms(L, M):
    L = mp.mpf(L)
    r = (beta - L) / (beta + L)
    T = 2 * L / (beta + L) ** 2 * r**N / (1 - r) if r != 0 else mp.mpf(0)
    if r == 0:
        return mp.mpf(0), mp.mpf(0), mp.mpf(0)
    e = [L / (beta + L) ** 2 * r ** (M - 1) / (1 + r**M) * (r**k + r ** (-k)) for k in range(-N, N + 1)]
    return max(e), sum(e), T


rows = [(1, 32), (1, 64), (1, 128), (5, 128)]
xe = np.concatenate([np.linspace(-200, 200, 40001), [-1e12, 1e12]])  # the points named in the caption of Table 2
for L, M in rows:
    emax, A, T = exact_terms(L, M)
    c = mapped_fft(lambda x: 5 / (25 + x**2), M, L)
    ns = np.arange(-N, N + 1)
    cerr = np.max(np.abs(c(ns) - cauchy_c(ns, 5.0, L)))
    S = sum(c(k) * ((1 + 1j * xe / L) / (1 - 1j * xe / L)) ** k for k in ns)
    err = np.max(np.abs(5 / (25 + xe**2) - S))
    print(f"L={L} M={M:3d}: exact max|c_n - c_n^[M]| {mp.nstr(emax, 3)}, A {mp.nstr(A, 3)}, T {mp.nstr(T, 5)}, "
          f"T+A {mp.nstr(T + A, 4)} | float64 max coeff err {cerr:.2e}, sup error on grid {err:.4e}")

# ---------------------------------------------------------------------------
print("\n== Exercise 5 (mapped FFT): beta = 10, L = 1; all nine aliasing errors must be far above roundoff ==")
for Nn in (4, 8, 12):
    for M in (32, 64, 128):
        L = mp.mpf(1)
        b = mp.mpf(10)
        r = (b - L) / (b + L)
        e = [L / (b + L) ** 2 * r ** (M - 1) / (1 + r**M) * (r**k + r ** (-k)) for k in range(-Nn, Nn + 1)]
        c = mapped_fft(lambda x: 10 / (100 + x**2), M, 1.0)
        ns = np.arange(-Nn, Nn + 1)
        got = np.max(np.abs(c(ns) - cauchy_c(ns, 10.0, 1.0)))
        print(f"N={Nn:2d} M={M:3d}: exact max {mp.nstr(max(e), 4)}, float64 {got:.4e}, rel. diff {abs(got / float(max(e)) - 1):.1e}")

print("With L = 10 (= beta) the function is (1 + phi_1(x/10))/20, and the error is at roundoff level:")
for M in (32, 64, 128):
    c = mapped_fft(lambda x: 10 / (100 + x**2), M, 10.0)
    ns = np.arange(-12, 13)
    print(f"L=10 M={M:3d}: max over |n| <= 12 of |c_n - c_n^[M]|: {np.max(np.abs(c(ns) - cauchy_c(ns, 10.0, 10.0))):.1e}")

# ---------------------------------------------------------------------------
print("\n== Exercise 10 (Section 5.4): Hilbert transform by FFT ==")
xh = np.array([-30.0, -3.0, -0.5, 0.0, 0.5, 2.0, 3.0, 10.0, 30.0, 1e3])  # the points of Exercise 10
for M in (16, 32, 64, 128):
    err1 = np.max(np.abs(hilbert_fft(lambda x: 1 / (1 + x**2) ** 2, M, xh) - xh * (xh**2 + 3) / (2 * (1 + xh**2) ** 2)))
    err2 = np.max(np.abs(hilbert_fft(lambda x: np.exp(-x**2), M, xh) - 2 / np.sqrt(np.pi) * dawsn(xh)))
    print(f"M = {M:3d}: max error (1+x^2)^-2: {err1:.2e}   exp(-x^2) vs (2/sqrt(pi)) Dawson: {err2:.2e}")
for M in (4, 6, 8):
    err3 = np.max(np.abs(hilbert_fft(lambda x: 1 / (1 + x**2) ** 3, M, xh) - xh * (3 * xh**4 + 10 * xh**2 + 15) / (8 * (1 + xh**2) ** 3)))
    print(f"M = {M:3d}: max error (1+x^2)^-3: {err3:.2e}")
