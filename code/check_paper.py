"""Checks every formula, number and exercise answer of the paper
"Rational Fourier series on the real line".

Run: python3 check_paper.py      (prints PASS/FAIL per check and, last, "all N checks passed"; exit status 1 on any failure)
Needs numpy, scipy, mpmath.  Section, equation, theorem, table, figure and exercise ("Ex.")
numbers are those of the paper.
"""

import sys
from fractions import Fraction as Fr

import mpmath as mp
import numpy as np
from scipy import integrate
from scipy.special import beta as beta_fn
from scipy.special import dawsn, eval_genlaguerre, eval_jacobi, eval_laguerre

from rfb import Phi, cauchy_c, evaluate, gamma, hilbert_fft, mapped_fft, midpoint_grid, phi, psi, rho, trig_a

FAIL = []
COUNT = [0]


def check(name, got, want, atol=0.0, rtol=0.0):
    COUNT[0] += 1
    got = np.asarray(got, dtype=complex)
    want = np.asarray(want, dtype=complex)
    diff = float(np.max(np.abs(got - want)))
    ok = diff <= atol + rtol * float(np.max(np.abs(want)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: max |diff| {diff:.2e}")
    if not ok:
        FAIL.append(name)


def true(name, cond, detail=""):
    COUNT[0] += 1
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


x = np.concatenate([np.linspace(-9, 9, 37), [-150.0, 420.0]])
M = 4096
th, xg = midpoint_grid(M)  # exact quadrature in theta for trigonometric polynomials


def lag1(N, s):
    """L^{(1)}_0(s), ..., L^{(1)}_{N-1}(s) by the three-term recurrence (mpmath numbers)."""
    L = [mp.mpf(1), 2 - s]
    for k in range(1, N - 1):
        L.append(((2 * k + 2 - s) * L[k] - (k + 1) * L[k - 1]) / (k + 1))
    return L[:N]


def lag_exact(beta, s, N):
    """L^{(beta)}_0(s), ..., L^{(beta)}_N(s) for integers beta, s, as exact fractions (three-term recurrence)."""
    L = [Fr(1), Fr(1 + beta - s)]
    for k in range(1, N):
        L.append(((2 * k + 1 + beta - s) * L[k] - (k + beta) * L[k - 1]) / (k + 1))
    return L


def dist_ls(nq):
    """Distance in L^2(R) from Phi_1 to {P/(1+x^2)^(n+1): deg P <= 2n}, by least squares on the monomials x^k/(1+x^2)^(n+1)."""
    with mp.workdps(50):
        p, K = nq + 1, 2 * nq + 1
        mom = lambda m, q: mp.beta(mp.mpf(m + 1) / 2, q - mp.mpf(m + 1) / 2) if m % 2 == 0 else mp.mpf(0)  # int_R x^m (1+x^2)^(-q) dx
        G = mp.matrix(K, K)
        b = mp.matrix(K, 1)
        for i in range(K):
            b[i] = mom(i + 1, p + 1)
            for j in range(K):
                G[i, j] = mom(i + j, 2 * p)
        return float(mp.sqrt(mp.pi / 2 - (b.T * mp.lu_solve(G, b))[0]))


def ip(f, g):
    """<f, g>_omega by the midpoint rule in theta (exact for products of gamma_n, |n| < M)."""
    return np.sum(f(xg) * np.conj(g(xg))) * 2 / M


print("== Section 2: basis ==")
G = np.array([[ip(lambda s: gamma(m, s), lambda s: gamma(n, s)) for n in range(-3, 4)] for m in range(-3, 4)])
check("<gamma_m, gamma_n>_omega = 2 delta_mn", G, 2 * np.eye(7), atol=1e-12)
check("<phi_1, phi_2>_omega = 0", ip(lambda s: phi(1, s), lambda s: phi(2, s)), 0, atol=1e-13)
check("phi_2 = (1 - 6x^2 + x^4)/(1+x^2)^2", phi(2, x), (1 - 6 * x**2 + x**4) / (1 + x**2) ** 2, atol=1e-14)
for n in range(1, 6):
    p = sum(mp.binomial(2 * n, 2 * j) * (-1) ** j * x ** (2 * j) for j in range(n + 1))
    q = sum(mp.binomial(2 * n, 2 * j + 1) * (-1) ** j * x ** (2 * j + 1) for j in range(n))
    check(f"(2.4) p_{n}, q_{n}", np.array([float(v) for v in p]) / (1 + x**2) ** n + 1j * np.array([float(v) for v in q]) / (1 + x**2) ** n,
          phi(n, x) + 1j * psi(n, x), atol=1e-12)
    u = (1 - x**2) / (1 + x**2)
    T = np.cos(n * np.arccos(u))
    U = np.sin(n * np.arccos(u)) / np.sqrt(1 - u**2 + 1e-300)
    check(f"(2.5) Chebyshev form, n={n}", phi(n, x) + 1j * psi(n, x), T + 1j * 2 * x / (1 + x**2) * U, atol=1e-9)
    tb = np.arctan2(1, x)
    check(f"phi_{n} = (-1)^n TB_2n, psi_{n} = (-1)^(n+1) SB_2n", phi(n, x) + 1j * psi(n, x),
          (-1) ** n * np.cos(2 * n * tb) + 1j * (-1) ** (n + 1) * np.sin(2 * n * tb), atol=1e-13)
d = lambda f, s, h=1e-6: (f(s + h) - f(s - h)) / (2 * h)
for n in (1, 3, -2):
    check(f"(2.3) gamma_{n}' = i n [gamma_n + (gamma_(n+1) + gamma_(n-1))/2]", d(lambda s: gamma(n, s), x[:37]),
          1j * n * (gamma(n, x[:37]) + (gamma(n + 1, x[:37]) + gamma(n - 1, x[:37])) / 2), atol=1e-6)
n_ = 4
zeros = np.tan((2 * np.arange(2 * n_) + 1) * np.pi / (4 * n_))
check("zeros of phi_4", phi(n_, zeros[np.abs(zeros) < 1e6]), 0, atol=1e-10)

print("\n== Section 3: expansions ==")
for c in (0.3, 1.0, 2.5, 5.0):
    co = mapped_fft(lambda s: c / (c**2 + s**2), 512)
    ns = np.arange(-20, 21)
    check(f"Prop 3.4 coefficients, c={c}", co(ns), cauchy_c(ns, c), atol=1e-15)
    kap = (1 - c) / (1 + c)
    xs = np.concatenate([np.linspace(-300, 300, 300001), [0.0, -1e12, 1e12]])
    f = c / (c**2 + xs**2)
    for N in (0, 3, 7):
        S = 1 / (1 + c) + sum(2 / (1 + c) ** 2 * kap ** (n - 1) * phi(n, xs) for n in range(1, N + 1)) if N else np.full_like(xs, 1 / (1 + c))
        sup = np.max(np.abs(f - S))
        want = 2 * abs(kap) ** N / ((1 + c) ** 2 * (1 - abs(kap))) if c != 1 or N == 0 else 0.0
        check(f"(3.4) sup error is attained, c={c}, N={N}", sup, want, atol=1e-13)
        l2 = np.sum(np.abs(c / (c**2 + xg**2) - (1 / (1 + c) + sum(2 / (1 + c) ** 2 * kap ** (n - 1) * phi(n, xg) for n in range(1, N + 1)))) ** 2) * 2 / M
        check(f"(3.3) L2 error, c={c}, N={N}", l2, 4 / (1 + c) ** 4 * kap ** (2 * N) / (1 - kap**2), atol=1e-13)
# arctan, Heaviside (coefficients by the theta integral: arctan = pi theta/2)
for n in range(1, 7):
    bn = integrate.quad(lambda t: np.pi * t / 2 * np.sin(n * np.pi * t), -1, 1)[0]
    hn = integrate.quad(lambda t: 0.5 * (1 + np.sign(t)) * np.sin(n * np.pi * t), -1, 1, points=[0])[0]
    check(f"(3.1) arctan b_{n}", bn, (-1) ** (n + 1) / n, atol=1e-12)
    check(f"(3.1) Heaviside b_{n}", hn, 2 / (np.pi * n) if n % 2 else 0.0, atol=1e-12)
xs = np.concatenate([np.linspace(-200, 200, 400001), [-1e14, 1e14]])
t = np.arctan2(1.0, xs)
for N, want in [(5, 0.105), (20, 0.032), (80, 0.0080)]:
    Sh = sum(4 / np.pi * np.cos(m * t) / m**2 for m in range(1, N + 1, 2))
    check(f"Remark 3.3: half-angle sup error, m <= {N}", np.max(np.abs(np.arctan(xs) - Sh)), want, atol=6e-4 if N < 80 else 6e-5)
    Sr = sum((-1) ** (k + 1) / k * psi(k, xs) for k in range(1, N + 1))
    check(f"Prop 3.2: rational partial sum S_{N} has sup error pi/2", np.max(np.abs(np.arctan(xs) - Sr)), np.pi / 2, atol=1e-6)
# Figure 3 caption: the overshoot of S_20 near x = 13
xo = np.linspace(1, 60, 59001)
S20 = sum((-1) ** (k + 1) / k * psi(k, xo) for k in range(1, 21))
true("Fig. 3: S_20 of arctan has its largest value, above pi/2, near x = 13", abs(xo[np.argmax(S20)] - 13) < 1 and S20.max() > np.pi / 2,
     f"{S20.max():.4f} at x = {xo[np.argmax(S20)]:.2f}")
SH = 0.5 + sum(2 / (np.pi * k) * psi(k, xo) for k in range(1, 21, 2))
true("Fig. 3: S_20 of H has its largest value, above 1, near x = 13", abs(xo[np.argmax(SH)] - 13) < 1 and SH.max() > 1,
     f"{SH.max():.4f} at x = {xo[np.argmax(SH)]:.2f}")
# Predict box of Section 3.2: x/sqrt(1+x^2), 1/(4+x^2), sin x/(1+x^2); the last one is answered in Section 3.5
cq = mapped_fft(lambda s: s / np.sqrt(1 + s**2), 2**16)
nq = np.array([100, 400, 1600])
check("Sec. 3.2 (Predict): x/sqrt(1+x^2) is in row 4, n |c_n| -> 1/pi", nq * np.abs(cq(nq)), 1 / np.pi, rtol=1e-3)
SQ = sum(2 * (cq(k) * 1j).real * psi(k, np.array([1e12])) for k in range(1, 201))
true("Sec. 3.2 (Predict): x/sqrt(1+x^2), S_200 -> 0 at infinity, so the uniform error stays 1", abs(SQ[0]) < 1e-6, f"{abs(SQ[0]):.1e}")
nq = np.arange(0, 12)
check("Sec. 3.2 (Predict): 1/(4+x^2) is in row 1, c_n = (Prop 3.4 with c = 2)/2, ratio 1/3", mapped_fft(lambda s: 1 / (4 + s**2), 256)(nq), cauchy_c(nq, 2.0) / 2, atol=1e-15)
check("Sec. 3.2 (Predict): 1/(4+x^2), |c_(n+1)/c_n| = 1/3", np.abs(cauchy_c(nq[2:], 2.0) / cauchy_c(nq[1:-1], 2.0)), 1 / 3, atol=1e-14)
cs = mapped_fft(lambda s: np.sin(s) / (1 + s**2), 2**16)
nq = np.arange(2, 400)
check("Sec. 3.5: sin x/(1+x^2) has c_n = (a_(n-1) + 2 a_n + a_(n+1))/(8i), n >= 2", cs(nq), (trig_a(nq - 1, 1.0) + 2 * trig_a(nq, 1.0) + trig_a(nq + 1, 1.0)) / 8j, atol=1e-9)
nq = np.arange(900, 1101)
envq = np.max(nq**1.75 * np.abs(trig_a(nq - 1, 1.0) + 2 * trig_a(nq, 1.0) + trig_a(nq + 1, 1.0)) / 8)
check("Sec. 3.5: these c_n decay like n^(-7/4), envelope constant 2^(1/4)/(4 sqrt(pi)) = 0.1677", envq, 2**0.25 / (4 * np.sqrt(np.pi)), rtol=1e-2)
L1e, L3e = lag_exact(1, 2, 400), lag_exact(3, 2, 400)  # exact rational values at s = 2
ae = [None] + [Fr((-1) ** (k + 1) * 2, k) * L1e[k - 1] for k in range(1, 401)]  # e a_k(1)
true("Sec. 3.5: c_n = (-1)^n L^(3)_(n-2)(2) / (i e (n-1) n (n+1)) for 2 <= n < 400, in exact arithmetic",
     all((ae[k - 1] + 2 * ae[k] + ae[k + 1]) / 8 == Fr((-1) ** k, (k - 1) * k * (k + 1)) * L3e[k - 2] for k in range(2, 400)))
nq = np.arange(2, 20001)
cabs = np.abs(trig_a(nq - 1, 1.0) + 2 * trig_a(nq, 1.0) + trig_a(nq + 1, 1.0)) / 8
tail = lambda N: 2 * (cabs[nq > N].sum() + 0.17 * 20000**-0.75 / 0.75)  # 2 sum_{n > N} |c_n|; beyond 20000 by the envelope
true("Sec. 3.5: sum |c_n| converges for sin x/(1+x^2): the terms beyond n = 2000 add less than 1e-3",
     cabs[nq > 2000].sum() + 0.17 * 20000**-0.75 / 0.75 < 1e-3, f"sum over 2 <= n <= 2000: {cabs[nq <= 2000].sum():.5f}, beyond: < {cabs[nq > 2000].sum() + 0.17 * 20000**-0.75 / 0.75:.1e}")
thu, xu = midpoint_grid(8192)
eu = [np.max(np.abs(np.sin(xu) / (1 + xu**2) - evaluate(cs, N, xu).real)) for N in (10, 50, 200, 1000)]
true("Sec. 3.5: the partial sums of sin x/(1+x^2) converge uniformly: sup error at N = 10, 50, 200, 1000 decreases and is at most 2 sum_{n>N} |c_n|",
     all(e1 > e2 for e1, e2 in zip(eu, eu[1:])) and all(e <= tail(N) for e, N in zip(eu, (10, 50, 200, 1000))), ", ".join(f"{e:.1e}" for e in eu))
# Table 1 rates
cq = mapped_fft(lambda s: 1 / (1 + s**4), 2**12)
check("Ex. 2: 1/(1+x^4): c_0 = 1/2, even c_n = 0", np.array([cq(0)] + [cq(k) for k in range(2, 21, 2)]), np.array([0.5] + [0] * 10), atol=1e-15)
check("Ex. 2: odd ratio 3 - 2 sqrt 2", np.abs(cq(np.arange(3, 16, 2)) / cq(np.arange(1, 14, 2))), 3 - 2 * np.sqrt(2), atol=1e-12)
w = np.exp(1j * np.pi * th)
check("Ex. 2: F(w) = (1+w)^4 / (2(1+6w^2+w^4))", 1 / (1 + xg**4), (1 + w) ** 4 / (2 * (1 + 6 * w**2 + w**4)), atol=1e-12)
cs = mapped_fft(lambda s: 1 / np.sqrt(1 + s**2), 2**14)
nn = np.arange(1, 60)
check("Ex. 3: (1+x^2)^(-1/2) = 2/pi + (4/pi) sum (-1)^(n+1) phi_n/(4n^2-1)", np.concatenate([[cs(0)], 2 * cs(nn).real]),
      np.concatenate([[2 / np.pi], 4 / np.pi * (-1.0) ** (nn + 1) / (4 * nn**2 - 1)]), atol=1e-8)
true("Table 1: n^2 |c_n| -> 1/(2 pi) for (1+x^2)^(-1/2)", abs(2 / (np.pi * (4 * 300**2 - 1)) * 300**2 - 1 / (2 * np.pi)) < 1e-6)
ce = mapped_fft(lambda s: np.exp(-np.abs(s)), 2**16)
true("Table 1: n^2 |c_n| ~ 0.159 for exp(-|x|)", abs(np.max(np.abs(ce(np.arange(200, 202)))) * 200**2 - 1 / (2 * np.pi)) < 2e-3)
cg = np.abs(mapped_fft(lambda s: np.exp(-s**2), 2**15)(np.arange(0, 200)))
ns = np.arange(4, 80, 4)
ys = np.array([np.log(np.max(cg[k:k + 4])) for k in ns])
A = np.linalg.lstsq(np.column_stack([ns ** (2 / 3), np.log(ns), np.ones_like(ns, dtype=float)]), ys, rcond=None)[0]
true("Sec. 3.2: exp(-x^2) fit exponent about -1.5 n^(2/3) (window maxima, n = 4..76)", -1.6 < A[0] < -1.3, f"{A[0]:.3f}")
# Theorem 3.5
for al in (0.5, 1.0, 3.0):
    ct = mapped_fft(lambda s: np.exp(1j * al * s), 2**16)
    nn = np.arange(1, 9)
    check(f"Thm 3.5: a_n({al}) against the mapped FFT (2^16 samples)", ct(nn), trig_a(nn, al), atol=5e-3)
    with mp.workdps(40):
        L1 = lag1(4000, 2 * mp.mpf(al))
        an = [(-1) ** (n + 1) * mp.e ** (-al) * 2 * al / n * L1[n - 1] for n in range(1, 4001)]
        tail = mp.fsum(a**2 for a in an)
    true(f"Parseval: sum a_n({al})^2 -> 1 - e^(-2 alpha) (4000 terms)", abs(float(tail) - (1 - np.exp(-2 * al))) < 3 * np.sqrt(2 * al) / (np.pi * np.sqrt(4000)),
         f"sum {float(tail):.6f}, limit {1 - np.exp(-2 * al):.6f}")
    for N in (5, 17):
        SN = np.exp(-al) + sum((-1) ** n * trig_a(n, al) for n in range(1, N + 1))
        check(f"S_N(infinity) = e^(-alpha) L_N(2 alpha), alpha={al}, N={N}", SN, np.exp(-al) * eval_laguerre(N, 2 * al), atol=1e-12)
check("cos x = (1/e)(1 + 2 phi_1 + 0 phi_2 - 2/3 phi_3 + 2/3 phi_4 - 2/5 phi_5 ...)", trig_a(np.arange(1, 6), 1.0) * np.e, [2, 0, -2 / 3, 2 / 3, -2 / 5], atol=1e-13)
# Figure 4 caption: where the error of S_N for cos x first reaches 0.1
xc = np.linspace(0, 20, 200001)
for N, want in [(10, 1.6), (40, 3.8)]:
    SN = np.exp(-1.0) + sum(trig_a(k, 1.0) * phi(k, xc) for k in range(1, N + 1))
    thr = xc[np.argmax(np.abs(np.cos(xc) - SN) >= 0.1)]
    true(f"Fig. 4: cos x, N = {N}: the error first reaches 0.1 at |x| = {want}", abs(thr - want) < 0.05, f"{thr:.3f}")
with mp.workdps(30):
    L1 = lag1(21500, mp.mpf(2))
    big = [abs(mp.e ** -1 * 2 / n * L1[n - 1]) * n**0.75 for n in range(20000, 21500)]
true("(3.6) envelope constant 2^(1/4)/sqrt(pi) = 0.671", abs(float(max(big)) - 2**0.25 / np.sqrt(np.pi)) < 0.01, f"{float(max(big)):.4f}")
for al in ((3 - np.sqrt(3)) / 2, (3 + np.sqrt(3)) / 2):
    true(f"Ex. 8: a_3({al:.4f}) = 0, a_4 != 0", abs(trig_a(3, al)) < 1e-14 and abs(trig_a(4, al)) > 1e-3, f"a_4 = {trig_a(4, al):.4f}")

print("\n== Section 4: mapped FFT ==")
rng = np.random.default_rng(0)
cc = {m: (rng.normal() + 1j * rng.normal()) * 0.5 ** abs(m) for m in range(-40, 41)}
for Mm in (8, 9):
    c = mapped_fft(lambda s: sum(v * gamma(m, s) for m, v in cc.items()), Mm)
    for n in range(-3, 4):
        want = sum((-1) ** (k * (Mm + 1)) * cc.get(n + k * Mm, 0) for k in range(-10, 11))
        check(f"(4.1) aliasing, M={Mm}, n={n}", c(n), want, atol=1e-13)
mp.mp.dps = 50
beta, N = mp.mpf(5), 12


def exact(Lv, Mv, b=beta, Nv=N):
    Lv = mp.mpf(Lv)
    r = (b - Lv) / (b + Lv)
    e = [Lv / (b + Lv) ** 2 * r ** (Mv - 1) / (1 + r**Mv) * (r**k + r ** (-k)) for k in range(-Nv, Nv + 1)]
    T = 2 * Lv / (b + Lv) ** 2 * r**Nv / (1 - r)
    A = 2 * Lv / (b + Lv) ** 2 * r ** (Mv - Nv - 1) * (1 - r ** (2 * Nv + 1)) / ((1 + r**Mv) * (1 - r))
    return e, T, A


for Mv, emax_w, A_w, tot_w in [(32, "1.25e-5", "7.52e-5", None), (64, "2.90e-11", "1.74e-10", None), (128, "1.56e-22", "9.36e-22", None)]:
    e, T, A = exact(1, Mv)
    true(f"Table 2, L=1, M={Mv}: E^al of (4.4) equals the sum of the per-mode errors of (4.4)", abs(A - mp.fsum(e)) < mp.mpf(10) ** -40 * max(A, 1))
    true(f"Table 2, L=1, M={Mv}: max, A = {emax_w}, {A_w}", mp.nstr(max(e), 3) == mp.nstr(mp.mpf(emax_w), 3) and mp.nstr(A, 3) == mp.nstr(mp.mpf(A_w), 3),
         f"max {mp.nstr(max(e), 4)}, A {mp.nstr(A, 4)}, T {mp.nstr(T, 6)}, T+A {mp.nstr(T + A, 6)}")
    c = mapped_fft(lambda s: 5 / (25 + s**2), Mv, 1.0)
    ns = np.arange(-N, N + 1)
    got = np.abs(c(ns) - cauchy_c(ns, 5.0, 1.0))
    if Mv < 128:
        check(f"(4.4) per-mode aliasing error, float64, M={Mv}", got, np.array([float(v) for v in e]), atol=5e-17, rtol=1e-9)
    xe = np.array([-1e12, 1e12])
    S = sum(c(k) * gamma(k, xe) for k in ns)
    check(f"(4.2) is an equality at infinity, M={Mv}", np.abs(0 - S), float(T + A), rtol=1e-12 if Mv == 32 else 1e-9)
e, T, A = exact(1, 32)
print(f"[INFO] Table 2 row M=32: T = {mp.nstr(T, 8)}, A = {mp.nstr(A, 8)}, T + A = {mp.nstr(T + A, 8)}")
true("text: E^tr_12 = 1.2846e-3", mp.nstr(T, 5) == "0.0012846")
xe = np.concatenate([np.linspace(-200, 200, 40001), [-1e12, 1e12]])
for Lv, Mv, want in [(1.0, 32, 1.3597e-3), (1.0, 64, 1.2846e-3), (1.0, 128, 1.2846e-3), (5.0, 128, 6e-17)]:
    c = mapped_fft(lambda s: 5 / (25 + s**2), Mv, Lv)
    S = sum(c(k) * gamma(k, xe, Lv) for k in range(-N, N + 1))
    err = np.max(np.abs(5 / (25 + xe**2) - S))
    true(f"Table 2 measured, L={Lv}, M={Mv}: {want:.4g}", abs(err - want) <= (5e-8 if want > 1e-10 else 1e-17), f"{err:.5e}")
check("Sec. 4.3: with L = 5, f = (1 + phi_1(x/5))/10", 5 / (25 + x**2), (1 + phi(1, x, 5.0)) / 10, atol=1e-16)
check("Fig. 5: outermost node L cot(pi/(2M)), M=16", midpoint_grid(16)[1][-1], 1 / np.tan(np.pi / 32), rtol=1e-13)
for Nn in (4, 8, 12):
    for Mv in (32, 64, 128):
        e, _, _ = exact(1, Mv, mp.mpf(10), Nn)
        c = mapped_fft(lambda s: 10 / (100 + s**2), Mv, 1.0)
        ns = np.arange(-Nn, Nn + 1)
        got = np.max(np.abs(c(ns) - cauchy_c(ns, 10.0, 1.0)))
        true(f"Ex. 5: N={Nn}, M={Mv}: 1e-13 < error < 1e-3 and float64 agrees", 1e-13 < float(max(e)) < 1e-3 and abs(got / float(max(e)) - 1) < 1e-4,
             f"{float(max(e)):.3e}")
for Mv in (32, 64, 128):
    c = mapped_fft(lambda s: 10 / (100 + s**2), Mv, 10.0)
    ns = np.arange(-12, 13)
    check(f"Ex. 5: with L = 10 the aliasing error is at roundoff level, M={Mv}", c(ns), cauchy_c(ns, 10.0, 10.0), atol=1e-15)
_, xj = midpoint_grid(64)
for n in (0, 5, 32):
    ph = mapped_fft(lambda s: gamma(n, s), 64)
    raw = np.fft.fft(gamma(n, xj))[n % 64] / 64
    check(f"Ex. 6: without the phase step, c_{n} is multiplied by exp(i n pi theta_0)", raw, np.exp(1j * n * np.pi * (-1 + 1 / 64)) * ph(n), atol=1e-13)

print("\n== Section 5: unweighted space and Hilbert transform ==")
tt = -np.pi + (2 * np.arange(2048) + 1) * np.pi / 2048
xt = np.tan(tt / 2)
Gr = np.array([[np.sum(rho(m, xt) * np.conj(rho(n, xt)) * (1 + xt**2) / 2) * 2 * np.pi / 2048 for n in range(-3, 4)] for m in range(-3, 4)])
check("rho_n orthonormal in L^2(R)", Gr, np.eye(7), atol=1e-13)
check("conj(rho_n) = rho_(-n-1)", np.array([np.conj(rho(n, x)) - rho(-n - 1, x) for n in range(-4, 5)]), 0, atol=1e-14)
mp.mp.dps = 20
for n, x0 in [(0, 0.7), (2, -1.3), (5, 2.0)]:
    rhs = (-1) ** n * mp.quad(lambda s: mp.e ** (-s) * mp.laguerre(n, 0, 2 * s) * mp.expj(x0 * s), [0, 5, 15, 40, mp.inf])
    check(f"(5.2) sqrt(pi) rho_{n}({x0}) as a Laguerre integral", complex(rhs), np.sqrt(np.pi) * rho(n, x0), atol=1e-13)
for z in (0.3, -0.2 + 0.1j):
    for x0 in (0.4, -2.0):
        lhs = sum(z**n * (-1) ** n * np.sqrt(np.pi) * rho(n, x0) for n in range(200))
        check(f"generating function: sum z^n (-1)^n sqrt(pi) rho_n = 1/((1-ix)+z(1+ix)), z={z}, x={x0}", lhs, 1 / ((1 - 1j * x0) + z * (1 + 1j * x0)), atol=1e-13)
for n in range(1, 5):
    check(f"Ex. 9: gamma_{n}/(1+x^2) = (sqrt(pi)/2)(rho_n + rho_(n-1))", gamma(n, x) / (1 + x**2), np.sqrt(np.pi) / 2 * (rho(n, x) + rho(n - 1, x)), atol=1e-15)
    for al in (0.6, 2.0):
        lag = (-1) ** n * np.exp(-al) * (eval_laguerre(n, 2 * al) - eval_laguerre(n - 1, 2 * al))
        check(f"Ex. 9: c_{n}(e^(i {al} x)) = (-1)^n e^(-alpha)(L_n - L_(n-1))(2 alpha) = a_n", lag, trig_a(n, al), atol=1e-14)
for n, k in [(0, 0), (2, 3), (-2, 1), (-3, -1)]:
    check(f"rho_{n} rho_{k} = (rho_(n+k) + rho_(n+k+1))/(2 sqrt pi)", rho(n, x) * rho(k, x), (rho(n + k, x) + rho(n + k + 1, x)) / (2 * np.sqrt(np.pi)), atol=1e-15)
for n in (0, 2, -3):
    check(f"rho_{n}' tridiagonal formula", d(lambda s: rho(n, s), x[:37]),
          0.5j * (n * rho(n - 1, x[:37]) + (2 * n + 1) * rho(n, x[:37]) + (n + 1) * rho(n + 1, x[:37])), atol=1e-7)
u = (1 - x**2) / (1 + x**2)
for n in range(4):
    V = eval_jacobi(n, -0.5, 0.5, u) / eval_jacobi(n, -0.5, 0.5, 1.0)
    Wp = eval_jacobi(n, 0.5, -0.5, u) / eval_jacobi(n, 0.5, -0.5, 1.0) * (2 * n + 1)
    check(f"Thm 5.1: Phi_{2 * n} = V_n(u)/(1+x^2), Phi_{2 * n + 1} = x W_n(u)/(1+x^2)", Phi(2 * n, x) + 1j * Phi(2 * n + 1, x),
          V / (1 + x**2) + 1j * x * Wp / (1 + x**2), atol=1e-13)
check("Phi_0..Phi_3 explicit", np.array([Phi(k, x) for k in range(4)]),
      np.array([1 / (1 + x**2), x / (1 + x**2), (1 - 3 * x**2) / (1 + x**2) ** 2, x * (3 - x**2) / (1 + x**2) ** 2]), atol=1e-15)
check("V_1 = 2u - 1, W_1 = 2u + 1", [eval_jacobi(1, -0.5, 0.5, 0.3) / eval_jacobi(1, -0.5, 0.5, 1.0), 3 * eval_jacobi(1, 0.5, -0.5, 0.3) / eval_jacobi(1, 0.5, -0.5, 1.0)], [2 * 0.3 - 1, 2 * 0.3 + 1], atol=1e-14)
# Section 5.3: tails of the Phi_k, distance from Phi_1 to the integrable functions of R_n, explicit sequence
for j in range(4):
    check(f"Sec. 5.3: x^2 Phi_{2 * j}(x) -> (-1)^j (2j+1) and x Phi_{2 * j + 1}(x) -> (-1)^j at +infinity and at -infinity",
          [1e14 * Phi(2 * j, 1e7), 1e7 * Phi(2 * j + 1, 1e7), 1e14 * Phi(2 * j, -1e7), -1e7 * Phi(2 * j + 1, -1e7)],
          [(-1) ** j * (2 * j + 1), (-1) ** j] * 2, atol=1e-6)
for nq in (0, 1, 2, 5):
    mu = -((-1.0) ** np.arange(nq + 1)) / (nq + 1)
    mu[0] += 1  # projection of (1, 0, ..., 0) on the hyperplane sum (-1)^j mu_j = 0
    Rq = lambda s: sum(mu[j] * Phi(2 * j + 1, s) for j in range(nq + 1))
    dq = np.sqrt(integrate.quad(lambda s: (Phi(1, s) - Rq(s)) ** 2, -np.inf, np.inf, limit=400)[0])
    check(f"Sec. 5.3: distance from Phi_1 to the integrable functions of R_{nq} = sqrt(pi/(2(n+1)))", dq, np.sqrt(np.pi / (2 * (nq + 1))), atol=1e-8)
    true(f"Sec. 5.3: that closest function is integrable (x R(x) -> 0), n = {nq}", abs(1e6 * Rq(1e6)) < 1e-5)
check("Sec. 5.3: the same distance by least squares over all P of degree <= 2n (no use of the Phi_k), n = 0, 1, 2, 5, 10",
      [dist_ls(nq) for nq in (0, 1, 2, 5, 10)], [np.sqrt(np.pi / (2 * (nq + 1))) for nq in (0, 1, 2, 5, 10)], atol=1e-12)
eq = [integrate.quad(lambda s: (Phi(1, s) * (s**2 / (1 + s**2)) ** m) ** 2, -np.inf, np.inf, limit=400)[0] for m in (1, 5, 40)]
check("Sec. 5.3: ||Phi_1 - Phi_1[1 - (x^2/(1+x^2))^m]||^2 = B(2m + 3/2, 1/2), m = 1, 5, 40", eq, [beta_fn(2 * m + 1.5, 0.5) for m in (1, 5, 40)], rtol=1e-8)
true("Sec. 5.3: these errors decrease to zero like m^(-1/4)", eq[0] > eq[1] > eq[2] and abs(eq[2] / np.sqrt(np.pi / 80) - 1) < 0.02, ", ".join(f"{np.sqrt(e):.4f}" for e in eq))


def hilbert(f, x0):
    """(1/pi) p.v. int f(y)/(x0 - y) dy by quadrature (Cauchy weight)."""
    v = integrate.quad(f, x0 - 50, x0 + 50, weight="cauchy", wvar=x0, limit=400)[0]
    rest = integrate.quad(lambda s: f(s) / (x0 - s), -np.inf, x0 - 50, limit=400)[0] + integrate.quad(lambda s: f(s) / (x0 - s), x0 + 50, np.inf, limit=400)[0]
    return (-v + rest) / np.pi


for x0 in (-2.0, 0.3, 4.0):
    for k in range(4):
        want = Phi(k + 1, x0) if k % 2 == 0 else -Phi(k - 1, x0)
        check(f"(5.4) H Phi_{k} at x = {x0}", hilbert(lambda s: Phi(k, s), x0), want, atol=1e-8)
    check(f"H[(1+x^2)^-2]({x0}) = x(x^2+3)/(2(1+x^2)^2)", hilbert(lambda s: (1 + s**2) ** -2, x0), x0 * (x0**2 + 3) / (2 * (1 + x0**2) ** 2), atol=1e-8)
check("(1+x^2)^-2 = (3/4) Phi_0 + (1/4) Phi_2", (1 + x**2) ** -2, 0.75 * Phi(0, x) + 0.25 * Phi(2, x), atol=1e-15)
# Exercise 10, by hand: (1+x^2)^-3
uq = np.array([-0.7, 0.3, 0.9])  # three points determine a polynomial of degree 2
check("Ex. 10: V_2 = 4u^2 - 2u - 1, W_2 = 4u^2 + 2u - 1", [eval_jacobi(2, -0.5, 0.5, uq) / eval_jacobi(2, -0.5, 0.5, 1.0), 5 * eval_jacobi(2, 0.5, -0.5, uq) / eval_jacobi(2, 0.5, -0.5, 1.0)],
      [4 * uq**2 - 2 * uq - 1, 4 * uq**2 + 2 * uq - 1], atol=1e-14)
check("Ex. 10: Phi_4, Phi_5 explicit", np.array([Phi(4, x), Phi(5, x)]), np.array([(1 - 10 * x**2 + 5 * x**4), x * (5 - 10 * x**2 + x**4)]) / (1 + x**2) ** 3, atol=1e-14)
check("Ex. 10: (1+x^2)^-3 = (10 Phi_0 + 5 Phi_2 + Phi_4)/16", (1 + x**2) ** -3.0, (10 * Phi(0, x) + 5 * Phi(2, x) + Phi(4, x)) / 16, atol=1e-15)
H3 = lambda s: s * (3 * s**4 + 10 * s**2 + 15) / (8 * (1 + s**2) ** 3)
check("Ex. 10: (10 Phi_1 + 5 Phi_3 + Phi_5)/16 = x(3x^4 + 10x^2 + 15)/(8(1+x^2)^3)", (10 * Phi(1, x) + 5 * Phi(3, x) + Phi(5, x)) / 16, H3(x), atol=1e-15)
for x0 in (-2.0, 0.3, 1.0, 4.0):
    check(f"Ex. 10: H[(1+x^2)^-3]({x0}) by quadrature equals that function", hilbert(lambda s: (1 + s**2) ** -3.0, x0), H3(x0), atol=1e-8)
check("Ex. 10: H[(1+x^2)^-3](1) = 7/16", H3(1.0), 7 / 16, atol=1e-16)
xh = np.array([-30.0, -3.0, -0.5, 0.0, 0.5, 2.0, 3.0, 10.0, 30.0, 1e3])
for Mv in (6, 8, 16, 64):
    check(f"Ex. 10: FFT Hilbert transform of (1+x^2)^-3 exact for M={Mv}", hilbert_fft(lambda s: (1 + s**2) ** -3.0, Mv, xh), H3(xh), atol=1e-15)
e4 = np.max(np.abs(hilbert_fft(lambda s: (1 + s**2) ** -3.0, 4, xh) - H3(xh)))
true("Ex. 10: for (1+x^2)^-3 the FFT method is not exact at M=4", e4 > 1e-2, f"{e4:.1e}")
for Mv in (4, 6, 8, 16, 64):
    check(f"Ex. 10: FFT Hilbert transform of (1+x^2)^-2 exact for M={Mv}", hilbert_fft(lambda s: (1 + s**2) ** -2, Mv, xh), xh * (xh**2 + 3) / (2 * (1 + xh**2) ** 2), atol=1e-15)
errs = {Mv: np.max(np.abs(hilbert_fft(lambda s: np.exp(-s**2), Mv, xh) - 2 / np.sqrt(np.pi) * dawsn(xh))) for Mv in (16, 32, 64, 128)}
print("[INFO] Ex. 10: e^(-x^2) errors", {k: f"{v:.2e}" for k, v in errs.items()})
true("Ex. 10: about 3e-3 at M=16 and 9e-12 at M=128", 2.5e-3 < errs[16] < 3.5e-3 and 8.5e-12 < errs[128] < 9.5e-12)
imag = {Mv: np.max(np.abs(hilbert_fft(lambda s: np.exp(-s**2), Mv, xh).imag)) for Mv in (16, 32, 64, 128)}
true("Ex. 10: the computed transform of a real function is real up to roundoff", max(imag.values()) < 1e-14, f"{max(imag.values()):.1e}")
check("Dawson check: H[e^(-x^2)](1.3) by quadrature = (2/sqrt(pi)) D(1.3)", hilbert(lambda s: np.exp(-s**2), 1.3), 2 / np.sqrt(np.pi) * dawsn(1.3), atol=1e-9)

print("\n== Section 6: other weights ==")
xw = np.linspace(-1, 1, 2001)
Th = np.clip(2 * xw, -1, 1)
for k in range(1, 6):
    true(f"Ex. 12: sin(k pi Theta) = 0 outside the window, k={k}", np.max(np.abs(np.sin(k * np.pi * Th[np.abs(xw) > 0.5]))) < 1e-12)
h = lambda s: s + s**3
wh = lambda s: 2 * (1 + 3 * s**2) / (np.pi * (1 + h(s) ** 2))
true("Ex. 13: int omega_h = 2", abs(integrate.quad(wh, -np.inf, np.inf)[0] - 2) < 1e-9)
true("Ex. 13: omega_h ~ 6/(pi x^4)", abs(wh(1e4) * 1e16 - 6 / np.pi) < 1e-3)


def jacobi_gram(a, b, q, qq, K=4):
    sig = lambda s: np.abs(s) ** (2 * a) * (1 + s**2) ** b
    uu = lambda s: (1 - s**2) / (1 + s**2)
    chi = [lambda s, n=n: eval_jacobi(n, a - 0.5, 2 * q - 1.5 - a - b, uu(s)) / (1 + s**2) ** q for n in range(K)]
    chi += [lambda s, n=n: s * eval_jacobi(n, a + 0.5, 2 * qq - 2.5 - a - b, uu(s)) / (1 + s**2) ** qq for n in range(K)]
    G = np.array([[integrate.quad(lambda s: f(s) * g(s) * sig(s), -np.inf, np.inf, limit=400)[0] for g in chi] for f in chi])
    D = np.sqrt(np.diag(G))
    return G / np.outer(D, D)


for pars in [(0, -1, 0, 1), (0, 0, 1, 1), (0.7, 0.3, 2, 2), (1, -1, 1, 1), (0, -2, 0, 1)]:
    check(f"Thm 6.2: orthogonality for (a, b, q, q') = {pars}", jacobi_gram(*pars), np.eye(8), atol=1e-8)
def jacobi_pars(a, b, q, qq):
    """Last row of Table 3: (alpha, beta) of the even and of the odd members."""
    return (a - Fr(1, 2), 2 * q - Fr(3, 2) - a - b), (a + Fr(1, 2), 2 * qq - Fr(5, 2) - a - b)


hf = Fr(1, 2)
true("Table 3: row 1 is the last row with (a, b, q, q') = (0, -1, 0, 1)", jacobi_pars(0, -1, 0, 1) == ((-hf, -hf), (hf, hf)))
true("Table 3: row 2 is the last row with (a, b, q, q') = (0, 0, 1, 1)", jacobi_pars(0, 0, 1, 1) == ((-hf, hf), (hf, -hf)))
for s in (Fr(2), Fr(7, 4)):
    true(f"Table 3: row 3 is the last row with (a, b, q, q') = (0, -s, 0, 1), s = {s}", jacobi_pars(0, -s, 0, 1) == ((-hf, s - 3 * hf), (hf, s - hf)))


def proportional(a, b):
    """a = c b for a constant c (least squares), to roundoff."""
    c = np.vdot(b, a) / np.vdot(b, b)
    return np.max(np.abs(a - c * b)) < 1e-12 * np.max(np.abs(a))


for n in range(4):
    ok = [proportional(eval_jacobi(n, -0.5, -0.5, u), phi(n, x)),
          proportional(x * eval_jacobi(n, 0.5, 0.5, u) / (1 + x**2), psi(n + 1, x)),
          proportional(eval_jacobi(n, -0.5, 0.5, u) / (1 + x**2), Phi(2 * n, x)),
          proportional(x * eval_jacobi(n, 0.5, -0.5, u) / (1 + x**2), Phi(2 * n + 1, x))]
    true(f"Table 3 rows 1-2: chi_k are constant multiples of phi_n, psi_(n+1), Phi_2n, Phi_2n+1 (n={n})", all(ok), str(ok))
for K in (1, 2):
    # Ex. 14: least squares fit of an even L^2 function by (1+x^2)^-k, k = K..K+m, improves as m grows
    f = lambda s: np.exp(-s**2)
    errs = []
    for m in (2, 6, 10):
        tq = (2 * np.arange(4000) + 1) / 4000 * np.pi / 2  # x = tan(tq) on (0, pi/2): even part, weight dx = sec^2
        xq = np.tan(tq)
        wq = (np.pi / 2 / 4000) / np.cos(tq) ** 2
        B = np.column_stack([(1 + xq**2) ** -k for k in range(K, K + m + 1)])
        sw = np.sqrt(wq)
        coef = np.linalg.lstsq(B * sw[:, None], f(xq) * sw, rcond=None)[0]
        errs.append(np.sqrt(np.sum((f(xq) - B @ coef) ** 2 * wq)))
    true(f"Ex. 14: dropping powers below {K}: L2 error of e^(-x^2) decreases with m = 2, 6, 10", errs[0] > errs[1] > errs[2], ", ".join(f"{e:.1e}" for e in errs))

print()
if FAIL:
    print(f"{len(FAIL)} of {COUNT[0]} checks FAILED:")
    for f in FAIL:
        print("  -", f)
    sys.exit(1)
print(f"all {COUNT[0]} checks passed")
