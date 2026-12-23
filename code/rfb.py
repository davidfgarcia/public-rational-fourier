"""Rational Fourier basis on the real line: small reference implementation.

This module accompanies the paper "Rational Fourier series on the real line".
Section numbers refer to that paper.

    theta(x) = (2/pi) arctan(x / L)                 angle variable, Section 2
    gamma_n(x) = ((1 + i x/L) / (1 - i x/L))^n      = exp(i n pi theta(x))
    phi_n = cos(n pi theta), psi_n = sin(n pi theta)
    rho_n(x) = pi^{-1/2} (1 + i x)^n / (1 - i x)^{n+1}   unweighted basis, Section 5

Only numpy and scipy are needed.
"""

import numpy as np
from scipy.special import eval_genlaguerre

# ---------------------------------------------------------------------------
# Basis functions (map parameter L = 1 unless stated)
# ---------------------------------------------------------------------------


def theta(x, L=1.0):
    """theta_L(x) = (2/pi) arctan(x/L) in (-1, 1)."""
    return 2.0 / np.pi * np.arctan(np.asarray(x, dtype=float) / L)


def phi(n, x, L=1.0):
    """phi_n(x/L) = cos(n pi theta_L(x)), Section 2."""
    return np.cos(n * np.pi * theta(x, L))


def psi(n, x, L=1.0):
    """psi_n(x/L) = sin(n pi theta_L(x)), Section 2."""
    return np.sin(n * np.pi * theta(x, L))


def gamma(n, x, L=1.0):
    """gamma_n(x/L) = ((1 + i x/L)/(1 - i x/L))^n, Section 2.2."""
    y = np.asarray(x, dtype=float) / L
    return ((1 + 1j * y) / (1 - 1j * y)) ** n


def rho(n, x):
    """rho_n(x) = pi^{-1/2} (1 + i x)^n / (1 - i x)^{n+1}, Section 5.1."""
    x = np.asarray(x, dtype=float)
    return (1 + 1j * x) ** n / (1 - 1j * x) ** (n + 1) / np.sqrt(np.pi)


def Phi(k, x):
    """Real basis of L^2(R), Section 5.2: Phi_{2n} + i Phi_{2n+1} = sqrt(pi) rho_n."""
    r = np.sqrt(np.pi) * rho(k // 2, x)
    return r.real if k % 2 == 0 else r.imag


# ---------------------------------------------------------------------------
# Closed-form coefficients (Section 3)
# ---------------------------------------------------------------------------


def cauchy_c(n, beta, L=1.0):
    """Complex coefficients c_n of beta/(beta^2 + x^2) in gamma_n(x/L), beta, L > 0.

    c_0 = 1/(beta + L), c_n = L/(beta + L)^2 * kappa^(|n|-1), kappa = (L - beta)/(L + beta).
    """
    n = np.abs(np.asarray(n))
    kappa = (L - beta) / (L + beta)
    out = L / (beta + L) ** 2 * np.power(kappa, np.maximum(n - 1, 0).astype(float))
    return np.where(n == 0, 1.0 / (beta + L), out)


def trig_a(n, alpha):
    """a_n(alpha) of Theorem 3.5: coefficient of e^{i alpha x} on gamma_n (n >= 1), alpha > 0.

    a_n(alpha) = (-1)^{n+1} e^{-alpha} (2 alpha / n) L^{(1)}_{n-1}(2 alpha).
    Float64 evaluation; reliable for the moderate n and alpha used in the paper.
    """
    n = np.asarray(n)
    return (-1.0) ** (n + 1) * np.exp(-alpha) * (2 * alpha / n) * eval_genlaguerre(n - 1, 1, 2 * alpha)


# ---------------------------------------------------------------------------
# Mapped FFT (Section 4)
# ---------------------------------------------------------------------------


def midpoint_grid(M, L=1.0):
    """Midpoint angles theta_j = -1 + (2j+1)/M and nodes x_j = L tan(pi theta_j / 2)."""
    th = -1.0 + (2 * np.arange(M) + 1) / M
    return th, L * np.tan(np.pi * th / 2)


def mapped_fft(f, M, L=1.0):
    """Discrete coefficients c_n^{[M]}, returned as a function of the integer n.

    Steps of Section 4.1: sample on the midpoint grid, take the normalized DFT,
    correct the phase of the offset grid.
    """
    th, x = midpoint_grid(M, L)
    yhat = np.fft.fft(f(x)) / M
    th0 = th[0]

    def c(n):
        n = np.asarray(n)
        return np.exp(-1j * n * np.pi * th0) * yhat[np.mod(n, M)]

    return c


def evaluate(c, N, x, L=1.0):
    """S_N(x) = sum_{|n| <= N} c(n) gamma_n(x/L)."""
    x = np.asarray(x, dtype=float)
    w = gamma(1, x, L)
    s = np.zeros_like(x, dtype=complex)
    for n in range(-N, N + 1):
        s += c(n) * w**n
    return s


# ---------------------------------------------------------------------------
# Hilbert transform by FFT (Section 5.4; Weideman's method on the midpoint grid)
# ---------------------------------------------------------------------------


def hilbert_fft(f, M, x_eval):
    """Hf(x) = (1/pi) p.v. int f(y)/(x - y) dy, by the expansion in the rho_n.

    With g(x) = f(x)(1 - i x) = sum_n a_n e^{i n t}, t = 2 arctan x, we have
    f = sqrt(pi) sum_n a_n rho_n and H rho_n = -i sgn(n) rho_n (sgn(0) = 1), so
    Hf(x) (1 - i x) = -i sum_n sgn(n) a_n e^{i n t}.  The a_n are computed on the
    midpoint grid exactly as in mapped_fft (the angle there is t = pi theta).
    M must be even; the M modes -M/2 <= n < M/2 are used, as in Weideman (1995),
    eq. (20): rho_n and rho_{-n-1} are conjugate, so Hf is real for real f.
    """
    a = mapped_fft(lambda x: f(x) * (1 - 1j * x), M)
    x_eval = np.asarray(x_eval, dtype=float)
    w = gamma(1, x_eval)
    s = np.zeros_like(x_eval, dtype=complex)
    for n in range(-(M // 2), M // 2):
        s += (-1j if n >= 0 else 1j) * a(n) * w**n
    return s / (1 - 1j * x_eval)
