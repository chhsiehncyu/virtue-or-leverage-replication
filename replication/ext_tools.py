# -*- coding: utf-8 -*-
"""Tools shared by the scripts for Section 7 (alternative assumptions).

Travellers have a valuation theta of quality with distribution function F on [0, 1] and
choose the option with the highest surplus theta*q - p, or no booking. market() returns
the bookings and consumer surplus for two hotels exactly, for any of the distributions
below. market3() does the same for three hotels on a grid of valuations (uniform
distribution). The functions accept numbers or numpy arrays of prices. Needs numpy only.
"""
import math
import numpy as np

H0, L0, C0, R0 = 1.3, 0.9, 0.7, 0.2


class Uniform:
    name = 'Uniform'
    def f(self, x): return 1.0 + 0 * x         # density
    def F(self, x): return x
    def M(self, x): return x**2 / 2            # integral of theta*f(theta) from 0 to x


class Power:
    """F(theta) = 1 - (1 - theta)^k. Its inverse hazard rate (1 - theta)/k is linear."""
    def __init__(self, k): self.k = k; self.name = 'Power function, k = %g' % k
    def f(self, x): return self.k * (1 - x)**(self.k - 1)
    def F(self, x): return 1 - (1 - x)**self.k
    def M(self, x): return -x * (1 - x)**self.k + (1 - (1 - x)**(self.k + 1)) / (self.k + 1)


class Beta:
    """Beta(a, b) with integer a and b, so that F and M are polynomials."""
    def __init__(self, a, b):
        self.name = 'Beta(%d, %d)' % (a, b)
        B = math.gamma(a) * math.gamma(b) / math.gamma(a + b)
        # density x^(a-1) (1-x)^(b-1) / B expanded in powers of x
        self.co = [(-1)**j * math.comb(b - 1, j) / B for j in range(b)]
        self.a = a
    def f(self, x): return sum(co * x**(self.a + j - 1) for j, co in enumerate(self.co))
    def F(self, x): return sum(co * x**(self.a + j) / (self.a + j) for j, co in enumerate(self.co))
    def M(self, x): return sum(co * x**(self.a + j + 1) / (self.a + j + 1) for j, co in enumerate(self.co))


class TruncNormal:
    """Normal distribution with mean m and standard deviation s, truncated to [0, 1]."""
    def __init__(self, m=0.5, s=0.25):
        self.m, self.s = m, s; self.name = 'Truncated normal'
        self._erf = np.vectorize(math.erf)
        self.Z = self._Phi((1 - m) / s) - self._Phi(-m / s)
    def _Phi(self, z): return 0.5 * (1 + self._erf(np.asarray(z, dtype=float) / math.sqrt(2)))
    def _phi(self, z): return np.exp(-np.asarray(z, dtype=float)**2 / 2) / math.sqrt(2 * math.pi)
    def f(self, x): return self._phi((np.asarray(x, dtype=float) - self.m) / self.s) / (self.s * self.Z)
    def F(self, x):
        return (self._Phi((np.asarray(x, dtype=float) - self.m) / self.s) - self._Phi(-self.m / self.s)) / self.Z
    def M(self, x):
        z, z0 = (np.asarray(x, dtype=float) - self.m) / self.s, -self.m / self.s
        return (self.m * (self._Phi(z) - self._Phi(z0)) - self.s * (self._phi(z) - self._phi(z0))) / self.Z


UNI = Uniform()


def market(qh, ql, ph, pl, dist=UNI):
    """Bookings and consumer surplus with a hotel of quality qh at price ph and a hotel of
    lower quality ql at price pl. Returns (Dh, Dl, CS)."""
    ph, pl = np.broadcast_arrays(np.asarray(ph, dtype=float), np.asarray(pl, dtype=float))
    cut_l = np.clip(pl / ql, 0, 1)                         # indifferent between the lower hotel and no booking
    cut_hl = np.clip((ph - pl) / (qh - ql), 0, 1)          # indifferent between the two hotels
    cut_h = np.clip(ph / qh, 0, 1)                         # indifferent between the higher hotel and no booking
    low = cut_hl > cut_l                                   # the lower hotel has bookings
    a = np.where(low, cut_l, cut_h); b = np.where(low, cut_hl, cut_h)
    F, M = dist.F, dist.M
    Dl = F(b) - F(a); Dh = 1 - F(b)
    CS = ql * (M(b) - M(a)) - pl * Dl + qh * (M(1.0) - M(b)) - ph * Dh
    return Dh, np.where(low, Dl, 0.0), np.where(low, CS, qh * (M(1.0) - M(b)) - ph * Dh)


TH3 = np.linspace(0, 1, 20001)
_W3 = np.full(TH3.size, TH3[1] - TH3[0]); _W3[[0, -1]] /= 2


def market3(q, p):
    """Bookings and consumer surplus with three hotels (uniform valuations). q is a
    sequence of three qualities and p an array of prices with last dimension 3.
    Returns (D with last dimension 3, CS)."""
    q = np.asarray(q, dtype=float); p = np.atleast_2d(np.asarray(p, dtype=float))
    D = np.zeros(p.shape); CS = np.zeros(p.shape[0])
    for s in range(0, p.shape[0], 400):
        u = TH3[None, None, :] * q[None, :, None] - p[s:s + 400, :, None]
        best = u.max(axis=1); arg = u.argmax(axis=1); buy = best > 0
        for k in range(3):
            D[s:s + 400, k] = (((arg == k) & buy) * _W3).sum(axis=1)
        CS[s:s + 400] = (np.maximum(best, 0) * _W3).sum(axis=1)
    return D, CS


def refine(f, lo, hi, n=4, m=801):
    """Maximiser of a vectorised function on [lo, hi] by repeated grid refinement."""
    for _ in range(n):
        x = np.linspace(lo, hi, m); v = f(x); i = int(np.nanargmax(v))
        lo, hi = x[max(i - 1, 0)], x[min(i + 1, m - 1)]
    return float(x[i]), float(v[i])


def solve2(f, x0, tol=1e-13, it=200):
    """Root of a function of two variables by Newton steps with numerical derivatives."""
    x = np.array(x0, dtype=float)
    for _ in range(it):
        fx = np.array(f(x)); d = 1e-7
        J = np.column_stack([(np.array(f(x + d * np.eye(2)[k])) - fx) / d for k in range(2)])
        step = np.linalg.solve(J, fx); x = x - step
        if np.abs(step).max() < tol:
            break
    return x


def cutoff(kappa, lam, dist, n=80):
    """Solution t of t - kappa = (1 - lam)(1 - F(t))/f(t) on [kappa, 1] by bisection. With
    the merchant contract the OTA's first-order conditions take this form: kappa is the
    difference in unit cost divided by the difference in quality of two adjacent options."""
    lo, hi = float(kappa), 1.0
    for _ in range(n):
        t = (lo + hi) / 2
        if t - kappa - (1 - lam) * (1 - float(dist.F(t))) / max(float(dist.f(t)), 1e-300) > 0:
            hi = t
        else:
            lo = t
    return (lo + hi) / 2
