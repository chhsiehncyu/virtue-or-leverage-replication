# -*- coding: utf-8 -*-
"""Symbolic check of the closed forms in the appendix derivations for Section 7.

Each block derives a closed form from the stated objective and compares it with the
expression printed in the appendix. Run:  python3 check_extensions.py
Needs sympy and numpy. The script stops with an error if an expression does not agree.
"""
import sympy as sp
import numpy as np

h, c, lam, r, w, K, al, be, mu, q = sp.symbols('h c lambda r w K alpha beta mu q', positive=True)
DT, DI, pT, pI = sp.symbols('D_T D_I p_T p_I', real=True)
x = 2 - lam
CS = ((DT + DI)**2 + (h - 1) * DT**2) / 2                  # high-end tier
pI_inv = 1 - DT - DI
pT_inv = h - h * DT - DI


def same(a, b):
    return sp.simplify(sp.together(a - b)) == 0


# ---------------------------------------------------------------- order of moves
reply = (c * h**2 / 2 + (1 - lam) * (h - 1) + (1 - lam + r) * pI) / x
foc_R = sp.diff(r * pI * ((pT - pI) / (h - 1) - pI) + (pT - c * h**2 / 2) * (1 - (pT - pI) / (h - 1))
                + lam * (((1 - pI)**2 + (h - 1) * (1 - (pT - pI) / (h - 1))**2) / 2), pT)
assert same(sp.solve(foc_R, pT)[0], reply)
DI_seq = (reply - pI) / (h - 1) - pI
p_seq = sp.solve(sp.diff(((1 - r) * pI - c / 2) * DI_seq, pI), pI)[0]
p_text = ((c * h**2 + 2 * (1 - lam) * (h - 1)) / (2 * (h * x - (1 - lam + r))) + c / (2 * (1 - r))) / 2
assert same(p_seq, p_text)
N = c * h**2 / 2 + (1 - lam) * (h - 1); D = h * x - (1 - lam + r)
assert same(sp.diff(N / D, lam), (h - 1) * (c * h**2 / 2 - h + r) / D**2)       # negative when c h^2 < 2(h - r)
print('order of moves: reply of the OTA, price of the incumbent and the sign of its derivative agree')

# ---------------------------------------------------------------- second independent hotel
s, wI, wJ, xJ, xI, xT = sp.symbols('s w_I w_J x_J x_I x_T', positive=True)
Om3 = ((s * xJ - wJ) * (1 - xJ) + ((1 - s) * xI - (wI - wJ)) * (1 - xI) + ((h - 1) * xT - (c * h**2 / 2 - wI)) * (1 - xT)
       + lam * (s * (1 - xJ)**2 + (1 - s) * (1 - xI)**2 + (h - 1) * (1 - xT)**2) / 2)
sol3 = sp.solve([sp.diff(Om3, v) for v in (xJ, xI, xT)], [xJ, xI, xT], dict=True)[0]
DI3 = sp.simplify(sol3[xT] - sol3[xI]); DJ3 = sp.simplify(sol3[xI] - sol3[xJ])
assert same(DI3, ((c * h**2 / 2 - wI) / (h - 1) - (wI - wJ) / (1 - s)) / x)
assert same(DJ3, ((wI - wJ) / (1 - s) - wJ / s) / x)
print('second independent hotel: the bookings of both independent hotels are 1/(2 - lambda) times a term without lambda')

# ---------------------------------------------------------------- direct channel
Om_d = (pT_inv - c * h**2 / 2) * DT + (1 - al) * (pI_inv - w) * DI + lam * CS
f1 = sp.expand(sp.diff(Om_d, DT)); f2 = sp.expand(sp.diff(Om_d, DI))
assert same(-f1, x * h * DT + (x - al) * DI - (h - c * h**2 / 2))
assert same(-f2, (x - al) * DT + (x - 2 * al) * DI - (1 - al) * (1 - w))
sold = sp.solve([f1, f2], [DT, DI], dict=True)[0]
piI_d = ((1 - al) * (w - c / 2) + al * (pI_inv.subs(sold) - c / 2)) * sold[DI]
w_d = sp.solve(sp.diff(piI_d, w), w)[0]
w_text = (c * ((h + 1) * (x - al)**2 + h * al**2) - 4 * al * (1 - lam) * (x - al)) / (4 * (1 - al) * x * (x - al))
assert same(w_d, w_text)
dw_text = al * ((4 - c * (h + 1)) * x**2 - (4 - c * (2 * h + 1)) * al * (4 - 2 * lam - al)) / (4 * (1 - al) * x**2 * (x - al)**2)
assert same(sp.diff(w_text, lam), dw_text)
assert same(x**2 - al * (4 - 2 * lam - al), (x - al)**2)
Delta = h * x * (x - 2 * al) - (x - al)**2
pass_through = sp.diff(pI_inv.subs(sold), w)
assert same(pass_through, (1 - al) * (x * (h - 1) + al) / Delta)
assert same(sp.diff(pass_through, lam), (1 - al) * (h - 1) * ((h - 1) * x**2 + 2 * al * x - al**2) / Delta**2)   # positive
print('direct channel: first-order conditions, wholesale rate, its derivative and the response of the retail price agree')

# ---------------------------------------------------------------- rival OTA with its own travellers
DI_main = h * (c * h - 2 * w) / (2 * (h - 1) * x)
a = (1 - be) * h / ((h - 1) * x)
w_c = sp.solve(sp.diff((w - c / 2) * ((1 - be) * DI_main + be * (1 - w) / 2), w), w)[0]
A = sp.Symbol('a', positive=True)
assert same(w_c, c / 4 + (a * c * h + be) / (4 * a + 2 * be))
assert same(sp.diff(c / 4 + (A * c * h + be) / (4 * A + 2 * be), A), -2 * be * (2 - c * h) / (4 * A + 2 * be)**2)
w_r = sp.solve(sp.diff((w - c / 2) * be * (1 - w) / 2, w), w)[0]
assert same(w_r, (2 + c) / 4) and same(((w - c / 2) * be * (1 - w) / 2).subs(w, w_r), be * (2 - c)**2 / 32)
print('rival OTA with its own travellers: wholesale rate, its derivative and the profit through the rival OTA alone agree')

# ---------------------------------------------------------------- rival OTA that sells the same rooms
reply0 = reply.subs(r, 0).subs(pI, w)
DI_s = (reply0 - w) / (h - 1) - w
w_s = sp.solve(sp.diff((w - c / 2) * DI_s, w), w)[0]
D0 = h * x - (1 - lam)
w_s_text = ((c * h**2 + 2 * (1 - lam) * (h - 1)) / (2 * D0) + c / 2) / 2
assert same(w_s, w_s_text)
m = c * (h - 1 + lam) / 2 + 1 - lam
pi_s_text = (h - 1) * m**2 / (4 * x * D0)
assert same(((w - c / 2) * DI_s).subs(w, w_s), pi_s_text)
assert same(sp.diff(w_s_text, lam), -(h - 1) * h * (2 - c * h) / (4 * D0**2))            # negative when c h < 2
dlog = sp.diff(sp.log(pi_s_text), lam)
gap = (2 - c) * x * D0 - m * (D0 + (h - 1) * x)                                           # positive if and only if dlog < 0
assert same(dlog, -gap / (m * x * D0))
assert same(gap.subs(c, 4 / (2 * h + 1)), (1 - lam) / (2 * h + 1))
assert same(sp.diff(gap, c), -x * D0 - (h - 1 + lam) * (D0 + (h - 1) * x) / 2)            # negative
print('rival OTA that sells the same rooms: wholesale rate, profit of the incumbent and the two signs agree')

# ---------------------------------------------------------------- capacity
Om_K = (h - h * K - DI - c * h**2 / 2) * K + (1 - K - DI - w) * DI + lam * ((K + DI)**2 + (h - 1) * K**2) / 2
DI_K = sp.solve(sp.diff(Om_K, DI), DI)[0]
assert same(DI_K, (1 - w) / x - K)
w_K = sp.solve(sp.diff((w - c / 2) * DI_K, w), w)[0]
assert same(w_K, (2 + c - 2 * x * K) / 4)
assert same(((w - c / 2) * DI_K).subs(w, w_K), (2 - c - 2 * x * K)**2 / (16 * x))
assert same(sp.solve(DI_main - K, w)[0], c * h / 2 - x * (h - 1) * K / h)
b = c / (2 * (1 - r))
p_K = sp.solve(sp.diff(((1 - r) * pI - c / 2) * (1 - K - pI), pI), pI)[0]
assert same(p_K, (1 - K + b) / 2) and same((((1 - r) * pI - c / 2) * (1 - K - pI)).subs(pI, p_K), (1 - r) * (1 - K - b)**2 / 4)
print('capacity: bookings, wholesale rates, prices and profits agree')

# ---------------------------------------------------------------- intensities above one
R0_, I0_ = sp.symbols('pi_R0 pi_I0', positive=True)
TW = R0_ * 4 * (1 - lam) / x**2 + I0_ * 2 / x + (R0_ / 2) * 4 / x**2
assert same(TW, 2 * R0_ * (3 - 2 * lam) / x**2 + 2 * I0_ / x)
assert same(sp.solve(sp.diff(TW, lam), lam)[0], 1 + I0_ / (2 * R0_ + I0_))
print('intensities above one: total welfare under the merchant contract and its highest point agree')

# ---------------------------------------------------------------- weight held by the incumbent
DT0 = (2 * (h - 1) - c * h**2 + 2 * w) / (4 * (h - 1)); DI0 = h * (c * h - 2 * w) / (4 * (h - 1))
CS0 = ((DT0 + DI0)**2 + (h - 1) * DT0**2) / 2
assert same(sp.diff(CS0, w), -DI0 / 2)
w_mu = sp.solve(sp.diff((w - c / 2) * DI0 + mu * CS0, w), w)[0]
assert same(w_mu, c * (2 * (h + 1) - h * mu) / (2 * (4 - mu)))
assert same(sp.diff(CS0.subs(w, w_mu), mu).subs(mu, 0), c**2 * h * (h - 1) / 256)
assert same(DI0.subs(w, c * (h + 1) / 4), c * h / 8)
print('weight held by the incumbent: wholesale rate and its effect on consumer surplus agree')

# ---------------------------------------------------------------- continuous quality
from model import eqm, alone
for qq in (0.5, 0.8, 0.95):
    for L in (0.0, 0.6):
        v = (4 * qq * (2 - 0.7 * qq)**2 + (1 - qq) * (2 - 0.7 - 0.7 * qq)**2) / (32 * (2 - L))
        assert abs(v - float(eqm('LM', L, l=qq)['Om'])) < 1e-12
        assert abs(qq * (2 - 0.7 * qq)**2 / (8 * (2 - L)) - float(alone('L', L, l=qq)['Om'])) < 1e-12
assert same(sp.solve(sp.diff(q * (2 - c * q)**2, q), q)[0], 2 / (3 * c))
print('continuous quality: the two expressions for the objective of the OTA agree with model.py')

# ---------------------------------------------------------------- other distributions, agency contract
from ext_tools import Beta
from ext_assumptions import foc_agency_dist
d = Beta(2, 2); H0, C0, RR = 1.3, 0.7, 0.2
for L in (0.0, 0.5, 1.0):
    e = foc_agency_dist('H', L, d); X = e['pI']; Y = (e['pT'] - e['pI']) / (H0 - 1)
    S = lambda t: 1 - d.F(t)
    res_R = e['pT'] - C0 * H0**2 / 2 - (1 - L) * (H0 - 1) * S(Y) / d.f(Y) - RR * e['pI']
    res_I = (1 - RR) * (S(X) - S(Y)) - ((1 - RR) * e['pI'] - C0 / 2) * (d.f(X) + d.f(Y) / (H0 - 1))
    assert abs(res_R) < 1e-8 and abs(res_I) < 1e-8, (res_R, res_I)
print('other distributions: the computed prices satisfy the two first-order conditions of the appendix')
print('all checks passed')
