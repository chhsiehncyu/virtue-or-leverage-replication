# -*- coding: utf-8 -*-
"""Section 7: direct channel with rate parity, a rival OTA and capacity limits.

Each function returns the equilibrium of one alternative assumption in the high-end tier
(tier 'H') or the economy tier (tier 'L'). The main block prints the numbers quoted in the
paper and checks every equilibrium against other prices of each firm: the bookings and the
consumer surplus are recomputed from the travellers' choices (ext_tools.market) and each
firm's objective is evaluated on a grid of its own prices.
Run:  python3 ext_channels.py      Needs numpy only.
"""
import numpy as np
from ext_tools import market, refine, H0, L0, C0, R0
from model import eqm, alone, _foc

PG = np.linspace(0.0, 1.6, 6401)                 # grid of own prices used in the checks


def qualities(tier, h, l):
    """(quality of the OTA's hotel, True if it is the higher quality)."""
    return (h, True) if tier == 'H' else (l, False)


def outcome(tier, pT, pI, h=H0, l=L0):
    """Bookings of the OTA's hotel and of the incumbent and consumer surplus."""
    if tier == 'H':
        DT, DI, CS = market(h, 1.0, pT, pI)
    else:
        DI, DT, CS = market(1.0, l, pI, pT)
    return DT, DI, CS


def stage2_linear(tier, lam, alpha, h, l, c):
    """Merchant contract with a direct channel: the OTA's bookings (D_T, D_I) as linear
    functions of the wholesale rate w. Returns (A, B) with D = A + B*w."""
    x = 2 - lam
    if tier == 'H':
        M = np.array([[x * h, x - alpha], [x - alpha, x - 2 * alpha]])
        k0 = np.array([h - c * h**2 / 2, 1 - alpha]); k1 = np.array([0.0, -(1 - alpha)])
    else:
        # first-order conditions with p_T = l(1 - D_I - D_T), p_I = 1 - D_I - l*D_T
        M = np.array([[x * l, l * (x - alpha)], [l * (x - alpha), x - 2 * alpha]])
        k0 = np.array([l - c * l**2 / 2, 1 - alpha]); k1 = np.array([0.0, -(1 - alpha)])
    return np.linalg.solve(M, k0), np.linalg.solve(M, k1)


def direct_merchant(tier, lam, alpha, h=H0, l=L0, c=C0):
    """Merchant contract when a share alpha of the incumbent's bookings is made directly
    with the hotel at the price shown on the platform. The incumbent sets w, then the OTA
    sets both retail prices."""
    A, B = stage2_linear(tier, lam, alpha, h, l, c)
    q = h if tier == 'H' else l
    if tier == 'H':
        a0, a1 = 1 - A[0] - A[1], -B[0] - B[1]             # p_I = a0 + a1*w
    else:
        a0, a1 = 1 - A[1] - l * A[0], -B[1] - l * B[0]
    m = 1 - alpha + alpha * a1                               # incumbent's margin per booking = m*w + alpha*a0 - c/2
    w = -(m * A[1] + B[1] * (alpha * a0 - c / 2)) / (2 * B[1] * m)
    DT, DI = A + B * w
    pI = a0 + a1 * w
    pT = (h - h * DT - DI) if tier == 'H' else l * (1 - DI - DT)
    CS = ((DT + DI)**2 + (h - 1) * DT**2) / 2 if tier == 'H' else (l * (DT + DI)**2 + (1 - l) * DI**2) / 2
    piR = (pT - c * q**2 / 2) * DT + (1 - alpha) * (pI - w) * DI
    piI = ((1 - alpha) * (w - c / 2) + alpha * (pI - c / 2)) * DI
    return dict(w=w, pT=pT, pI=pI, DT=DT, DI=DI, piR=piR, piI=piI, CS=CS, TW=piR + piI + CS, Om=piR + lam * CS)


def captive_merchant(tier, lam, beta, h=H0, l=L0, c=C0):
    """Merchant contract when a share beta of travellers books only through a rival OTA
    that lists only the incumbent and maximises profit. The incumbent sets one wholesale
    rate for both OTAs. It can also set a rate so high that the integrated OTA sells none of
    its rooms; the entry 'both' says whether it sells through both OTAs."""
    x = 2 - lam
    if tier == 'H':
        s0, s1 = h * c * h / 2 / ((h - 1) * x), -h / ((h - 1) * x)          # incumbent's bookings per traveller of the integrated OTA
    else:
        s0, s1 = (2 * (1 - l) + c * l**2) / (2 * (1 - l) * x), -1 / ((1 - l) * x)
    a0 = (1 - beta) * s0 + beta / 2; a1 = (1 - beta) * s1 - beta / 2           # total bookings a0 + a1*w
    w = (c / 2 * (-a1) + a0) / (2 * (-a1))
    inside = (w - c / 2) * (a0 + a1 * w) if s0 + s1 * w > 0 else -1.0
    w_out = (2 + c) / 4; outside = beta * (1 - c / 2)**2 / 8                  # the incumbent sells only through the rival OTA
    both = inside >= outside
    e = eqm(tier + 'M', lam, h, l, c)
    return dict(w=w if both else w_out, both=bool(both), piI=max(inside, outside), piI_both=inside, piI_rival_only=outside,
                DI_int=(s0 + s1 * w) if both else 0.0, p_rival=(1 + (w if both else w_out)) / 2, w_main=float(e['w']))


def captive_agency(tier, lam, beta, h=H0, l=L0, c=C0, r=R0):
    """Agency contract with the rival OTA of captive_merchant(). The incumbent charges one
    price on both platforms and pays the commission r on each. Returns the solution of the
    first-order conditions with bookings per traveller of the integrated OTA."""
    b = c / (2 * (1 - r))
    if tier == 'H':
        # OTA: (2-lam) pT = c h^2/2 + (1-lam)(h-1) + (1-lam+r) pI
        # incumbent: Q = (1-beta)(pT - h pI)/(h-1) + beta(1 - pI),  Q + (pI - b) Q' = 0
        k = (1 - beta) / (h - 1)
        M = np.array([[2 - lam, -(1 - lam + r)], [k, -2 * (k * h + beta)]])
        v = np.array([c * h**2 / 2 + (1 - lam) * (h - 1), -beta - b * (k * h + beta)])
    else:
        # OTA: (2-lam) pT = c l^2/2 + l(1-lam+r) pI ;  Q = (1-beta)(1 - (pI - pT)/(1-l)) + beta(1 - pI)
        k = (1 - beta) / (1 - l)
        M = np.array([[2 - lam, -l * (1 - lam + r)], [k, -2 * (k + beta)]])
        v = np.array([c * l**2 / 2, -(1 - beta) - beta - b * (k + beta)])
    pT, pI = np.linalg.solve(M, v)
    DT, DI, CS = outcome(tier, pT, pI, h, l)
    Q = (1 - beta) * DI + beta * (1 - pI)
    q = h if tier == 'H' else l
    return dict(pT=pT, pI=pI, DT=DT, DI=DI, Q=Q, CS=CS, piI=((1 - r) * pI - c / 2) * Q,
                Om=(pT - c * q**2 / 2) * DT + r * pI * DI + lam * CS)


PF = np.linspace(0.0, 1.6, 16001)


def captive_agency_kind(tier, lam, beta, h=H0, l=L0, c=C0, r=R0, tol=2e-6):
    """Checks two candidates for the equilibrium of captive_agency() against every other
    own price of each firm. In the first the incumbent is booked on both platforms
    (first-order solution). In the second it charges the price that maximises its profit
    from the travellers of the rival OTA alone and has no bookings at the integrated OTA,
    which charges the price of model.alone(). Returns (first holds, second holds, profit
    of the incumbent in the first, profit in the second)."""
    q = h if tier == 'H' else l
    b = c / (2 * (1 - r)); pc = (1 + b) / 2

    def gains(pT, pI):
        DT, DI, CS = outcome(tier, np.array([pT]), np.array([pI]), h, l)
        om0 = float(((pT - c * q**2 / 2) * DT + r * pI * DI + lam * CS)[0])
        pi0 = float((((1 - r) * pI - c / 2) * ((1 - beta) * DI + beta * (1 - pI)))[0])
        DTg, DIg, CSg = outcome(tier, PF, pI + 0 * PF, h, l)
        gR = float(((PF - c * q**2 / 2) * DTg + r * pI * DIg + lam * CSg).max() - om0)
        DTg, DIg, CSg = outcome(tier, pT + 0 * PF, PF, h, l)
        gI = float((((1 - r) * PF - c / 2) * ((1 - beta) * DIg + beta * np.clip(1 - PF, 0, 1))).max() - pi0)
        return gR, gI, float(DI[0]), pi0
    e = captive_agency(tier, lam, beta, h, l, c, r)
    gR, gI, DI, piA = gains(e['pT'], e['pI'])
    first = gR < tol and gI < tol and DI > 0
    gR, gI, DI, piB = gains(float(alone(tier, lam, h, l, c)['pT']), pc)
    second = gR < tol and gI < tol and DI <= 1e-9
    return bool(first), bool(second), piA, piB


def same_rooms_merchant(tier, lam, h=H0, l=L0, c=C0):
    """Merchant contract when two OTAs sell the same rooms of the incumbent and compete in
    price, so that the retail price of these rooms equals the wholesale rate. The incumbent
    sets w first. The integrated OTA then sets the price of its own hotel. Its reply is
    found by a search over all own prices, so it may be a price at which the incumbent has
    no bookings."""
    q = h if tier == 'H' else l

    def value(pT, w):
        DT, DI, CS = outcome(tier, pT, w, h, l)
        return (pT - c * q**2 / 2) * DT + lam * CS

    def reply(w):
        w = np.atleast_1d(np.asarray(w, dtype=float))
        g = np.linspace(0.0, 1.6, 1601)
        v = value(g[None, :], w[:, None]); i = v.argmax(axis=1)
        lo = g[np.maximum(i - 1, 0)]; hi = g[np.minimum(i + 1, g.size - 1)]
        for _ in range(3):                                  # refinement around the best grid point
            f = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, 201)[None, :]
            v = value(f, w[:, None]); i = v.argmax(axis=1); k = np.arange(w.size)
            lo, hi = f[k, np.maximum(i - 1, 0)], f[k, np.minimum(i + 1, 200)]
        return f[k, i]

    def profit(w):
        DT, DI, CS = outcome(tier, reply(w), w, h, l)
        return (w - c / 2) * DI
    w, piI = refine(profit, c / 2, 1.0, n=4, m=401)
    pT = float(reply(w)[0]); DT, DI, CS = outcome(tier, pT, w, h, l)
    return dict(w=w, pT=pT, pI=w, DT=float(DT), DI=float(DI), CS=float(CS), piI=piI, piR=float((pT - c * q**2 / 2) * DT))


def same_rooms_agency(tier, lam, beta, h=H0, l=L0, c=C0, r=R0):
    """Agency contract when travellers can book the incumbent's rooms on either OTA and the
    integrated OTA handles the share 1 - beta of these bookings. The incumbent pays the
    commission r on every booking. First-order solution: the main model with the OTA's
    commission income multiplied by 1 - beta."""
    rr = r * (1 - beta)
    if tier == 'H':
        M = np.array([[2 - lam, -(1 - lam + rr)], [1 / (2 * h), -1.0]])
        v = np.array([c * h**2 / 2 + (1 - lam) * (h - 1), -c / (4 * (1 - r))])
    else:
        M = np.array([[2 - lam, -l * (1 - lam + rr)], [0.5, -1.0]])
        v = np.array([c * l**2 / 2, -(1 - l) / 2 - c / (4 * (1 - r))])
    pT, pI = np.linalg.solve(M, v)
    DT, DI, CS = outcome(tier, pT, pI, h, l)
    q = h if tier == 'H' else l
    return dict(pT=pT, pI=pI, DT=float(DT), DI=float(DI), CS=float(CS), piI=float(((1 - r) * pI - c / 2) * DI),
                Om=float((pT - c * q**2 / 2) * DT + rr * pI * DI + lam * CS))


def capacity_merchant_own(lam, K, h=H0, c=C0):
    """Merchant contract, high-end tier, when the OTA's own hotel has K rooms. For each
    wholesale rate the OTA books its own hotel up to K rooms. The incumbent's profit is
    maximised over all wholesale rates; the entry 'full' says whether all K rooms are booked."""
    x = 2 - lam

    def parts(w):
        w = np.asarray(w, dtype=float)
        DT = (h - 1 - c * h**2 / 2 + w) / ((h - 1) * x)                     # bookings of the own hotel without the limit
        full = DT >= K
        DI = np.where(full, (1 - w) / x - K, h * (c * h / 2 - w) / ((h - 1) * x))
        return np.where(full, K, DT), np.maximum(DI, 0.0), full
    w, piI = refine(lambda w: (w - c / 2) * parts(w)[1], c / 2, 1.0, n=5, m=2001)
    DT, DI, full = (float(v) for v in parts(w))
    pI = 1 - DT - DI; pT = pI + (h - 1) * (1 - DT)
    return dict(w=w, pT=pT, pI=pI, DT=DT, DI=DI, full=bool(full), piI=piI, piR=(pT - c * h**2 / 2) * DT + (pI - w) * DI,
                w_formula=(2 + c - 2 * K * x) / 4)


def capacity_merchant_inc(lam, K, h=H0, c=C0):
    """Merchant contract, high-end tier, when the incumbent has K rooms. The OTA books at
    most K of them. The incumbent's profit is maximised over all wholesale rates."""
    x = 2 - lam

    def parts(w):
        w = np.asarray(w, dtype=float)
        DI = h * (c * h / 2 - w) / ((h - 1) * x)
        full = DI >= K
        DT = np.where(full, (h - c * h**2 / 2 - x * K) / (h * x), (h - 1 - c * h**2 / 2 + w) / ((h - 1) * x))
        return DT, np.clip(DI, 0.0, K), full
    w, piI = refine(lambda w: (w - c / 2) * parts(w)[1], c / 2, c * h / 2, n=5, m=2001)
    DT, DI, full = (float(v) for v in parts(w))
    pI = 1 - DT - DI; pT = pI + (h - 1) * (1 - DT)
    # the incumbent's best rate is the highest one at which all K rooms are booked, so the
    # computed bookings equal K up to the step of the search
    return dict(w=w, pT=pT, pI=pI, DT=DT, DI=DI, full=bool(DI >= K - 1e-5), piI=piI, piR=(pT - c * h**2 / 2) * DT + (pI - w) * DI,
                w_formula=(c * h**2 - 2 * K * (h - 1) * x) / (2 * h))


def capacity_agency_own(K, h=H0, c=C0, r=R0):
    """Agency contract, high-end tier, when the OTA's own hotel has K rooms and all are
    booked. The prices do not depend on the intensity."""
    b = c / (2 * (1 - r))
    pI = ((h - 1) * (1 - K) + h * b) / (2 * h - 1); pT = pI + (h - 1) * (1 - K)
    DI = (pT - h * pI) / (h - 1)
    return dict(pT=pT, pI=pI, DT=K, DI=DI, piI=((1 - r) * pI - c / 2) * DI)


# ------------------------------------------------------------------ checks against other prices
def gain_ota_one_price(tier, obj, pT, pI):
    """Largest gain of the OTA from another price of its own hotel. obj(pT, DT, DI, CS)."""
    def val(x):
        DT, DI, CS = outcome(tier, x, pI + 0 * x)
        return obj(x, DT, DI, CS)
    v = val(PG); i = int(np.argmax(v))
    return float(v[i] - val(np.array([pT]))[0]), float(PG[i])


def gain_two_prices(tier, obj, pT, pI, n=641):
    """Largest gain of the OTA from another pair of retail prices. obj(pT, pI, DT, DI, CS)."""
    g = np.linspace(0.0, 1.6, n); X, Y = np.meshgrid(g, g, indexing='ij')
    DT, DI, CS = outcome(tier, X, Y)
    v = obj(X, Y, DT, DI, CS)
    DT0, DI0, CS0 = outcome(tier, np.array([pT]), np.array([pI]))
    i = np.unravel_index(int(np.argmax(v)), v.shape)
    return float(v[i] - obj(np.array([pT]), np.array([pI]), DT0, DI0, CS0)[0]), float(X[i]), float(Y[i])


def direct_wholesale_formula(lam, alpha, h=H0, c=C0):
    """Wholesale rate of the high-end tier with a direct channel (closed form of the appendix)."""
    x = 2 - lam
    return (c * ((h + 1) * (x - alpha)**2 + h * alpha**2) - 4 * alpha * (1 - lam) * (x - alpha)) / (4 * (1 - alpha) * x * (x - alpha))


def same_rooms_formula(lam, h=H0, c=C0):
    """Wholesale rate and incumbent's profit of the high-end tier when a rival OTA sells the
    same rooms under the merchant contract (closed forms of the appendix)."""
    D = h * (2 - lam) - (1 - lam)
    w = ((c * h**2 / 2 + (1 - lam) * (h - 1)) / D + c / 2) / 2
    piI = (h - 1) * (c * (h - 1 + lam) / 2 + 1 - lam)**2 / (4 * (2 - lam) * D)
    return w, piI


if __name__ == '__main__':
    L3 = (0.0, 0.5, 1.0)
    cst = {'H': C0 * H0**2 / 2, 'L': C0 * L0**2 / 2}

    print('1. Direct channel with rate parity (share alpha of the incumbent\'s bookings)')
    for tier in 'HL':
        for alpha in (0.1, 0.2):
            row = [direct_merchant(tier, x, alpha) for x in L3]
            print('  merchant, %s tier, alpha = %.1f: w %s | incumbent profit %s | OTA profit %s | CS %s'
                  % (tier, alpha, ', '.join('%.4f' % e['w'] for e in row), ', '.join('%.4f' % e['piI'] for e in row),
                     ', '.join('%.4f' % e['piR'] for e in row), ', '.join('%.4f' % e['CS'] for e in row)))
            g = np.linspace(0, 1, 2001); pr = np.array([direct_merchant(tier, x, alpha)['piR'] for x in g])
            ws = np.array([direct_merchant(tier, x, alpha)['w'] for x in g]); pi = np.array([direct_merchant(tier, x, alpha)['piI'] for x in g])
            print('     OTA profit is zero at lambda = %.3f; w rises throughout: %s; incumbent profit rises throughout: %s'
                  % (g[int(np.argmax(pr < 0))], bool(np.all(np.diff(ws) > 0)), bool(np.all(np.diff(pi) > 0))))
            if tier == 'H':
                dev = float(np.max(np.abs(ws - direct_wholesale_formula(g, alpha))))
                assert dev < 1e-9, dev
                print('     closed form of the wholesale rate agrees with the computed rate (largest difference %.1e)' % dev)
            for x in L3:                                        # checks
                e = direct_merchant(tier, x, alpha)
                gR = gain_two_prices(tier, lambda a, b, DT, DI, CS: (a - cst[tier]) * DT + (1 - alpha) * (b - e['w']) * DI + x * CS, e['pT'], e['pI'])
                wg = np.linspace(0.0, 0.9, 9001)
                def piI_w(w):
                    A, B = stage2_linear(tier, x, alpha, H0, L0, C0)
                    D = A[:, None] + B[:, None] * w[None, :]
                    pI = (1 - D[0] - D[1]) if tier == 'H' else (1 - D[1] - L0 * D[0])
                    return np.where((D[0] > 0) & (D[1] > 0), ((1 - alpha) * (w - C0 / 2) + alpha * (pI - C0 / 2)) * D[1], 0.0)
                print('     check lambda = %.1f: gain of the OTA from other retail prices %+.1e; gain of the incumbent from another wholesale rate %+.1e'
                      % (x, gR[0], float(piI_w(wg).max() - e['piI'])))
        for alpha in (0.1,):
            ra = R0 * (1 - alpha)
            row = [_foc(tier + 'A', x, H0, L0, C0, ra) for x in L3]
            print('  agency, %s tier, alpha = %.1f (commission %.2f in the main model): incumbent profit %s (margin on the remaining price (1 - r(1-alpha)) p_I - c/2)'
                  % (tier, alpha, ra, ', '.join('%.4f' % float(e['piI']) for e in row)))

    print('\n2. Rival OTA with its own travellers (share beta), one wholesale rate or one price for both OTAs')
    G = np.linspace(0, 1, 101)
    for tier in 'HL':
        for beta in (0.05, 0.1, 0.2, 0.3):
            row = [captive_merchant(tier, x, beta) for x in L3]
            both = np.array([captive_merchant(tier, x, beta)['both'] for x in G])
            print('  merchant, %s tier, beta = %.2f: w %s (main model %.4f) | incumbent profit %s | sells through both OTAs at lambda = 0, 0.5, 1: %s; at %d of %d intensities | profit through the rival OTA alone %.5f'
                  % (tier, beta, ', '.join('%.4f' % e['w'] for e in row), row[0]['w_main'], ', '.join('%.5f' % e['piI'] for e in row),
                     ', '.join(str(e['both']) for e in row), int(both.sum()), both.size, row[0]['piI_rival_only']))
            kinds = [captive_agency_kind(tier, x, beta) for x in G]
            A = np.array([k[0] for k in kinds]); B = np.array([k[1] for k in kinds])
            rng = lambda m: 'none' if not m.any() else '%.2f to %.2f%s' % (G[np.flatnonzero(m)[0]], G[np.flatnonzero(m)[-1]], '' if np.all(np.diff(np.flatnonzero(m)) == 1) else ' (not one interval)')
            print('  agency,   %s tier, beta = %.2f: booked on both platforms is an equilibrium for lambda %s, profit %.5f at 0, %.5f at 0.5, %.5f at 1 | rival OTA only is an equilibrium for lambda %s, profit %.5f | neither at %d of %d intensities'
                  % (tier, beta, rng(A), kinds[0][2], kinds[50][2], kinds[100][2], rng(B), beta * (1 - R0) * (1 - C0 / (2 * (1 - R0)))**2 / 4, int(np.sum(~A & ~B)), G.size))
            if A.all():
                print('            change of the profit between 0 and 1 when booked on both platforms: %+.1f percent (main model %+.1f percent)'
                      % (100 * (kinds[100][2] / kinds[0][2] - 1), 100 * (float(eqm(tier + 'A', 1.0)['piI']) / float(eqm(tier + 'A', 0.0)['piI']) - 1)))
    b = C0 / (2 * (1 - R0))
    print('  separate terms for the two OTAs, high-end tier, beta = 0.3: merchant %.4f to %.4f; agency %.4f to %.4f'
          % (0.7 * float(eqm('HM', 0.0)['piI']) + 0.3 * (1 - C0 / 2)**2 / 8, 0.7 * float(eqm('HM', 1.0)['piI']) + 0.3 * (1 - C0 / 2)**2 / 8,
             0.7 * float(eqm('HA', 0.0)['piI']) + 0.3 * (1 - R0) * (1 - b)**2 / 4, 0.7 * float(eqm('HA', 1.0)['piI']) + 0.3 * (1 - R0) * (1 - b)**2 / 4))

    print('\n3. Two OTAs that sell the same rooms of the incumbent')
    for tier in 'HL':
        row = [same_rooms_merchant(tier, x) for x in L3]
        print('  merchant, %s tier: w %s | incumbent profit %s | OTA profit %s | CS %s | incumbent bookings %s'
              % (tier, ', '.join('%.4f' % e['w'] for e in row), ', '.join('%.4f' % e['piI'] for e in row), ', '.join('%.4f' % e['piR'] for e in row),
                 ', '.join('%.4f' % e['CS'] for e in row), ', '.join('%.4f' % e['DI'] for e in row)))
        for x, e in zip(L3, row):
            gR = gain_ota_one_price(tier, lambda p, DT, DI, CS: (p - cst[tier]) * DT + x * CS, e['pT'], e['w'])
            print('     check lambda = %.1f: gain of the OTA from another own price %+.1e' % (x, gR[0]))
        if tier == 'H':
            gg = np.linspace(0, 1, 21); num = [same_rooms_merchant('H', x) for x in gg]; cf = [same_rooms_formula(x) for x in gg]
            d1 = max(abs(a['w'] - b[0]) for a, b in zip(num, cf)); d2 = max(abs(a['piI'] - b[1]) for a, b in zip(num, cf))
            assert d1 < 2e-4 and d2 < 2e-5, (d1, d2)
            print('     closed forms of the wholesale rate and of the incumbent profit agree with the computed values (largest differences %.1e and %.1e)' % (d1, d2))
        for beta in (0.3, 0.5):
            row = [same_rooms_agency(tier, x, beta) for x in L3]
            print('  agency, %s tier, beta = %.1f: incumbent profit %s (%+.1f percent between 0 and 1) | p_T %s | p_I %s'
                  % (tier, beta, ', '.join('%.5f' % e['piI'] for e in row), 100 * (row[2]['piI'] / row[0]['piI'] - 1),
                     ', '.join('%.4f' % e['pT'] for e in row), ', '.join('%.4f' % e['pI'] for e in row)))
            for x, e in zip(L3, row):
                rr = R0 * (1 - beta)
                gR = gain_ota_one_price(tier, lambda p, DT, DI, CS: (p - cst[tier]) * DT + rr * e['pI'] * DI + x * CS, e['pT'], e['pI'])
                def piI_p(p):
                    DT, DI, CS = outcome(tier, e['pT'] + 0 * p, p)
                    return ((1 - R0) * p - C0 / 2) * DI
                print('     check lambda = %.1f: gain of the OTA %+.1e (best price %.4f); gain of the incumbent %+.1e'
                      % (x, gR[0], gR[1], float(piI_p(PG).max() - e['piI'])))

    print('\n4. Capacity limits (high-end tier)')
    from model import eqm as _eqm
    for lam in L3:
        e = _eqm('HM', lam); a = _eqm('HA', lam)
        print('  without limits, lambda = %.1f: merchant bookings %.4f (own) and %.4f (incumbent); agency %.4f and %.4f' % (lam, float(e['DT']), float(e['DI']), float(a['DT']), float(a['DI'])))
    G = np.linspace(0, 1, 201)
    for K in (0.15, 0.20, 0.30):
        row = [capacity_merchant_own(x, K) for x in L3]; allr = [capacity_merchant_own(x, K) for x in G]
        print('  merchant, own hotel with K = %.2f rooms: w %s (formula %s) | all K rooms booked %s; at every intensity: %s | incumbent bookings %s | incumbent profit %s | w rises throughout: %s'
              % (K, ', '.join('%.4f' % e['w'] for e in row), ', '.join('%.4f' % e['w_formula'] for e in row), ', '.join(str(e['full']) for e in row), all(e['full'] for e in allr),
                 ', '.join('%.4f' % e['DI'] for e in row), ', '.join('%.4f' % e['piI'] for e in row), bool(np.all(np.diff([e['w'] for e in allr]) > -1e-9))))
    K = 0.20
    for x in L3:
        e = capacity_merchant_own(x, K)
        g = np.linspace(0.0, 1.6, 641); X, Y = np.meshgrid(g, g, indexing='ij'); DT, DI, CS = outcome('H', X, Y)
        v = np.where(DT <= K + 1e-9, (X - cst['H']) * DT + (Y - e['w']) * DI + x * CS, -np.inf)
        v0 = (e['pT'] - cst['H']) * e['DT'] + (e['pI'] - e['w']) * e['DI'] + x * ((e['DT'] + e['DI'])**2 + (H0 - 1) * e['DT']**2) / 2
        print('     check K = %.2f, lambda = %.1f: gain of the OTA from other retail prices with at most K bookings of its own hotel %+.1e' % (K, x, float(v.max() - v0)))
    for K in (0.05, 0.10):
        row = [capacity_merchant_inc(x, K) for x in L3]
        print('  merchant, incumbent with K = %.2f rooms: w %s (formula %s) | all K rooms booked %s | incumbent profit %s | bookings of the OTA\'s own hotel %s'
              % (K, ', '.join('%.4f' % e['w'] for e in row), ', '.join('%.4f' % e['w_formula'] for e in row), ', '.join(str(e['full']) for e in row),
                 ', '.join('%.4f' % e['piI'] for e in row), ', '.join('%.4f' % e['DT'] for e in row)))
    K = 0.10
    for x in L3:
        e = capacity_merchant_inc(x, K)
        g = np.linspace(0.0, 1.6, 641); X, Y = np.meshgrid(g, g, indexing='ij'); DT, DI, CS = outcome('H', X, Y)
        v = np.where(DI <= K + 1e-9, (X - cst['H']) * DT + (Y - e['w']) * DI + x * CS, -np.inf)
        v0 = (e['pT'] - cst['H']) * e['DT'] + (e['pI'] - e['w']) * e['DI'] + x * ((e['DT'] + e['DI'])**2 + (H0 - 1) * e['DT']**2) / 2
        print('     check K = %.2f, lambda = %.1f: gain of the OTA from other retail prices with at most K bookings of the incumbent %+.1e' % (K, x, float(v.max() - v0)))
    K = 0.20
    b = C0 / (2 * (1 - R0))
    print('  agency, own hotel with K = %.2f rooms, incumbent first: p_I = (1 - K + c/[2(1-r)])/2 = %.4f, p_T = %.4f, incumbent profit %.4f at every intensity at which all K rooms are booked'
          % (K, (1 - K + b) / 2, (1 - K + b) / 2 + (H0 - 1) * (1 - K), (1 - R0) * (1 - K - b)**2 / 4))
    for lam in L3:
        pI = (1 - K + b) / 2
        want = (C0 * H0**2 / 2 + (1 - lam) * (H0 - 1) + (1 - lam + R0) * pI) / (2 - lam)
        DTw, DIw, CSw = outcome('H', np.array([want]), np.array([pI]))
        print('     lambda = %.1f: without the limit the OTA would book %.4f rooms of its own hotel at this price of the incumbent (all K rooms booked: %s)' % (lam, float(DTw[0]), bool(DTw[0] > K)))
    pI = (1 - K + b) / 2
    want = (C0 * H0**2 / 2 + (1 - G) * (H0 - 1) + (1 - G + R0) * pI) / (2 - G)
    print('     the OTA would book more than K rooms at every intensity: %s' % bool(np.all(outcome('H', want, pI + 0 * G)[0] > K)))
