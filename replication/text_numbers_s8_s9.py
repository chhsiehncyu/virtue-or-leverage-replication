# -*- coding: utf-8 -*-
"""Numbers quoted in Sections 8 and 9 that are not read from a table or from Sections 4 to 7.

Run:  python3 text_numbers_s8_s9.py
Each line names the statement in the text and prints the value. Baseline h = 1.3, l = 0.9,
c = 0.7 and, where the commission is given, r = 0.2. Needs numpy only.
"""
import numpy as np
from model import eqm, roots, bisect, chosen_commission, H0, L0, C0, R0
from ext_tools import market
from ext_hotel_weight import merchant as hw_merchant, agency as hw_agency
from ext_channels import same_rooms_agency

pct = lambda a, b: 100 * (float(b) / float(a) - 1)
val = lambda case, x, key, **k: float(eqm(case, x, **k)[key])
share = lambda case, x, **k: val(case, x, 'DT', **k) / (val(case, x, 'DT', **k) + val(case, x, 'DI', **k))

print('Share of the OTA\'s own hotel in total bookings')
for case in ('HM', 'HA', 'LM', 'LA'):
    print('  %s: %.4f at lambda = 0, %.4f at 0.5, %.4f at 1' % (case, share(case, 0.0), share(case, 0.5), share(case, 1.0)))
half = bisect(lambda x: share('HA', x) - 0.5, 0.0, 1.0)
print('  HA: the share exceeds one half for lambda above %.4f' % half)
print('  HA: both prices fall from 0 to 1: own price %.4f to %.4f, incumbent price %.4f to %.4f' % (val('HA', 0, 'pT'), val('HA', 1, 'pT'), val('HA', 0, 'pI'), val('HA', 1, 'pI')))

print('Merchant contract, high-end tier, relative to lambda = 0')
for x in (0.1, 0.5):
    print('  lambda = %.1f: OTA profit %+.2f percent, consumer surplus %+.2f percent, incumbent profit %+.2f percent'
          % (x, pct(val('HM', 0, 'piR'), val('HM', x, 'piR')), pct(val('HM', 0, 'CS'), val('HM', x, 'CS')), pct(val('HM', 0, 'piI'), val('HM', x, 'piI'))))

print('Agency contract with r = 0.2, high-end tier, relative to lambda = 0')
for x in (0.1, 0.5, 1.0):
    print('  lambda = %.1f: OTA profit %+.2f percent, consumer surplus %+.2f percent, incumbent profit %+.2f percent, total welfare %+.3f percent'
          % (x, pct(val('HA', 0, 'piR'), val('HA', x, 'piR')), pct(val('HA', 0, 'CS'), val('HA', x, 'CS')), pct(val('HA', 0, 'piI'), val('HA', x, 'piI')), pct(val('HA', 0, 'TW'), val('HA', x, 'TW'))))
G = np.linspace(0, 1, 2001)
tw = np.asarray(eqm('HA', G)['TW']); cs = np.asarray(eqm('HA', G)['CS']); i = int(np.argmax(tw))
print('  total welfare highest at %.3f; from there to lambda = 1 consumer surplus %+.2f percent and total welfare %+.3f percent' % (G[i], pct(cs[i], cs[-1]), pct(tw[i], tw[-1])))

print('Incumbent profit, high-end tier: merchant %.5f at 0 and %.5f at 1; agency with r = 0.2 %.5f at 0 and %.5f at 1' % (val('HM', 0, 'piI'), val('HM', 1, 'piI'), val('HA', 0, 'piI'), val('HA', 1, 'piI')))

print('Profit-maximizing OTA (lambda = 0): merchant contract, agency with r = 0.2, agency with the chosen commission')
for tier in 'HL':
    r0 = chosen_commission(tier, 0.0)[0]
    m, a, s = eqm(tier + 'M', 0.0), eqm(tier + 'A', 0.0), eqm(tier + 'A', 0.0, r=r0)
    f = lambda d, k: float(d[k])
    print('  %s tier, chosen commission %.4f' % (tier, r0))
    for name, d in (('merchant', m), ('agency, r = 0.2', a), ('agency, chosen', s)):
        print('    %-16s OTA profit %.5f, incumbent profit %.5f, consumer surplus %.5f, total welfare %.5f, prices %.4f and %.4f'
              % (name, f(d, 'piR'), f(d, 'piI'), f(d, 'CS'), f(d, 'TW'), f(d, 'pT'), f(d, 'pI')))
    print('    consumer surplus under agency with r = 0.2 relative to merchant: %.3f' % (f(a, 'CS') / f(m, 'CS')))

print('Commission chosen by the OTA, high-end tier')
r0, r5 = chosen_commission('H', 0.0)[0], chosen_commission('H', 0.5)[0]
print('  %.4f at 0 and %.4f at 0.5, a fall of %.1f percent' % (r0, r5, 100 * (1 - r5 / r0)))
L2 = np.linspace(0, 0.1, 401)
pr = np.array([val('HA', x, 'piR', r=chosen_commission('H', x)[0]) for x in L2])
j = int(np.argmax(pr))
print('  OTA profit with the chosen commission is highest at lambda = %.4f, %.4f percent above its level at 0' % (L2[j], 100 * (pr[j] / pr[0] - 1)))

print('Direct channel under rate parity, agency contract with r = 0.2: the model is the main model at the commission r(1 - alpha)')
for alpha in (0.0, 0.1, 0.3):
    k = dict(r=R0 * (1 - alpha))
    print('  alpha = %.1f: incumbent profit %.5f at 0 and %.5f at 1 (%+.1f percent)' % (alpha, val('HA', 0, 'piI', **k), val('HA', 1, 'piI', **k), pct(val('HA', 0, 'piI', **k), val('HA', 1, 'piI', **k))))

print('Weight held by the incumbent (mu), high-end tier, profit-maximizing OTA')
a0 = hw_agency(0.0)
for mu in (0.25, 0.5):
    a = hw_agency(mu)
    print('  agency with r = 0.2, mu = %.2f: incumbent profit %+.1f percent, consumer surplus %+.1f percent, incumbent price %.4f to %.4f' % (mu, pct(a0['piI'], a['piI']), pct(a0['CS'], a['CS']), a0['pI'], a['pI']))
m0, m1 = hw_merchant(0.0), hw_merchant(1.0)
print('  merchant, mu from 0 to 1: wholesale rate %.4f to %.4f, OTA profit %+.5f, consumer surplus %+.5f, incumbent profit %+.5f (%+.1f percent)'
      % (m0['w'], m1['w'], m1['piR'] - m0['piR'], m1['CS'] - m0['CS'], m1['piI'] - m0['piI'], pct(m0['piI'], m1['piI'])))

print('Incumbent sells only through a rival OTA to the same travellers and pays that OTA the commission r = 0.2')
PG = np.linspace(0.0, 1.6, 16001)


def gains(lam, e, h=H0, c=C0, r=R0):
    """Largest gain of each firm from another own price, travellers' choices recomputed."""
    DT, DI, CS = market(h, 1.0, PG, e['pI'] + 0 * PG)
    gR = float(((PG - c * h**2 / 2) * DT + lam * CS).max() - e['Om'])
    DT, DI, CS = market(h, 1.0, e['pT'] + 0 * PG, PG)
    gI = float((((1 - r) * PG - c / 2) * DI).max() - e['piI'])
    return gR, gI


for x in (0.0, 0.5, 0.8, 0.9, 1.0):
    e = same_rooms_agency('H', x, 1.0)
    print('  lambda = %.1f: prices %.4f and %.4f, bookings %.4f and %.4f, incumbent profit %.5f; gains from another own price %+.1e (OTA), %+.1e (incumbent)'
          % ((x, e['pT'], e['pI'], e['DT'], e['DI'], e['piI']) + gains(x, e)))
ok = [x for x in np.linspace(0, 1, 201) if gains(x, same_rooms_agency('H', x, 1.0))[0] < 1e-7]
top = max(ok)
e0, e1 = same_rooms_agency('H', 0.0, 1.0), same_rooms_agency('H', top, 1.0)
print('  the first-order solution is an equilibrium up to lambda = %.3f; incumbent profit %.5f at 0 and %.5f there (%+.1f percent); main model %.5f and %.5f (%+.1f percent)'
      % (top, e0['piI'], e1['piI'], pct(e0['piI'], e1['piI']), val('HA', 0, 'piI'), val('HA', top, 'piI'), pct(val('HA', 0, 'piI'), val('HA', top, 'piI'))))
