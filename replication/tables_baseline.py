# -*- coding: utf-8 -*-
"""Tables A1 and A5: equilibrium outcomes at the baseline, with a given commission (A1)
and with the commission chosen by the OTA (A5).

Run:  python3 tables_baseline.py     (writes output/table_A1.md and output/table_A5.md)
Also prints the margins at lambda = 0 and the values shown in Fig. 7.
"""
from pathlib import Path
import numpy as np
from model import eqm, alone, chosen_commission, H0, L0, C0, R0

out = Path(__file__).resolve().parent / 'output'
out.mkdir(exist_ok=True)
LAMS = (0, 0.1, 0.5, 0.9, 1)
NAME = {'HM': 'High-end, merchant', 'HA': 'High-end, agency', 'LM': 'Economy, merchant', 'LA': 'Economy, agency'}
DASH = '\u2013'                              # shown where the incumbent has no bookings and its price plays no role
f3 = lambda x: DASH if np.isnan(x) else '%.3f' % (x + 1e-9)          # exact ties round up
f4 = lambda x: DASH if np.isnan(x) else '%.4f' % (x + 1e-9)

rows = ['| Tier and contract | $\\lambda$ | $p_T$ | $p_I$ | $D_T$ | $D_I$ | $\\pi_R$ | $\\pi_I$ | $\\mathit{CS}$ | $\\mathit{TW}$ |',
        '|:---|:--|:--|:--|:--|:--|:--|:--|:--|:--|']
for case in ('HM', 'HA', 'LM', 'LA'):
    for i, lm in enumerate(LAMS):
        e = eqm(case, lm)
        rows.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            NAME[case] if i == 0 else '', ('%g' % lm), f3(e['pT']), f3(e['pI']), f3(e['DT']), f3(e['DI']),
            f4(abs(e['piR'])), f4(e['piI']), f4(e['CS']), f4(e['TW'])))
(out / 'table_A1.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')
print('\n'.join(rows))

rows = ['| Tier | $\\lambda$ | $r^{\\text{*}}$ | $p_T$ | $p_I$ | $D_T$ | $D_I$ | $\\pi_R$ | $\\pi_I$ | $\\mathit{CS}$ | $\\mathit{TW}$ |',
        '|:---|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|']
for tier, name in (('H', 'High-end'), ('L', 'Economy')):
    for i, lm in enumerate(LAMS):
        rs, inner = chosen_commission(tier, lm)
        e = eqm(tier + 'A', lm, r=rs)
        rows.append('| %s | %g | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            name if i == 0 else '', lm, f3(rs), f3(e['pT']), f3(e['pI']), f3(e['DT']), f3(e['DI']),
            f4(e['piR']), f4(e['piI']), f4(e['CS']), f4(e['TW'])))
        assert inner and float(e['Om']) > float(alone(tier, lm)['Om'])
(out / 'table_A5.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')
print('\n'.join(rows))

print('\nwholesale rates: high-end %.4f, economy %.4f' % (eqm('HM', 0)['w'], eqm('LM', 0)['w']))
m = {}
for case, q in (('HM', H0), ('HA', H0), ('LM', L0), ('LA', L0)):
    e = eqm(case, 0)
    m[case + ' own hotel'] = float((e['pT'] - C0 * q**2 / 2) / e['pT'])
    if case.endswith('M'):
        m[case + ' incumbent rooms'] = float((e['pI'] - e['w']) / e['pI'])
print('OTA margins as a share of price at lambda = 0:', {k: round(100 * v, 1) for k, v in m.items()})
print('values for Fig. 7 (objective, consumer surplus):')
for lm in (0.1, 0.5, 0.9):
    print('  lambda=%.1f' % lm, {c: (round(float(eqm(c, lm)['Om']), 4), round(float(eqm(c, lm)['CS']), 4)) for c in ('HM', 'HA', 'LM', 'LA')})
