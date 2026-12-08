# -*- coding: utf-8 -*-
"""Fig. 3: the OTA's objective in the high-end tier minus its objective in the economy tier.

Run:  python3 fig3_tier.py      (writes ../figures/Fig3.png)
"""
import numpy as np
from model import eqm, chosen_commission, bisect, H0, L0, C0, R0
from figstyle import plt, BLACK, DARK, MID, XLAB, NOTE, letter, save

lam = np.linspace(0, 1, 401)
gap = lambda contract, x, **k: eqm('H' + contract, x, **k)['Om'] - eqm('L' + contract, x, **k)['Om']
fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.95), sharey=True)
fig.subplots_adjust(left=0.115, right=0.895, top=0.90, bottom=0.33, wspace=0.16)

ax = axes[0]
ax.axhline(0, color=DARK, lw=0.6)
ax.plot(lam, gap('M', lam), color=BLACK, ls='-', label='Merchant contract')
ax.plot(lam, gap('A', lam), color=BLACK, ls='--', label='Agency contract, given commission')
lam2 = np.linspace(0, 1, 101)
chosen = [float(eqm('HA', x, r=chosen_commission('H', x)[0])['Om'] - eqm('LA', x, r=chosen_commission('L', x)[0])['Om']) for x in lam2]
ax.plot(lam2, chosen, color=MID, ls='-.', label='Agency contract, chosen commission')
sw = bisect(lambda x: float(gap('A', x)), 0.0, 0.5)
ax.plot([sw], [0], marker='o', ms=3.5, mfc='white', mec=BLACK, mew=0.8, ls='none')
ax.text(sw + 0.03, 0.0012, '%.3f' % sw, fontsize=NOTE, ha='left', va='bottom')
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.0165, 0.0065)
ax.set_xlabel(XLAB); ax.set_ylabel(r'$\Omega_R$, high-end minus economy tier')
letter(ax, 'a', 'Baseline')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.27), ncol=1)
print('switch under the agency contract with a given commission: %.4f' % sw)
print('gap under the chosen commission at 0 and 1: %.4f %.4f' % (chosen[0], chosen[-1]))
print('gap under the merchant contract at 0 and 1: %.4f %.4f' % (float(gap('M', 0)), float(gap('M', 1))))

ax = axes[1]
ax.axhline(0, color=DARK, lw=0.6)
ends = []
for l, col in ((0.90, BLACK), (0.75, DARK), (0.55, MID)):
    g = gap('A', lam, l=l)
    ax.plot(lam, g, color=col, ls='--')
    ends.append((float(g[-1]), l, col))
    print('l = %.2f: gap at 0 = %.4f, at 1 = %.4f' % (l, g[0], g[-1]))
for y, l, col in ends:
    ax.text(1.04, y, '$l = %.2f$' % l, fontsize=NOTE, color=col, ha='left', va='center')
ax.set_xlim(-0.02, 1.02)
ax.set_xlabel(XLAB)
letter(ax, 'b', 'Agency contract, given commission')
save(fig, 'Fig3.png')
