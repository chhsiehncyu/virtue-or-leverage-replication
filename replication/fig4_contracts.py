# -*- coding: utf-8 -*-
"""Fig. 4: comparison of the merchant contract and the agency contract with a given commission.

Panel a: consumer surplus under the merchant contract minus consumer surplus under the agency
contract at the baseline, and the intensities at which the OTA prefers the agency contract.
Panel b: how the boundaries of the comparison in the high-end tier move with the commission.
Run:  python3 fig4_contracts.py      (writes ../figures/Fig4.png)
"""
import numpy as np
from matplotlib.lines import Line2D
from model import eqm, roots, H0, L0, C0, R0
from figstyle import plt, BLACK, DARK, MID, XLAB, NOTE, letter, plot_parts, save

lam = np.linspace(0, 1, 2001)


def boundaries(tier, **k):
    """(lowest, highest) intensity at which the OTA prefers the agency contract, and the
    intensity above which consumer surplus is higher under the merchant contract."""
    dOm = lambda x: float(eqm(tier + 'A', x, **k)['Om'] - eqm(tier + 'M', x, **k)['Om'])
    dCS = lambda x: float(eqm(tier + 'M', x, **k)['CS'] - eqm(tier + 'A', x, **k)['CS'])
    ro, rc = roots(dOm), roots(dCS)
    return ro[0], (ro[1] if len(ro) > 1 else 1.0), rc[0]


fig, axes = plt.subplots(1, 2, figsize=(5.6, 3.25))
fig.subplots_adjust(left=0.115, right=0.985, top=0.915, bottom=0.40, wspace=0.33)

ax = axes[0]
ax.axhline(0, color=DARK, lw=0.6)
for tier, col, ybar in (('H', BLACK, -0.112), ('L', MID, -0.124)):
    A = eqm(tier + 'A', lam)
    plot_parts(ax, lam, eqm(tier + 'M', lam)['CS'] - A['CS'], A['both'], color=col, ls='-')
    lo, hi, cs = boundaries(tier)
    ax.plot([lo, hi], [ybar, ybar], color=col, lw=3.2, solid_capstyle='butt')
    print('%s tier: OTA prefers agency from %.3f to %.3f; consumer surplus higher under merchant above %.3f' % (tier, lo, hi, cs))
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.135, 0.065)
ax.set_xlabel(XLAB); ax.set_ylabel('Consumer surplus,\nmerchant minus agency')
letter(ax, 'a', 'Baseline')
handles = [Line2D([], [], color=BLACK, ls='-'), Line2D([], [], color=MID, ls='-'),
           Line2D([], [], color=DARK, lw=3.2, solid_capstyle='butt')]
ax.legend(handles, ['High-end tier', 'Economy tier', 'Intensities at which the OTA\nprefers the agency contract'],
          loc='upper center', bbox_to_anchor=(0.46, -0.27), ncol=1)

ax = axes[1]
rs = np.linspace(0.10, 0.30, 41)
B = np.array([boundaries('H', r=r) for r in rs])
ax.plot(rs, B[:, 0], color=BLACK, ls='-', label='Lowest intensity at which the OTA\nprefers the agency contract')
ax.plot(rs, B[:, 2], color=MID, ls='--', label='Intensity above which consumer surplus\nis higher under the merchant contract')
ax.plot(rs, B[:, 1], color=BLACK, ls='-.', label='Highest intensity at which the OTA\nprefers the agency contract')
ax.set_xlim(0.095, 0.305); ax.set_ylim(0.38, 1.03)
ax.set_xticks([0.10, 0.15, 0.20, 0.25, 0.30])
ax.set_xlabel('Commission $r$'); ax.set_ylabel(XLAB)
letter(ax, 'b', 'High-end tier')
ax.legend(loc='upper center', bbox_to_anchor=(0.42, -0.27), ncol=1, handlelength=2.3)
save(fig, 'Fig4.png')
