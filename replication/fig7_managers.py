# -*- coding: utf-8 -*-
"""Fig. 7: the OTA's objective and consumer surplus at a low, an intermediate and a high intensity.

Baseline with a given commission. The highest value in each group is printed in bold.
Run:  python3 fig7_managers.py      (writes ../figures/Fig7.png)
"""
import numpy as np
from matplotlib.patches import Patch
from model import eqm
from figstyle import plt, BLACK, DARK, MID, LIGHT, letter, save

LAMS = (0.1, 0.5, 0.9)
CASES = (('HM', 'High-end tier, merchant contract', dict(fc=DARK, ec=DARK)),
         ('HA', 'High-end tier, agency contract', dict(fc='white', ec=DARK, hatch='/////')),
         ('LM', 'Economy tier, merchant contract', dict(fc=LIGHT, ec=MID)),
         ('LA', 'Economy tier, agency contract', dict(fc='white', ec=MID, hatch='.....')))
fig, axes = plt.subplots(2, 1, figsize=(5.8, 4.7))
fig.subplots_adjust(left=0.10, right=0.985, top=0.94, bottom=0.17, hspace=0.42)
for ax, key, lab, name in ((axes[0], 'Om', 'a', "OTA's objective"), (axes[1], 'CS', 'b', 'Consumer surplus')):
    top = 0
    for g, lm in enumerate(LAMS):
        vals = [float(eqm(c, lm)[key]) for c, _, _ in CASES]
        for j, ((c, text, style), v) in enumerate(zip(CASES, vals)):
            x = g * 5 + j
            ax.bar(x, v, width=0.82, lw=0.7, **style)
            ax.text(x, v + 0.004, '%.4f' % v, ha='center', va='bottom', fontsize=7,
                    fontweight='bold' if v == max(vals) else 'normal')
        top = max(top, max(vals))
        print(key, lm, ['%.4f' % v for v in vals])
    ax.set_xticks([1.5, 6.5, 11.5])
    ax.set_xticklabels(['Low intensity, $\\lambda = 0.1$', 'Intermediate intensity, $\\lambda = 0.5$', 'High intensity, $\\lambda = 0.9$'], fontsize=8)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.8, 14.8); ax.set_ylim(0, top * 1.17)
    letter(ax, lab, name)
handles = [Patch(lw=0.7, **style) for _, _, style in CASES]
fig.legend(handles, [t for _, t, _ in CASES], loc='lower center', ncol=2, bbox_to_anchor=(0.54, 0.0), columnspacing=2.0, handlelength=1.8)
save(fig, 'Fig7.png')
