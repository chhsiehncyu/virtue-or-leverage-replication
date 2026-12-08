# -*- coding: utf-8 -*-
"""Figure 1 of the revised manuscript (ELEC-D-26-01906, R1).

Which firm sets each price under the merchant contract and the agency contract.
Run:  python3 fig1_contracts.py        (writes ../figures/Fig1.png)
Needs matplotlib only.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 9, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03,
})
BASE, NOTE = 9, 8          # box text and arrow text, in points
EDGE, FILL, GREY = '#222222', '#f1f1f1', '#444444'


def box(ax, x0, y0, x1, y1, line1, line2):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=0.02',
                                fc=FILL, ec=EDGE, lw=0.9, transform=ax.transAxes, clip_on=False))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax.text(cx, cy + 0.045, line1, ha='center', va='center', fontsize=BASE, transform=ax.transAxes)
    ax.text(cx, cy - 0.055, line2, ha='center', va='center', fontsize=NOTE, transform=ax.transAxes)


def arrow(ax, xy0, xy1):
    ax.annotate('', xy=xy1, xytext=xy0, xycoords='axes fraction', textcoords='axes fraction',
                arrowprops=dict(arrowstyle='-|>', lw=0.9, color=GREY, shrinkA=0, shrinkB=0, mutation_scale=9))


def panel(ax, letter, title, left, bottom):
    ax.set_axis_off()
    ax.text(0.0, 1.05, letter, fontsize=BASE + 1, fontweight='bold', ha='left', va='bottom', transform=ax.transAxes)
    ax.text(0.07, 1.05, title, fontsize=BASE, ha='left', va='bottom', transform=ax.transAxes)
    box(ax, 0.00, 0.74, 0.44, 0.97, r'Incumbent $I$', 'quality 1')
    box(ax, 0.56, 0.74, 1.00, 0.97, r"OTA's own hotel $T$", r'quality $h$ or $l$')
    box(ax, 0.25, 0.36, 0.75, 0.59, r'OTA $R$', r'maximizes $\pi_R + \lambda\,\mathit{CS}$')
    box(ax, 0.25, 0.00, 0.75, 0.21, 'Travellers', r'$\theta$ uniform on $[0,\,1]$')
    arrow(ax, (0.31, 0.74), (0.39, 0.59))
    arrow(ax, (0.69, 0.74), (0.61, 0.59))
    arrow(ax, (0.50, 0.36), (0.50, 0.21))
    ax.text(0.265, 0.665, left, fontsize=NOTE, ha='right', va='center', linespacing=1.15, transform=ax.transAxes)
    ax.text(0.735, 0.665, 'owned by\nthe OTA', fontsize=NOTE, ha='left', va='center', linespacing=1.15, transform=ax.transAxes)
    ax.text(0.53, 0.285, bottom, fontsize=NOTE, ha='left', va='center', transform=ax.transAxes)


fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.75))
fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.03, wspace=0.26)
panel(axes[0], 'a', 'Merchant contract',
      'wholesale rate $w$\nset by the incumbent', r'the OTA sets $p_T$ and $p_I$')
panel(axes[1], 'b', 'Agency contract',
      'the incumbent sets $p_I$\nand pays $r\\,p_I$ per room', r'the OTA sets $p_T$')
out = Path(__file__).resolve().parent.parent / 'figures'
out.mkdir(exist_ok=True)
fig.savefig(out / 'Fig1.png')
print('saved', out / 'Fig1.png')
