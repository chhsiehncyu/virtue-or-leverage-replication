# -*- coding: utf-8 -*-
"""Runs every script of this folder in turn.

Run:  python3 run_all.py
The figures are written to ../figures and the tables to output/. Needs numpy and matplotlib.
check_commission.py and check_extensions.py are run separately because they need sympy.
The scripts whose names begin with ext_ compute the alternative assumptions of Section 7
and Table A8.
text_numbers.py prints the numbers quoted in Sections 4 to 6, and text_numbers_s8_s9.py those
quoted in Sections 8 and 9.
"""
import subprocess, sys
from pathlib import Path

here = Path(__file__).resolve().parent
SCRIPTS = ['fig1_contracts.py', 'tables_baseline.py', 'tables_sensitivity.py', 'table_observations.py',
           'text_numbers.py', 'check_equilibrium.py', 'check_cs_zero.py',
           'ext_channels.py', 'ext_assumptions.py', 'ext_hotel_weight.py', 'ext_quality.py', 'text_numbers_s8_s9.py',
           'fig2_prices.py', 'fig3_tier.py', 'fig4_contracts.py', 'fig5_outcomes.py', 'fig6_commission.py', 'fig7_managers.py']
for name in SCRIPTS:
    print('=====', name, flush=True)
    subprocess.run([sys.executable, str(here / name)], check=True, cwd=str(here))
