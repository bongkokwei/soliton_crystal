"""
soliton_crystal
===============
Python port of Quick_run_soliton_crystal_dual_modes.m

Simulates soliton crystal generation in a dual-mode micro-ring resonator
using a split-step Fourier method on the normalised Lugiato-Lefever equation.
"""

from .params import SimParams
from .simulation import run_simulation
from .plotting import plot_all

__all__ = ["SimParams", "run_simulation", "plot_all"]
