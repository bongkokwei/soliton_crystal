"""
params.py
---------
All physical and numerical parameters for the soliton crystal simulation.
Mirrors the parameter block at the top of Quick_run_soliton_crystal_dual_modes.m.
"""

import numpy as np
from dataclasses import dataclass, field


@dataclass
class SimParams:
    """Container for all simulation parameters.

    Default values reproduce the MATLAB script exactly.
    Override any field at construction time, e.g.::

        p = SimParams(time=5e6, pump_power=0.15)
    """

    # ------------------------------------------------------------------ #
    # Physical constants
    # ------------------------------------------------------------------ #
    c: float = 299_792_458.0  # speed of light (m/s)
    hbar: float = 1.0545718e-34  # reduced Planck constant (J·s)

    # ------------------------------------------------------------------ #
    # Laser / resonator fundamentals
    # ------------------------------------------------------------------ #
    pump_frequency: float = 193.3e12  # pump laser frequency (Hz)
    coupling_efficiency: float = 0.5  # power coupling efficiency η

    loss_rate_A: float = 2 * np.pi * 100e6  # mode-A total loss rate κ_A (rad/s)
    loss_rate_B: float = 2 * np.pi * 150e6  # mode-B total loss rate κ_B (rad/s)

    # ------------------------------------------------------------------ #
    # Dispersion
    # ------------------------------------------------------------------ #
    gvd_coeff: float = 34e3 * 2 * np.pi  # second-order dispersion D₂ (rad/s)
    tod_coeff: float = -0.0 * 2 * np.pi  # third-order dispersion D₃ (rad/s)
    amx_mode_number: float = -142.0  # mode number μ of the avoided mode crossing

    # Difference in FSR between mode families B and A  (D₁_B − D₁_A, rad/s)
    fsr_difference_BA: float = -90e6 * 2 * np.pi

    # ------------------------------------------------------------------ #
    # Nonlinear / material
    # ------------------------------------------------------------------ #
    pump_power: float = 0.11  # input pump power P_in (W)
    effective_mode_volume: float = 7.5303e-15  # effective mode volume V_eff (m³)
    nonlinear_index: float = 1.15e-19  # Kerr nonlinear refractive index n₂ (m²/W)
    linear_index: float = 1.627  # linear refractive index n₀

    # ------------------------------------------------------------------ #
    # Numerical grid
    # ------------------------------------------------------------------ #
    num_modes: int = 1024  # number of cavity modes / grid points
    free_spectral_range: float = 25e9  # FSR = D₁/2π (Hz)

    # ------------------------------------------------------------------ #
    # Simulation duration (photon lifetimes τ_ph)
    # ------------------------------------------------------------------ #
    time: float = 1e6  # total simulation time (in units of time_step)

    # ------------------------------------------------------------------ #
    # AMX coupling strength
    # ------------------------------------------------------------------ #
    amx_coupling_strength: float = 2 * np.pi * (360 / 2) * 1e6  # ξ (rad/s)

    # ------------------------------------------------------------------ #
    # Detuning sweep
    # ------------------------------------------------------------------ #
    alpha_start: float = -4.0  # initial normalised detuning Δ
    alpha_step: float = 0.05  # detuning increment per 2000 steps
    alpha_max: float = 19.0  # upper bound for detuning snapshots

    # ------------------------------------------------------------------ #
    # Raman / self-steepening (set to 0 to match MATLAB)
    # ------------------------------------------------------------------ #
    raman_time_constant: float = 1.7e-15  # Raman response time τ_R (s)

    # ------------------------------------------------------------------ #
    # Derived quantities (computed in __post_init__, do not override)
    # ------------------------------------------------------------------ #
    normalised_gvd: float = field(init=False)
    normalised_tod: float = field(init=False)
    kerr_coupling_coeff: float = field(init=False)
    amx_coupling: float = field(init=False)
    quantum_noise_amplitude: float = field(init=False)
    pump_amplitude: float = field(init=False)
    resonance_offset_BA: float = field(init=False)
    normalised_resonance_offset: float = field(init=False)
    normalised_fsr_difference: float = field(init=False)
    time_step: float = field(init=False)
    num_steps: int = field(init=False)
    azimuthal_grid: np.ndarray = field(init=False, repr=False)
    azimuthal_step: float = field(init=False)
    mode_numbers: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Integration time step (photon lifetimes)
        self.time_step = (self.loss_rate_A / 2) * (1.0 / self.free_spectral_range)

        # Total number of integration steps
        self.num_steps = int(round(self.time / self.time_step))

        # Azimuthal grid θ ∈ [−π, π)
        self.azimuthal_grid = np.linspace(-np.pi, np.pi, self.num_modes, endpoint=False)
        self.azimuthal_step = (2 * np.pi) / self.num_modes

        # Mode-number grid μ (integer mode indices, fftshift ordered)
        k = np.arange(-self.num_modes // 2, self.num_modes // 2)
        self.mode_numbers = 2 * np.pi * k / (self.num_modes * self.azimuthal_step)

        # Normalised dispersion coefficients
        self.normalised_gvd = -2.0 * (self.gvd_coeff / self.loss_rate_A)
        self.normalised_tod = 2.0 * (self.tod_coeff / self.loss_rate_A)

        # Single-photon Kerr shift g
        self.kerr_coupling_coeff = (
            self.hbar
            * (2 * np.pi * self.pump_frequency) ** 2
            * self.c
            * self.nonlinear_index
        ) / (self.effective_mode_volume * self.linear_index**2)

        # AMX coupling (equal to amx_coupling_strength per MATLAB)
        self.amx_coupling = self.amx_coupling_strength

        # Quantum noise amplitude (vacuum fluctuations)
        self.quantum_noise_amplitude = np.sqrt(
            2 * self.kerr_coupling_coeff / self.loss_rate_A
        ) * np.sqrt(0.5 / self.time_step)

        # Normalised pump amplitude S
        self.pump_amplitude = np.sqrt(
            (8 * self.kerr_coupling_coeff * self.coupling_efficiency * self.pump_power)
            / (self.hbar * 2 * np.pi * self.pump_frequency * self.loss_rate_A**2)
        )

        # Cold-cavity resonance frequency offset between mode families B and A
        self.resonance_offset_BA = (
            (-self.gvd_coeff / 2) * self.amx_mode_number**2
            - self.fsr_difference_BA * self.amx_mode_number
        )
        self.normalised_resonance_offset = (
            2.0 * self.resonance_offset_BA / self.loss_rate_A
        )
        self.normalised_fsr_difference = 2.0 * self.fsr_difference_BA / self.loss_rate_A
