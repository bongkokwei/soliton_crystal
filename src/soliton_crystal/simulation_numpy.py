"""
simulation.py
-------------
Main integration loop for the dual-mode soliton crystal simulation.

Implements a split-step Fourier (SSF) method on the normalised
Lugiato–Lefever equation with an avoided-mode-crossing (AMX) coupling
between two resonator mode families (A and B).

Ported from Quick_run_soliton_crystal_dual_modes.m
"""

from __future__ import annotations

import numpy as np
from numpy.fft import fft, ifft, fftshift, ifftshift
from dataclasses import dataclass, field

from .params import SimParams


# ------------------------------------------------------------------ #
# Data container for simulation outputs
# ------------------------------------------------------------------ #


@dataclass
class SimResults:
    """Arrays collected during the simulation loop.

    Attributes
    ----------
    field_timeseries_A : ndarray, shape (n_snapshots, num_modes)
        Time-domain field of mode A, sampled every 1000 steps.
    spectrum_timeseries_A : ndarray, shape (n_snapshots, num_modes)
        Spectral power of mode A (dB), sampled every 1000 steps.
    thermal_timeseries : ndarray, shape (n_snapshots,)
        Thermal detuning Θ sampled every 1000 steps.
    time_axis : ndarray
        Time values corresponding to timeseries rows (in units of time_step).
    detuning_values : ndarray
        Normalised detuning Δ at which detuning snapshots were taken.
    field_vs_detuning_A : ndarray, shape (n_detuning_steps, num_modes)
        Mode-A field at each detuning step.
    spectrum_vs_detuning_A : ndarray, shape (n_detuning_steps, num_modes)
        Mode-A spectral power (dB) at each detuning step.
    spectrum_vs_detuning_B : ndarray, shape (n_detuning_steps, num_modes)
        Mode-B spectral power (dB) at each detuning step.
    thermal_vs_detuning : ndarray, shape (n_detuning_steps,)
        Thermal detuning Θ at each detuning snapshot.
    num_steps : int
        Total number of integration steps executed.
    time_step : float
        Integration time step.
    """

    field_timeseries_A: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=complex)
    )
    spectrum_timeseries_A: np.ndarray = field(default_factory=lambda: np.empty((0,)))
    thermal_timeseries: np.ndarray = field(default_factory=lambda: np.empty((0,)))
    time_axis: np.ndarray = field(default_factory=lambda: np.empty((0,)))

    detuning_values: np.ndarray = field(default_factory=lambda: np.empty((0,)))
    field_vs_detuning_A: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=complex)
    )
    spectrum_vs_detuning_A: np.ndarray = field(default_factory=lambda: np.empty((0,)))
    spectrum_vs_detuning_B: np.ndarray = field(default_factory=lambda: np.empty((0,)))
    thermal_vs_detuning: np.ndarray = field(default_factory=lambda: np.empty((0,)))

    num_steps: int = 0
    time_step: float = 0.0


# ------------------------------------------------------------------ #
# Helper: dB power spectrum
# ------------------------------------------------------------------ #


def _power_spectrum_dB(field: np.ndarray, num_modes: int) -> np.ndarray:
    """10·log10(|FFT(field)/num_modes|²) with fftshift."""
    spec = fftshift(np.abs((1.0 / num_modes) * fft(field)) ** 2)
    spec = np.where(spec > 0, spec, np.finfo(float).tiny)
    return 10.0 * np.log10(spec)


# ------------------------------------------------------------------ #
# Main simulation function
# ------------------------------------------------------------------ #


def run_simulation(
    p: SimParams,
    verbose: bool = True,
    print_every: int = 10_000,
) -> SimResults:
    """Run the dual-mode LLE integration loop.

    Parameters
    ----------
    p : SimParams
        All physical and numerical parameters.
    verbose : bool
        Print progress to stdout every *print_every* steps.
    print_every : int
        Step interval for progress messages.

    Returns
    -------
    SimResults
        All collected output arrays.
    """

    mode_numbers = p.mode_numbers  # mode-number grid (num_modes,)
    num_modes = p.num_modes
    time_step = p.time_step

    # ---------------------------------------------------------------- #
    # Initialise fields
    # ---------------------------------------------------------------- #
    rng = np.random.default_rng()

    # Quantum vacuum noise added to the pump spectrum
    quantum_noise = rng.normal(
        0, p.quantum_noise_amplitude, num_modes
    ) + 1j * rng.normal(0, p.quantum_noise_amplitude, num_modes)

    # Pump spectrum: noiseless DC component plus quantum noise
    pump_spectrum_noiseless = (1.0 / num_modes) * fftshift(
        fft(p.pump_amplitude * np.ones(num_modes, dtype=complex))
    )
    pump_spectrum = pump_spectrum_noiseless + quantum_noise

    # Mode-A intracavity field: quantum noise initial condition
    field_A = rng.normal(0, p.quantum_noise_amplitude, num_modes) + 1j * rng.normal(
        0, p.quantum_noise_amplitude, num_modes
    )

    # Mode-B intracavity field: zero initial condition
    field_B = np.zeros(num_modes, dtype=complex)

    # Previous-step copy of mode-A (source term for mode-B update)
    field_A_prev = field_A.copy()

    # ---------------------------------------------------------------- #
    # State variables
    # ---------------------------------------------------------------- #
    detuning = p.alpha_start  # normalised laser-cavity detuning Δ
    thermal_detuning = 0.0  # thermal resonance shift Θ

    # ---------------------------------------------------------------- #
    # Output lists
    # ---------------------------------------------------------------- #
    field_timeseries_list: list[np.ndarray] = []
    spectrum_timeseries_list: list[np.ndarray] = []
    thermal_timeseries_list: list[float] = []

    detuning_values_list: list[float] = []
    field_vs_detuning_list: list[np.ndarray] = []
    spectrum_vs_detuning_A_list: list[np.ndarray] = []
    spectrum_vs_detuning_B_list: list[np.ndarray] = []
    thermal_vs_detuning_list: list[float] = []

    num_steps = p.num_steps

    # ---------------------------------------------------------------- #
    # Integration loop
    # ---------------------------------------------------------------- #
    for step in range(1, num_steps + 1):

        # ---- Mode-A: linear dispersion operator ---------------------
        # L̂_A = −i + Δ − Θ − (β₂/2)μ² + (β₃/6)μ³
        dispersion_operator_A = (
            -1j
            + detuning
            - thermal_detuning
            - 0.5 * p.normalised_gvd * mode_numbers**2
            + (1.0 / 6.0) * p.normalised_tod * mode_numbers**3
        )
        dispersion_kernel_A = np.exp(-1j * time_step * dispersion_operator_A)

        # Propagate mode A (split-step: linear in frequency, nonlinear in time)
        field_A_spectrum = (1.0 / num_modes) * fftshift(fft(field_A))
        coupling_from_B = (1.0 / num_modes) * fftshift(
            fft(field_B * 2j * (p.amx_coupling / p.loss_rate_A))
        )
        field_A_spectrum = dispersion_kernel_A * field_A_spectrum + (
            coupling_from_B + pump_spectrum
        ) * (1.0 - dispersion_kernel_A) / (1j * dispersion_operator_A)
        field_A_time = num_modes * ifft(ifftshift(field_A_spectrum))

        # Nonlinear phase (self-phase modulation; Raman = 0 per MATLAB)
        field_A = np.exp(time_step * 1j * np.abs(field_A) ** 2) * field_A_time

        # ---- Mode-B: linear dispersion operator ---------------------
        # L̂_B includes FSR offset and inter-mode-family detuning
        dispersion_operator_B = (
            -(p.loss_rate_B / p.loss_rate_A) * 1j
            + p.normalised_resonance_offset
            + detuning
            - thermal_detuning
            + p.normalised_fsr_difference * mode_numbers
            - 0.5 * p.normalised_gvd * mode_numbers**2
            + (1.0 / 6.0) * p.normalised_tod * mode_numbers**3
        )
        dispersion_kernel_B = np.exp(-1j * time_step * dispersion_operator_B)

        # Propagate mode B (driven by previous-step mode A via AMX)
        field_B_spectrum = (1.0 / num_modes) * fftshift(fft(field_B))
        coupling_from_A = (1.0 / num_modes) * fftshift(
            fft(field_A_prev * 2j * (p.amx_coupling / p.loss_rate_A))
        )
        field_B_spectrum = dispersion_kernel_B * field_B_spectrum + coupling_from_A * (
            1.0 - dispersion_kernel_B
        ) / (1j * dispersion_operator_B)
        field_B_time = num_modes * ifft(ifftshift(field_B_spectrum))

        field_B = np.exp(time_step * 1j * np.abs(field_B) ** 2) * field_B_time

        # Store previous-step mode-A for next mode-B update
        field_A_prev = field_A.copy()

        # ---- Detuning-sweep snapshot (every 2000 steps) -------------
        if (step % 2000 == 0) and (detuning < p.alpha_max):
            detuning_values_list.append(detuning)
            field_vs_detuning_list.append(field_A.copy())
            spectrum_vs_detuning_A_list.append(_power_spectrum_dB(field_A, num_modes))
            spectrum_vs_detuning_B_list.append(_power_spectrum_dB(field_B, num_modes))
            thermal_vs_detuning_list.append(thermal_detuning)
            detuning += p.alpha_step

        # ---- Time-series snapshot (every 1000 steps) ----------------
        if step % 1000 == 0:
            field_timeseries_list.append(field_A.copy())
            spectrum_timeseries_list.append(_power_spectrum_dB(field_A, num_modes))
            thermal_timeseries_list.append(thermal_detuning)

        # ---- Progress report ----------------------------------------
        if verbose and (step % print_every == 0):
            pct = 100.0 * step / num_steps
            print(
                f"  step {step:>10d} / {num_steps}  ({pct:5.1f}%)"
                f"   detuning = {detuning:.3f}"
            )

    # ---------------------------------------------------------------- #
    # Assemble output arrays
    # ---------------------------------------------------------------- #
    field_timeseries_A = (
        np.array(field_timeseries_list, dtype=complex)
        if field_timeseries_list
        else np.empty((0, num_modes), dtype=complex)
    )
    spectrum_timeseries_A = (
        np.array(spectrum_timeseries_list)
        if spectrum_timeseries_list
        else np.empty((0, num_modes))
    )
    thermal_timeseries = np.array(thermal_timeseries_list)
    time_axis = np.arange(1000, num_steps + 1, 1000, dtype=float) * time_step

    detuning_values = np.array(detuning_values_list)
    field_vs_detuning_A = (
        np.array(field_vs_detuning_list, dtype=complex)
        if field_vs_detuning_list
        else np.empty((0, num_modes), dtype=complex)
    )
    spectrum_vs_detuning_A = (
        np.array(spectrum_vs_detuning_A_list)
        if spectrum_vs_detuning_A_list
        else np.empty((0, num_modes))
    )
    spectrum_vs_detuning_B = (
        np.array(spectrum_vs_detuning_B_list)
        if spectrum_vs_detuning_B_list
        else np.empty((0, num_modes))
    )
    thermal_vs_detuning = np.array(thermal_vs_detuning_list)

    return SimResults(
        field_timeseries_A=field_timeseries_A,
        spectrum_timeseries_A=spectrum_timeseries_A,
        thermal_timeseries=thermal_timeseries,
        time_axis=time_axis,
        detuning_values=detuning_values,
        field_vs_detuning_A=field_vs_detuning_A,
        spectrum_vs_detuning_A=spectrum_vs_detuning_A,
        spectrum_vs_detuning_B=spectrum_vs_detuning_B,
        thermal_vs_detuning=thermal_vs_detuning,
        num_steps=num_steps,
        time_step=time_step,
    )
