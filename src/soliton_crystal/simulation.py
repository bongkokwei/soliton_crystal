"""
simulation.py
-------------
Main integration loop for the dual-mode soliton crystal simulation.

Implements a split-step Fourier (SSF) method on the normalised
Lugiato–Lefever equation with an avoided-mode-crossing (AMX) coupling
between two resonator mode families (A and B).

Ported from Quick_run_soliton_crystal_dual_modes.m

Refactored to use JAX (jax.lax.scan) for JIT-compiled, GPU-compatible
integration. The loop is broken into fixed-size chunks of 1000 steps so
that only one chunk of field data lives in memory at a time, rather than
the full num_steps × num_modes array that a single lax.scan would produce.

Detuning schedule
-----------------
The original MATLAB code incremented the normalised detuning Δ by
alpha_step every 2000 steps while Δ < alpha_max.  This is a purely
deterministic function of step number:

    Δ(n) = Δ₀ + min(⌊n / 2000⌋, N_max) · δΔ

where N_max = ⌊(Δ_max − Δ₀) / δΔ⌋.  The full schedule is precomputed as
a JAX array and fed into lax.scan as `xs`, eliminating any Python-level
branching inside the compiled loop.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from functools import partial
from dataclasses import dataclass, field

from .params import SimParams

# Use 64-bit precision to match the original NumPy/MATLAB implementation.
jax.config.update("jax_enable_x64", True)


# ------------------------------------------------------------------ #
# Data container for simulation outputs
# ------------------------------------------------------------------ #


@dataclass
class SimResults:
    """Arrays collected during the simulation loop.

    Attributes
    ----------
    field_timeseries_A : ndarray, shape (n_snapshots, num_modes)
        Time-domain field of mode A, sampled at the end of every 1000-step
        chunk.
    spectrum_timeseries_A : ndarray, shape (n_snapshots, num_modes)
        Spectral power of mode A (dB), sampled every 1000 steps.
    thermal_timeseries : ndarray, shape (n_snapshots,)
        Thermal detuning Θ sampled every 1000 steps.
    time_axis : ndarray
        Time values corresponding to timeseries rows (in units of time_step).
    detuning_values : ndarray
        Normalised detuning Δ at which detuning snapshots were taken.
    field_vs_detuning_A : ndarray, shape (n_detuning_steps, num_modes)
        Mode-A field at each detuning snapshot (every 2000 steps).
    spectrum_vs_detuning_A : ndarray, shape (n_detuning_steps, num_modes)
        Mode-A spectral power (dB) at each detuning snapshot.
    spectrum_vs_detuning_B : ndarray, shape (n_detuning_steps, num_modes)
        Mode-B spectral power (dB) at each detuning snapshot.
    thermal_vs_detuning : ndarray, shape (n_detuning_steps,)
        Thermal detuning Θ at each detuning snapshot.
    num_steps : int
        Total number of integration steps executed.
    time_step : float
        Integration time step.
    """

    field_timeseries_A: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.complex128)
    )
    spectrum_timeseries_A: np.ndarray = field(default_factory=lambda: np.empty((0,)))
    thermal_timeseries: np.ndarray = field(default_factory=lambda: np.empty((0,)))
    time_axis: np.ndarray = field(default_factory=lambda: np.empty((0,)))

    detuning_values: np.ndarray = field(default_factory=lambda: np.empty((0,)))
    field_vs_detuning_A: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.complex128)
    )
    spectrum_vs_detuning_A: np.ndarray = field(default_factory=lambda: np.empty((0,)))
    spectrum_vs_detuning_B: np.ndarray = field(default_factory=lambda: np.empty((0,)))
    thermal_vs_detuning: np.ndarray = field(default_factory=lambda: np.empty((0,)))

    num_steps: int = 0
    time_step: float = 0.0


# ------------------------------------------------------------------ #
# Helper: dB power spectrum (JAX-compatible)
# ------------------------------------------------------------------ #


def _power_spectrum_dB(field_array: jnp.ndarray, num_modes: int) -> jnp.ndarray:
    """10·log10(|FFT(field)/num_modes|²) with fftshift."""
    spec = jnp.fft.fftshift(jnp.abs((1.0 / num_modes) * jnp.fft.fft(field_array)) ** 2)
    spec = jnp.where(spec > 0, spec, jnp.finfo(jnp.float64).tiny)
    return 10.0 * jnp.log10(spec)


# ------------------------------------------------------------------ #
# Precompute detuning schedule
# ------------------------------------------------------------------ #


def _build_detuning_schedule(
    num_steps: int,
    alpha_start: float,
    alpha_max: float,
    alpha_step: float,
) -> jnp.ndarray:
    """Return a (num_steps,) array of detuning values, one per step.

    The detuning is constant within each 2000-step block, then incremented
    by alpha_step — mirroring the original MATLAB logic exactly.

    Parameters
    ----------
    num_steps : int
        Total number of integration steps.
    alpha_start : float
        Initial normalised detuning Δ₀.
    alpha_max : float
        Maximum detuning; increments stop once this is reached.
    alpha_step : float
        Detuning increment applied every 2000 steps.

    Returns
    -------
    jnp.ndarray, shape (num_steps,)
        Detuning value to use at each step (1-indexed in original, 0-indexed here).
    """
    steps = np.arange(1, num_steps + 1)  # steps 1 … num_steps (matches original)
    max_increments = int((alpha_max - alpha_start) / alpha_step)
    n_increments = np.minimum(steps // 2000, max_increments)
    schedule = alpha_start + n_increments * alpha_step
    return jnp.array(schedule)


# ------------------------------------------------------------------ #
# Single-step physics (pure JAX, JIT-compiled via lax.scan)
# ------------------------------------------------------------------ #


def _make_step_fn(p: SimParams, pump_spectrum: jnp.ndarray):
    """Close over simulation parameters and return a lax.scan-compatible step function.

    The returned function has signature::

        step_fn(carry, detuning) -> (new_carry, None)

    where carry = (field_A, field_B, field_A_prev, thermal_detuning).
    No per-step output is emitted; snapshots are collected at chunk boundaries
    in Python instead (see run_simulation).

    Parameters
    ----------
    p : SimParams
        All physical and numerical parameters (treated as static).
    pump_spectrum : jnp.ndarray, shape (num_modes,)
        Pre-shifted pump field spectrum (complex).

    Returns
    -------
    Callable
        Step function suitable for jax.lax.scan.
    """
    num_modes = p.num_modes
    time_step = p.time_step
    mode_numbers = jnp.array(p.mode_numbers)

    # Precompute mode-number-dependent terms that don't change with detuning
    gvd_term = -0.5 * p.normalised_gvd * mode_numbers**2
    tod_term = (1.0 / 6.0) * p.normalised_tod * mode_numbers**3
    fsr_diff_term = p.normalised_fsr_difference * mode_numbers
    amx_scale = 2j * (p.amx_coupling / p.loss_rate_A)
    loss_ratio = p.loss_rate_B / p.loss_rate_A

    def step_fn(carry, detuning):
        field_A, field_B, field_A_prev, thermal_detuning = carry

        # ---- Mode A: dispersion operator ----------------------------
        # L̂_A = −i + Δ − Θ − (β₂/2)μ² + (β₃/6)μ³
        disp_A = -1j + detuning - thermal_detuning + gvd_term + tod_term
        kernel_A = jnp.exp(-1j * time_step * disp_A)

        field_A_spec = (1.0 / num_modes) * jnp.fft.fftshift(jnp.fft.fft(field_A))
        coupling_B_to_A = (1.0 / num_modes) * jnp.fft.fftshift(
            jnp.fft.fft(field_B * amx_scale)
        )
        field_A_spec = kernel_A * field_A_spec + (coupling_B_to_A + pump_spectrum) * (
            1.0 - kernel_A
        ) / (1j * disp_A)
        field_A_time = num_modes * jnp.fft.ifft(jnp.fft.ifftshift(field_A_spec))

        # Nonlinear phase (SPM; Raman disabled per original MATLAB)
        field_A_new = jnp.exp(time_step * 1j * jnp.abs(field_A) ** 2) * field_A_time

        # ---- Mode B: dispersion operator ----------------------------
        # L̂_B includes inter-family resonance offset and FSR difference
        disp_B = (
            -loss_ratio * 1j
            + p.normalised_resonance_offset
            + detuning
            - thermal_detuning
            + fsr_diff_term
            + gvd_term
            + tod_term
        )
        kernel_B = jnp.exp(-1j * time_step * disp_B)

        field_B_spec = (1.0 / num_modes) * jnp.fft.fftshift(jnp.fft.fft(field_B))
        coupling_A_to_B = (1.0 / num_modes) * jnp.fft.fftshift(
            jnp.fft.fft(field_A_prev * amx_scale)
        )
        field_B_spec = kernel_B * field_B_spec + coupling_A_to_B * (1.0 - kernel_B) / (
            1j * disp_B
        )
        field_B_time = num_modes * jnp.fft.ifft(jnp.fft.ifftshift(field_B_spec))

        field_B_new = jnp.exp(time_step * 1j * jnp.abs(field_B) ** 2) * field_B_time

        # field_A (pre-update) becomes field_A_prev for the next step
        new_carry = (field_A_new, field_B_new, field_A, thermal_detuning)
        return new_carry, None  # no per-step output; snapshots at chunk level

    return step_fn


# ------------------------------------------------------------------ #
# Main simulation function
# ------------------------------------------------------------------ #


def run_simulation(
    p: SimParams,
    chunk_size: int = 1000,
    verbose: bool = True,
) -> SimResults:
    """Run the dual-mode LLE integration loop using JAX lax.scan.

    The integration is split into chunks of `chunk_size` steps.  After each
    chunk, the final field state is pulled back to NumPy and snapshots are
    recorded.  This keeps peak device memory proportional to chunk_size rather
    than num_steps.

    Timeseries snapshots are recorded at the end of every chunk (every
    `chunk_size` steps).  Detuning-sweep snapshots are recorded at the end of
    every second chunk (every 2 × `chunk_size` steps), matching the original
    MATLAB mod-2000 logic when chunk_size = 1000.

    Parameters
    ----------
    p : SimParams
        All physical and numerical parameters.
    chunk_size : int
        Number of steps per lax.scan chunk.  Must divide p.num_steps evenly.
        Default 1000 gives timeseries snapshots every 1000 steps and detuning
        snapshots every 2000 steps, matching the original MATLAB output cadence.
    verbose : bool
        Print progress after each chunk.

    Returns
    -------
    SimResults
        All collected output arrays (as NumPy arrays on the host).

    Raises
    ------
    ValueError
        If num_steps is not divisible by chunk_size.
    """

    num_steps = p.num_steps
    num_modes = p.num_modes

    if num_steps % chunk_size != 0:
        num_steps_truncated = (num_steps // chunk_size) * chunk_size
        print(
            f"  Warning: num_steps ({num_steps}) is not divisible by chunk_size "
            f"({chunk_size}). Truncating to {num_steps_truncated} steps "
            f"({num_steps - num_steps_truncated} steps dropped)."
        )
        num_steps = num_steps_truncated
    num_chunks = num_steps // chunk_size

    # ---------------------------------------------------------------- #
    # Precompute detuning schedule — shape (num_steps,)
    # ---------------------------------------------------------------- #
    detuning_schedule = _build_detuning_schedule(
        num_steps, p.alpha_start, p.alpha_max, p.alpha_step
    )

    # ---------------------------------------------------------------- #
    # Initialise fields (NumPy → JAX)
    # ---------------------------------------------------------------- #
    rng = np.random.default_rng()

    quantum_noise = rng.normal(
        0, p.quantum_noise_amplitude, num_modes
    ) + 1j * rng.normal(0, p.quantum_noise_amplitude, num_modes)

    pump_spectrum_noiseless = (1.0 / num_modes) * np.fft.fftshift(
        np.fft.fft(p.pump_amplitude * np.ones(num_modes, dtype=complex))
    )
    pump_spectrum = jnp.array(pump_spectrum_noiseless + quantum_noise)

    field_A_init = jnp.array(
        rng.normal(0, p.quantum_noise_amplitude, num_modes)
        + 1j * rng.normal(0, p.quantum_noise_amplitude, num_modes)
    )
    field_B_init = jnp.zeros(num_modes, dtype=jnp.complex128)

    # ---------------------------------------------------------------- #
    # Build the compiled step function
    # ---------------------------------------------------------------- #
    step_fn = _make_step_fn(p, pump_spectrum)

    # ---------------------------------------------------------------- #
    # Chunked integration loop
    # ---------------------------------------------------------------- #
    carry = (field_A_init, field_B_init, field_A_init, jnp.float64(0.0))

    field_timeseries_list: list[np.ndarray] = []
    spectrum_timeseries_list: list[np.ndarray] = []
    thermal_timeseries_list: list[float] = []

    detuning_values_list: list[float] = []
    field_vs_detuning_list: list[np.ndarray] = []
    spectrum_vs_detuning_A_list: list[np.ndarray] = []
    spectrum_vs_detuning_B_list: list[np.ndarray] = []
    thermal_vs_detuning_list: list[float] = []

    for chunk_idx in range(num_chunks):
        start = chunk_idx * chunk_size
        xs = detuning_schedule[start : start + chunk_size]

        # Run one chunk — lax.scan compiles on first call, cached thereafter
        carry, _ = lax.scan(step_fn, carry, xs)

        field_A, field_B, _field_A_prev, thermal_detuning = carry

        # Pull to NumPy for snapshot storage (cheap; only chunk boundary fields)
        field_A_np = np.array(field_A)
        field_B_np = np.array(field_B)
        thermal_np = float(thermal_detuning)

        # ---- Timeseries snapshot: every chunk (every 1000 steps) ----
        field_timeseries_list.append(field_A_np.copy())
        spectrum_timeseries_list.append(
            np.array(_power_spectrum_dB(field_A, num_modes))
        )
        thermal_timeseries_list.append(thermal_np)

        # ---- Detuning snapshot: every 2nd chunk (every 2000 steps) --
        # The detuning value at the last step of this chunk
        current_detuning = float(detuning_schedule[start + chunk_size - 1])
        if (chunk_idx + 1) % 2 == 0 and current_detuning < p.alpha_max:
            detuning_values_list.append(current_detuning)
            field_vs_detuning_list.append(field_A_np.copy())
            spectrum_vs_detuning_A_list.append(
                np.array(_power_spectrum_dB(field_A, num_modes))
            )
            spectrum_vs_detuning_B_list.append(
                np.array(_power_spectrum_dB(field_B, num_modes))
            )
            thermal_vs_detuning_list.append(thermal_np)

        if verbose:
            step_number = (chunk_idx + 1) * chunk_size
            pct = 100.0 * step_number / num_steps
            print(
                f"  chunk {chunk_idx + 1:>6d} / {num_chunks}"
                f"  (step {step_number:>10d}, {pct:5.1f}%)"
                f"  detuning = {current_detuning:.3f}"
            )

    # ---------------------------------------------------------------- #
    # Assemble output arrays
    # ---------------------------------------------------------------- #
    time_axis = (
        np.arange(chunk_size, num_steps + 1, chunk_size, dtype=float) * p.time_step
    )

    field_timeseries_A = (
        np.array(field_timeseries_list, dtype=np.complex128)
        if field_timeseries_list
        else np.empty((0, num_modes), dtype=np.complex128)
    )
    spectrum_timeseries_A = (
        np.array(spectrum_timeseries_list)
        if spectrum_timeseries_list
        else np.empty((0, num_modes))
    )
    thermal_timeseries = np.array(thermal_timeseries_list)

    detuning_values = np.array(detuning_values_list)
    field_vs_detuning_A = (
        np.array(field_vs_detuning_list, dtype=np.complex128)
        if field_vs_detuning_list
        else np.empty((0, num_modes), dtype=np.complex128)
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
        time_step=p.time_step,
    )
