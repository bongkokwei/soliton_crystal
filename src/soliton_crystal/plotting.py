"""
plotting.py
-----------
Generates all figures corresponding to the 13 MATLAB plot blocks in
Quick_run_soliton_crystal_dual_modes.m.

Each figure function can also be called individually.
"""

from __future__ import annotations

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from numpy.fft import fft, fftshift

from .params import SimParams
from .simulation import SimResults


matplotlib.rcParams.update({"font.size": 14})

_FS = 18  # font size matching MATLAB set(gca,'FontSize',18)


def _check_rows(arr: np.ndarray, name: str, min_rows: int = 1) -> bool:
    if arr.ndim < 2 or arr.shape[0] < min_rows:
        print(f"  [skip] {name} has insufficient data to plot.")
        return False
    return True


# ------------------------------------------------------------------ #
# Figure 2 – Intracavity intensity vs azimuthal position and time
# ------------------------------------------------------------------ #
def fig2_intensity_vs_theta_time(
    p: SimParams, r: SimResults, ax: plt.Axes | None = None
) -> plt.Figure:
    """2D colour map of |field_A|² vs azimuthal position θ and time."""
    fig, ax = plt.subplots(figsize=(8, 5)) if ax is None else (ax.get_figure(), ax)
    if not _check_rows(r.field_timeseries_A, "field_timeseries_A"):
        return fig

    X, Y_grid = np.meshgrid(p.azimuthal_grid, r.time_axis)
    intensity = np.abs(r.field_timeseries_A) ** 2
    pcm = ax.pcolormesh(X, Y_grid, intensity, shading="auto", cmap="viridis")
    fig.colorbar(pcm, ax=ax, label="Intensity (a.u.)")
    ax.set_xlabel(r"$\theta$ (rad)", fontsize=_FS)
    ax.set_ylabel(r"time ($\tau_{ph}$)", fontsize=_FS)
    ax.set_xlim(-np.pi, np.pi)
    ax.set_title("Fig 2 – Intracavity intensity vs azimuthal position and time")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ #
# Figure 3 – Mean intracavity power vs detuning Δ
# ------------------------------------------------------------------ #
def fig3_power_vs_detuning(
    p: SimParams, r: SimResults, ax: plt.Axes | None = None
) -> plt.Figure:
    """Mean |field_A|² as a function of swept normalised detuning Δ."""
    fig, ax = plt.subplots(figsize=(8, 5)) if ax is None else (ax.get_figure(), ax)
    if not _check_rows(r.field_vs_detuning_A, "field_vs_detuning_A"):
        return fig

    mean_power = np.mean(np.abs(r.field_vs_detuning_A) ** 2, axis=1)
    ax.plot(r.detuning_values, mean_power, linewidth=1)
    ax.set_xlabel(r"Normalised detuning $\Delta$", fontsize=_FS)
    ax.set_ylabel("Intracavity power (a.u.)", fontsize=_FS)
    ax.set_xlim(-4, None)
    ax.grid(True)
    ax.set_title("Fig 3 – Mean intracavity power vs detuning")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ #
# Figure 4 – Mode-A spectrum at a specific detuning row
# ------------------------------------------------------------------ #
def fig4_spectrum_at_detuning_row(
    p: SimParams, r: SimResults, row: int = 129, ax: plt.Axes | None = None
) -> plt.Figure:
    """Spectral power of mode A at a given detuning snapshot row.

    Parameters
    ----------
    row : int
        Row index into spectrum_vs_detuning_A (0-based; MATLAB used 1-based index 130).
    """
    fig, ax = plt.subplots(figsize=(8, 5)) if ax is None else (ax.get_figure(), ax)
    if not _check_rows(
        r.spectrum_vs_detuning_A, "spectrum_vs_detuning_A", min_rows=row + 1
    ):
        return fig

    t_label = r.time_axis[-1] if len(r.time_axis) > 0 else 0.0
    ax.plot(p.mode_numbers, r.spectrum_vs_detuning_A[row, :], linewidth=1)
    ax.grid(True)
    ax.set_xlabel("Mode number μ", fontsize=_FS)
    ax.set_ylabel(f"Power at t={t_label:.3g} " + r"$\tau_{ph}$ (dB)", fontsize=_FS)
    ax.set_xlim(-300, 300)
    ax.set_title(f"Fig 4 – Mode-A spectrum at detuning row {row + 1}")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ #
# Figure 5 – Final intracavity intensity vs physical time τ
# ------------------------------------------------------------------ #
def fig5_final_intensity_vs_time(
    p: SimParams, r: SimResults, ax: plt.Axes | None = None
) -> plt.Figure:
    """|field_A(final)|² vs physical round-trip time τ."""
    fig, ax = plt.subplots(figsize=(8, 5)) if ax is None else (ax.get_figure(), ax)
    if not _check_rows(r.field_timeseries_A, "field_timeseries_A"):
        return fig

    tau = p.azimuthal_grid / (2 * np.pi * p.free_spectral_range)
    t_label = r.time_axis[-1] if len(r.time_axis) > 0 else 0.0
    ax.plot(tau, np.abs(r.field_timeseries_A[-1, :]) ** 2, linewidth=1)
    ax.grid(True)
    ax.set_xlabel(r"Round-trip time $\tau$ (s)", fontsize=_FS)
    ax.set_ylabel(f"Power (a.u.) at t={t_label:.3g} " + r"$\tau_{ph}$", fontsize=_FS)
    ax.set_title("Fig 5 – Final intracavity intensity vs round-trip time")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ #
# Figure 6 – Mode-A spectral evolution over time
# ------------------------------------------------------------------ #
def fig6_spectral_evolution(
    p: SimParams, r: SimResults, ax: plt.Axes | None = None
) -> plt.Figure:
    """2D colour map of mode-A spectral power (dB) vs time."""
    fig, ax = plt.subplots(figsize=(8, 5)) if ax is None else (ax.get_figure(), ax)
    if not _check_rows(r.spectrum_timeseries_A, "spectrum_timeseries_A"):
        return fig

    X, Y_grid = np.meshgrid(p.mode_numbers, r.time_axis)
    pcm = ax.pcolormesh(
        X, Y_grid, r.spectrum_timeseries_A, shading="auto", cmap="viridis"
    )
    fig.colorbar(pcm, ax=ax, label="Power (dB)")
    ax.set_xlabel("Mode number μ", fontsize=_FS)
    ax.set_ylabel(r"time ($\tau_{ph}$)", fontsize=_FS)
    ax.set_xlim(-300, 300)
    ax.set_title("Fig 6 – Mode-A spectral evolution over time")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ #
# Figure 7 – Thermal detuning Θ vs normalised detuning Δ
# ------------------------------------------------------------------ #
def fig7_thermal_vs_detuning(
    p: SimParams, r: SimResults, ax: plt.Axes | None = None
) -> plt.Figure:
    """Thermal detuning Θ as a function of swept normalised detuning Δ."""
    fig, ax = plt.subplots(figsize=(8, 5)) if ax is None else (ax.get_figure(), ax)
    if len(r.detuning_values) == 0:
        print("  [skip] No detuning snapshots collected (fig7).")
        return fig

    ax.plot(r.detuning_values, r.thermal_vs_detuning, linewidth=1)
    ax.set_xlabel(r"Normalised detuning $\Delta$", fontsize=_FS)
    ax.set_ylabel(r"Thermal detuning $\Theta$ (a.u.)", fontsize=_FS)
    ax.set_xlim(-4, None)
    ax.grid(True)
    ax.set_title(r"Fig 7 – Thermal detuning $\Theta$ vs $\Delta$")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ #
# Figure 8 – Intensity vs azimuthal position and detuning Δ
# ------------------------------------------------------------------ #
def fig8_intensity_vs_theta_detuning(
    p: SimParams, r: SimResults, ax: plt.Axes | None = None
) -> plt.Figure:
    """2D colour map of |field_A|² vs azimuthal position θ and detuning Δ."""
    fig, ax = plt.subplots(figsize=(8, 5)) if ax is None else (ax.get_figure(), ax)
    if not _check_rows(r.field_vs_detuning_A, "field_vs_detuning_A"):
        return fig

    X, Y_grid = np.meshgrid(p.azimuthal_grid, r.detuning_values)
    intensity = np.abs(r.field_vs_detuning_A) ** 2
    pcm = ax.pcolormesh(X, Y_grid, intensity, shading="auto", cmap="viridis")
    fig.colorbar(pcm, ax=ax, label="Intensity (a.u.)")
    ax.set_xlabel(r"Azimuthal position $\theta$ (rad)", fontsize=_FS)
    ax.set_ylabel(r"Normalised detuning $\Delta$ ($\kappa$)", fontsize=_FS)
    ax.set_xlim(-np.pi, np.pi)
    ax.set_title(r"Fig 8 – Mode-A intensity vs azimuthal position and $\Delta$")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ #
# Figure 9 – Mode-A spectrum vs detuning Δ
# ------------------------------------------------------------------ #
def fig9_spectrumA_vs_detuning(
    p: SimParams, r: SimResults, ax: plt.Axes | None = None
) -> plt.Figure:
    """2D colour map of mode-A spectral power (dB) vs normalised detuning Δ."""
    fig, ax = plt.subplots(figsize=(8, 5)) if ax is None else (ax.get_figure(), ax)
    if not _check_rows(r.spectrum_vs_detuning_A, "spectrum_vs_detuning_A"):
        return fig

    X, Y_grid = np.meshgrid(p.mode_numbers, r.detuning_values)
    pcm = ax.pcolormesh(
        X, Y_grid, r.spectrum_vs_detuning_A, shading="auto", cmap="viridis"
    )
    fig.colorbar(pcm, ax=ax, label="Spectrum (dB)")
    ax.set_xlabel("Mode number μ", fontsize=_FS)
    ax.set_ylabel(r"Normalised detuning $\Delta$ ($\kappa$)", fontsize=_FS)
    ax.set_xlim(-300, 300)
    ax.set_ylim(-4, None)
    ax.set_title(r"Fig 9 – Mode-A spectrum vs detuning $\Delta$")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ #
# Figure 10 – Mode-B spectrum vs detuning Δ
# ------------------------------------------------------------------ #
def fig10_spectrumB_vs_detuning(
    p: SimParams, r: SimResults, ax: plt.Axes | None = None
) -> plt.Figure:
    """2D colour map of mode-B spectral power (dB) vs normalised detuning Δ."""
    fig, ax = plt.subplots(figsize=(8, 5)) if ax is None else (ax.get_figure(), ax)
    if not _check_rows(r.spectrum_vs_detuning_B, "spectrum_vs_detuning_B"):
        return fig

    X, Y_grid = np.meshgrid(p.mode_numbers, r.detuning_values)
    pcm = ax.pcolormesh(
        X, Y_grid, r.spectrum_vs_detuning_B, shading="auto", cmap="viridis"
    )
    fig.colorbar(pcm, ax=ax, label="Spectrum (dB)")
    ax.set_xlabel("Mode number μ", fontsize=_FS)
    ax.set_ylabel(r"Normalised detuning $\Delta$ ($\kappa$)", fontsize=_FS)
    ax.set_xlim(-300, 300)
    ax.set_ylim(-4, None)
    ax.set_title(r"Fig 10 – Mode-B spectrum vs detuning $\Delta$")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ #
# Figure 11 – Unwrapped spectral phase of final mode-A field
# ------------------------------------------------------------------ #
def fig11_spectral_phase(
    p: SimParams, r: SimResults, ax: plt.Axes | None = None
) -> plt.Figure:
    """Unwrapped spectral phase of mode A at the final time step."""
    fig, ax = plt.subplots(figsize=(8, 5)) if ax is None else (ax.get_figure(), ax)
    if not _check_rows(r.field_timeseries_A, "field_timeseries_A"):
        return fig

    phase = np.unwrap(np.angle(fftshift(fft(r.field_timeseries_A[-1, :]))))
    ax.plot(p.mode_numbers, phase, linewidth=1)
    ax.grid(True)
    ax.set_xlabel("Mode number μ", fontsize=_FS)
    ax.set_ylabel("Spectral phase (rad)", fontsize=_FS)
    ax.set_title("Fig 11 – Unwrapped spectral phase of final mode-A field")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ #
# Figure 12 – Thermal detuning Θ vs time
# ------------------------------------------------------------------ #
def fig12_thermal_vs_time(
    p: SimParams, r: SimResults, ax: plt.Axes | None = None
) -> plt.Figure:
    """Thermal detuning Θ as a function of simulation time."""
    fig, ax = plt.subplots(figsize=(8, 5)) if ax is None else (ax.get_figure(), ax)
    if len(r.thermal_timeseries) == 0:
        print("  [skip] thermal_timeseries is empty (fig12).")
        return fig

    ax.plot(r.time_axis, r.thermal_timeseries, linewidth=1)
    ax.set_xlabel(r"time ($\tau_{ph}$)", fontsize=_FS)
    ax.set_ylabel(r"Thermal detuning $\Theta$ (a.u.)", fontsize=_FS)
    ax.set_xlim(-4, None)
    ax.grid(True)
    ax.set_title(r"Fig 12 – Thermal detuning $\Theta$ vs time")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ #
# Figure 13 – Mode-B minus mode-A spectrum vs detuning Δ
# ------------------------------------------------------------------ #
def fig13_spectrum_diff_vs_detuning(
    p: SimParams, r: SimResults, ax: plt.Axes | None = None
) -> plt.Figure:
    """2D colour map of (mode-B spectrum) − (mode-A spectrum) vs detuning Δ."""
    fig, ax = plt.subplots(figsize=(8, 5)) if ax is None else (ax.get_figure(), ax)
    if not (
        _check_rows(r.spectrum_vs_detuning_B, "spectrum_vs_detuning_B")
        and _check_rows(r.spectrum_vs_detuning_A, "spectrum_vs_detuning_A")
    ):
        return fig

    diff = r.spectrum_vs_detuning_B - r.spectrum_vs_detuning_A
    X, Y_grid = np.meshgrid(p.mode_numbers, r.detuning_values)
    pcm = ax.pcolormesh(X, Y_grid, diff, shading="auto", cmap="RdBu_r")
    fig.colorbar(pcm, ax=ax, label="Spectrum B − A (dB)")
    ax.set_xlabel("Mode number μ", fontsize=_FS)
    ax.set_ylabel(r"Normalised detuning $\Delta$ ($\kappa$)", fontsize=_FS)
    ax.set_xlim(-300, 300)
    ax.set_ylim(-4, None)
    ax.set_title(r"Fig 13 – Mode-B minus mode-A spectrum vs $\Delta$")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ #
# Convenience: generate all figures
# ------------------------------------------------------------------ #


def plot_all(
    p: SimParams,
    r: SimResults,
    save_dir: str | None = None,
    fmt: str = "png",
    show: bool = True,
) -> dict[int, plt.Figure]:
    """Generate all 13 figures.

    Parameters
    ----------
    p : SimParams
    r : SimResults
    save_dir : str, optional
        If provided, save each figure as ``{save_dir}/fig{n}.{fmt}``.
    fmt : str
        File format (e.g. 'png', 'pdf', 'svg').
    show : bool
        Call ``plt.show()`` after creating all figures.

    Returns
    -------
    dict mapping figure number → Figure object.
    """
    import os

    fig_funcs = {
        2: fig2_intensity_vs_theta_time,
        3: fig3_power_vs_detuning,
        4: fig4_spectrum_at_detuning_row,
        5: fig5_final_intensity_vs_time,
        6: fig6_spectral_evolution,
        7: fig7_thermal_vs_detuning,
        8: fig8_intensity_vs_theta_detuning,
        9: fig9_spectrumA_vs_detuning,
        10: fig10_spectrumB_vs_detuning,
        11: fig11_spectral_phase,
        12: fig12_thermal_vs_time,
        13: fig13_spectrum_diff_vs_detuning,
    }

    figs: dict[int, plt.Figure] = {}
    for num, fn in fig_funcs.items():
        print(f"  Plotting figure {num} …")
        fig = fn(p, r)
        figs[num] = fig
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir, f"fig{num}.{fmt}")
            fig.savefig(path, dpi=150)
            print(f"    saved → {path}")

    if show:
        plt.show()

    return figs
