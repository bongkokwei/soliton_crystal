"""
__main__.py
-----------
Entry point for ``python -m soliton_crystal``.

Mirrors the interactive behaviour of the MATLAB script:
  - prompts the user for simulation time
  - runs the integration loop
  - generates and saves all figures
"""

import argparse
import sys

from .params import SimParams
from .simulation import run_simulation
from .plotting import plot_all


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m soliton_crystal",
        description=(
            "Dual-mode soliton crystal LLE simulation.\n"
            "Ported from Quick_run_soliton_crystal_dual_modes.m"
        ),
    )
    parser.add_argument(
        "--time",
        type=float,
        default=None,
        metavar="STEPS",
        help=(
            "Total simulation duration in units of time_step "
            "(same as MATLAB 'Enter time'). "
            "If omitted, you will be prompted."
        ),
    )
    parser.add_argument(
        "--pump-power",
        type=float,
        default=0.11,
        metavar="WATTS",
        help="Input pump power in watts (default: 0.11 W).",
    )
    parser.add_argument(
        "--pump-frequency",
        type=float,
        default=193.3e12,
        metavar="HZ",
        help="Pump laser frequency in Hz (default: 193.3 THz).",
    )
    parser.add_argument(
        "--amx-mode-number",
        type=float,
        default=-142.0,
        metavar="MU",
        help="Mode number μ of the avoided mode crossing (default: -142).",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="figures",
        metavar="DIR",
        help="Directory to save figures (default: figures/).",
    )
    parser.add_argument(
        "--fmt",
        type=str,
        default="png",
        choices=["png", "pdf", "svg"],
        help="Figure file format (default: png).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not call plt.show() after plotting.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    # Replicate MATLAB: time = input('Enter time = ')
    if args.time is None:
        try:
            time_val = float(input("Enter time = "))
        except (EOFError, ValueError) as exc:
            print(f"Invalid input: {exc}", file=sys.stderr)
            sys.exit(1)
    else:
        time_val = args.time

    print(f"\nBuilding parameters …")
    print(f"  time             = {time_val:.3g}")
    print(f"  pump_power       = {args.pump_power} W")
    print(f"  pump_frequency   = {args.pump_frequency:.3e} Hz")
    print(f"  amx_mode_number  = {args.amx_mode_number}")

    p = SimParams(
        time=time_val,
        pump_power=args.pump_power,
        pump_frequency=args.pump_frequency,
        amx_mode_number=args.amx_mode_number,
    )

    print(f"\nDerived parameters:")
    print(f"  time_step              = {p.time_step:.6g}")
    print(f"  num_steps              = {p.num_steps}")
    print(f"  kerr_coupling_coeff    = {p.kerr_coupling_coeff:.6g}")
    print(f"  pump_amplitude         = {p.pump_amplitude:.6g}")
    print(f"  quantum_noise_amplitude= {p.quantum_noise_amplitude:.6g}")
    print(f"  normalised_gvd         = {p.normalised_gvd:.6g}")
    print(f"  normalised_resonance_offset = {p.normalised_resonance_offset:.6g}")
    print()

    print("Running simulation …")
    r = run_simulation(
        p,
        verbose=True,
        # print_every=max(1, p.num_steps // 20),
    )

    print(f"\nCollected {r.field_timeseries_A.shape[0]} time snapshots.")
    print(f"Collected {r.field_vs_detuning_A.shape[0]} detuning snapshots.")

    print("\nGenerating figures …")
    plot_all(
        p,
        r,
        save_dir=args.save_dir,
        fmt=args.fmt,
        show=not args.no_show,
    )
    print("Done.")


if __name__ == "__main__":
    main()
