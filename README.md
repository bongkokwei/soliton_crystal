# Soliton Crystal

Python port of `Quick_run_soliton_crystal_dual_modes.m`

Simulates **soliton crystal** generation in a dual-mode micro-ring
resonator using a split-step Fourier method on the normalised
Lugiato–Lefever equation (LLE), with an avoided-mode-crossing (AMX)
coupling between two resonator mode families.

---

## Requirements

```
numpy
matplotlib
```

Install with:

```bash
pip install numpy matplotlib
```

---

## Usage

### Command-line (mirrors the MATLAB script)

```bash
# Prompts for time, then runs and saves all figures
python -m soliton_crystal

# Pass time directly (avoids interactive prompt)
python -m soliton_crystal --time 1e6

# Full options
python -m soliton_crystal --time 5e5 --pin 0.11 --save-dir out/ --fmt pdf --no-show
```

### As a library

```python
from soliton_crystal import SimParams, run_simulation, plot_all

# Use default parameters (mirrors the MATLAB script exactly)
p = SimParams(time=1e6)

# Override any parameter
p = SimParams(time=5e5, Pin=0.15, AMX_loc=-145)

# Run the simulation
results = run_simulation(p, verbose=True)

# Plot all figures
figs = plot_all(p, results, save_dir="figures/", show=True)

# Or call individual figure functions
from soliton_crystal.plotting import fig5_final_intensity_vs_time
fig = fig5_final_intensity_vs_time(p, results)
fig.savefig("final_soliton.png")
```

---

## Package structure

```
soliton_crystal/
├── __init__.py       # Public API
├── __main__.py       # CLI entry point (python -m soliton_crystal)
├── params.py         # SimParams dataclass — all physical & numerical parameters
├── simulation.py     # run_simulation() — the main integration loop
└── plotting.py       # plot_all() + individual fig2–fig13 functions
```

---

## Parameter reference

All parameters live in `SimParams`. Defaults reproduce the MATLAB script.

| Parameter | Default | Description |
|---|---|---|
| `time` | `1e6` | Simulation duration (steps × deltat) |
| `f0` | `193.3e12` Hz | Pump laser frequency |
| `eta` | `0.5` | Coupling efficiency |
| `kappa_A` | `2π × 100 MHz` | Mode-A linewidth |
| `kappa_B` | `2π × 150 MHz` | Mode-B linewidth |
| `D2` | `34e3 × 2π` rad/s | Second-order dispersion |
| `AMX_loc` | `-142` | AMX mode location |
| `D1B_D1A` | `-90e6 × 2π` rad/s | FSR offset between modes |
| `Pin` | `0.11` W | Input pump power |
| `nt` | `1024` | Grid points |
| `fsr` | `25 GHz` | Free spectral range |
| `alpha_start` | `-4.0` | Initial normalised detuning |
| `alpha_step` | `0.05` | Detuning increment per 2000 steps |
| `strength_AMX` | `2π × 180 MHz` | AMX coupling strength ξ |
