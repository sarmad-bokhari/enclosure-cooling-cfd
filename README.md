# Fanless Enclosure Cooling: natural-convection CFD in Python

How much heat can a component shed inside a sealed box with **no fan**? This project answers that with a from-scratch 2D CFD solver for buoyancy-driven airflow, validated against two classic benchmarks before it is trusted on the real question.

![Air temperature and flow around a hot chip in a sealed box](figures/enclosure_c0.5_w0.2.png)

**Baseline result:** a 10 mm component on the floor of a sealed 50 × 50 × 50 mm box, with heat-sink side walls at 30 °C, sheds only about **0.08 W at a 20 K rise and 0.3 W at a 60 K rise** by natural convection. Anything hotter needs a conduction path to the case, a heat spreader, vents or a fan.

## The engineering problem

| | |
|---|---|
| Enclosure | 50 mm × 50 mm, 50 mm deep, sealed, filled with air |
| Heat source | 10 mm-wide component centred on the floor, held at T_chip |
| Cooling | Side walls bonded to heat-sink panels, held at ambient (30 °C) |
| Floor and lid | Insulated |
| Output | Heat removed (W) and the air flow pattern vs. chip temperature rise |

Hot air rises from the component as a thin plume, spreads under the lid, falls along the cold side walls and returns along the floor, forming two counter-rotating cells.

| Chip rise (K) | Rayleigh number | Heat removed (W) |
|---:|---:|---:|
| 5 | 4.8 × 10⁴ | 0.015 |
| 10 | 9.6 × 10⁴ | 0.034 |
| 20 | 1.9 × 10⁵ | 0.080 |
| 40 | 3.8 × 10⁵ | 0.186 |
| 60 | 5.8 × 10⁵ | 0.305 |

## Method

Non-dimensional Boussinesq equations in streamfunction–vorticity–temperature form:

```
∂ω/∂t + u·∇ω = Pr ∇²ω + Ra Pr ∂θ/∂x       (momentum, with buoyancy)
∂θ/∂t + u·∇θ = ∇²θ                          (energy)
∇²ψ = −ω,   u = ∂ψ/∂y,   v = −∂ψ/∂x
```

* 2nd-order central differences on a uniform grid, explicit pseudo-time marching to steady state with adaptive Δt (diffusion and CFL limits)
* Streamfunction Poisson equation solved with a sparse LU factorised once
* No-slip walls with Thom's wall vorticity; per-node thermal BCs (fixed temperature or adiabatic), so the same code runs the benchmarks and the enclosure
* Air properties at 40 °C convert Ra and Nu to °C and watts (`coolsim/units.py`)

## Validation

### 1. Differentially heated cavity: de Vahl Davis (1983)

Hot left wall, cold right wall, insulated top and bottom, Pr = 0.71, 101 × 101 grid.

| Ra | Mean Nu (this work) | de Vahl Davis | Error | ψ at centre | de Vahl Davis |
|---:|---:|---:|---:|---:|---:|
| 10³ | 1.118 | 1.118 | 0.0 % | 1.176 | 1.174 |
| 10⁴ | 2.249 | 2.243 | 0.3 % | 5.074 | 5.071 |
| 10⁵ | 4.555 | 4.519 | 0.8 % | 9.122 | 9.111 |
| 10⁶ | 9.084 | 8.800 | 3.2 % | 16.48 | 16.32 |

Peak velocities agree within 0.4 % at every Ra. The larger Nu error at Ra = 10⁶ comes from the thin thermal boundary layer on a uniform 101-point grid and shrinks with grid refinement. The enclosure study runs at Ra ≤ 6 × 10⁵ on a finer 121-point grid.

![Temperature and streamlines, Ra = 10³ to 10⁶](figures/validation_fields.png)

### 2. Lid-driven cavity: Ghia et al. (1982)

With buoyancy switched off, the same discretisation reproduces the Re = 100 centreline velocity of Ghia et al. to within 0.004 (129 × 129 grid).

### Numerical note: the chip-edge singularity

Where the hot component meets the insulated floor, the wall temperature jumps, and the heat flux there is singular. Heat integrated over the chip face therefore converges slowly from below (about 10 % low at 121 points). Heat leaving through the smooth cold walls converges much faster (2.72 → 2.56 → 2.53 at 41, 81, 161 points, Ra = 10⁵), so the reported watts use the cold-wall value.

## Limitations

* 2D: the box is treated as infinitely deep, so end-wall effects are ignored
* No radiation (in a real box it adds a similar order of heat transfer)
* No conduction through the PCB or floor, and the chip is held at a fixed temperature
* Steady laminar flow, valid for Ra below about 10⁸

## Run it

```bash
pip install -r requirements.txt
python validate.py                         # benchmarks, figures and validation.json (~2 min on 4 cores)
python enclosure_study.py                  # baseline enclosure (~2 min)
python enclosure_study.py --centre 0.25    # move the chip toward a wall
python enclosure_study.py --width 0.4 --L 0.08 --dT 10 30 50
```

## Project structure

```
coolsim/natural_convection.py   buoyancy solver, thermal BCs, Nusselt / heat post-processing
coolsim/lid_driven.py           isothermal solver used for the Ghia check
coolsim/benchmarks.py, ghia.py  reference data
coolsim/units.py                air properties, Ra ↔ ΔT, W conversion
validate.py                     validation run and figures
enclosure_study.py              the engineering study
```

## References

* G. de Vahl Davis, *Natural convection of air in a square cavity: a bench mark numerical solution*, Int. J. Numer. Meth. Fluids 3 (1983) 249–264.
* U. Ghia, K. N. Ghia, C. T. Shin, *High-Re solutions for incompressible flow using the Navier–Stokes equations and a multigrid method*, J. Comput. Phys. 48 (1982) 387–411.

## About

Mechanical engineer working in CFD, FEA and numerical simulation (Python, MATLAB). I take on thermal and flow analysis projects. Contact: [Fiver Link](https://www.fiverr.com/sarmadbokhari)
