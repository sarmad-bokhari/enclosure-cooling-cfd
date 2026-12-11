"""Step 2: the engineering question.

A sealed 50 mm x 50 mm x 50 mm enclosure (sensor / IoT box) has a 10 mm-wide hot component on its floor.
The two side walls are bonded to heat-sink panels and stay at ambient; the floor and lid
are insulated. With no fan, how much power can the component shed by natural
convection for a given temperature rise?

    python enclosure_study.py                 # baseline: chip in the centre (~3 min)
    python enclosure_study.py --centre 0.25   # move the chip
    python enclosure_study.py --width 0.4     # bigger chip
"""
import argparse, json
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from coolsim import solve_convection, ThermalBC
from coolsim.units import Air

p = argparse.ArgumentParser()
p.add_argument("--centre", type=float, default=0.5, help="chip centre, fraction of width")
p.add_argument("--width", type=float, default=0.2, help="chip width, fraction of width")
p.add_argument("--L", type=float, default=0.05, help="enclosure size in metres")
p.add_argument("--depth", type=float, default=0.05, help="enclosure depth in metres (2D -> W)")
p.add_argument("--n", type=int, default=121)
p.add_argument("--dT", type=float, nargs="+", default=[5, 10, 20, 40, 60], help="chip temperature rises to run (K)")
args = p.parse_args()

air = Air()
N = args.n
RAS = [air.rayleigh(d, args.L) for d in args.dT]
x = np.linspace(0, 1, N)
chip = np.abs(x - args.centre) <= args.width / 2 + 1e-12

def run(ra):
    bc = ThermalBC.chip_on_floor(N, args.centre, args.width)
    return solve_convection(ra, pr=air.pr, n=N, bc=bc, tol=1e-6)

if __name__ == "__main__":
    with Pool(4) as pool:
        res = pool.map(run, RAS)
    rows = []
    for ra, r in zip(RAS, res):
        # Heat is measured where it leaves (the cold side walls): the field there is smooth.
        # Measured at the chip, the flux has an edge singularity and converges slowly from below.
        q_out = -(r.total_heat("left") + r.total_heat("right"))   # Q/(k dT) per unit depth
        q_chip = r.total_heat("bottom", chip)
        dT = air.delta_T_for(ra, args.L)
        P = air.power_per_depth(q_out, dT) * args.depth
        rows.append(dict(dT_K=round(dT, 1), ra=round(ra), q_nondim=round(q_out, 3), power_W=round(P, 3),
                         chip_side_gap_pct=round(100 * (q_out - q_chip) / q_out, 1), iterations=r.iterations))
        print(rows[-1])
    tag = f"c{args.centre:g}_w{args.width:g}"
    json.dump({"centre": args.centre, "width": args.width, "L": args.L, "depth": args.depth, "grid": N, "cases": rows},
              open(f"figures/enclosure_{tag}.json", "w"), indent=2)

    # fields at the highest Ra
    r = res[-1]; X, Y = np.meshgrid(r.x * args.L * 1e3, r.x * args.L * 1e3)
    Tamb = 30.0; dT = rows[-1]["dT_K"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    cf = a.contourf(X, Y, Tamb + dT * r.theta, 30, cmap="inferno")
    a.streamplot(X, Y, r.u, r.v, color="w", density=1.2, linewidth=0.5, arrowsize=0.5)
    a.plot(X[0, chip], np.zeros(chip.sum()), color="#38bdf8", lw=5, solid_capstyle="butt")
    a.set_aspect("equal"); a.set_xlabel("x (mm)"); a.set_ylabel("y (mm)")
    a.set_title(f"Air temperature and flow, chip at {Tamb + dT:.0f} °C, walls at {Tamb:.0f} °C")
    fig.colorbar(cf, ax=a, label="T (°C)", shrink=0.85)
    b.plot([c["dT_K"] for c in rows], [c["power_W"] for c in rows], "o-", color="#0b6e8a", lw=2)
    b.set_xlabel("Chip temperature rise above ambient (K)"); b.set_ylabel("Heat removed (W)")
    b.set_title(f"Cooling capacity, {args.L*1e3:.0f}×{args.L*1e3:.0f}×{args.depth*1e3:.0f} mm box"); b.grid(alpha=.4)
    fig.tight_layout(); fig.savefig(f"figures/enclosure_{tag}.png")
