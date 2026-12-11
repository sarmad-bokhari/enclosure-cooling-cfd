"""Step 1 of the project: prove the solver is right.
  (a) isothermal lid-driven cavity vs Ghia et al. (1982)
  (b) differentially heated cavity vs de Vahl Davis (1983), Ra = 1e3 ... 1e6
    python validate.py          (~5 min, uses all CPU cores)
"""
import json
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from coolsim import solve_convection, solve_cavity, DE_VAHL_DAVIS, GHIA_Y, GHIA_U

plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 160, "figure.facecolor": "white"})
BLUE, ORANGE = "#0b6e8a", "#c2410c"
N = 101

def run(ra):
    return solve_convection(ra, n=N, tol=1e-6)

def metrics(r):
    c = r.n // 2
    return dict(psi_mid=abs(r.psi[c, c]), u_max=r.u[:, c].max(), v_max=r.v[c, :].max(),
                nu_avg=r.mean_nusselt("left"))

if __name__ == "__main__":
    ras = [1e3, 1e4, 1e5, 1e6]
    with Pool(len(ras) + 1) as p:
        cav = p.apply_async(solve_cavity, (100, 129))
        res = p.map(run, ras)
        cav = cav.get()
    table = []
    for ra, r in zip(ras, res):
        m = metrics(r); ref = DE_VAHL_DAVIS[ra]
        row = {"ra": ra, "iterations": r.iterations, "seconds": round(r.seconds, 1)}
        for k in m:
            row[k] = round(float(m[k]), 3); row[k + "_ref"] = ref[k]
            row[k + "_err_pct"] = round(100 * (m[k] - ref[k]) / ref[k], 2)
        table.append(row); print(row)
    ghia_err = float(np.abs(np.interp(GHIA_Y, cav.x, cav.centreline_u()) - GHIA_U[100]).max())
    print("Lid-driven Re=100 max error vs Ghia:", round(ghia_err, 4))

    fig, axs = plt.subplots(2, 4, figsize=(12, 6.2))
    for k, (ra, r) in enumerate(zip(ras, res)):
        X, Y = np.meshgrid(r.x, r.x)
        a = axs[0, k]
        cf = a.contourf(X, Y, r.theta, 21, cmap="coolwarm")
        a.contour(X, Y, r.theta, 11, colors="k", linewidths=0.3)
        a.set_title(f"Ra = 10$^{int(np.log10(ra))}$  temperature"); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        b = axs[1, k]
        b.contour(X, Y, r.psi, 15, cmap="viridis", linewidths=0.9)
        b.set_title(f"streamlines  (Nu = {table[k]['nu_avg']:.2f})"); b.set_aspect("equal"); b.set_xticks([]); b.set_yticks([])
    fig.colorbar(cf, ax=axs[0, :], label="θ = (T − T_cold)/(T_hot − T_cold)", shrink=0.8)
    fig.suptitle("Differentially heated cavity: hot left wall, cold right wall, Pr = 0.71", y=0.99)
    fig.savefig("figures/validation_fields.png", bbox_inches="tight")

    fig, a = plt.subplots(figsize=(4.8, 3.6))
    a.loglog(ras, [t["nu_avg"] for t in table], "o-", color=BLUE, label=f"This solver ({N}×{N})")
    a.loglog(ras, [DE_VAHL_DAVIS[r]["nu_avg"] for r in ras], "s", mfc="none", ms=9, color=ORANGE, label="de Vahl Davis (1983)")
    a.set_xlabel("Rayleigh number Ra"); a.set_ylabel("Mean Nusselt number, hot wall")
    a.set_title("Heat-transfer validation"); a.grid(which="both", alpha=.4); a.legend(frameon=False)
    fig.tight_layout(); fig.savefig("figures/validation_nusselt.png")
    json.dump({"grid": N, "de_vahl_davis": table, "lid_driven_re100_max_err": round(ghia_err, 4)},
              open("figures/validation.json", "w"), indent=2)
