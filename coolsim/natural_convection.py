"""Buoyancy-driven (natural convection) flow in a 2D square enclosure.

Non-dimensional Boussinesq equations, streamfunction-vorticity-temperature form
(lengths / L, velocities / (alpha/L), time / (L^2/alpha), theta = (T - T_cold)/(T_hot - T_cold)):

    dw/dt + u dw/dx + v dw/dy = Pr lap(w) + Ra Pr dtheta/dx
    dth/dt + u dth/dx + v dth/dy = lap(theta)
    lap(psi) = -w,   u = dpsi/dy,  v = -dpsi/dx

Walls are no-slip. Thermal boundary conditions are given per wall node, so the same
solver handles the classic differentially-heated cavity and a chip on the floor.
"""
from dataclasses import dataclass, field
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ADIABATIC = np.nan   # marker: zero heat flux at this wall node


@dataclass
class ThermalBC:
    """Wall temperatures (theta) per node; NaN means adiabatic. Arrays have length n."""
    left: np.ndarray
    right: np.ndarray
    bottom: np.ndarray
    top: np.ndarray

    @staticmethod
    def differentially_heated(n):
        """de Vahl Davis benchmark: hot left wall, cold right wall, adiabatic top/bottom."""
        a = np.full(n, ADIABATIC)
        return ThermalBC(np.ones(n), np.zeros(n), a.copy(), a.copy())

    @staticmethod
    def chip_on_floor(n, centre=0.5, width=0.2, cold_top=False):
        """Electronics enclosure: a hot chip on the floor, cooled side walls
        (e.g. bonded to heat-sink panels), everything else insulated."""
        x = np.linspace(0, 1, n)
        bottom = np.where(np.abs(x - centre) <= width / 2 + 1e-12, 1.0, ADIABATIC)
        top = np.zeros(n) if cold_top else np.full(n, ADIABATIC)
        return ThermalBC(np.zeros(n), np.zeros(n), bottom, top)


@dataclass
class ConvectionResult:
    ra: float
    pr: float
    n: int
    x: np.ndarray
    psi: np.ndarray
    w: np.ndarray
    theta: np.ndarray
    u: np.ndarray
    v: np.ndarray
    bc: ThermalBC
    iterations: int
    residual: float
    seconds: float

    @property
    def h(self):
        return self.x[1] - self.x[0]

    def wall_heat_flux(self, wall):
        """Local Nusselt number q''L/(k dT) *into the fluid* along a wall (2nd-order one-sided)."""
        t, h = self.theta, self.h
        if wall == "left":   return -(-3 * t[:, 0] + 4 * t[:, 1] - t[:, 2]) / (2 * h)
        if wall == "right":  return -(-3 * t[:, -1] + 4 * t[:, -2] - t[:, -3]) / (2 * h)
        if wall == "bottom": return -(-3 * t[0, :] + 4 * t[1, :] - t[2, :]) / (2 * h)
        if wall == "top":    return -(-3 * t[-1, :] + 4 * t[-2, :] - t[-3, :]) / (2 * h)
        raise ValueError(wall)

    def mean_nusselt(self, wall, mask=None):
        """Average Nusselt over a wall (or over the masked part, e.g. the chip)."""
        q = self.wall_heat_flux(wall)
        x = self.x
        if mask is not None:
            q, x = q[mask], x[mask]
        return float(np.trapezoid(q, x) / (x[-1] - x[0]))

    def total_heat(self, wall, mask=None):
        """Integrated non-dimensional heat into the fluid through a wall: Q/(k dT) per unit depth."""
        q = self.wall_heat_flux(wall); x = self.x
        if mask is not None:
            q, x = q[mask], x[mask]
        return float(np.trapezoid(q, x))


def _poisson_lu(n, h):
    m = n - 2
    T = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(m, m))
    I = sp.identity(m)
    return spla.splu(((sp.kron(I, T) + sp.kron(T, I)) / h**2).tocsc())


def _apply_thermal_bc(t, bc):
    for arr, idx, inner, inner2, axis in ((bc.left, (slice(None), 0), (slice(None), 1), (slice(None), 2), 0),
                                         (bc.right, (slice(None), -1), (slice(None), -2), (slice(None), -3), 0),
                                         (bc.bottom, (0, slice(None)), (1, slice(None)), (2, slice(None)), 1),
                                         (bc.top, (-1, slice(None)), (-2, slice(None)), (-3, slice(None)), 1)):
        fixed = ~np.isnan(arr)
        wall = t[idx]
        # adiabatic: 2nd-order one-sided zero-gradient  T0 = (4 T1 - T2)/3
        wall = np.where(fixed, arr, (4 * t[inner] - t[inner2]) / 3)
        t[idx] = wall
    # corners where a fixed wall meets another fixed wall keep the side-wall value
    for arr, idx in ((bc.left, (slice(None), 0)), (bc.right, (slice(None), -1))):
        fixed = ~np.isnan(arr)
        col = t[idx]; col[fixed] = arr[fixed]; t[idx] = col


def solve_convection(ra=1e5, pr=0.71, n=81, bc=None, tol=1e-5, max_iter=2_000_000,
                     cfl=0.4, init=None, verbose=False):
    h = 1.0 / (n - 1)
    x = np.linspace(0.0, 1.0, n)
    bc = bc or ThermalBC.differentially_heated(n)
    if init is not None:
        psi, w, t = init.psi.copy(), init.w.copy(), init.theta.copy()
    else:
        psi = np.zeros((n, n)); w = np.zeros((n, n)); t = np.zeros((n, n))
    u = np.zeros((n, n)); v = np.zeros((n, n))
    _apply_thermal_bc(t, bc)
    lu = _poisson_lu(n, h)
    dt_diff = 0.2 * h * h / max(pr, 1.0)
    t0 = time.time(); res = np.inf
    for it in range(1, max_iter + 1):
        umax = max(np.abs(u).max(), np.abs(v).max(), 1e-12)
        dt = min(dt_diff, cfl * h / umax)

        w[0, :] = -2 * psi[1, :] / h**2;  w[-1, :] = -2 * psi[-2, :] / h**2
        w[:, 0] = -2 * psi[:, 1] / h**2;  w[:, -1] = -2 * psi[:, -2] / h**2

        uc, vc = u[1:-1, 1:-1], v[1:-1, 1:-1]
        def adv(f):
            return (uc * (f[1:-1, 2:] - f[1:-1, :-2]) + vc * (f[2:, 1:-1] - f[:-2, 1:-1])) / (2 * h)
        def lap(f):
            return (f[1:-1, 2:] + f[1:-1, :-2] + f[2:, 1:-1] + f[:-2, 1:-1] - 4 * f[1:-1, 1:-1]) / h**2
        dTdx = (t[1:-1, 2:] - t[1:-1, :-2]) / (2 * h)
        dw = pr * lap(w) + ra * pr * dTdx - adv(w)
        dT = lap(t) - adv(t)
        w[1:-1, 1:-1] += dt * dw
        t[1:-1, 1:-1] += dt * dT
        _apply_thermal_bc(t, bc)

        psi[1:-1, 1:-1] = lu.solve(-w[1:-1, 1:-1].ravel()).reshape(n - 2, n - 2)
        u[1:-1, 1:-1] = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2 * h)
        v[1:-1, 1:-1] = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2 * h)

        if it % 50 == 0:
            res = max(np.abs(dT).max(), np.abs(dw).max() / max(np.abs(w).max(), 1.0))
            if verbose and it % 20000 == 0:
                print(f"  iter {it:8d}  residual {res:.2e}")
            if res < tol:
                break
    return ConvectionResult(ra, pr, n, x, psi, w, t, u, v, bc, it, res, time.time() - t0)
