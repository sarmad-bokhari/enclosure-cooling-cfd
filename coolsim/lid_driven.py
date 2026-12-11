"""Steady 2D incompressible lid-driven cavity flow.

Streamfunction-vorticity formulation on a uniform N x N grid:
    dw/dt + u dw/dx + v dw/dy = (1/Re) lap(w)      (vorticity transport)
    lap(psi) = -w                                  (streamfunction Poisson)
    u = dpsi/dy,  v = -dpsi/dx

* 2nd-order central differences in space
* explicit Euler pseudo-time marching to steady state
* Poisson equation solved exactly each step with a pre-factorised sparse LU
* Thom's formula for wall vorticity; lid moves at u = 1
"""
from dataclasses import dataclass
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class CavityResult:
    re: float
    n: int
    x: np.ndarray        # grid coordinates (same in y)
    psi: np.ndarray      # streamfunction, indexed [j (y), i (x)]
    w: np.ndarray        # vorticity
    u: np.ndarray
    v: np.ndarray
    iterations: int
    residual: float
    seconds: float

    def centreline_u(self):
        """u(y) along x = 0.5 (interpolated if N is even)."""
        return np.array([np.interp(0.5, self.x, row) for row in self.u])

    def primary_vortex(self):
        """(x, y, psi) of the primary vortex centre (min streamfunction)."""
        j, i = np.unravel_index(np.argmin(self.psi), self.psi.shape)
        return self.x[i], self.x[j], self.psi[j, i]


def _poisson_lu(n, h):
    m = n - 2
    T = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(m, m))
    I = sp.identity(m)
    A = (sp.kron(I, T) + sp.kron(T, I)) / h**2
    return spla.splu(A.tocsc())


def solve_cavity(re=100.0, n=129, tol=1e-6, max_iter=500_000, cfl=0.5, verbose=False):
    h = 1.0 / (n - 1)
    x = np.linspace(0.0, 1.0, n)
    psi = np.zeros((n, n))
    w = np.zeros((n, n))
    u = np.zeros((n, n)); v = np.zeros((n, n)); u[-1, :] = 1.0
    lu = _poisson_lu(n, h)
    dt = min(0.2 * h * h * re, cfl * h)        # diffusive and convective limits
    t0 = time.time()
    res = np.inf
    for it in range(1, max_iter + 1):
        # wall vorticity (Thom)
        w[0, :] = -2 * psi[1, :] / h**2
        w[-1, :] = -2 * psi[-2, :] / h**2 - 2.0 / h
        w[:, 0] = -2 * psi[:, 1] / h**2
        w[:, -1] = -2 * psi[:, -2] / h**2

        wc = w[1:-1, 1:-1]
        lap = (w[1:-1, 2:] + w[1:-1, :-2] + w[2:, 1:-1] + w[:-2, 1:-1] - 4 * wc) / h**2
        adv = (u[1:-1, 1:-1] * (w[1:-1, 2:] - w[1:-1, :-2])
               + v[1:-1, 1:-1] * (w[2:, 1:-1] - w[:-2, 1:-1])) / (2 * h)
        dwdt = lap / re - adv
        w[1:-1, 1:-1] = wc + dt * dwdt

        psi[1:-1, 1:-1] = lu.solve(-w[1:-1, 1:-1].ravel()).reshape(n - 2, n - 2)
        u[1:-1, 1:-1] = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2 * h)
        v[1:-1, 1:-1] = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2 * h)

        res = np.abs(dwdt).max()
        if verbose and it % 5000 == 0:
            print(f"  iter {it:7d}  max|dw/dt| = {res:.2e}")
        if res < tol:
            break
    return CavityResult(re, n, x, psi, w, u, v, it, res, time.time() - t0)
