"""Convert between the non-dimensional solution and real units for air."""
from dataclasses import dataclass

@dataclass
class Air:
    """Air near 40 degC, 1 atm."""
    k: float = 0.0271       # W/m K
    nu: float = 1.70e-5     # m^2/s
    alpha: float = 2.40e-5  # m^2/s
    T_film: float = 313.0   # K, for beta = 1/T (ideal gas)
    g: float = 9.81

    @property
    def pr(self):
        return self.nu / self.alpha

    def rayleigh(self, dT, L):
        return self.g * (1 / self.T_film) * dT * L**3 / (self.nu * self.alpha)

    def delta_T_for(self, ra, L):
        return ra * self.nu * self.alpha * self.T_film / (self.g * L**3)

    def power_per_depth(self, q_nondim, dT):
        """W per metre of enclosure depth, from integrated Q/(k dT)."""
        return q_nondim * self.k * dT
