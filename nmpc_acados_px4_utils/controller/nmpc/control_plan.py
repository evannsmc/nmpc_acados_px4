"""The latest NMPC solution, played back by elapsed time."""

import numpy as np


class ControlPlan:
    """Input sequence u[i], valid from t0 + i * dt to t0 + (i + 1) * dt.

    t0 is when the state that the plan starts from was read, not when the solver
    finished. A solve that takes long thus skips the part of the plan that has
    already passed, and until the next plan arrives this one is continued.
    """

    def __init__(self, t0: float, u: np.ndarray, dt: float):
        self.t0, self.u, self.dt = t0, u, dt

    def index(self, t: float) -> int:
        """The stage for time t; the last one if the plan has run out."""
        return min(max(int((t - self.t0) / self.dt), 0), len(self.u) - 1)
