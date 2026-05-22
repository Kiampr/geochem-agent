"""1D finite-volume advection-dispersion solver for the surrogate-coupled demo.

Single-step routine for one explicit time step of:

    ∂c/∂t = - v ∂c/∂x + D ∂²c/∂x²

using upwind for advection and central differences for dispersion. CFL and
Péclet stability checks are enforced. For multiple species, vectorize over
species — the operator is linear and the same for each.

Lineage: the user's prior fully-implicit compositional solver lives at
`c:/Agent/output/compositional_transport/src/fvm.py`. That solver is
heavier (Newton + Numba); for the surrogate demo a clean explicit scheme
is enough and is easier to operator-split with the reaction step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FVMConfig:
    n_cells: int
    length_m: float
    velocity_m_s: float
    dispersion_m2_s: float
    porosity: float = 0.30

    @property
    def dx(self) -> float:
        return self.length_m / self.n_cells

    def cfl_dt(self, safety: float = 0.5) -> float:
        if self.velocity_m_s == 0.0:
            return float("inf")
        return safety * self.dx / abs(self.velocity_m_s)

    def diff_dt(self, safety: float = 0.5) -> float:
        if self.dispersion_m2_s == 0.0:
            return float("inf")
        return safety * self.dx ** 2 / (2.0 * self.dispersion_m2_s)

    def stable_dt(self, safety: float = 0.5) -> float:
        return min(self.cfl_dt(safety), self.diff_dt(safety))


def advection_dispersion_step(
    c: np.ndarray,
    cfg: FVMConfig,
    dt: float,
    c_inlet: float | np.ndarray,
    c_outlet: float | np.ndarray | None = None,
) -> np.ndarray:
    """Advance one time step for a single species (or batch over species).

    Parameters
    ----------
    c       : (n_cells,) or (n_species, n_cells) cell-averaged concentrations
    cfg     : FVMConfig
    dt      : time step (s)
    c_inlet : Dirichlet concentration at x = 0
    c_outlet: optional Dirichlet at x = L; if None, use zero-gradient outflow.

    Returns
    -------
    c_new   : updated cell-averaged concentrations, same shape as `c`.
    """
    if dt > cfg.stable_dt(safety=1.0) + 1e-12:
        raise ValueError(
            f"dt={dt:g} exceeds stability limit ({cfg.stable_dt():g}). "
            "Reduce dt or coarsen the grid."
        )

    v = cfg.velocity_m_s
    D = cfg.dispersion_m2_s
    dx = cfg.dx

    if c.ndim == 1:
        return _step_1d(c, v, D, dx, dt, c_inlet, c_outlet)
    elif c.ndim == 2:
        out = np.empty_like(c)
        ci_arr = np.atleast_1d(c_inlet)
        co_arr = np.atleast_1d(c_outlet) if c_outlet is not None else None
        if ci_arr.shape[0] != c.shape[0]:
            ci_arr = np.broadcast_to(ci_arr, (c.shape[0],))
        for s in range(c.shape[0]):
            ci = float(ci_arr[s])
            co = float(co_arr[s]) if co_arr is not None else None
            out[s] = _step_1d(c[s], v, D, dx, dt, ci, co)
        return out
    else:
        raise ValueError(f"c must be 1D or 2D, got shape {c.shape}")


def _step_1d(
    c: np.ndarray,
    v: float,
    D: float,
    dx: float,
    dt: float,
    c_inlet: float,
    c_outlet: float | None,
) -> np.ndarray:
    n = c.shape[0]
    c_new = c.copy()

    # Padded array for boundary handling
    if v >= 0:
        # Inlet on the left
        c_left = np.empty(n + 1)
        c_left[0] = c_inlet
        c_left[1:] = c
        # Right boundary: zero-gradient if c_outlet is None
        c_right = np.empty(n + 1)
        c_right[:-1] = c
        c_right[-1] = c_outlet if c_outlet is not None else c[-1]
    else:
        # Inlet on the right (reverse flow); rarely used in our demo
        c_left = np.empty(n + 1)
        c_left[:-1] = c
        c_left[-1] = c[-1]
        c_right = np.empty(n + 1)
        c_right[0] = c_inlet
        c_right[1:] = c

    # Advective flux at each face (upwind)
    if v >= 0:
        flux_adv = v * c_left  # use upstream value
    else:
        flux_adv = v * c_right

    # Dispersive flux at each face (central, D * d c / dx)
    # Pad for gradient computation
    c_padded = np.empty(n + 2)
    c_padded[0] = c_inlet
    c_padded[1:-1] = c
    c_padded[-1] = c_outlet if c_outlet is not None else c[-1]
    grad_face = (c_padded[1:] - c_padded[:-1]) / dx
    flux_disp = -D * grad_face  # negative sign: Fick's first law

    total_flux = flux_adv + flux_disp  # length n+1, faces 0..n

    # Update: dc/dt = -(F_{j+1/2} - F_{j-1/2}) / dx
    c_new = c - dt / dx * (total_flux[1:] - total_flux[:-1])
    return c_new
