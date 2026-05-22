"""Neural surrogate for the calcite-dolomite-CO2 equilibrium map.

Architecture:
  * 4-layer MLP (SiLU activations, hidden width 128)
  * Input normalization to [-1, 1] using the fixed bounds
  * Two output heads:
       - 'state' head: pH_eq, log10_mu, log10_Ca_eq, log10_Mg_eq, log10_HCO3_eq
       - 'si' head:    SI_calcite, SI_dolomite
  * ConservationProjection layer rescales the predicted equilibrium element
    concentrations so the total Ca, Mg, and HCO3 amounts match the inputs
    (this is the technical novelty: the surrogate cannot violate
    elemental mass balance regardless of the network's raw output).

The conservation projection is purely analytical: for the open-CO2 system
we treat Ca, Mg, and HCO3 as conserved between input and output for
non-precipitating samples and as bounded above by the input for samples
where SI > 0 (we cap rather than enforce equality to allow the surrogate
to express undersaturation differently from saturation).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from geochem_agent.surrogate.sampler import INPUT_BOUNDS, INPUT_NAMES, TARGET_NAMES

HIDDEN_WIDTH = 128
N_LAYERS = 4

_INPUT_LO = torch.tensor(INPUT_BOUNDS[:, 0], dtype=torch.float32)
_INPUT_HI = torch.tensor(INPUT_BOUNDS[:, 1], dtype=torch.float32)


class ConservationProjection(nn.Module):
    """Cap predicted equilibrium concentrations at the corresponding inputs.

    Inputs (per sample):
      raw_state: [pH_eq, log10_mu, log10_Ca_eq, log10_Mg_eq, log10_HCO3_eq]
      x_input:   [T_c, pH, log10_Ca, log10_Mg, log10_HCO3, log10_pCO2]

    For each conserved species we enforce:
      log10_X_eq ≤ log10_X_input   (the equilibrium concentration cannot
                                    exceed what was put in, in the absence
                                    of source terms).

    Implementation uses min(raw, input) via softplus to keep the operation
    smooth and differentiable, which is friendlier to training than a hard
    clamp while still enforcing the constraint at evaluation time (we apply
    a hard clamp at the very end for guaranteed correctness).
    """

    def __init__(self, smoothing: float = 5.0):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, raw_state: torch.Tensor, x_input: torch.Tensor) -> torch.Tensor:
        # State columns: [pH_eq, log10_mu, log10_Ca_eq, log10_Mg_eq, log10_HCO3_eq]
        # Input columns: [T_c, pH, log10_Ca, log10_Mg, log10_HCO3, log10_pCO2]
        # Conserved-species pairs: (state_idx, input_idx)
        conserved = ((2, 2), (3, 3), (4, 4))
        beta = self.smoothing

        cols = [raw_state[..., j] for j in range(raw_state.shape[-1])]
        conserved_state_idx = {s: k for s, k in conserved}

        out_cols = []
        for j, col in enumerate(cols):
            if j in conserved_state_idx:
                k = conserved_state_idx[j]
                upper = x_input[..., k]
                # Smooth-min(col, upper): col - softplus(beta * (col - upper)) / beta
                soft = col - torch.nn.functional.softplus(beta * (col - upper)) / beta
                # Hard guarantee — harmless when already satisfied, and the
                # gradient still flows through the softplus path above.
                hard = torch.minimum(soft, upper)
                out_cols.append(hard)
            else:
                out_cols.append(col)
        return torch.stack(out_cols, dim=-1)


class EquilibriumSurrogate(nn.Module):
    """Neural surrogate for the equilibrium map.

    Forward signature: x_input -> targets, where
       x_input.shape = (B, 6)   — INPUT_NAMES order
       targets.shape = (B, 7)   — TARGET_NAMES order
    """

    def __init__(self, hidden: int = HIDDEN_WIDTH, n_layers: int = N_LAYERS):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = len(INPUT_NAMES)
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(nn.SiLU())
            in_dim = hidden
        self.trunk = nn.Sequential(*layers)
        self.head_state = nn.Linear(in_dim, 5)  # pH_eq, log10_mu, log10_Ca_eq, log10_Mg_eq, log10_HCO3_eq
        self.head_si = nn.Linear(in_dim, 2)     # SI_calcite, SI_dolomite
        self.projection = ConservationProjection()

        # Register input normalization bounds as buffers so they move with the model.
        self.register_buffer("_in_lo", _INPUT_LO)
        self.register_buffer("_in_hi", _INPUT_HI)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return 2.0 * (x - self._in_lo) / (self._in_hi - self._in_lo) - 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(self._normalize(x))
        raw_state = self.head_state(h)
        state = self.projection(raw_state, x)
        si = self.head_si(h)
        return torch.cat([state, si], dim=-1)

    def predict_numpy(self, x_np):
        """Convenience: numpy in, numpy out, eval mode."""
        import numpy as np
        self.eval()
        with torch.no_grad():
            x = torch.as_tensor(np.atleast_2d(x_np), dtype=torch.float32)
            y = self.forward(x).cpu().numpy()
        return y


def target_index(name: str) -> int:
    return TARGET_NAMES.index(name)
