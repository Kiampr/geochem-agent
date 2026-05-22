"""Train the EquilibriumSurrogate on a TrainingSet."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from geochem_agent.surrogate.model import EquilibriumSurrogate, target_index
from geochem_agent.surrogate.sampler import TARGET_NAMES, TrainingSet

log = logging.getLogger(__name__)


@dataclass
class SurrogateMetrics:
    rmse_per_target: dict[str, float]
    median_rel_err_conc_pct: float
    max_si_error_log_units: float
    n_train: int
    n_val: int
    n_test: int

    def to_dict(self) -> dict:
        return {
            "rmse_per_target": dict(self.rmse_per_target),
            "median_rel_err_conc_pct": self.median_rel_err_conc_pct,
            "max_si_error_log_units": self.max_si_error_log_units,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "n_test": self.n_test,
        }


def train_surrogate(
    dataset: TrainingSet,
    epochs: int = 200,
    batch_size: int = 512,
    lr: float = 2e-3,
    weight_decay: float = 1e-5,
    patience: int = 25,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    device: str | None = None,
    seed: int = 0,
    save_path: str | Path | None = None,
) -> tuple[EquilibriumSurrogate, SurrogateMetrics]:
    """Train the surrogate and return (model, metrics) evaluated on test split."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    n = dataset.inputs.shape[0]
    perm = rng.permutation(n)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    test_idx = perm[:n_test]
    val_idx = perm[n_test : n_test + n_val]
    train_idx = perm[n_test + n_val :]

    X = torch.as_tensor(dataset.inputs, dtype=torch.float32)
    Y = torch.as_tensor(dataset.targets, dtype=torch.float32)

    train_ds = TensorDataset(X[train_idx], Y[train_idx])
    val_ds = TensorDataset(X[val_idx], Y[val_idx])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = EquilibriumSurrogate().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state: dict | None = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        val_loss = 0.0
        n_val_seen = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                val_loss += loss_fn(pred, yb).item() * xb.size(0)
                n_val_seen += xb.size(0)
        val_loss /= max(n_val_seen, 1)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch % 10 == 0:
            log.info("epoch %3d  val_loss=%.5f  best=%.5f", epoch, val_loss, best_val)

        if epochs_no_improve >= patience:
            log.info("Early stopping at epoch %d.", epoch)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    metrics = _evaluate(model, X[test_idx], Y[test_idx], device)
    metrics_full = SurrogateMetrics(
        rmse_per_target=metrics["rmse_per_target"],
        median_rel_err_conc_pct=metrics["median_rel_err_conc_pct"],
        max_si_error_log_units=metrics["max_si_error_log_units"],
        n_train=int(len(train_idx)),
        n_val=int(len(val_idx)),
        n_test=int(len(test_idx)),
    )

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "metrics": metrics_full.to_dict()}, p)

    return model, metrics_full


def _evaluate(model: EquilibriumSurrogate, X: torch.Tensor, Y: torch.Tensor, device: str) -> dict:
    model.eval()
    with torch.no_grad():
        pred = model(X.to(device)).cpu().numpy()
    truth = Y.numpy()
    rmse = {}
    for i, name in enumerate(TARGET_NAMES):
        rmse[name] = float(np.sqrt(np.nanmean((pred[:, i] - truth[:, i]) ** 2)))

    # Median relative error on equilibrium concentrations (in linear space, %)
    conc_targets = ("log10_Ca_eq", "log10_Mg_eq", "log10_HCO3_eq")
    rel_errs: list[float] = []
    for name in conc_targets:
        j = target_index(name)
        p_lin = 10 ** pred[:, j]
        t_lin = 10 ** truth[:, j]
        ok = t_lin > 0
        rel_errs.append(np.median(np.abs(p_lin[ok] - t_lin[ok]) / t_lin[ok]))
    median_rel_err_pct = 100.0 * float(np.median(rel_errs))

    # Max absolute SI error in log units
    si_cols = (target_index("SI_calcite"), target_index("SI_dolomite"))
    si_err = np.nanmax(np.abs(pred[:, si_cols] - truth[:, si_cols]))
    return {
        "rmse_per_target": rmse,
        "median_rel_err_conc_pct": median_rel_err_pct,
        "max_si_error_log_units": float(si_err),
    }


def load_surrogate(path: str | Path, device: str | None = None) -> EquilibriumSurrogate:
    """Re-instantiate the surrogate from a saved checkpoint."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    model = EquilibriumSurrogate().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
