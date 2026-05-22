"""UMAP scatter + nearest-analogue lookup for the facies cluster tab."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from geochem_agent.cluster.facies import (
    FaciesPipeline,
    ION_COLUMNS,
    _records_to_log_matrix,
)
from geochem_agent.data.bro_ingest import GroundwaterRecord


@dataclass
class Analogue:
    record: GroundwaterRecord
    distance: float


def make_umap_figure(
    records: Sequence[GroundwaterRecord],
    pipeline: FaciesPipeline,
    target: GroundwaterRecord | None = None,
    random_state: int = 0,
) -> matplotlib.figure.Figure:
    """Return a matplotlib figure: UMAP scatter of records, coloured by cluster.

    UMAP is fitted on the PCA-projected scaled features so the projection is
    consistent with the clustering.
    """
    try:
        import umap  # local import: optional heavy dep
    except ImportError as exc:
        raise ImportError(
            "umap-learn is required for the UMAP visualization. "
            "Install with: pip install umap-learn"
        ) from exc

    Xpca = pipeline.transform(records)
    reducer = umap.UMAP(
        n_neighbors=min(15, max(2, len(records) - 1)),
        min_dist=0.1,
        random_state=random_state,
    )
    emb = reducer.fit_transform(Xpca)

    clusters = pipeline.kmeans.predict(Xpca)

    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.get_cmap("tab10")
    for cid in range(pipeline.k):
        mask = clusters == cid
        if not mask.any():
            continue
        ax.scatter(
            emb[mask, 0],
            emb[mask, 1],
            s=30,
            color=cmap(cid),
            alpha=0.75,
            edgecolor="white",
            linewidth=0.5,
            label=f"{cid}: {pipeline.labels[cid]} (n={int(mask.sum())})",
        )

    if target is not None:
        t_emb = reducer.transform(pipeline.transform([target]))
        ax.scatter(
            t_emb[0, 0],
            t_emb[0, 1],
            s=240,
            marker="*",
            color="red",
            edgecolor="black",
            linewidth=1.5,
            label=f"Target: {target.name}",
            zorder=10,
        )

    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title(
        f"Hydrochemical facies in {len(records)} BRO wells "
        f"(silhouette = {pipeline.silhouette:.2f})"
    )
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    return fig


def nearest_analogues(
    target: GroundwaterRecord,
    population: Sequence[GroundwaterRecord],
    pipeline: FaciesPipeline,
    k: int = 3,
) -> list[Analogue]:
    """Return the k nearest wells to `target` in scaled-log ion space."""
    X_pop = _records_to_log_matrix(population, ION_COLUMNS)
    X_pop_s = pipeline.scaler.transform(X_pop)
    X_t = _records_to_log_matrix([target], ION_COLUMNS)
    X_t_s = pipeline.scaler.transform(X_t)[0]

    dists = np.linalg.norm(X_pop_s - X_t_s, axis=1)

    # Drop the target itself if present
    indexed = [
        (i, d)
        for i, (r, d) in enumerate(zip(population, dists))
        if r.well_id != target.well_id
    ]
    indexed.sort(key=lambda t: t[1])
    return [Analogue(record=population[i], distance=float(d)) for i, d in indexed[:k]]
