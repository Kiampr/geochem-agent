"""Hydrochemical facies clustering.

Pipeline: log-transform major-ion concentrations → standard-scale → PCA
(retain ~95% variance) → KMeans with k chosen by silhouette score within
[3, 7]. Cluster centroids are inspected and assigned a Stuyfzand-style label.

The fitted pipeline is picklable via joblib so the dashboard can reload it
without re-fitting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from geochem_agent.data.bro_ingest import GroundwaterRecord

ION_COLUMNS: tuple[str, ...] = (
    "Ca_mg_L",
    "Mg_mg_L",
    "Na_mg_L",
    "K_mg_L",
    "Fe_mg_L",
    "Mn_mg_L",
    "HCO3_mg_L",
    "SO4_mg_L",
    "Cl_mg_L",
    "NO3_mg_L",
)

# Floor concentrations to avoid log(0). 0.001 mg/L is below most detection limits.
_LOG_FLOOR = 1e-3


@dataclass
class FaciesPipeline:
    """A fitted facies-clustering pipeline."""

    scaler: StandardScaler
    pca: PCA
    kmeans: KMeans
    labels: tuple[str, ...]  # human-readable label per cluster_id
    silhouette: float
    feature_names: tuple[str, ...] = ION_COLUMNS

    @property
    def k(self) -> int:
        return self.kmeans.n_clusters

    def transform(self, records: Sequence[GroundwaterRecord]) -> np.ndarray:
        """Return PCA-space coordinates for records."""
        X = _records_to_log_matrix(records, self.feature_names)
        return self.pca.transform(self.scaler.transform(X))

    def predict(self, records: Sequence[GroundwaterRecord]) -> np.ndarray:
        return self.kmeans.predict(self.transform(records))

    def label_for(self, record: GroundwaterRecord) -> str:
        cluster_id = int(self.predict([record])[0])
        return self.labels[cluster_id]

    def save(self, path: str | Path) -> None:
        joblib.dump(self, Path(path))

    @classmethod
    def load(cls, path: str | Path) -> "FaciesPipeline":
        return joblib.load(Path(path))


def fit_facies_pipeline(
    records: Sequence[GroundwaterRecord],
    k_range: tuple[int, int] = (3, 7),
    random_state: int = 0,
) -> FaciesPipeline:
    """Fit the PCA + KMeans pipeline and label clusters Stuyfzand-style."""
    X = _records_to_log_matrix(records, ION_COLUMNS)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    pca = PCA(n_components=0.95, random_state=random_state).fit(Xs)
    Xp = pca.transform(Xs)

    best_k: int | None = None
    best_score = -math.inf
    best_kmeans: KMeans | None = None
    for k in range(k_range[0], k_range[1] + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(Xp)
        if k == 1:
            continue
        score = silhouette_score(Xp, km.labels_)
        if score > best_score:
            best_score = score
            best_k = k
            best_kmeans = km

    assert best_kmeans is not None and best_k is not None  # k_range guarantees k >= 2

    labels = _label_clusters(records, best_kmeans, scaler, pca)
    return FaciesPipeline(
        scaler=scaler,
        pca=pca,
        kmeans=best_kmeans,
        labels=labels,
        silhouette=float(best_score),
    )


def classify_well(record: GroundwaterRecord, pipeline: FaciesPipeline) -> dict:
    """Return cluster id, label, and distance to centroid (in PCA space)."""
    coords = pipeline.transform([record])[0]
    cluster_id = int(pipeline.kmeans.predict(coords.reshape(1, -1))[0])
    centroid = pipeline.kmeans.cluster_centers_[cluster_id]
    distance = float(np.linalg.norm(coords - centroid))
    return {
        "cluster_id": cluster_id,
        "label": pipeline.labels[cluster_id],
        "distance_to_centroid": distance,
        "pca_coords": coords.tolist(),
    }


# ---------------------------------------------------------------------------
# Cluster labelling
# ---------------------------------------------------------------------------

def _label_clusters(
    records: Sequence[GroundwaterRecord],
    kmeans: KMeans,
    scaler: StandardScaler,
    pca: PCA,
) -> tuple[str, ...]:
    """Assign a Stuyfzand-style human label to each cluster.

    Heuristics (mean centroid ion concentrations in mg/L):
      * Cl > 1000 → 'Saline intrusion'
      * Cl > 250 → 'Brackish'
      * NO3 > 25 and O2 > 2 → 'Agricultural / oxic'
      * Fe > 2 and SO4 < 25 → 'Reduced anoxic (Fe-rich)'
      * Ca > 70 and HCO3 > 200 and Cl < 100 → 'Fresh calcareous (Ca-HCO3)'
      * fallback → 'Mixed fresh'
    """
    X = _records_to_log_matrix(records, ION_COLUMNS)
    pca_coords = pca.transform(scaler.transform(X))
    labels_arr = kmeans.labels_
    k = kmeans.n_clusters

    out: list[str] = []
    for cid in range(k):
        mask = labels_arr == cid
        if not mask.any():
            out.append(f"Cluster {cid}")
            continue
        cluster_records = [r for r, m in zip(records, mask) if m]
        means = {ion: _mean(cluster_records, ion) for ion in ION_COLUMNS}
        out.append(_stuyfzand_label(means, cluster_records))
    # Make labels unique by appending an index if duplicates exist
    seen: dict[str, int] = {}
    unique: list[str] = []
    for lbl in out:
        if lbl in seen:
            seen[lbl] += 1
            unique.append(f"{lbl} #{seen[lbl]}")
        else:
            seen[lbl] = 1
            unique.append(lbl)
    return tuple(unique)


def _stuyfzand_label(means: dict[str, float], records: Sequence[GroundwaterRecord]) -> str:
    cl = means["Cl_mg_L"]
    no3 = means["NO3_mg_L"]
    fe = means["Fe_mg_L"]
    so4 = means["SO4_mg_L"]
    ca = means["Ca_mg_L"]
    hco3 = means["HCO3_mg_L"]
    o2_vals = [r.O2_mg_L for r in records if r.O2_mg_L is not None]
    o2 = sum(o2_vals) / len(o2_vals) if o2_vals else 0.0

    if cl > 1000:
        return "Saline intrusion"
    if cl > 250:
        return "Brackish coastal"
    if no3 > 25 and o2 > 2:
        return "Agricultural / oxic"
    if fe > 2 and so4 < 25:
        return "Reduced anoxic (Fe-rich)"
    if ca > 70 and hco3 > 200 and cl < 100:
        return "Fresh calcareous (Ca-HCO3)"
    return "Mixed fresh"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _records_to_log_matrix(
    records: Sequence[GroundwaterRecord], cols: Sequence[str]
) -> np.ndarray:
    """Return log10(max(c, floor)) for each record × column."""
    arr = np.array(
        [[max(getattr(r, c), _LOG_FLOOR) for c in cols] for r in records],
        dtype=float,
    )
    return np.log10(arr)


def _mean(records: Sequence[GroundwaterRecord], attr: str) -> float:
    vals = [getattr(r, attr) for r in records]
    return sum(vals) / len(vals) if vals else 0.0
