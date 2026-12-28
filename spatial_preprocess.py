"""Utilities for loading and aligning SVGRN-style spatial simulations.

This module deliberately keeps the on-disk truth format unchanged.  SVGRN
stores each spot's truth as ``target x TF``; the model-facing representation
is a shared ``TF x target`` candidate-edge table.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


@dataclass
class SpatialDataset:
    expression: np.ndarray          # [N, G]
    coordinates: np.ndarray         # [N, 2]
    spot_names: list[str]
    gene_names: list[str]
    tf_indices: np.ndarray          # 0-based indices into gene_names
    edge_index: np.ndarray          # [E, 2], (TF, target)
    spot_truth: np.ndarray          # [N, E], binary truth
    spot_truth_weight: np.ndarray   # [N, E], original non-zero values


def _read_tf_list(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _normalise_gene_names(names: Iterable[object]) -> list[str]:
    return [str(name) for name in names]


def _read_spot_truth(path: Path, gene_to_index: dict[str, int], tf_names: set[str],
                     edge_to_index: dict[tuple[int, int], int], edge_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Read one official ``target x TF`` truth CSV without changing its values."""
    frame = pd.read_csv(path, index_col=0)
    frame.index = _normalise_gene_names(frame.index)
    frame.columns = _normalise_gene_names(frame.columns)
    if frame.index.has_duplicates:
        # The bundled example contains a duplicated all-zero target row.  It
        # is a malformed serialization, not an additional gene.  Only remove
        # duplicates when their complete rows are identical; conflicting
        # duplicate labels must stop the pipeline rather than be merged.
        for target_name, group in frame.groupby(level=0, sort=False):
            if len(group) > 1 and not np.allclose(group.to_numpy(), group.iloc[[0]].to_numpy()):
                raise ValueError(f"Conflicting duplicate truth target {target_name!r}: {path}")
        frame = frame[~frame.index.duplicated(keep="first")]
    binary = np.zeros(edge_count, dtype=np.float32)
    values = np.zeros(edge_count, dtype=np.float32)

    for target_name in frame.index:
        if target_name not in gene_to_index:
            raise ValueError(f"Truth target {target_name!r} is absent from expression genes: {path}")
        target = gene_to_index[target_name]
        for tf_name in frame.columns:
            if tf_name not in tf_names:
                raise ValueError(f"Truth TF {tf_name!r} is absent from TF list: {path}")
            # edge_index uses the global gene index for the TF endpoint.
            tf = gene_to_index[tf_name]
            edge_id = edge_to_index[(tf, target)]
            value = float(frame.loc[target_name, tf_name])
            values[edge_id] = value
            binary[edge_id] = float(value != 0.0)
    return binary, values


def load_svgrn_example(root: str | Path) -> SpatialDataset:
    """Load the bundled SVGRN example and align it to a TF-only edge table."""
    root = Path(root)
    expression_path = root / "expression_loc_cluster_wlayout.csv"
    tf_path = root / "TF_list.txt"
    truth_dir = root / "cell_specific_GRN"

    frame = pd.read_csv(expression_path, index_col=0)
    if not {"x", "y"}.issubset(frame.columns):
        raise ValueError(f"Expected x/y columns in {expression_path}")
    spot_names = [str(x) for x in frame.index]
    coordinates = frame[["x", "y"]].to_numpy(dtype=np.float32)
    expression_frame = frame.drop(columns=["x", "y", "ClusterID"], errors="ignore")
    gene_names = _normalise_gene_names(expression_frame.columns)
    expression = expression_frame.to_numpy(dtype=np.float32)

    gene_to_index = {name: i for i, name in enumerate(gene_names)}
    tf_names = _read_tf_list(tf_path)
    missing = [name for name in tf_names if name not in gene_to_index]
    if missing:
        raise ValueError(f"TFs absent from expression genes: {missing}")
    tf_indices = np.asarray([gene_to_index[name] for name in tf_names], dtype=np.int64)

    edge_index = np.asarray(
        [(tf, target) for tf in tf_indices for target in range(len(gene_names))],
        dtype=np.int64,
    )
    edge_to_index = {tuple(edge): i for i, edge in enumerate(edge_index.tolist())}

    truth_files = {path.stem: path for path in truth_dir.glob("*.csv")}
    missing_truth = [name for name in spot_names if name not in truth_files]
    if missing_truth:
        raise ValueError(f"Missing spot-specific truth files: {missing_truth}")

    binary_rows = []
    value_rows = []
    for spot_name in spot_names:
        binary, values = _read_spot_truth(
            truth_files[spot_name], gene_to_index, set(tf_names), edge_to_index, len(edge_index)
        )
        binary_rows.append(binary)
        value_rows.append(values)

    return SpatialDataset(
        expression=expression,
        coordinates=coordinates,
        spot_names=spot_names,
        gene_names=gene_names,
        tf_indices=tf_indices,
        edge_index=edge_index,
        spot_truth=np.stack(binary_rows),
        spot_truth_weight=np.stack(value_rows),
    )


def train_val_test_spots(num_spots: int, seed: int = 8,
                         train_fraction: float = 0.6,
                         val_fraction: float = 0.2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically split positions; no GRN values are inspected."""
    if num_spots < 3:
        raise ValueError("At least three spots are required for a split")
    if not 0 < train_fraction < 1 or not 0 <= val_fraction < 1:
        raise ValueError("Invalid split fractions")
    if train_fraction + val_fraction >= 1:
        raise ValueError("train_fraction + val_fraction must be smaller than one")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(num_spots)
    train_end = max(1, int(num_spots * train_fraction))
    val_end = max(train_end + 1, int(num_spots * (train_fraction + val_fraction)))
    val_end = min(val_end, num_spots - 1)
    return indices[:train_end], indices[train_end:val_end], indices[val_end:]
