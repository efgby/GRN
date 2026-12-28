"""Small, dependency-light spatial context construction utilities."""

from __future__ import annotations

import numpy as np
import torch


def normalize_coordinates(coordinates: np.ndarray) -> np.ndarray:
    coordinates = np.asarray(coordinates, dtype=np.float32)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("coordinates must have shape [N, 2]")
    lo = coordinates.min(axis=0)
    hi = coordinates.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return (coordinates - lo) / span


def knn_rbf_context(expression: np.ndarray, coordinates: np.ndarray, k: int = 5,
                    sigma: float | None = None) -> np.ndarray:
    """Return a weighted local expression context for every spot.

    The center spot is included in the neighborhood.  The output has the same
    feature dimension as the input expression and is deliberately computed on
    CPU before being transferred to the model.
    """
    expression = np.asarray(expression, dtype=np.float32)
    coords = normalize_coordinates(coordinates)
    if expression.ndim != 2 or expression.shape[0] != coords.shape[0]:
        raise ValueError("expression must have shape [N, G] matching coordinates")
    n = expression.shape[0]
    if n == 0:
        return expression.copy()
    k = max(1, min(int(k), n))

    delta = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=-1))
    neighbor_ids = np.argsort(distances, axis=1)[:, :k]
    local_distances = np.take_along_axis(distances, neighbor_ids, axis=1)

    if sigma is None:
        nonzero = local_distances[local_distances > 0]
        sigma = float(np.median(nonzero)) if nonzero.size else 1.0
    sigma = max(float(sigma), 1e-6)
    weights = np.exp(-(local_distances ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    neighbor_expression = expression[neighbor_ids]
    return np.einsum("nk,nkg->ng", weights, neighbor_expression).astype(np.float32)


def context_tensor(expression: np.ndarray, coordinates: np.ndarray, k: int = 5,
                   sigma: float | None = None, device: torch.device | None = None) -> torch.Tensor:
    context = knn_rbf_context(expression, coordinates, k=k, sigma=sigma)
    tensor = torch.from_numpy(context)
    return tensor if device is None else tensor.to(device)
