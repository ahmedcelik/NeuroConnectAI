"""Shared ROI time-series validation and Fisher-z connectivity feature extraction."""

from __future__ import annotations

import numpy as np

from neuroconnect.config import CORR_CLIP, MIN_TIMEPOINTS, ROI_COUNT, STD_EPS


def validate_roi_timeseries(
    timeseries: np.ndarray,
    expected_rois: int = ROI_COUNT,
    min_timepoints: int = MIN_TIMEPOINTS,
    std_eps: float = STD_EPS,
) -> tuple[bool, str | None]:
    """Validate a 2D ROI time-series array of shape (timepoints, n_rois).

    Returns:
        A tuple ``(is_valid, reason)`` where ``reason`` is ``None`` when valid.
    """
    arr = np.asarray(timeseries, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != expected_rois or arr.shape[0] < min_timepoints:
        return False, "invalid shape"
    if not np.isfinite(arr).all() or np.any(arr.std(axis=0) <= std_eps):
        return False, "invalid signal"
    return True, None


def timeseries_to_fisher_z(timeseries: np.ndarray) -> np.ndarray:
    """Compute a zero-diagonal Fisher-z connectivity matrix from ROI time series.

    Args:
        timeseries: 2D array of shape ``(timepoints, n_rois)``.

    Returns:
        Symmetric ``float32`` matrix of shape ``(n_rois, n_rois)`` with zero diagonal.

    Raises:
        ValueError: If the correlation matrix contains non-finite values.
    """
    arr = np.asarray(timeseries, dtype=float)
    corr = np.corrcoef(arr, rowvar=False)
    if not np.isfinite(corr).all():
        raise ValueError("invalid correlation")
    z_matrix = np.arctanh(np.clip(corr, -CORR_CLIP, CORR_CLIP))
    np.fill_diagonal(z_matrix, 0.0)
    return z_matrix.astype(np.float32)


def upper_triangle_indices(n_rois: int = ROI_COUNT) -> tuple[np.ndarray, np.ndarray]:
    """Return strictly upper-triangular (k=1) row/column index pairs."""
    return np.triu_indices(n_rois, k=1)


def extract_upper_triangle(matrices: np.ndarray) -> np.ndarray:
    """Extract upper-triangle connectivity edges from a 2D matrix or 3D batch.

    Args:
        matrices: Array of shape ``(n_rois, n_rois)`` or ``(n_samples, n_rois, n_rois)``.

    Returns:
        1D array of shape ``(n_edges,)`` for a single matrix or 2D array of shape
        ``(n_samples, n_edges)`` for a batch.
    """
    arr = np.asarray(matrices)
    if arr.ndim == 2:
        rows, cols = upper_triangle_indices(arr.shape[0])
        return arr[rows, cols]
    if arr.ndim == 3:
        rows, cols = upper_triangle_indices(arr.shape[1])
        return arr[:, rows, cols]
    raise ValueError(f"Expected 2D or 3D connectivity array, got shape {arr.shape}")


def upper_triangle_to_matrix(
    edges: np.ndarray, n_rois: int | None = None
) -> np.ndarray:
    """Reconstruct symmetric zero-diagonal connectivity matrices from upper-triangle edges.

    Args:
        edges: 1D array of shape ``(n_edges,)`` or 2D batch of shape ``(n_samples, n_edges)``.
        n_rois: Optional ROI count. Inferred from ``n_edges = n_rois * (n_rois - 1) // 2`` when omitted.

    Returns:
        Symmetric ``float32`` array of shape ``(n_rois, n_rois)`` or
        ``(n_samples, n_rois, n_rois)`` with zero diagonal.
    """
    arr = np.asarray(edges, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D edge array, got shape {arr.shape}")

    n_edges = arr.shape[-1]
    if n_rois is None:
        inferred = int(round((1.0 + np.sqrt(1.0 + 8.0 * n_edges)) / 2.0))
        if inferred * (inferred - 1) // 2 != n_edges:
            raise ValueError(f"Edge count {n_edges} does not match any square upper triangle.")
        n_rois = inferred
    elif n_rois * (n_rois - 1) // 2 != n_edges:
        raise ValueError(
            f"Edge count {n_edges} does not match n_rois={n_rois} "
            f"(expected {n_rois * (n_rois - 1) // 2})."
        )

    rows, cols = upper_triangle_indices(n_rois)
    if arr.ndim == 1:
        mat = np.zeros((n_rois, n_rois), dtype=np.float32)
        mat[rows, cols] = arr
        mat[cols, rows] = arr
        return mat

    mats = np.zeros((arr.shape[0], n_rois, n_rois), dtype=np.float32)
    mats[:, rows, cols] = arr
    mats[:, cols, rows] = arr
    return mats

