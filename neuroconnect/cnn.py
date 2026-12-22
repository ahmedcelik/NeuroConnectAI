"""Connectivity-aware CNN models: improved 2D CNN (``CNN_2D``) and ``BrainNetCNN``.

The baseline ``CNN`` in ``train.py`` feeds raw unscaled 200x200 matrices into 3x3
convolutions followed by ``GlobalAveragePooling2D`` without class weights or
regularisation, which collapses to predicting the majority class.

This module provides two leakage-safe CNN architectures trained on standardized
symmetric Fisher-z matrices (reconstructed from training-fitted edge features):

* ``CNN_2D``: standard 3x3 ``Conv2D`` blocks with optional training-only hierarchical
  ROI seriation (clustering similar ROIs into contiguous blocks), BatchNorm,
  LeakyReLU, SpatialDropout2D, L2 regularisation, Gaussian input noise, and
  position-preserving downsampling instead of global average pooling.
* ``BrainNetCNN``: Kawahara et al. (2017) Edge-to-Edge (E2E) -> Edge-to-Node (E2N)
  -> Node-to-Graph (N2G) convolutional architecture tailored to brain connectomes,
  which operates along matrix rows/columns and is invariant to ROI ordering.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

from neuroconnect.features import upper_triangle_to_matrix

CNNArch = Literal["cnn_2d", "brainnet"]


@dataclass(frozen=True)
class CNNConfig:
    e2e_filters: int = 16
    e2n_filters: int = 32
    n2g_filters: int = 32
    conv_filters: tuple[int, ...] = (16, 32, 64)
    dense_units: int = 32
    dropout: float = 0.5
    spatial_dropout: float = 0.3
    l2: float = 1e-3
    input_noise: float = 0.2
    learning_rate: float = 5e-4
    n_members: int = 3
    epochs: int = 100
    batch_size: int = 32
    patience: int = 15
    reorder_rois: bool = True


def compute_roi_ordering(train_matrices: np.ndarray) -> np.ndarray:
    """Order ROIs via hierarchical clustering on the training mean connectivity matrix.

    Fitted strictly on training subjects so functionally related ROIs sit in adjacent
    rows/columns for 2D spatial convolutions.
    """
    mean_mat = np.asarray(train_matrices, dtype=np.float64).mean(axis=0)
    n_rois = mean_mat.shape[0]
    if n_rois <= 2:
        return np.arange(n_rois, dtype=int)

    # Use Euclidean distance between ROI connectivity profiles (rows) for stability.
    dists = pdist(mean_mat, metric="euclidean")
    if not np.isfinite(dists).all() or np.all(dists == 0):
        return np.arange(n_rois, dtype=int)
    tree = linkage(dists, method="average", optimal_ordering=False)
    return leaves_list(tree).astype(int)


def apply_roi_ordering(matrices: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Permute both ROI axes of a 3D batch ``(n_samples, n_rois, n_rois)``."""
    order = np.asarray(order, dtype=int)
    return matrices[:, order, :][:, :, order]


def _make_edge_to_edge_layer(tf):
    """Create the BrainNetCNN Edge-to-Edge (cross-shaped) Keras layer.

    Uses direct tensor contractions (``einsum``) instead of ``Conv2D((1, N))`` /
    ``Conv2D((N, 1))``: mathematically identical, much faster on CPU, and avoids
    the TensorFlow 2.21 Windows oneDNN OOM bug on long 1D kernels.
    """

    @tf.keras.utils.register_keras_serializable(package="neuroconnect")
    class EdgeToEdge(tf.keras.layers.Layer):
        """Cross-shaped connectome convolution combining row (1xN) and column (Nx1) filters."""

        def __init__(self, filters: int, l2: float = 1e-3, **kwargs):
            super().__init__(**kwargs)
            self.filters = int(filters)
            self.l2 = float(l2)
            self.row_kernel = None
            self.col_kernel = None

        def build(self, input_shape):
            n_rois = int(input_shape[1])
            c_in = int(input_shape[-1])
            reg = tf.keras.regularizers.l2(self.l2) if self.l2 > 0 else None
            self.row_kernel = self.add_weight(
                name="row_kernel",
                shape=(n_rois, c_in, self.filters),
                initializer="glorot_uniform",
                regularizer=reg,
                trainable=True,
            )
            self.col_kernel = self.add_weight(
                name="col_kernel",
                shape=(n_rois, c_in, self.filters),
                initializer="glorot_uniform",
                regularizer=reg,
                trainable=True,
            )
            super().build(input_shape)

        def call(self, inputs):
            # row_out: (B, N, C), col_out: (B, N, C) -> broadcasts to (B, N, N, C)
            row_out = tf.einsum("bijk,jko->bio", inputs, self.row_kernel)
            col_out = tf.einsum("bijk,iko->bjo", inputs, self.col_kernel)
            return tf.expand_dims(row_out, axis=2) + tf.expand_dims(col_out, axis=1)

        def get_config(self):
            config = super().get_config()
            config.update({"filters": self.filters, "l2": self.l2})
            return config

    return EdgeToEdge


def build_cnn_2d(tf, n_rois: int, cfg: CNNConfig = CNNConfig()):
    """Build an improved standard 2D CNN with position-preserving downsampling."""
    layers = tf.keras.layers
    reg = tf.keras.regularizers.l2(cfg.l2)

    inputs = layers.Input((n_rois, n_rois, 1))
    x = layers.GaussianNoise(cfg.input_noise)(inputs)
    for filters in cfg.conv_filters:
        stride = 2 if int(x.shape[1]) >= 4 else 1
        x = layers.Conv2D(
            filters,
            kernel_size=3,
            strides=stride,
            padding="same",
            use_bias=False,
            kernel_regularizer=reg,
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(negative_slope=0.1)(x)
        x = layers.SpatialDropout2D(cfg.spatial_dropout)(x)

    # Keep coarse spatial layout (~5x5-7x7) instead of collapsing all ROI positions via GAP.
    spatial = int(x.shape[1])
    if spatial > 6:
        pool = max(2, spatial // 5)
        x = layers.MaxPooling2D(pool_size=pool, strides=pool, padding="same")(x)

    x = layers.Flatten()(x)
    x = layers.Dense(cfg.dense_units, use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.1)(x)
    x = layers.Dropout(cfg.dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid", kernel_regularizer=reg)(x)
    return tf.keras.Model(inputs, outputs, name="CNN_2D")


def build_brainnet_cnn(tf, n_rois: int, cfg: CNNConfig = CNNConfig()):
    """Build a BrainNetCNN (E2E -> E2N -> N2G) connectome classifier."""
    layers = tf.keras.layers
    reg = tf.keras.regularizers.l2(cfg.l2)
    EdgeToEdge = _make_edge_to_edge_layer(tf)

    inputs = layers.Input((n_rois, n_rois, 1))
    x = layers.GaussianNoise(cfg.input_noise)(inputs)

    # E2E: Edge-to-Edge cross convolution -> (B, N, N, e2e_filters)
    x = EdgeToEdge(cfg.e2e_filters, l2=cfg.l2, name="e2e")(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.1)(x)
    x = layers.SpatialDropout2D(cfg.spatial_dropout)(x)

    # E2N: Edge-to-Node row projection -> (B, N, e2n_filters)
    x = layers.EinsumDense(
        "bijk,jko->bio",
        output_shape=(n_rois, cfg.e2n_filters),
        kernel_regularizer=reg,
        name="e2n",
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.1)(x)
    x = layers.Dropout(cfg.dropout)(x)

    # N2G: Node-to-Graph projection -> (B, n2g_filters)
    x = layers.EinsumDense(
        "bic,ico->bo",
        output_shape=(cfg.n2g_filters,),
        kernel_regularizer=reg,
        name="n2g",
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.1)(x)
    x = layers.Dropout(cfg.dropout)(x)

    outputs = layers.Dense(1, activation="sigmoid", kernel_regularizer=reg)(x)
    return tf.keras.Model(inputs, outputs, name="BrainNetCNN")


def build_cnn_model(tf, arch: CNNArch, n_rois: int, cfg: CNNConfig = CNNConfig()):
    """Factory returning either ``CNN_2D`` or ``BrainNetCNN``."""
    if arch == "cnn_2d":
        return build_cnn_2d(tf, n_rois, cfg)
    if arch == "brainnet":
        return build_brainnet_cnn(tf, n_rois, cfg)
    raise ValueError(f"Unknown CNN architecture: {arch!r}")


def fit_predict_cnn_ensemble(
    tf,
    arch: CNNArch,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    seed: int,
    cfg: CNNConfig = CNNConfig(),
    models_dir: Path | None = None,
    name: str = "BrainNetCNN",
    history_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Train ``cfg.n_members`` CNN models; return mean ``(val_scores, test_scores)``."""
    n_pos, n_neg = int((y_fit == 1).sum()), int((y_fit == 0).sum())
    class_weight = {0: len(y_fit) / (2 * n_neg), 1: len(y_fit) / (2 * n_pos)}
    n_rois = int(x_fit.shape[1])

    val_scores, test_scores = [], []
    for i in range(cfg.n_members):
        tf.keras.utils.set_random_seed(seed + i)
        model = build_cnn_model(tf, arch, n_rois, cfg)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(cfg.learning_rate),
            loss="binary_crossentropy",
            metrics=[tf.keras.metrics.AUC(name="auc")],
        )
        history = model.fit(
            x_fit,
            y_fit,
            validation_data=(x_val, y_val),
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            class_weight=class_weight,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_auc",
                    mode="max",
                    patience=cfg.patience,
                    restore_best_weights=True,
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5
                ),
            ],
            verbose=0,
        )
        if i == 0 and history_path is not None:
            pd.DataFrame(history.history).to_csv(history_path, index=False)
        if models_dir is not None:
            model.save(models_dir / f"{name}_{i}.keras")
        val_scores.append(model.predict(x_val, verbose=0).ravel())
        test_scores.append(model.predict(x_test, verbose=0).ravel())
        tf.keras.backend.clear_session()

    return np.mean(val_scores, axis=0), np.mean(test_scores, axis=0)


def prepare_cnn_inputs(
    edge_features: np.ndarray,
    tr: np.ndarray,
    arch: CNNArch,
    reorder_rois: bool = True,
    aug_edges: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Reconstruct symmetric matrices and optionally reorder ROIs using training data only.

    Returns:
        ``(matrices_4d, aug_matrices_4d, roi_order)`` with trailing channel dim ``1``.
    """
    mats = upper_triangle_to_matrix(edge_features)
    aug_mats = upper_triangle_to_matrix(aug_edges) if aug_edges is not None else None
    roi_order = None

    if arch == "cnn_2d" and reorder_rois:
        roi_order = compute_roi_ordering(mats[tr])
        mats = apply_roi_ordering(mats, roi_order)
        if aug_mats is not None:
            aug_mats = apply_roi_ordering(aug_mats, roi_order)

    mats_4d = mats[..., None]
    aug_4d = aug_mats[..., None] if aug_mats is not None else None
    return mats_4d, aug_4d, roi_order


def train_cnn_model(
    tf,
    arch: CNNArch,
    features: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    te: np.ndarray,
    seed: int,
    models_dir: Path,
    results_dir: Path,
    cfg: CNNConfig = CNNConfig(),
    name: str | None = None,
    aug: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Prepare matrices on the training split, train CNN ensemble, return ``(test, val)``."""
    model_name = name or ("CNN_2D" if arch == "cnn_2d" else "BrainNetCNN")
    aug_edges = aug[0] if aug is not None else None
    mats, aug_mats, roi_order = prepare_cnn_inputs(
        features, tr, arch=arch, reorder_rois=cfg.reorder_rois, aug_edges=aug_edges
    )
    if roi_order is not None:
        np.save(models_dir / f"{model_name}_roi_order.npy", roi_order)

    x_fit, y_fit = mats[tr], y[tr]
    if aug is not None and aug_mats is not None:
        x_fit = np.concatenate([x_fit, aug_mats], axis=0)
        y_fit = np.concatenate([y_fit, aug[1]])

    val_scores, test_scores = fit_predict_cnn_ensemble(
        tf,
        arch,
        x_fit,
        y_fit,
        mats[va],
        y[va],
        mats[te],
        seed,
        cfg,
        models_dir=models_dir,
        name=model_name,
        history_path=results_dir / f"{model_name}_history.csv",
    )
    return test_scores, val_scores


def run_cnn_explainability(
    dataset_path: Path,
    models_dir: Path,
    viz_dir: Path,
    model_name: str = "BrainNetCNN",
    top_k: int = 20,
    prefix: str = "cnn_",
) -> pd.DataFrame:
    """Compute validation-set gradient x input edge attribution for a saved CNN ensemble."""
    import joblib
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tensorflow as tf

    from neuroconnect.config import ensure_dirs
    from neuroconnect.features import extract_upper_triangle, upper_triangle_indices

    ensure_dirs(viz_dir)
    # Register EdgeToEdge before loading saved BrainNetCNN models.
    _make_edge_to_edge_layer(tf)

    model_paths = sorted(models_dir.glob(f"{model_name}_*.keras"))
    if not model_paths:
        raise FileNotFoundError(f"No saved models matching {model_name}_*.keras in {models_dir}.")

    data = np.load(dataset_path)
    X = data["X"]
    va = data["val"]
    n_rois = X.shape[1]
    row_idx, col_idx = upper_triangle_indices(n_rois)

    scaler = joblib.load(models_dir / "scaler.joblib")
    val_edges = scaler.transform(extract_upper_triangle(X[va])).astype(np.float32)
    val_mats = upper_triangle_to_matrix(val_edges, n_rois=n_rois)[..., None]

    attr_accum = np.zeros((n_rois, n_rois), dtype=np.float64)
    for mp in model_paths:
        model = tf.keras.models.load_model(mp, compile=False)
        tensor = tf.convert_to_tensor(val_mats)
        with tf.GradientTape() as tape:
            tape.watch(tensor)
            scores = model(tensor, training=False)
        grads = tape.gradient(scores, tensor).numpy()
        attr = np.mean(np.abs(grads * val_mats), axis=0)[..., 0]
        # Symmetrize attribution across (i, j) and (j, i).
        attr_accum += 0.5 * (attr + attr.T)
        tf.keras.backend.clear_session()

    attr_mean = attr_accum / len(model_paths)
    importance = attr_mean[row_idx, col_idx]
    top_idx = np.argsort(importance)[-top_k:][::-1]
    edges = pd.DataFrame(
        {
            "roi_a": row_idx[top_idx] + 1,
            "roi_b": col_idx[top_idx] + 1,
            "importance": importance[top_idx],
        }
    )
    edges.to_csv(viz_dir / f"{prefix}important_edges.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 7))
    labels = [f"{a}–{b}" for a, b in zip(edges["roi_a"], edges["roi_b"])][::-1]
    ax.barh(labels, edges["importance"][::-1])
    ax.set(
        xlabel="Mean absolute gradient × input",
        title=f"{model_name} attribution — validation set",
    )
    fig.tight_layout()
    fig.savefig(viz_dir / f"{prefix}importance.png", dpi=160)
    plt.close(fig)
    return edges

