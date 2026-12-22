"""Unit tests for CNN_2D, BrainNetCNN, and ROI seriation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from neuroconnect.cnn import (
    CNNConfig,
    apply_roi_ordering,
    build_brainnet_cnn,
    build_cnn_2d,
    compute_roi_ordering,
    train_cnn_model,
)


class CNNTests(unittest.TestCase):
    def test_roi_ordering_preserves_symmetry(self) -> None:
        rng = np.random.default_rng(0)
        a = rng.normal(size=(12, 16, 16)).astype(np.float32)
        mats = 0.5 * (a + np.swapaxes(a, 1, 2))
        for m in mats:
            np.fill_diagonal(m, 0.0)
        order = compute_roi_ordering(mats)
        self.assertEqual(sorted(order.tolist()), list(range(16)))
        reordered = apply_roi_ordering(mats, order)
        self.assertEqual(reordered.shape, mats.shape)
        np.testing.assert_allclose(reordered, np.swapaxes(reordered, 1, 2), atol=1e-6)

    def test_cnn_2d_and_brainnet_train_and_serialize(self) -> None:
        import tensorflow as tf

        rng = np.random.default_rng(7)
        n_samples, n_rois = 30, 16
        n_edges = n_rois * (n_rois - 1) // 2
        y = np.array([0, 1] * (n_samples // 2))
        features = rng.normal(size=(n_samples, n_edges)).astype(np.float32)
        features[y == 1, :5] += 1.0
        tr, va, te = np.arange(0, 18), np.arange(18, 24), np.arange(24, 30)

        cfg = CNNConfig(
            e2e_filters=4,
            e2n_filters=6,
            n2g_filters=6,
            conv_filters=(4, 8),
            dense_units=8,
            n_members=1,
            epochs=2,
            batch_size=6,
        )
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            results_dir = Path(tmp) / "results"
            models_dir.mkdir()
            results_dir.mkdir()

            for arch, name in (("cnn_2d", "CNN_2D"), ("brainnet", "BrainNetCNN")):
                test_s, val_s = train_cnn_model(
                    tf,
                    arch,
                    features,
                    y,
                    tr,
                    va,
                    te,
                    seed=42,
                    models_dir=models_dir,
                    results_dir=results_dir,
                    cfg=cfg,
                    name=name,
                )
                self.assertEqual(test_s.shape, (len(te),))
                self.assertEqual(val_s.shape, (len(va),))
                self.assertTrue(np.all((test_s >= 0.0) & (test_s <= 1.0)))
                self.assertTrue((results_dir / f"{name}_history.csv").exists())

                saved = models_dir / f"{name}_0.keras"
                self.assertTrue(saved.exists())
                loaded = tf.keras.models.load_model(saved, compile=False)
                sample_in = np.zeros((2, n_rois, n_rois, 1), dtype=np.float32)
                preds = loaded.predict(sample_in, verbose=0)
                self.assertEqual(preds.shape, (2, 1))
                tf.keras.backend.clear_session()

            self.assertTrue((models_dir / "CNN_2D_roi_order.npy").exists())

        # Full 200x200 connectome shape sanity check.
        for model in (build_cnn_2d(tf, 200), build_brainnet_cnn(tf, 200)):
            self.assertEqual(tuple(model.output_shape), (None, 1))
        tf.keras.backend.clear_session()


if __name__ == "__main__":
    unittest.main()
