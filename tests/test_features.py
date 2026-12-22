"""Unit tests for NeuroConnectAI shared feature extraction and CLI."""

from __future__ import annotations

import unittest

import numpy as np

from neuroconnect.cli import build_parser
from neuroconnect.config import ROI_COUNT
from neuroconnect.features import (
    extract_upper_triangle,
    timeseries_to_fisher_z,
    upper_triangle_to_matrix,
    validate_roi_timeseries,
)


class TestFeatureExtraction(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(42)
        self.valid_ts = self.rng.normal(size=(120, ROI_COUNT))

    def test_validate_accepts_valid_timeseries(self) -> None:
        ok, reason = validate_roi_timeseries(self.valid_ts)
        self.assertTrue(ok)
        self.assertIsNone(reason)

    def test_validate_rejects_short_timeseries(self) -> None:
        short_ts = self.rng.normal(size=(10, ROI_COUNT))
        ok, reason = validate_roi_timeseries(short_ts)
        self.assertFalse(ok)
        self.assertEqual(reason, "invalid shape")

    def test_validate_rejects_wrong_roi_count(self) -> None:
        wrong_rois = self.rng.normal(size=(60, 100))
        ok, reason = validate_roi_timeseries(wrong_rois)
        self.assertFalse(ok)
        self.assertEqual(reason, "invalid shape")

    def test_validate_rejects_constant_roi(self) -> None:
        bad_ts = self.valid_ts.copy()
        bad_ts[:, 5] = 1.0
        ok, reason = validate_roi_timeseries(bad_ts)
        self.assertFalse(ok)
        self.assertEqual(reason, "invalid signal")

    def test_validate_rejects_nan(self) -> None:
        bad_ts = self.valid_ts.copy()
        bad_ts[0, 0] = np.nan
        ok, reason = validate_roi_timeseries(bad_ts)
        self.assertFalse(ok)
        self.assertEqual(reason, "invalid signal")

    def test_timeseries_to_fisher_z_properties(self) -> None:
        z = timeseries_to_fisher_z(self.valid_ts)
        self.assertEqual(z.shape, (ROI_COUNT, ROI_COUNT))
        self.assertEqual(z.dtype, np.float32)
        self.assertTrue(np.isfinite(z).all())
        self.assertTrue(np.allclose(z, z.T, atol=1e-6))
        self.assertTrue(np.all(np.diag(z) == 0.0))

    def test_extract_upper_triangle_single_and_batch(self) -> None:
        z = timeseries_to_fisher_z(self.valid_ts)
        expected_edges = ROI_COUNT * (ROI_COUNT - 1) // 2

        vec = extract_upper_triangle(z)
        self.assertEqual(vec.shape, (expected_edges,))

        batch = extract_upper_triangle(np.stack([z, z]))
        self.assertEqual(batch.shape, (2, expected_edges))

    def test_upper_triangle_to_matrix_roundtrip(self) -> None:
        z = timeseries_to_fisher_z(self.valid_ts)
        vec = extract_upper_triangle(z)
        reconstructed = upper_triangle_to_matrix(vec)
        self.assertEqual(reconstructed.shape, z.shape)
        self.assertTrue(np.allclose(reconstructed, z, atol=1e-6))

        batch_z = np.stack([z, -z])
        batch_rec = upper_triangle_to_matrix(extract_upper_triangle(batch_z))
        self.assertEqual(batch_rec.shape, batch_z.shape)
        self.assertTrue(np.allclose(batch_rec, batch_z, atol=1e-6))


class TestCLIParser(unittest.TestCase):
    def test_subcommands_parse(self) -> None:
        parser = build_parser()
        for cmd in (
            ["download"],
            ["prepare"],
            ["augment"],
            ["train", "--epochs", "5"],
            ["cv", "--models", "CNN_2D", "BrainNetCNN"],
            ["evaluate", "--bootstrap", "100"],
            ["site-test"],
            ["visualize", "--top-k", "10"],
            ["cnn-explain", "--top-k", "10"],
            ["run-all"],
        ):
            args = parser.parse_args(cmd)
            self.assertEqual(args.command, cmd[0])


if __name__ == "__main__":
    unittest.main()
