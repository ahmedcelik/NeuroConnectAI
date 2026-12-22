"""Unit tests for leakage-safe nested-CV Linear SVM (SVM_v2) and overfitting safeguards."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from neuroconnect.cli import build_parser
from neuroconnect.svm import (
    LeakageSafeLinearSVM,
    SVMv2Config,
    _fit_primal_linear_svm,
    train_svm_v2,
)


class TestSVMv2(unittest.TestCase):
    def _make_hdlss_data(self, n: int = 160, p: int = 600, seed: int = 0):
        rng = np.random.default_rng(seed)
        y = np.array([0] * (n // 2) + [1] * (n - n // 2))
        rng.shuffle(y)
        X = rng.normal(size=(n, p))
        planted = [7, 29, 63, 111, 175]
        for idx in planted:
            X[:, idx] += 0.9 * (2 * y - 1)
        return X, y, planted

    def test_primal_gram_matches_sklearn_linear_svc(self) -> None:
        X, y, _ = self._make_hdlss_data(n=120, p=400, seed=1)
        sc = StandardScaler().fit(X[:90])
        X_tr = sc.transform(X[:90])
        X_te = sc.transform(X[90:])

        w, b, sv_ratio = _fit_primal_linear_svm(X_tr, y[:90], C=1e-3, class_weight="balanced", seed=42)
        ref = SVC(kernel="linear", C=1e-3, class_weight="balanced", random_state=42).fit(X_tr, y[:90])

        np.testing.assert_allclose(X_tr @ w + b, ref.decision_function(X_tr), atol=1e-5)
        np.testing.assert_allclose(X_te @ w + b, ref.decision_function(X_te), atol=1e-5)
        self.assertAlmostEqual(sv_ratio, len(ref.support_) / len(X_tr), places=6)

    def test_zero_leakage_from_val_and_test(self) -> None:
        X, y, _ = self._make_hdlss_data(n=140, p=300, seed=2)
        tr = np.arange(0, 100)
        va = np.arange(100, 120)
        te = np.arange(120, 140)

        X_corrupted = X.copy()
        X_corrupted[va] += 1e5
        X_corrupted[te] -= 1e5

        cfg = SVMv2Config(c_grid=(1e-4, 1e-3, 1e-2), inner_splits=4, seed=42)
        _, _, m_clean = train_svm_v2(X, y, tr, va, te, seed=42, cfg=cfg)
        _, _, m_corrupt = train_svm_v2(X_corrupted, y, tr, va, te, seed=42, cfg=cfg)

        self.assertEqual(m_clean.best_C_, m_corrupt.best_C_)
        np.testing.assert_array_equal(m_clean.coef_, m_corrupt.coef_)
        self.assertEqual(m_clean.intercept_, m_corrupt.intercept_)
        self.assertEqual(m_clean.platt_slope_, m_corrupt.platt_slope_)
        self.assertEqual(m_clean.platt_intercept_, m_corrupt.platt_intercept_)
        np.testing.assert_array_equal(m_clean.haufe_patterns_, m_corrupt.haufe_patterns_)

    def test_platt_calibration_is_monotonic_and_preserves_auc(self) -> None:
        X, y, _ = self._make_hdlss_data(n=160, p=400, seed=3)
        m = LeakageSafeLinearSVM(c_grid=(1e-4, 1e-3, 1e-2), inner_splits=4, seed=7)
        m.fit(X[:110], y[:110])

        scores = m.decision_function(X[110:])
        proba = m.predict_proba(X[110:])
        self.assertEqual(proba.shape, (50, 2))
        self.assertTrue(np.all((proba > 0.0) & (proba < 1.0)))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-12)
        self.assertGreater(m.platt_slope_, 0.0)
        self.assertAlmostEqual(
            roc_auc_score(y[110:], scores),
            roc_auc_score(y[110:], proba[:, 1]),
            places=10,
        )

    def test_haufe_recovers_planted_edges(self) -> None:
        X, y, planted = self._make_hdlss_data(n=180, p=400, seed=4)
        m = LeakageSafeLinearSVM(c_grid=(1e-4, 1e-3, 1e-2), inner_splits=4, seed=42)
        m.fit(X, y)
        top5 = sorted(np.argsort(np.abs(m.haufe_patterns_))[-5:].tolist())
        self.assertEqual(top5, planted)

    def test_pure_noise_has_chance_auc(self) -> None:
        rng = np.random.default_rng(10)
        X = rng.normal(size=(160, 400))
        y = rng.integers(0, 2, size=160)
        m = LeakageSafeLinearSVM(c_grid=(1e-5, 1e-4, 1e-3), inner_splits=4, seed=42)
        m.fit(X[:110], y[:110])
        auc = roc_auc_score(y[110:], m.decision_function(X[110:]))
        self.assertGreater(auc, 0.30)
        self.assertLess(auc, 0.70)

    def test_site_harmonization_and_serialization_roundtrip(self) -> None:
        X, y, _ = self._make_hdlss_data(n=150, p=200, seed=5)
        sites = np.array(["S1", "S2", "S3"] * 50)
        X[sites == "S2"] += 3.0
        X[sites == "S3"] -= 2.5

        m = LeakageSafeLinearSVM(
            c_grid=(1e-4, 1e-3), inner_splits=4, seed=42, harmonize_sites=True
        ).fit(X[:120], y[:120], sites=sites[:120])

        test_sites = np.array(["S1"] * 10 + ["S2"] * 10 + ["UNSEEN_SITE"] * 10)
        p_before = m.predict_proba(X[120:], sites=test_sites)
        self.assertTrue(np.isfinite(p_before).all())

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "svm_v2.joblib"
            joblib.dump(m, path)
            loaded = joblib.load(path)
            p_after = loaded.predict_proba(X[120:], sites=test_sites)
            np.testing.assert_allclose(p_before, p_after, atol=1e-12)

    def test_cli_parses_svm_commands(self) -> None:
        parser = build_parser()
        args_train = parser.parse_args(["train", "--svm-only"])
        self.assertEqual(args_train.command, "train")
        self.assertTrue(args_train.svm_only)

        args_diag = parser.parse_args(["svm-diagnostics", "--splits", "5", "--repeats", "3"])
        self.assertEqual(args_diag.command, "svm-diagnostics")
        self.assertEqual(args_diag.splits, 5)
        self.assertEqual(args_diag.repeats, 3)


if __name__ == "__main__":
    unittest.main()
