"""Leave-one-site-out (LOSO) generalization benchmark using SVM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from neuroconnect.config import (
    ANALYSIS_DIR,
    DATASET_PATH,
    PARTICIPANTS_PATH,
    RANDOM_SEED,
    ensure_dirs,
)
from neuroconnect.features import extract_upper_triangle
from neuroconnect.svm import LeakageSafeLinearSVM


def run_site_test(
    dataset_path: Path = DATASET_PATH,
    participants_path: Path = PARTICIPANTS_PATH,
    analysis_dir: Path = ANALYSIS_DIR,
    min_class_count: int = 5,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Evaluate baseline RBF SVM and nested-CV Linear SVM_v2 across all eligible ABIDE sites."""
    ensure_dirs(analysis_dir)
    if not dataset_path.exists() or not participants_path.exists():
        raise FileNotFoundError(
            "Processed dataset or participants metadata missing. Run 'neuroconnect prepare' first."
        )

    data = np.load(dataset_path)
    X, y = data["X"], data["y"]
    meta = pd.read_csv(participants_path)
    if len(meta) != len(y):
        raise ValueError("Participant metadata length does not match dataset labels.")
    if not np.array_equal(y, (meta["DX_GROUP"].to_numpy() == 1).astype(int)):
        raise ValueError("Dataset labels do not align with participants.csv DX_GROUP.")

    features = extract_upper_triangle(X)
    sites = meta["SITE_ID"].to_numpy()
    rows_base: list[dict] = []
    rows_v2: list[dict] = []

    # Evaluate every eligible site without cherry-picking.
    for site in sorted(set(sites)):
        test_mask = sites == site
        train_mask = ~test_mask
        if int(np.bincount(y[test_mask], minlength=2).min()) < min_class_count:
            continue

        model = make_pipeline(StandardScaler(), SVC())
        model.fit(features[train_mask], y[train_mask])
        scores = model.decision_function(features[test_mask])
        row_base = {
            "site": site,
            "n": int(test_mask.sum()),
            "auc": float(roc_auc_score(y[test_mask], scores)),
            "accuracy": float(accuracy_score(y[test_mask], model.predict(features[test_mask]))),
        }
        rows_base.append(row_base)

        model_v2 = LeakageSafeLinearSVM(seed=seed)
        model_v2.fit(features[train_mask], y[train_mask])
        scores_v2 = model_v2.decision_function(features[test_mask])
        row_v2 = {
            "site": site,
            "n": int(test_mask.sum()),
            "auc": float(roc_auc_score(y[test_mask], scores_v2)),
            "accuracy": float(accuracy_score(y[test_mask], model_v2.predict(features[test_mask]))),
            "selected_C": model_v2.best_C_,
            "sv_ratio": model_v2.support_vector_ratio_,
        }
        rows_v2.append(row_v2)
        print(
            f"{site:10s} (n={row_base['n']:3d}) | SVM AUC={row_base['auc']:.3f} Acc={row_base['accuracy']:.3f} "
            f"| SVM_v2 AUC={row_v2['auc']:.3f} Acc={row_v2['accuracy']:.3f} (C={row_v2['selected_C']:g})",
            flush=True,
        )

    result_df = pd.DataFrame(rows_base)
    output_path = analysis_dir / "site_holdout_svm.csv"
    result_df.to_csv(output_path, index=False)

    result_v2_df = pd.DataFrame(rows_v2)
    output_v2_path = analysis_dir / "site_holdout_svm_v2.csv"
    result_v2_df.to_csv(output_v2_path, index=False)

    print(
        f"LOSO Mean AUC — SVM: {result_df['auc'].mean():.4f} | SVM_v2: {result_v2_df['auc'].mean():.4f}"
    )
    print(f"Site holdout evaluations saved to: {output_path} and {output_v2_path}")
    return result_df


if __name__ == "__main__":
    run_site_test()
