"""Statistical evaluation and diagnostic plots for trained models.

Generates ``analysis/analysis.csv`` (with bootstrap 95% ROC-AUC confidence
intervals and one-sided Mann-Whitney U p-values), ``analysis/roc.png``,
``analysis/confusion_<model>.png``, and ``analysis/loss_<model>.png``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from neuroconnect.config import (
    ANALYSIS_DIR,
    DL_MODEL_NAMES,
    RANDOM_SEED,
    RESULTS_DIR,
    ensure_dirs,
)


def _bootstrap_auc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    """Compute a 95% percentile bootstrap confidence interval for ROC-AUC."""
    rng = np.random.default_rng(seed)
    n_samples = len(y_true)
    aucs: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_samples, size=n_samples)
        sample_y = y_true[idx]
        if len(np.unique(sample_y)) < 2:
            continue
        aucs.append(float(roc_auc_score(sample_y, scores[idx])))
    if not aucs:
        return float("nan"), float("nan")
    low, high = np.percentile(aucs, [2.5, 97.5])
    return float(low), float(high)


def _auc_greater_than_chance_pvalue(y_true: np.ndarray, scores: np.ndarray) -> float:
    """One-sided Mann-Whitney U test for H1: AUC > 0.5."""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 1.0
    if np.all(scores == scores[0]):
        return 1.0
    _, pvalue = mannwhitneyu(pos, neg, alternative="greater")
    return float(pvalue)


def run_evaluate(
    results_dir: Path = RESULTS_DIR,
    analysis_dir: Path = ANALYSIS_DIR,
    n_bootstrap: int = 2000,
    seed: int = RANDOM_SEED,
    prefix: str = "",
    models: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Evaluate saved test predictions and training histories."""
    ensure_dirs(analysis_dir)
    predictions_path = results_dir / "predictions.csv"
    if not predictions_path.exists():
        raise FileNotFoundError(
            f"Predictions not found at {predictions_path}. Run 'neuroconnect train' first."
        )

    df = pd.read_csv(predictions_path)
    y_true = df["label"].to_numpy(dtype=int)
    model_cols = [col for col in df.columns if col not in ("index", "label")]
    if models is not None:
        wanted = set(models)
        model_cols = [col for col in model_cols if col in wanted]
        if not model_cols:
            raise ValueError(f"None of requested models {models} found in {predictions_path}.")
    thresholds_path = results_dir / "thresholds.json"
    thresholds = json.loads(thresholds_path.read_text()) if thresholds_path.exists() else {}

    rows: list[dict] = []
    fig_roc, ax_roc = plt.subplots(figsize=(7, 6))

    for name in model_cols:
        scores = df[name].to_numpy(dtype=float)
        threshold = float(thresholds.get(name, 0.5))
        preds = (scores >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
        auc = float(roc_auc_score(y_true, scores))
        ci_low, ci_high = _bootstrap_auc_ci(
            y_true, scores, n_bootstrap=n_bootstrap, seed=seed
        )
        pvalue = _auc_greater_than_chance_pvalue(y_true, scores)

        rows.append(
            {
                "model": name,
                "auc": auc,
                "macro_f1": float(f1_score(y_true, preds, average="macro")),
                "accuracy": float(accuracy_score(y_true, preds)),
                "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
                "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
                "auc_ci_low": ci_low,
                "auc_ci_high": ci_high,
                "p_auc_greater_05": pvalue,
                "threshold": threshold,
            }
        )

        fpr, tpr, _ = roc_curve(y_true, scores)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

        fig_cm, ax_cm = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            preds,
            display_labels=["Control", "ASD"],
            cmap="Blues",
            colorbar=False,
            ax=ax_cm,
        )
        ax_cm.set_title(f"Confusion Matrix — {name}")
        fig_cm.tight_layout()
        fig_cm.savefig(analysis_dir / f"{prefix}confusion_{name}.png", dpi=150)
        plt.close(fig_cm)

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance (AUC = 0.500)")
    ax_roc.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="Test Set ROC Curves",
    )
    ax_roc.legend(loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(analysis_dir / f"{prefix}roc.png", dpi=160)
    plt.close(fig_roc)

    dl_targets = [m for m in DL_MODEL_NAMES if (models is None or m in set(models))]
    for name in dl_targets:
        history_path = results_dir / f"{name}_history.csv"
        if not history_path.exists():
            continue
        hist = pd.read_csv(history_path)
        fig_loss, ax_loss = plt.subplots(figsize=(6, 4))
        if "loss" in hist:
            ax_loss.plot(hist["loss"], label="Train loss")
        if "val_loss" in hist:
            ax_loss.plot(hist["val_loss"], label="Validation loss")
        ax_loss.set(
            xlabel="Epoch",
            ylabel="Binary Cross-Entropy Loss",
            title=f"Training History — {name}",
        )
        ax_loss.legend()
        fig_loss.tight_layout()
        fig_loss.savefig(analysis_dir / f"{prefix}loss_{name}.png", dpi=150)
        plt.close(fig_loss)

    analysis_df = pd.DataFrame(rows)
    out_csv = f"{prefix}test_evaluation.csv" if prefix else "analysis.csv"
    analysis_df.to_csv(analysis_dir / out_csv, index=False)
    print(analysis_df.to_string(index=False))
    return analysis_df


if __name__ == "__main__":
    run_evaluate()
