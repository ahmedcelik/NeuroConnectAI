"""Repeated stratified cross-validation for a reliable model comparison.

The fixed 15 % test split holds only ~129 subjects, so AUC differences of 0.01-0.03 are
noise (bootstrap 95 % CIs are ~ +/-0.08). Here every subject is tested several times:
``n_splits``-fold CV repeated ``n_repeats`` times. Inside each fold all preprocessing
(site harmonisation, scaling, edge selection, augmentation, threshold) is fitted on that
fold's training subjects only, and a stratified 15 % of them serve as validation for
early stopping and threshold selection.

Outputs ``analysis/cv_folds.csv`` (one row per fold x model) and ``analysis/cv_summary.csv``
(mean/std per model and a Nadeau-Bengio corrected paired t-test of AUC against a reference).
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.svm import SVC

from neuroconnect.config import (
    ANALYSIS_DIR,
    AUGMENTED_PATH,
    DATASET_PATH,
    PARTICIPANTS_PATH,
    RANDOM_SEED,
    ensure_dirs,
)
from neuroconnect.cnn import (
    CNNConfig,
    fit_predict_cnn_ensemble,
    prepare_cnn_inputs,
)
from neuroconnect.features import extract_upper_triangle
from neuroconnect.metrics import best_threshold, binary_metrics, corrected_resampled_ttest
from neuroconnect.mlp import MLPv2Config, fit_predict_ensemble, select_top_k_edges
from neuroconnect.preprocessing import fit_transform_features
from neuroconnect.svm import LeakageSafeLinearSVM, SVMv2Config

ALL_MODELS = (
    "SVM",
    "SVM_v2",
    "SVM_v2_site",
    "LogReg",
    "MLP",
    "MLP_v2",
    "MLP_v2_site",
    "MLP_v2_site_aug",
    "CNN",
    "CNN_2D",
    "BrainNetCNN",
)


def _fit_baseline_cnn(tf, x_tr, y_tr, x_va, y_va, x_te, seed):
    """The original baseline 2D CNN on raw 200x200 matrices, as in ``train.py``."""
    from neuroconnect.train import _build_cnn

    tf.keras.utils.set_random_seed(seed)
    model = _build_cnn(tf, n_rois=x_tr.shape[1])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="binary_crossentropy")
    model.fit(
        x_tr, y_tr, validation_data=(x_va, y_va), epochs=100, batch_size=32, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                                    restore_best_weights=True)],
    )
    out = model.predict(x_va, verbose=0).ravel(), model.predict(x_te, verbose=0).ravel()
    tf.keras.backend.clear_session()
    return out


def _fit_baseline_mlp(tf, x_tr, y_tr, x_va, y_va, x_te, seed):
    """The original 128-64-1 baseline MLP (all edges), as in ``train.py``."""
    from neuroconnect.train import _build_mlp

    tf.keras.utils.set_random_seed(seed)
    model = _build_mlp(tf, x_tr.shape[1], dropout=0.5)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="binary_crossentropy")
    model.fit(
        x_tr, y_tr, validation_data=(x_va, y_va), epochs=100, batch_size=32, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                                    restore_best_weights=True)],
    )
    out = model.predict(x_va, verbose=0).ravel(), model.predict(x_te, verbose=0).ravel()
    tf.keras.backend.clear_session()
    return out


def run_cv(
    dataset_path: Path = DATASET_PATH,
    participants_path: Path = PARTICIPANTS_PATH,
    augmented_path: Path = AUGMENTED_PATH,
    output_dir: Path = ANALYSIS_DIR,
    n_splits: int = 5,
    n_repeats: int = 3,
    n_members: int = 3,
    seed: int = RANDOM_SEED,
    models: tuple[str, ...] | None = None,
    reference: str = "SVM",
    mlp_v2_cfg: MLPv2Config | None = None,
    cnn_cfg: CNNConfig | None = None,
    svm_v2_cfg: SVMv2Config | None = None,
    prefix: str = "",
) -> pd.DataFrame:
    ensure_dirs(output_dir)
    if not dataset_path.exists():
        raise FileNotFoundError("Processed dataset not found. Run 'neuroconnect prepare' first.")

    data = np.load(dataset_path)
    X_raw = data["X"]
    y = data["y"]
    raw = extract_upper_triangle(X_raw)
    sites = None
    if participants_path.exists():
        sites = pd.read_csv(participants_path)["SITE_ID"].to_numpy()
        if len(sites) != len(y):
            raise ValueError("participants.csv does not match dataset.npz; rerun 'prepare'.")
    A = np.load(augmented_path)["A"] if augmented_path.exists() else None

    wanted = tuple(models) if models else ALL_MODELS
    skipped = []
    if sites is None:
        skipped += [m for m in wanted if m in ("MLP_v2_site", "MLP_v2_site_aug", "SVM_v2_site")]
    if A is None:
        skipped += [m for m in wanted if m == "MLP_v2_site_aug"]
    wanted = tuple(m for m in wanted if m not in skipped)
    if skipped:
        print(f"Skipping (missing participants.csv or augmented.npz): {sorted(set(skipped))}")
    cfg = replace(mlp_v2_cfg or MLPv2Config(), n_members=n_members)
    c_cfg = replace(cnn_cfg or CNNConfig(), n_members=n_members)
    svm_cfg = svm_v2_cfg or SVMv2Config(seed=seed)

    need_tf = any(m.startswith(("MLP", "CNN", "BrainNet")) for m in wanted)
    tf = None
    if need_tf:
        import tensorflow as tf  # noqa: F811

    splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows: list[dict] = []
    folds_path = output_dir / f"{prefix}cv_folds.csv"
    n_train_sizes = []

    for fold, (trv, te) in enumerate(splitter.split(raw, y)):
        t0 = time.time()
        tr, va = train_test_split(trv, test_size=0.15, stratify=y[trv], random_state=seed + fold)
        n_train_sizes.append(len(tr))
        fold_seed = seed + 100 * fold

        need_plain = any(
            m in ("SVM", "LogReg", "MLP", "MLP_v2", "CNN_2D", "BrainNetCNN") for m in wanted
        )
        x_plain = fit_transform_features(raw, y, tr)[0] if need_plain else None
        x_site = aug_x = aug_y = None
        if sites is not None and any(m in ("MLP_v2_site", "MLP_v2_site_aug") for m in wanted):
            use_aug = A is not None and "MLP_v2_site_aug" in wanted
            x_site, aug_x, aug_y = fit_transform_features(
                raw, y, tr, sites, A[tr] if use_aug else None
            )

        for name in wanted:
            train_auc = float("nan")
            if name == "SVM":
                m = SVC(kernel="rbf", random_state=seed).fit(x_plain[tr], y[tr])
                val_s, test_s = m.decision_function(x_plain[va]), m.decision_function(x_plain[te])
                train_auc = binary_metrics(y[tr], m.decision_function(x_plain[tr]), 0.0)["auc"]
            elif name == "SVM_v2":
                m = LeakageSafeLinearSVM(
                    c_grid=svm_cfg.c_grid,
                    inner_splits=svm_cfg.inner_splits,
                    class_weight=svm_cfg.class_weight,
                    use_l2_norm=svm_cfg.use_l2_norm,
                    seed=fold_seed,
                    harmonize_sites=False,
                ).fit(raw[tr], y[tr])
                val_s, test_s = m.decision_function(raw[va]), m.decision_function(raw[te])
                train_auc = m.train_auc_
            elif name == "SVM_v2_site":
                m = LeakageSafeLinearSVM(
                    c_grid=svm_cfg.c_grid,
                    inner_splits=svm_cfg.inner_splits,
                    class_weight=svm_cfg.class_weight,
                    use_l2_norm=svm_cfg.use_l2_norm,
                    seed=fold_seed,
                    harmonize_sites=True,
                ).fit(raw[tr], y[tr], sites=sites[tr])
                val_s = m.decision_function(raw[va], sites=sites[va])
                test_s = m.decision_function(raw[te], sites=sites[te])
                train_auc = m.train_auc_
            elif name == "LogReg":
                m = LogisticRegression(C=1e-3, max_iter=500).fit(x_plain[tr], y[tr])
                val_s, test_s = m.decision_function(x_plain[va]), m.decision_function(x_plain[te])
                train_auc = binary_metrics(y[tr], m.decision_function(x_plain[tr]), 0.0)["auc"]
            elif name == "MLP":
                val_s, test_s = _fit_baseline_mlp(
                    tf, x_plain[tr], y[tr], x_plain[va], y[va], x_plain[te], fold_seed
                )
            elif name == "CNN":
                val_s, test_s = _fit_baseline_cnn(
                    tf,
                    X_raw[tr][..., None],
                    y[tr],
                    X_raw[va][..., None],
                    y[va],
                    X_raw[te][..., None],
                    fold_seed,
                )
            elif name in ("CNN_2D", "BrainNetCNN"):
                arch = "cnn_2d" if name == "CNN_2D" else "brainnet"
                mats, _, _ = prepare_cnn_inputs(
                    x_plain, tr, arch=arch, reorder_rois=c_cfg.reorder_rois
                )
                val_s, test_s = fit_predict_cnn_ensemble(
                    tf, arch, mats[tr], y[tr], mats[va], y[va], mats[te], fold_seed, c_cfg,
                    name=name,
                )
            else:
                feats = x_plain if name == "MLP_v2" else x_site
                edges = select_top_k_edges(feats[tr], y[tr], cfg.top_k)
                xf, yf = feats[tr][:, edges], y[tr]
                if name == "MLP_v2_site_aug":
                    xf = np.vstack([xf, aug_x[:, edges]])
                    yf = np.concatenate([yf, aug_y])
                val_s, test_s = fit_predict_ensemble(
                    tf, xf, yf, feats[va][:, edges], y[va], feats[te][:, edges], fold_seed, cfg
                )

            is_prob = name.startswith(("MLP", "CNN", "BrainNet"))
            thr = best_threshold(
                y[va], val_s, bounds=(0.25, 0.75) if is_prob else None
            )
            tuned = binary_metrics(y[te], test_s, thr)
            default = binary_metrics(y[te], test_s, 0.5 if is_prob else 0.0)
            rows.append({
                "fold": fold, "repeat": fold // n_splits, "model": name, **tuned,
                "train_auc": train_auc,
                "threshold": thr,
                "accuracy_default_thr": default["accuracy"],
                "macro_f1_default_thr": default["macro_f1"],
                "sensitivity_default_thr": default["sensitivity"],
                "specificity_default_thr": default["specificity"],
            })
        pd.DataFrame(rows).to_csv(folds_path, index=False)
        print(f"fold {fold + 1}/{n_splits * n_repeats} done in {time.time() - t0:.0f}s", flush=True)

    folds = pd.DataFrame(rows)
    n_train = int(np.mean(n_train_sizes))
    n_test = len(y) // n_splits
    ref = reference if reference in wanted else wanted[0]
    ref_auc = folds[folds.model == ref].sort_values("fold")["auc"].to_numpy()

    summary = []
    for name in wanted:
        sub = folds[folds.model == name].sort_values("fold")
        row = {"model": name}
        for col in ("auc", "train_auc", "macro_f1", "accuracy", "sensitivity", "specificity",
                    "accuracy_default_thr", "macro_f1_default_thr",
                    "sensitivity_default_thr", "specificity_default_thr"):
            row[f"{col}_mean"] = sub[col].mean()
            row[f"{col}_std"] = sub[col].std(ddof=1)
        if name != ref:
            t, p = corrected_resampled_ttest(sub["auc"].to_numpy() - ref_auc, n_train, n_test)
            row.update({"auc_diff_vs_ref": float((sub["auc"].to_numpy() - ref_auc).mean()),
                        "t_vs_ref": t, "p_vs_ref": p})
        summary.append(row)
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(output_dir / f"{prefix}cv_summary.csv", index=False)
    print(f"\nReference model for paired tests: {ref}")
    show = summary_df[["model", "auc_mean", "auc_std", "train_auc_mean",
                       "accuracy_default_thr_mean", "macro_f1_default_thr_mean",
                       "accuracy_mean", "macro_f1_mean"] +
                      [c for c in ("auc_diff_vs_ref", "p_vs_ref") if c in summary_df]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return summary_df


if __name__ == "__main__":
    run_cv()
