"""Train baseline and neural models on ABIDE I CC200 connectivity features."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from neuroconnect.config import (
    AUGMENTED_PATH,
    DATASET_PATH,
    MODELS_DIR,
    PARTICIPANTS_PATH,
    RANDOM_SEED,
    RESULTS_DIR,
    ROI_COUNT,
    THRESHOLDS_PATH,
    ensure_dirs,
)
from neuroconnect.cnn import CNNConfig, train_cnn_model
from neuroconnect.features import extract_upper_triangle
from neuroconnect.metrics import best_threshold, binary_metrics
from neuroconnect.mlp import MLPv2Config, train_mlp_v2
from neuroconnect.preprocessing import fit_transform_features
from neuroconnect.svm import SVMv2Config, train_svm_v2


def _build_mlp(tf, input_dim: int, dropout: float):
    layers = tf.keras.layers
    return tf.keras.Sequential(
        [
            layers.Input((input_dim,)),
            layers.Dense(128, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(64, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(1, activation="sigmoid"),
        ]
    )


def _build_cnn(tf, n_rois: int = ROI_COUNT):
    layers = tf.keras.layers
    return tf.keras.Sequential(
        [
            layers.Input((n_rois, n_rois, 1)),
            layers.Conv2D(16, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Conv2D(32, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.GlobalAveragePooling2D(),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(1, activation="sigmoid"),
        ]
    )


def run_train(
    dataset_path: Path = DATASET_PATH,
    results_dir: Path = RESULTS_DIR,
    models_dir: Path = MODELS_DIR,
    seed: int = RANDOM_SEED,
    epochs: int = 100,
    batch_size: int = 32,
    skip_cnn: bool = False,
    svm_only: bool = False,
    mlp_v2_cfg: MLPv2Config | None = None,
    cnn_cfg: CNNConfig | None = None,
    svm_v2_cfg: SVMv2Config | None = None,
    participants_path: Path = PARTICIPANTS_PATH,
    augmented_path: Path = AUGMENTED_PATH,
) -> pd.DataFrame:
    """Train Dummy, SVM, SVM_v2 variants, MLP, MLP_v2 variants, MLP_no_dropout, PCA_MLP, CNN, CNN_2D, and BrainNetCNN.

    Decision thresholds are chosen on the validation split (Youden's J) and saved to
    ``thresholds.json``; AUC is threshold free, the other metrics use that threshold.
    """
    ensure_dirs(results_dir, models_dir)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {dataset_path}. Run 'neuroconnect prepare' first."
        )

    data = np.load(dataset_path)
    X, y = data["X"], data["y"]
    tr, va, te = data["train"], data["val"], data["test"]

    raw_edges = extract_upper_triangle(X)
    scaler = StandardScaler().fit(raw_edges[tr])
    features = scaler.transform(raw_edges).astype(np.float32)

    joblib.dump(scaler, models_dir / "scaler.joblib")

    metrics: list[dict] = []
    thresholds: dict[str, float] = {}
    predictions: dict[str, np.ndarray] = {"index": te, "label": y[te]}

    def record(name: str, test_score: np.ndarray, val_score: np.ndarray) -> None:
        test_score = np.asarray(test_score).ravel()
        threshold = best_threshold(y[va], np.asarray(val_score).ravel(), bounds=(0.25, 0.75))
        thresholds[name] = threshold
        metrics.append({"model": name, **binary_metrics(y[te], test_score, threshold),
                        "threshold": threshold})
        predictions[name] = test_score
        pd.DataFrame(metrics).to_csv(results_dir / "metrics.csv", index=False)
        pd.DataFrame(predictions).to_csv(results_dir / "predictions.csv", index=False)
        with open(results_dir / THRESHOLDS_PATH.name, "w") as fh:
            json.dump(thresholds, fh, indent=2)

    classical_models = [
        ("Dummy", DummyClassifier(strategy="prior")),
        ("SVM", SVC(probability=True, random_state=seed)),
    ]
    for name, model in classical_models:
        model.fit(features[tr], y[tr])
        record(
            name,
            model.predict_proba(features[te])[:, 1],
            model.predict_proba(features[va])[:, 1],
        )
        joblib.dump(model, models_dir / f"{name}.joblib")

    # Improved leakage-safe nested-CV Linear SVM (SVM_v2)
    svm_cfg = svm_v2_cfg or SVMv2Config(seed=seed)
    svm_test_s, svm_val_s, _ = train_svm_v2(
        raw_edges,
        y,
        tr,
        va,
        te,
        seed=seed,
        models_dir=models_dir,
        results_dir=results_dir,
        cfg=svm_cfg,
        name="SVM_v2",
    )
    record("SVM_v2", svm_test_s, svm_val_s)

    sites = None
    if participants_path.exists():
        sites = pd.read_csv(participants_path)["SITE_ID"].to_numpy()
        if len(sites) != len(y):
            raise ValueError("participants.csv does not match dataset.npz; rerun 'prepare'.")
        svm_site_test_s, svm_site_val_s, _ = train_svm_v2(
            raw_edges,
            y,
            tr,
            va,
            te,
            seed=seed,
            models_dir=models_dir,
            results_dir=results_dir,
            cfg=svm_cfg,
            name="SVM_v2_site",
            sites=sites,
            harmonize_sites=True,
        )
        record("SVM_v2_site", svm_site_test_s, svm_site_val_s)

    if svm_only:
        metrics_df = pd.DataFrame(metrics)
        print(metrics_df.to_string(index=False))
        return metrics_df

    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)

    n_components = min(128, len(tr) - 1, features.shape[1])
    pca = PCA(n_components=n_components, random_state=seed).fit(features[tr])
    pca_features = pca.transform(features).astype(np.float32)
    joblib.dump(pca, models_dir / "pca.joblib")

    neural_models = [
        ("MLP", _build_mlp(tf, features.shape[1], dropout=0.5), features),
        ("MLP_no_dropout", _build_mlp(tf, features.shape[1], dropout=0.0), features),
        ("PCA_MLP", _build_mlp(tf, pca_features.shape[1], dropout=0.5), pca_features),
        ("CNN", _build_cnn(tf, n_rois=X.shape[1]), X[..., None]),
    ]
    if skip_cnn:
        neural_models = [m for m in neural_models if m[0] != "CNN"]
    for name, model, model_features in neural_models:
        model.compile(
            optimizer=tf.keras.optimizers.Adam(0.001),
            loss="binary_crossentropy",
            metrics=[tf.keras.metrics.AUC(name="auc")],
        )
        history = model.fit(
            model_features[tr],
            y[tr],
            validation_data=(model_features[va], y[va]),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=10, restore_best_weights=True
                )
            ],
            verbose=2,
        )
        pd.DataFrame(history.history).to_csv(
            results_dir / f"{name}_history.csv", index=False
        )
        model.save(models_dir / f"{name}.keras")
        record(
            name,
            model.predict(model_features[te], verbose=0),
            model.predict(model_features[va], verbose=0),
        )

    cfg = mlp_v2_cfg or MLPv2Config()
    test_s, val_s = train_mlp_v2(
        tf, features, y, tr, va, te, seed, models_dir, results_dir, cfg, name="MLP_v2"
    )
    record("MLP_v2", test_s, val_s)

    if sites is not None:
        aug_tr = None
        if augmented_path.exists():
            aug_tr = np.load(augmented_path)["A"][tr]
        x_site, aug_x, aug_y = fit_transform_features(raw_edges, y, tr, sites, aug_tr)

        test_s, val_s = train_mlp_v2(
            tf, x_site, y, tr, va, te, seed, models_dir, results_dir, cfg, name="MLP_v2_site"
        )
        record("MLP_v2_site", test_s, val_s)
        if aug_x is not None:
            test_s, val_s = train_mlp_v2(
                tf, x_site, y, tr, va, te, seed, models_dir, results_dir, cfg,
                name="MLP_v2_site_aug", aug=(aug_x, aug_y),
            )
            record("MLP_v2_site_aug", test_s, val_s)
        else:
            print("augmented.npz not found: skipping MLP_v2_site_aug (run 'neuroconnect augment').")
    else:
        print("participants.csv not found: skipping site-harmonised MLP variants.")

    if not skip_cnn:
        c_cfg = cnn_cfg or CNNConfig(epochs=epochs, batch_size=batch_size)
        for arch, model_name in (("cnn_2d", "CNN_2D"), ("brainnet", "BrainNetCNN")):
            test_s, val_s = train_cnn_model(
                tf,
                arch,
                features,
                y,
                tr,
                va,
                te,
                seed,
                models_dir,
                results_dir,
                c_cfg,
                name=model_name,
            )
            record(model_name, test_s, val_s)

    metrics_df = pd.DataFrame(metrics)
    print(metrics_df.to_string(index=False))
    return metrics_df


if __name__ == "__main__":
    run_train()
