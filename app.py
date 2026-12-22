"""Streamlit research dashboard for NeuroConnectAI (ABIDE I, C-PAC CC200)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from neuroconnect.config import ANALYSIS_DIR, MODELS_DIR, RESULTS_DIR, VIZ_DIR
from neuroconnect.features import (
    extract_upper_triangle,
    timeseries_to_fisher_z,
    validate_roi_timeseries,
)

st.set_page_config(page_title="NeuroConnectAI", layout="wide")


def _load_metrics_table() -> tuple[pd.DataFrame | None, Path | None]:
    """Load evaluation metrics from analysis/analysis.csv or data/results/metrics.csv."""
    candidates = [
        ANALYSIS_DIR / "analysis.csv",
        RESULTS_DIR / "metrics.csv",
    ]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path), path
    return None, None


@st.cache_resource
def _load_inference_artifacts(scaler_path: str, model_path: str):
    """Cache the saved StandardScaler and Keras MLP model across reruns."""
    import joblib
    import tensorflow as tf

    scaler = joblib.load(scaler_path)
    model = tf.keras.models.load_model(model_path, compile=False)
    return scaler, model


@st.cache_resource
def _load_svm_v2_artifact(model_path: str):
    """Cache the saved leakage-safe SVM_v2 estimator across reruns."""
    import joblib

    return joblib.load(model_path)


def _render_models_tab() -> None:
    metrics_df, source_path = _load_metrics_table()
    site_path = ANALYSIS_DIR / "site_holdout_svm.csv"
    site_df = pd.read_csv(site_path) if site_path.exists() else None
    site_v2_path = ANALYSIS_DIR / "site_holdout_svm_v2.csv"
    site_v2_df = pd.read_csv(site_v2_path) if site_v2_path.exists() else None

    if metrics_df is not None:
        best_row = metrics_df.loc[metrics_df["auc"].idxmax()]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Best model (Test AUC)", str(best_row["model"]))
        col2.metric("Best Test ROC-AUC", f"{best_row['auc']:.3f}")
        if site_v2_df is not None and not site_v2_df.empty:
            col3.metric("LOSO SVM_v2 Mean AUC", f"{site_v2_df['auc'].mean():.3f}")
        if site_df is not None and not site_df.empty:
            col4.metric("LOSO SVM Mean AUC", f"{site_df['auc'].mean():.3f}")
        else:
            col4.metric("Evaluated Models", str(len(metrics_df)))

        st.subheader("Model Benchmark Metrics")
        st.caption(f"Source: `{source_path.name}`")
        st.dataframe(metrics_df, width="stretch", hide_index=True)
        st.bar_chart(metrics_df.set_index("model")["auc"])
    else:
        st.info(
            "No benchmark metrics found. Run `neuroconnect train` and "
            "`neuroconnect evaluate` to generate them."
        )

    roc_path = ANALYSIS_DIR / "roc.png"
    if roc_path.exists():
        st.subheader("Test Set ROC Curves")
        st.image(str(roc_path), caption="ROC curves across models")

    svm_diag_paths = [
        (ANALYSIS_DIR / "svm_regularization_curve.png", "SVM_v2 Regularization & Overfitting Curve (C sweep)"),
        (ANALYSIS_DIR / "svm_learning_curve.png", "Learning Curve: Baseline SVM vs SVM_v2"),
        (ANALYSIS_DIR / "svm_overfitting_audit.png", "Overfitting Audit (15-Fold Repeated Stratified CV)"),
    ]
    available_diag = [(p, cap) for p, cap in svm_diag_paths if p.exists()]
    if available_diag:
        st.subheader("SVM Overfitting Diagnostics & Regularization Audit")
        cols = st.columns(min(2, len(available_diag)))
        for idx, (img_path, cap) in enumerate(available_diag):
            with cols[idx % len(cols)]:
                st.image(str(img_path), caption=cap)

    confusion_paths = sorted(ANALYSIS_DIR.glob("confusion_*.png"))
    if confusion_paths:
        st.subheader("Confusion Matrices")
        cols = st.columns(3)
        for idx, img_path in enumerate(confusion_paths):
            with cols[idx % 3]:
                st.image(str(img_path), caption=img_path.stem.replace("confusion_", ""))

    loss_paths = sorted(ANALYSIS_DIR.glob("loss_*.png"))
    if loss_paths:
        st.subheader("Training & Validation Loss Curves")
        cols = st.columns(2)
        for idx, img_path in enumerate(loss_paths):
            with cols[idx % 2]:
                st.image(str(img_path), caption=img_path.stem.replace("loss_", ""))

    if site_v2_df is not None:
        st.subheader("Leave-One-Site-Out (LOSO) Generalization — SVM_v2 (Nested-CV Linear)")
        st.dataframe(site_v2_df, width="stretch", hide_index=True)

    if site_df is not None:
        st.subheader("Leave-One-Site-Out (LOSO) Generalization — Baseline SVM (RBF)")
        st.dataframe(site_df, width="stretch", hide_index=True)

    cnn_eval_path = ANALYSIS_DIR / "cnn_test_evaluation.csv"
    cnn_cv_path = ANALYSIS_DIR / "cnn_cv_summary.csv"
    cnn_roc_path = ANALYSIS_DIR / "cnn_roc.png"
    if cnn_eval_path.exists() or cnn_cv_path.exists():
        st.subheader("CNN & BrainNetCNN Comparison")
        if cnn_eval_path.exists():
            st.caption("Fixed test split (`cnn_test_evaluation.csv`)")
            st.dataframe(pd.read_csv(cnn_eval_path), width="stretch", hide_index=True)
        if cnn_cv_path.exists():
            st.caption("15-fold repeated stratified CV (`cnn_cv_summary.csv`)")
            st.dataframe(pd.read_csv(cnn_cv_path), width="stretch", hide_index=True)
        if cnn_roc_path.exists():
            st.image(str(cnn_roc_path), caption="CNN & BrainNetCNN Test Set ROC Curves")


def _render_connectivity_tab() -> None:
    col1, col2 = st.columns(2)
    diff_path = VIZ_DIR / "group_difference.png"
    conn_path = VIZ_DIR / "connectogram.png"

    with col1:
        if diff_path.exists():
            st.image(str(diff_path), caption="ASD minus Control mean Fisher-z (training set)")
    with col2:
        if conn_path.exists():
            st.image(str(conn_path), caption="Top 20 attributed connections (ROI order)")

    brain_html = VIZ_DIR / "brain.html"
    if brain_html.exists():
        st.subheader("Interactive 3D Connectome")
        st.components.v1.html(
            brain_html.read_text(encoding="utf-8"), height=650, scrolling=True
        )
    else:
        st.info(
            "Anatomical 3D view awaits verified CC200 coordinates at "
            "`data/cc200_coordinates.csv`."
        )


def _render_explainability_tab() -> None:
    svm_imp_img = VIZ_DIR / "svm_importance.png"
    svm_edges_path = VIZ_DIR / "svm_important_edges.csv"
    if svm_imp_img.exists():
        st.subheader("SVM_v2 Neuro-Interpretable Connections (Haufe Activation Patterns)")
        st.image(str(svm_imp_img), caption="Haufe-transformed Linear SVM patterns (training set)")
    if svm_edges_path.exists():
        st.dataframe(pd.read_csv(svm_edges_path), width="stretch", hide_index=True)

    importance_img = VIZ_DIR / "importance.png"
    if importance_img.exists():
        st.subheader("MLP Attribution")
        st.image(str(importance_img), caption="MLP gradient × input attribution (validation set)")

    edges_path = VIZ_DIR / "important_edges.csv"
    if edges_path.exists():
        st.subheader("Top Attributed ROI Connections (MLP)")
        st.dataframe(pd.read_csv(edges_path), width="stretch", hide_index=True)

    cnn_imp_img = VIZ_DIR / "cnn_importance.png"
    cnn_edges_path = VIZ_DIR / "cnn_important_edges.csv"
    if cnn_imp_img.exists() or cnn_edges_path.exists():
        st.subheader("BrainNetCNN Attribution (Validation Set)")
        if cnn_imp_img.exists():
            st.image(str(cnn_imp_img), caption="BrainNetCNN gradient × input attribution (validation set)")
        if cnn_edges_path.exists():
            st.dataframe(pd.read_csv(cnn_edges_path), width="stretch", hide_index=True)

    st.caption(
        "Haufe patterns and gradient × input attribution are exploratory research summaries; "
        "not causal or diagnostic evidence."
    )


def _render_prediction_tab() -> None:
    st.warning(
        "Only C-PAC, band-pass filtered, no-GSR CC200 ROI time series in original "
        "ROI order are supported. Do not upload identifiable or clinical data."
    )

    svm_v2_path = MODELS_DIR / "SVM_v2.joblib"
    scaler_path = MODELS_DIR / "scaler.joblib"
    mlp_path = MODELS_DIR / "MLP.keras"

    available_models = []
    if svm_v2_path.exists():
        available_models.append("SVM_v2 (Nested-CV Linear)")
    if scaler_path.exists() and mlp_path.exists():
        available_models.append("MLP")

    if not available_models:
        st.info(
            "Trained model artifacts (`saved_models/SVM_v2.joblib` or "
            "`saved_models/MLP.keras`) were not found locally. Run "
            "`neuroconnect prepare` and `neuroconnect train` first."
        )
        return

    chosen_model = st.selectbox("Select trained model", available_models)
    uploaded = st.file_uploader("ROI time series (.1D or .txt)", type=["1D", "txt"])
    if uploaded is not None and st.button("Compute research score"):
        try:
            timeseries = np.loadtxt(uploaded)
            is_valid, reason = validate_roi_timeseries(timeseries)
            if not is_valid:
                raise ValueError(f"Invalid ROI time series ({reason}).")

            z_matrix = timeseries_to_fisher_z(timeseries)
            edge_vector = extract_upper_triangle(z_matrix)[None, :]

            if chosen_model.startswith("SVM_v2"):
                svm_model = _load_svm_v2_artifact(str(svm_v2_path))
                score = float(svm_model.predict_proba(edge_vector)[0, 1])
                st.metric("SVM_v2 ASD-class probability (Platt-calibrated)", f"{score:.3f}")
            else:
                scaler, model = _load_inference_artifacts(str(scaler_path), str(mlp_path))
                scaled = scaler.transform(edge_vector).astype(np.float32)
                score = float(model.predict(scaled, verbose=0).ravel()[0])
                st.metric("MLP ASD-class score (uncalibrated)", f"{score:.3f}")
        except Exception as exc:
            st.error(str(exc))


def main() -> None:
    st.title("NeuroConnectAI | Research Dashboard")
    st.caption("ABIDE I (C-PAC CC200) — Research use only. Not a clinical diagnostic tool.")

    tabs = st.tabs(
        [
            "Models & Evaluation",
            "Brain Connectivity",
            "Explainability",
            "Research Prediction",
        ]
    )
    with tabs[0]:
        _render_models_tab()
    with tabs[1]:
        _render_connectivity_tab()
    with tabs[2]:
        _render_explainability_tab()
    with tabs[3]:
        _render_prediction_tab()


if __name__ == "__main__":
    main()
