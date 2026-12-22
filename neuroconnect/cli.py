"""Command-line interface for the NeuroConnectAI research pipeline."""

from __future__ import annotations

import argparse
from typing import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neuroconnect",
        description=(
            "NeuroConnectAI: ABIDE I (C-PAC CC200) functional connectivity "
            "research pipeline."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_download = subparsers.add_parser(
        "download", help="Download ABIDE I C-PAC CC200 ROI time series via Nilearn."
    )
    p_download.add_argument(
        "--n-subjects",
        type=int,
        default=None,
        help="Optional limit on number of subjects to download (default: all).",
    )

    p_prepare = subparsers.add_parser(
        "prepare",
        help="Run QC, compute Fisher-z connectivity matrices, and create dataset splits.",
    )
    p_prepare.add_argument(
        "--n-subjects",
        type=int,
        default=None,
        help="Optional limit on number of subjects (default: all).",
    )

    p_train = subparsers.add_parser(
        "train",
        help="Train Dummy, SVM, SVM_v2, MLP, MLP_v2, MLP_no_dropout, PCA_MLP, CNN, CNN_2D, and BrainNetCNN.",
    )
    p_train.add_argument("--epochs", type=int, default=100)
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument(
        "--skip-cnn", action="store_true", help="Skip the slow CNN models (much faster on CPU)."
    )
    p_train.add_argument(
        "--svm-only",
        action="store_true",
        help="Train only classical baselines and SVM_v2 variants (skips TensorFlow neural models).",
    )

    subparsers.add_parser(
        "augment",
        help="Build time-series crop augmentation features (run once after 'prepare').",
    )

    p_cv = subparsers.add_parser(
        "cv",
        help="Repeated stratified cross-validation for a reliable model comparison.",
    )
    p_cv.add_argument("--splits", type=int, default=5)
    p_cv.add_argument("--repeats", type=int, default=3)
    p_cv.add_argument(
        "--members", type=int, default=3, help="Ensemble size of MLP_v2 / CNN models per fold."
    )
    p_cv.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of: SVM SVM_v2 SVM_v2_site LogReg MLP MLP_v2 MLP_v2_site MLP_v2_site_aug CNN CNN_2D BrainNetCNN",
    )
    p_cv.add_argument(
        "--prefix",
        type=str,
        default="",
        help="Optional filename prefix for CV outputs (e.g. 'cnn_').",
    )

    p_svm_diag = subparsers.add_parser(
        "svm-diagnostics",
        help="Run SVM overfitting audit, regularization/learning curves, permutation check, and Haufe maps.",
    )
    p_svm_diag.add_argument("--splits", type=int, default=5)
    p_svm_diag.add_argument("--repeats", type=int, default=3)
    p_svm_diag.add_argument("--top-k", type=int, default=20)

    p_eval = subparsers.add_parser(
        "evaluate",
        help="Compute bootstrap ROC-AUC CIs, p-values, ROC curves, and confusion matrices.",
    )
    p_eval.add_argument("--bootstrap", type=int, default=2000)
    p_eval.add_argument(
        "--prefix",
        type=str,
        default="",
        help="Optional filename prefix for evaluation outputs (e.g. 'cnn_').",
    )
    p_eval.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset of models to evaluate.",
    )

    subparsers.add_parser(
        "site-test",
        help="Run leave-one-site-out (LOSO) SVM and SVM_v2 generalization benchmark.",
    )

    p_viz = subparsers.add_parser(
        "visualize",
        help="Generate group difference map, gradient x input attribution, and connectogram.",
    )
    p_viz.add_argument("--top-k", type=int, default=20)

    p_cnn_exp = subparsers.add_parser(
        "cnn-explain",
        help="Compute validation-set gradient x input edge attribution for a saved CNN ensemble.",
    )
    p_cnn_exp.add_argument("--model", type=str, default="BrainNetCNN")
    p_cnn_exp.add_argument("--top-k", type=int, default=20)
    p_cnn_exp.add_argument("--prefix", type=str, default="cnn_")

    p_all = subparsers.add_parser(
        "run-all",
        help="Run the full pipeline: prepare -> train -> evaluate -> site-test -> svm-diagnostics -> visualize.",
    )
    p_all.add_argument("--n-subjects", type=int, default=None)
    p_all.add_argument("--epochs", type=int, default=100)
    p_all.add_argument("--batch-size", type=int, default=32)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "download":
        from neuroconnect.download import run_download

        run_download(n_subjects=args.n_subjects)
    elif args.command == "prepare":
        from neuroconnect.prepare import run_prepare

        run_prepare(n_subjects=args.n_subjects)
    elif args.command == "train":
        from neuroconnect.train import run_train

        run_train(
            epochs=args.epochs,
            batch_size=args.batch_size,
            skip_cnn=args.skip_cnn,
            svm_only=args.svm_only,
        )
    elif args.command == "augment":
        from neuroconnect.augment import run_augment

        run_augment()
    elif args.command == "cv":
        from neuroconnect.cv import run_cv

        run_cv(
            n_splits=args.splits,
            n_repeats=args.repeats,
            n_members=args.members,
            models=tuple(args.models) if args.models else None,
            prefix=args.prefix,
        )
    elif args.command == "svm-diagnostics":
        from neuroconnect.svm import run_svm_diagnostics

        run_svm_diagnostics(
            n_splits=args.splits,
            n_repeats=args.repeats,
            top_k=args.top_k,
        )
    elif args.command == "evaluate":
        from neuroconnect.evaluate import run_evaluate

        run_evaluate(
            n_bootstrap=args.bootstrap,
            prefix=args.prefix,
            models=tuple(args.models) if args.models else None,
        )
    elif args.command == "site-test":
        from neuroconnect.site_test import run_site_test

        run_site_test()
    elif args.command == "visualize":
        from neuroconnect.visualize import run_visualize

        run_visualize(top_k=args.top_k)
    elif args.command == "cnn-explain":
        from neuroconnect.cnn import run_cnn_explainability
        from neuroconnect.config import DATASET_PATH, MODELS_DIR, VIZ_DIR

        run_cnn_explainability(
            dataset_path=DATASET_PATH,
            models_dir=MODELS_DIR,
            viz_dir=VIZ_DIR,
            model_name=args.model,
            top_k=args.top_k,
            prefix=args.prefix,
        )
    elif args.command == "run-all":
        from neuroconnect.augment import run_augment
        from neuroconnect.evaluate import run_evaluate
        from neuroconnect.prepare import run_prepare
        from neuroconnect.site_test import run_site_test
        from neuroconnect.svm import run_svm_diagnostics
        from neuroconnect.train import run_train
        from neuroconnect.visualize import run_visualize

        run_prepare(n_subjects=args.n_subjects)
        run_augment()
        run_train(epochs=args.epochs, batch_size=args.batch_size)
        run_evaluate()
        run_site_test()
        run_svm_diagnostics()
        run_visualize()
    else:
        parser.error(f"Unknown command: {args.command}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
