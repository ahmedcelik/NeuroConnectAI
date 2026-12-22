"""Centralized paths and constants for the NeuroConnectAI pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = DATA_DIR / "results"
MODELS_DIR = PROJECT_ROOT / "saved_models"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"
VIZ_DIR = PROJECT_ROOT / "visualizations"

DATASET_PATH = PROCESSED_DIR / "dataset.npz"
PARTICIPANTS_PATH = PROCESSED_DIR / "participants.csv"
REJECTED_PATH = PROCESSED_DIR / "rejected.csv"
SITE_COUNTS_PATH = PROCESSED_DIR / "site_counts.csv"
CC200_COORDS_PATH = DATA_DIR / "cc200_coordinates.csv"
AUGMENTED_PATH = PROCESSED_DIR / "augmented.npz"
THRESHOLDS_PATH = RESULTS_DIR / "thresholds.json"

ROI_COUNT = 200
MIN_TIMEPOINTS = 30
STD_EPS = 1e-10
CORR_CLIP = 0.999999
RANDOM_SEED = 42

AUG_CROPS = 4
AUG_MIN_FRACTION = 0.6
AUG_MIN_TIMEPOINTS = 50

ABIDE_PIPELINE = "cpac"
ABIDE_BAND_PASS_FILTERING = True
ABIDE_GLOBAL_SIGNAL_REGRESSION = False
ABIDE_DERIVATIVES = ("rois_cc200",)
ABIDE_QUALITY_CHECKED = True

MODEL_NAMES = (
    "Dummy",
    "SVM",
    "SVM_v2",
    "SVM_v2_site",
    "MLP",
    "MLP_v2",
    "MLP_v2_site",
    "MLP_v2_site_aug",
    "MLP_no_dropout",
    "PCA_MLP",
    "CNN",
    "CNN_2D",
    "BrainNetCNN",
)
DL_MODEL_NAMES = (
    "MLP",
    "MLP_v2",
    "MLP_v2_site",
    "MLP_v2_site_aug",
    "MLP_no_dropout",
    "PCA_MLP",
    "CNN",
    "CNN_2D",
    "BrainNetCNN",
)


def ensure_dirs(*paths: Path) -> None:
    """Create directories if they do not already exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
