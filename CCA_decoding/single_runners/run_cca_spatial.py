"""Zac's source-to-target CCA decoding on pooled visual/auditory ROI data.

The `run_fold` and `aligned_decode` functions below are copied unchanged
from Zac's original script. The modules in `utils/` are also unchanged.
Only data loading and the script entry point are adapted.

Usage: edit ROOT and LOADER_MODULE below, then run this file.
LOADER_MODULE must be a Python module containing your existing load_roi_data
function (and its existing helper functions/imports).
"""

import importlib
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.base import clone

sys.path.append(str(Path(__file__).resolve().parent.parent))  # Add parent directory to sys.path for utils imports

from utils.decoders import DimRedReshape, NaNImputer3D
from utils.align_cca import AlignCCA
from utils.crossPt_decoders import crossPtDecoder_sepDimRed, crossPtDecoder_twSepAlign

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', stream=sys.stdout)
logger = logging.getLogger(__name__)


# ---- Change these two values ----
ROOT = r"C:\Users\akm87\Box\CoganLab\BIDS-1.3_PictureNaming\BIDS"
LOADER_MODULE = "utils.decode_utils"  # e.g. file your_data_loader.py alongside this script

# ---- Experiment settings ----
ROI = "SM_common_AIT"
USE_SUFF = "v2"  # change to the suffix used for your actual decoding anal yses
USE_DIR = None
FULL_TW = [0.0, 1]
ALIGN_TW = [0.0, 1]
DECODE_TW = [0.0, 1]
N_FOLDS = 10
N_ITER = 10
N_JOBS = -1
TAR_IN_TRAIN = False
SHUFFLE_SOURCE_LABELS = True
RANDOM_SOURCE = False
N_COMP_ALIGN = 0.9
N_COMP_DECODE = 0.8
SVM_KERNEL = "rbf"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"


def run_fold(train_idx, test_idx, X, y, y_align, model, aligner):
    """Run one CV fold and return predictions + test indices."""
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, _ = y[train_idx], y[test_idx]
    y_align_train = y_align[train_idx]

    if aligner is not None:
        model.set_align_labels(y_align_train)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return test_idx, y_pred


def aligned_decode(X_tar, y_tar, y_align_tar=None, aligner=None,
                   X_src=None, y_src=None, y_align_src=None,
                   full_tw=None, align_tw=None, decode_tw=None,
                   n_folds=10, n_iter=10, model=None, tar_in_train=True,
                   n_comp_align=0.9, n_comp_decode=0.8, n_jobs=-1):
    if full_tw is None:
        full_tw = [-1, 1]
    if align_tw is None:
        align_tw = [-1, 1]
    if decode_tw is None:
        decode_tw = [-0.5, 0.5]

    if model is None:
        clf = SVC(kernel='rbf', class_weight='balanced')
        model = make_pipeline(
            NaNImputer3D(),
            DimRedReshape(PCA, n_components=n_comp_decode), clf)

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True)
    try:
        list(cv.split(X_tar, y_tar))
    except ValueError:
        cv = KFold(n_splits=n_folds, shuffle=True)

    if y_align_tar is None:
        y_align_tar = y_tar
    if X_src is not None and y_align_src is None:
        y_align_src = y_src

    if X_src is not None and y_src is not None:
        pool = True
        if aligner is None:
            model = crossPtDecoder_sepDimRed(
                list(zip(X_src, y_src, y_align_src)),
                model, tar_in_train=tar_in_train, n_comp=n_comp_align)
        else:
            model = crossPtDecoder_twSepAlign(
                list(zip(X_src, y_src, y_align_src)),
                model, aligner, full_tw, align_tw, decode_tw,
                tar_in_train=tar_in_train, n_comp=n_comp_align)
    else:
        pool = False

    y_pred_all = np.empty((n_iter, len(y_tar)), dtype=y_tar.dtype)
    scores = np.zeros(n_iter)

    for i in tqdm(range(n_iter), desc='Decoding iterations'):
        if pool:
            results = Parallel(n_jobs=n_jobs)(
                delayed(run_fold)(train_idx, test_idx, X_tar, y_tar,
                                  y_align_tar, clone(model), aligner)
                for train_idx, test_idx in cv.split(X_tar, y_tar))
            y_pred_iter = np.empty(len(y_tar), dtype=y_tar.dtype)
            for test_idx, y_pred in results:
                y_pred_iter[test_idx] = y_pred
        else:
            from sklearn.model_selection import cross_val_predict
            y_pred_iter = cross_val_predict(model, X_tar, y_tar, cv=cv,
                                            n_jobs=n_jobs)

        scores[i] = balanced_accuracy_score(y_tar, y_pred_iter)
        logger.info(f'Iteration {i + 1}/{n_iter} - '
                     f'balanced accuracy: {scores[i]:.4f}')
        y_pred_all[i, :] = y_pred_iter

    return scores, y_pred_all




def load_modality(loader, epoch_name):
    X, y = loader(
        ROOT, ROI, epoch_name,
        tmin=FULL_TW[0], tmax=FULL_TW[1],
        use_dir=USE_DIR, use_suff=USE_SUFF,
    )
    # Your loader: (trials, channels, time)
    # Zac's implementation: (trials, time, channels)
    X = np.asarray(X).transpose(0, 2, 1)
    y = np.asarray(y)
    if X.ndim != 3 or len(X) != len(y):
        raise ValueError(f"Invalid shape for {epoch_name}: X={X.shape}, y={y.shape}")
    return X, y


def main():
    loader = getattr(importlib.import_module(LOADER_MODULE), "load_roi_data")
    X_sound, y_sound = load_modality(loader, "stim_sound_LS")
    X_image, y_image = load_modality(loader, "stim_image_LS")
    print(f"Auditory: X={X_sound.shape}, classes={np.unique(y_sound, return_counts=True)}")
    print(f"Visual:   X={X_image.shape}, classes={np.unique(y_image, return_counts=True)}")

    if X_sound.shape[1] != X_image.shape[1]:
        raise ValueError("Source and target must have the same number of timepoints")
    if set(np.unique(y_sound)) != set(np.unique(y_image)):
        raise ValueError("Source and target token labels differ")
    

    # OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for target_name, X_tar, y_tar, source_name, X_src, y_src in [
        ("auditory", X_sound, y_sound, "visual", X_image, y_image),
        ("visual", X_image, y_image, "auditory", X_sound, y_sound),
    ]:
        print(f"\nSource {source_name} -> target {target_name}")
        model = make_pipeline(
            NaNImputer3D(),
            DimRedReshape(PCA, n_components=N_COMP_DECODE),
            SVC(kernel=SVM_KERNEL, class_weight="balanced"),
        )
        # Keep true labels for CCA alignment
        y_align_src = y_src.copy()

        # Optionally shuffle labels used for SVM training
        if SHUFFLE_SOURCE_LABELS:
            y_src_decode = np.random.permutation(y_src)
        else:
            y_src_decode = y_src.copy()
        
        if RANDOM_SOURCE:
                rng = np.random.default_rng(42)
                X_src = rng.standard_normal(size=X_src.shape)

        scores, y_preds = aligned_decode(
            X_tar, y_tar, y_align_tar=y_tar,
            aligner=AlignCCA,
            X_src=[X_src], y_src=[y_src_decode], y_align_src=[y_align_src],
            full_tw=FULL_TW, align_tw=ALIGN_TW, decode_tw=DECODE_TW,
            n_folds=N_FOLDS, n_iter=N_ITER, model=model,
            tar_in_train=TAR_IN_TRAIN,
            n_comp_align=N_COMP_ALIGN,
            n_comp_decode=N_COMP_DECODE,
            n_jobs=N_JOBS,
        )
        # ---- Save results ----

        # Describe experiment settings
        source_type = "random" if RANDOM_SOURCE else "real"
        train_type = "source_only" if not TAR_IN_TRAIN else "source_target"
        shuffle_type = "shuffled" if SHUFFLE_SOURCE_LABELS else "unshuffled"

        time_str = f"{DECODE_TW[0]:g}-{DECODE_TW[1]:g}s"

        stem = (
            f"{ROI}_"
            f"{source_name}_to_{target_name}_"
            f"spatial_"
            f"{SVM_KERNEL}_"
            f"{time_str}_"
            f"{source_type}_"
            f"{train_type}_"
            f"{shuffle_type}"
        )

        # Save balanced accuracy per iteration
        scores_df = pd.DataFrame({
            "iteration": np.arange(1, len(scores) + 1),
            "balanced_accuracy": scores
        })

        # scores_df.to_csv(
        #     OUTPUT_DIR / f"{stem}_scores.csv",
        #     index=False
        # )

        # Save predictions
        preds_df = pd.DataFrame(
            y_preds,
            columns=[str(x) for x in y_tar]
        )

        # preds_df.to_csv(
        #     OUTPUT_DIR / f"{stem}_predictions.csv",
        #     index=False
        # )

        print(
            f"{stem}: "
            f"mean balanced accuracy={np.mean(scores):.4f}, "
            f"SD={np.std(scores):.4f}"
        )


if __name__ == "__main__":
    main()
