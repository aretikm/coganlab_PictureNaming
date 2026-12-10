"""Run pooled spatial CCA experiments with cross-fitted source alignment.

Copy of run_spatial_cca.py that uses aligned_decode_split: within every target
CV fold, source trials are split into N_ALIGN_FOLDS stratified folds; each
fold is aligned by a CCA fit on the other folds, so no source trial is aligned
by a mapping that saw it, and all source trials are still used for training.

SLURM array task IDs enumerate ROI x direction x kernel x condition
(run with --list to see the mapping and the number of tasks).

Each iteration's score is the mean over N_SPLITS_PER_ITER CV/alignment splits.

Results go to BIDS/derivatives/decoding/spatial_CCA_split (or
$CCA_SPLIT_OUTPUT_DIR), so the original spatial_CCA results are untouched.

Examples:
  python run_spatial_cca_split.py --list
  python run_spatial_cca_split.py --task-id 0 --root /path/to/BIDS
  python run_spatial_cca_split.py --all --root /path/to/BIDS --n-jobs 4
"""
import argparse
import importlib
import logging
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from utils.decoders import DimRedReshape, NaNImputer3D
from utils.align_cca import AlignCCA
from spatial_cca_split_functions import aligned_decode_split

ROIS = ["SM_common_AIT", "sensory_sound_AIT", "sensory_image_AIT", "SM_sound_AIT", "SM_image_AIT", "all_AIT"]
# ROIS = ["all_AIT"]

DIRECTIONS = ["visual_to_auditory", "auditory_to_visual"]
KERNELS = ["linear"]  # CCA is kernel-independent; linear only for the n_comp_align sweep
CONDITIONS = ["real", "random_source", "shuffled_data"]
FULL_TW = (0.0, 1.0)
ALIGN_TW = (0.0, 1.0)
DECODE_TW = (0.0, 1.0)
N_FOLDS = 10
N_ITER = 10  # default; override with --n-iter
# Every iteration's score is the mean over this many independent CV/alignment
# splits (same source draw), so single iterations aren't dominated by split luck.
N_SPLITS_PER_ITER = 10
TAR_IN_TRAIN = False
N_COMP_ALIGN = 0.9  # default; override with --n-comp-align (int = n PCs, float < 1 = variance fraction)
N_COMP_DECODE = 0.8
N_ALIGN_FOLDS = 5  # K: each source CCA is fit on (K-1)/K of the source trials
USE_SUFF = "v2"
USE_DIR = None
LOADER_MODULE = "utils.decode_utils"
RANDOM_SEED = 42
LOCAL_BIDS_ROOT = r"C:\Users\akm87\Box\CoganLab\BIDS-1.3_PictureNaming\BIDS"
OUTPUT_SUBDIR = "spatial_CCA_split"

# Consistent across kernels and controls for each ROI/direction.
TASKS = [(roi, direction, kernel, condition)
         for roi in ROIS for direction in DIRECTIONS
         for kernel in KERNELS for condition in CONDITIONS]


def parse_n_comp(value):
    """Parse --n-comp-align: "5" -> 5 (number of PCs), "0.9" -> 0.9 (variance fraction)."""
    v = float(value)
    if v >= 1:
        if not v.is_integer():
            raise argparse.ArgumentTypeError("n_comp_align >= 1 must be a whole number")
        return int(v)
    if v <= 0:
        raise argparse.ArgumentTypeError("n_comp_align must be > 0")
    return v


def load_modality(loader, root, roi, epoch_name):
    X, y = loader(root, roi, epoch_name, tmin=FULL_TW[0], tmax=FULL_TW[1],
                  use_dir=USE_DIR, use_suff=USE_SUFF)
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 3 or X.shape[0] != len(y):
        raise ValueError(f"Invalid {roi}/{epoch_name} shapes: X={X.shape}, y={y.shape}")
    return X.transpose(0, 2, 1), y  # trials, time, channels


def run_task_split(task_id, args):
    roi, direction, kernel, condition = TASKS[task_id]
    source_name, target_name = direction.split('_to_')
    print(f"TASK {task_id}/{len(TASKS)-1}: {roi} | {direction} | {kernel} | "
          f"{condition} | cross-fit K={N_ALIGN_FOLDS}", flush=True)

    loader = getattr(importlib.import_module(args.loader_module), "load_roi_data")
    X_sound, y_sound = load_modality(loader, args.root, roi, "stim_sound_LS")
    X_image, y_image = load_modality(loader, args.root, roi, "stim_image_LS")
    if X_sound.shape[1] != X_image.shape[1]:
        raise ValueError(f"{roi}: auditory/visual timepoint counts differ")
    if set(np.unique(y_sound)) != set(np.unique(y_image)):
        raise ValueError(f"{roi}: auditory/visual token labels differ")
    if direction == "visual_to_auditory":
        X_src, y_src, X_tar, y_tar = X_image, y_image, X_sound, y_sound
    else:
        X_src, y_src, X_tar, y_tar = X_sound, y_sound, X_image, y_image
    print(f"Source={X_src.shape}; target={X_tar.shape}", flush=True)

    # A fixed ROI/direction seed ensures identical controls for linear and RBF.
    roi_idx = ROIS.index(roi)
    direction_idx = DIRECTIONS.index(direction)
    seed = RANDOM_SEED + roi_idx * 100 + direction_idx

    model = make_pipeline(
        NaNImputer3D(),
        DimRedReshape(PCA, n_components=N_COMP_DECODE),
        SVC(kernel=kernel, class_weight="balanced"),
    )
    scores, y_preds, canon_corrs, rep_scores = aligned_decode_split(
        X_tar, y_tar, X_src=[X_src], y_src=[y_src.copy()], aligner=AlignCCA,
        y_align_tar=y_tar, y_align_src=[y_src.copy()],
        full_tw=list(FULL_TW), align_tw=list(ALIGN_TW), decode_tw=list(DECODE_TW),
        n_folds=N_FOLDS, n_iter=args.n_iter, model=model,
        tar_in_train=TAR_IN_TRAIN, n_comp_align=args.n_comp_align,
        n_comp_decode=N_COMP_DECODE, n_jobs=args.n_jobs,
        control=condition, random_seed=seed, n_align_folds=N_ALIGN_FOLDS,
        n_reps=N_SPLITS_PER_ITER,
    )

    out = (Path(args.output_dir).expanduser() if args.output_dir
           else Path(args.root).expanduser() / "derivatives" / "decoding" / OUTPUT_SUBDIR)
    # One subfolder per alignment dimensionality, e.g. .../ncomp_5;
    # non-default iteration counts get their own folder, e.g. .../ncomp_20_iter200
    sub = f"ncomp_{args.n_comp_align}"
    if args.n_iter != N_ITER:
        sub += f"_iter{args.n_iter}"
    out = (out / sub).resolve()
    out.mkdir(parents=True, exist_ok=True)
    time_str = f"{DECODE_TW[0]:g}-{DECODE_TW[1]:g}s"
    direction_short = {"visual_to_auditory": "V2A", "auditory_to_visual": "A2V"}[direction]
    condition_short = {"real": "real", "shuffled_labels": "shuff", "random_source": "rand",
                       "shuffled_alignment": "shuff_align", "shuffled_data": "shuff_data"}[condition]
    stem = f"{roi}_{direction_short}_{kernel}_{time_str}_{condition_short}"
    metadata = dict(task_id=task_id, roi=roi, source=source_name,
                    target=target_name, direction=direction, kernel=kernel,
                    condition=condition, n_source_trials=len(y_src),
                    n_target_trials=len(y_tar), n_folds=N_FOLDS, n_iter=args.n_iter,
                    tar_in_train=TAR_IN_TRAIN, n_comp_align=args.n_comp_align,
                    n_comp_decode=N_COMP_DECODE, full_tw=str(FULL_TW),
                    align_tw=str(ALIGN_TW), decode_tw=str(DECODE_TW),
                    use_suff=USE_SUFF, random_seed=seed,
                    fresh_control_each_iteration=(condition != "real"),
                    align_split="crossfit", n_align_folds=N_ALIGN_FOLDS,
                    n_splits_per_iter=N_SPLITS_PER_ITER)
    # balanced_accuracy = mean over the N_SPLITS_PER_ITER splits of each iteration;
    # split_sd = how much those splits disagreed
    score_df = pd.DataFrame([
        {**metadata, "iteration": i, "balanced_accuracy": float(score),
         "split_sd": float(np.std(rep_scores[i - 1]))}
        for i, score in enumerate(scores, 1)
    ])
    # Keep predictions by target trial position, with true labels saved separately.
    pred_df = pd.DataFrame(y_preds, columns=[f"trial_{j:04d}" for j in range(len(y_tar))])
    pred_df.insert(0, "split", np.tile(np.arange(1, N_SPLITS_PER_ITER + 1), len(scores)))
    pred_df.insert(0, "iteration", np.repeat(np.arange(1, len(scores) + 1), N_SPLITS_PER_ITER))
    score_df.to_csv(out / f"{stem}_scores.csv", index=False)
    pred_df.to_csv(out / f"{stem}_predictions.csv", index=False)
    pd.DataFrame({"trial": np.arange(len(y_tar)), "true_label": y_tar}).to_csv(
        out / f"{stem}_true_labels.csv", index=False)
    # Canonical correlations per iteration/fold/alignment fold/component.
    cc_df = pd.DataFrame(canon_corrs)
    for key in ("roi", "direction", "kernel", "condition"):
        cc_df.insert(0, key, metadata[key])
    cc_df.to_csv(out / f"{stem}_canon_corrs.csv", index=False)
    print(f"Saved {stem} to {out}: mean={np.mean(scores):.4f}, SD={np.std(scores):.4f}", flush=True)
    if len(cc_df):
        first = cc_df[cc_df["component"] == 1]["canon_corr"]
        print(f"Canonical corrs: mean all={cc_df['canon_corr'].mean():.3f}, "
              f"mean 1st comp={first.mean():.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--task-id", type=int, default=None,
                       help=f"0..{len(TASKS)-1}; overrides SLURM_ARRAY_TASK_ID")
    group.add_argument("--all", action="store_true", help="Run all configurations sequentially")
    group.add_argument("--list", action="store_true", help="Print task mapping")
    parser.add_argument("--root", default=os.environ.get("CCA_DATA_ROOT", LOCAL_BIDS_ROOT if os.name == "nt" else None),
                        help="BIDS root; defaults to local Windows path on Windows or CCA_DATA_ROOT")
    parser.add_argument("--loader-module", default=LOADER_MODULE)
    # Separate env var from run_spatial_cca.py (CCA_OUTPUT_DIR) so the
    # original spatial_CCA results are never overwritten.
    parser.add_argument("--output-dir", default=os.environ.get("CCA_SPLIT_OUTPUT_DIR"),
                        help=f"Optional override; default: BIDS/derivatives/decoding/{OUTPUT_SUBDIR}")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel CV workers within one task")
    parser.add_argument("--n-comp-align", type=parse_n_comp, default=N_COMP_ALIGN,
                        help="Alignment PCA components: integer = number of PCs, float < 1 = variance fraction. Results go to an ncomp_<value> subfolder.")
    parser.add_argument("--n-iter", type=int, default=N_ITER,
                        help=f"Decoding iterations (default {N_ITER}). Non-default values add an _iter<N> suffix to the output subfolder.")    args = parser.parse_args()
    if args.list:
        for i, task in enumerate(TASKS):
            print(i, *task, sep="\t")
        return
    if not args.root:
        parser.error("Set --root to the DCC BIDS path or export CCA_DATA_ROOT")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    task_ids = range(len(TASKS)) if args.all else [
        args.task_id if args.task_id is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))]
    for task_id in task_ids:
        if not 0 <= task_id < len(TASKS):
            parser.error(f"task ID must be 0..{len(TASKS)-1}")
        run_task_split(task_id, args)


if __name__ == "__main__":
    main()
