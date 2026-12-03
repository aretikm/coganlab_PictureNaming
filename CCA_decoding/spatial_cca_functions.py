"""Reusable spatial CCA decoding functions, retaining Zac's implementation.

Requires the existing unchanged utils/ modules in the same project folder.
"""
import logging
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.base import clone
from utils.decoders import DimRedReshape, NaNImputer3D
from utils.align_cca import AlignCCA
from utils.crossPt_decoders import crossPtDecoder_sepDimRed, crossPtDecoder_twSepAlign
logger = logging.getLogger(__name__)

def run_fold(train_idx, test_idx, X, y, y_align, model, aligner):
    """Run one CV fold and return predictions + test indices."""
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, _ = y[train_idx], y[test_idx]
    y_align_train = y_align[train_idx]

    if aligner is not None:
        model.set_align_labels(y_align_train)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Canonical correlations of each fitted source->target aligner (one array
    # per source dataset). Empty when no aligner is used.
    canon_corrs = [np.asarray(algn.canon_corrs).copy()
                   for algn in getattr(model, "algns", [])]
    return test_idx, y_pred, canon_corrs


def aligned_decode(X_tar, y_tar, y_align_tar=None, aligner=None,
                   X_src=None, y_src=None, y_align_src=None,
                   full_tw=None, align_tw=None, decode_tw=None,
                   n_folds=10, n_iter=10, model=None, tar_in_train=True,
                   n_comp_align=0.9, n_comp_decode=0.8, n_jobs=-1,
                   control="real", random_seed=42):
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

    base_model = model
    if control not in ("real", "shuffled_labels", "random_source", "shuffled_alignment", "shuffled_data"):
        raise ValueError(f"Unknown control: {control}")
    if control != "real" and (X_src is None or y_src is None):
        raise ValueError("Controls require source data and labels")
    rng = np.random.default_rng(random_seed)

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
    # Long-format records: one per (iteration, fold, source, component).
    canon_corr_records = []

    for i in tqdm(range(n_iter), desc='Decoding iterations'):
        # For controls, regenerate source data or labels ONCE per CV iteration.
        # Every fold in that iteration sees the same control source dataset.
        if pool and control != "real":
            if control == "random_source":
                iter_X_src = [
                    rng.standard_normal(size=x.shape) for x in X_src
                ]
            elif control == "shuffled_data":
                iter_X_src = [shuffle_data_trials(x, rng) for x in X_src]
            else:
                iter_X_src = X_src

            iter_y_src = (
                [rng.permutation(y) for y in y_src]
                if control == "shuffled_labels" else y_src
            )

            iter_y_align_src = (
                [rng.permutation(y) for y in y_align_src]
                if control == "shuffled_alignment" else y_align_src
            )

            source_data = list(zip(iter_X_src, iter_y_src, iter_y_align_src))
            
            if aligner is None:
                iter_model = crossPtDecoder_sepDimRed(
                    source_data, base_model,
                    tar_in_train=tar_in_train, n_comp=n_comp_align)
            else:
                iter_model = crossPtDecoder_twSepAlign(
                    source_data, base_model, aligner,
                    full_tw, align_tw, decode_tw,
                    tar_in_train=tar_in_train, n_comp=n_comp_align)
        else:
            iter_model = model

        if pool:
            results = Parallel(n_jobs=n_jobs)(
                delayed(run_fold)(train_idx, test_idx, X_tar, y_tar,
                                  y_align_tar, clone(iter_model), aligner)
                for train_idx, test_idx in cv.split(X_tar, y_tar))
            y_pred_iter = np.empty(len(y_tar), dtype=y_tar.dtype)
            for fold, (test_idx, y_pred, fold_ccs) in enumerate(results):
                y_pred_iter[test_idx] = y_pred
                for src_idx, ccs in enumerate(fold_ccs):
                    for comp, cc in enumerate(ccs):
                        canon_corr_records.append(dict(
                            iteration=i + 1, fold=fold + 1, source=src_idx,
                            component=comp + 1, canon_corr=float(cc)))
            iter_ccs = [r["canon_corr"] for r in canon_corr_records
                        if r["iteration"] == i + 1]
            if iter_ccs:
                top = [r["canon_corr"] for r in canon_corr_records
                       if r["iteration"] == i + 1 and r["component"] <= 3]
                logger.info(f'Iteration {i + 1}/{n_iter} - canonical corrs: '
                            f'mean={np.mean(iter_ccs):.3f}, '
                            f'mean top-3={np.mean(top):.3f}, '
                            f'n_comp/fold={len(iter_ccs) // len(results)}')
        else:
            from sklearn.model_selection import cross_val_predict
            y_pred_iter = cross_val_predict(model, X_tar, y_tar, cv=cv,
                                            n_jobs=n_jobs)

        scores[i] = balanced_accuracy_score(y_tar, y_pred_iter)
        logger.info(f'Iteration {i + 1}/{n_iter} - '
                     f'balanced accuracy: {scores[i]:.4f}')
        y_pred_all[i, :] = y_pred_iter

    return scores, y_pred_all, canon_corr_records


def shuffle_data_trials(X, rng):
    """Randomly permute source trials, independent of their labels.

    An unconstrained permutation destroys the trial-label correspondence.
    (A "no trial keeps its own class" derangement does NOT: each class mean
    becomes a sign-flipped, scaled copy of the true class mean, which CCA
    undoes, leaking label information into the control.)
    """
    return X[rng.permutation(X.shape[0])]