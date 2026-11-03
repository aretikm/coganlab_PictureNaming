"""Temporal CCA source-to-target decoding for pooled auditory/visual electrodes.

Place alongside run_pooled_cca.py; keep Zac's utils/ unchanged.
Unlike Zac's feature-space alignment, this variant aligns TIME dimensions
while keeping the same electrode identities in source and target.

The target fold is held out during alignment and classifier fitting. As in
Zac's design, the entire source dataset is used in every target fold.
"""

import importlib
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from utils.decoders import DimRedReshape, NaNImputer3D
from utils.crossPt_decoders import (
    crossPtDecoder, compute_fill_values, impute_nans,
)
from utils.align_cca import CCA_align

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', stream=sys.stdout)
logger = logging.getLogger(__name__)

ROOT = r"C:\Users\akm87\Box\CoganLab\BIDS-1.3_PictureNaming\BIDS"
LOADER_MODULE = "utils.decode_utils"

ROI = "SM_common_AIT"
USE_SUFF = "v2"
USE_DIR = None
FULL_TW = [0.0, 1.75]
ALIGN_TW = [0.0, 1.75]
DECODE_TW = [0.0, 1.75]
N_FOLDS = 10
N_ITER = 10
N_JOBS = -1
TAR_IN_TRAIN = False
SHUFFLE_SOURCE_LABELS = False
RANDOM_SOURCE = False
RANDOM_SEED = 42
N_COMP_DECODE = 0.8
SVM_KERNEL = "rbf"
OUTPUT_DIR = Path(__file__).resolve().parent / "results_temporal"


class TemporalAlignCCA:
    """Fit Zac's CCA_align on condition-averaged electrode × time data.

    Matched observations are (token, electrode) pairs, not (token, time)
    pairs. The learned map transforms source timepoints into target
    timepoints. Does not mix electrodes.
    """

    def fit(self, X_tar, X_src, y_tar, y_src):
        # X: trials × time × electrodes; both must have matching electrodes.
        if X_tar.shape[1:] != X_src.shape[1:]:
            raise ValueError('Temporal CCA needs matched timepoints AND electrode order/count.')
        shared = np.intersect1d(np.unique(y_tar), np.unique(y_src))
        if len(shared) < 2:
            raise ValueError('At least two shared token labels are required.')
        # Each observation is a matched (class, electrode) pair.
        A = np.stack([X_tar[y_tar == label].mean(axis=0).T for label in shared])
        B = np.stack([X_src[y_src == label].mean(axis=0).T for label in shared])
        A = A.reshape(-1, X_tar.shape[1])  # (classes * electrodes, time)
        B = B.reshape(-1, X_src.shape[1])
        self.M_tar, self.M_src, self.canon_corrs = CCA_align(A.T.copy(), B.T.copy())
        self.time_map = self.M_src @ np.linalg.pinv(self.M_tar)
        return self

    def transform(self, X):
        # time_map: source time × target time
        return np.einsum('ntc,ts->nsc', X, self.time_map, optimize=True)


class TemporalCrossDecoder(crossPtDecoder):
    """Minimal temporal counterpart of Zac's crossPtDecoder_twSepAlign.

    Keeps Zac's imputation, downstream PCA+SVM, target-fold CV, and
    source/target training option. Replaces spatial PCA+CCA alignment with
    temporal CCA directly on matched electrodes.
    """

    def __init__(self, cross_pt_data, decoder, tw_full, tw_align, tw_decode,
                 tar_in_train=True):
        self.cross_pt_data = cross_pt_data
        self.decoder = decoder
        self.tw_full = tw_full
        self.tw_align = tw_align
        self.tw_decode = tw_decode
        self.tar_in_train = tar_in_train
        self.y_align = None

    def set_align_labels(self, labels):
        self.y_align = labels

    def _time_idx(self, n_times, window):
        t = np.linspace(self.tw_full[0], self.tw_full[1], n_times)
        return np.flatnonzero((t >= window[0]) & (t <= window[1]))

    def preprocess_train(self, X, y):
        if not np.allclose(self.tw_align, self.tw_decode):
            raise ValueError('Temporal CCA currently requires ALIGN_TW == DECODE_TW.')
        tar_mean, tar_std = compute_fill_values(X)
        X_tar = impute_nans(X, tar_mean, tar_std, noise_scale=0.1)
        idx = self._time_idx(X.shape[1], self.tw_align)
        X_tar = X_tar[:, idx, :]
        y_align_tar = y if self.y_align is None else self.y_align

        aligned_src = []
        src_labels = []
        for X_src, y_src, y_align_src in self.cross_pt_data:
            if X_src.shape[2] != X.shape[2]:
                raise ValueError('Temporal CCA requires identical electrodes across modalities.')
            src_mean, src_std = compute_fill_values(X_src)
            # Same imputation approach as Zac's source alignment cache.
            X_src_align = impute_nans(X_src, src_mean, src_std, noise_scale=0.1)[:, idx, :]
            algn = TemporalAlignCCA().fit(X_tar, X_src_align, y_align_tar, y_align_src)
            # Same non-noisy source decoding imputation as Zac.
            X_src_decode = impute_nans(X_src, src_mean, src_std)[:, idx, :]
            aligned_src.append(algn.transform(X_src_decode))
            src_labels.append(y_src)

        if self.tar_in_train:
            return np.concatenate([X_tar] + aligned_src), np.concatenate([y] + src_labels)
        return np.concatenate(aligned_src), np.concatenate(src_labels)

    def preprocess_test(self, X):
        # Preserve Zac's test-set imputation behavior for direct comparison.
        means, stds = compute_fill_values(X)
        X = impute_nans(X, means, stds, noise_scale=0.1)
        idx = self._time_idx(X.shape[1], self.tw_decode)
        return X[:, idx, :]


def run_fold(train_idx, test_idx, X, y, y_align, model, aligner):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train = y[train_idx]
    y_align_train = y_align[train_idx]
    if aligner is not None:
        model.set_align_labels(y_align_train)
    model.fit(X_train, y_train)
    return test_idx, model.predict(X_test)


def aligned_decode(X_tar, y_tar, y_align_tar=None, aligner=TemporalAlignCCA,
                   X_src=None, y_src=None, y_align_src=None,
                   full_tw=None, align_tw=None, decode_tw=None,
                   n_folds=10, n_iter=10, model=None, tar_in_train=False,
                   n_jobs=-1):
    if y_align_tar is None:
        y_align_tar = y_tar
    if y_align_src is None:
        y_align_src = y_src
    if model is None:
        model = make_pipeline(NaNImputer3D(), DimRedReshape(PCA, n_components=N_COMP_DECODE),
                              SVC(kernel='rbf', class_weight='balanced'))
    model = TemporalCrossDecoder(list(zip(X_src, y_src, y_align_src)), model,
                                 full_tw, align_tw, decode_tw, tar_in_train=tar_in_train)
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True)
    try:
        list(cv.split(X_tar, y_tar))
    except ValueError:
        cv = KFold(n_splits=n_folds, shuffle=True)
    y_pred_all = np.empty((n_iter, len(y_tar)), dtype=y_tar.dtype)
    scores = np.zeros(n_iter)
    for i in tqdm(range(n_iter), desc='Decoding iterations'):
        results = Parallel(n_jobs=n_jobs)(
            delayed(run_fold)(train_idx, test_idx, X_tar, y_tar,
                              y_align_tar, clone(model), aligner)
            for train_idx, test_idx in cv.split(X_tar, y_tar)
        )
        y_pred_iter = np.empty(len(y_tar), dtype=y_tar.dtype)
        for test_idx, pred in results:
            y_pred_iter[test_idx] = pred
        scores[i] = balanced_accuracy_score(y_tar, y_pred_iter)
        logger.info(f'Iteration {i + 1}/{n_iter} - balanced accuracy: {scores[i]:.4f}')
        y_pred_all[i, :] = y_pred_iter
    return scores, y_pred_all


def load_modality(loader, epoch_name):
    X, y = loader(ROOT, ROI, epoch_name, tmin=FULL_TW[0], tmax=FULL_TW[1],
                  use_dir=USE_DIR, use_suff=USE_SUFF)
    X = np.asarray(X).transpose(0, 2, 1)
    y = np.asarray(y)
    if X.ndim != 3 or len(X) != len(y):
        raise ValueError(f'Invalid data for {epoch_name}: {X.shape}, {y.shape}')
    return X, y


def main():
    loader = getattr(importlib.import_module(LOADER_MODULE), 'load_roi_data')
    X_sound, y_sound = load_modality(loader, 'stim_sound_LS')
    X_image, y_image = load_modality(loader, 'stim_image_LS')
    print(f'Auditory: X={X_sound.shape}, classes={np.unique(y_sound, return_counts=True)}')
    print(f'Visual: X={X_image.shape}, classes={np.unique(y_image, return_counts=True)}')
    if X_sound.shape[1:] != X_image.shape[1:]:
        raise ValueError('Temporal CCA needs same timepoints and matching electrodes in both epochs.')
    if set(np.unique(y_sound)) != set(np.unique(y_image)):
        raise ValueError('Token labels differ across modalities.')

    rng = np.random.default_rng(RANDOM_SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for target_name, X_tar, y_tar, source_name, X_src, y_src in [
        ('auditory', X_sound, y_sound, 'visual', X_image, y_image),
        ('visual', X_image, y_image, 'auditory', X_sound, y_sound),
    ]:
        print(f'\nSource {source_name} -> target {target_name}')
        model = make_pipeline(NaNImputer3D(),
                              DimRedReshape(PCA, n_components=N_COMP_DECODE),
                              SVC(kernel=SVM_KERNEL, class_weight='balanced'))
        y_align_src = y_src.copy()
        y_src_decode = rng.permutation(y_src) if SHUFFLE_SOURCE_LABELS else y_src.copy()
        if RANDOM_SOURCE:
            X_src = rng.standard_normal(X_src.shape)
        scores, preds = aligned_decode(
            X_tar, y_tar, y_align_tar=y_tar,
            X_src=[X_src], y_src=[y_src_decode], y_align_src=[y_align_src],
            full_tw=FULL_TW, align_tw=ALIGN_TW, decode_tw=DECODE_TW,
            n_folds=N_FOLDS, n_iter=N_ITER, model=model,
            tar_in_train=TAR_IN_TRAIN, n_jobs=N_JOBS,
        )
        stem = f'{ROI}_{source_name}_to_{target_name}_temporal'
        if RANDOM_SOURCE:
            stem += '_random_source'
        if SHUFFLE_SOURCE_LABELS:
            stem += '_shuffled_labels'
        if TAR_IN_TRAIN:
            stem += '_with_target_train'
        pd.DataFrame({'iteration': np.arange(1, len(scores) + 1),
                      'balanced_accuracy': scores}).to_csv(
            OUTPUT_DIR / f'{stem}_scores.csv', index=False)
        pd.DataFrame(preds, columns=[str(x) for x in y_tar]).to_csv(
            OUTPUT_DIR / f'{stem}_predictions.csv', index=False)
        print(f'{stem}: mean balanced accuracy={scores.mean():.4f}, SD={scores.std():.4f}')


if __name__ == '__main__':
    main()
