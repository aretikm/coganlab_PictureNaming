"""Spatial CCA decoding with cross-fitted source alignment.

Copy of spatial_cca_functions.py / Zac's crossPtDecoder_twSepAlign with one
change: source trials used to FIT the CCA are never the trials that the CCA
mapping is applied to for SVM training.

Why: in the original pipeline, the CCA is fit on class-averaged source
trajectories, and the SVM is then trained on those same source trials. With
many alignment dimensions, CCA can map ANY source class means (even noise) onto
the target's class means, so the SVM learns the target's class structure
regardless of the source data (random-source / shuffled-data controls decode as
well as real data).

Cross-fitting (within every target CV fold):
  1. Split source trials into K stratified alignment folds (redrawn each fold).
  2. For each alignment fold k: fit CCA on the other K-1 folds (vs. the target
     training fold), and use it to align fold k only.
  3. Stack the aligned folds: every source trial is aligned by a mapping that
     never saw it, and all source trials are still used to train the SVM.

All mappings project into the same space (the target training fold's PCA
space), so the aligned folds can be pooled.

The original utils/ modules are imported but not modified.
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
from utils.crossPt_decoders import crossPtDecoder, compute_fill_values, impute_nans
from spatial_cca_functions import shuffle_data_trials
logger = logging.getLogger(__name__)

CONTROLS = ("real", "shuffled_labels", "random_source", "shuffled_alignment",
            "shuffled_data")


class crossPtDecoder_twSepAlignSplit(crossPtDecoder):
    """Copy of crossPtDecoder_twSepAlign with cross-fitted source alignment.

    Identical to Zac's class (imputation, PCA, time windows, pooling, test
    preprocessing) except in preprocess_train, where each source trial is
    aligned by a CCA fit on the OTHER source trials (see module docstring).

    Extra parameters:
        n_align_folds (int): K, number of source alignment folds. Each CCA is
            fit on (K-1)/K of the source trials.
        split_seed (int or None): seed for the source alignment split. Set per
            target CV fold by run_fold_split so the split is redrawn each fold.
    """

    def __init__(self, cross_pt_data, decoder, aligner, tw_full, tw_align,
                 tw_decode, dim_red=PCA, n_comp=0.8, tar_in_train=True,
                 n_align_folds=5, split_seed=None):
        self.cross_pt_data = cross_pt_data
        self.decoder = decoder
        self.dim_red = dim_red
        self.n_comp = n_comp
        self.aligner = aligner
        self.tw_full = tw_full
        self.tw_align = tw_align
        self.tw_decode = tw_decode
        self.tar_in_train = tar_in_train
        self.n_align_folds = n_align_folds
        self.split_seed = split_seed
        self.y_align = None

        self.cross_pt_cache = None
        self.tar_dr = None

    def build_cross_patient_cache(self):
        """Precompute PCA-reduced source features once (unchanged from Zac's).

        PCA is unsupervised, so fitting it on all source trials does not leak
        labels into the alignment.
        """
        if self.cross_pt_cache is not None:
            return self.cross_pt_cache

        cache = {}
        for i, (X, y, y_align) in enumerate(self.cross_pt_data):
            fill_means, fill_stds = compute_fill_values(X)
            X = impute_nans(X, fill_means, fill_stds, noise_scale=0.1)

            t_data = self.get_time_range(X.shape[1])
            align_idx = self.get_time_idx(t_data, self.tw_align)

            X_r = X[:, align_idx, :].reshape(-1, X.shape[-1])

            pca = self.dim_red(n_components=self.n_comp).fit(X_r)
            X_dr = pca.transform(X_r)
            X_dr = X_dr.reshape(X.shape[0], -1, X_dr.shape[-1])

            cache[i] = {
                "pca": pca,
                "X_align": X_dr,
                "y": y,
                "y_align": y_align,
            }
        self.cross_pt_cache = cache
        return cache

    def _source_align_splits(self, y_align_src, rng):
        """Stratified K-fold split of source trials by their alignment labels."""
        seed = int(rng.integers(0, 2**31 - 1))
        skf = StratifiedKFold(n_splits=self.n_align_folds, shuffle=True,
                              random_state=seed)
        try:
            return list(skf.split(np.zeros(len(y_align_src)), y_align_src))
        except ValueError:
            # Fewer trials per class than folds: fall back to unstratified.
            kf = KFold(n_splits=self.n_align_folds, shuffle=True,
                       random_state=seed)
            return list(kf.split(np.zeros(len(y_align_src))))

    def preprocess_train(self, X, y):
        cache = self.build_cross_patient_cache()
        cross_pt_trials = [x.shape[0] for x, _, _ in self.cross_pt_data]

        # --- Target: unchanged from Zac's ---------------------------------
        self.fill_means, self.channel_stds = compute_fill_values(X)
        X = impute_nans(X, self.fill_means, self.channel_stds, noise_scale=0.1)

        t_data = self.get_time_range(X.shape[1])
        align_idx = self.get_time_idx(t_data, self.tw_align)
        X_tar_r = X[:, align_idx, :].reshape(-1, X.shape[-1])
        tar_dr = self.dim_red(n_components=self.n_comp)
        X_tar_dr_align = tar_dr.fit_transform(X_tar_r)
        X_tar_dr_align = X_tar_dr_align.reshape(X.shape[0], -1,
                                                X_tar_dr_align.shape[-1])
        self.tar_dr = tar_dr

        y_align = self.get_align_labels()
        if y_align is None:
            y_align = y

        decode_idx = self.get_time_idx(t_data, self.tw_decode)
        X_tar_r = X[:, decode_idx, :].reshape(-1, X.shape[-1])
        X_tar_dr = self.tar_dr.transform(X_tar_r)
        X_tar_dr = X_tar_dr.reshape(X.shape[0], -1, X_tar_dr.shape[-1])

        # --- Source: cross-fitted alignment (the only change) --------------
        rng = np.random.default_rng(self.split_seed)
        self.algns = []
        self.algn_info = []  # (source index, alignment fold) per aligner
        X_algn_dr = []
        for (i, info) in cache.items():
            # Source decode-window features (same imputation as Zac's).
            X_src = self.cross_pt_data[i][0].copy()
            fill_means_src, channel_stds_src = compute_fill_values(X_src)
            X_src = impute_nans(X_src, fill_means_src, channel_stds_src)
            X_r = X_src[:, decode_idx, :].reshape(-1, X_src.shape[-1])
            X_dec = info["pca"].transform(X_r)
            X_dec = X_dec.reshape(cross_pt_trials[i], -1, X_dec.shape[-1])

            X_aligned = np.empty(
                (cross_pt_trials[i], X_dec.shape[1], X_tar_dr.shape[-1]))
            splits = self._source_align_splits(np.asarray(info["y_align"]), rng)
            for k, (fit_idx, held_idx) in enumerate(splits):
                algn = self.aligner()
                algn.fit(X_tar_dr_align, info["X_align"][fit_idx],
                         y_align, np.asarray(info["y_align"])[fit_idx])
                X_aligned[held_idx] = algn.transform(X_dec[held_idx])
                self.algns.append(algn)
                self.algn_info.append((i, k))
            X_algn_dr.append(X_aligned)

        # --- Pooling: unchanged from Zac's ---------------------------------
        if self.tar_in_train:
            X_pool = np.vstack([X_tar_dr] + X_algn_dr)
            y_pool = np.hstack([y] + [info["y"] for info in cache.values()])
        else:
            X_pool = np.vstack(X_algn_dr)
            y_pool = np.hstack([info["y"] for info in cache.values()])

        return X_pool, y_pool

    def preprocess_test(self, X):
        # Unchanged from Zac's.
        self.fill_means, self.channel_stds = compute_fill_values(X)
        X = impute_nans(X, self.fill_means, self.channel_stds, noise_scale=0.1)

        t_data = self.get_time_range(X.shape[1])
        decode_idx = self.get_time_idx(t_data, self.tw_decode)
        X_r = X[:, decode_idx, :].reshape(-1, X.shape[-1])
        X_dr = self.tar_dr.transform(X_r)
        return X_dr.reshape(X.shape[0], -1)

    def get_time_range(self, n_pts):
        return np.linspace(self.tw_full[0], self.tw_full[1], n_pts)

    def get_time_idx(self, t_data, tw):
        return np.where((t_data >= tw[0]) & (t_data <= tw[1]))[0]

    def get_align_labels(self):
        return self.y_align

    def set_align_labels(self, y_align):
        self.y_align = y_align


def run_fold_split(train_idx, test_idx, X, y, y_align, model, split_seed):
    """Run one target CV fold with a freshly drawn source alignment split."""
    X_train, X_test = X[train_idx], X[test_idx]
    y_train = y[train_idx]

    model.set_align_labels(y_align[train_idx])
    model.set_params(split_seed=split_seed)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # One entry per fitted aligner: (source index, alignment fold, corrs).
    canon_corrs = [(src, k, np.asarray(algn.canon_corrs).copy())
                   for (src, k), algn in zip(model.algn_info, model.algns)]
    return test_idx, y_pred, canon_corrs


def aligned_decode_split(X_tar, y_tar, X_src, y_src, aligner,
                         y_align_tar=None, y_align_src=None,
                         full_tw=None, align_tw=None, decode_tw=None,
                         n_folds=10, n_iter=10, model=None, tar_in_train=True,
                         n_comp_align=0.9, n_comp_decode=0.8, n_jobs=-1,
                         control="real", random_seed=42, n_align_folds=5,
                         n_reps=1):
    """Copy of aligned_decode using crossPtDecoder_twSepAlignSplit.

    Requires source data and an aligner (the no-alignment / target-only paths
    of aligned_decode are not included).

    n_reps (M): split repetitions per iteration. Each iteration draws its
    source data ONCE (fresh noise / shuffle for controls), then runs M
    independent target-CV + source-alignment splits on it; the iteration's
    score is the mean balanced accuracy over the M splits. This averages out
    split variability within each null draw, so control iterations and Real
    are the same statistic (mean over M splits). n_reps=1 = original behavior.

    Returns (scores, y_pred_all, canon_corr_records, rep_scores):
        scores: (n_iter,) mean over reps
        y_pred_all: (n_iter * n_reps, n_trials), row = (iteration, rep)
        canon_corr_records: records for rep 1 only (keeps files small)
        rep_scores: (n_iter, n_reps)
    """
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
    if y_align_src is None:
        y_align_src = y_src
    if control not in CONTROLS:
        raise ValueError(f"Unknown control: {control}")
    if aligner is None or X_src is None or y_src is None:
        raise ValueError("aligned_decode_split requires source data and an aligner")
    rng = np.random.default_rng(random_seed)

    if n_reps < 1:
        raise ValueError("n_reps must be >= 1")
    y_pred_all = np.empty((n_iter, n_reps, len(y_tar)), dtype=y_tar.dtype)
    rep_scores = np.zeros((n_iter, n_reps))
    scores = np.zeros(n_iter)
    # Long-format records: one per (iteration, fold, source, align fold, component),
    # from the first split repetition only.
    canon_corr_records = []

    for i in tqdm(range(n_iter), desc='Decoding iterations'):
        # Controls are regenerated ONCE per CV iteration (as in aligned_decode).
        if control == "random_source":
            iter_X_src = [rng.standard_normal(size=x.shape) for x in X_src]
        elif control == "shuffled_data":
            iter_X_src = [shuffle_data_trials(x, rng) for x in X_src]
        else:
            iter_X_src = X_src

        iter_y_src = ([rng.permutation(y) for y in y_src]
                      if control == "shuffled_labels" else y_src)
        iter_y_align_src = ([rng.permutation(y) for y in y_align_src]
                            if control == "shuffled_alignment" else y_align_src)

        iter_model = crossPtDecoder_twSepAlignSplit(
            list(zip(iter_X_src, iter_y_src, iter_y_align_src)), model,
            aligner, full_tw, align_tw, decode_tw,
            tar_in_train=tar_in_train, n_comp=n_comp_align,
            n_align_folds=n_align_folds)

        # M split repetitions on the SAME source draw; all (rep, fold) jobs
        # run in one parallel batch.
        tasks = []
        for rep in range(n_reps):
            splits = list(cv.split(X_tar, y_tar))
            # A different source alignment split for every target CV fold.
            split_seeds = rng.integers(0, 2**31 - 1, size=len(splits))
            tasks += [(rep, fold, train_idx, test_idx, int(seed))
                      for fold, ((train_idx, test_idx), seed)
                      in enumerate(zip(splits, split_seeds))]
        results = Parallel(n_jobs=n_jobs)(
            delayed(run_fold_split)(train_idx, test_idx, X_tar, y_tar,
                                    y_align_tar, clone(iter_model), seed)
            for _, _, train_idx, test_idx, seed in tasks)

        for (rep, fold, _, _, _), (test_idx, y_pred, fold_ccs) in zip(tasks, results):
            y_pred_all[i, rep, test_idx] = y_pred
            if rep != 0:
                continue
            for src_idx, align_fold, ccs in fold_ccs:
                for comp, cc in enumerate(ccs):
                    canon_corr_records.append(dict(
                        iteration=i + 1, fold=fold + 1, source=src_idx,
                        align_fold=align_fold + 1, component=comp + 1,
                        canon_corr=float(cc)))

        iter_ccs = [r["canon_corr"] for r in canon_corr_records
                    if r["iteration"] == i + 1]
        if iter_ccs:
            top = [r["canon_corr"] for r in canon_corr_records
                   if r["iteration"] == i + 1 and r["component"] <= 3]
            logger.info(f'Iteration {i + 1}/{n_iter} - canonical corrs: '
                        f'mean={np.mean(iter_ccs):.3f}, '
                        f'mean top-3={np.mean(top):.3f}')

        rep_scores[i] = [balanced_accuracy_score(y_tar, y_pred_all[i, r])
                         for r in range(n_reps)]
        scores[i] = rep_scores[i].mean()
        rep_msg = (f' (mean of {n_reps} splits, SD={rep_scores[i].std():.4f})'
                   if n_reps > 1 else '')
        logger.info(f'Iteration {i + 1}/{n_iter} - '
                    f'balanced accuracy: {scores[i]:.4f}{rep_msg}')

    return (scores, y_pred_all.reshape(n_iter * n_reps, len(y_tar)),
            canon_corr_records, rep_scores)
