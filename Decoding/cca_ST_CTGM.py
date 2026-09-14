import os
# IMPORTANT: set these before numpy/sklearn are imported anywhere in the
# process, including in worker processes. Prevents BLAS thread oversubscription
# when joblib spawns multiple worker processes that each also try to
# multithread linear algebra ops.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from einops import rearrange
from joblib import Parallel, delayed
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from sys import platform
import sys
if platform == 'linux':
    directory = '/hpc/home/akm87/scripts/coganlab_PictureNaming'
    root = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory = 'C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'
    root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

preproc = os.path.join(directory, 'Preprocessing')
utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Decoding')
sys.path.append(preproc)
sys.path.append(utils)
sys.path.append(analysis)
from decode_utils import (load_roi_data, sample_fold, stratified_half_split,
                          get_channel_names, plot_brain_from_weights, tile_brain_plots,
                          plot_combo, plot_tokens, plot_on_average_AM)


def _slice_window(X, start, length):
    """X is (trials, channels, time). Return the time-slice [start, start+length)."""
    return X[:, :, start:start + length]


# ---------------------------------------------------------------------------
# Cross-temporal generalization (CTG) variant of the spatiotemporal CCA
# decoder. Instead of one PCA/CCA/SVM fit over the whole tmin-tmax window,
# we slide a *train* window and, for each one, fit PCA/CCA/SVM once and then
# apply that fitted pipeline to EVERY *test* window (not just the matching
# one). That gives every cell of a train-time x test-time accuracy matrix,
# not just the diagonal, while still only fitting once per train window
# (fit cost ~ O(n_windows), evaluation cost ~ O(n_windows^2)).
# ---------------------------------------------------------------------------
def run_cca_decode_ctg(
    root,
    X1,
    y1,
    X2,
    y2,
    roi1,
    roi2,
    epoch1,
    epoch2,
    tmin,
    tmax,
    window_len_sec,
    window_step_sec,
    pca_var=0.3,
    max_cca_components=10,
    n_splits=10,
    shuff=False,
    use_rand=False,
    repeat=0,
):
    if use_rand:
        # NOTE: independent RandomStates (different seeds) for X1 and X2 --
        # using the same seed for both would make the "random" data for both
        # domains identical whenever X1.shape == X2.shape, which silently
        # defeats the null (see cca_ST_shared_latent_parallel.py for the
        # same bug found there).
        X1 = np.random.RandomState(repeat).randn(*X1.shape)
        X2 = np.random.RandomState(repeat + 10_000).randn(*X2.shape)

    n_trials, n_ch, n_t = X1.shape
    fs = n_t / (tmax - tmin)  # samples per second, assumes uniform sampling
    window_len = max(1, int(round(window_len_sec * fs)))
    window_step = max(1, int(round(window_step_sec * fs)))

    window_starts = list(range(0, n_t - window_len + 1, window_step))
    if len(window_starts) == 0:
        raise ValueError(
            f"window_len_sec={window_len_sec} is longer than the loaded "
            f"epoch ({n_t} samples at {fs:.1f} Hz)."
        )
    # centre time (sec) of each window, handy for labeling the matrix later
    window_centers = [tmin + (s + window_len / 2) / fs for s in window_starts]

    same_roi_epoch = (roi1 == roi2 and epoch1 == epoch2)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=repeat)
    rng = np.random.RandomState(repeat)

    n_win = len(window_starts)
    # acc_cells[i][j] collects one fold accuracy per fold for
    # (train window i, test window j)
    acc_cells = [[[] for _ in range(n_win)] for _ in range(n_win)]

    for tr_idx, te_idx in cv.split(X1, y1):

        X1_tr_full, X1_te_full, y1_tr, y1_te = sample_fold(X1, y1, tr_idx, te_idx)
        X2_tr_full, X2_te_full, y2_tr, y2_te = sample_fold(X2, y2, tr_idx, te_idx)

        if shuff:
            # NOTE: shuffle BOTH domains' training labels independently.
            # Shuffling only y1_tr leaves y2_tr (and anything trained on it)
            # completely real, so any direction that trains on domain 2
            # would have gotten a fake null. Only matters here once a
            # direction-2 decode exists (see the _shared_latent variants
            # below), but fixed here too for consistency.
            y1_tr = rng.permutation(y1_tr)
            y2_tr = rng.permutation(y2_tr)

        for i, train_start in enumerate(window_starts):

            X1_tr = _slice_window(X1_tr_full, train_start, window_len)
            X2_tr = _slice_window(X2_tr_full, train_start, window_len)
            _, _, t1 = X1_tr.shape

            if same_roi_epoch:
                # no PCA/CCA -- just an SVM on the flattened (channel x time)
                # features of this train window
                X1_tr_svm = rearrange(X1_tr, 'o c t -> o (c t)')
                svm = SVC(kernel='linear')
                svm.fit(X1_tr_svm, y1_tr)
                pca2 = None
                cca = None
            else:
                X1_tr_r = rearrange(X1_tr, 'o c t -> (o t) c')
                X2_tr_r = rearrange(X2_tr, 'o c t -> (o t) c')

                pca1 = PCA(n_components=pca_var)
                pca2 = PCA(n_components=pca_var)

                X1_tr_pca = pca1.fit_transform(X1_tr_r)
                X2_tr_pca = pca2.fit_transform(X2_tr_r)

                X1_tr_pca = rearrange(X1_tr_pca, '(o t) c -> o (c t)', t=t1)
                X2_tr_pca = rearrange(X2_tr_pca, '(o t) c -> o (c t)', t=t1)

                n_comp = min(pca1.n_components_, pca2.n_components_, max_cca_components)

                cca = CCA(n_components=n_comp)
                cca.fit(X1_tr_pca, X2_tr_pca)

                X1_tr_cca, _ = cca.transform(X1_tr_pca, X2_tr_pca)

                svm = SVC(kernel='linear')
                svm.fit(X1_tr_cca, y1_tr)

            # ---- apply this train-window's fitted pipeline to every test window ----
            for j, test_start in enumerate(window_starts):

                X2_te = _slice_window(X2_te_full, test_start, window_len)

                if same_roi_epoch:
                    X2_te_svm = rearrange(X2_te, 'o c t -> o (c t)')
                else:
                    X2_te_r = rearrange(X2_te, 'o c t -> (o t) c')
                    X2_te_pca = pca2.transform(X2_te_r)
                    X2_te_pca = rearrange(X2_te_pca, '(o t) c -> o (c t)', t=t1)

                    # CCA.transform's Y-side output only depends on Y and the
                    # fitted y_rotations_, not on the X argument -- so a dummy
                    # X placeholder of the right shape is fine here, since we
                    # only keep the Y-side (X2) transform.
                    dummy_X = np.zeros((X2_te_pca.shape[0], cca.x_weights_.shape[0]))
                    _, X2_te_cca = cca.transform(dummy_X, X2_te_pca)
                    X2_te_svm = X2_te_cca

                pred = svm.predict(X2_te_svm)
                acc_cells[i][j].append(accuracy_score(y2_te, pred))

    # ---- flatten the matrix into one row per (train window, test window) ----
    results = []
    for i, train_start in enumerate(window_starts):
        for j, test_start in enumerate(window_starts):
            fold_acc = acc_cells[i][j]
            results.append({
                'roi1': roi1,
                'roi2': roi2,
                'epoch1': epoch1,
                'epoch2': epoch2,
                'pca_var': pca_var,
                'train_center_sec': window_centers[i],
                'test_center_sec': window_centers[j],
                'train_start_sample': train_start,
                'test_start_sample': test_start,
                'window_len_sec': window_len_sec,
                'mean_acc': np.mean(fold_acc),
                'std_acc': np.std(fold_acc),
                'fold_acc': fold_acc,
                'repeat': repeat,
            })

    return results


# ---------------------------------------------------------------------------
# Shared-latent-space version of run_cca_decode_ctg.
#
# Same idea as run_cca_decode_shared_latent in
# cca_ST_shared_latent_parallel.py: at each train window i, ONE CCA is fit
# on (domain1 @ window i, domain2 @ window i) -- that's the shared latent
# space for this row of the matrix. Both directions are then decoded out of
# that SAME fitted CCA, over every test window j:
#   direction A: train on domain-1 latent scores @ i, test on domain-2
#                latent scores @ j  (matrix indexed [train_i, test_j])
#   direction B: train on domain-2 latent scores @ i, test on domain-1
#                latent scores @ j  (matrix indexed [train_i, test_j])
#
# Both directions' TEST data is re-sliced and re-projected at window j on
# every iteration of the j loop -- this is what actually makes it a
# generalization matrix (rather than one accuracy value repeated across a
# whole row, which is what happens if a domain's test projection is fixed
# to window i and never re-evaluated at j).
#
# NOTE this keeps the *matched-window* CCA fit (fit only ever uses window i
# for both domains, at the diagonal) -- it does not relearn alignment per
# (i, j) pair.
#
# Uses the exact same StratifiedKFold split (same n_splits/random_state per
# repeat) as every other decode function here, so folds/repeats line up
# across variants.
# ---------------------------------------------------------------------------
def run_cca_decode_ctg_shared_latent(
    root,
    X1,
    y1,
    X2,
    y2,
    roi1,
    roi2,
    epoch1,
    epoch2,
    tmin,
    tmax,
    window_len_sec,
    window_step_sec,
    pca_var=0.3,
    max_cca_components=10,
    n_splits=10,
    shuff=False,
    use_rand=False,
    repeat=0,
):
    if use_rand:
        X1 = np.random.RandomState(repeat).randn(*X1.shape)
        X2 = np.random.RandomState(repeat + 1000).randn(*X2.shape)

    n_trials, n_ch, n_t = X1.shape
    fs = n_t / (tmax - tmin)
    window_len = max(1, int(round(window_len_sec * fs)))
    window_step = max(1, int(round(window_step_sec * fs)))

    window_starts = list(range(0, n_t - window_len + 1, window_step))
    if len(window_starts) == 0:
        raise ValueError(
            f"window_len_sec={window_len_sec} is longer than the loaded "
            f"epoch ({n_t} samples at {fs:.1f} Hz)."
        )
    window_centers = [tmin + (s + window_len / 2) / fs for s in window_starts]

    same_roi_epoch = (roi1 == roi2 and epoch1 == epoch2)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=repeat)
    rng = np.random.RandomState(repeat)

    n_win = len(window_starts)
    # separate matrices for each direction
    acc_a = [[[] for _ in range(n_win)] for _ in range(n_win)]  # dom1@i -> dom2@j
    acc_b = [[[] for _ in range(n_win)] for _ in range(n_win)]  # dom2@i -> dom1@j

    for tr_idx, te_idx in cv.split(X1, y1):

        X1_tr_full, X1_te_full, y1_tr, y1_te = sample_fold(X1, y1, tr_idx, te_idx)
        X2_tr_full, X2_te_full, y2_tr, y2_te = sample_fold(X2, y2, tr_idx, te_idx)

        if shuff:
            y1_tr = rng.permutation(y1_tr)
            y2_tr = rng.permutation(y2_tr)

        for i, train_start in enumerate(window_starts):

            X1_tr = _slice_window(X1_tr_full, train_start, window_len)
            X2_tr = _slice_window(X2_tr_full, train_start, window_len)
            _, _, t1 = X1_tr.shape

            if same_roi_epoch:
                # nothing to share a latent space with -- plain same-domain
                # SVM sanity check, matches run_cca_decode_ctg's behavior.
                X1_tr_svm = rearrange(X1_tr, 'o c t -> o (c t)')
                svm = SVC(kernel='linear')
                svm.fit(X1_tr_svm, y1_tr)

                for j, test_start in enumerate(window_starts):
                    X2_te = _slice_window(X2_te_full, test_start, window_len)
                    X2_te_svm = rearrange(X2_te, 'o c t -> o (c t)')
                    pred = svm.predict(X2_te_svm)
                    acc_a[i][j].append(accuracy_score(y2_te, pred))
                continue

            # --- PCA per domain, fit on this row's train window only ---
            X1_tr_r = rearrange(X1_tr, 'o c t -> (o t) c')
            X2_tr_r = rearrange(X2_tr, 'o c t -> (o t) c')

            pca1 = PCA(n_components=pca_var)
            pca2 = PCA(n_components=pca_var)

            X1_tr_pca = pca1.fit_transform(X1_tr_r)
            X2_tr_pca = pca2.fit_transform(X2_tr_r)

            X1_tr_pca = rearrange(X1_tr_pca, '(o t) c -> o (c t)', t=t1)
            X2_tr_pca = rearrange(X2_tr_pca, '(o t) c -> o (c t)', t=t1)

            # --- ONE CCA per row i -- this is the shared latent space for
            # this row, reused for every test window j and BOTH directions ---
            n_comp = min(pca1.n_components_, pca2.n_components_, max_cca_components)
            cca = CCA(n_components=n_comp)
            # cca.fit(X1_tr_pca, X2_tr_pca)
            cca.fit(X2_tr_pca, X1_tr_pca)

            # Z1_tr, Z2_tr = cca.transform(X1_tr_pca, X2_tr_pca)
            Z2_tr, Z1_tr = cca.transform(X2_tr_pca, X1_tr_pca)

            svm_a = SVC(kernel='linear')
            svm_a.fit(Z1_tr, y1_tr)

            svm_b = SVC(kernel='linear')
            svm_b.fit(Z2_tr, y2_tr)

            for j, test_start in enumerate(window_starts):

                # Both domains' test data get re-sliced at window j and
                # re-projected through THIS row's fitted pca1/pca2/cca every
                # iteration -- direction B needs to test whether the
                # alignment learned at window i generalizes to domain-1 data
                # at window j, same as direction A does for domain 2. An
                # earlier version of this function computed domain-1's test
                # projection once per row (at window i only) and reused it
                # for every j, which made direction B's whole row a single
                # repeated diagonal value instead of an actual
                # generalization curve -- fixed here.
                X2_te_j = _slice_window(X2_te_full, test_start, window_len)
                X2_te_j_r = rearrange(X2_te_j, 'o c t -> (o t) c')
                X2_te_j_pca = pca2.transform(X2_te_j_r)
                X2_te_j_pca = rearrange(X2_te_j_pca, '(o t) c -> o (c t)', t=t1)

                X1_te_j = _slice_window(X1_te_full, test_start, window_len)
                X1_te_j_r = rearrange(X1_te_j, 'o c t -> (o t) c')
                X1_te_j_pca = pca1.transform(X1_te_j_r)
                X1_te_j_pca = rearrange(X1_te_j_pca, '(o t) c -> o (c t)', t=t1)

                # x_scores/y_scores are computed independently of one
                # another in sklearn's CCA.transform, so it's safe to pass
                # both domains' real window-j data in one call.
                # Z1_te_j, Z2_te_j = cca.transform(X1_te_j_pca, X2_te_j_pca)
                Z2_te_j, Z1_te_j = cca.transform(X2_te_j_pca, X1_te_j_pca)

                # direction A: trained on dom1@i, tested on dom2@j
                pred_a = svm_a.predict(Z2_te_j)
                acc_a[i][j].append(accuracy_score(y2_te, pred_a))

                # direction B: trained on dom2@i, tested on dom1@j. SAME cca
                # fit as direction A above.
                pred_b = svm_b.predict(Z1_te_j)
                acc_b[i][j].append(accuracy_score(y1_te, pred_b))

    results = []
    for i, train_start in enumerate(window_starts):
        for j, test_start in enumerate(window_starts):
            results.append({
                'roi1': roi1, 'roi2': roi2,
                'epoch1': epoch1, 'epoch2': epoch2,
                'pca_var': pca_var,
                'train_center_sec': window_centers[i],
                'test_center_sec': window_centers[j],
                'train_start_sample': train_start,
                'test_start_sample': test_start,
                'window_len_sec': window_len_sec,
                'mean_acc': np.mean(acc_a[i][j]),
                'std_acc': np.std(acc_a[i][j]),
                'fold_acc': acc_a[i][j],
                'repeat': repeat,
                'direction': f'{roi1}/{epoch1} -> {roi2}/{epoch2}',
            })
            if not same_roi_epoch:
                results.append({
                    'roi1': roi2, 'roi2': roi1,
                    'epoch1': epoch2, 'epoch2': epoch1,
                    'pca_var': pca_var,
                    'train_center_sec': window_centers[i],
                    'test_center_sec': window_centers[j],
                    'train_start_sample': train_start,
                    'test_start_sample': test_start,
                    'window_len_sec': window_len_sec,
                    'mean_acc': np.mean(acc_b[i][j]),
                    'std_acc': np.std(acc_b[i][j]),
                    'fold_acc': acc_b[i][j],
                    'repeat': repeat,
                    'direction': f'{roi2}/{epoch2} -> {roi1}/{epoch1}',
                })

    return results



DECODE_FNS = {
    'ctg': run_cca_decode_ctg,
    'ctg_shared_latent': run_cca_decode_ctg_shared_latent,
}


def _run_job(job):
    job = dict(job)  # shallow copy so we don't mutate the shared dict
    condition = job.pop('condition')
    switch = job.pop('switch')

    decode_fn = DECODE_FNS[switch]
    res = decode_fn(**job)

    # decode_fn may return a single dict (older variants) or a list of dicts
    # (ctg, one row per train/test window pair) -- normalize to a list.
    if isinstance(res, dict):
        res = [res]

    for r in res:
        r['condition'] = condition
    return res


def main(
    root,
    tmin,
    tmax,
    save_dir,
    window_len_sec=0.1,
    window_step_sec=0.05,
    pca_var=0.3,
    out_path='cca_decode_ctg_results.csv',
    n_jobs=-1,
    switch='ctg_shared_latent',
    # keep these small -- cost scales with
    # rois * epoch_pairs * n_repeats * n_windows^2 (per condition)
    rois=None,
    epoch_pairs=None,
    n_repeats=10,       # repeats for the 'real' and 'rand' conditions
    n_perm_shuff=200,   # separate, larger permutation count for the null
                        # distribution -- this is what determines your
                        # smallest achievable p-value (~1/(n_perm_shuff+1)),
                        # so it needs to be much bigger than n_repeats, not
                        # tied to it.
):

    if rois is None:
        # trimmed down from the full 16-pair list in cca_ST_parallel.py --
        # start small, expand once you've confirmed timing/output look right
        rois = [
            # ('all_AIT', 'all_AIT'),
            ('SM_common_AIT', 'SM_common_AIT'),
            # ('SM_image_AIT', 'SM_sound_AIT'),
            # ('SM_sound_AIT', 'SM_image_AIT'),
            # ('sensory_sound_AIT', 'sensory_image_AIT'),
            # ('sensory_image_AIT', 'sensory_sound_AIT'),
            # ('sensory_common_AIT', 'sensory_common_AIT'),
        ]

    if epoch_pairs is None:
        epoch_pairs = [
            ('stim_sound_LS', 'stim_image_LS'),
            ('stim_image_LS', 'stim_sound_LS'),
            # ('go_sound_LS', 'go_image_LS'),
            # ('go_image_LS', 'go_sound_LS'),
        ]

    # -----------------------------------------------------------------
    # 1. Load data once per (roi, epoch) pair, not once per repeat/condition.
    # -----------------------------------------------------------------
    needed_roi_epochs = set()
    for roi1, roi2 in rois:
        for ep1, ep2 in epoch_pairs:
            needed_roi_epochs.add((roi1, ep1))
            needed_roi_epochs.add((roi2, ep2))

    data_cache = {}
    for roi, ep in needed_roi_epochs:
        X, y = load_roi_data(root, roi, ep, tmin=tmin, tmax=tmax, use_suff='v2')
        data_cache[(roi, ep)] = (X, y)

    # -----------------------------------------------------------------
    # 2. Build the flat list of jobs. Each job now returns n_windows^2 rows,
    #    so keep n_repeats / n_perm_shuff / rois / epoch_pairs modest while
    #    testing. Note 'shuff' gets its own (larger) repeat count -- it's
    #    building your null distribution, not estimating a real effect.
    # -----------------------------------------------------------------
    condition_repeats = {
        'real': n_repeats,
        'shuff': n_perm_shuff,
        'rand': n_repeats,
    }
    condition_kwargs = {
        'real': {},
        'shuff': {'shuff': True},
        'rand': {'use_rand': True},
    }

    jobs = []
    seen_pairs = set()
    for roi1, roi2 in rois:
        for ep1, ep2 in epoch_pairs:

            domain_a = (roi1, ep1)
            domain_b = (roi2, ep2)

            # For the shared-latent switch, one job already computes BOTH
            # directions from a single CCA fit per row, so submitting the
            # reversed (roi2,ep2)/(roi1,ep1) pair as a separate job would
            # just duplicate that work. Dedup by unordered pair; skipped
            # for the original single-direction switch so its behavior is
            # unchanged.
            if switch == 'ctg_shared_latent':
                pair_key = frozenset([domain_a, domain_b]) if domain_a != domain_b else (domain_a, domain_b)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

            X1, y1 = data_cache[domain_a]

            if domain_a == domain_b:
                print(f"Using same data for both epochs: {roi1} in {ep1}")
                X2, y2 = X1, y1
            else:
                X2, y2 = data_cache[domain_b]

            for condition, kwargs in condition_kwargs.items():
                for repeat in range(condition_repeats[condition]):
                    jobs.append(dict(
                        root=root, X1=X1, y1=y1, X2=X2, y2=y2,
                        roi1=roi1, roi2=roi2, epoch1=ep1, epoch2=ep2,
                        tmin=tmin, tmax=tmax,
                        window_len_sec=window_len_sec,
                        window_step_sec=window_step_sec,
                        pca_var=pca_var,
                        repeat=repeat, condition=condition,
                        switch=switch,
                        **kwargs,
                    ))

    print(f'Running {len(jobs)} CV jobs (each expands into a train x test '
          f'window matrix) at pca_var={pca_var}, window_len_sec={window_len_sec}, '
          f'window_step_sec={window_step_sec}...')

    # -----------------------------------------------------------------
    # 3. Run in parallel. Each job returns a LIST of rows now.
    # -----------------------------------------------------------------
    nested_results = Parallel(n_jobs=n_jobs, backend='loky', verbose=5)(
        delayed(_run_job)(job) for job in jobs
    )
    all_results = [row for job_rows in nested_results for row in job_rows]

    all_df = pd.DataFrame(all_results)

    # -----------------------------------------------------------------
    # 4. Save.
    # -----------------------------------------------------------------
    full_path = os.path.join(save_dir, out_path)
    all_df.to_csv(full_path, index=False)
    print(f'Saved {len(all_df)} rows to {full_path}')

    return all_df


if __name__ == '__main__':

    save_dir = os.path.join(root, 'derivatives', 'decoding', 'cca-ctg')
    os.makedirs(save_dir, exist_ok=True)

    tmin = -0.5
    tmax = 1

    pca_var = 0.3
    to_save = str(pca_var).split(".")[-1]
    switch = 'ctg_shared_latent'  # or 'ctg' for the original single-direction behavior


    # Start with a coarse, cheap grid to sanity-check timing and the shape
    # of the output before scaling up rois / epoch_pairs / n_repeats /
    # window_step_sec / n_perm_shuff.
    all_df = main(
        root=root,
        tmin=tmin,
        tmax=tmax,
        save_dir=save_dir,
        window_len_sec=0.1,
        window_step_sec=0.05,
        pca_var=pca_var,
        switch=switch,
        out_path=f'cca_decode_ctg_results_LS_pca_{to_save}_stim_shared_opposite.csv',
        n_jobs=-1,
        n_repeats=10,
        n_perm_shuff=200,
    )