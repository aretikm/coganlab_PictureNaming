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
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
    root = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'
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


# ---------------------------------------------------------------------------
# Spatiotemporal variant (unchanged from cca_ST_parallel.py): PCA per
# channel-timepoint, then flatten to (channel x time) features BEFORE CCA.
# One CCA per fold, decoding only 1 -> 2.
# ---------------------------------------------------------------------------
def run_cca_decode(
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
    pca_var=0.3,
    max_cca_components=10,
    n_splits=10,
    shuff=False,
    use_rand=False,
    repeat=0,
):

    if use_rand:
        X1 = np.random.RandomState(repeat).randn(*X1.shape)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=repeat)
    rng = np.random.RandomState(repeat)

    acc = []

    for tr_idx, te_idx in cv.split(X1, y1):

        X1_tr, X1_te, y1_tr, y1_te = sample_fold(X1, y1, tr_idx, te_idx)
        X2_tr, X2_te, y2_tr, y2_te = sample_fold(X2, y2, tr_idx, te_idx)

        if shuff:
            y1_tr = rng.permutation(y1_tr)

        _, _, t1 = X1_tr.shape

        if roi1 == roi2 and epoch1 == epoch2:
            X1_tr_svm = rearrange(X1_tr, 'o c t -> o (c t)')
            X2_te_svm = rearrange(X2_te, 'o c t -> o (c t)')
        else:
            X1_tr_r = rearrange(X1_tr, 'o c t -> (o t) c')
            X2_tr_r = rearrange(X2_tr, 'o c t -> (o t) c')
            X1_te_r = rearrange(X1_te, 'o c t -> (o t) c')
            X2_te_r = rearrange(X2_te, 'o c t -> (o t) c')

            pca1 = PCA(n_components=pca_var)
            pca2 = PCA(n_components=pca_var)

            X1_tr_pca = pca1.fit_transform(X1_tr_r)
            X2_tr_pca = pca2.fit_transform(X2_tr_r)

            X1_te_pca = pca1.transform(X1_te_r)
            X2_te_pca = pca2.transform(X2_te_r)

            X1_tr_pca = rearrange(X1_tr_pca, '(o t) c -> o (c t)', t=t1)
            X2_tr_pca = rearrange(X2_tr_pca, '(o t) c -> o (c t)', t=t1)
            X1_te_pca = rearrange(X1_te_pca, '(o t) c -> o (c t)', t=t1)
            X2_te_pca = rearrange(X2_te_pca, '(o t) c -> o (c t)', t=t1)

            n_comp = min(pca1.n_components_, pca2.n_components_, max_cca_components)

            cca = CCA(n_components=n_comp)
            cca.fit(X1_tr_pca, X2_tr_pca)

            X1_tr_cca, _ = cca.transform(X1_tr_pca, X2_tr_pca)
            _, X2_te_cca = cca.transform(X1_te_pca, X2_te_pca)
            X1_tr_svm = X1_tr_cca
            X2_te_svm = X2_te_cca

        svm = SVC(kernel='linear')
        svm.fit(X1_tr_svm, y1_tr)

        pred = svm.predict(X2_te_svm)

        acc.append(accuracy_score(y2_te, pred))

    return {
        'roi1': roi1,
        'roi2': roi2,
        'epoch1': epoch1,
        'epoch2': epoch2,
        'pca_var': pca_var,
        'mean_acc': np.mean(acc),
        'std_acc': np.std(acc),
        'fold_acc': acc,
        'repeat': repeat,
        'direction': f'{roi1}/{epoch1} -> {roi2}/{epoch2}',
    }


# ---------------------------------------------------------------------------
# NEW: shared-latent-space spatiotemporal variant.
#
# The key difference from run_cca_decode above: we fit ONE CCA per fold on
# (domain1, domain2) training data -- that CCA defines a single shared
# latent space. We then project BOTH domains, BOTH train and test, into
# THAT SAME space, and decode in both directions out of it:
#   direction A: train SVM on domain-1 latent scores, test on domain-2 latent scores
#   direction B: train SVM on domain-2 latent scores, test on domain-1 latent scores
#
# This is different from calling run_cca_decode twice with domain1/domain2
# swapped, because that would fit two *separate* CCA models (one per call),
# each defining its own latent space. Here both directions come out of the
# exact same fitted CCA, which is what makes the "shared" latent space
# comparison meaningful (e.g. for later plotting canonical variates).
#
# Returns a LIST of result dicts (one per direction, or just one for the
# same-domain sanity-check case) so `_run_job` / `main` can flatten them
# into the results DataFrame.
# ---------------------------------------------------------------------------
def run_cca_decode_shared_latent(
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
    pca_var=0.3,
    max_cca_components=10,
    n_splits=10,
    shuff=False,
    use_rand=False,
    repeat=0,
):
    def pair_by_label(X1, y1, X2, y2, rng):
        i1_all, i2_all = [], []
        for c in np.unique(y1):
            i1 = np.flatnonzero(y1 == c)
            i2 = np.flatnonzero(y2 == c)
            n = min(len(i1), len(i2))
            i1_all.append(rng.choice(i1, n, replace=False))
            i2_all.append(rng.choice(i2, n, replace=False))
        i1 = np.concatenate(i1_all); i2 = np.concatenate(i2_all)
        return X1[i1], y1[i1], X2[i2], y2[i2]

    same_domain = (roi1 == roi2 and epoch1 == epoch2)

    # Pair trials across domains by label, with a fresh seeded pairing per repeat.
    # For the same-domain case, X2 must be the SAME ordering as X1 -- otherwise
    # tr_idx/te_idx would point at different trials and test trials could leak
    # into training.
    X1, y1, X2, y2 = pair_by_label(X1, y1, X2, y2, np.random.RandomState(repeat))
    if same_domain:
        X2, y2 = X1, y1
    assert np.array_equal(y1, y2)

    def _fold_loop(X1a, X2a):
        """Run the CV loop on (X1a, X2a); returns (acc_a_to_b, acc_b_to_a)."""
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=repeat)
        rng = np.random.RandomState(repeat)

        acc_a_to_b = []  # domain 1 -> domain 2
        acc_b_to_a = []  # domain 2 -> domain 1

        for tr_idx, te_idx in cv.split(X1a, y1):

            X1_tr, X1_te, y1_tr, y1_te = sample_fold(X1a, y1, tr_idx, te_idx)
            X2_tr, X2_te, y2_tr, y2_te = sample_fold(X2a, y2, tr_idx, te_idx)

            if shuff:
                y1_tr = rng.permutation(y1_tr)
                y2_tr = rng.permutation(y2_tr)


            _, _, t1 = X1_tr.shape

            if same_domain:
                # nothing to share a latent space with -- just the plain
                # same-domain SVM sanity check, same as run_cca_decode.
                X1_tr_svm = rearrange(X1_tr, 'o c t -> o (c t)')
                X2_te_svm = rearrange(X2_te, 'o c t -> o (c t)')

                svm = SVC(kernel='linear')
                svm.fit(X1_tr_svm, y1_tr)
                pred = svm.predict(X2_te_svm)
                acc_a_to_b.append(accuracy_score(y2_te, pred))
                continue

            # --- Step 1: flatten to (obs*time, chan) so PCA is per-channel-timepoint ---
            X1_tr_r = rearrange(X1_tr, 'o c t -> (o t) c')
            X2_tr_r = rearrange(X2_tr, 'o c t -> (o t) c')
            X1_te_r = rearrange(X1_te, 'o c t -> (o t) c')
            X2_te_r = rearrange(X2_te, 'o c t -> (o t) c')

            # --- Step 2: PCA per domain, fit on train only ---
            pca1 = PCA(n_components=pca_var)
            pca2 = PCA(n_components=pca_var)

            X1_tr_pca = pca1.fit_transform(X1_tr_r)
            X2_tr_pca = pca2.fit_transform(X2_tr_r)
            X1_te_pca = pca1.transform(X1_te_r)
            X2_te_pca = pca2.transform(X2_te_r)

            # --- Step 3: flatten (channel x time) BEFORE CCA -- spatiotemporal variant ---
            X1_tr_pca = rearrange(X1_tr_pca, '(o t) c -> o (c t)', t=t1)
            X2_tr_pca = rearrange(X2_tr_pca, '(o t) c -> o (c t)', t=t1)
            X1_te_pca = rearrange(X1_te_pca, '(o t) c -> o (c t)', t=t1)
            X2_te_pca = rearrange(X2_te_pca, '(o t) c -> o (c t)', t=t1)

            # --- Step 4: fit ONE CCA -- this defines the shared latent space ---
            n_comp = min(pca1.n_components_, pca2.n_components_, max_cca_components)
            cca = CCA(n_components=n_comp)
            cca.fit(X1_tr_pca, X2_tr_pca)

            # --- Step 5: project everything (train + test, both domains) into
            # that SAME shared space. cca.transform(X, Y) returns (x_scores, y_scores)
            # using the rotations learned from the single fit above.
            Z1_tr, Z2_tr = cca.transform(X1_tr_pca, X2_tr_pca)
            Z1_te, Z2_te = cca.transform(X1_te_pca, X2_te_pca)

            # --- Step 6: decode direction A -- train on domain-1 latent scores,
            # test on domain-2 latent scores ---
            svm_a = SVC(kernel='linear')
            svm_a.fit(Z1_tr, y1_tr)
            pred_a = svm_a.predict(Z2_te)
            acc_a_to_b.append(accuracy_score(y2_te, pred_a))

            # --- Step 7: decode direction B -- train on domain-2 latent scores,
            # test on domain-1 latent scores. SAME cca fit as direction A. ---
            svm_b = SVC(kernel='linear')
            svm_b.fit(Z2_tr, y2_tr)
            pred_b = svm_b.predict(Z1_te)
            acc_b_to_a.append(accuracy_score(y1_te, pred_b))

        return acc_a_to_b, acc_b_to_a

    # -----------------------------------------------------------------
    # Random-data null: only the TRAINING domain is replaced with noise;
    # the test domain stays real. The two directions train on different
    # domains, so they need two separate runs (two separate CCA fits):
    #   A (1 -> 2): X1 random, X2 real  -> keep acc_a_to_b only
    #   B (2 -> 1): X1 real,  X2 random -> keep acc_b_to_a only
    # -----------------------------------------------------------------
    if use_rand:
        X1_rand = np.random.RandomState(repeat).randn(*X1.shape)
        if same_domain:
            acc_a_to_b, acc_b_to_a = _fold_loop(X1_rand, X1)
        else:
            X2_rand = np.random.RandomState(repeat + 1000).randn(*X2.shape)
            acc_a_to_b, _ = _fold_loop(X1_rand, X2)
            _, acc_b_to_a = _fold_loop(X1, X2_rand)
    else:
        acc_a_to_b, acc_b_to_a = _fold_loop(X1, X2)

    if same_domain:
        return [{
            'roi1': roi1, 'roi2': roi2,
            'epoch1': epoch1, 'epoch2': epoch2,
            'pca_var': pca_var,
            'mean_acc': np.mean(acc_a_to_b),
            'std_acc': np.std(acc_a_to_b),
            'fold_acc': acc_a_to_b,
            'repeat': repeat,
            'direction': f'{roi1}/{epoch1} (same domain)',
        }]

    return [
        {
            'roi1': roi1, 'roi2': roi2,
            'epoch1': epoch1, 'epoch2': epoch2,
            'pca_var': pca_var,
            'mean_acc': np.mean(acc_a_to_b),
            'std_acc': np.std(acc_a_to_b),
            'fold_acc': acc_a_to_b,
            'repeat': repeat,
            'direction': f'{roi1}/{epoch1} -> {roi2}/{epoch2}',
        },
        {
            'roi1': roi2, 'roi2': roi1,
            'epoch1': epoch2, 'epoch2': epoch1,
            'pca_var': pca_var,
            'mean_acc': np.mean(acc_b_to_a),
            'std_acc': np.std(acc_b_to_a),
            'fold_acc': acc_b_to_a,
            'repeat': repeat,
            'direction': f'{roi2}/{epoch2} -> {roi1}/{epoch1}',
        },
    ]


# ---------------------------------------------------------------------------
# Map each `switch` value to the decode function it should run. Add new
# entries here if you add more variants later.
# ---------------------------------------------------------------------------
DECODE_FNS = {
    'spatiotemporal': run_cca_decode,
    'spatiotemporal_shared_latent': run_cca_decode_shared_latent,
}


# ---------------------------------------------------------------------------
# Worker wrapper: dispatches to the correct decode function based on
# `switch`, and tags the result(s) with `condition` (real / shuff / rand) so
# everything can live in one combined DataFrame. Decode functions may return
# either a single dict (old-style) or a list of dicts (new shared-latent
# style, one dict per direction) -- this always normalizes to a list so
# `main` can flatten uniformly.
# ---------------------------------------------------------------------------
def _run_job(job):
    job = dict(job)  # shallow copy so we don't mutate the shared dict
    condition = job.pop('condition')
    switch = job.pop('switch')

    decode_fn = DECODE_FNS[switch]
    res = decode_fn(**job)

    res_list = res if isinstance(res, list) else [res]
    for r in res_list:
        r['condition'] = condition
    return res_list


def main(
    root,
    tmin,
    tmax,
    save_dir,
    switch='spatiotemporal_shared_latent',
    pca_var=0.3,
    out_path='cca_decode_results.csv',
    n_jobs=-1,
):

    if switch not in DECODE_FNS:
        raise ValueError(f"switch must be one of {list(DECODE_FNS)}, got {switch!r}")

    rois = [
        ('SM_common_AIT', 'SM_common_AIT'),
        ('sensory_sound_AIT', 'sensory_sound_AIT'),
        ('sensory_image_AIT', 'sensory_image_AIT'),
        ('SM_sound_AIT', 'SM_sound_AIT'),
        ('SM_image_AIT', 'SM_image_AIT'),
        # ('all_elecs', 'all_elecs')
    ]

    epoch_pairs = [
        ('stim_image_LS', 'stim_sound_LS'),
        ('stim_sound_LS', 'stim_image_LS'),
        
    ]

    n_repeats = 100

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
    # 2. Build the flat list of jobs.
    #
    # For the shared-latent switch, a single job already computes BOTH
    # directions (A->B and B->A) from one shared CCA fit, so we only need
    # to submit each *unordered* (domain1, domain2) pair once -- e.g.
    # ('sensory_sound_AIT','stim_sound_LS') vs ('sensory_image_AIT','stim_image_LS')
    # should be one job, not two. `seen_pairs` below dedupes that; for the
    # old single-direction `switch`, dedup is skipped so behavior is
    # unchanged from cca_ST_parallel.py.
    # -----------------------------------------------------------------
    jobs = []
    seen_pairs = set()
    for roi1, roi2 in rois:
        for ep1, ep2 in epoch_pairs:

            domain_a = (roi1, ep1)
            domain_b = (roi2, ep2)

            if switch == 'spatiotemporal_shared_latent':
                pair_key = frozenset([domain_a, domain_b]) if domain_a != domain_b else (domain_a, domain_b)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

            X1, y1 = data_cache[domain_a]

            if domain_a == domain_b:
                print(f"Using same data for both domains: {roi1} in {ep1}")
                X2, y2 = X1, y1
            else:
                X2, y2 = data_cache[domain_b]

            for repeat in range(n_repeats):
                for condition, kwargs in [
                    ('real',  {}),
                    ('shuff', {'shuff': True}),
                    ('rand',  {'use_rand': True}),
                ]:
                    jobs.append(dict(
                        root=root, X1=X1, y1=y1, X2=X2, y2=y2,
                        roi1=roi1, roi2=roi2, epoch1=ep1, epoch2=ep2,
                        tmin=tmin, tmax=tmax,
                        pca_var=pca_var,
                        repeat=repeat, condition=condition,
                        switch=switch,
                        **kwargs,
                    ))

    print(f'Running {len(jobs)} jobs at pca_var={pca_var}...')

    # -----------------------------------------------------------------
    # 3. Run in parallel. Each job now returns a LIST of result dicts
    # (1 for same-domain / old-style, 2 for shared-latent cross-domain),
    # so flatten before building the DataFrame.
    # -----------------------------------------------------------------
    raw_results = Parallel(n_jobs=n_jobs, backend='loky', verbose=5)(
        delayed(_run_job)(job) for job in jobs
    )
    all_results = [r for job_result in raw_results for r in job_result]

    all_df = pd.DataFrame(all_results)

    # -----------------------------------------------------------------
    # 4. Save.
    # -----------------------------------------------------------------
    full_path = os.path.join(save_dir, out_path)
    all_df.to_csv(full_path, index=False)
    print(f'Saved {len(all_df)} rows to {full_path}')

    return all_df


if __name__ == '__main__':

    switch = 'spatiotemporal_shared_latent'  # or 'spatiotemporal' for the original single-direction behavior

    if switch == 'spatiotemporal':
        save_fold = 'cca-ct'
    elif switch == 'spatiotemporal_shared_latent':
        save_fold = 'cca-ct-shared-latent'

    save_dir = os.path.join(root, 'derivatives', 'decoding', save_fold)
    os.makedirs(save_dir, exist_ok=True)

    tmin = 0
    tmax = 1

    pca_var = 0.3  # change this and re-run for each value you want to test
    to_save = str(pca_var).split(".")[-1]

    all_df = main(
        root=root,
        tmin=tmin,
        tmax=tmax,
        save_dir=save_dir,
        switch=switch,
        pca_var=pca_var,
        out_path=f'cca_decode_results_LS_pca_{to_save}_testRAND.csv',
        n_jobs=-1,
    )