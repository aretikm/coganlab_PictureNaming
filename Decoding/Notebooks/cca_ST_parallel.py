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
# Spatiotemporal variant: PCA per channel-timepoint, then flatten to (channel x
# time) features BEFORE CCA.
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
            # if the two ROIs/epochs are different, we don't do PCA/CCA, just train SVM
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

            # flatten (channel x time) BEFORE CCA -- this is the spatiotemporal variant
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
    }


# ---------------------------------------------------------------------------
# Spatial variant: PCA on channels only, CCA on channels only, and
# the (channel x time) flatten happens AFTER CCA, right before the SVM.
# ---------------------------------------------------------------------------
def run_cca_decode_on_chandim(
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

    # seed CV split per-repeat so repeats aren't identical folds
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=repeat)

    # seed the label permutation per-repeat too, for reproducibility
    rng = np.random.RandomState(repeat)

    acc = []

    for tr_idx, te_idx in cv.split(X1, y1):

        X1_tr, X1_te, y1_tr, y1_te = sample_fold(X1, y1, tr_idx, te_idx)
        X2_tr, X2_te, y2_tr, y2_te = sample_fold(X2, y2, tr_idx, te_idx)

        if shuff:
            y1_tr = rng.permutation(y1_tr)

        _, _, t1 = X1_tr.shape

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

        X1_tr_pca_reshaped = rearrange(X1_tr_pca, '(o t) c -> o c t', t=t1)
        X2_tr_pca_reshaped = rearrange(X2_tr_pca, '(o t) c -> o c t', t=t1)
        
        uniq_y = np.unique(y1_tr)
        X1_tr_pca_avg = np.array([X1_tr_pca_reshaped[y1_tr == y].mean(axis=0) for y in uniq_y])
        X2_tr_pca_avg = np.array([X2_tr_pca_reshaped[y1_tr == y].mean(axis=0) for y in uniq_y])
        X1_tr_avg_reshape = rearrange(X1_tr_pca_avg, 'o c t -> (o t) c')
        X2_tr_avg_reshape = rearrange(X2_tr_pca_avg, 'o c t -> (o t) c')

        if roi1 == roi2 and epoch1 == epoch2:
            X1_tr_svm = rearrange(X1_tr_pca, '(o t) c -> o (c t)', t=t1)
            X2_te_svm = rearrange(X2_te_pca, '(o t) c -> o (c t)', t=t1)
        else:
            n_comp = min(
                pca1.n_components_,
                pca2.n_components_,
                max_cca_components
            )

            cca = CCA(n_components=n_comp)

            # cca.fit(X1_tr_pca, X2_tr_pca)
            cca.fit(X1_tr_avg_reshape, X2_tr_avg_reshape)

            X1_tr_cca, _ = cca.transform(
                X1_tr_pca,
                X2_tr_pca
            )

            _, X2_te_cca = cca.transform(
                X1_te_pca,
                X2_te_pca
            )

            X1_tr_svm = rearrange(X1_tr_cca, '(o t) c -> o (c t)', t=t1)
            X2_te_svm = rearrange(X2_te_cca, '(o t) c -> o (c t)', t=t1)

        svm = SVC(kernel='linear')

        svm.fit(X1_tr_svm, y1_tr)

        pred = svm.predict(X2_te_svm)

        acc.append(
            accuracy_score(y2_te, pred)
        )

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
    }


# ---------------------------------------------------------------------------
# Noise-injection variant: identical to run_cca_decode, but adds relative
# Gaussian noise to X2 (the test-domain data) before running CV. Used to test
# whether the sound-test-set quality explains the image->sound vs sound->image
# accuracy asymmetry. Does not modify run_cca_decode or its behavior.
# ---------------------------------------------------------------------------
def run_cca_decode_noisy_x2(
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
    noise_std=0.0,   # fraction of each channel's own std, added as Gaussian noise to X2
):
    if noise_std > 0:
        # per-channel std over obs and time, so noise scale matches each
        # channel's own signal amplitude rather than one global constant
        noise_rng = np.random.RandomState(repeat + 10_000)  # offset avoids colliding with other RNGs downstream
        ch_std = X2.std(axis=(0, 2), keepdims=True)  # shape (1, c, 1)
        X2 = X2 + noise_rng.randn(*X2.shape) * ch_std * noise_std

    res = run_cca_decode(
        root=root,
        X1=X1, y1=y1, X2=X2, y2=y2,
        roi1=roi1, roi2=roi2,
        epoch1=epoch1, epoch2=epoch2,
        tmin=tmin, tmax=tmax,
        pca_var=pca_var,
        max_cca_components=max_cca_components,
        n_splits=n_splits,
        shuff=shuff,
        use_rand=use_rand,
        repeat=repeat,
    )
    res['noise_std'] = noise_std
    return res


# ---------------------------------------------------------------------------
# Map each `switch` value to the decode function it should run. Add new
# entries here if you add more variants later.
# ---------------------------------------------------------------------------
DECODE_FNS = {
    'spatial': run_cca_decode_on_chandim,
    'spatiotemporal': run_cca_decode,
    'spatiotemporal_noisy_x2': run_cca_decode_noisy_x2
}


# ---------------------------------------------------------------------------
# Worker wrapper: dispatches to the correct decode function based on
# `switch`, and tags the result with `condition` (real / shuff / rand) so
# everything can live in one combined DataFrame. `pca_var` is already
# passed through as a normal kwarg and comes back as a column from the
# return dict above.
# ---------------------------------------------------------------------------
def _run_job(job):
    job = dict(job)  # shallow copy so we don't mutate the shared dict
    condition = job.pop('condition')
    switch = job.pop('switch')

    decode_fn = DECODE_FNS[switch]
    res = decode_fn(**job)
    res['condition'] = condition
    return res


def main(
    root,
    tmin,
    tmax,
    save_dir,
    switch='spatial',     # 'spatial' -> run_cca_decode
                           # 'spatiotemporal' -> run_cca_decode_on_chandim
    pca_var=0.3,
    out_path='cca_decode_results.csv',
    n_jobs=-1,
):

    if switch not in DECODE_FNS:
        raise ValueError(f"switch must be one of {list(DECODE_FNS)}, got {switch!r}")

    rois = [
        # ('all_AIT', 'all_AIT'),
        ('SM_common_AIT', 'SM_common_AIT'),
        # ('motor_common_AIT', 'motor_common_AIT'),
        # ('sensory_common_AIT', 'sensory_common_AIT'),

        # ('sensory_sound_AIT', 'sensory_sound_AIT'),
        # ('sensory_image_AIT', 'sensory_image_AIT'),
        # ('sensory_sound_AIT', 'sensory_image_AIT'),
        # ('sensory_image_AIT', 'sensory_sound_AIT'),

        # ('SM_sound_AIT', 'SM_sound_AIT'),
        # ('SM_image_AIT', 'SM_image_AIT'),
        # ('SM_sound_AIT', 'SM_image_AIT'),
        # ('SM_image_AIT', 'SM_sound_AIT'),

        # ('motor_sound_AIT', 'motor_sound_AIT'),
        # ('motor_image_AIT', 'motor_image_AIT'),
        # ('motor_sound_AIT', 'motor_image_AIT'),
        # ('motor_image_AIT', 'motor_sound_AIT'),
    ]

    epoch_pairs = [
        # ('stim_sound_LS', 'stim_image_LS'),
        ('stim_image_LS', 'stim_sound_LS'),
        # ('stim_sound_LS', 'stim_sound_LS'),
        # ('stim_image_LS', 'stim_image_LS'),

        # ('stim_sound_JL', 'stim_image_JL'),
        # ('stim_image_JL', 'stim_sound_JL'),
        # ('stim_sound_JL', 'stim_sound_JL'),
        # ('stim_image_JL', 'stim_image_JL'),
    ]

    noise_levels = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0] if switch == 'spatiotemporal_noisy_x2' else [0.0]

    n_repeats = 50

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
    # 2. Build the flat list of jobs: one per (roi pair, epoch pair, repeat,
    #    condition), all at this single pca_var. Each (X, y) array is
    #    reused across many jobs; loky will memmap large arrays
    #    automatically rather than re-pickling them on every dispatch.
    # -----------------------------------------------------------------
    jobs = []
    for roi1, roi2 in rois:
        for ep1, ep2 in epoch_pairs:
            
            X1, y1 = data_cache[(roi1, ep1)]

            if ep1 == ep2 and roi1 == roi2:
                print(f"Using same data for both epochs: {roi1} in {ep1}")
                X2, y2 = X1, y1
            else:
                X2, y2 = data_cache[(roi2, ep2)]

            # for repeat in range(n_repeats):
            #     for condition, kwargs in [
            #         ('real',  {}),
            #         ('shuff', {'shuff': True}),
            #         ('rand',  {'use_rand': True}),
            #     ]:
            #         jobs.append(dict(
            #             root=root, X1=X1, y1=y1, X2=X2, y2=y2,
            #             roi1=roi1, roi2=roi2, epoch1=ep1, epoch2=ep2,
            #             tmin=tmin, tmax=tmax,
            #             pca_var=pca_var,
            #             repeat=repeat, condition=condition,
            #             switch=switch,
            #             **kwargs,
            #         ))

            for noise_std in noise_levels:
                for repeat in range(n_repeats):
                    for condition, kwargs in [
                        ('real',  {}),
                        ('shuff', {'shuff': True}),
                        ('rand',  {'use_rand': True}),
                    ]:
                        job = dict(
                            root=root, X1=X1, y1=y1, X2=X2, y2=y2,
                            roi1=roi1, roi2=roi2, epoch1=ep1, epoch2=ep2,
                            tmin=tmin, tmax=tmax,
                            pca_var=pca_var,
                            repeat=repeat, condition=condition,
                            switch=switch,
                            **kwargs,
                        )
                        if switch == 'spatiotemporal_noisy_x2':
                            job['noise_std'] = noise_std
                        jobs.append(job)

    print(f'Running {len(jobs)} jobs at pca_var={pca_var}...')

    # -----------------------------------------------------------------
    # 3. Run in parallel.
    # -----------------------------------------------------------------
    all_results = Parallel(n_jobs=n_jobs, backend='loky', verbose=5)(
        delayed(_run_job)(job) for job in jobs
    )

    all_df = pd.DataFrame(all_results)

    # -----------------------------------------------------------------
    # 4. Save.
    # -----------------------------------------------------------------
    full_path = os.path.join(save_dir, out_path)
    all_df.to_csv(full_path, index=False)
    print(f'Saved {len(all_df)} rows to {full_path}')

    return all_df


if __name__ == '__main__':

    switch = 'spatiotemporal_noisy_x2'  # or 'spatiotemporal'

    if switch == 'spatial':
        save_fold = 'cca-c'
    elif switch == 'spatiotemporal':
        save_fold = 'cca-ct'
    elif switch == 'spatiotemporal_noisy_x2':
        save_fold = 'cca-ct-noisy'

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
        out_path=f'cca_decode_results_LS_pca_{to_save}.csv',
        n_jobs=-1,
    )