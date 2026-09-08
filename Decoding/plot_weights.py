"""
decoding_pipeline.py
====================

Consolidated SVM / CCA decoding, Haufe-pattern weight plotting, and movie
generation pipeline.

This module assumes the following project-specific utilities are importable
from your existing codebase (NOT redefined here):

    - sample_fold(X, y, train_idx, test_idx)
    - load_roi_data(root, roi, epoch, tmin, tmax, use_suff, return_chans=True)
    - plot_on_average_AM(...)                (brain-surface single-electrode plotting)
    - get_color(condition_name)
    - subject_to_info, force2frame           (from ieeg.viz.mri)
    - get_sub_dir                            (from ieeg.viz.mri)
    - Brain                                  (from surfer / pysurfer or mne.viz.Brain)

Everything else -- decoders, stats, per-frame plotting, frame-stacking,
and movie assembly -- lives in this one file so you have a single place to
run SVM single-window + sliding-window decoding, CCA decoding, and all of
the associated weight/brain-plot movies.

High-level entry points
------------------------
    run_svm_pipeline(...)   -> single ROI/epoch SVM decode + sliding window +
                                cluster stats + accuracy movie + channel
                                importance movie + surface-density movie
    run_cca_pipeline(...)   -> cross-condition CCA decode + channel importance
                                movie with a timeline strip

Everything below that (decoders, single-frame plotters, frame combiners) is
reusable on its own if you want to build a custom pipeline.
"""
import os

from sys import platform
import sys
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
    ROOT = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'
    ROOT = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

preproc = os.path.join(directory, 'Preprocessing')
utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Decoding')
sys.path.append(preproc)
sys.path.append(utils)
sys.path.append(analysis)
import re
import glob

import matplotlib
matplotlib.use("QtAgg")   # before importing pyplot
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from PIL import Image, ImageDraw, ImageFont

from scipy.stats import norm
from scipy.spatial.distance import cdist

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from tqdm import tqdm

from einops import rearrange
from joblib import Parallel, delayed
import imageio
import nibabel as nib
from decode_utils import sample_fold, load_roi_data, plot_on_average_AM
from group import get_color

# =====================================================================
# 1. CORE DECODERS
# =====================================================================

def svm_decoder(
    X, y, tmin, tmax,
    n_splits=10,
    n_repeats=50,
    channel_names=None,
    save_path=None,
    compute_null=True,
    n_shuffles=250,
    seed=0):
    """Linear SVM decoder for a single time window, with Haufe transform.

    Parameters
    ----------
    X : ndarray, observations x channels x time
    y : ndarray, observations
    n_repeats : int
        Number of repeated (re-split) real decodes. Since StratifiedKFold's
        split is itself random, a single real accuracy is one draw from that
        variance. Repeating with different fold splits gives a distribution
        of real accuracies comparable to the null distribution.
    """
    n_obs, n_channels, n_time = X.shape

    def _make_folds(random_state):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return list(skf.split(X, y))

    def _fit_one(y_in, fold_splits):
        scores, weights, patterns, importances = [], [], [], []
        for fold, (train_idx, test_idx) in enumerate(fold_splits):

            X_train, X_test, y_train, y_test = sample_fold(X, y_in, train_idx, test_idx)

            X_train_flat = rearrange(X_train, 'o c t -> o (c t)')
            X_test_flat = rearrange(X_test, 'o c t -> o (c t)')

            scaler = StandardScaler()
            X_train_z = scaler.fit_transform(X_train_flat)
            X_test_z = scaler.transform(X_test_flat)

            clf = LinearSVC(multi_class='ovr')
            clf.fit(X_train_z, y_train)
            score = clf.score(X_test_z, y_test)
            scores.append(score)

            # --- Haufe transformation ---
            w = clf.coef_  # classes x features
            fold_patterns = []

            for k in range(w.shape[0]):
                score = X_train_z @ w[k]

                # Cov(z, score)
                pattern_z = X_train_z.T @ score / max(len(y_train) - 1, 1)

                # Convert back to original feature units
                pattern = pattern_z * scaler.scale_

                fold_patterns.append(
                    rearrange(pattern, "(c t) -> c t", c=n_channels)
                )

            fold_patterns = np.stack(fold_patterns)  # classes x channels x time

            importance = np.mean(np.abs(fold_patterns), axis=0)

            weights.append(w)
            patterns.append(fold_patterns)
            importances.append(importance)

        return {
                "fold_accuracy": scores,
                "accuracy": np.mean(scores),
                "svm_weights": weights,
                "haufe_patterns": patterns,
                "importance": importances,
            }

    # --- real (unshuffled) decode, repeated over different fold splits ---
    rng = np.random.default_rng(seed)
    real_seeds = rng.integers(0, 2**31 - 1, size=n_repeats)

    print(f"Running {n_repeats} repeats of the real decode")
    real_outs = Parallel(n_jobs=-1, backend="loky")(
        delayed(_fit_one)(y, _make_folds(rs)) for rs in tqdm(real_seeds, desc="Real repeats")
    )

    real_accuracy = np.array([r["accuracy"] for r in real_outs])          # (n_repeats,)
    real_fold_accuracy = np.array([r["fold_accuracy"] for r in real_outs])  # (n_repeats, n_folds)
    real_importance = np.stack([np.mean(r["importance"], axis=0) for r in real_outs])  # (n_repeats, ch, time)
    mean_importance = real_importance.mean(axis=0)

    output = {
        "tmin": tmin, "tmax": tmax,
        "accuracy": real_accuracy.mean(), "accuracy_std": real_accuracy.std(),
        "real_accuracy": real_accuracy,
        "fold_accuracy": real_fold_accuracy,  # now (n_repeats, n_folds)
        "svm_weights": [r["svm_weights"] for r in real_outs],
        "haufe_patterns": [r["haufe_patterns"] for r in real_outs],
        "importance": real_importance, "mean_importance": mean_importance,
        "channel_names": channel_names, "n_channels": n_channels,
        "window_size": tmax - tmin,
    }

    if compute_null:
        print(f"Running {n_shuffles} label shuffles for importance null ")
        null_seeds = rng.integers(0, 2**31 - 1, size=n_shuffles)
        y_shuffles = [np.random.default_rng(s).permutation(y) for s in null_seeds]
        null_fold_splits = _make_folds(seed)  # single fixed split reused across shuffles

        null_outs = Parallel(n_jobs=-1, backend="loky")(
                    delayed(_fit_one)(y_shuf, null_fold_splits) for y_shuf in tqdm(y_shuffles, desc="Label shuffles")
                )

        null_importance = np.stack([np.mean(n["importance"], axis=0) for n in null_outs])
        null_accuracy = np.array([n["accuracy"] for n in null_outs])
        null_fold_accuracy = np.array([n["fold_accuracy"] for n in null_outs])

        null_mean = null_importance.mean(axis=0)
        null_std = null_importance.std(axis=0)
        null_std_safe = np.where(null_std == 0, np.finfo(float).eps, null_std)

        output["null_mean"] = null_mean
        output["null_std"] = null_std
        output["importance_z"] = (mean_importance - null_mean) / null_std_safe
        output["null_importance"] = null_importance
        output["null_accuracy"] = null_accuracy
        output["null_fold_accuracy"] = null_fold_accuracy
    if save_path is not None:
        np.save(save_path, output, allow_pickle=True)
    
    return output


def svm_sliding_decoder(
    X, y, window_size, step_size,
    n_splits=10,
    channel_names=None,
    save_path=None,
    shuffle_labels=False,
    n_shuffles=100,
):
    """Linear SVM sliding window decoder with shuffled baseline.

    Parameters
    ----------
    X : ndarray, observations x channels x time
    y : ndarray, observations
    """
    n_obs, n_channels, n_time = X.shape
    windows = np.arange(0, n_time - window_size + 1, step_size)

    print(
        f"Sliding window decoder with {len(windows)} windows "
        f"of size {window_size} and step size {step_size}"
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)

    def run_decoder(X, y):
        window_results = []
        for start in windows:
            stop = start + window_size
            X_win = X[:, :, start:stop]
            fold_scores = []

            for fold, (train_idx, test_idx) in enumerate(skf.split(X_win, y)):
                X_train, X_test, y_train, y_test = sample_fold(X_win, y, train_idx, test_idx)

                X_train = rearrange(X_train, 'o c t -> o (c t)')
                X_test = rearrange(X_test, 'o c t -> o (c t)')

                scaler = StandardScaler()
                X_train_z = scaler.fit_transform(X_train)
                X_test_z = scaler.transform(X_test)

                clf = LinearSVC(multi_class='ovr')
                clf.fit(X_train_z, y_train)
                fold_scores.append(clf.score(X_test_z, y_test))

            window_results.append({
                "window_start": start,
                "window_stop": stop,
                "accuracy": np.mean(fold_scores),
                "fold_accuracy": fold_scores,
            })
        return window_results

    real_results = run_decoder(X, y)

    output = {
        "results": real_results,
        "channel_names": channel_names,
        "window_size": window_size,
        "step_size": step_size,
        "n_channels": n_channels,
        "n_time": n_time,
    }

    if shuffle_labels:
        print(f"Running {n_shuffles} label shuffles...")
        rng = np.random.default_rng(0)
        y_shuffles = [rng.permutation(y) for _ in range(n_shuffles)]

        def run_single_shuffle(y_shuffle, shuffle_id):
            # print(f"Shuffle {shuffle_id + 1}/{n_shuffles}")
            return run_decoder(X, y_shuffle)

        shuffle_results = Parallel(n_jobs=-1, verbose=10, backend="loky")(
            delayed(run_single_shuffle)(y_shuffle, s)
            for s, y_shuffle in enumerate(y_shuffles)
        )

        shuffle_acc = np.array([
            [w["accuracy"] for w in shuffle_run] for shuffle_run in shuffle_results
        ])

        output["shuffle_accuracy"] = shuffle_acc
        output["shuffle_mean"] = shuffle_acc.mean(axis=0)
        output["shuffle_std"] = shuffle_acc.std(axis=0)

        real_acc = np.array([r["accuracy"] for r in real_results])
        output["p_values"] = np.array([
            np.mean(shuffle_acc[:, i] >= real_acc[i]) for i in range(len(windows))
        ])

    if save_path is not None:
        np.save(save_path, output, allow_pickle=True)

    return output


def CCA_decoder(
    X1, y1, X2, y2, tmin, tmax,
    n_splits=10,
    channel_names=None,
    save_path=None,
    shuffle_labels=False,
):
    if shuffle_labels:
        y1 = np.random.permutation(y1)

    n_obs1, n_channels1, n_time1 = X1.shape
    n_obs2, n_channels2, n_time2 = X2.shape

    fold_scores, fold_weights, fold_patterns, fold_importance = [], [], [], []

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    for fold, (train_idx, test_idx) in enumerate(skf.split(X1, y1)):
        X1_tr, X1_te, y1_tr, y1_te = sample_fold(X1, y1, train_idx, test_idx)
        X2_tr, X2_te, y2_tr, y2_te = sample_fold(X2, y2, train_idx, test_idx)
        o1, c1, t1 = X1_tr.shape

        X1_tr_reshaped = rearrange(X1_tr, 'o c t -> (o t) c')
        X2_tr_reshaped = rearrange(X2_tr, 'o c t -> (o t) c')
        X1_te_reshaped = rearrange(X1_te, 'o c t -> (o t) c')
        X2_te_reshaped = rearrange(X2_te, 'o c t -> (o t) c')

        pca1 = PCA(n_components=0.3)
        pca2 = PCA(n_components=0.3)

        X1_tr_pca = pca1.fit_transform(X1_tr_reshaped)
        X2_tr_pca = pca2.fit_transform(X2_tr_reshaped)
        X1_te_pca = pca1.transform(X1_te_reshaped)
        X2_te_pca = pca2.transform(X2_te_reshaped)

        X1_tr_pca_reshaped = rearrange(X1_tr_pca, '(o t) c -> o (c t)', t=t1)
        X2_tr_pca_reshaped = rearrange(X2_tr_pca, '(o t) c -> o (c t)', t=t1)
        X1_te_pca_reshaped = rearrange(X1_te_pca, '(o t) c -> o (c t)', t=t1)
        X2_te_pca_reshaped = rearrange(X2_te_pca, '(o t) c -> o (c t)', t=t1)

        n_comp = min(pca1.n_components_, pca2.n_components_, 10)

        cca = CCA(n_components=n_comp)
        cca.fit(X1_tr_pca_reshaped, X2_tr_pca_reshaped)

        X1_tr_cca, X2_tr_cca = cca.transform(X1_tr_pca_reshaped, X2_tr_pca_reshaped)
        X1_te_cca, X2_te_cca = cca.transform(X1_te_pca_reshaped, X2_te_pca_reshaped)

        svm = LinearSVC(multi_class='ovr')
        svm.fit(X1_tr_cca, y1_tr)
        pred = svm.predict(X2_te_cca)
        fold_scores.append(accuracy_score(y2_te, pred))

        # --- back-project SVM weights through CCA -> PCA -> channel space ---
        w_svm = svm.coef_
        cov_cca = np.cov(X1_tr_cca.T)
        pattern_cca = cov_cca @ w_svm.T
        pattern_pca_flat = cca.x_weights_ @ pattern_cca
        pattern_pca = rearrange(pattern_pca_flat, '(c t) k -> c t k', t=t1)
        pattern_ch = np.einsum('cp,ptk->ctk', pca1.components_.T, pattern_pca)
        importance = np.sqrt(np.mean(pattern_ch ** 2, axis=2))

        fold_weights.append(w_svm)
        fold_patterns.append(pattern_ch)
        fold_importance.append(importance)

    output = {
        "tmin": tmin,
        "tmax": tmax,
        "accuracy": np.mean(fold_scores),
        "fold_accuracy": fold_scores,
        "svm_weights": fold_weights,
        "haufe_patterns": fold_patterns,
        "importance": fold_importance,
        "channel_names": channel_names,
        "n_channels1": n_channels1,
        "n_channels2": n_channels2,
        "window_size": tmin - tmax,
    }

    if save_path is not None:
        np.save(save_path, output, allow_pickle=True)

    return output


def cluster_permutation_test(real_acc, shuffle_acc, cluster_alpha=0.05, tail=1):
    """
    Cluster-based permutation test (Maris & Oostenveld, 2007) comparing real
    sliding-window decoding accuracy to a label-shuffled null distribution.
    Reuses the shuffle distribution from `svm_sliding_decoder`.
    """
    n_shuffles, n_windows = shuffle_acc.shape
    real_acc = np.asarray(real_acc)

    shuffle_mean = shuffle_acc.mean(axis=0)
    shuffle_std = shuffle_acc.std(axis=0)
    shuffle_std[shuffle_std == 0] = np.finfo(float).eps

    real_z = (real_acc - shuffle_mean) / shuffle_std
    z_thresh = norm.ppf(1 - cluster_alpha) if tail == 1 else norm.ppf(1 - cluster_alpha / 2)

    def find_clusters(z_vals, thresh):
        above = z_vals > thresh
        clusters, start = [], None
        for i, val in enumerate(above):
            if val and start is None:
                start = i
            elif not val and start is not None:
                clusters.append((start, i))
                start = None
        if start is not None:
            clusters.append((start, len(above)))
        return clusters

    def cluster_mass(z_vals, cluster):
        start, stop = cluster
        return z_vals[start:stop].sum()

    real_clusters = find_clusters(real_z, z_thresh)
    real_cluster_masses = [cluster_mass(real_z, c) for c in real_clusters]

    max_null_masses = np.zeros(n_shuffles)
    for s in range(n_shuffles):
        other_idx = np.delete(np.arange(n_shuffles), s)
        null_mean = shuffle_acc[other_idx].mean(axis=0)
        null_std = shuffle_acc[other_idx].std(axis=0)
        null_std[null_std == 0] = np.finfo(float).eps

        shuffle_z = (shuffle_acc[s] - null_mean) / null_std
        s_clusters = find_clusters(shuffle_z, z_thresh)

        max_null_masses[s] = (
            0 if not s_clusters else np.max([cluster_mass(shuffle_z, c) for c in s_clusters])
        )

    cluster_pvals = [np.mean(max_null_masses >= mass) for mass in real_cluster_masses]

    sig_mask = np.zeros(n_windows, dtype=bool)
    sig_clusters = []
    for c, p in zip(real_clusters, cluster_pvals):
        if p < cluster_alpha:
            sig_mask[c[0]:c[1]] = True
            sig_clusters.append(c)

    return {
        "sig_mask": sig_mask,
        "clusters": real_clusters,
        "cluster_pvals": cluster_pvals,
        "sig_clusters": sig_clusters,
        "cluster_stat": real_z,
        "threshold": z_thresh,
    }


def cluster_permutation_test_channels(channel_importance, null_importance, cluster_alpha=0.05, tail=1):
    """
    Run the cluster-based permutation test independently for each channel,
    clustering across time, comparing real (fold-averaged) importance to
    the label-shuffled null importance distribution.

    Parameters
    ----------
    channel_importance : ndarray, folds x channels x time
        Real importance per fold (averaged over folds internally).
    null_importance : ndarray, n_shuffles x channels x time
        Label-shuffled null importance distribution.

    Returns
    -------
    dict with:
        sig_mask : channels x time, boolean
        per_channel : list of the full result dict from
            cluster_permutation_test for each channel (clusters, p-values,
            z-stats, etc.) if you need to inspect a specific channel later
    """
    real_importance = channel_importance.mean(axis=0)  # channels x time
    n_channels, n_time = real_importance.shape
    n_shuffles = null_importance.shape[0]

    assert null_importance.shape[1:] == real_importance.shape, (
        f"null_importance channels/time {null_importance.shape[1:]} "
        f"doesn't match real_importance {real_importance.shape}"
    )

    sig_mask = np.zeros((n_channels, n_time), dtype=bool)
    per_channel_results = []

    for c in range(n_channels):
        result = cluster_permutation_test(
            real_acc=real_importance[c],          # (time,)
            shuffle_acc=null_importance[:, c, :],  # (n_shuffles, time)
            cluster_alpha=cluster_alpha,
            tail=tail,
        )
        sig_mask[c, :] = result["sig_mask"]
        per_channel_results.append(result)

    channel_pvals = np.ones(n_channels)

    for c, result in enumerate(per_channel_results):
        if len(result["cluster_pvals"]) > 0:
            channel_pvals[c] = np.min(result["cluster_pvals"])

    from statsmodels.stats.multitest import fdrcorrection

    reject, channel_pvals_fdr = fdrcorrection(channel_pvals, alpha=0.05)
    sig_mask_fdr = sig_mask.copy()

    for c in range(n_channels):
        if not reject[c]:
            sig_mask_fdr[c] = False

    return {
        "sig_mask": sig_mask,           # channels x time
        "sig_mask_fdr": sig_mask_fdr,  # channels x time, FDR-corrected
        "per_channel": per_channel_results,
        "real_importance": real_importance,
    }

# =====================================================================
# 2. CHANNEL IMPORTANCE / COLOR HELPERS
# =====================================================================

def get_channel_importance(output, time_agg='mean', baseline_window=None, use_null=False):
    """
    Collapse a decoder's per-fold importance (folds x channels x time) into
    a single (time x channels) array, averaged across folds.

    Normalization is applied in this priority order:
      1. If use_null=True and output contains 'null_mean'/'null_std'
         (from svm_decoder with compute_null=True), z-score against the
         label-shuffled null: (real - null_mean) / null_std.
      2. Else if baseline_window is given, z-score against that window's
         own mean/std per channel.
      3. Else return raw (unnormalized) importance.

    Parameters
    ----------
    baseline_window : tuple (start_idx, stop_idx) into the time axis.
        Only used as a fallback when null stats aren't present in `output`.
    use_null : bool
        Set False to force baseline-window (or raw) normalization even if
        null stats are available -- useful for side-by-side comparison.
    """
    importance_stack = np.stack(output["importance"])
    mean_importance = importance_stack.mean(axis=0)  # channels x time

    # if use_null and "null_mean" in output and "null_std" in output:
    #     null_std_safe = np.where(output["null_std"] == 0, np.finfo(float).eps, output["null_std"])
    #     mean_importance = (mean_importance - output["null_mean"]) / null_std_safe

    # elif baseline_window is not None:
    #     b0, b1 = baseline_window
    #     baseline = mean_importance[:, b0:b1]
    #     mu = baseline.mean(axis=1, keepdims=True)
    #     sd = baseline.std(axis=1, keepdims=True)
    #     sd[sd == 0] = np.finfo(float).eps
    #     mean_importance = (mean_importance - mu) / sd

    return rearrange(mean_importance, 'c t -> t c')


def importance_to_colors(values, cmap_name, vmin=None, vmax=None):
    values = np.asarray(values)
    vmin = values.min() if vmin is None else vmin
    vmax = values.max() if vmax is None else vmax
    norm_ = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.get_cmap(cmap_name)
    rgba = cmap(norm_(values))
    return [tuple(c[:3]) for c in rgba]


def plot_importance_on_brain(
    channel_names, importance_values,
    cmap_name='Blues', vmin=None, vmax=None,
    fixed_size=0.35, surface='pial', transparency=0.35,
    draw_cbar=False, fig=None,
):
    """Plot per-electrode importance values on the average brain surface.

    Requires `plot_on_average_AM` to be importable from your viz utils.
    """
    channel_names = np.asarray(channel_names)
    importance_values = np.asarray(importance_values)
    subj_prefix = np.array([ch.split('-')[0] for ch in channel_names])

    vmin = importance_values.min() if vmin is None else vmin
    vmax = importance_values.max() if vmax is None else vmax

    for subj in np.unique(subj_prefix):
        mask = subj_prefix == subj
        picks = [ch.split('-', 1)[1] for ch in channel_names[mask]]
        colors = importance_to_colors(importance_values[mask], cmap_name, vmin, vmax)
        subj_clean = re.sub(r"^D0*", "D", subj)

        fig = plot_on_average_AM(  # noqa: F821 -- provided by your viz module
            sigs=subj_clean,
            picks=picks,
            size=fixed_size,
            color=colors,
            hemi='split',
            surface=surface,
            fig=fig,
            transparency=transparency,
        )

    if draw_cbar:
        fig_cbar, ax = plt.subplots(figsize=(1, 4))
        norm_ = mcolors.Normalize(vmin=vmin, vmax=vmax)
        cb = plt.colorbar(cm.ScalarMappable(norm=norm_, cmap=cmap_name), cax=ax)
        cb.set_label("Channel importance")
        plt.show()
        return fig, fig_cbar

    return fig


def plot_significance_raster(sig_mask, channel_names=None, times=None,
                               sort_by='first_onset', figsize=None,
                               linewidth=3, color='#1f77b4', ax=None):
    """
    Plot channel x time significance as horizontal line segments,
    one row per channel.

    Parameters
    ----------
    sig_mask : ndarray, channels x time (bool)
        From cluster_permutation_test_channels(...)["sig_mask"].
    channel_names : list of str, optional
        Used for y-tick labels. If None, channels are labeled by index.
    times : ndarray, optional
        Time values (same length as sig_mask.shape[1]) for the x-axis,
        e.g. np.linspace(tmin, tmax, n_time). If None, uses sample indices.
    sort_by : 'first_onset' | 'n_significant' | None
        'first_onset' -- channels with earliest significant timepoint first.
        'n_significant' -- channels with the most significant time first.
        None -- keep original channel order.
    """
    n_channels, n_time = sig_mask.shape
    times = np.arange(n_time) if times is None else np.asarray(times)
    channel_names = (
        [str(i) for i in range(n_channels)] if channel_names is None
        else list(channel_names)
    )

    # --- ordering ---
    if sort_by == 'first_onset':
        first_onset = np.array([
            np.argmax(row) if row.any() else n_time
            for row in sig_mask
        ])
        order = np.argsort(first_onset)
    elif sort_by == 'n_significant':
        order = np.argsort(sig_mask.sum(axis=1))[::-1]
    else:
        order = np.arange(n_channels)

    if figsize is None:
        figsize = (10, max(3, n_channels * 0.12))
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    for row_idx, c in enumerate(order):
        row = sig_mask[c]
        if not row.any():
            continue
        # find contiguous True runs
        diff = np.diff(row.astype(int))
        starts = np.where(diff == 1)[0] + 1
        stops = np.where(diff == -1)[0] + 1
        if row[0]:
            starts = np.r_[0, starts]
        if row[-1]:
            stops = np.r_[stops, n_time]

        for s, e in zip(starts, stops):
            ax.hlines(row_idx, times[s], times[min(e, n_time - 1)],
                        linewidth=linewidth)#, color=color)

    ax.set_yticks(range(n_channels))
    ax.set_yticklabels([channel_names[c] for c in order], fontsize=6)
    ax.set_ylim(-1, n_channels)
    ax.set_xlabel("Time")
    ax.set_ylabel("Channel")
    ax.set_title("Cluster-corrected significant activation channel x time")
    ax.set_xlim(times[0], times[-1])

    return fig, ax


def plot_heatmaps(channel_importance, masked_importance, null_importance, time):
    '''
    channel_importance = get_channel_importance(ST_results)
    null_importance = ST_results['null_importance']
    '''
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(channel_importance.T, extent=[time[0], time[-1], 0, channel_importance.shape[1]], origin='lower', aspect='auto')
    ax[2].imshow(masked_importance.T, extent=[time[0], time[-1], 0, channel_importance.shape[1]], origin='lower', aspect='auto')
    ax[1].imshow(null_importance.mean(axis=0),extent=[time[0], time[-1], 0, channel_importance.shape[1]], origin='lower', aspect='auto')
    ax[0].set_title('Raw (Haufe Transformed) Channel Importance')
    ax[2].set_title('Masked Channel Importance')
    ax[1].set_title('Shuffled Channel Importance')
    return fig, ax
# =====================================================================
# 3. ELECTRODE COORDINATES / SURFACE DENSITY
# =====================================================================

def _parse_channel(ch):
    subj, label = ch.split('-')
    if '107' in subj:
        subj = 'D107B'
    elif '139' in subj:
        subj = 'D139A'
    else:
        subj = subj[0] + subj[1:].lstrip('0')
    return subj, label


def get_coor(chs, method='individual'):
    """
    Given channels like ['D23-RASF1', ...], return a dataframe of 3D
    coordinates per electrode. method: 'individual' | 'group' | 'ras'.
    Requires ieeg/mne utilities importable in your environment.
    """
    import mne
    from ieeg.viz.mri import subject_to_info, force2frame, get_sub_dir  # noqa: F401

    parsed = {}
    for ch in chs:
        subj, label = _parse_channel(ch)
        parsed.setdefault(subj, []).append(label)

    print(parsed.keys())
    df_coords = pd.DataFrame(columns=['subj', 'label', 'x', 'y', 'z'])
    HOME = os.path.expanduser("~")

    for subj, labels in parsed.items():
        coord_map = {}

        if method == 'individual':
            trans = mne.transforms.Transform(fro='head', to='mri')
        elif method == 'group':
            to_fsaverage = mne.read_talxfm(subj, get_sub_dir())
            trans = mne.transforms.Transform(fro='head', to='mri', trans=to_fsaverage['trans'])
        elif method == 'ras':
            path = os.path.join(HOME, f"Box\\ECoG_Recon\\{subj}\\elec_recon\\{subj}_elec_locations_RAS.txt")
            try:
                with open(path, 'r') as f:
                    lines = f.readlines()
            except FileNotFoundError:
                print(f"Warning: File not found for subject {subj}")
                continue
            for line in lines:
                parts = line.strip().split()
                label = parts[0] + parts[1]
                try:
                    x, y, z = map(float, parts[2:5])
                    coord_map[label] = (x, y, z)
                except ValueError:
                    continue

        if method in ('individual', 'group'):
            info = subject_to_info(subj)
            montage = info.get_montage()
            force2frame(montage, trans.from_str)
            montage.apply_trans(trans)
            coord_map = {k: v for k, v in montage.get_positions()['ch_pos'].items()}

        for label in labels:
            if label in coord_map:
                x, y, z = coord_map[label]
                if method in ('individual', 'group'):
                    x, y, z = 1000 * x, 1000 * y, 1000 * z
                df_coords.loc[len(df_coords)] = [subj, label, x, y, z]
            else:
                print(f"Warning: Label {label} not found for subject {subj}")
                df_coords.loc[len(df_coords)] = [subj, label, np.nan, np.nan, np.nan]

    return df_coords


def align_importance_to_coords(chans, coords_df, values):
    """Reorder/filter coords_df to match `values` aligned to `chans`."""
    key_to_val = {_parse_channel(ch): v for ch, v in zip(chans, values)}
    coords_df = coords_df.copy()
    coords_df['val'] = coords_df.apply(
        lambda r: key_to_val.get((r['subj'], r['label']), np.nan), axis=1
    )
    return coords_df.dropna(subset=['x', 'y', 'z', 'val']).reset_index(drop=True)


def load_fsaverage_geometry(subjects_dir, hemi, surf='pial'):
    """Load fsaverage surface vertices (mm). Use 'pial'/'white', not 'inflated'."""
    path = os.path.join(subjects_dir, 'fsaverage', 'surf', f'{hemi}.{surf}')
    verts, faces = nib.freesurfer.read_geometry(path)
    return verts


def compute_density(electrode_coords_mm, electrode_values, surf_verts_mm,
                     bandwidth=15.0, max_distance=30.0):
    """Value-weighted Gaussian density on surface vertices."""
    electrode_coords_mm = np.asarray(electrode_coords_mm, dtype=float)
    electrode_values = np.asarray(electrode_values, dtype=float)
    n_v = surf_verts_mm.shape[0]

    if len(electrode_coords_mm) == 0:
        shape = (n_v,) if electrode_values.ndim == 1 else (n_v, electrode_values.shape[0])
        return np.full(shape, np.nan)

    distances = cdist(surf_verts_mm, electrode_coords_mm)
    mask = distances.min(axis=1) < max_distance
    kernel = np.exp(-distances ** 2 / (2 * bandwidth ** 2))
    kernel[~mask] = 0.0

    if electrode_values.ndim == 1:
        density = kernel @ electrode_values
        density[~mask] = np.nan
    else:
        density = kernel @ electrode_values.T
        density[~mask, :] = np.nan

    return density


# =====================================================================
# 4. SINGLE-FRAME PLOTTERS (accuracy curve, timeline)
# =====================================================================

def crop_margins(img, top=200, bottom=200, left=0, right=0):
    w, h = img.size
    return img.crop((left, top, w - right, h - bottom))


def make_accuracy_frame(
    window_idx, window_centers, tmin, tmax, n_time, accs, sem, chance, save_path,
    sig_mask=None, sig_y=0.97, color='k', axes_col="#474444", font_s=12,
):
    fig, ax = plt.subplots(figsize=(8, 2.5))
    times = np.linspace(tmin, tmax, n_time)
    window_times = times[np.array(window_centers).astype(int)]

    ax.plot(window_times, accs, color=color, linewidth=2)
    ax.fill_between(window_times, np.array(accs) - sem, np.array(accs) + sem, alpha=0.1)
    ax.axhline(chance, color='gray', linestyle=':')
    ax.axvline(0, color=axes_col, linewidth=0.5)

    if sig_mask is not None:
        sig_mask = np.asarray(sig_mask)
        in_run, run_start = False, None
        for i, val in enumerate(sig_mask):
            if val and not in_run:
                in_run, run_start = True, i
            elif not val and in_run:
                in_run = False
                ax.plot([window_times[run_start], window_times[i - 1]], [sig_y, sig_y],
                        color=color, linewidth=4, solid_capstyle='butt')
        if in_run:
            ax.plot([window_times[run_start], window_times[-1]], [sig_y, sig_y],
                    color=color, linewidth=4, solid_capstyle='butt')

    ax.axvline(window_times[window_idx], color='red', linewidth=3)

    ax.set_xlabel("Time (s)\n(Aligned to Stimulus Onset)", fontsize=font_s, color=axes_col)
    ax.set_ylabel("Accuracy", fontsize=font_s, color=axes_col)
    ax.set_ylim(0, 1.19)
    ax.tick_params(axis='both', which='major', labelsize=font_s, colors=axes_col)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_color(axes_col)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def make_timeline_frame(time_idx, times, save_path, color='red', axes_col="#474444", font_s=20):
    fig, ax = plt.subplots(figsize=(10, 2))
    ax.plot(times, np.zeros_like(times), color=axes_col, linewidth=2)
    ax.axvline(times[time_idx], color=color, linewidth=4, ymin=0, ymax=1)
    ax.set_xlim(times.min(), times.max())
    ax.set_ylim(-1, 1)
    ax.set_xlabel("Time (s)", fontsize=font_s, color=axes_col)
    ax.set_yticks([])
    ax.tick_params(axis='x', colors=axes_col, labelsize=font_s)
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# =====================================================================
# 5. GENERIC FRAME-STACKING + MOVIE ASSEMBLY
#    (replaces the 3x near-duplicated combine/movie blocks)
# =====================================================================

def _load_font(size, path="arial.ttf"):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _resize_to_width(img, width):
    if img.width == width:
        return img
    new_h = int(img.height * width / img.width)
    return img.resize((width, new_h), Image.Resampling.LANCZOS)


def combine_frame_dirs(
    frame_dirs, out_dir, title=None, subtitles=None,
    title_size=20, subtitle_size=14, gap=20,
):
    """
    Stack corresponding frames from multiple directories vertically (in the
    order given), optionally with an overall title and a subtitle above each
    panel, and save the combined frames to `out_dir`.

    Parameters
    ----------
    frame_dirs : list[str]
        Directories of PNG frames, top-to-bottom stacking order. Each must
        contain the same number of frames, named so that sorted() order
        lines them up (e.g. frame_000.png, frame_001.png, ...).
    out_dir : str
        Where combined frames are written.
    title : str or None
        Overall title drawn centered at the top.
    subtitles : list[str] or None
        One subtitle per entry in frame_dirs (e.g. "Lateral View"). Pass
        None to skip.

    Returns
    -------
    out_dir : str
    """
    os.makedirs(out_dir, exist_ok=True)

    file_lists = [sorted(glob.glob(os.path.join(d, "*.png"))) for d in frame_dirs]
    n_frames = min(len(fl) for fl in file_lists)

    font_title = _load_font(title_size)
    font_subtitle = _load_font(subtitle_size)
    title_height = 60 if title else 0
    subtitle_height = 30 if subtitles else 0

    for i in range(n_frames):
        panels = [Image.open(fl[i]).convert("RGB") for fl in file_lists]
        width = max(p.width for p in panels)
        panels = [_resize_to_width(p, width) for p in panels]

        total_height = (
            title_height
            + sum(p.height for p in panels)
            + subtitle_height * len(panels)
            + gap * (len(panels) - 1)
        )
        combined = Image.new("RGB", (width, total_height), "white")
        draw = ImageDraw.Draw(combined)

        y = 0
        if title:
            bbox = draw.textbbox((0, 0), title, font=font_title)
            draw.text(((width - (bbox[2] - bbox[0])) // 2, 10), title, fill="black", font=font_title)
            y += title_height

        for j, panel in enumerate(panels):
            if subtitles:
                sub = subtitles[j]
                bbox = draw.textbbox((0, 0), sub, font=font_subtitle)
                draw.text(((width - (bbox[2] - bbox[0])) // 2, y), sub, fill="black", font=font_subtitle)
                y += subtitle_height

            combined.paste(panel, (0, y))
            y += panel.height + gap

        combined.save(os.path.join(out_dir, f"frame_{i:03d}.png"))

    return out_dir


def frames_to_movie(frame_dir, out_path, fps=10):
    frames = [imageio.imread(f) for f in sorted(glob.glob(os.path.join(frame_dir, "*.png")))]
    imageio.mimsave(out_path, frames, fps=fps)
    return out_path


# =====================================================================
# 6. HIGH-LEVEL PIPELINES
# =====================================================================

def _generate_accuracy_frames(SW_results, stats, tmin, tmax, chance, color, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    accs = [r["accuracy"] for r in SW_results["results"]]
    fold_accs = np.array([r["fold_accuracy"] for r in SW_results["results"]])
    sem = fold_accs.std(axis=1) / np.sqrt(fold_accs.shape[1])
    window_centers = [
        (r["window_start"] + r["window_stop"]) / 2 for r in SW_results["results"]
    ]

    for i in range(len(accs)):
        make_accuracy_frame(
            window_idx=i,
            window_centers=window_centers,
            tmin=tmin,
            tmax=tmax,
            n_time=SW_results["n_time"],
            accs=accs,
            sem=sem,
            chance=chance,
            save_path=os.path.join(save_dir, f"frame_{i:03d}.png"),
            sig_mask=stats["sig_mask"],
            color=color,
        )

    return accs, sem, window_centers


def _generate_channel_importance_frames(ST_results, SW_results, stats, window_centers, save_dir,
                                          make_channel_movie, channel_sig_mask=None):
    """
    channel_sig_mask : ndarray, channels x time, boolean, optional
        Cluster-corrected per-channel significance mask from
        cluster_permutation_test_channels(...)["sig_mask"], computed against
        the label-shuffled null importance (ST_results["null_importance"]).
        Where False, importance is set to 0 in the returned/plotted array.
        If None, falls back to unmasked importance.
    """
    os.makedirs(save_dir, exist_ok=True)

    channel_importance = get_channel_importance(ST_results)#, baseline_window=(0, 49))
    # channel_importance is (time x channels); channel_sig_mask is (channels x time) -> transpose to match
    masked_importance = channel_importance.copy()
    if channel_sig_mask is not None:
        masked_importance[~channel_sig_mask.T] = 0

    vmin, vmax = masked_importance.min(), masked_importance.max()

    if make_channel_movie:
        for i, w in enumerate(window_centers):
            fig = plot_importance_on_brain(
                channel_names=ST_results["channel_names"],
                importance_values=masked_importance[int(w)],
                vmin=vmin, vmax=vmax,
            )
            fig.show_view(distance=0.68)
            frame_path = os.path.join(save_dir, f"frame_{i:03d}.png")
            fig.save_image(frame_path)
            fig.close()

            img = crop_margins(Image.open(frame_path))
            img.save(frame_path)

    return masked_importance, vmin, vmax


def _generate_density_frames(ST_results, masked_importance, vmin, vmax, bandwidth, max_distance,
                              window_centers, save_root):
    """Builds lateral- and medial-view surface-density movies across both hemispheres."""
    from ieeg.viz.mri import get_sub_dir
    from mne.viz import Brain  # or `from mne.viz import Brain`, depending on your install

    chans = ST_results["channel_names"]
    coords = get_coor(chans, method='group')
    subj_dir = get_sub_dir()
    lh_verts = load_fsaverage_geometry(subj_dir, 'lh', surf='pial')
    rh_verts = load_fsaverage_geometry(subj_dir, 'rh', surf='pial')

    coords_df = align_importance_to_coords(chans, coords, masked_importance.mean(axis=0))
    positions = coords_df[['x', 'y', 'z']].values

    lh_mask = positions[:, 0] < 0
    rh_mask = positions[:, 0] > 0

    lh = compute_density(positions[lh_mask], masked_importance[:, lh_mask], lh_verts,
                            bandwidth=bandwidth, max_distance=max_distance)
    rh = compute_density(positions[rh_mask], masked_importance[:, rh_mask], rh_verts,
                            bandwidth=bandwidth, max_distance=max_distance)

    brain = Brain("fsaverage", hemi="split", subjects_dir=subj_dir, surf="pial",
                    cortex="low_contrast", background="white", alpha=0.5)
    brain.add_data(lh, hemi='lh', vertices=np.arange(lh.shape[0]),
                    time=np.linspace(ST_results["tmin"], ST_results["tmax"], lh.shape[1]),
                    colormap='Blues', fmin=vmin, fmax=vmax, colorbar=False)
    brain.add_data(rh, hemi='rh', vertices=np.arange(rh.shape[0]),
                    time=np.linspace(ST_results["tmin"], ST_results["tmax"], rh.shape[1]),
                    colormap='Blues', fmin=vmin, fmax=vmax, colorbar=False)

    view_dirs = {}
    for view_name in ("lateral", "medial"):
        brain.show_view(view=view_name, distance=660, row=0, col=0)
        brain.show_view(view=view_name, distance=660, row=0, col=1)

        out_dir = os.path.join(save_root, f"{view_name}_density_importance_frames")
        os.makedirs(out_dir, exist_ok=True)

        for i in range(len(window_centers)):
            brain.set_time_point(i)
            frame_path = os.path.join(out_dir, f"frame_{i:03d}.png")
            brain.save_image(frame_path)
            img = crop_margins(Image.open(frame_path))
            img.save(frame_path)

        view_dirs[view_name] = out_dir

    brain.close()
    return view_dirs

import pyvista as pv
import nibabel as nib

def load_fsaverage_mesh(subjects_dir, hemi, surf='pial'):
    """Returns (vertices, faces) for use as a real PyVista mesh."""
    path = os.path.join(subjects_dir, 'fsaverage', 'surf', f'{hemi}.{surf}')
    verts, faces = nib.freesurfer.read_geometry(path)
    # PyVista wants faces prefixed with vertex count per face (3 for triangles)
    faces_pv = np.hstack([np.full((faces.shape[0], 1), 3), faces]).astype(np.int64)
    return verts, faces_pv
import pyvista as pv
import nibabel as nib

def load_fsaverage_mesh(subjects_dir, hemi, surf='pial'):
    """Returns (vertices, faces) for use as a real PyVista mesh."""
    path = os.path.join(subjects_dir, 'fsaverage', 'surf', f'{hemi}.{surf}')
    verts, faces = nib.freesurfer.read_geometry(path)
    faces_pv = np.hstack([np.full((faces.shape[0], 1), 3), faces]).astype(np.int64)
    return verts, faces_pv


def plot_network_coverage_rgb(chans_list, colors, labels=None,
                               bandwidth=10.0, max_distance=24.0,
                               base_gray=(0.99, 0.99, 0.99)):
    """
    chans_list : list of channel-name lists, one per network
    colors     : list of (r, g, b) tuples, one per network, same length as chans_list
    labels     : optional list of legend labels, same length as chans_list
    """
    from ieeg.viz.mri import get_sub_dir

    assert len(chans_list) == len(colors), "chans_list and colors must be the same length"
    if labels is None:
        labels = [f'Network {i+1}' for i in range(len(chans_list))]

    subj_dir = get_sub_dir()

    def hemi_density(chans, verts):
        coords = get_coor(chans, method='group')
        pos = coords[['x', 'y', 'z']].dropna().values
        vals = np.ones(len(pos))
        return compute_density(pos, vals, verts, bandwidth=bandwidth, max_distance=max_distance)

    # def composite_rgb(dens_list):
    #     dens_list = [np.nan_to_num(d, nan=0.0) for d in dens_list]
    #     norms = [d / d.max() if d.max() > 0 else d for d in dens_list]
    #     total = np.sum(norms, axis=0)
    #     strength = np.clip(total, 0, 1)[:, None]

    #     blend = np.zeros((len(dens_list[0]), 3))
    #     nz = total > 0
    #     weighted_sum = np.zeros((len(dens_list[0]), 3))
    #     for norm, color in zip(norms, colors):
    #         weighted_sum[nz] += np.outer(norm[nz], color)
    #     blend[nz] = weighted_sum[nz] / total[nz, None]

    #     rgb = np.array(base_gray) * (1 - strength) + blend * strength
    #     return np.clip(rgb, 0, 1)

    def composite_rgb(dens_list, colors, base_gray=(0.99, 0.99, 0.99), sharpness=4.0):
        dens_list = [np.nan_to_num(d, nan=0.0) for d in dens_list]
        norms = [d / d.max() if d.max() > 0 else d for d in dens_list]
        norms_sharp = [n ** sharpness for n in norms]  # >1 suppresses weak contributions

        total = np.sum(norms_sharp, axis=0)
        strength = np.clip(np.sum(norms, axis=0), 0, 1)[:, None]  # keep original strength for gray falloff

        n_verts = len(dens_list[0])
        blend = np.zeros((n_verts, 3))
        nz = total > 0
        weighted_sum = np.zeros((n_verts, 3))
        for norm_sharp, color in zip(norms_sharp, colors):
            weighted_sum[nz] += np.outer(norm_sharp[nz], color)
        blend[nz] = weighted_sum[nz] / total[nz, None]

        rgb = np.array(base_gray) * (1 - strength) + blend * strength
        return np.clip(rgb, 0, 1)

    def composite_rgb_categorical(dens_list, colors, base_gray=(0.99, 0.99, 0.99), min_thresh=0.05):
        """
        Winner-take-all coloring: each vertex gets the color of whichever
        group has the highest normalized density there, above a minimum threshold.
        No blending between groups.
        """
        dens_list = [np.nan_to_num(d, nan=0.0) for d in dens_list]
        norms = np.array([d / d.max() if d.max() > 0 else d for d in dens_list])  # (n_groups, n_verts)

        n_verts = norms.shape[1]
        rgb = np.tile(np.array(base_gray), (n_verts, 1))

        max_val = norms.max(axis=0)          # strongest group's value per vertex
        winner = norms.argmax(axis=0)        # which group wins per vertex
        active = max_val > min_thresh        # skip near-zero vertices, keep them gray

        for k, color in enumerate(colors):
            mask = active & (winner == k)
            rgb[mask] = color

        return rgb

    plotter = pv.Plotter()

    for hemi in ('lh', 'rh'):
        verts, faces_pv = load_fsaverage_mesh(subj_dir, hemi, surf='pial')
        dens_list = [hemi_density(chans, verts) for chans in chans_list]
        rgb = composite_rgb(dens_list, colors)
        # dens_list = [hemi_density(chans, verts) for chans in chans_list]
        # rgb = composite_rgb_categorical(dens_list, colors)

        mesh = pv.PolyData(verts, faces_pv)
        mesh["colors"] = (rgb * 255).astype(np.uint8)

        plotter.add_mesh(mesh, scalars="colors", rgb=True, smooth_shading=True,
                          ambient=0.5, diffuse=0.6, specular=0.0)

    plotter.background_color = 'white'
    # plotter.add_legend(
    #     labels=list(zip(labels, colors)),
    #     bcolor='white',
    #     face='rectangle',
    #     size=(0.18, 0.12),
    #     loc='lower right',
    # )
    def rgb_to_hex(rgb):
        return '#{:02x}{:02x}{:02x}'.format(*(int(round(c * 255)) for c in rgb))

    legend_entries = [[label, rgb_to_hex(color)] for label, color in zip(labels, colors)]

    plotter.add_legend(
        labels=legend_entries,
        bcolor='white',
        face='rectangle',
        size=(0.18, 0.12),
        loc='lower right',
    )
    plotter.camera_position = 'xy'
    plotter.show()
    return plotter


def plot_two_network_coverage_rgb(chans_A, chans_B, bandwidth=10.0, max_distance=24.0,
                                   color_A=(0.15, 0.35, 0.95), color_B=(0.95, 0.25, 0.15),
                                   base_gray=(0.99, 0.99, 0.99)):
    from ieeg.viz.mri import get_sub_dir

    subj_dir = get_sub_dir()

    def hemi_density(chans, verts):
        coords = get_coor(chans, method='group')
        pos = coords[['x', 'y', 'z']].dropna().values
        vals = np.ones(len(pos))
        return compute_density(pos, vals, verts, bandwidth=bandwidth, max_distance=max_distance)

    def composite_rgb(dens_A, dens_B):
        a = np.nan_to_num(dens_A, nan=0.0)
        b = np.nan_to_num(dens_B, nan=0.0)
        a_norm = a / a.max() if a.max() > 0 else a
        b_norm = b / b.max() if b.max() > 0 else b
        total = a_norm + b_norm
        strength = np.clip(total, 0, 1)[:, None]
        blend = np.zeros((len(a), 3))
        nz = total > 0
        blend[nz] = (
            np.outer(a_norm[nz], color_A) + np.outer(b_norm[nz], color_B)
        ) / total[nz, None]
        rgb = np.array(base_gray) * (1 - strength) + blend * strength
        return np.clip(rgb, 0, 1)

    plotter = pv.Plotter()  # single viewport, no shape=(1, 2)

    for hemi in ('lh', 'rh'):
        verts, faces_pv = load_fsaverage_mesh(subj_dir, hemi, surf='pial')
        dens_A = hemi_density(chans_A, verts)
        dens_B = hemi_density(chans_B, verts)
        rgb = composite_rgb(dens_A, dens_B)

        mesh = pv.PolyData(verts, faces_pv)
        mesh["colors"] = (rgb * 255).astype(np.uint8)

        plotter.add_mesh(mesh, scalars="colors", rgb=True, smooth_shading=True,
                          ambient=0.5, diffuse=0.6, specular=0.0)

        
    plotter.background_color = 'white'
    plotter.add_legend(
    labels=[
        ('Auditory Sensory-Motor', color_A),
        ('Common Sensory-Motor', color_B),
    ],
    bcolor='white',
    face='rectangle',
    size=(0.18, 0.12),   # (width, height) as fraction of window
    loc='lower right',
)
    plotter.camera_position = 'xy'   # top-down view showing both hemis; try 'yz' or set manually for other angles
    plotter.show()
    return plotter


def run_svm_pipeline(
    root, save_root, roi, epoch, tmin, tmax,
    window_size=10, step_size=1, n_splits=10, n_shuffles=100,
    chance=0.25, cluster_alpha=0.05, condition_for_color='sound',
    bandwidth=10.0, max_distance=24.0, use_suff='v2',
    make_density_movie=False, make_channel_movie=False,
    rerun_decode=True
):
    """
    Full single-ROI/epoch pipeline: single-window SVM decode (for Haufe
    weights), sliding-window SVM decode + shuffle baseline, cluster
    permutation stats, and all associated frame/movie generation
    (accuracy curve, channel-importance-on-brain, and surface-density
    lateral/medial views).

    Returns a dict of results and output paths.
    """
    save_results_path = os.path.join(save_root, f"(roi){roi}-(epoch){epoch}-svm")
    os.makedirs(save_results_path, exist_ok=True)

    color = get_color(condition_for_color) 

    if rerun_decode:
        print(f"Running SVM decode pipeline for ROI {roi} and epoch {epoch}...")
        X, y, chans = load_roi_data(
            root, roi, epoch, tmin=tmin, tmax=tmax, use_suff=use_suff, return_chans=True
        )

        # --- single-window decode (for Haufe channel importance) ---
        print(f"Running single-window SVM decode for {roi} {epoch}...")
        ST_results = svm_decoder(X, y, tmin=tmin, tmax=tmax, channel_names=chans)
        np.save(os.path.join(save_results_path, f"{roi}_{epoch}_svm_ST.npy"), ST_results, allow_pickle=True)

        # --- sliding window decode + shuffle baseline ---
        print(f"Running sliding-window SVM decode for {roi} {epoch}...")
        # SW_results = svm_sliding_decoder(
        #     X, y, window_size=window_size, step_size=step_size, n_splits=n_splits,
        #     channel_names=chans, shuffle_labels=True, n_shuffles=n_shuffles,
        # )
        # np.save(os.path.join(save_results_path, f"{roi}_{epoch}_svm_SW.npy"), SW_results, allow_pickle=True)
    else:
        print(f"Loading precomputed results from {save_results_path}")
        ST_results = np.load(os.path.join(save_results_path, f"{roi}_{epoch}_svm_ST.npy"), allow_pickle=True).item()
    SW_results = np.load(os.path.join(save_results_path, f"{roi}_{epoch}_svm_SW.npy"), allow_pickle=True).item()


    # --- cluster-corrected significance (sliding-window accuracy) ---
    accs = [r["accuracy"] for r in SW_results["results"]]
    stats = cluster_permutation_test(
        accs, SW_results["shuffle_accuracy"], cluster_alpha=cluster_alpha, tail=1
    )

    # --- cluster-corrected significance (per-channel ST importance vs. its
    #     own label-shuffled null) -- this is what masks the movies below ---
    channel_stats = cluster_permutation_test_channels(
        np.stack(ST_results["importance"]),  # folds x channels x time
        ST_results["null_importance"],       # n_shuffles x channels x time
        cluster_alpha=cluster_alpha, tail=1,
    )

    # --- accuracy-over-time frames ---
    accs, sem, window_centers = _generate_accuracy_frames(
        SW_results, stats, tmin, tmax, chance, color,
        os.path.join(save_results_path, "accuracy_frames"),
    )

    # --- channel importance on brain frames ---
    masked_importance, vmin, vmax = _generate_channel_importance_frames(
        ST_results, SW_results, stats, window_centers,
        os.path.join(save_results_path, "chan_importance_frames"),
        make_channel_movie,
        channel_sig_mask=channel_stats["sig_mask"],
    )

    static = os.path.join(save_results_path, 'Static')
    os.makedirs(static, exist_ok=True)
    # --- masked importance raster ---
    fig, ax = plot_significance_raster(channel_stats["sig_mask"], ST_results['channel_names'], np.linspace(-0.5, 1, channel_stats['sig_mask'].shape[1]))
    fig.savefig(os.path.join(static, 'masked_importance_raster.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    channel_importance = get_channel_importance(ST_results)
    null_importance = ST_results['null_importance']
    time = np.linspace(ST_results['tmin'], ST_results['tmax'], channel_importance.shape[0])
    fig, ax = plot_heatmaps(channel_importance, masked_importance, null_importance, time)
    fig.savefig(os.path.join(static, 'heatmaps.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    

    title = f"Network: {roi}   |   Epoch: {epoch.split('_')[1]} (Stimulus Aligned)"

    if make_channel_movie:
        # --- movie 1: channel importance (electrode markers) + accuracy ---
        combined_dir = combine_frame_dirs(
            [os.path.join(save_results_path, "accuracy_frames"),
            os.path.join(save_results_path, "chan_importance_frames")],
            os.path.join(save_results_path, "combined_chan_frames"),
            title=title,
        )
        frames_to_movie(
            combined_dir,
            os.path.join(save_results_path, "channel_importance_with_accuracy.mp4"),
        )

    result = {
        "ST_results": ST_results,
        "SW_results": SW_results,
        "stats": stats,
        "channel_stats": channel_stats,
        "save_results_path": save_results_path,
    }

    if make_density_movie:
        view_dirs = _generate_density_frames(
            ST_results, masked_importance, vmin, vmax, bandwidth, max_distance,
            window_centers, save_results_path,
        )

        # --- movie 2: lateral density + accuracy ---
        combined_dir = combine_frame_dirs(
            [os.path.join(save_results_path, "accuracy_frames"), view_dirs["lateral"]],
            os.path.join(save_results_path, "combined_lateral_frames"),
            title=title,
        )
        frames_to_movie(
            combined_dir,
            os.path.join(save_results_path, "lateral_density_importance_with_accuracy.mp4"),
        )

        # --- movie 3: accuracy + lateral + medial, with view labels ---
        combined_dir = combine_frame_dirs(
            [os.path.join(save_results_path, "accuracy_frames"),
                view_dirs["lateral"], view_dirs["medial"]],
            os.path.join(save_results_path, "combined_full_frames"),
            title=title,
            subtitles=["", "Lateral View", "Medial View"],
        )
        frames_to_movie(
            combined_dir,
            os.path.join(save_results_path, "density_importance_with_accuracy.mp4"),
        )

        result["view_dirs"] = view_dirs

    return result


def run_cca_pipeline(
    root, save_root, roi1, roi2, epoch1, epoch2, tmin, tmax,
    use_suff='v2', fps=100,
    bandwidth=10.0, max_distance=24.0, 
    make_density_movie=True, make_channel_movie=False,
    rerun_decode=True
):
    """
    Cross-condition CCA decode + channel-importance-on-brain movie paired
    with a moving timeline strip.
    """
    save_results_path = os.path.join(
        save_root, f"(roi){roi1}2{roi2}-(epoch){epoch1}2{epoch2}"
    )
    os.makedirs(save_results_path, exist_ok=True)
    print(save_results_path)

    if rerun_decode:
        print(f"Running CCA decode pipeline for ROIs {roi1} and {roi2}, epochs {epoch1} and {epoch2}...")
        X1, y1, chans = load_roi_data(  # noqa: F821
            root, roi1, epoch1, tmin=tmin, tmax=tmax, use_suff=use_suff, return_chans=True
        )
        X2, y2, chans = load_roi_data(  # noqa: F821
            root, roi2, epoch2, tmin=tmin, tmax=tmax, use_suff=use_suff, return_chans=True
        )

        CCA_results = CCA_decoder(X1, y1, X2, y2, tmin, tmax, channel_names=chans, shuffle_labels=False)
        np.save(
            os.path.join(save_results_path, f"{roi1}2{roi2}_{epoch1}2{epoch2}_CCA_ST.npy"),
            CCA_results, allow_pickle=True,
        )
    else:
        print(f"Loading precomputed results from {save_results_path}")
        CCA_results = np.load(os.path.join(save_results_path, f"{roi1}2{roi2}_{epoch1}2{epoch2}_CCA_ST.npy"), allow_pickle=True).item()
        

    n_frames = int((tmax - tmin) * fps)
    channel_importance = get_channel_importance(CCA_results)
    vmin, vmax = channel_importance.min(), channel_importance.max()

    # --- timeline frames ---
    timeline_dir = os.path.join(save_results_path, "timeline_frames")
    os.makedirs(timeline_dir, exist_ok=True)
    times = np.linspace(tmin, tmax, n_frames)
    for i in range(n_frames):
        make_timeline_frame(i, times, os.path.join(timeline_dir, f"frame_{i:03d}.png"))

    title = f"Network: {roi1}   |   Epoch: {epoch1.split('_')[1]} ->  {epoch2.split('_')[1]} (Stimulus Aligned)"
        
    # --- channel importance frames ---
    if make_channel_movie:
        chan_dir = os.path.join(save_results_path, "chan_importance_frames")
        os.makedirs(chan_dir, exist_ok=True)
        for i in range(n_frames):
            fig = plot_importance_on_brain(
                channel_names=CCA_results["channel_names"],
                importance_values=channel_importance[i],
                vmin=vmin, vmax=vmax,
            )
            fig.show_view("lateral", hemi='lh')
            fig.save_image(os.path.join(chan_dir, f"frame_{i:03d}.png"))
            fig.close()

         # --- combine + movie ---
        
        combined_dir = combine_frame_dirs(
            [timeline_dir, chan_dir],
            os.path.join(save_results_path, "combined_chan_frames"),
            title=title,
        )
        frames_to_movie(
            combined_dir,
            os.path.join(save_results_path, "channel_importance_with_timeline.mp4"),
        )

    window_centers = range(len(channel_importance))
    if make_density_movie:
        view_dirs = _generate_density_frames(
                    CCA_results, channel_importance, vmin, vmax, bandwidth, max_distance,
                    window_centers, save_results_path,
                )

        # --- movie 2: lateral density + accuracy ---
        combined_dir = combine_frame_dirs(
            [os.path.join(save_results_path, "timeline_frames"), view_dirs["lateral"]],
            os.path.join(save_results_path, "combined_lateral_frames"),
            title=title,
        )
        frames_to_movie(
            combined_dir,
            os.path.join(save_results_path, "lateral_density_importance_with_accuracy.mp4"),
        )

        # --- movie 3: accuracy + lateral + medial, with view labels ---
        combined_dir = combine_frame_dirs(
            [os.path.join(save_results_path, "timeline_frames"),
                view_dirs["lateral"], view_dirs["medial"]],
            os.path.join(save_results_path, "combined_full_frames"),
            title=title,
            subtitles=["", "Lateral View", "Medial View"],
        )
        frames_to_movie(
            combined_dir,
            os.path.join(save_results_path, "density_importance_with_accuracy.mp4"),
        )    

   

    return {
        "CCA_results": CCA_results,
        "save_results_path": save_results_path,
    }


# =====================================================================
# 7. EXAMPLE USAGE
# =====================================================================

if __name__ == "__main__":
    import os
    # ROOT = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

    _, _, chans_A = load_roi_data(ROOT, 'SM_sound_AV', 'stim_sound_LS', tmin=0, tmax=0.1, use_suff='v2', return_chans=True)
    _, _, chans_B = load_roi_data(ROOT, 'SM_common_AV', 'stim_sound_LS', tmin=0, tmax=0.1, use_suff='v2', return_chans=True)
    _, _, chans_C = load_roi_data(ROOT, 'SM_visual_AV', 'stim_sound_LS', tmin=0, tmax=0.1, use_suff='v2', return_chans=True)

    plot_network_coverage_rgb([chans_A, chans_B, chans_C], [(0,0,1), (1, 0.75,0), (0,0.82,0)], labels=['Auditory Sensory-Motor', 'Common Sensory-Motor', 'Visual Sensory-Motor'])

    SAVE_ROOT = os.path.join(ROOT, 'derivatives', 'decoding', 'sliding_window_movies')

    to_run = [
        ('SM_common_AIT', 'stim_sound_LS'),
        ('SM_common_AIT', 'stim_image_LS'),
        ('SM_sound_AIT', 'stim_sound_LS'),
        ('SM_sound_AIT', 'stim_image_LS'),
        ('SM_image_AIT', 'stim_sound_LS'),
        ('SM_image_AIT', 'stim_image_LS')
    ]
    # --- SVM sliding-window + Haufe weight pipeline ---

    # for roi, epoch in to_run:
    #     print(f"Running SVM pipeline for ROI {roi} and epoch {epoch}...")
    #     svm_out = run_svm_pipeline(
    #         root=ROOT,
    #         save_root=SAVE_ROOT,
    #         roi=roi,
    #         epoch=epoch,
    #         tmin=-0.5,
    #         tmax=1,
    #         rerun_decode=True,
    #         window_size=10,
    #         step_size=1,
    #         n_splits=10,
    #         chance=0.25,
    #         condition_for_color="sound" if "sound" in epoch else "image",
    #     )
    # svm_out = run_svm_pipeline(
    #     root=ROOT,
    #     save_root=SAVE_ROOT,
    #     roi="SM_sound_AIT",
    #     epoch="stim_sound_LS",
    #     tmin=-0.5,
    #     tmax=1,
    #     rerun_decode=True,
    #     window_size=10,
    #     step_size=1,
    #     n_splits=10,
    #     chance=0.25,
    #     condition_for_color="sound",
    # )

    # SAVE_ROOT = os.path.join(ROOT, "derivatives", "decoding", "CCA_movies")
    # # --- CCA decoding + weight pipeline ---
    # cca_out = run_cca_pipeline(
    #     root=ROOT,
    #     save_root=SAVE_ROOT,
    #     rerun_decode=False,
    #     roi1="SM_common_AIT",
    #     roi2="SM_common_AIT",
    #     epoch1="stim_sound_LS",
    #     epoch2="stim_image_LS",
    #     tmin=0,
    #     tmax=1,
    # )