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
import numpy as np
from decode_utils import sample_fold, load_roi_data, plot_on_average_AM
from tqdm import tqdm
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from einops import rearrange
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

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
            X_train_z = X_train_flat
            X_test_z = X_test_flat

            # clf = LinearSVC(multi_class='ovr')
            clf = SVC(kernel='linear')
            clf.fit(X_train_z, y_train)
            score = clf.score(X_test_z, y_test)
            scores.append(score)

            # # --- Haufe transformation ---
            # w = clf.coef_  # classes x features
            # fold_patterns = []

            # for k in range(w.shape[0]):
            #     score = X_train_z @ w[k]

            #     # Cov(z, score)
            #     pattern_z = X_train_z.T @ score / max(len(y_train) - 1, 1)

            #     # Convert back to original feature units
            #     pattern = pattern_z #* scaler.scale_

            #     fold_patterns.append(
            #         rearrange(pattern, "(c t) -> c t", c=n_channels)
            #     )

            # fold_patterns = np.stack(fold_patterns)  # classes x channels x time

            # importance = np.mean(np.abs(fold_patterns), axis=0)

            # weights.append(w)
            # patterns.append(fold_patterns)
            # importances.append(importance)

        return {
                "fold_accuracy": scores,
                "accuracy": np.mean(scores),
                # "svm_weights": weights,
                # "haufe_patterns": patterns,
                # "importance": importances,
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
    # real_importance = np.stack([np.mean(r["importance"], axis=0) for r in real_outs])  # (n_repeats, ch, time)
    # mean_importance = real_importance.mean(axis=0)

    output = {
        "tmin": tmin, "tmax": tmax,
        "accuracy": real_accuracy.mean(), "accuracy_std": real_accuracy.std(),
        "real_accuracy": real_accuracy,
        "fold_accuracy": real_fold_accuracy,  # now (n_repeats, n_folds)
        # "svm_weights": [r["svm_weights"] for r in real_outs],
        # "haufe_patterns": [r["haufe_patterns"] for r in real_outs],
        # "importance": real_importance, "mean_importance": mean_importance,
        "channel_names": channel_names, "n_channels": n_channels,
        # "window_size": tmax - tmin,
    }

    if compute_null:
        print(f"Running {n_shuffles} label shuffles for importance null ")
        null_seeds = rng.integers(0, 2**31 - 1, size=n_shuffles)
        y_shuffles = [np.random.default_rng(s).permutation(y) for s in null_seeds]
        null_fold_splits = _make_folds(seed)  # single fixed split reused across shuffles

        null_outs = Parallel(n_jobs=-1, backend="loky")(
                    delayed(_fit_one)(y_shuf, null_fold_splits) for y_shuf in tqdm(y_shuffles, desc="Label shuffles")
                )

        # null_importance = np.stack([np.mean(n["importance"], axis=0) for n in null_outs])
        null_accuracy = np.array([n["accuracy"] for n in null_outs])
        null_fold_accuracy = np.array([n["fold_accuracy"] for n in null_outs])

        # null_mean = null_importance.mean(axis=0)
        # null_std = null_importance.std(axis=0)
        # null_std_safe = np.where(null_std == 0, np.finfo(float).eps, null_std)

        # output["null_mean"] = null_mean
        # output["null_std"] = null_std
        # output["importance_z"] = (mean_importance - null_mean) / null_std_safe
        # output["null_importance"] = null_importance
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

                # clf = LinearSVC(multi_class='ovr')
                clf = SVC(kernel='linear')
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


def run_svm_pipeline(root, save_root, roi, epoch, tmin, tmax,
                     window_size=10, step_size=1, n_splits=10, n_shuffles=100,
                     use_suff = 'v2'):
    save_results_path = os.path.join(save_root, f"(roi){roi}-(epoch){epoch}-svm")
    os.makedirs(save_results_path, exist_ok=True)

    print(f"Running SVM decode pipeline for ROI {roi} and epoch {epoch}...")
    X, y, chans = load_roi_data(
        root, roi, epoch, tmin=tmin, tmax=tmax, use_suff=use_suff, return_chans=True
    )
    print(f"Running single-window SVM decode for {roi} {epoch}...")
    ST_results = svm_decoder(X, y, tmin=0, tmax=1, channel_names=chans)
    np.save(os.path.join(save_results_path, f"{roi}_{epoch}_svm_ST.npy"), ST_results, allow_pickle=True)

    # --- sliding window decode + shuffle baseline ---
    # print(f"Running sliding-window SVM decode for {roi} {epoch}...")
    # X, y, chans = load_roi_data(
    #         root, roi, epoch, tmin=tmin, tmax=tmax, use_suff=use_suff, return_chans=True
    #     )
    # SW_results = svm_sliding_decoder(
    #     X, y, window_size=window_size, step_size=step_size, n_splits=n_splits,
    #     channel_names=chans, shuffle_labels=True, n_shuffles=n_shuffles,
    # )
    # np.save(os.path.join(save_results_path, f"{roi}_{epoch}_svm_SW.npy"), SW_results, allow_pickle=True)
    


    


if __name__ == "__main__":
    import os

    SAVE_ROOT = os.path.join(ROOT, 'derivatives', 'decoding', 'within')

    to_run = [
        # ('SM_common_AIT', 'stim_sound_LS'),
        # ('SM_common_AIT', 'stim_image_LS'),
        # ('SM_sound_AIT', 'stim_sound_LS'),
        # ('SM_sound_AIT', 'stim_image_LS'),
        ('SM_image_AIT', 'stim_sound_LS'),
        ('SM_image_AIT', 'stim_image_LS')
        # ('sensory_sound_AIT', 'stim_sound_LS'),
        # ('sensory_sound_AIT', 'stim_image_LS'),
        # ('sensory_image_AIT', 'stim_sound_LS'),
        # ('sensory_image_AIT', 'stim_image_LS')
    ]

    for roi, epoch in to_run:
        print(f"Running SVM pipeline for ROI {roi} and epoch {epoch}...")
        svm_out = run_svm_pipeline(
            root=ROOT,
            save_root=SAVE_ROOT,
            roi=roi,
            epoch=epoch,
            tmin=-0.5,
            tmax=1,
        )