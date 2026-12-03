"""
Sliding-window linear SVM decoding of token identity, within and across modality.

For each ROI x time-lock (stim / go / resp) x train->test pair:
  sound->sound, image->image : within-modality, stratified k-fold CV
  sound->image, image->sound : cross-modality, train on all trials of one modality,
                               test on all trials of the other (different trials, no CV needed)
Features are the raw (unscaled) z-scored HG values of all channels x time samples in
each window. Null: shuffle the training labels n_shuffles times; clusters via
decode_utils.time_perm_cluster_sig.
Saves one .npy per ROI/lock/pair; plot_decoding() builds the summary figure.

Usage:  python sliding_decode.py                 # all ROIs in ROIS
        python sliding_decode.py SM_common_AI    # one ROI (e.g. one cluster job per ROI)
"""
import os
import sys
import json
from sys import platform

if platform == 'linux':
    directory = '/hpc/home/akm87/scripts/coganlab_PictureNaming'
    ROOT = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
    ROOT = None
else:
    directory = 'C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'
    ROOT = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'
for sub in [('Preprocessing',), ('Preprocessing', 'utils'), ('Decoding',)]:
    sys.path.append(os.path.join(directory, *sub))

import numpy as np
from einops import rearrange
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from ieeg.calc.oversample import mixup2
from decode_utils import time_perm_cluster_sig

# ----------------------------------------------------------------------------- settings
LOCKS = {'stim': (-0.5, 2.0), 'go': (-2.0, 2.0), 'resp': (-2.0, 2.0)}   # full epochs
PAIRS = [('sound', 'sound'), ('sound', 'image'), ('image', 'sound'), ('image', 'image')]
CHANCE = 0.25

# name -> key in sig_indices_<suff>.json, OR an explicit list of channel indices
ROIS = {
    'SM_sound_AIT':  'SM_sound_AIT',
    'SM_image_AIT':  'SM_image_AIT',
    'SM_common_AIT': 'SM_common_AIT',
}

# ROI name -> key for group.get_color (used in plot_decoding)
ROI_COLORS = {
    'SM_sound_AIT':  'sound',
    'SM_image_AIT':  'visual',
    'SM_common_AIT': 'sensorimotor',
}


# ----------------------------------------------------------------------------- loading
def load_group(root, roi_spec, lock, tmin, tmax, modalities=('sound', 'image'),
               use_suff='v2', chan_nan_thresh=0.5, trial_nan_thresh=0.5):
    """Load LS trials for several modalities on ONE shared channel set.

    Returns {mod: (X (trials, ch, time), y (trials,))}, times, n_channels.
    Channels are dropped if mostly NaN in ANY modality, so cross-modal features match
    (decode_utils.load_roi_data drops channels per epoch, which can misalign them).
    """
    stats = os.path.join(root, 'derivatives', 'stats', 'group')
    labels = np.load(os.path.join(stats, 'zscore_labels.npz'), allow_pickle=True)
    epochs = [str(e) for e in labels['0']]
    times = np.round(labels['4'].astype(float), 2)
    z = np.load(os.path.join(stats, 'zscore.npy'), mmap_mode='r')   # reads only the slices used

    if isinstance(roi_spec, str):
        with open(os.path.join(stats, f'sig_indices_{use_suff}.json')) as f:
            roi_spec = json.load(f)[roi_spec]
    ch_idx = np.sort(np.asarray(roi_spec, dtype=int))

    i0 = np.searchsorted(times, tmin - 1e-6)
    i1 = np.searchsorted(times, tmax - 1e-6)

    raw = {}
    for mod in modalities:
        arr = np.asarray(z[epochs.index(f'{lock}_{mod}_LS')][:, ch_idx][..., i0:i1],
                         dtype=np.float32)                          # (tok, ch, trial, time)
        n_tok, n_ch, n_tr, n_t = arr.shape
        raw[mod] = (arr.transpose(0, 2, 1, 3).reshape(n_tok * n_tr, n_ch, n_t),
                    np.repeat(np.arange(n_tok), n_tr))

    keep_ch = np.ones(len(ch_idx), bool)
    for X, _ in raw.values():
        keep_ch &= np.isnan(X).any(-1).mean(0) <= chan_nan_thresh   # same rule as drop_bad_channels

    data = {}
    for mod, (X, y) in raw.items():
        X = X[:, keep_ch]
        keep_tr = np.isnan(X).any(-1).mean(1) <= trial_nan_thresh   # same rule as drop_bad_trials
        data[mod] = (X[keep_tr], y[keep_tr])
    return data, times[i0:i1], int(keep_ch.sum())


# ----------------------------------------------------------------------------- decoding
def prep_train(X, y):
    """Fill NaNs in training data with mixup (as in sample_fold)."""
    X = X.copy()
    mixup2(X, y, 0)
    return np.nan_to_num(X)


def prep_test(X, rng):
    """Fill NaNs in test data with N(0, 1) (as in sample_fold)."""
    X = X.copy()
    m = np.isnan(X)
    X[m] = rng.normal(0, 1, int(m.sum()))
    return X


def fit_score(A, y_a, B, y_b):
    """Linear SVM on unscaled features: train on (A, y_a), accuracy on (B, y_b)."""
    clf = SVC(kernel='linear')
    clf.fit(A, y_a)
    return clf.score(B, y_b)


def window(X, s, win):
    """(trials, ch, time) -> (trials, ch * win) features for the window starting at s."""
    return rearrange(X[..., s:s + win], 'o c t -> o (c t)')


def decode_within(X, y, starts, win, n_splits, seed=0):
    """Stratified k-fold CV in each window. NaN filling done once per fold."""
    rng = np.random.default_rng(seed)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    acc = np.zeros(len(starts))
    for tr, te in skf.split(np.zeros(len(y)), y):
        Xtr, Xte = prep_train(X[tr], y[tr]), prep_test(X[te], rng)
        for w, s in enumerate(starts):
            acc[w] += fit_score(window(Xtr, s, win), y[tr], window(Xte, s, win), y[te]) / n_splits
    return acc


def decode_cross(XA, yA, XB, yB, starts, win, seed=0):
    """Train on all of modality A, test on all of modality B."""
    rng = np.random.default_rng(seed)
    Xtr, Xte = prep_train(XA, yA), prep_test(XB, rng)
    acc = np.zeros(len(starts))
    for w, s in enumerate(starts):
        acc[w] = fit_score(window(Xtr, s, win), yA, window(Xte, s, win), yB)
    return acc


def run_pair(data, tr_mod, te_mod, starts, win, n_splits, perm_seed=None):
    """One train->test pair over all windows. perm_seed shuffles the training labels (null)."""
    XA, yA = data[tr_mod]
    XB, yB = data[te_mod]
    if perm_seed is not None:
        yA = np.random.default_rng(perm_seed).permutation(yA)
    if tr_mod == te_mod:
        return decode_within(XA, yA, starts, win, n_splits)
    return decode_cross(XA, yA, XB, yB, starts, win)


# ----------------------------------------------------------------------------- driver
def run_roi(root, roi_name, roi_spec, save_dir, win=10, step=2, n_splits=5,
            n_shuffles=100, n_jobs=-1):
    """Run every lock x pair for one ROI and save one .npy per lock/pair."""
    os.makedirs(save_dir, exist_ok=True)
    for lock, (tmin, tmax) in LOCKS.items():
        data, t, n_ch = load_group(root, roi_spec, lock, tmin, tmax)
        starts = np.arange(0, len(t) - win + 1, step)
        centers = t[starts + win // 2]
        for tr_mod, te_mod in PAIRS:
            fname = os.path.join(save_dir, f'{roi_name}_{lock}_{tr_mod}-{te_mod}.npy')
            if os.path.exists(fname):                       # lets you resume interrupted runs
                print(f'skip {fname}')
                continue
            print(f'{roi_name} {lock} {tr_mod}->{te_mod}: {n_ch} ch, {len(starts)} windows')
            real = run_pair(data, tr_mod, te_mod, starts, win, n_splits)
            null = np.stack(Parallel(n_jobs=n_jobs, backend='loky')(
                delayed(run_pair)(data, tr_mod, te_mod, starts, win, n_splits, perm_seed=s)
                for s in range(1, n_shuffles + 1)))
            mask, _ = time_perm_cluster_sig(real, null, p_thresh=0.05, perms=n_shuffles, tails=1)
            np.save(fname, dict(roi=roi_name, lock=lock, train=tr_mod, test=te_mod,
                                times=centers, accuracy=real, null=null,
                                sig_mask=np.asarray(mask, bool), n_channels=n_ch,
                                win=win, step=step, n_splits=n_splits),
                    allow_pickle=True)


# ----------------------------------------------------------------------------- plotting
def plot_decoding(save_dir, roi_names, out_path=None, xlims=None):
    """Rows = train->test pair, columns = lock, one line per ROI, cluster bars at the bottom."""
    import matplotlib.pyplot as plt
    from group import get_color          # imported here so the decoding runs don't load group.py
    colors = [get_color(ROI_COLORS.get(roi, roi)) for roi in roi_names]
    lock_lbl = {'stim': 'stimulus onset', 'go': 'go cue', 'resp': 'speech onset'}
    fig, axes = plt.subplots(len(PAIRS), len(LOCKS), figsize=(4.5 * len(LOCKS), 2.4 * len(PAIRS)),
                             sharey=True, sharex='col', squeeze=False)
    for i, (tr, te) in enumerate(PAIRS):
        for j, lock in enumerate(LOCKS):
            ax = axes[i, j]
            for k, roi in enumerate(roi_names):
                f = os.path.join(save_dir, f'{roi}_{lock}_{tr}-{te}.npy')
                if not os.path.exists(f):
                    continue
                r = np.load(f, allow_pickle=True).item()
                ax.plot(r['times'], r['accuracy'], color=colors[k], lw=1.3,
                        label=f"{roi} ({r['n_channels']} ch)")
                y0 = 0.02 + 0.035 * k                       # one significance row per ROI
                ax.fill_between(r['times'], y0, y0 + 0.025, where=r['sig_mask'],
                                color=colors[k], alpha=0.6, lw=0, step='mid')
            ax.axhline(CHANCE, color='#999999', lw=0.8)
            ax.axvline(0, color='#999999', lw=0.8)
            ax.set_ylim(0, 1)
            if xlims:
                ax.set_xlim(xlims.get(lock, ax.get_xlim()))
            ax.spines[['top', 'right']].set_visible(False)
            if i == 0:
                ax.set_title(f'{lock}-locked')
            if j == 0:
                ax.set_ylabel(f'{tr} → {te}\naccuracy')
            if i == len(PAIRS) - 1:
                ax.set_xlabel(f'Time from {lock_lbl[lock]} (s)')
    axes[0, -1].legend(frameon=False, fontsize=8, loc='upper right')
    fig.suptitle('Token decoding (linear SVM), within and across modality')
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=200, bbox_inches='tight')
    return fig


if __name__ == '__main__':
    SAVE_DIR = os.path.join(ROOT, 'derivatives', 'decoding', 'sliding_within_cross')
    names = sys.argv[1:] or list(ROIS)
    for name in names:
        run_roi(ROOT, name, ROIS[name], SAVE_DIR)
