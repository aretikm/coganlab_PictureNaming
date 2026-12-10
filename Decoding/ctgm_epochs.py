"""
Cross-temporal generalization (CTGM) of word decoding across task epochs and
modalities, pooled across subjects within an ROI.

For every ROI x (train modality, test modality) x (train epoch, test epoch):
train a linear SVC on a sliding window (WINDOW samples) of the train epoch and
test it at every window of the test epoch. Results are saved per map, so the
plots can be redrawn without recomputing.

Epochs (relative to their own lock):
    stim  : stim_{mod}_LS     -0.5 .. 1.5 s from stim onset
    delay : stimoff_{mod}_LS  -0.5 .. 1.0 s from stim offset
    resp  : resp_{mod}_LS     -1.0 .. 1.0 s from response onset

Notes
-----
* Trial slot k is the same physical trial in every epoch of a modality (checked:
  stimoff matches stim shifted by the stimulus duration). Data are therefore
  loaded once in a FIXED trial order with ONE channel mask for all epochs and
  modalities, and the same CV folds are used for the train and test epoch. A
  held-out test trial is never in the training set, even across epochs.
  (load_roi_data shuffles trials and drops channels per call, so it is not
  used here.)
* stim and delay windows overlap in real time (e.g. image stimoff -0.5..1 s is
  stim 0.5..2 s), so stim->delay maps have a shifted "diagonal".
* Cross-modal maps use independent folds per modality: train on modality A's
  training trials, test on modality B's held-out trials.
* Null (optional, N_PERM > 0): training labels shuffled within each training
  fold (before mixup), whole map recomputed. Pointwise p values and 2-D
  cluster-mass correction are saved. Nulls can be added later to existing
  result files with --n-perm N (the observed map is not recomputed).

Usage
-----
    python ctgm_epochs.py                       # all ROIs, maps only
    python ctgm_epochs.py --rois SM_common_AIT  # one ROI
    python ctgm_epochs.py --n-perm 200          # add nulls to saved maps

In a notebook:
    from ctgm_epochs import plot_ctgm_grid, plot_roi_overview, load_ctgm
"""
import os
import sys
import json
import time
import argparse
import itertools
from sys import platform

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

if platform == 'linux':
    directory = '/hpc/home/akm87/scripts/coganlab_PictureNaming'
    root = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
    root = None
else:
    directory = 'C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'
    root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

sys.path.append(os.path.join(directory, 'Decoding'))
sys.path.append(os.path.join(directory, 'Preprocessing', 'utils'))
from decode_utils import sample_fold  # noqa: E402

# ----------------------------------------------------------------- settings
ROIS = [
    "SM_common_AIT",
    "SM_sound_AIT",
    "SM_image_AIT",
    "sensory_sound_AIT",
    "sensory_image_AIT",
    "motor_common_AIT",
]
MODALITIES = ["sound", "image"]
EPOCHS = {
    "stim":  ("stim_{mod}_LS",    -0.5, 1.5),
    "delay": ("stimoff_{mod}_LS", -0.5, 1.0),
    "resp":  ("resp_{mod}_LS",    -1.0, 1.0),
}
EPOCH_PAIRS = [            # (train epoch, test epoch)
    ("stim", "stim"),
    ("delay", "delay"),
    ("resp", "resp"),
    ("stim", "delay"),
    ("resp", "delay"),
]
USE_SUFF = "v2"
WINDOW = 20                # samples (100 Hz -> 200 ms)
STEP = 1
N_FOLDS = 10
N_PERM = 0                 # 0 = maps only; nulls can be added later
CLUSTER_ALPHA = 0.05       # pointwise threshold (null percentile) for clusters
NAN_THRESH = 0.5           # same rule as drop_bad_channels / drop_bad_trials
N_JOBS = -1
SEED = 42

GROUP_DIR = os.path.join(root, 'derivatives', 'stats', 'group') if root else None
OUT_DIR = os.path.join(root, 'derivatives', 'decoding', 'ctgm') if root else None


# ----------------------------------------------------------------- loading
_GROUP = {}


def group_data():
    """Memory-mapped group zscore array + labels (cached)."""
    if not _GROUP:
        _GROUP['z'] = np.load(os.path.join(GROUP_DIR, 'zscore.npy'), mmap_mode='r')
        L = np.load(os.path.join(GROUP_DIR, 'zscore_labels.npz'), allow_pickle=True)
        _GROUP['epochs'] = [str(e) for e in L['0']]
        _GROUP['words'] = [str(w) for w in L['1']]
        _GROUP['chans'] = np.array([str(c) for c in L['2']])
        _GROUP['times'] = np.asarray(L['4'], dtype=float)
    return _GROUP


def load_roi(roi):
    """Load all epochs x modalities for an ROI in a fixed trial order.

    Returns dict with X[mod][ep] (trials, ch, t) float32, y[mod], times[ep],
    chans. One channel mask for everything; per modality one trial mask shared
    by all epochs.
    """
    G = group_data()
    with open(os.path.join(GROUP_DIR, f'sig_indices_{USE_SUFF}.json')) as f:
        sig = json.load(f)
    ch_idx = np.sort(np.asarray(sig[roi], dtype=int))
    n_words = len(G['words'])
    n_slots = G['z'].shape[3]

    X, times = {}, {}
    for mod in MODALITIES:
        X[mod] = {}
        for ep, (tmpl, t0, t1) in EPOCHS.items():
            e = G['epochs'].index(tmpl.format(mod=mod))
            i0 = int(np.argmin(np.abs(G['times'] - t0)))
            i1 = int(np.argmin(np.abs(G['times'] - t1)))
            arr = np.stack([np.asarray(G['z'][e, w][ch_idx][..., i0:i1], dtype=np.float32)
                            for w in range(n_words)])          # word, ch, slot, t
            X[mod][ep] = arr.transpose(0, 2, 1, 3).reshape(n_words * n_slots, len(ch_idx), -1)
            times[ep] = G['times'][i0:i1]
    y_all = np.repeat(np.array(G['words']), n_slots)

    # channels: drop if > NAN_THRESH of trials are NaN in ANY epoch/modality
    keep_ch = np.ones(len(ch_idx), bool)
    for mod in MODALITIES:
        for ep in EPOCHS:
            bad = np.isnan(X[mod][ep]).any(-1)                   # trials, ch
            keep_ch &= bad.mean(0) <= NAN_THRESH
    # trials: drop if > NAN_THRESH of kept channels are NaN in ANY epoch
    out = {'X': {}, 'y': {}, 'times': times, 'chans': G['chans'][ch_idx][keep_ch]}
    for mod in MODALITIES:
        keep_tr = np.ones(len(y_all), bool)
        for ep in EPOCHS:
            X[mod][ep] = X[mod][ep][:, keep_ch]
            keep_tr &= np.isnan(X[mod][ep]).any(-1).mean(1) <= NAN_THRESH
        out['X'][mod] = {ep: X[mod][ep][keep_tr] for ep in EPOCHS}
        out['y'][mod] = y_all[keep_tr]
    return out


# ----------------------------------------------------------------- decoding
def window_starts(n_t):
    return np.arange(0, n_t - WINDOW + 1, STEP)


def window_centres(times):
    s = window_starts(len(times))
    return times[s] + (WINDOW - 1) / 2 * np.median(np.diff(times))


def _decision_all_windows(Xte, coef, intercept, starts):
    """Linear decision values of every test window without building them.

    Xte (n, ch, t), coef (n_pairs, ch*W) -> (n_windows, n, n_pairs)
    """
    n, n_ch, _ = Xte.shape
    W = coef.reshape(coef.shape[0], n_ch, WINDOW)
    nw = len(starts)
    span = starts[-1] + 1
    D = np.zeros((n, coef.shape[0], span), dtype=np.float64)
    for k in range(WINDOW):
        D += np.einsum('nct,pc->npt', Xte[:, :, k:k + span], W[:, :, k], optimize=True)
    D = D[:, :, starts] + intercept[None, :, None]
    return D.transpose(2, 0, 1)                                  # nw, n, pairs


def _ovo_predict(D, classes):
    """sklearn/libsvm one-vs-one vote from decision values (..., n_pairs)."""
    n_cls = len(classes)
    votes = np.zeros(D.shape[:-1] + (n_cls,))
    for k, (i, j) in enumerate(itertools.combinations(range(n_cls), 2)):
        pos = D[..., k] > 0
        votes[..., i] += pos
        votes[..., j] += ~pos
    return classes[np.argmax(votes, axis=-1)]                    # ties -> lowest index


def _fit_rows(Xtr, ytr, Xte, yte, rows, starts_tr, starts_te):
    """Fit at the given train windows, score every test window."""
    out = np.zeros((len(rows), len(starts_te)))
    for r, i in enumerate(rows):
        s = starts_tr[i]
        clf = SVC(kernel='linear').fit(Xtr[:, :, s:s + WINDOW].reshape(len(Xtr), -1), ytr)
        D = _decision_all_windows(Xte, clf.coef_, clf.intercept_, starts_te)
        out[r] = (_ovo_predict(D, clf.classes_) == yte[None]).mean(1)
    return out


def make_folds(y, seed):
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def prepare_folds(data, mod_tr, ep_tr, mod_te, ep_te, rng, shuffle=False):
    """Per fold: (Xtr, ytr, Xte, yte) via sample_fold (mixup on train, noise on test NaNs)."""
    yA, yB = data['y'][mod_tr], data['y'][mod_te]
    folds_A = make_folds(yA, SEED)
    folds_B = folds_A if mod_tr == mod_te else make_folds(yB, SEED)
    prepared = []
    for (trA, teA), (trB, teB) in zip(folds_A, folds_B):
        y_use = yA.copy()
        if shuffle:
            y_use[trA] = rng.permutation(y_use[trA])
        np.random.seed(int(rng.integers(2**31)))
        Xtr, _, ytr, _ = sample_fold(data['X'][mod_tr][ep_tr], y_use, trA, teA)
        _, Xte, _, yte = sample_fold(data['X'][mod_te][ep_te], yB, trB, teB)
        prepared.append((Xtr, ytr, Xte, yte))
    return prepared


def ctgm_map(prepared, n_tr, n_te, n_jobs):
    """Returns per-fold maps (n_folds, n_train_windows, n_test_windows)."""
    starts_tr, starts_te = window_starts(n_tr), window_starts(n_te)
    n_chunks = max(1, min(len(starts_tr), 4 * (os.cpu_count() or 1) // max(1, len(prepared))))
    chunks = np.array_split(np.arange(len(starts_tr)), n_chunks)
    jobs = [(f, c) for f in range(len(prepared)) for c in chunks]
    res = Parallel(n_jobs=n_jobs)(
        delayed(_fit_rows)(*prepared[f], c, starts_tr, starts_te) for f, c in jobs)
    maps = np.zeros((len(prepared), len(starts_tr), len(starts_te)), dtype=np.float32)
    for (f, c), r in zip(jobs, res):
        maps[f, c] = r
    return maps


def _null_one(data, key, n_tr, n_te, seed):
    rng = np.random.default_rng(seed)
    prepared = prepare_folds(data, *key, rng, shuffle=True)
    return ctgm_map(prepared, n_tr, n_te, n_jobs=1).mean(0)


def cluster_stats(obs, null, alpha=CLUSTER_ALPHA, chance=0.25):
    """Pointwise p + 2-D cluster-mass correction (threshold = null 1-alpha pct)."""
    from scipy.ndimage import label
    n_perm = len(null)
    p_point = (1 + (null >= obs[None]).sum(0)) / (1 + n_perm)
    thr = np.quantile(null, 1 - alpha, axis=0)

    def masses(m):
        lab, n = label(m > thr)
        return lab, np.array([(m[lab == k] - chance).sum() for k in range(1, n + 1)])

    null_max = np.array([(lambda ms: ms.max() if ms.size else 0.)(masses(nm)[1]) for nm in null])
    lab, mass = masses(obs)
    cluster_p = np.ones_like(obs)
    for k, ms in enumerate(mass, 1):
        cluster_p[lab == k] = (1 + (null_max >= ms).sum()) / (1 + n_perm)
    return p_point, cluster_p, null_max


# ----------------------------------------------------------------- io
def result_path(roi, mod_tr, ep_tr, mod_te, ep_te, window=WINDOW, out_dir=None):
    out_dir = out_dir or OUT_DIR
    return os.path.join(out_dir, roi,
                        f'ctgm_{roi}_{mod_tr}-{ep_tr}_to_{mod_te}-{ep_te}_w{window}.npz')


def load_ctgm(roi, mod_tr, ep_tr, mod_te, ep_te, window=WINDOW, out_dir=None):
    with np.load(result_path(roi, mod_tr, ep_tr, mod_te, ep_te, window, out_dir),
                 allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def run_roi(roi, n_perm, n_jobs, overwrite):
    t_start = time.time()
    data = load_roi(roi)
    print(f'\n=== {roi}: {len(data["chans"])} channels; trials ' +
          ', '.join(f'{m}={len(data["y"][m])}' for m in MODALITIES), flush=True)
    os.makedirs(os.path.join(OUT_DIR, roi), exist_ok=True)

    for (mod_tr, mod_te), (ep_tr, ep_te) in itertools.product(
            itertools.product(MODALITIES, MODALITIES), EPOCH_PAIRS):
        key = (mod_tr, ep_tr, mod_te, ep_te)
        path = result_path(roi, *key)
        n_tr = data['X'][mod_tr][ep_tr].shape[-1]
        n_te = data['X'][mod_te][ep_te].shape[-1]
        tag = f'{mod_tr}-{ep_tr} -> {mod_te}-{ep_te}'

        res = None
        if os.path.exists(path) and not overwrite:
            res = dict(np.load(path, allow_pickle=True))
            have = int(res.get('n_perm', 0))
            if n_perm <= have:
                print(f'  skip {tag} (exists, n_perm={have})', flush=True)
                continue
        if res is None:
            t0 = time.time()
            rng = np.random.default_rng(SEED)
            prepared = prepare_folds(data, *key, rng)
            fold_maps = ctgm_map(prepared, n_tr, n_te, n_jobs)
            res = dict(
                scores=fold_maps.mean(0), fold_scores=fold_maps,
                train_times=window_centres(data['times'][ep_tr]),
                test_times=window_centres(data['times'][ep_te]),
                window=WINDOW, step=STEP, n_folds=N_FOLDS, roi=roi,
                train_mod=mod_tr, train_epoch=ep_tr, test_mod=mod_te, test_epoch=ep_te,
                n_trials_train=len(data['y'][mod_tr]), n_trials_test=len(data['y'][mod_te]),
                chans=data['chans'], n_perm=0)
            print(f'  {tag}: max acc {res["scores"].max():.3f} '
                  f'({time.time() - t0:.0f} s)', flush=True)

        if n_perm > 0:
            t0 = time.time()
            seeds = np.random.default_rng(SEED + 1).integers(2**31, size=n_perm)
            null = np.stack(Parallel(n_jobs=n_jobs)(
                delayed(_null_one)(data, key, n_tr, n_te, int(s)) for s in seeds))
            p_point, cluster_p, null_max = cluster_stats(res['scores'], null)
            res.update(null_maps=null.astype(np.float16), p_point=p_point,
                       cluster_p=cluster_p, null_max_cluster=null_max, n_perm=n_perm)
            print(f'  {tag}: null x{n_perm} ({time.time() - t0:.0f} s), '
                  f'min cluster p {cluster_p.min():.3f}', flush=True)

        np.savez_compressed(path, **res)
    print(f'=== {roi} done in {(time.time() - t_start) / 60:.1f} min', flush=True)


# ----------------------------------------------------------------- plotting
def _show(ax, d, cmap, vmin, vmax, sig, sig_alpha):
    import matplotlib.pyplot as plt  # noqa: F401
    tr, te = d['train_times'], d['test_times']
    dt_tr = np.median(np.diff(tr)) / 2
    dt_te = np.median(np.diff(te)) / 2
    im = ax.imshow(d['scores'], origin='lower', aspect='auto', cmap=cmap,
                   vmin=vmin, vmax=vmax,
                   extent=[te[0] - dt_te, te[-1] + dt_te, tr[0] - dt_tr, tr[-1] + dt_tr])
    if sig and int(d.get('n_perm', 0)) > 0:
        ax.contour(te, tr, d['cluster_p'] < sig_alpha, levels=[0.5],
                   colors='white', linewidths=0.8)
    ax.axhline(0, color='w', ls='--', lw=0.5)
    ax.axvline(0, color='w', ls='--', lw=0.5)
    return im


EPOCH_XLABEL = {'stim': 'stim onset', 'delay': 'stim offset', 'resp': 'resp onset'}


def plot_ctgm_grid(roi, ep_tr, ep_te, cmap='viridis', vmin=0.25, vmax=None,
                   sig=True, sig_alpha=0.05, window=WINDOW, out_dir=None):
    """2x2 grid of modality pairs for one ROI and one epoch pair."""
    import matplotlib.pyplot as plt
    pairs = list(itertools.product(MODALITIES, MODALITIES))
    ds = [load_ctgm(roi, a, ep_tr, b, ep_te, window, out_dir) for a, b in pairs]
    vmax = vmax if vmax is not None else max(float(d['scores'].max()) for d in ds)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    for ax, (a, b), d in zip(axes.flat, pairs, ds):
        im = _show(ax, d, cmap, vmin, vmax, sig, sig_alpha)
        ax.set_title(f'{a} → {b}')
    for ax in axes[-1]:
        ax.set_xlabel(f'Test time from {EPOCH_XLABEL[ep_te]} (s)')
    for ax in axes[:, 0]:
        ax.set_ylabel(f'Train time from {EPOCH_XLABEL[ep_tr]} (s)')
    fig.colorbar(im, ax=axes, label='Decoding accuracy', shrink=0.8)
    fig.suptitle(f'{roi}: train {ep_tr} → test {ep_te} (window {window} samples)')
    return fig


def plot_roi_overview(roi, cmap='viridis', vmin=0.25, vmax=None, sig=True,
                      sig_alpha=0.05, epoch_pairs=None, window=WINDOW, out_dir=None):
    """Rows = epoch pairs, columns = modality pairs, shared colour scale."""
    import matplotlib.pyplot as plt
    epoch_pairs = epoch_pairs or EPOCH_PAIRS
    pairs = list(itertools.product(MODALITIES, MODALITIES))
    ds = {(e, p): load_ctgm(roi, p[0], e[0], p[1], e[1], window, out_dir)
          for e in epoch_pairs for p in pairs}
    vmax = vmax if vmax is not None else max(float(d['scores'].max()) for d in ds.values())
    fig, axes = plt.subplots(len(epoch_pairs), len(pairs),
                             figsize=(3.4 * len(pairs) + 1.5, 3.1 * len(epoch_pairs)),
                             squeeze=False, layout='constrained')
    for r, e in enumerate(epoch_pairs):
        for c, p in enumerate(pairs):
            ax = axes[r, c]
            im = _show(ax, ds[(e, p)], cmap, vmin, vmax, sig, sig_alpha)
            ax.set_title(f'{e[0]} → {e[1]}   |   {p[0]} → {p[1]}', fontsize=9)
            ax.set_xlabel(f'test {e[1]}: time from {EPOCH_XLABEL[e[1]]} (s)', fontsize=8)
            if c == 0:
                ax.set_ylabel(f'train {e[0]}: time from\n{EPOCH_XLABEL[e[0]]} (s)', fontsize=8)
            ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=axes, label='Decoding accuracy (chance 0.25)', shrink=0.5)
    fig.suptitle(f'{roi} (window {window} samples)\n'
                 'rows: train epoch → test epoch;  columns: train modality → test modality',
                 fontsize=11)
    return fig


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rois', nargs='+', default=ROIS)
    ap.add_argument('--n-perm', type=int, default=N_PERM)
    ap.add_argument('--n-jobs', type=int, default=N_JOBS)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    print(f'Output: {OUT_DIR}')
    for roi in args.rois:
        run_roi(roi, args.n_perm, args.n_jobs, args.overwrite)


if __name__ == '__main__':
    main()
