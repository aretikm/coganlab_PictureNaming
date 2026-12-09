"""RSA within Picture Naming (PN), pooled across subjects within electrode groups (ROIs).

For each ROI (e.g. SM_common_AIT, sensory_sound_AIT, motor_common_AIT, ...), electrodes from all
subjects are pooled with decode_utils.load_roi_data (group zscore + sig_indices_v2.json), and
one 12x12 RDM is built from 12 conditions = 4 words x 3 modalities (sound / image / text).

  templates   = mean over (pseudo-)trials per (modality, word), NaN-aware; electrodes that are NaN
                for a whole condition are dropped
  neural RDM  = cosine distance between condition templates
  model RDMs  = Modality, Word identity, Semantic (word2vec), Phoneme, Phoneme Edit
  pair sets   = which cells of the RDM a model is tested on (upper triangle):
      all                    66 pairs  - only for Modality
      cross_modal            48 pairs  - different modalities: is a word's pattern shared across modalities?
      cross_modal_diff_word  36 pairs  - different modalities AND different words: graded similarity
                                         beyond word identity
      within_modal           18 pairs  - same modality, different words
  r           = Spearman correlation between neural and model RDM on the chosen pairs

Statistics (no subject-level test: one pooled RDM per ROI):
  null        = shuffle trial labels and rebuild templates, N_PERM times
                  word models: word labels shuffled across trials WITHIN each modality
                  Modality   : modality labels shuffled across trials WITHIN each word
  static      = whole epoch (electrodes x time); p = (1 + #null >= r) / (1 + N_PERM); FDR over all tests
  time        = sliding window (WIN_S long, every STEP_S), same shuffles in every window;
                pointwise p, plus cluster correction over time (clusters = consecutive windows above the
                null's 95th percentile, mass = sum of r, compared to the max cluster mass per shuffle)

Set TASK = 'stim' (stimulus-locked, 0..1 s) or 'resp' (response-locked, -1..0 s).

Outputs (in OUT_DIR):
  pn_rsa_{TASK}_static.csv           one row per (roi, model, pairs)
  pn_rsa_{TASK}_time.csv             one row per (roi, model, pairs, window)
  pn_rsa_{TASK}_time_{roi}.png       time courses vs null for one ROI, significant clusters shaded
  pn_rsa_{TASK}_neural_rdms.png      static neural RDM (rank-normalised) for every ROI
  pn_rsa_{TASK}_nulls_{roi}.npz      observed + null scores, for re-plotting without re-running
"""
import os
import sys
from sys import platform

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

# ---------------------------------------------------------------- paths
if platform == "linux":
    pn = "/hpc/home/akm87/scripts/coganlab_PictureNaming"
elif platform == "darwin":
    pn = "/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming"
else:
    pn = "C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming"
sys.path.append(os.path.join(pn, "Decoding"))
import decode_utils as du  # noqa: E402
from ieeg.arrays.label import LabeledArray  # noqa: E402

# load_roi_data calls LabeledArray.fromfile on the full group zscore (24 x 4 x 3458 x 20 x 401, 10.6 GB)
# on every call. Reading it whole fails from Box and is slow anyway, so open it memory-mapped once and
# reuse it: only the slices load_roi_data actually indexes get read from disk.
_LA_CACHE = {}
_la_fromfile = LabeledArray.fromfile.__func__


def _fromfile_mmap_cached(cls, file, **kwargs):
    if file not in _LA_CACHE:
        kwargs.setdefault("mmap_mode", "r")
        _LA_CACHE[file] = _la_fromfile(cls, file, **kwargs)
    return _LA_CACHE[file]


LabeledArray.fromfile = classmethod(_fromfile_mmap_cached)

PN_root = "C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming"
BIDS_ROOT = os.path.join(PN_root, "BIDS")
OUT_DIR = os.path.join(BIDS_ROOT, "derivatives", "RSA")

# ---------------------------------------------------------------- settings
# 'stim' = perception (stim-locked, 0 to 1 s), 'resp' = production (response-locked, -1 to 0 s)
TASK = 'stimoff'
TASK_SETTINGS = {
    'stim': dict(epoch_prefix='stim', tmin=0.0, tmax=1.0),
    'resp': dict(epoch_prefix='resp', tmin=-1.0, tmax=0.0),
    'stimoff': dict(epoch_prefix='stimoff', tmin=0.0, tmax=1.0),

}
MODALITIES = ['sound', 'image', 'text']
USE_SUFF = 'v2'
FS = 100                        # sampling rate of the group zscore data (Hz)

ROIS = [
    "SM_common_AIT",
    "sensory_sound_AIT", "sensory_image_AIT", "sensory_text_AIT",
    "SM_sound_AIT", "SM_image_AIT", "SM_text_AIT",
    "motor_common_AIT",
    "motor_sound_AIT", "motor_image_AIT", "motor_text_AIT",
    # "all_AIT",
]

WIN_S, STEP_S = 0.1, 0.05       # sliding window length / step (s)
N_PERM = 1000
ALPHA = 0.05
SEED = 42
MIN_ELECTRODES = 2

# which pair sets each model is tested on
MODEL_PAIRS = {
    'Modality':      ['all'],
    'Word identity': ['cross_modal'],
    'Semantic':      ['cross_modal', 'cross_modal_diff_word', 'within_modal'],
    'Phoneme':       ['cross_modal', 'cross_modal_diff_word', 'within_modal'],
    'Phoneme Edit':  ['cross_modal', 'cross_modal_diff_word', 'within_modal'],
}

# ---------------------------------------------------------------- resources
import gensim.downloader as api  # noqa: E402
import cmudict  # noqa: E402

w2v = api.load("word2vec-google-news-300")
pronouncing_dict = cmudict.dict()


# ---------------------------------------------------------------- word models
def get_phonemes(word):
    return [p.rstrip('012') for p in pronouncing_dict[word.lower()][0]]


def phoneme_overlap_distance(w1, w2):
    p1, p2 = set(get_phonemes(w1)), set(get_phonemes(w2))
    return 1 - len(p1 & p2) / len(p1 | p2)


def phoneme_edit_distance(w1, w2):
    p1, p2 = get_phonemes(w1), get_phonemes(w2)
    d = np.zeros((len(p1) + 1, len(p2) + 1))
    d[:, 0] = np.arange(len(p1) + 1)
    d[0, :] = np.arange(len(p2) + 1)
    for i in range(1, len(p1) + 1):
        for j in range(1, len(p2) + 1):
            d[i, j] = min(d[i-1, j] + 1, d[i, j-1] + 1,
                          d[i-1, j-1] + (p1[i-1] != p2[j-1]))
    return d[-1, -1] / max(len(p1), len(p2))


def build_model_rdms(cond_mod, cond_word):
    emb = np.stack([w2v[w] for w in cond_word])
    return {
        'Modality': (cond_mod[:, None] != cond_mod[None, :]).astype(float),
        'Word identity': (cond_word[:, None] != cond_word[None, :]).astype(float),
        'Semantic': cdist(emb, emb, metric='cosine'),
        'Phoneme': np.array([[phoneme_overlap_distance(a, b) for b in cond_word] for a in cond_word]),
        'Phoneme Edit': np.array([[phoneme_edit_distance(a, b) for b in cond_word] for a in cond_word]),
    }


# ---------------------------------------------------------------- loading
def load_roi(roi, epoch, tmin, tmax):
    """decode_utils.load_roi_data, but with a channel list that matches X.

    load_roi_data drops channels with >50% NaN trials *after* choosing `chans` and returns the
    pre-drop list. Wrap drop_bad_channels for the duration of the call to capture its keep mask.
    """
    captured = {}
    orig = du.drop_bad_channels

    def wrapped(X, threshold=0.5):
        X_clean, keep = orig(X, threshold)
        captured['keep'] = keep
        return X_clean, keep

    du.drop_bad_channels = wrapped
    try:
        X, y, chans = du.load_roi_data(BIDS_ROOT, roi, epoch, tmin=tmin, tmax=tmax,
                                       use_suff=USE_SUFF, return_chans=True)
    finally:
        du.drop_bad_channels = orig
    chans = np.asarray(chans)[captured['keep']]
    if len(chans) != X.shape[1]:
        raise RuntimeError(f"{roi}/{epoch}: {len(chans)} channel names for {X.shape[1]} channels")
    return np.asarray(X, dtype=np.float32), np.char.lower(np.asarray(y).astype(str)), chans


def load_roi_all_modalities(roi, cfg):
    """Pooled trials from all modalities on the channels common to all of them."""
    per = {m: load_roi(roi, f"{cfg['epoch_prefix']}_{m}_LS", cfg['tmin'], cfg['tmax'])
           for m in MODALITIES}
    common = [c for c in per[MODALITIES[0]][2] if all(c in set(per[m][2]) for m in MODALITIES[1:])]
    n_t = min(X.shape[-1] for X, _, _ in per.values())
    Xs, words, mods = [], [], []
    for m, (X, y, ch) in per.items():
        idx = np.array([np.where(ch == c)[0][0] for c in common], dtype=int)
        Xs.append(X[:, idx, :n_t])
        words.append(y)
        mods.append(np.full(len(y), m))
        print(f"    {m}: {X.shape[0]} trials, {X.shape[1]} channels after cleaning")
    print(f"    {len(common)} channels common to all modalities")
    return np.concatenate(Xs), np.concatenate(words), np.concatenate(mods), np.array(common), n_t


# ---------------------------------------------------------------- templates + RSA
def make_templates(cond_idx, n_cond, X0f, Vf, fill):
    """NaN-aware mean per condition. X0f: data with NaN->0, Vf: 1 where valid. -> (n_cond, F)."""
    W = np.zeros((n_cond, len(cond_idx)), dtype=np.float32)
    W[cond_idx, np.arange(len(cond_idx))] = 1
    num, den = W @ X0f, W @ Vf
    with np.errstate(invalid='ignore', divide='ignore'):
        T = num / den
    return np.where(den > 0, T, fill[None, :])


def cosine_rdm(T):
    """(..., n_cond, F) -> (..., n_cond, n_cond) cosine distance."""
    Tn = T / np.linalg.norm(T, axis=-1, keepdims=True)
    return 1 - Tn @ np.swapaxes(Tn, -1, -2)


def _zrank(v, axis=-1):
    r = rankdata(v, axis=axis)
    sd = r.std(axis=axis, keepdims=True)
    return (r - r.mean(axis=axis, keepdims=True)) / np.where(sd > 0, sd, np.nan)


def pair_masks(cond_mod, cond_word):
    iu = np.triu_indices(len(cond_mod), k=1)
    same_mod = cond_mod[iu[0]] == cond_mod[iu[1]]
    same_word = cond_word[iu[0]] == cond_word[iu[1]]
    return iu, {
        'all': np.ones_like(same_mod),
        'cross_modal': ~same_mod,
        'cross_modal_diff_word': ~same_mod & ~same_word,
        'within_modal': same_mod,
    }


def build_tests(models, iu, masks):
    tests = []
    for name, pair_list in MODEL_PAIRS.items():
        for pairs in pair_list:
            sel = masks[pairs]
            mv = models[name][iu][sel]
            if np.ptp(mv) == 0:
                print(f"    {name} | {pairs}: model is constant on these pairs, skipped")
                continue
            tests.append(dict(model=name, pairs=pairs, sel=sel, n_pairs=int(sel.sum()), mz=_zrank(mv),
                              shuffle='modality' if name == 'Modality' else 'word'))
    return tests


def rsa_scores(T_flat, n_ch, n_t, win_avg, iu, tests):
    """Static r (n_tests,) and time-resolved r (n_tests, n_win) from condition templates."""
    static_vec = cosine_rdm(T_flat)[iu]                                         # (66,)
    T_win = np.einsum('cet,tw->wce', T_flat.reshape(len(T_flat), n_ch, n_t), win_avg)
    win_vec = cosine_rdm(T_win)[:, iu[0], iu[1]]                                # (n_win, 66)
    static = np.array([np.mean(_zrank(static_vec[t['sel']]) * t['mz']) for t in tests])
    time = np.stack([np.mean(_zrank(win_vec[:, t['sel']], axis=1) * t['mz'], axis=1) for t in tests])
    return static, time


def shuffle_labels(labels, groups, rng):
    out = labels.copy()
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        out[idx] = rng.permutation(labels[idx])
    return out


def cluster_test(obs, null, alpha=ALPHA):
    """Cluster-mass test over time. obs (n_win,), null (n_perm, n_win). -> per-window cluster p."""
    thr = np.percentile(null, 100 * (1 - alpha), axis=0)

    def clusters(v):
        above = v > thr
        out, start = [], None
        for k, a in enumerate(np.append(above, False)):
            if a and start is None:
                start = k
            elif not a and start is not None:
                out.append((start, k, v[start:k].sum()))
                start = None
        return out

    null_max = np.array([max([c[2] for c in clusters(v)], default=0.0) for v in null])
    p = np.full(len(obs), np.nan)
    for s, e, mass in clusters(obs):
        p[s:e] = (1 + np.sum(null_max >= mass)) / (1 + len(null_max))
    return p


def fdr_bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def window_matrix(times):
    starts = np.arange(times[0], times[-1] - WIN_S + 1 / FS + 1e-9, STEP_S)
    A = np.zeros((len(times), len(starts)), dtype=np.float32)
    for k, s in enumerate(starts):
        in_w = (times >= s - 1e-9) & (times < s + WIN_S - 1e-9)
        A[in_w, k] = 1 / in_w.sum()
    return A, np.round(starts + WIN_S / 2, 4)


# ---------------------------------------------------------------- one ROI
def run_roi(roi, cfg, rng):
    X, words, mods, chans, n_t = load_roi_all_modalities(roi, cfg)
    times = np.round(cfg['tmin'] + np.arange(n_t) / FS, 4)

    common_words = sorted(set.intersection(*[set(words[mods == m]) for m in MODALITIES]))
    usable = [w for w in common_words if w in w2v and w in pronouncing_dict]
    if len(usable) < len(common_words):
        print(f"    dropping words missing from word2vec/CMUdict: {sorted(set(common_words) - set(usable))}")
    keep_tr = np.isin(words, usable)
    X, words, mods = X[keep_tr], words[keep_tr], mods[keep_tr]

    cond_mod = np.repeat(MODALITIES, len(usable))
    cond_word = np.tile(usable, len(MODALITIES))
    n_cond = len(cond_mod)
    cond_of = {(m, w): k for k, (m, w) in enumerate(zip(cond_mod, cond_word))}

    def cond_index(m_lab, w_lab):
        return np.array([cond_of[(m, w)] for m, w in zip(m_lab, w_lab)])

    # electrodes with data for every condition at every time point
    valid = ~np.isnan(X)
    W = np.zeros((n_cond, len(X)), dtype=np.float32)
    W[cond_index(mods, words), np.arange(len(X))] = 1
    den = np.einsum('ct,tef->cef', W, valid.astype(np.float32))
    keep_e = (den > 0).all(axis=(0, 2))
    n_e = int(keep_e.sum())
    print(f"    words: {usable}, electrodes with data in every condition: {n_e}/{len(keep_e)}")
    if n_e < MIN_ELECTRODES:
        print("    too few electrodes, skipping ROI")
        return None

    X, valid = X[:, keep_e], valid[:, keep_e]
    X0f = np.nan_to_num(X).reshape(len(X), -1)
    Vf = valid.reshape(len(X), -1).astype(np.float32)
    fill = X0f.sum(0) / np.maximum(Vf.sum(0), 1)          # grand mean, only used if a shuffle empties a cell

    win_avg, t_centers = window_matrix(times)
    models = build_model_rdms(cond_mod, cond_word)
    iu, masks = pair_masks(cond_mod, cond_word)
    tests = build_tests(models, iu, masks)

    # observed
    T_obs = make_templates(cond_index(mods, words), n_cond, X0f, Vf, fill)
    obs_static, obs_time = rsa_scores(T_obs, n_e, len(times), win_avg, iu, tests)

    # null: one set of shuffles per shuffle type, shared across tests of that type and all windows
    null_static = np.full((len(tests), N_PERM), np.nan)
    null_time = np.full((len(tests), N_PERM, len(t_centers)), np.nan)
    for kind in ('word', 'modality'):
        which = [i for i, t in enumerate(tests) if t['shuffle'] == kind]
        if not which:
            continue
        sub_tests = [tests[i] for i in which]
        for p in range(N_PERM):
            if kind == 'word':
                c_idx = cond_index(mods, shuffle_labels(words, mods, rng))
            else:
                c_idx = cond_index(shuffle_labels(mods, words, rng), words)
            s, t = rsa_scores(make_templates(c_idx, n_cond, X0f, Vf, fill), n_e, len(times), win_avg, iu, sub_tests)
            null_static[which, p] = s
            null_time[which, p] = t
            if (p + 1) % 250 == 0:
                print(f"    {kind} shuffles: {p + 1}/{N_PERM}")

    static_rows, time_rows = [], []
    for i, t in enumerate(tests):
        ns, nt = null_static[i], null_time[i]
        static_rows.append(dict(roi=roi, model=t['model'], pairs=t['pairs'], n_pairs=t['n_pairs'],
                                n_electrodes=n_e, r=obs_static[i],
                                p_perm=(1 + np.sum(ns >= obs_static[i])) / (1 + N_PERM),
                                null_mean=ns.mean(), null_95=np.percentile(ns, 95)))
        p_point = (1 + np.sum(nt >= obs_time[i], axis=0)) / (1 + N_PERM)
        p_clust = cluster_test(obs_time[i], nt)
        for k, tc in enumerate(t_centers):
            time_rows.append(dict(roi=roi, model=t['model'], pairs=t['pairs'], t_center=tc,
                                  n_electrodes=n_e, r=obs_time[i, k], p_point=p_point[k],
                                  null_95=np.percentile(nt[:, k], 95), cluster_p=p_clust[k],
                                  sig_cluster=bool(p_clust[k] < ALPHA)))
        print(f"    {t['model']:13s} {t['pairs']:22s} r = {obs_static[i]:+.3f}, "
              f"p = {static_rows[-1]['p_perm']:.4f}")

    np.savez(os.path.join(OUT_DIR, f"pn_rsa_{TASK}_nulls_{roi}.npz"),
             tests=np.array([f"{t['model']}|{t['pairs']}" for t in tests]), t_centers=t_centers,
             obs_static=obs_static, obs_time=obs_time, null_static=null_static, null_time=null_time,
             electrodes=chans[keep_e], cond_labels=np.array([f"{m}-{w}" for m, w in zip(cond_mod, cond_word)]))

    labels = [f"{m}-{w}" for m, w in zip(cond_mod, cond_word)]
    return static_rows, time_rows, (labels, cosine_rdm(T_obs))


# ---------------------------------------------------------------- plots
def plot_roi_time(df_roi, roi, path):
    combos = list(dict.fromkeys(zip(df_roi['model'], df_roi['pairs'])))
    ncol = 4
    nrow = int(np.ceil(len(combos) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.8 * nrow), sharex=True, squeeze=False)
    for ax, (name, pairs) in zip(axes.flat, combos):
        g = df_roi[(df_roi['model'] == name) & (df_roi['pairs'] == pairs)]
        x = g['t_center'].to_numpy()
        ax.plot(x, g['r'], lw=1.5, label='observed')
        ax.plot(x, g['null_95'], color='gray', ls='--', lw=1, label='null 95th pct')
        ax.axhline(0, color='k', lw=0.8)
        for xi in x[g['sig_cluster'].to_numpy()]:
            ax.axvspan(xi - STEP_S / 2, xi + STEP_S / 2, color='orange', alpha=0.25, lw=0)
        ax.set_title(f"{name} | {pairs}", fontsize=9)
        ax.set_ylabel('Spearman r')
    for ax in axes.flat[len(combos):]:
        ax.axis('off')
    for ax in axes[-1]:
        ax.set_xlabel('Time (s)')
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"{roi}: PN RSA, {TASK}-locked, {WIN_S*1000:.0f} ms windows "
                 f"(orange = cluster p < {ALPHA})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rdms(rdms, path):
    """Static neural RDM per ROI, rank-normalised (0 = most similar pair, 1 = most dissimilar)."""
    ncol = 4
    nrow = int(np.ceil(len(rdms) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 4.2 * nrow), squeeze=False)
    for ax, (roi, (labels, rdm)) in zip(axes.flat, rdms.items()):
        n = len(labels)
        iu = np.triu_indices(n, k=1)
        R = np.zeros((n, n))
        R[iu] = (rankdata(rdm[iu]) - 1) / (len(iu[0]) - 1)
        im = ax.imshow(R + R.T, cmap='viridis', vmin=0, vmax=1)
        ax.set_xticks(range(n), labels, rotation=90, fontsize=6)
        ax.set_yticks(range(n), labels, fontsize=6)
        for k in range(1, len(MODALITIES)):
            b = k * n / len(MODALITIES) - 0.5
            ax.axhline(b, color='w', lw=1)
            ax.axvline(b, color='w', lw=1)
        ax.set_title(roi, fontsize=9)
    for ax in axes.flat[len(rdms):]:
        ax.axis('off')
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label='Rank-normalised dissimilarity')
    fig.suptitle(f"Static neural RDMs, {TASK}-locked")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = TASK_SETTINGS[TASK]
    print(f"TASK = {TASK!r}: {cfg}, modalities = {MODALITIES}, {N_PERM} shuffles")
    np.random.seed(SEED)                 # load_roi_data shuffles trial order with np.random
    rng = np.random.default_rng(SEED)

    static_rows, time_rows, rdms = [], [], {}
    for roi in ROIS:
        print(f"\n=== {roi} ===")
        try:
            out = run_roi(roi, cfg, rng)
        except Exception as e:
            print(f"    failed: {e!r}")
            continue
        if out is None:
            continue
        s, t, rdms[roi] = out
        static_rows += s
        time_rows += t

    if not static_rows:
        print("No ROIs analysed.")
        return

    df_s = pd.DataFrame(static_rows)
    df_s['p_fdr'] = fdr_bh(df_s['p_perm'])
    df_s.to_csv(os.path.join(OUT_DIR, f"pn_rsa_{TASK}_static.csv"), index=False)

    df_t = pd.DataFrame(time_rows)
    df_t.to_csv(os.path.join(OUT_DIR, f"pn_rsa_{TASK}_time.csv"), index=False)
    for roi, g in df_t.groupby('roi', sort=False):
        plot_roi_time(g, roi, os.path.join(OUT_DIR, f"pn_rsa_{TASK}_time_{roi}.png"))
    plot_rdms(rdms, os.path.join(OUT_DIR, f"pn_rsa_{TASK}_neural_rdms.png"))

    pd.set_option('display.width', 200)
    print("\n================ STATIC ================")
    print(df_s.drop(columns=['null_mean']).round(4).to_string(index=False))
    print("\n================ TIME-RESOLVED: significant clusters ================")
    sig = df_t[df_t['sig_cluster']]
    if len(sig):
        for (roi, name, pairs), g in sig.groupby(['roi', 'model', 'pairs'], sort=False):
            print(f"  {roi:18s} {name:13s} {pairs:22s} windows centred "
                  f"{g['t_center'].min():.3f}-{g['t_center'].max():.3f} s, cluster p = {g['cluster_p'].min():.4f}")
    else:
        print("  none")
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
