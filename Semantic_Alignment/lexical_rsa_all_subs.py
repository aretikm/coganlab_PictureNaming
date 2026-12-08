"""RSA on the Lexical dataset (Delay + NoDelay, 'stim') for every patient.

Mirrors the "First within Lexical Dataset" section of playground.ipynb:
  neural RDM  = cosine distance between word templates
                (sig channels -> time-avg -> mean over repeats -> drop NaN electrodes)
  model RDMs  = Semantic, Phoneme, Articulatory, Phoneme Edit, Acoustic
  stats       = Spearman r on upper triangle, permutation p (shuffle model RDM rows/cols)

Outputs (in OUT_DIR):
  lexical_rsa_per_subject.csv  - one row per (subject, model)
  lexical_rsa_group_summary.csv - one row per model, group stats across subjects
"""
import os
import sys
from sys import platform
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr, wilcoxon, ttest_1samp
from scipy.io import wavfile
from scipy.signal import spectrogram

# ---------------------------------------------------------------- paths
if platform == "linux":
    lex = "/hpc/home/akm87/scripts/coganlab_Lexical"
    pn = "/hpc/home/akm87/scripts/coganlab_PictureNaming"
elif platform == "darwin":
    lex = "/Users/areti/Documents/Duke/CoganLab/coganlab_Lexical"
    pn = "/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming"
else:
    lex = "C:\\Users\\akm87\\Documents\\github\\coganlab_Lexical"
    pn = "C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming"
sys.path.append(os.path.join(lex, "Decoding"))
from aligner_utils import load_data  # noqa: E402

DELAY_root = "C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.0_LexicalDecRepDelay"
NODELAY_root = "C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.0_LexicalDecRepNoDelay"
OUT_DIR = os.path.join(os.path.expanduser("~"), "Desktop")

# 'stim' = perception (stim-locked, 0 to 1 s), 'resp' = production (response-locked, -1 to 0 s)
TASK = 'resp'
TASK_SETTINGS = {
    'stim': dict(cond='stim', sig_window=(0, 1), data_window=(0, 1)),
    'resp': dict(cond='repeat_resp', sig_window=(-1, 0), data_window=(-1, 0)),
}

N_PERM = 5000
SEED = 42
MIN_ELECTRODES = 2

# ---------------------------------------------------------------- resources
import gensim.downloader as api  # noqa: E402
import cmudict  # noqa: E402

w2v = api.load("word2vec-google-news-300")
pronouncing_dict = cmudict.dict()

place_dict = {
    'bilabial': ['P', 'B', 'M'],
    'labiodental': ['F', 'V'],
    'dental': ['TH', 'DH'],
    'alveolar': ['T', 'D', 'S', 'Z', 'N', 'L'],
    'postalveolar': ['SH', 'ZH', 'CH', 'JH', 'R'],
    'palatal': ['Y'],
    'velar': ['K', 'G', 'NG'],
    'glottal': ['HH'],
    'labial_velar': ['W'],
}

stim_dir = Path(DELAY_root) / "BIDS" / "stimuli"
audio_paths = {f.stem.lower(): f for f in sorted(stim_dir.rglob("*.wav"))}


# ---------------------------------------------------------------- helpers (from notebook)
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


def get_place_features(word):
    ph = get_phonemes(word)
    return np.array([sum(p in g for p in ph) for g in place_dict.values()])


def get_spectrogram(sr, audio):
    audio = audio.astype(float)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio / np.max(np.abs(audio))
    audio = np.pad(audio, (0, max(0, sr - len(audio))))[:sr]
    f, t, S = spectrogram(audio, fs=sr, window='hann', nperseg=1102, noverlap=661)
    keep = f <= 8000
    return 10 * np.log10(S[keep] + 1e-12)


def get_templates(X, words, unique_words):

    # Mean imputation across trials
    X_mean = np.nanmean(X, axis=0)
    X = np.where(np.isnan(X), X_mean[None, :, :], X)

    # Average repetitions, preserving time
    return np.stack([
        X[words == w].mean(axis=0)
        for w in unique_words
    ])

def build_model_rdms(words):
    emb = np.stack([w2v[w] for w in words])
    place = np.stack([get_place_features(w) for w in words])
    rdms = {
        'Semantic': cdist(emb, emb, metric='cosine'),
        'Phoneme': np.array([[phoneme_overlap_distance(a, b) for b in words] for a in words]),
        'Articulatory': cdist(place, place, metric='cosine'),
        'Phoneme Edit': np.array([[phoneme_edit_distance(a, b) for b in words] for a in words]),
    }
    if all(w in audio_paths for w in words):
        spec = np.stack([get_spectrogram(*wavfile.read(audio_paths[w])).flatten() for w in words])
        rdms['Acoustic'] = cdist(spec, spec, metric='correlation')
    else:
        missing = [w for w in words if w not in audio_paths]
        print(f"  Skipping Acoustic RDM, missing audio for: {missing}")
    return rdms


def rsa_perm_test(neural_rdm, model_rdm, rng, n_perm=N_PERM):
    """Spearman RSA + permutation p (shuffle model RDM rows/cols together).

    Permuting a symmetric RDM only reorders its upper-triangle values, so we
    rank the model RDM once and permute the ranks -> Pearson on ranks = Spearman.
    """
    n = len(neural_rdm)
    iu = np.triu_indices(n, k=1)
    nr = rankdata(neural_rdm[iu])
    nr = (nr - nr.mean()) / nr.std()

    R = np.zeros_like(model_rdm, dtype=float)
    R[iu] = rankdata(model_rdm[iu])
    R = R + R.T

    def corr(m):
        m = (m - m.mean()) / m.std()
        return np.mean(nr * m)

    observed = corr(R[iu])
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(n)
        null[i] = corr(R[np.ix_(p, p)][iu])
    pval = (np.sum(null >= observed) + 1) / (n_perm + 1)
    return observed, pval


def fdr_bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def list_subs(root):
    stats_path = os.path.join(root, "BIDS", "derivatives", "stats")
    return {f for f in os.listdir(stats_path) if 'D' in f}


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = TASK_SETTINGS[TASK]
    print(f"TASK = {TASK!r}: {cfg}")
    subs =sorted(list_subs(DELAY_root) & list_subs(NODELAY_root))
    print(f"{len(subs)} subjects with both Delay and NoDelay: {subs}")

    rng = np.random.default_rng(SEED)
    rows = []

    for sub in subs:
        print(f"\n=== {sub} ===")
        try:
            lex_X, _, lex_words, _, lex_sig = load_data(
                'both', sub, DELAY_root, NODELAY_root,
                cfg['cond'], cfg['cond'], 'zscore',
                w2v, cfg['sig_window'], cfg['data_window'], False
            )
        except Exception as e:
            print(f"  Load failed: {e!r}")
            continue

        n_sig = int(np.sum(lex_sig))
        if n_sig == 0:
            print("  No significant channels, skipping")
            continue

        # keep words we can build every phonological model for
        uw = np.unique(lex_words)
        ok = np.array([w.lower() in pronouncing_dict for w in uw])
        if not ok.all():
            print(f"  Dropping words not in CMUdict: {list(uw[~ok])}")
        uw = uw[ok]

        templates = get_templates(
            lex_X[:, lex_sig, :], lex_words, uw
        )

        # Remove electrodes that still contain missing values
        keep = np.isfinite(templates).all(axis=(0, 2))
        n_elec = int(keep.sum())

        print(f"  sig chans: {n_sig}, electrodes retained: {n_elec}, words: {len(uw)}")

        if n_elec < MIN_ELECTRODES:
            print("  Too few electrodes, skipping")
            continue

        # Flatten electrodes x time
        templates_flat = templates[:, keep, :].reshape(len(uw), -1)

        neural_rdm = cdist(
            templates_flat, templates_flat, metric='cosine'
        )
        model_rdms = build_model_rdms(uw)

        for name, rdm in model_rdms.items():
            iu = np.triu_indices(len(uw), k=1)
            if not (np.isfinite(rdm[iu]).all() and np.isfinite(neural_rdm[iu]).all()):
                print(f"  {name}: non-finite RDM values, skipping")
                continue
            r, p = rsa_perm_test(neural_rdm, rdm, rng)
            print(f"  {name:13s} r = {r:+.3f}, p = {p:.4f}")
            rows.append(dict(subject=sub, model=name, r=r, p_perm=p,
                             n_sig_chans=n_sig, n_electrodes=n_elec, n_words=len(uw)))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, f"lexical_rsa_{TASK}_per_subject.csv"), index=False)

    # ---------------- group summary
    summary = []
    for name, g in df.groupby('model', sort=False):
        r = g['r'].to_numpy()
        z = np.arctanh(np.clip(r, -0.999999, 0.999999))
        t, p_t = ttest_1samp(z, 0, alternative='greater')
        try:
            _, p_w = wilcoxon(r, alternative='greater')
        except ValueError:
            p_w = np.nan
        summary.append(dict(
            model=name, n_subjects=len(r),
            mean_r=r.mean(), sem_r=r.std(ddof=1) / np.sqrt(len(r)), median_r=np.median(r),
            t_fisherz=t, p_ttest=p_t, p_wilcoxon=p_w,
            n_sig_subjects=int((g['p_perm'] < 0.05).sum()),
            n_sig_subjects_fdr=int((fdr_bh(g['p_perm']) < 0.05).sum()),
        ))
    summ = pd.DataFrame(summary)
    summ['p_ttest_fdr'] = fdr_bh(summ['p_ttest'])
    summ['p_wilcoxon_fdr'] = fdr_bh(summ['p_wilcoxon'].fillna(1))
    summ.to_csv(os.path.join(OUT_DIR, f"lexical_rsa_{TASK}_group_summary.csv"), index=False)

    pd.set_option('display.width', 200)
    print("\n================ GROUP SUMMARY ================")
    print(summ.round(4).to_string(index=False))
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
