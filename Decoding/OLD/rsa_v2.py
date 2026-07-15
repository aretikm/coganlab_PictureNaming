import os
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm
import scipy.stats as stats
from decode_utils import load_roi_data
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

utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Decoding')
sys.path.append(utils)
sys.path.append(analysis)

TIME_WIN = (-2, 2)

# ============================================================
# WINDOW PARAMETERS
# ============================================================
# Loop over these window sizes (in seconds) to compare
# WINDOW_SIZES = [0.05, 0.10, 0.25, 0.50]
WINDOW_SIZES = [0.50]


# Step between window centers (in seconds)
# Smaller = finer temporal resolution, more windows, slower
STEP_SIZE = 0.01

# ============================================================
# BOOTSTRAP / RDM FUNCTIONS
# ============================================================
def cnd_avg(data, labels):
    """Averages data trials along first axis by condition type present in
    labels.
    Args:
        data (ndarray): Data matrix with shape (n_trials, ...). The first
            dimension must be the trial dimension. Number and shape of other
            dimensions is arbitrary.
        labels (ndarray): Label array with shape (n_trials,).
    Returns:
        ndarray: Data matrix averaged within conditions with shape
        (n_conditions, ...).
    """
    data_shape = data.shape
    class_shape = (len(np.unique(labels)),) + data_shape[1:]
    data_by_class = np.zeros(class_shape)
    for i, seq in enumerate(np.unique(labels)):
        data_by_class[i] = np.nanmean(data[labels == seq], axis=0)
    return data_by_class


def calc_rdm_corr(data, labels):
    """Calculate representational dissimilarity matrix using 1-corr method.
    Args:
        data (array-like): Data array of shape (n_trials, n_time, n_features)
        labels (array-like): Condition labels array of shape (n_trials,)
    Returns:
        rdm (array-like): Representational dissimilarity matrix of shape (n_cnds, n_cnds)
        unique_labels (array-like): Unique condition labels of shape (n_cnds,).
    """
    n_trials, n_time, n_features = data.shape
    labels = labels.astype(str)
    data_2d = data.reshape(n_trials, n_time * n_features)
    data_ca = cnd_avg(data_2d, labels)
    unique_labels = np.unique(labels)
    n_cnds = len(unique_labels)
    rdm = np.zeros((n_cnds, n_cnds))
    for i in range(n_cnds):
        for j in range(n_cnds):
            r, _ = stats.pearsonr(data_ca[i, :], data_ca[j, :])
            rdm[i, j] = 1 - r
    return rdm, unique_labels


def bootstrap_rdm(X, y, n_iter=100, sample_frac=0.8, seed=None):
    rng = np.random.default_rng(seed)
    unique_labels = np.unique(y)
    rdms = []
    labels_out = None
    for _ in range(n_iter):
        sampled_idx = []
        for lab in unique_labels:
            idx = np.where(y == lab)[0]
            n_sample = max(2, int(len(idx) * sample_frac))
            sampled_idx.append(rng.choice(idx, size=n_sample, replace=True))
        sampled_idx = np.concatenate(sampled_idx)
        X_sub = X[sampled_idx]
        y_sub = y[sampled_idx]
        rdm, labels = calc_rdm_corr(X_sub, y_sub)
        rdms.append(rdm)
        labels_out = labels
    return np.stack(rdms), labels_out


def permuted_rdm(X, y, n_iter=100, sample_frac=0.8, seed=None):
    rng = np.random.default_rng(seed)

    unique_labels = np.unique(y)
    rdms = []

    for _ in range(n_iter):

        sampled_idx = []

        for lab in unique_labels:
            idx = np.where(y == lab)[0]
            n_sample = max(2, int(len(idx) * sample_frac))

            sampled_idx.append(
                rng.choice(idx, size=n_sample, replace=True)
            )

        sampled_idx = np.concatenate(sampled_idx)

        X_sub = X[sampled_idx]
        y_sub = y[sampled_idx]

        # destroy trial-label relationship
        y_perm = rng.permutation(y_sub)

        rdm, labels = calc_rdm_corr(
            X_sub,
            y_perm
        )

        rdms.append(rdm)

    return np.stack(rdms), labels


def slice_time(X, times, tmin, tmax):
    """
    Slice X along time axis.
    X: (trials, channels, time)
    times: (time,)
    """
    mask = (times >= tmin) & (times < tmax)
    return X[:, :, mask]


def make_causal_windows(time_win, window_size, step_size):
    """
    Build causal (retrospective) time windows.

    Each window ends at its center time, so it only uses information
    from [center - window_size, center]. This means the window label
    (center) reflects the most recent time point included, making
    the analysis strictly causal.

    Args:
        time_win (tuple): (tmin, tmax) of the full epoch in seconds.
        window_size (float): Duration of each window in seconds.
        step_size (float): Step between successive window end-times in seconds.

    Returns:
        list of (tmin, tmax) tuples, one per window.
        The "center" stored in results will be the window end (tmax).
    """
    # Window ends sweep from (time_win[0] + window_size) to time_win[1]
    # so that the earliest window is fully within the epoch.
    ends = np.arange(
        TIME_WIN[0] + window_size,
        TIME_WIN[1] + step_size,
        step_size
    )
    windows = [
        (round(e - window_size, 4), round(e, 4))
        for e in ends
    ]
    return windows


# ============================================================
# CORE PROCESSING
# ============================================================
def process_roi_epoch(roi, epoch, title, root, time_windows, window_size, n_boot=100):
    """
    Load data once, then compute bootstrap RDMs for every time window.

    Args:
        roi, epoch, title: condition identifiers
        root: BIDS root path
        time_windows: list of (tmin, tmax) tuples (causal windows)
        window_size: the window duration in seconds (used for labelling only)
        n_boot: number of bootstrap iterations

    Returns:
        roi, epoch, window_size, out dict
    """
    X, y = load_roi_data(root, roi, epoch, tmin=TIME_WIN[0], tmax=TIME_WIN[1], use_suff='nowm')
    times = np.linspace(TIME_WIN[0], TIME_WIN[1], X.shape[-1])
    out = {}
    print(f"[ws={window_size}s] Processing {roi} | {epoch} | data shape {X.shape}")

    for tmin, tmax in time_windows:
        X_win = slice_time(X, times, tmin, tmax)
        if X_win.shape[-1] == 0:
            print(f"\t  Skipping {tmin:.3f}-{tmax:.3f}s (empty slice)")
            continue
        print(f"\t  {tmin:.3f}-{tmax:.3f}s -> {X_win.shape}")

        rdm_boot, labels = bootstrap_rdm(
            X_win, y,
            n_iter=n_boot,
            sample_frac=0.8
        )
        rdm_mean = np.mean(rdm_boot, axis=0)

        rdm_null, _ = permuted_rdm(
            X_win,
            y,
            n_iter=n_boot,
            sample_frac=0.8
        )

        # For a causal window the meaningful time label is the END of the window
        window_end = tmax

        out[(tmin, tmax)] = {
            "rdm": rdm_mean,
            "rdm_boot": rdm_boot,
            "rdm_null": rdm_null,
            "labels": labels,
            "title": title,
            "window_end": window_end,   # causal label: most recent time point
            "window_size": window_size,
        }

    return roi, epoch, window_size, out


# ============================================================
# CONDITIONS
# ============================================================
conds = [
    # ('sound_sensory_AIT', 'stim_sound_LS', "Sensory Sound RDM"),
    # ('image_sensory_AIT', 'stim_image_LS', "Sensory Image RDM"),
    # ('text_sensory_AIT', 'stim_text_LS', "Sensory Text RDM"),
    # ('sensory_common_AIT', 'stim_sound_LS', "Sensory Common in Sound RDM"),
    # ('sensory_common_AIT', 'stim_image_LS', "Sensory Common in Image RDM"),
    # ('sensory_common_AIT', 'stim_text_LS', "Sensory Common in Text RDM"),
    # ('sound_sensory_AV', 'stim_sound_LS', "Sensory Sound RDM"),
    # ('visual_sensory_AV', 'stim_visual_LS', "Sensory Visual RDM"),
    # ('sensory_common_AV', 'stim_sound_LS', "Sensory Common in Sound RDM"),
    # ('sensory_common_AV', 'stim_visual_LS', "Sensory Common in Visual RDM"),
    # ('SM_common_AIT', 'stim_sound_LS', "SM Common in Sound RDM"),
    # ('SM_common_AIT', 'stim_image_LS', "SM Common in Image RDM"),
    # ('SM_common_AIT', 'stim_text_LS', "SM Common in Text RDM"),
    # ('sound_SM_AIT', 'stim_sound_LS', "SM Sound in Sound RDM"),
    # ('image_SM_AIT', 'stim_image_LS', "SM Image in Image RDM"),
    # ('text_SM_AIT', 'stim_text_LS', "SM Text in Text RDM"),
    # ('sound_SM_AV', 'stim_sound_LS', "SM Sound in Sound RDM"),
    # ('visual_SM_AV', 'stim_visual_LS', "SM Visual in Visual RDM"),
    # ('SM_common_AV', 'stim_sound_LS', "SM Common Sound RDM"),
    # ('SM_common_AV', 'stim_visual_LS', "SM Common in Visual RDM"),
    # ('motor_common_AIT', 'stim_sound_LS', "Motor Common in Sound RDM"),
    # ('motor_common_AIT', 'stim_image_LS', "Motor Common in Image RDM"),
    # ('motor_common_AIT', 'stim_text_LS', "Motor Common in Text RDM"),
    # ('sound_motor_AIT', 'stim_sound_LS', "Motor Sound in Sound RDM"),
    # ('image_motor_AIT', 'stim_image_LS', "Motor Image in Image RDM"),
    # ('text_motor_AIT', 'stim_text_LS', "Motor Text in Text RDM"),
    # ('sound_motor_AV', 'stim_sound_LS', "Motor Sound in Sound RDM"),
    # ('visual_motor_AV', 'stim_visual_LS', "Motor Visual in Visual RDM"),
    # ('motor_common_AV', 'stim_sound_LS', "Motor Common in Visual RDM"),
    # ('motor_common_AV', 'stim_visual_LS', "Motor Common in Visual RDM"),

    ('sound_sensory_AIT', 'resp_sound_LS', "Sensory Sound RDM"),
    ('image_sensory_AIT', 'resp_image_LS', "Sensory Image RDM"),
    # ('text_sensory_AIT', 'resp_text_LS', "Sensory Text RDM"),
    ('sensory_common_AIT', 'resp_sound_LS', "Sensory Common in Sound RDM"),
    ('sensory_common_AIT', 'resp_image_LS', "Sensory Common in Image RDM"),
    # ('sensory_common_AIT', 'resp_text_LS', "Sensory Common in Text RDM"),
    # ('sound_sensory_AV', 'resp_sound_LS', "Sensory Sound RDM"),
    # ('visual_sensory_AV', 'resp_visual_LS', "Sensory Visual RDM"),
    # ('sensory_common_AV', 'resp_sound_LS', "Sensory Common in RDM"),
    # ('sensory_common_AV', 'resp_visual_LS', "Sensory Common in RDM"),
    ('SM_common_AIT', 'resp_sound_LS', "SM Common in Sound RDM"),
    ('SM_common_AIT', 'resp_image_LS', "SM Common in Image RDM"),
    # ('SM_common_AIT', 'resp_text_LS', "SM Common in Text RDM"),
    ('sound_SM_AIT', 'resp_sound_LS', "SM Sound in Sound RDM"),
    ('image_SM_AIT', 'resp_image_LS', "SM Image in Image RDM"),
    # ('text_SM_AIT', 'resp_text_LS', "SM Text in Text RDM"),
    # ('sound_SM_AV', 'resp_sound_LS', "SM Sound in Sound RDM"),
    # ('visual_SM_AV', 'resp_visual_LS', "SM Visual in Visual RDM"),
    # ('SM_common_AV', 'resp_sound_LS', "Sensory Sound RDM"),
    # ('SM_common_AV', 'resp_visual_LS', "SM Common in Visual RDM"),
    ('motor_common_AIT', 'resp_sound_LS', "Motor Common in Sound RDM"),
    ('motor_common_AIT', 'resp_image_LS', "Motor Common in Image RDM"),
    # ('motor_common_AIT', 'resp_text_LS', "Motor Common in Text RDM"),
    ('sound_motor_AIT', 'resp_sound_LS', "Motor Sound in Sound RDM"),
    ('image_motor_AIT', 'resp_image_LS', "Motor Image in Image RDM"),
    # ('text_motor_AIT', 'resp_text_LS', "Motor Text in Text RDM"),
    # ('sound_motor_AV', 'resp_sound_LS', "Motor Sound in Sound RDM"),
    # ('visual_motor_AV', 'resp_visual_LS', "Motor Visual in Visual RDM"),
    # ('motor_common_AV', 'resp_sound_LS', "Motor Common in Visual RDM"),
    # ('motor_common_AV', 'resp_visual_LS', "Motor Common in Visual RDM")
]


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    save_path = os.path.join(root, 'derivatives', 'RSA')
    os.makedirs(save_path, exist_ok=True)

    for window_size in WINDOW_SIZES:
        print(f"\n{'='*60}")
        print(f"  Window size: {window_size*1000:.0f} ms | Step: {STEP_SIZE*1000:.0f} ms | Causal")
        print(f"{'='*60}")

        # Build causal windows for this window size
        time_windows = make_causal_windows(TIME_WIN, window_size, STEP_SIZE)
        print(f"  Total windows: {len(time_windows)}")
        print(f"  First: {time_windows[0]} | Last: {time_windows[-1]}\n")

        results = [
            process_roi_epoch(roi, epoch, title, root, time_windows, window_size, n_boot=100)
            for roi, epoch, title in tqdm(conds, desc=f"ws={window_size}s")
        ]

        # Organise into nested dict: rdm_dict[roi][epoch] = out
        rdm_dict = {}
        for roi, epoch, ws, out in results:
            if roi not in rdm_dict:
                rdm_dict[roi] = {}
            rdm_dict[roi][epoch] = out

        # Save with window size in filename so runs don't overwrite each other
        ws_ms = int(window_size * 1000)
        fname = f"rdm_dict_{ws_ms}ms_step{int(STEP_SIZE*1000)}ms_causal.npy"
        np.save(os.path.join(save_path, fname), rdm_dict, allow_pickle=True)
        print(f"\n  Saved -> {fname}")