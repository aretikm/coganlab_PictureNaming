import os
import mne
import numpy as np
import logging
from ieeg.calc import stats, scaling 
from decode_plotters import *
from joblib import Parallel, delayed


layout = get_data("PictureNaming", root=config.LAB_root)
    
algo = 'PCA_LDA'

# Data paths
RESULTS_DIR = "/path/to/decoded_results"

SAVE_DIR = "/path/to/save/stats"

COND1 = "stim_sound_LS"
COND2 = "stim_image_LS"
EPOCH_INFO_PATH = "/path/to/sample_epoch-ave.fif"  # Example evoked object to copy metadata
WINDOW_SIZE = 141  # Number of timepoints in the sliding window
P_THRESH = 0.05
N_PERM = 1000
N_JOBS = 4

BEST_VARS = {
    'stim_sound_LS': 60,
    'stim_image_LS': 70,
    'stim_text_LS': 90
}

def setup_logging(debug):
    logs_dir = os.path.join(os.path.dirname(__file__), "logs")
    os.makedirs(logs_dir, exist_ok=True)
    log_path = os.path.join(logs_dir, "decoding.log")
    lev = logging.DEBUG if debug else logging.INFO
    # Remove all handlers associated with the root logger object
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(lev)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logging.getLogger().addHandler(file_handler)
    logging.getLogger().setLevel(lev)
setup_logging(0)

# --------------------- Load Evoked Info Template ---------------------
epoch = mne.read_evokeds(EPOCH_INFO_PATH)[0]
times = epoch.times

# --------------------- Load Accuracy Traces ---------------------
results = load_results_variance(layout, algo, 'sliding_window')
filter_sliding_window_accuracies(results)

# --------------------- Load Shuffle Traces ---------------------
shuffled = load_results_variance(layout, algo, 'shuffle/sliding_window')

# --------------------- Run Time Permutation Cluster Test ---------------------
def run_time_perm(cond, elecs):
    cm = results[cond][elecs][BEST_VARS[cond]]
    shuf = shuffled[cond][elecs][80]

    acc = np.array([np.trace(t) / np.sum(t) for t in cm])
    empirical_acc = np.array([np.trace(t) / np.sum(t) for t in shuf])

    mask, p_act = stats.time_perm_cluster(
        acc, empirical_acc, p_thresh=P_THRESH, axis=0, n_perm=N_PERM,
        n_jobs=N_JOBS
    )

# --------------------- Run Time Permutation Cluster Test ---------------------
logging.info("Running time permutation cluster test...")
mask, p_vals = time_perm_cluster(
    acc1, acc2, p_thresh=P_THRESH, axis=0, n_perm=N_PERM,
    n_jobs=N_JOBS, ignore_adjacency=True
)

# --------------------- Save Results ---------------------
logging.info("Saving results...")
mask_evoked = mne.EvokedArray(mask[np.newaxis, :], epoch.info, tmin=times[0])
pval_evoked = mne.EvokedArray(p_vals[np.newaxis, :], epoch.info, tmin=times[0])

mask_evoked.save(os.path.join(SAVE_DIR, f"{COND1}_vs_{COND2}_mask-ave.fif"), overwrite=True)
pval_evoked.save(os.path.join(SAVE_DIR, f"{COND1}_vs_{COND2}_pval-ave.fif"), overwrite=True)

logging.info("Permutation testing complete.")
