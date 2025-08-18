import os
import numpy as np
import logging
from ieeg.calc import stats
from decode_plotters import *
from Decode import *
from einops import rearrange
from joblib import Parallel, delayed
from tqdm import tqdm


debug = 1
# layout = get_data("PictureNaming", root=config.LAB_root)
root = '/Users/areti/Desktop/Box/CoganLab/BIDS-1.3_PictureNaming/BIDS'
    
algo = 'PCA_LDA'

# Data paths
RESULTS_DIR = os.path.join(root, "derivatives", algo, 'sliding_window', 'cm')
SHUFFLE_DIR = os.path.join(root, 'derivatives', algo, 'shuffle', 'cm')
SAVE_DIR = os.path.join(root, "derivatives",'decoding', algo, 'stats')
os.makedirs(SAVE_DIR, exist_ok=True)

combos, _ = get_tuples_to_decode(percent=True)

P_THRESH = 0.05
N_PERM = 1000
N_JOBS = 4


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
setup_logging(debug)

# --------------------- Load Accuracy Traces ---------------------
results = load_results_variance(root, algo, 'sliding_window')

# --------------------- Load Shuffle Traces ---------------------
shuffled = load_results_variance(root, algo, 'shuffle')

# --------------------- Define Time Permutation Cluster Test ---------------------
def run_time_perm(cond, elecs, var):
    fname = f"{cond}-{elecs}-{var}"
    logging.info(f"{fname}")
    cm = results[cond][elecs][var]
    shuf = shuffled[cond][elecs][var]

    cm = rearrange(cm, 't f x y -> f t x y') # time, folds, class, class -> folds, time, class, class
    shuf = rearrange(shuf, 't f x y -> f t x y') # time, folds, class, class -> folds, time, class, class

    true_scores = np.trace(cm, axis1=2, axis2=3) / np.sum(cm, axis=(2, 3)) # accuracy over classes, out shape is folds x time
    shuf_scores = np.trace(shuf, axis1=2, axis2=3) / np.sum(shuf, axis=(2, 3)) # accuracy over classes, out shape is folds x time

    mask, p_act = stats.time_perm_cluster(
        true_scores, shuf_scores, p_thresh=P_THRESH, n_perm=N_PERM, n_jobs=N_JOBS
    )
    
    np.save(os.path.join(SAVE_DIR, fname + '-mask.npy'), mask)
    np.save(os.path.join(SAVE_DIR, fname + '-pval.npy'), p_act)
    logging.info(f'Saved stats for {fname}')

# --------------------- Run Time Permutation Cluster Test ---------------------


if __name__ == '__main__':
    logging.info("Running time permutation cluster test...")

    for cond, elecs, var in combos:
        run_time_perm(cond, elecs, var)

    logging.info("Permutation testing complete.")
