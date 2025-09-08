import os
import numpy as np
from ieeg.calc import stats
from decode_plotters import *
from Decode import *
from einops import rearrange
from joblib import Parallel, delayed
from tqdm import tqdm
import sys

from sys import platform
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'

utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Analysis')
sys.path.append(utils)
sys.path.append(analysis)

from Decoders import *
from decode_helpers import *

debug = 1
# layout = get_data("PictureNaming", root=config.LAB_root)
root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'
    
algo = 'SVM'

# Data paths
BASE_DIR = os.path.join(root, "derivatives", "decoding", "cross_modality", 'CCA_' + algo, 'sliding_window')
SAVE_DIR = os.path.join(BASE_DIR, 'stats')
CM_DIR = os.path.join(BASE_DIR, 'cm')

os.makedirs(SAVE_DIR, exist_ok=True)

combos = get_tuples_cross()

P_THRESH = 0.05
N_PERM = 1000
N_JOBS = -1

# --------------------- Load Accuracy Traces ---------------------
results = load_results_cca(root, algo, postfix='cca_channels_whole', cm_dir=CM_DIR)
postfix='cca_channels_whole'

# --------------------- Load Shuffle Traces ---------------------
shuffled = load_results_cca(root, algo, postfix='shuff_cca_channels_whole', cm_dir=CM_DIR)

# --------------------- Define Time Permutation Cluster Test ---------------------
def run_time_perm_single(cond, elecs, var):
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

def run_time_perm_whole(train_key, test_key, elec_key):
    fname = f"{train_key}-{test_key}-{elec_key}-{postfix}"

    logging.info(f"{fname}")
    cm = np.array(results[elec_key][train_key][test_key]['accs_all'])
    shuf = np.array(shuffled[elec_key][train_key][test_key]['accs_all'])
    
    mask, p_act = stats.time_perm_cluster(
        cm, shuf, p_thresh=P_THRESH, n_perm=N_PERM, n_jobs=N_JOBS, axis=0
    )

    print("mask dtype:", mask.dtype, "unique:", np.unique(mask))
    
    np.save(os.path.join(SAVE_DIR, fname + '-mask.npy'), mask)
    np.save(os.path.join(SAVE_DIR, fname + '-pval.npy'), p_act)
    print(f'Saved stats for {fname}')

# --------------------- Run Time Permutation Cluster Test ---------------------


if __name__ == '__main__':
    logging.info("Running time permutation cluster test...")

    for train_key, test_key, elec_key in combos:
        # print(train_key, test_key, elec_key)
        run_time_perm_whole(train_key, test_key, elec_key)

    print("Permutation testing complete.")
