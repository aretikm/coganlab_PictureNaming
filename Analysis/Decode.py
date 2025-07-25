import logging  # FIGURE OUT LOGGING
import os
import argparse
from itertools import product
from ieeg.io import get_data
import traceback

from sys import platform
import sys
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87.DHE\\Documents\\github\\coganlab_PictureNaming'

utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Analysis')
sys.path.append(utils)
sys.path.append(analysis)

try:
    import decode_plotters as dp
except:
    pass


def parse_args():
    parser = argparse.ArgumentParser(description="Decoding pipeline for PictureNaming")
    parser.add_argument('--task', type=str, help='decoding condition as str (options: single_cond, sliding_window, shuffle)')
    parser.add_argument('--decode', type=str, help='decoding algorithm to use as str (options: PCA_LDA, TDCA_SVM)', default='PCA_LDA')
    parser.add_argument('--conds', type=int, default=0)
    parser.add_argument('--idx', type=str, nargs='+', help='names of sig index dictionary keys to use to extract significant electrodes in various conditions. Check sig_indices.pkl for list of options.', default='all')
    parser.add_argument('--win', type=int, default=10)
    parser.add_argument('--variance', type=float, nargs='+', help='explained variance values to try (e.g. --variance 0.6 0.7 0.8)', default=[0.80])
    parser.add_argument('--debug', type=bool, default=False)
    return parser.parse_args()


def setup_logging(debug=False):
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


import group as group
import config as config
import preproc_helpers as ph
import pickle
from itertools import product
from ieeg.decoding.models import PcaLdaClassification
from ieeg.arrays.label import LabeledArray
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from ieeg.decoding.decode import Decoder, classes_from_labels
from ieeg.calc.oversample import MinimumNaNSplit
from ieeg.calc.fast import mixup
from ieeg.navigate import channel_outlier_marker, trial_ieeg, outliers_to_nan
from ieeg.calc.scaling import rescale
from ieeg.timefreq.utils import crop_pad
from ieeg.timefreq import gamma
from ieeg.mt_filter import line_filter
import mne
import numpy as np
import matplotlib.pyplot as plt

import mne
mne.viz.set_3d_backend('pyvistaqt')
debug = False


def get_subject_list(layout, allowed_subjects=None):
    all_subjects = layout.get(return_type="id", target="subject")
    subjects = [s for s in all_subjects if s not in config.BAD_PATIENTS]
    if allowed_subjects:
        subjects = [s for s in subjects if s in allowed_subjects]
    return subjects


def get_epoch_config(epoch_mode):
    if epoch_mode == 0:
        return ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'GoCue/ListenSpeak', 'Response')
    elif epoch_mode == 1:
        return ('Stimulus/image/ListenSpeak', 'Stimulus/text/ListenSpeak', 'Stimulus/sound/ListenSpeak')
    elif epoch_mode == 2:
        return tuple(e for e in ["StartCue"] + list(map("/".join, product(["Stimulus", "GoCue/ListenSpeak", "Response"], ["image", "sound", "text"]))))
    elif epoch_mode == 3:
        return ('StartCue', 'Stimulus/text')
    elif epoch_mode == 4:
        return ('Stimulus/image/ListenSpeak', 'Stimulus/text/ListenSpeak')
    

def get_tuples_to_decode(percent=False, single_cond=False):
    '''Returns all defaults to run decoding on
    '''
    import itertools
    if single_cond:
        best_vars = [0.5, 0.8, 0.9]
    else:
        best_vars = [0.6, 0.7, 0.9] # ORDER: sound, image, text
    best_vars = [int(v * 100) for v in best_vars] if percent else best_vars

    combos = []
    combos += list(itertools.product(['stim_sound_LS'], ['sensory_sound', 'stim_sound_LS', 'sound_SM', 'sound_SM_AIT', 'SM_common_AIT'], [best_vars[0]]))
    combos += list(itertools.product(['stim_image_LS'], ['sensory_image', 'occipital', 'stim_image_LS', 'image_SM', 'image_SM_AIT', 'SM_common_AIT'], [best_vars[1]]))
    combos += list(itertools.product(['stim_text_LS'], ['sensory_text', 'occipital', 'vwfa', 'stim_text_LS', 'text_SM', 'text_SM_AIT', 'SM_common_AIT'], [best_vars[2]]))

    # combos += list(itertools.product(['stim_sound_LS'], ['sensory_sound'], [best_vars[0]]))
    # combos += list(itertools.product(['stim_image_LS'], ['sensory_image', 'occipital'], [best_vars[1]]))
    # combos += list(itertools.product(['stim_text_LS'], ['sensory_text', 'occipital'], [best_vars[2]]))

    return combos, best_vars


def get_times(name, samples=False):
    '''Times to use in decoding
    Time is used as a feature in our decoding
    '''
    if 'stim' in name:
        if samples:
            tmin=50
            tmax=150
        else:
            tmin = 0
            tmax = 1
    elif 'resp' in name:
        tmin = -1
        tmax = 1
    else:
        tmin = -0.5
        tmax = 1
    return tmin, tmax


def load_data(layout, data_type, name):
    '''Loads in zscores from LabeledArray.tofile() located in derivatives/stats/group
    '''
    from ieeg.arrays.label import LabeledArray
    import pickle


    with open(os.path.join(layout.root, 'derivatives', 'stats', 'group', 'sig_indices.pkl'), 'rb') as f:
        sig_idx = pickle.load(f)


    z_path = os.path.join(layout.root, 'derivatives', 'stats', 'group', data_type)

    out = LabeledArray.fromfile(z_path)
    
    # trim data
    tmin, tmax = get_times(name, samples=True)
    out = out[... , tmin:tmax]

    
    return out, sig_idx


def subselect_elecs(data, sig_idx, cond, elecs):
    '''Given the full data array (all subs), select certain chans

    Args:
        data (LabeledArray): zscored data of shape 
            [epochs (eg. stim_image_LS), condition (eg. star.png), channels ('sub-chan' format), trials, times]
        sig_idx (dictionary): dictionary of signficant indices given a certain condition
        cond (string): condition to find signficiant idx in
    Returns:
        out (LabeledArray): of shape
            [channels ('sub-chan' format), condition (eg. star.png), trials, times]
    '''
    chans = [c for c in data.labels[2][list(sig_idx[elecs])]] # find the electrodes to use

    data_split = {}

    for stim in data.labels[1]: # iterating through stimuli (apple, duck, umbrella, star) and adding sig chans data to a dict with keys that are stim
        data_split[stim] = data[cond,stim,chans,:,:]

    X_list = []
    y_list = []

    for stim, arr in data_split.items():
        data_np = arr.data  # shape: channels × trials × time
        logging.debug(f"{stim}: {data_np.shape}")
        n_trials = data_np.shape[1]
        
        # Add to the big array list
        X_list.append(data_np)  # will stack along trial axis
        y_list.extend([stim] * n_trials)

    # Stack along trial axis: shape becomes (channels, total_trials, time)
    X = np.concatenate(X_list, axis=1)  # shape: channels × total_trials × time
    y = np.array(y_list)                # shape: total_trials
    logging.debug(f"selected data shape: {X.shape}")
    return X, y


def PCA_LDA(X, y, cond, elecs, out_dir, var, window=None, shuffle=False):
    cats, labels = classes_from_labels(y)
    decoder = Decoder(cats, explained_variance=var, n_splits=5, n_repeats=10, da_type='lda')
    cm = decoder.cv_cm(X.swapaxes(0,1), labels, normalize='true', obs_axs=0, window=window, shuffle=shuffle, average_repetitions=False)

    # Save cm as a pickle
    result = {
        "condition": cond,
        "elecs": elecs,
        "data_shape": X.shape,
        "categories": list(cats.keys()),
        "variance_explained": var,
        "cm": cm
    }
    if 'sliding_window' in out_dir:
        result["window"] = window

    o_path = os.path.join(out_dir, 'cm')
    os.makedirs(o_path, exist_ok=True)
    
    with open(os.path.join(o_path, f"{cond}-{elecs}-{int(var*100)}-cm.pkl"), "wb") as f:
        pickle.dump(result, f)
    
    return cm, cats


def shuffle_wrapper(X, y, decode, cond, elecs, out_dir, var, window, shuffle=True):
    '''Runs sliding window with shuffled labels
    '''

    print(f'Running sliding_window {cond}, {elecs}')
    fig_dir = os.path.join(out_dir, 'sliding_window')
    os.makedirs(fig_dir, exist_ok=True)
    cm, cats = decode(X, y, cond, elecs, fig_dir, var, window=int(window), shuffle=True)
    dp.plot_window_group(results=cm,
                            cond_elec_pairs=[(cond, elecs, elecs)],
                            window=int(window),
                            plot_dir=fig_dir,
                            fig_title=f"{cond}_{elecs}_{int(var * 100)}.png",
                            var=var,
                            subtitle=f"Event: {cond}, Electrodes: {elecs}")


def run_decoding(decode_method, root, task, cond, data, sig_idx, use_match_cond, var, window, use_sig_elecs=True):
    '''
    Decode a single condition for a single condition.
    '''
    # Decide which decoder to use
    if decode_method == 'PCA_LDA':
        decode = PCA_LDA
    elif decode_method == 'TDCA_SVM':
        raise NotImplementedError("TDCA_SVM decoder not implemented yet.")
    else:
        raise ValueError(f"Unknown decoder: {decode_method}")
    out_dir = os.path.join(root, "derivatives", "decoding", decode_method, task)
    cm_dir = os.path.join(out_dir, 'cm')
    plot_dir = out_dir
    os.makedirs(cm_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    if use_match_cond is None:
        elecs = cond
    else:
        elecs = use_match_cond

    logging.info(f"Running decoding for {cond}, electrodes: {use_match_cond}")

    if 'Start' in cond or ('resp' in cond and use_sig_elecs):
        logging.info(f"Skipping {cond} due to cue or response")
        return
    
    X, y = subselect_elecs(data, sig_idx, cond, elecs)

    if task == 'sliding_window':
        cm, cats = decode(X, y, cond, elecs, out_dir, var, window=int(window))
        cm, cats = decode(X, y, cond, elecs, out_dir, var, window=int(window), shuffle=True) # run shuffled by default
        # dp.plot_window_group(results=cm,
        #                      cond_elec_pairs=[(cond, elecs, elecs)],
        #                      window=int(window),
        #                      plot_dir=plot_dir,
        #                      fig_title=f"{cond}_{elecs}_{int(var * 100)}.png",
        #                      var=var,
        #                      subtitle=f"Event: {cond}, Electrodes: {elecs}")
    elif task == 'single_cond':
        cm, cats = decode(X, y, cond, elecs, out_dir, var)
        # dp.plot_cm(cm, cond, elecs, cats, var, plot_dir)

    elif task == 'shuffle':
        # shuffle_wrapper(X, y, decode, cond, elecs, out_dir, var, window)å
        cm, cats = decode(X, y, cond, elecs, out_dir, var, window=int(window), shuffle=True)
    else:
        raise ValueError(f"Unknown task: {task}")
        

    logging.info(f"Finished decoding for {cond}")


def decoding_wrapper(algo, data, sig_idx, root, task, idx_list, epochs, variances, window=None, use_sig_elecs=True, debug=False):
    from joblib import Parallel, delayed
    from tqdm import tqdm
    import itertools

    if task == 'single_cond':
        single_cond=True
    else:
        single_cond=False

    if 'custom' in idx_list:
        combos, bv = get_tuples_to_decode(single_cond=single_cond)
    else:
        combos = list(itertools.product(epochs, idx_list, [variances[0]]))
        combos = [(e, None if i == 'None' else i, v) for e, i, v in combos]

    if len(variances) > 1: # RUN VARIANCE TESTING
        print(f'Running variance testing on {variances}')
        combs = (('stim_sound_LS', 'stim_sound_LS'), ('stim_image_LS', 'stim_image_LS'), ('stim_text_LS', 'stim_text_LS'))
        combos = list(itertools.product(combs, variances))
        Parallel(n_jobs=-1)(
            delayed(run_decoding)(algo,root,task,epoch,data,sig_idx,idx,var,window,use_sig_elecs)
            for (epoch, idx), var in tqdm(combos, desc="Decoding variance pairs")
        )   

    logging.info(f"Running combinations: {combos}")
    if debug:
        for epoch, idx, var in combos: # RUNNING COMBOS 1 AT A TIME TO DEBUG
            run_decoding(algo,root,task,epoch,data,sig_idx,idx,var,window,use_sig_elecs)
        return

    # Parallel decoding across all epoch × condition combinations
    Parallel(n_jobs=-1)(
        delayed(run_decoding)(algo,root,task,epoch,data,sig_idx,idx,var,window,use_sig_elecs)
        for epoch, idx, var in tqdm(combos, desc="Decoding epoch-idx pairs")
    )


def main():
    args = parse_args()
    layout = get_data("PictureNaming", root=config.LAB_root)
    root = layout.root
    task = args.task
    ep = get_epoch_config(args.conds)
    try:
        e, t, names = zip(*(ph.zip_epochs([ep])))
    except ValueError:
        e, t, names = zip(*(ph.zip_epochs(ep)))
    algo = args.decode
    window = args.win or None
    variances = args.variance
    debug = args.debug
    idx_list = args.idx

    data, sig_idx = load_data(layout, 'zscore', name='stim')

    decoding_wrapper(algo, data, sig_idx, root, task, idx_list, names, variances, window, debug=debug)


if __name__ == '__main__':
    main()