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

import decode_plotters as dp


def parse_args():
    parser = argparse.ArgumentParser(description="Decoding pipeline for PictureNaming")
    parser.add_argument('--task', type=str, help='decoding condition as str (options: single_cond, sliding_window, shuffle)')
    parser.add_argument('--decode', type=str, help='decoding algorithm to use as str (options: PCA_LDA, TDCA_SVM)', default='PCA_LDA')
    parser.add_argument('--conds', type=int, default=0)
    parser.add_argument('--idx', type=str, nargs='+', help='names of sig index dictionary keys to use to extract significant electrodes in various conditions. Check sig_indices.pkl for list of options.')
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
        return ('Stimulus/image/ListenSpeak')


def get_times(name):
    '''Times to use in decoding
    Time is used as a feature in our decoding
    '''
    if 'stim' in name:
        tmin = -0.5
        tmax = 1
    elif 'resp' in name:
        tmin = -1
        tmax = 1
    else:
        tmin = -0.5
        tmax = 1
    return tmin, tmax


def load_data(layout, data_type):
    '''Loads in zscores from LabeledArray.tofile() located in derivatives/stats/group
    '''
    from ieeg.arrays.label import LabeledArray
    import pickle


    with open(os.path.join(layout.root, 'derivatives', 'stats', 'group', 'sig_indices.pkl'), 'rb') as f:
        sig_idx = pickle.load(f)


    z_path = os.path.join(layout.root, 'derivatives', 'stats', 'group', data_type)

    out = LabeledArray.fromfile(z_path)
    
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
        # logging.debug(f"{stim}: {data_np.shape}")
        n_trials = data_np.shape[1]
        
        # Add to the big array list
        X_list.append(data_np)  # will stack along trial axis
        y_list.extend([stim] * n_trials)

    # Stack along trial axis: shape becomes (channels, total_trials, time)
    X = np.concatenate(X_list, axis=1)  # shape: channels × total_trials × time
    y = np.array(y_list)                # shape: total_trials
    # logging.debug(f"selected data shape: {X.shape}")
    return X, y


def PCA_LDA(X, y, cond, elecs, out_dir, var, window=None, shuffle=False):
    cats, labels = classes_from_labels(y)
    decoder = Decoder(cats, explained_variance=var, n_splits=5, n_repeats=10, da_type='lda')
    cm = decoder.cv_cm(X.swapaxes(0,1), labels, normalize='true', obs_axs=0, window=window, shuffle=shuffle)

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


def plot_cm(cm, selected_data, cond, elecs, cats, var, plot_dir):
    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=cats.keys())
    disp.plot(ax=ax)
    ax.set_title(f"Condition: {cond}, Elecs: {elecs}, Number of electrodes: {selected_data.shape[0]}, Variance Explained: {int(float(var) * 100)}%")
    var_dir = os.path.join(plot_dir, f"{int(float(var) * 100)}")
    os.makedirs(var_dir, exist_ok=True)
    fname = os.path.join(var_dir, f"{cond}-elecs_{elecs}.png")
    fig.savefig(fname, dpi=300, bbox_inches='tight')

    
    plt.close(fig)


def plot_sliding_window(cm, selected_data, time_window, cond, elecs, var, plot_dir, window):
    '''Calculates accuracy and plots accuracy as a time trace
    '''
    acc = [np.trace(t) / np.sum(t) for t in cm]
    window_centers = np.arange(selected_data.shape[-1] - window + 1) + window // 2
    times = np.array([float(t) for t in time_window])
    plot_times = times[window_centers]

    fig, ax = plt.subplots()
    ax.plot(plot_times, acc, label=cond)
    ax.set_title(f"Condition: {cond}, Elecs: {elecs}, Number of electrodes: {selected_data.shape[0]},\nWindow Size: {window}, Variance Explained: {int(float(var) * 100)}%")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Decoding Accuracy")
    ax.axvline(0, color='k', linestyle='--')
    ax.axhline(.25, color='pink', linestyle='--')
    ax.set_ylim(0, 1)

    var_dir = os.path.join(plot_dir, f"{int(float(var) * 100)}")
    os.makedirs(var_dir, exist_ok=True)
    fig.savefig(os.path.join(var_dir, f"{cond}_{elecs}.png"), bbox_inches='tight')
    plt.close(fig)


def shuffle_wrapper(X, y, decode, cond, elecs, out_dir, var, window, shuffle=True):
    '''Runs sliding window and single cond with shuffled labels
    '''
    print(f'Running single_cond {cond}, {elec}')
    fig_dir = os.path.join(out_dir, 'single_cond')
    os.makedirs(fig_dir, exist_ok=True)
    cm, cats = decode(X, y, cond, elecs, fig_dir, var, shuffle=True)
    dp.plot_cm(cm, cond, elecs, cats, var, fig_dir)

    print(f'Running sliding_window {cond}, {elec}')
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
        # plot_sliding_window(cm, X, data.labels[4], cond, elecs, var, plot_dir, int(window))
        dp.plot_window_group(results=cm,
                             cond_elec_pairs=[(cond, elecs, elecs)],
                             window=int(window),
                             plot_dir=plot_dir,
                             fig_title=f"{cond}_{elecs}_{int(var * 100)}.png",
                             var=var,
                             subtitle=f"Event: {cond}, Electrodes: {elecs}")
    elif task == 'single_cond':
        cm, cats = decode(X, y, cond, elecs, out_dir, var)
        dp.plot_cm(cm, cond, elecs, cats, var, plot_dir)

    elif task == 'shuffle':
        shuffle_wrapper(X, y, decode, cond, elecs, out_dir, var, window)
    else:
        raise ValueError(f"Unknown task: {task}")
        

    logging.info(f"Finished decoding for {cond}")


def decoding_wrapper(algo, data, sig_idx, root, task, idx_list, epochs, variances, window=None, use_sig_elecs=True, debug=False):
    from joblib import Parallel, delayed
    from tqdm import tqdm
    import itertools

    combos = list(itertools.product(epochs, idx_list))
    combos = [(e, None if i == 'None' else i) for e, i in combos]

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
        for epoch, idx in combos: # RUNNING COMBOS 1 AT A TIME TO DEBUG
            run_decoding(algo,root,task,epoch,data,sig_idx,idx,variances[0],window,use_sig_elecs)
        return

    # Parallel decoding across all epoch × condition combinations
    Parallel(n_jobs=-1)(
        delayed(run_decoding)(algo,root,task,epoch,data,sig_idx,idx,variances[0],window,use_sig_elecs)
        for epoch, idx in tqdm(combos, desc="Decoding epoch-idx pairs")
    )



def main():
    args = parse_args()
    layout = get_data("PictureNaming", root=config.LAB_root)
    root = layout.root
    task = args.task
    ep = get_epoch_config(args.conds)
    if len([ep]) == 1:
        e, t, names = zip(*(ph.zip_epochs([ep])))
    else:
        e, t, names = zip(*(ph.zip_epochs(ep)))
    algo = args.decode
    window = args.win or None
    variances = args.variance
    debug = args.debug
    idx_list = args.idx

    data, sig_idx = load_data(layout, 'zscore')

    decoding_wrapper(algo, data, sig_idx, root, task, idx_list, names, variances, window, debug=debug)


if __name__ == '__main__':
    main()