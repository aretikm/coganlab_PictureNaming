import logging  # FIGURE OUT LOGGING
import os
import argparse
from itertools import product
from ieeg.io import get_data
import traceback
from Decoders import *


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
    parser.add_argument('--win', type=int, default=None)
    parser.add_argument('--debug', action='store_true')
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
from itertools import product

import mne
import numpy as np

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
    

def get_tuples_to_decode(use_var, percent=False, single_cond=False):
    '''Returns all defaults to run decoding on
    '''
    import itertools
    if single_cond:
        best_vars = [0.5, 0.8, 0.9]
    else:
        best_vars = [0.6, 0.7, 0.9] # ORDER: sound, image, text
    best_vars = [int(v * 100) for v in best_vars] if percent else best_vars

    if use_var:
        bv = best_vars
    else:
        bv=None

    combos = []
    # combos += list(itertools.product(['stim_sound_LS'], ['sensory_sound', 'stim_sound_LS', 'sound_SM', 'sound_SM_AIT', 'SM_common_AIT']))
    # combos += list(itertools.product(['stim_image_LS'], ['sensory_image', 'occipital', 'stim_image_LS', 'image_SM', 'image_SM_AIT', 'SM_common_AIT']))
    # combos += list(itertools.product(['stim_text_LS'], ['sensory_text', 'occipital', 'vwfa', 'stim_text_LS', 'text_SM', 'text_SM_AIT', 'SM_common_AIT']))
    
    combos += list(itertools.product(['stim_sound_LS'], ['sensory_sound', 'stim_sound_LS']))
    combos += list(itertools.product(['stim_image_LS'], ['sensory_image', 'occipital', 'vwfa', 'stim_image_LS']))
    combos += list(itertools.product(['stim_text_LS'], ['sensory_text', 'occipital', 'vwfa', 'stim_text_LS']))

    # combos += list(itertools.product(['stim_sound_LS'], ['stim_sound_LS']))
    # combos += list(itertools.product(['stim_image_LS'], ['stim_image_LS']))
    # combos += list(itertools.product(['stim_text_LS'], ['stim_text_LS']))

    return combos, bv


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


def load_data(root, data_type, name):
    '''Loads in zscores from LabeledArray.tofile() located in derivatives/stats/group
    '''
    from ieeg.arrays.label import LabeledArray
    import pickle


    with open(os.path.join(root, 'derivatives', 'stats', 'group', 'sig_indices.pkl'), 'rb') as f:
        sig_idx = pickle.load(f)


    z_path = os.path.join(root, 'derivatives', 'stats', 'group', data_type)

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


def run_decoding(decode_opts):
    '''
    Decode a single condition for a single condition.
    '''
    # Decide which decoder to use
    task = decode_opts['config']['task']
    algo = decode_opts['config']['algo']
    if algo == 'PCA_LDA':
        decode = PCA_LDA
    elif algo == 'TDCA_SVM':
        decode = TDCA_SVM
    elif algo == 'PCA_SVM':
        decode = PCA_SVM
    elif algo == 'linearSVM':
        if task == 'tuning':
            from sklearn.svm import SVC
            model = SVC(class_weight='balanced')
            param_grid = [{'kernel': ['linear'],'C': [0.1, 1, 10]},
                        #   {'kernel': ['rbf'], 'C': [0.1, 1, 10], 'gamma': ['scale', 'auto', 0.01, 0.001]}
                        ]
        elif task == 'single_cond':
            decode = linearSVM
    elif algo == 'rbfSVM':
        decode = rbfSVM
    elif algo == 'polySVM':
        decode = polySVM
    elif algo == 'sigmoidSVM':
        decode = sigmoidSVM
    else:
        raise ValueError(f"Unknown decoder: {algo}")
    
    decode_opts['out_dir'] = os.path.join(decode_opts['config']['root'], "derivatives", "decoding", algo, decode_opts['config']['task'])

    logging.info(f"Running decoding for {decode_opts['epoch']}, electrodes: {decode_opts['idx']}")
    
    data, sig_idx = load_data(decode_opts['config']['root'], 'zscore', name='stim')

    X, y = subselect_elecs(data, sig_idx, decode_opts['epoch'], decode_opts['idx'])
    
    logging.info("Data selected")
    
    if task == 'sliding_window':
        raise NotImplementedError("Sliding Window not implemented for custom decoders")
        cm, cats = decode(X, y, decode_opts)
    elif task == 'tuning':
        decode_hyperparams(model, param_grid, X, y, decode_opts)

    elif task == 'single_cond':
        decode(X, y, decode_opts)
        # cond = decode_opts['epoch']
        # elecs = decode_opts['idx']
        # out_dir = decode_opts['out_dir']
        # var=None
        # cm, cats = decode(X, y, cond, elecs, out_dir, var)
        # dp.plot_cm(cm, cond, elecs, cats, var, out_dir)

    elif task == 'shuffle':
        raise NotImplementedError("Shuffle not implemented for custom decoders")
        cm, cats = decode(X, y, cond, elecs, out_dir, var, window=int(window), shuffle=True)
    else:
        raise ValueError(f"Unknown task: {task}")
        

    logging.info(f"Finished decoding for {decode_opts['epoch']}")


def decoding_wrapper(config_opts):
    from joblib import Parallel, delayed
    from tqdm import tqdm
    import itertools
    from copy import deepcopy

    if config_opts['task'] == 'single_cond':
        single_cond=True
    else:
        single_cond=False


    if 'PCA' in config_opts['algo'] or 'TDCA' in config_opts['algo']:
        flatten=False
        var=True
    else:
        flatten=True
        var=False

    decode_opts = {
                'config': config_opts,  
                'augment':False,#{'steps': 1, 'reps': 1},
                'flatten': flatten,
                'postfix': 'hyp' 
                }
    
    combos, bv = get_tuples_to_decode(single_cond=single_cond, use_var=var)

    logging.info(f"Running combinations: {combos}")
    if config_opts['debug'] or config_opts['task'] == 'single_cond':
        logging.info(f"Running combos one at a time")
        for i, (epoch, idx) in enumerate(combos): # RUNNING COMBOS 1 AT A TIME TO AVOID CRASHES
            logging.info(f"Running {epoch} - {idx}")
            decode_opts['epoch'] = epoch
            decode_opts['idx'] = idx
            decode_opts['variance'] = bv[i] if bv is not None else None
            run_decoding(decode_opts)
        return

    #Parallel decoding across all epoch × condition combinations
    if config_opts['task'] == 'tuning':
        Parallel(n_jobs=-1)(
            delayed(run_decoding)({**deepcopy(decode_opts), 'epoch': epoch, 'idx': idx, 'variance': bv[i] if bv is not None else None})
            for i, (epoch, idx) in enumerate(tqdm(combos, desc="Decoding epoch-idx pairs"))
        )


def main():
    args = parse_args()
    
    layout = get_data("PictureNaming", root=config.LAB_root)
    root = layout.root
    task = args.task

    algo = args.decode
    window = args.win or None
    debug = args.debug
    setup_logging(debug)

    config_opts = {
        'root': root,
        'task': task,
        'algo': algo,
        'window': window,
        'debug': debug
    }
    
    decoding_wrapper(config_opts)


if __name__ == '__main__':
    main()