import logging  # FIGURE OUT LOGGING
import os
import argparse
from itertools import product
from ieeg.io import get_data
import traceback
from Decoders import *
from decode_helpers import *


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


def run_decoding(decode_opts):
    '''
    Decode a single condition for a single condition.
    '''
    # Decide which decoder to use
    task = decode_opts['config']['task']
    algo = decode_opts['config']['algo']
    if task == 'single_cond':
        if algo == 'PCA_LDA':
            decode = PCA_LDA
        elif algo == 'TDCA_SVM':
            decode = TDCA_SVM
        elif algo == 'PCA_SVM':
            decode = PCA_SVM
        elif algo == 'linearSVM':
            decode = linearSVM
        else:
            raise ValueError(f"Unknown decoder: {algo}")
    
    elif task == 'tuning':
        model, param_grid = make_model(algo)
    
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
    else:
        flatten=True

    var = False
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