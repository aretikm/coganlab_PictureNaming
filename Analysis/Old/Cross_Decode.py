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
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'

utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Analysis')
old = os.path.join(directory, 'Old')
sys.path.append(utils)
sys.path.append(analysis)
sys.path.append(old)


def parse_args():
    parser = argparse.ArgumentParser(description="Cross-modality Decoding pipeline for PictureNaming")
    parser.add_argument('--algo', type=str, help='decoding algorithm to use as str (options: PCA_LDA, TDCA_SVM)', default='PCA_LDA')
    parser.add_argument('--job_idx', type=int, help='Index into condition/electrode combos', default=0)
    parser.add_argument('--mode', type=str, help='Perform spatiotemporal or sliding window decoding (options: spatiotemporal, sliding_window)', default='spatiotemporal')
    parser.add_argument('--cca', type=str, help='Whether to use CCA before decoding, and over which dimension (options: channels, trials, none)', default='none')
    parser.add_argument('--shuffle', action='store_true', help='Shuffle the labels before decoding to get empirical chance level')
    parser.add_argument('--randomize', action='store_true', help='Randomize the data before decoding to get empirical chance level')
    parser.add_argument('--debug', action='store_true')
    return parser.parse_args()

def setup_logging(debug=False):
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    
    # Set logging level
    lev = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=lev,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )


import group as group
import config as config
from itertools import product


def run_decoding(decode_opts):
    algo = decode_opts['config']['algo']
    mode = decode_opts['config']['mode']
    cond1 = decode_opts['cond1']
    cond2 = decode_opts['cond2']
    elecs = decode_opts['elecs']

    decode_opts['out_dir'] = os.path.join(decode_opts['config']['root'], "derivatives", "decoding", 'cross_modality', algo, mode)
    logging.info(f"Running decoding trained on {cond1}, tested on {cond2}, electrodes: {elecs}")

    logging.info(f"Decoding options: {decode_opts}")
    data, sig_idx = load_data(decode_opts['config']['root'], 'zscore', name='stim', ep=mode)
    all_elecs = set()
    for key in sig_idx.keys():
        if key == 'stim_visual_JL':
            continue
        all_elecs |= sig_idx[key]
    sig_idx['all_elecs'] = all_elecs

    if decode_opts['hypertune']:
        model, param_grid = make_model_params(algo)
        run_cross_decoding_tuning(model, param_grid, data, sig_idx, decode_opts)
    elif decode_opts['cca']:

        if mode == 'spatiotemporal':
            model = make_model(algo)
            run_cross_decoding_CCA(model, data, sig_idx, decode_opts)
        elif mode == 'sliding_window':
            run_cross_decoding_CCA_sliding_win(data, sig_idx, decode_opts) # removing passing model in and making new classifier per window to avoid editing svm
        else:
            logging.error(f"ERROR: {mode} mode not found with CCA")
    else:
        model = make_model(algo)
        run_cross_decoding_base(model, data, sig_idx, decode_opts)


    logging.info(f"Finished decoding trained on {cond1}, tested on {cond2}, electrodes: {elecs}")


def decoding_wrapper(config_opts):
    from joblib import Parallel, delayed
    from tqdm import tqdm
    import itertools
    from copy import deepcopy

    if 'PCA' in config_opts['algo'] or 'TDCA' in config_opts['algo']:
        flatten=False
    else:
        flatten=True

    postfix = ''

    decode_opts = {
                'config': config_opts,  
                'augment':False,#{'steps': 1, 'reps': 1},
                'flatten': flatten,
                'hypertune': False
                }
    if config_opts['shuffle']:
        decode_opts['shuffle'] = True
        postfix += 'shuff_'
    
    if config_opts['randomize']:
        decode_opts['randomize'] = True
        postfix += 'rand_'
    
    if config_opts['cca'] != 'none':
        decode_opts['cca'] = True
        decode_opts['cca_dim'] = config_opts['cca']
        if config_opts['mode'] == 'spatiotemporal':
            postfix += f"cca_{config_opts['cca']}"
        elif config_opts['mode'] == 'sliding_window':
            postfix += f"cca_{config_opts['cca']}_whole"

    
    decode_opts['postfix'] = postfix if postfix != '' else None

    combos = get_tuples_cross()
    logging.info(f"Running decoding for {len(combos)} combinations of conditions and electrodes")
    logging.info(f"\tCombos: {combos}")
    decode_opts['cond1'], decode_opts['cond2'], decode_opts['elecs'] = combos[config_opts['job_idx']]
    logging.info(decode_opts)
    logging.info(f"STARTING job {args.job_idx} with {decode_opts['cond1']}, {decode_opts['cond2']}, {decode_opts['elecs']}, algo={decode_opts['config']['algo']}")
    run_decoding(decode_opts)
    logging.info(f"FINISHED job {args.job_idx} with {decode_opts['cond1']}, {decode_opts['cond2']}, {decode_opts['elecs']}, algo={decode_opts['config']['algo']}")


if __name__ == '__main__':
    args = parse_args()

    layout = get_data("PictureNaming", root=config.LAB_root)
    root = layout.root
    
    algo = args.algo
    debug = args.debug
    setup_logging(debug)

    config_opts = {
        'root': root,
        'algo': algo,
        'job_idx': args.job_idx,
        'mode': args.mode,
        'debug': debug,
        'shuffle': args.shuffle,
        'randomize': args.randomize,
        'cca': args.cca
    }

    decoding_wrapper(config_opts)

