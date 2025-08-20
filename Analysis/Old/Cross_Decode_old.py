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
sys.path.append(utils)
sys.path.append(analysis)


def parse_args():
    parser = argparse.ArgumentParser(description="Cross-modality Decoding pipeline for PictureNaming")
    parser.add_argument('--algo', type=str, help='decoding algorithm to use as str (options: PCA_LDA, TDCA_SVM)', default='PCA_LDA')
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


def run_decoding(decode_opts):
    algo = decode_opts['config']['algo']
    cond1 = decode_opts['cond1']
    cond2 = decode_opts['cond2']
    elecs = decode_opts['elecs']

    decode_opts['out_dir'] = os.path.join(decode_opts['config']['root'], "derivatives", "decoding", 'cross_modality', algo)
    logging.info(f"Running decoding trained on {cond1}, tested on {cond2}, electrodes: {elecs}")

    data, sig_idx = load_data(decode_opts['config']['root'], 'zscore', name='stim')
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
        model = make_model(algo)
        run_cross_decoding_CCA(model, data, sig_idx, decode_opts, n_jobs=1)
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

    decode_opts = {
                'config': config_opts,  
                'augment':False,#{'steps': 1, 'reps': 1},
                'flatten': flatten,
                'hypertune': False,
                'cca': True
                }
    
    combos = get_tuples_cross()
    
    if config_opts['debug']:
        logging.info(f"Running combos one at a time")
        for i, (cond1, cond2, elecs) in enumerate(combos):
            decode_opts['cond1'] = cond1
            decode_opts['cond2'] = cond2
            decode_opts['elecs'] = elecs

            run_decoding(decode_opts)
            return
        
    Parallel(n_jobs=4, backend='threading')(
        delayed(run_decoding)({**deepcopy(decode_opts), 'cond1': cond1, 'cond2': cond2, 'elecs': elecs})
        for i, (cond1, cond2, elecs) in enumerate(tqdm(combos, desc='Running cross-modality decoding'))
    )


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
        'debug': debug
    }

    decoding_wrapper(config_opts)

