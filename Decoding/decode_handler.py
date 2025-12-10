
import argparse
import logging
import os
import sys
from joblib import Parallel, delayed
import numpy as np
import h5py



from Decoder import BaseDecoder, CrossModalityDecoder
from decode_utils import load_roi_data, get_epochs, get_times

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

def build_estimator():
    from sklearn.pipeline import make_pipeline
    from sklearn.decomposition import PCA
    from sklearn.svm import SVC

    pipeline = make_pipeline(SVC(kernel='linear'))

    return pipeline


def run_cross(
        root,
        train_roi,
        test_roi,
        option,
        n_components,
        n_iterations, n_folds,
        n_jobs,
        window, step
):
    decode_type='SW' if window is not None else 'ST'
    logging.info(f'Decoding: {decode_type}')
    train_epoch, test_epoch, suf = get_epochs(option, 'LS')
    tmin, tmax, note = get_times(decode_type)

    X1, y1 = load_roi_data(root, train_roi, train_epoch, tmin=tmin, tmax=tmax, use_musc=False)
    X2, y2 = load_roi_data(root, test_roi, test_epoch, tmin=tmin, tmax=tmax, use_musc=False)

    
    decoder = CrossModalityDecoder(
        estimator = build_estimator(),
        n_repeats = n_iterations,
        window = window,
        step = step,
        n_component = n_components,
        n_splits = n_folds,
        n_jobs = n_jobs
    )

    logging.info('Starting Decoding...')
    acc, mask, p = decoder.run_sig(X1, y1, X2, y2)
    logging.info(f"Mean decoding accuracy: {acc}\nSignificant? {mask}, p={p}")

    fname = f'(PCA_CCA)(SVM)({decode_type})-{option}-(roi){train_roi}-{test_roi}-{note}.h5'

    save_path = os.path.join(root, 'derivatives', 'decoding', decode_type, fname)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    decoder.save_hdf5(save_path)


if __name__ == '__main__':
    # run_cross(
    #     root=r'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS',
    #     train_roi='sound_SM_AIT',
    #     test_roi = 'image_SM_AIT',
    #     option = '(stim)sound2image',
    #     n_components=None,
    #     n_iterations=5,
    #     n_folds=None,
    #     n_jobs=-1,
    #     window=10, step=1
    # )

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS")
    parser.add_argument("--train_roi", type=str, default="stim_sound_AIT")
    parser.add_argument("--test_roi", type=str, default="stim_image_AIT")
    parser.add_argument("--n_components", type=int, default=None)
    parser.add_argument("--n_iterations", type=int, default=100)
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--n_folds", type=int, default=10)
    parser.add_argument("--option", type=str, default="(stim)sound2image")
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--step", type=int, default=None)
    args = parser.parse_args()

    run_cross(**vars(args))
