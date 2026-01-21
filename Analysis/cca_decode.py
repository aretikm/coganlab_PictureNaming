#!/usr/bin/env python3
"""Clean and efficient cross-modality decoding implementation."""

import argparse
import h5py
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from mne.decoding import Vectorizer
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from cross_decoder import (CrossDecoder, cross_domain_permutation_scores_flexible, 
                           load_roi_data, _balance_datasets, cross_domain_cv_score_sliding,cross_domain_cv_predict,
                           cross_domain_permutation_scores_sliding)
from ieeg.calc.oversample import MinimumNaNSplit
import logging
import sys
from tqdm import tqdm
import os
from joblib import Parallel, delayed

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

def get_times(decode_type):
    match decode_type:
        case 'spatiotemporal':
            tmin = 0
            tmax = 100
            note='whole'
        case 'predict_st':
            tmin = 0
            tmax = 0.5
            note='predict'
        case 'sliding_window':
            tmin = -0.5
            tmax = 2
            note='clean'
    logging.info(f"Using window: {tmin}-{tmax}s, noted as: {note}")
    return tmin, tmax, note


def get_epochs(option):
    use_suff = 'LS'
    match option:
        case '(stim)sound2sound':
            train_epoch, test_epoch = 'stim_sound', 'stim_sound'
        case '(stim)sound2image':
            train_epoch, test_epoch = 'stim_sound', 'stim_image'
        case '(stim)sound2text':
            train_epoch, test_epoch = 'stim_sound', 'stim_text'
        case '(stim)image2sound':
            train_epoch, test_epoch = 'stim_image', 'stim_sound'
        case '(stim)image2image':
            train_epoch, test_epoch = 'stim_image', 'stim_image'
        case '(stim)image2text':
            train_epoch, test_epoch = 'stim_image', 'stim_text'
        case '(stim)text2sound':
            train_epoch, test_epoch = 'stim_text', 'stim_sound'
        case '(stim)text2image':
            train_epoch, test_epoch = 'stim_text', 'stim_image'
        case '(stim)text2text':
            train_epoch, test_epoch = 'stim_text', 'stim_text'

    train_epoch += f'_{use_suff}'
    test_epoch += f'_{use_suff}'
    logging.info(f"Training on: {train_epoch}\nTesting on: {test_epoch}")
    return train_epoch, test_epoch, use_suff

def main(root,
        decode_type,
        train_roi,
        test_roi,
        n_components,
        n_permutations,
        n_jobs,
        n_folds,
        n_iterations,
        option,
        use_musc):
    
    logging.info('CCA on full window (0-1s), training and testing on single ROI')
    
    # Load epochs and timing
    train_epoch, test_epoch, suf = get_epochs(option)
    tmin, tmax, note = get_times(decode_type)

    # Load train/test data
    X1, y1 = load_roi_data(root, train_roi, train_epoch, tmin=0, tmax=1, use_musc=use_musc)
    X2, y2 = load_roi_data(root, test_roi, test_epoch, tmin=0, tmax=1, use_musc=use_musc)

    # Balance datasets
    X1, X2, y1, y2 = _balance_datasets(X1.copy(), y1.copy(), X2.copy(), y2.copy())

    # Build estimator
    estimator = make_pipeline(
        Vectorizer(),
        StandardScaler(),
        SVC(kernel='linear')
    )

    def run_iteration(i, X1, X2, y1, y2, estimator, n_components, n_folds, n_permutations, tmin, tmax, test_roi):
        logging.info(f'Iteration {i+1}')
        cross_decoder = CrossDecoder(
            estimator=estimator,
            n_components=n_components,
        )

        msn = StratifiedKFold(n_splits=n_folds, shuffle=True)

        try:
            obs_scores, perm_scores, p_value = cross_domain_permutation_scores_flexible(
                X1=X1,
                X2=X2,
                y1=y1,
                y2=y2,
                cv=msn,
                cross_decoder=cross_decoder,
                n_jobs=1,  # inner parallelization handled separately if needed
                n_permutations=n_permutations,
                t1_cut=tmin,
                t2_cut=tmax
            )
            return obs_scores, perm_scores, p_value
        except Exception as e:
            logging.warning(f'Iteration {i+1} failed for ROI {test_roi}: {e}')
            return None  # handle failed iterations

    # --- Run in parallel ---
    results = Parallel(n_jobs=-1, backend="loky")(  # use -1 for all cores
        delayed(run_iteration)(
            i, X1, X2, y1, y2, estimator, n_components, n_folds, n_permutations, tmin, tmax, test_roi
        )
        for i in range(n_iterations)
    )

    # --- Filter out failed iterations ---
    results = [r for r in results if r is not None]

    # --- Stack results ---
    all_scores, all_baselines, all_p_values = zip(*results)
    all_scores = np.stack(all_scores)
    all_baselines = np.stack(all_baselines)
    all_p_values = np.array(all_p_values)

    # Save results to HDF5
    decode_root = os.path.join(root, 'derivatives', 'decoding')
    datatype = f'(CCA-SVM)-{decode_type}-{option}-{suf}-{note}'
    network_root = os.path.join(decode_root, f"net-{train_roi}")
    os.makedirs(network_root, exist_ok=True)

    save_path = os.path.join(network_root, datatype + '.h5')
    with h5py.File(save_path, 'w') as f:
        f.create_dataset('scores', data=all_scores)
        f.create_dataset('baseline', data=all_baselines)
        f.create_dataset('p_values', data=all_p_values)
        f.create_dataset('train_roi', data=train_roi)
        f.create_dataset('test_roi', data=test_roi)

        f.attrs['train_on'] = train_epoch
        f.attrs['test_on'] = test_epoch
        f.attrs['decode_type'] = decode_type
        f.attrs['n_components'] = n_components
        f.attrs['n_permutations'] = n_permutations
        f.attrs['n_folds'] = n_folds
        f.attrs['tmin'] = tmin
        f.attrs['tmax'] = tmax

    return


def run_predict_spatiotemporal(root,
                                decode_type,
                                train_roi,
                                test_roi,
                                n_components,
                                n_permutations,
                                n_jobs,
                                n_folds,
                                n_iterations,
                                option,
                                use_musc):
    
    # Load epochs and timing
    train_epoch, test_epoch, suf = get_epochs(option)
    tmin, tmax, note = get_times(decode_type)

    # Load train/test data
    X1, y1 = load_roi_data(root, train_roi, train_epoch, tmin=tmin, tmax=tmax, use_musc=use_musc)
    X2, y2 = load_roi_data(root, test_roi, test_epoch, tmin=tmin, tmax=tmax, use_musc=use_musc)

    # Balance datasets
    X1, X2, y1, y2 = _balance_datasets(X1.copy(), y1.copy(), X2.copy(), y2.copy())

    # Build estimator
    estimator = make_pipeline(
        Vectorizer(),
        StandardScaler(),
        SVC(kernel='linear')
    )

    cross_decoder = CrossDecoder(
        estimator=estimator,
        n_components=n_components
    )

    msn = StratifiedKFold(n_splits=n_folds, shuffle=True)

    # Run cross-domain prediction
    try:
        y_pred = cross_domain_cv_predict(
            X1=X1,
            X2=X2,
            y1=y1,
            y2=y2,
            cv=msn,
            cross_decoder=cross_decoder,
            n_jobs=n_jobs
        )
    except Exception as e:
        logger.warning(f'Failed to process test ROI {test_roi}: {e}')
        return

    # Save results to HDF5
    decode_root = os.path.join(root, 'derivatives', 'decoding')
    datatype = f'(CCA-SVM)-{decode_type}-{option}-{suf}-{note}'
    network_root = os.path.join(decode_root, f"net-{train_roi}")
    os.makedirs(network_root, exist_ok=True)

    save_path = os.path.join(network_root, datatype + '.h5')

    with h5py.File(save_path, 'w') as f:
        f.create_dataset('y_true', data=np.array(y2, dtype="S"))
        f.create_dataset('y_pred', data=np.array(y_pred, dtype="S"))
        f.create_dataset('train_roi', data=train_roi)
        f.create_dataset('test_roi', data=test_roi)

        f.attrs['train_on'] = train_epoch
        f.attrs['test_on'] = test_epoch
        f.attrs['decode_type'] = decode_type
        f.attrs['n_components'] = n_components
        f.attrs['n_permutations'] = n_permutations
        f.attrs['n_iterations'] = n_iterations
        f.attrs['n_folds'] = n_folds
        f.attrs['tmin'] = tmin
        f.attrs['tmax'] = tmax

    
    return

def run_sliding_window(root,
                        decode_type,
                        train_roi,
                        test_roi,
                        n_components,
                        n_permutations,
                        n_jobs,
                        n_folds,
                        n_iterations,
                        option,
                        use_musc):

    train_epoch, test_epoch, suf = get_epochs(option)
    tmin, tmax, note = get_times(decode_type)

    # load train/test data
    X1, y1 = load_roi_data(root, train_roi, train_epoch, tmin=tmin, tmax=tmax, use_musc=use_musc)
    X2, y2 = load_roi_data(root, test_roi, test_epoch, tmin=tmin, tmax=tmax, use_musc=use_musc)

    # balance datasets
    X1, X2, y1, y2 = _balance_datasets(X1.copy(), y1.copy(), X2.copy(), y2.copy())

    # build estimator
    estimator = make_pipeline(
        Vectorizer(),
        StandardScaler(),
        SVC(kernel='linear')
    )
    
    # prepare storage for iterations
    all_scores = []
    all_baselines = []
    all_p_values = []

    for i in range(n_iterations):
        logging.info(f"Sliding window iteration {i+1}/{n_iterations}")

        cross_decoder = CrossDecoder(
            estimator=estimator,
            n_components=n_components,
            decode_type='sliding_window'
        )

        msn = StratifiedKFold(n_splits=n_folds, shuffle=True)

        try:
            obs_scores, perm_scores, p_value = cross_domain_permutation_scores_sliding(
                X1=X1,
                y1=y1,
                X2=X2,
                y2=y2,
                cv=msn,
                cross_decoder=cross_decoder
            )

            all_scores.append(obs_scores)
            all_baselines.append(perm_scores)
            all_p_values.append(p_value)

        except Exception as e:
            logger.warning(f"Iteration {i+1} failed for ROI {test_roi}: {e}")

    # stack iterations
    all_scores = np.stack(all_scores)       # shape: (n_iterations, n_windows, n_epochs)
    all_baselines = np.stack(all_baselines) # shape: (n_iterations, n_windows, n_permutations, n_epochs)
    all_p_values = np.array(all_p_values)   # shape: (n_iterations, n_windows, n_epochs)

    # save results to HDF5
    decode_root = os.path.join(root, "derivatives", "decoding")
    datatype = f"(CCA-SVM)-{decode_type}-{option}-{suf}-{note}"
    network_root = os.path.join(decode_root, f"net-{train_roi}")
    os.makedirs(network_root, exist_ok=True)

    save_path = os.path.join(network_root, datatype + ".h5")
    with h5py.File(save_path, "w") as f:
        f.create_dataset("scores", data=all_scores)
        f.create_dataset("baseline", data=all_baselines)
        f.create_dataset("p_values", data=all_p_values)
        f.create_dataset("train_roi", data=train_roi)
        f.create_dataset("test_roi", data=test_roi)

        f.attrs["train_on"] = train_epoch
        f.attrs["test_on"] = test_epoch
        f.attrs["decode_type"] = decode_type
        f.attrs["n_components"] = n_components
        f.attrs["n_folds"] = n_folds
        f.attrs["n_permutations"] = n_permutations
        f.attrs['n_iterations'] = n_iterations
        f.attrs["window_size"] = cross_decoder.window_size
        f.attrs["step_size"] = cross_decoder.step_size
        f.attrs["tmin"] = tmin
        f.attrs["tmax"] = tmax

    return


def test(
    root,
    decode_type,
    train_roi,
    test_rois,
    n_components,
    n_permutations,
    n_jobs,
    n_folds,
    n_iterations,
    option,
    use_musc
):
    from cross_decoder import cross_domain_permutation_scores, cross_domain_permutation_scores_flexible

    train_roi = 'stim_sound_AIT'
    test_roi = 'stim_image_AIT'
    logging.info("Testing")
    train_epoch, test_epoch, suf = 'stim_sound_LS', 'stim_image_LS', 'LS'
    
    tmin, tmax = 0,1
    X1, y1 = load_roi_data(root, train_roi, train_epoch, tmin=tmin, tmax=tmax, use_musc=use_musc)
    X1_full, y1_full = load_roi_data(root, train_roi, train_epoch, tmin=0, tmax=1, use_musc=use_musc)

    X2, y2 = load_roi_data(root, test_roi, test_epoch, tmin=tmin, tmax=tmax, use_musc=use_musc)
    X2_full, y2_full = load_roi_data(root, test_roi, test_epoch, tmin=0, tmax=1, use_musc=use_musc)

    X1, X2, y1, y2 = _balance_datasets(X1.copy(), y1.copy(), X2.copy(), y2.copy())
    X1_full, X2_full, _, _ = _balance_datasets(X1_full.copy(), y1_full.copy(), X2_full.copy(), y2_full.copy())
    
    estimator = make_pipeline(
            Vectorizer(),
            StandardScaler(),
            # PCA(n_components=variance, random_state=42),
            SVC(kernel='linear')
        )
    
    cross_decoder = CrossDecoder(
            estimator=estimator,
            n_components=n_components,
            
        )
    
    all_obs_scores, all_perm_scores, all_p_values = [], [], []
    for i in range(n_iterations):
        logging.info(f"Running iteration: {i}")
        # msn = MinimumNaNSplit(n_splits=n_folds, n_repeats=1)
        msn = StratifiedKFold(n_splits=n_folds, shuffle=True)
            

        # obs_scores_og, _, _ = cross_domain_permutation_scores(X1, y1, X2, y2,
        #                                                       msn, cross_decoder)
        # obs_scores_new_nofull, _, _ = cross_domain_permutation_scores_flexible(X1, y1, X2, y2,
        #                                                                        msn, cross_decoder)
        obs_scores, perm_scores, p_value = cross_domain_permutation_scores_flexible(
            X1, y1, X2, y2, msn, cross_decoder,
            t1_cut=0, t2_cut=100
        )
        
        all_obs_scores.append(obs_scores)           # shape (n_folds,)
        all_perm_scores.append(perm_scores)        # shape (n_folds, n_permutations)
        all_p_values.append(p_value)               # scalar

    # Convert lists to arrays for saving
    all_obs_scores = np.stack(all_obs_scores)      # shape (n_iterations, n_folds)
    all_perm_scores = np.stack(all_perm_scores)    # shape (n_iterations, n_folds, n_permutations)
    all_p_values = np.array(all_p_values)          # shape (n_iterations,)

    # print(f"Using old function: {np.mean(obs_scores_og)}")
    # print(f"Using new function without full: {np.mean(obs_scores_new_nofull)}")
    print(f"Using new function with full: {np.mean()}")

    print(f"Waiting")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str,
                        default="/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS")
    parser.add_argument("--decode_type", type=str, default='spatiotemporal')
    parser.add_argument("--train_roi", type=str, default="stim_sound_AIT")
    parser.add_argument("--test_roi", type=str, default="stim_image_AIT")
    parser.add_argument("--n_components", type=int, default=10)
    parser.add_argument("--n_permutations", type=int, default=1)
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--n_folds", type=int, default=10)
    parser.add_argument("--n_iterations", type=int, default=2)
    parser.add_argument("--option", type=str, default='(stim)sound2image', 
                        choices=['(stim)sound2sound', '(stim)sound2image', '(stim)sound2text',
                                 '(stim)image2sound', '(stim)image2image', '(stim)image2text',
                                 '(stim)text2sound', '(stim)text2image', '(stim)text2text']) #,
                                #  'resp_sound2sound', 'resp_sound2image', 'resp_sound2text',
                                #  'resp_image2sound', 'resp_image2image', 'resp_image2text',
                                #  'resp_text2sound', 'resp_text2image', 'resp_text2text'])
    parser.add_argument("--use_musc", action='store_true', default=False)
    args = parser.parse_args()

    if args.decode_type == 'spatiotemporal':
        main(**vars(args))
    elif args.decode_type == 'sliding_window':
        run_sliding_window(**vars(args))
    elif args.decode_type == 'predict_st':
        run_predict_spatiotemporal(**vars(args))
    elif args.decode_type == 'debug':
        test(**vars(args))
