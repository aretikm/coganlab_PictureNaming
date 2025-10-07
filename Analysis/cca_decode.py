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
            tmin = 0.5
            tmax = 1
            note='late'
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


def main(
    root,
    decode_type,
    train_roi,
    test_rois,
    n_components,
    n_permutations,
    n_jobs,
    n_folds,
    option,
    use_musc
): 
    logging.info('CCA on full window (0-1s), training and testing on subsets of window')
    
    # load X1 and X2
    train_epoch, test_epoch, suf = get_epochs(option)

    # currently using same timing for training and testing.
    # Can add tmin, tmax to get_epochs if I want to do different
    # times for training and testing
    tmin, tmax, note = get_times(decode_type)

    
    X1_, y1_ = load_roi_data(root, train_roi, train_epoch, tmin=tmin, tmax=tmax, use_musc=use_musc)
    X1_full_, _ = load_roi_data(root, train_roi, train_epoch, tmin=0, tmax=1, use_musc=use_musc)
    scores, baselines, p_values = [], [], []
    valid_test_rois = []
    
    pbar = tqdm(test_rois, desc='ROI processing')
    
    for test_roi in pbar:
        
        pbar.set_description(f"Processing {test_roi}")
        
        X2_, y2_ = load_roi_data(root, test_roi, test_epoch, tmin=tmin, tmax=tmax, use_musc=use_musc)
        X2_full_, _ = load_roi_data(root, test_roi, test_epoch, tmin=0, tmax=1, use_musc=use_musc)
    
        # balance datasets
        X1, X2, y1, y2 = _balance_datasets(X1_.copy(), y1_.copy(), X2_.copy(), y2_.copy())
        X1_full, X2_full, y1, y2 = _balance_datasets(X1_full_.copy(), y1_.copy(), X2_full_.copy(), y2_.copy())
        
        estimator = make_pipeline(
            Vectorizer(),
            StandardScaler(),
            # PCA(n_components=variance, random_state=42),
            SVC(kernel='linear', random_state=42)
        )
        
        cross_decoder = CrossDecoder(
            estimator=estimator,
            n_components=n_components,
            random_state=42,
        )
        
        # msn = MinimumNaNSplit(n_splits=n_folds, n_repeats=1)
        msn = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        try:
            obs_scores, perm_scores, p_value = cross_domain_permutation_scores_flexible(
                X1 = X1,
                X2 = X2,
                y1 = y1,
                y2 = y2,
                cv = msn,
                cross_decoder = cross_decoder,
                n_jobs=n_jobs,
                n_permutations=n_permutations,
                X1_full=X1_full, X2_full=X2_full        # DOING CCA ON FULL WINDOW
            )
            # print(obs_scores.shape, perm_scores.shape, p_value.shape)
            scores.append(obs_scores)
            baselines.append(perm_scores)
            p_values.append(p_value)
            valid_test_rois.append(test_roi)
        except Exception as e:
            logger.warning(f'Failed to process test roi: {test_roi}, {e}')
        
    scores = np.stack(scores)
    baselines = np.stack(baselines)
    p_values = np.stack(p_values)
    
    # save results as h5 file
    # don't think I can save as a BIDSPath
    decode_root = os.path.join(root, 'derivatives', 'decoding')
    datatype=f'(CCA-SVM)-{decode_type}-{option}-{suf}-{note}'

    network_root = os.path.join(decode_root, f"net-{train_roi}")
    os.makedirs(network_root, exist_ok=True)

    save_path = os.path.join(network_root, datatype + '.h5')

    with h5py.File(save_path, 'w') as f:
        f.create_dataset('scores', data=scores)
        f.create_dataset('baseline', data=baselines)
        f.create_dataset('p_values', data=p_values)
        f.create_dataset('train_roi', data=train_roi)
        f.create_dataset('test_rois', data=valid_test_rois)
        
        f.attrs['train_on'] = train_epoch
        f.attrs['test_on'] = test_epoch
        f.attrs['decode_type'] = decode_type
        # f.attrs['variance'] = variance
        f.attrs['n_components'] = n_components
        f.attrs['n_permutations'] = n_permutations
        f.attrs['n_folds'] = n_folds
        f.attrs['tmin'] = tmin
        f.attrs['tmax'] = tmax
    
    return


def run_predict_spatiotemporal(root,
    decode_type,
    train_roi,
    test_rois,
    n_components,
    n_permutations,
    n_jobs,
    n_folds,
    option,
    use_musc
):
    
    # load X1 and X2
    train_epoch, test_epoch, suf = get_epochs(option)

    # currently using same timing for training and testing.
    # Can add tmin, tmax to get_epochs if I want to do different
    # times for training and testing
    tmin, tmax, note = get_times(decode_type)

    
    X1_, y1_ = load_roi_data(root, train_roi, train_epoch, tmin=tmin, tmax=tmax, use_musc=use_musc)
    scores, baselines, p_values = [], [], []
    valid_test_rois = []
    
    pbar = tqdm(test_rois, desc='ROI processing')
    
    for test_roi in pbar:
        
        pbar.set_description(f"Processing {test_roi}")
        
        X2_, y2_ = load_roi_data(root, test_roi, test_epoch, tmin=tmin, tmax=tmax, use_musc=use_musc)
    
        # balance datasets
        X1, X2, y1, y2 = _balance_datasets(X1_.copy(), y1_.copy(), X2_.copy(), y2_.copy())
        
        estimator = make_pipeline(
            Vectorizer(),
            StandardScaler(),
            # PCA(n_components=variance, random_state=42),
            SVC(kernel='linear', random_state=42)
        )
        
        cross_decoder = CrossDecoder(
            estimator=estimator,
            n_components=n_components,
            random_state=42,
        )
        
        # msn = MinimumNaNSplit(n_splits=n_folds, n_repeats=1)
        msn = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        try:
            y_pred = cross_domain_cv_predict(
                X1 = X1,
                X2 = X2,
                y1 = y1,
                y2 = y2,
                cv = msn,
                cross_decoder = cross_decoder,
                n_jobs=n_jobs
            )
            
        except Exception as e:
            logger.warning(f'Failed to process test roi: {test_roi}, {e}')
    
    # save results as h5 file
    # don't think I can save as a BIDSPath
    decode_root = os.path.join(root, 'derivatives', 'decoding')
    datatype=f'(CCA-SVM)-{decode_type}-{option}-{suf}-{note}'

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
        # f.attrs['variance'] = variance
        f.attrs['n_components'] = n_components
        f.attrs['n_permutations'] = n_permutations
        f.attrs['n_folds'] = n_folds
        f.attrs['tmin'] = tmin
        f.attrs['tmax'] = tmax
    
    return


def run_sliding_window(root,
    decode_type,
    train_roi,
    test_rois,
    n_components,
    n_permutations,
    n_jobs,
    n_folds,
    option,
    use_musc
    ):

    train_epoch, test_epoch, suf = get_epochs(option)
    tmin, tmax, note = get_times(decode_type)

    # load train data
    X1_, y1_ = load_roi_data(root, train_roi, train_epoch, tmin=tmin, tmax=tmax, use_musc=use_musc)

    all_scores, baselines, p_values = [], [], []
    valid_test_rois = []

    pbar = tqdm(test_rois, desc='ROI processing')
    for test_roi in pbar:
        pbar.set_description(f"Processing {test_roi}")

        # load test data
        X2_, y2_ = load_roi_data(root, test_roi, test_epoch, tmin=tmin, tmax=tmax, use_musc=use_musc)

        # balance datasets
        X1, X2, y1, y2 = _balance_datasets(X1_.copy(), y1_.copy(), X2_.copy(), y2_.copy())
        
        estimator = make_pipeline(
            Vectorizer(),
            StandardScaler(),
            # PCA(n_components=variance, random_state=42),
            SVC(kernel='linear', random_state=42)
        )

        cross_decoder = CrossDecoder(
            estimator=estimator,
            n_components=n_components,
            random_state=42,
            decode_type='sliding_window'
        )

        #msn = MinimumNaNSplit(n_splits=n_folds, n_repeats=1)
        msn = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

        try:
            obs_scores, perm_scores, p_value = cross_domain_permutation_scores_sliding(
                X1 = X1,
                y1 = y1,
                X2 = X2,
                y2 = y2,
                cv = msn,
                cross_decoder = cross_decoder
            )

            all_scores.append(obs_scores)
            baselines.append(perm_scores)
            p_values.append(p_value)
            valid_test_rois.append(test_roi)
        except Exception as e:
            logger.warning(f"Failed to process test roi: {test_roi}, {e}")

    # stack across ROIs (shape: n_rois × n_windows × n_epochs)
    all_scores = np.stack(all_scores)
    baselines = np.stack(baselines)
    p_values = np.stack(p_values)
    

    # save results
    decode_root = os.path.join(root, "derivatives", "decoding")
    datatype = f"(CCA-SVM)-{decode_type}-{option}-{suf}-{note}"
    network_root = os.path.join(decode_root, f"net-{train_roi}")
    os.makedirs(network_root, exist_ok=True)

    save_path = os.path.join(network_root, datatype + ".h5")
    with h5py.File(save_path, "w") as f:
        f.create_dataset("scores", data=all_scores)
        f.create_dataset("baseline", data=baselines)
        f.create_dataset("p_values", data=p_values)
        f.create_dataset("train_roi", data=train_roi)
        f.create_dataset("test_rois", data=valid_test_rois)

        f.attrs["train_on"] = train_epoch
        f.attrs["test_on"] = test_epoch
        f.attrs["decode_type"] = decode_type
        f.attrs["n_components"] = n_components
        f.attrs["n_folds"] = n_folds
        f.attrs["n_permutations"] = n_permutations
        f.attrs["n_folds"] = n_folds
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
    option,
    use_musc
):
    from cross_decoder import cross_domain_permutation_scores, cross_domain_permutation_scores_flexible

    train_roi = 'heschl'
    test_roi = 'heschl'
    logging.info("Testing")
    train_epoch, test_epoch, suf = 'stim_image_JL', 'stim_sound_JL', 'JL'
    
    tmin, tmax = 0, 0.5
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
            SVC(kernel='linear', random_state=1)
        )
    
    cross_decoder = CrossDecoder(
            estimator=estimator,
            n_components=n_components,
            random_state=1,
        )
        
    # msn = MinimumNaNSplit(n_splits=n_folds, n_repeats=1)
    msn = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=1)
        

    obs_scores_og, _, _ = cross_domain_permutation_scores(X1, y1, X2, y2,
                                                          msn, cross_decoder)
    obs_scores_new_nofull, _, _ = cross_domain_permutation_scores_flexible(X1, y1, X2, y2,
                                                                           msn, cross_decoder)
    obs_scores_with_full, _, _ = cross_domain_permutation_scores_flexible(X1, y1, X2, y2, 
                                                                          msn, cross_decoder,
                                                                          X1_full=X1_full,
                                                                          X2_full=X2_full)
    print(f"Using old function: {np.mean(obs_scores_og)}")
    print(f"Using new function without full: {np.mean(obs_scores_new_nofull)}")
    print(f"Using new function with full: {np.mean(obs_scores_with_full)}")

    print(f"Waiting")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str,
                        default="/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS")
    parser.add_argument("--decode_type", type=str, default='spatiotemporal')
    parser.add_argument("--train_roi", type=str, default="heschl")
    parser.add_argument("--test_rois", nargs='+', default=["heschl"])
    parser.add_argument("--n_components", type=int, default=10)
    parser.add_argument("--n_permutations", type=int, default=300)
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--n_folds", type=int, default=10)
    parser.add_argument("--option", type=str, default='(stim)image2sound', 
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
