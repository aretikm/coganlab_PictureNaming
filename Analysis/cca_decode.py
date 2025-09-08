#!/usr/bin/env python3
"""Clean and efficient cross-modality decoding implementation."""

import argparse
from pathlib import Path
import h5py
import numpy as np
from mne_bids import BIDSPath
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import get_scorer
from sklearn.base import clone
from mne.decoding import Vectorizer
from einops import rearrange
from joblib import Parallel, delayed
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from cross_decoder import (CrossDecoder, cross_domain_permutation_scores, 
                           load_roi_data, _balance_datasets)
from ieeg.calc.oversample import MinimumNaNSplit
import logging
import sys
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def main(
    bids_root,
    train_roi,
    test_rois,
    band,
    datatype,
    variance,
    n_components,
    n_permutations,
    n_jobs,
    n_folds,
    option='encode2encode',
):
    
    # load X1 and X2
    match option:
        case 'encode2encode':
            # train on encode, test on encode, both with 0->0.5s, both perception
            train_phase, test_phase = 'perception', 'perception'
            train_tmin, train_tmax = 0, 0.5
            test_tmin, test_tmax = 0, 0.5
        case 'planning2planning':
            # train on planning, test on planning, both with -0.6->-0.1s, both production
            train_phase, test_phase = 'production', 'production'
            train_tmin, train_tmax = -0.6, -0.1
            test_tmin, test_tmax = -0.6, -0.1
        case 'execution2execution':
            # train on execution, test on execution, both with -0.25->-0.25s, both production
            train_phase, test_phase = 'production', 'production'
            train_tmin, train_tmax = -0.25, 0.25
            test_tmin, test_tmax = -0.25, 0.25
        case 'feedback2feedback':
            # train on feedback, test on feedback, both with 0->0.5s, both production
            train_phase, test_phase = 'production', 'production'
            train_tmin, train_tmax = 0, 0.5
            test_tmin, test_tmax = 0, 0.5
        case 'encode2planning':
            # train on encode, test on planning perception(0,0.5)->production(-0.6,-0.1)
            train_phase, test_phase = 'perception', 'production'
            train_tmin, train_tmax = 0, 0.5
            test_tmin, test_tmax = -0.6, -0.1
        case 'encode2execution':
            # train on encode, test on execution perception(0,0.5)->production(-0.25,-0.25)
            train_phase, test_phase = 'perception', 'production'
            train_tmin, train_tmax = 0, 0.5
            test_tmin, test_tmax = -0.25, 0.25
        case 'encode2feedback':
            # train on encode, test on feedback perception(0,0.5)->production(0,0.5)
            train_phase, test_phase = 'perception', 'production'
            train_tmin, train_tmax = 0, 0.5
            test_tmin, test_tmax = 0, 0.5
        case 'planning2execution':
            # train on planning, test on execution production(-0.6,-0.1)->production(-0.25,-0.25)
            train_phase, test_phase = 'production', 'production'
            train_tmin, train_tmax = -0.6, -0.1
            test_tmin, test_tmax = -0.25, 0.25
        case 'planning2feedback':
            # train on planning, test on feedback production(-0.6,-0.1)->production(0,0.5)
            train_phase, test_phase = 'production', 'production'
            train_tmin, train_tmax = -0.6, -0.1
            test_tmin, test_tmax = 0, 0.5
        case 'execution2feedback':
            # train on execution, test on feedback production(-0.25,-0.25)->production(0,0.5)
            train_phase, test_phase = 'production', 'production'
            train_tmin, train_tmax = -0.25, 0.25
            test_tmin, test_tmax = 0, 0.5
    
    X1_, y1_ = load_roi_data(bids_root, train_roi, train_phase, band, datatype, tmin=train_tmin, tmax=train_tmax)
    scores, baselines, p_values = [], [], []
    valid_test_rois = []
    
    pbar = tqdm(test_rois, desc='ROI processing')
    
    for test_roi in pbar:
        
        pbar.set_description(f"Processing {test_roi}")
        
        X2_, y2_ = load_roi_data(bids_root, test_roi, test_phase, band, datatype, tmin=test_tmin, tmax=test_tmax)
    
        # balance datasets
        X1, X2, y1, y2 = _balance_datasets(X1_.copy(), y1_.copy(), X2_.copy(), y2_.copy())
        
        estimator = make_pipeline(
            Vectorizer(),
            StandardScaler(),
            PCA(n_components=variance, random_state=42),
            SVC(kernel='linear', random_state=42)
        )
        
        cross_decoder = CrossDecoder(
            estimator=estimator,
            n_components=n_components,
            random_state=42,
        )
        
        msn = MinimumNaNSplit(n_splits=n_folds, n_repeats=1)
        
        try:
            obs_scores, perm_scores, p_value = cross_domain_permutation_scores(
                X1 = X1,
                X2 = X2,
                y1 = y1,
                y2 = y2,
                cv = msn,
                cross_decoder = cross_decoder,
                n_jobs=n_jobs,
                n_permutations=n_permutations,
            )
            scores.append(obs_scores)
            baselines.append(perm_scores)
            p_values.append(p_value)
            valid_test_rois.append(test_roi)
        except:
            logger.warning(f'Failed to process test roi: {test_roi}')
        
    scores = np.stack(scores)
    baselines = np.stack(baselines)
    p_values = np.stack(p_values)
    
    # save results as h5 file
    save_path = BIDSPath(
        root='./results/PhonemeSequence',
        datatype=f'(cross)(connect)({option}){datatype}',
        description=option,
        suffix=band,
        extension='.h5',
        check=False
    )
    save_path = save_path.copy().update(subject=train_roi)
    save_path.mkdir(exist_ok=True)

    with h5py.File(save_path, 'w') as f:
        f.create_dataset('scores', data=scores)
        f.create_dataset('baseline', data=baselines)
        f.create_dataset('p_values', data=p_values)
        f.create_dataset('train_roi', data=train_roi)
        f.create_dataset('test_rois', data=valid_test_rois)
        
        f.attrs['train_on'] = train_phase
        f.attrs['test_on'] = test_phase
        f.attrs['band'] = band
        f.attrs['datatype'] = datatype
        f.attrs['variance'] = variance
        f.attrs['n_components'] = n_components
        f.attrs['n_permutations'] = n_permutations
        f.attrs['n_folds'] = n_folds
    
    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids_root", type=str,
                        default="/cwork/ns458/BIDS-1.4_Phoneme_sequencing/BIDS/derivatives/decoding(ROI)")
    parser.add_argument("--decode_type", type=str, default='spatiotemporal')
    parser.add_argument("--train_roi", type=str, default="SM_common_AIT")
    parser.add_argument("--test_rois", nargs=str, default="SM_common_AIT")
    parser.add_argument("--n_components", type=int, default=10)
    parser.add_argument("--n_permutations", type=int, default=300)
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--n_folds", type=int, default=10)
    # parser.add_argument("--option", type=str, default='encode2execution', 
    #                     choices=['stim_sound2sound', 'stim_sound2image', 'stim_sound2text',
    #                              'stim_image2sound', 'stim_image2image', 'stim_image2text',
    #                              'stim_text2sound', 'stim_text2image', 'stim_text2text',
    #                              'resp_sound2sound', 'resp_sound2image', 'resp_sound2text',
    #                              'resp_image2sound', 'resp_image2image', 'resp_image2text',
    #                              'resp_text2sound', 'resp_text2image', 'resp_text2text'])
    args = parser.parse_args()
    main(**vars(args))
    
    