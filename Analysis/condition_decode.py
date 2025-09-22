
import argparse
from cross_decoder import (CrossDecoder, cross_domain_permutation_scores, 
                           load_condition_data, _balance_datasets, cross_domain_cv_predict,cross_domain_cv_score_sliding,
                           cross_domain_permutation_scores_sliding)
import h5py
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from mne.decoding import Vectorizer
from sklearn.svm import SVC
from sklearn.decomposition import PCA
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
            tmin = 0
            tmax = 1
        case 'sliding_window':
            tmin = -0.5
            tmax = 2
    return tmin, tmax


def get_epochs(option):
    if option == 'stim':
        return 'stim', 'stim'
    
def get_epochs(option):
    match option:
        case 'stim':
            train_epoch, test_epoch = 'stim', 'stim'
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

    return train_epoch, test_epoch


def main(
        root,
        decode_type,
        train_roi,
        test_roi,
        n_components,
        n_permutations,
        n_jobs,
        n_folds,
        option
):
    tmin, tmax = get_times(decode_type)
    train_epoch, test_epoch = get_epochs(option)

    X1_, y1_ = load_condition_data(root, train_roi, train_epoch, tmin, tmax)
    X2_, y2_ = load_condition_data(root, test_roi, test_epoch, tmin, tmax)
    X1, X2, y1, y2 = _balance_datasets(X1_.copy(), y1_.copy(), X2_.copy(), y2_.copy())
    logging.info(f"Data Shapes:\n\tX1:{X1.shape}\n\ty1:{len(y1)}\n\tX2:{X2.shape}\n\ty2:{len(y2)}")
    logging.info(f"{len(np.where(y1=='JL')[0])} JL trial, {len(np.where(y1=='LS')[0])} LS trials")
    estimator = make_pipeline(
        Vectorizer(),
        StandardScaler(),
        # PCA(n_components=variance, random_state=42),
        SVC(kernel='linear', random_state=42)
    )
    cross_decoder = CrossDecoder(
        estimator=estimator,
        n_components=n_components,
        random_state=42
        )
    
    msn = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    y_pred = cross_domain_cv_predict(
        X1,
        y1,
        X2,
        y2,
        msn,
        cross_decoder,
        n_jobs=n_jobs
    )

    # y2 and y_pred used in accuracy_score(y2, y_pred) to get score
    decode_root = os.path.join(root, 'derivatives', 'decoding')
    datatype=f'(condition)-(CCA-SVM)-{decode_type}-{option}'
    network_root = os.path.join(decode_root, f"net-{train_roi}")
    os.makedirs(network_root, exist_ok=True)
    save_path = os.path.join(network_root, datatype + '.h5')
    logging.info(f"Saving to: {save_path}")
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

def run_sliding_window(
        root,
        decode_type,
        train_roi,
        test_roi,
        n_components,
        n_permutations,
        n_jobs,
        n_folds,
        option
):
    tmin, tmax = get_times(decode_type)
    train_epoch, test_epoch = get_epochs(option)

    X1_, y1_ = load_condition_data(root, train_roi, train_epoch, tmin, tmax)
    X2_, y2_ = load_condition_data(root, test_roi, test_epoch, tmin, tmax)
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
    all_scores, baselines, p_values = [], [], []
    
    msn = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    obs_scores, perm_scores, p_value = cross_domain_permutation_scores_sliding(
                X1,
                y1,
                X2,
                y2,
                msn,
                cross_decoder,
                n_permutations=n_permutations,
                n_jobs=n_jobs
            )
    all_scores.append(obs_scores)
    baselines.append(perm_scores)
    p_values.append(p_value)

    all_scores = np.stack(all_scores)
    baselines = np.stack(baselines)
    p_values = np.stack(p_values)

    # y2 and y_pred used in accuracy_score(y2, y_pred) to get score
    decode_root = os.path.join(root, 'derivatives', 'decoding')
    datatype=f'(condition)-(CCA-SVM)-{decode_type}-{option}'
    network_root = os.path.join(decode_root, f"net-{train_roi}")
    os.makedirs(network_root, exist_ok=True)
    save_path = os.path.join(network_root, datatype + '.h5')
    logging.info(f"Saving to: {save_path}")
    with h5py.File(save_path, 'w') as f:
        f.create_dataset("scores", data=all_scores)
        f.create_dataset("baseline", data=baselines)
        f.create_dataset("p_values", data=p_values)
        f.create_dataset("train_roi", data=train_roi)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str,
                        default="/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS")
    parser.add_argument("--decode_type", type=str, default='spatiotemporal')
    parser.add_argument("--train_roi", type=str, default="SM_common_AIT")
    parser.add_argument("--test_roi", type=str, default="SM_common_AIT")
    parser.add_argument("--n_components", type=int, default=10)
    parser.add_argument("--n_permutations", type=int, default=300)
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--n_folds", type=int, default=10)
    parser.add_argument("--option", type=str, default='stim', 
                        choices=['(stim)sound2sound', '(stim)sound2image', '(stim)sound2text',
                                 '(stim)image2sound', '(stim)image2image', '(stim)image2text',
                                 '(stim)text2sound', '(stim)text2image', '(stim)text2text',
                                 'stim'])
    args = parser.parse_args()
    if args.decode_type == 'spatiotemporal':
        main(**vars(args))
    elif args.decode_type == 'sliding_window':
        run_sliding_window(**vars(args))
