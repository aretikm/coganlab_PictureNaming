
import argparse
import logging
import os
import sys
from joblib import Parallel, delayed
import numpy as np
import h5py



from Decoder import CrossModalityDecoder, WithinModalityDecoder, CrossModalityNoAlignment
from decode_utils import load_roi_data, get_epochs, get_times, load_condition_data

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
    from sklearn.preprocessing import StandardScaler

    pipeline = make_pipeline(
        StandardScaler(),
        SVC(kernel='linear'))

    return pipeline


def run_cross(args):
    decode_type='SW' if args.window is not None else 'ST'
    logging.info(f'Decoding: {decode_type}, cross-modality')
    train_epoch, test_epoch, suf = get_epochs(args.option, 'LS')
    tmin, tmax, note = get_times(decode_type, args.case)

    if args.use_suff:
        note += f'-{args.use_suff}'

    X1, y1 = load_roi_data(args.root, args.train_roi, train_epoch, tmin=tmin, tmax=tmax, use_dir=args.use_dir, use_suff=args.use_suff)
    X2, y2 = load_roi_data(args.root, args.test_roi, test_epoch, tmin=tmin, tmax=tmax, use_dir=args.use_dir, use_suff=args.use_suff)

    
    decoder = CrossModalityDecoder(
        estimator = build_estimator(),
        n_repeats = args.n_iterations,
        window = args.window,
        step = args.step,
        n_component = args.n_components,
        n_splits = args.n_folds,
        n_jobs = args.n_jobs
    )
    decoder.metadata['tmin'], decoder.metadata['tmax'] = tmin, tmax

    logging.info('Starting Decoding...')
    acc, mask, p = decoder.run_sig(X1, y1, X2, y2)
    logging.info(f"Mean decoding accuracy: {acc}\nSignificant? {mask}, p={p}")

    fname = f'(PCA_CCA)(SVM)({decode_type})-{args.option}-(roi){args.train_roi}-{args.test_roi}-{note}.h5'
    logging.info(f"Saving to {fname}")
    save_path = os.path.join(args.root, 'derivatives', 'decoding', 'Cross_align', decode_type, fname)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    decoder.save_hdf5(save_path)


def run_cross_noalign(args):
    from sklearn.pipeline import make_pipeline
    from sklearn.decomposition import PCA
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    decode_type='SW' if args.window is not None else 'ST'
    logging.info(f'Decoding: {decode_type}, cross-modality, no alignment')
    train_epoch, test_epoch, suf = get_epochs(args.option, 'LS')
    tmin, tmax, note = get_times(decode_type, args.case)

    if args.use_suff:
        note += f'-{args.use_suff}'

    X1, y1 = load_roi_data(args.root, args.train_roi, train_epoch, tmin=tmin, tmax=tmax, use_dir=args.use_dir, use_suff=args.use_suff)
    X2, y2 = load_roi_data(args.root, args.test_roi, test_epoch, tmin=tmin, tmax=tmax, use_dir=args.use_dir, use_suff=args.use_suff)

    pipeline = make_pipeline(
        StandardScaler(),
        # PCA(n_components=0.8),
        SVC(kernel='linear')
        )

    decoder = CrossModalityNoAlignment(
        estimator = pipeline, #build_estimator(),
        n_repeats = args.n_iterations,
        window = args.window,
        step = args.step,
        n_splits = args.n_folds,
        n_jobs = args.n_jobs
    )
    decoder.metadata['tmin'], decoder.metadata['tmax'] = tmin, tmax

    if args.train_roi == args.test_roi and train_epoch == test_epoch:
        logging.info('train_roi and test_roi are the same! This will be equivalent to within-modality decoding.')
        logging.info('Setting X2 to equal X1 to get around data split errors from randomization within modality')
        X2 = X1.copy()
        y2 = y1.copy()

    logging.info('Starting Decoding...')
    acc, mask, p = decoder.run_sig(X1, y1, X2, y2)
    logging.info(f"Mean decoding accuracy: {acc}\nSignificant? {mask}, p={p}")

    fname = f'(SVM)({decode_type})-{args.option}-(roi){args.train_roi}-{args.test_roi}-{note}.h5'
    logging.info(f"Saving to {fname}")
    save_path = os.path.join(args.root, 'derivatives', 'decoding', 'Cross_noalign', decode_type, fname)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    decoder.save_hdf5(save_path)


def run_within(args):
    
    decode_type='SW' if args.window is not None else 'ST'
    logging.info(f'Decoding: {decode_type}, within modality')
    epoch = args.option
    tmin, tmax, note = get_times(decode_type, args.case)

    if args.use_suff:
        note += f'-{args.use_suff}'

    X, y = load_roi_data(args.root, args.train_roi, epoch, tmin=tmin, tmax=tmax, use_dir=args.use_dir, use_suff=args.use_suff)

    decoder = WithinModalityDecoder(
        estimator= build_estimator(),
        window = args.window,
        step = args.step,
        n_repeats = args.n_iterations,
        n_splits = args.n_folds,
        n_jobs = args.n_jobs
    )
    decoder.metadata['tmin'], decoder.metadata['tmax'] = tmin, tmax

    logging.info('Starting Decoding...')
    acc, mask, p = decoder.run_sig(X, y)
    logging.info(f"Mean decoding accuracy: {acc}\nSignificant? {mask}, p={p}")

    fname = f'(SVM)({decode_type})-{epoch}-(roi){args.train_roi}-{note}.h5'
    logging.info(f"Saving to {fname}")
    save_path = os.path.join(args.root, 'derivatives', 'decoding', 'within', decode_type, fname)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    decoder.save_hdf5(save_path)


def grid_search(args):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.svm import SVC
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import RandomForestClassifier
    decode_type = 'ST'
    logging.info('Running grid search, focing to ST. Not implemented for SW')

    train_epoch, test_epoch, suf = get_epochs(args.option, 'LS')
    tmin, tmax, note = get_times(decode_type, args.case)

    X1, y1 = load_roi_data(args.root, args.train_roi, train_epoch, tmin=tmin, tmax=tmax, use_dir=args.use_dir)
    X2, y2 = load_roi_data(args.root, args.test_roi, test_epoch, tmin=tmin, tmax=tmax, use_dir=args.use_dir)

    estimators = (
        ("SVM", make_pipeline(StandardScaler(), SVC(kernel='linear')), {'svc__C': [0.01, 0.1, 1, 10, 100]}),
        ("PCA_SVM", make_pipeline(PCA(), SVC(kernel='linear')), {'pca__n_components': [0.5, 0.6, 0.7, 0.8, 0.9], 'svc__C': [0.01, 0.1, 1, 10, 100]}),
        ("PCA_LDA", make_pipeline(PCA(), LinearDiscriminantAnalysis()), {'pca__n_components': [0.5, 0.6, 0.7, 0.8, 0.9]}),
        # ("LDA", make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()), None),
        ("RandomForest", make_pipeline(RandomForestClassifier()),{'randomforestclassifier__n_estimators': [10, 50, 100], 'randomforestclassifier__max_depth': [None, 10, 20, 30]}),
        ("PCA_RandomForest", make_pipeline(PCA(), RandomForestClassifier()), {'pca__n_components': [0.5, 0.6, 0.7, 0.8, 0.9],
             'randomforestclassifier__n_estimators': [10, 50, 100],
             'randomforestclassifier__max_depth': [None, 10, 20, 30]})
    )
    for name, pipeline, param_grid in estimators:
        logging.info(f"Running {name} with {param_grid}")
        decoder = CrossModalityDecoder(
            estimator=pipeline,
            n_repeats=50,
            param_grid=param_grid
        )
        decoder.metadata['tmin'], decoder.metadata['tmax'] = tmin, tmax

        acc = decoder.run_iterations(X1, y1, X2, y2)
        logging.info(f"{name} Mean decoding accuracy: {acc}")
        fname = f'({name})({decode_type})-{args.option}-(roi){args.train_roi}-{args.test_roi}-{note}.h5'
        logging.info(f"Saving to {fname}")
        save_path = os.path.join(args.root, 'derivatives', 'decoding', 'GridSearch', decode_type, fname)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        decoder.save_hdf5(save_path)


def run_condition_noalign(args):
    from sklearn.pipeline import make_pipeline
    from sklearn.decomposition import PCA
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler

    decode_type='SW' if args.window is not None else 'ST'
    logging.info(f'Decoding: {decode_type}, condition decoding NO ALIGN')
    train_epoch, test_epoch, suf = get_epochs(args.option, use_suff=None)
    tmin, tmax, note = get_times(decode_type, args.case)

    if args.use_suff:
        note += f'-{args.use_suff}'

    X1, y1 = load_condition_data(args.root, args.train_roi, train_epoch, tmin=tmin, tmax=tmax, use_dir=args.use_dir, use_suff=args.use_suff)
    X2, y2 = load_condition_data(args.root, args.test_roi, test_epoch, tmin=tmin, tmax=tmax, use_dir=args.use_dir, use_suff=args.use_suff)
    pipeline = make_pipeline(
        # StandardScaler(),
        # PCA(n_components=0.8),
        SVC(kernel='linear')
        )

    decoder = CrossModalityNoAlignment(
        estimator = pipeline, #build_estimator(),
        n_repeats = args.n_iterations,
        window = args.window,
        step = args.step,
        n_splits = args.n_folds,
        n_jobs = args.n_jobs
    )
    decoder.metadata['tmin'], decoder.metadata['tmax'] = tmin, tmax

    if args.train_roi == args.test_roi and train_epoch == test_epoch:
        logging.info('train_roi and test_roi are the same! This will be equivalent to within-modality decoding.')
        logging.info('Setting X2 to equal X1 to get around data split errors from randomization within modality')
        X2 = X1.copy()
        y2 = y1.copy()

    logging.info('Starting Decoding...')
    acc, mask, p = decoder.run_sig(X1, y1, X2, y2)
    logging.info(f"Mean decoding accuracy: {acc}\nSignificant? {mask}, p={p}")

    fname = f'(SVM)({decode_type})-{args.option}-(roi){args.train_roi}-{args.test_roi}-{note}.h5'
    logging.info(f"Saving to {fname}")
    save_path = os.path.join(args.root, 'derivatives', 'decoding', 'Condition', 'Cross_noalign', decode_type, fname)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    decoder.save_hdf5(save_path)


def run_condition_align(args):
    from sklearn.pipeline import make_pipeline
    from sklearn.decomposition import PCA
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler

    decode_type='SW' if args.window is not None else 'ST'
    logging.info(f'Decoding: {decode_type}, condition decoding ALIGNED')
    train_epoch, test_epoch, suf = get_epochs(args.option, use_suff=None)
    tmin, tmax, note = get_times(decode_type, args.case)

    if args.use_suff:
        note += f'-{args.use_suff}'

    X1, y1 = load_condition_data(args.root, args.train_roi, train_epoch, tmin=tmin, tmax=tmax, use_dir=args.use_dir, use_suff=args.use_suff)
    X2, y2 = load_condition_data(args.root, args.test_roi, test_epoch, tmin=tmin, tmax=tmax, use_dir=args.use_dir, use_suff=args.use_suff)
    decoder = CrossModalityDecoder(
        estimator = build_estimator(),
        n_repeats = args.n_iterations,
        window = args.window,
        step = args.step,
        n_component = args.n_components,
        n_splits = args.n_folds,
        n_jobs = args.n_jobs
    )
    decoder.metadata['tmin'], decoder.metadata['tmax'] = tmin, tmax


    if args.train_roi == args.test_roi and train_epoch == test_epoch:
        logging.info('train_roi and test_roi are the same! This will be equivalent to within-modality decoding.')
        logging.info('Setting X2 to equal X1 to get around data split errors from randomization within modality')
        X2 = X1.copy()
        y2 = y1.copy()

    logging.info('Starting Decoding...')
    acc, mask, p = decoder.run_sig(X1, y1, X2, y2)
    logging.info(f"Mean decoding accuracy: {acc}\nSignificant? {mask}, p={p}")

    fname = f'(PCA_CCA)(SVM)({decode_type})-{args.option}-(roi){args.train_roi}-{args.test_roi}-{note}.h5'

    logging.info(f"Saving to {fname}")
    save_path = os.path.join(args.root, 'derivatives', 'decoding', 'Condition', 'Cross_align', decode_type, fname)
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
    parser.add_argument("--train_roi", type=str, default="motor_common_AIT")
    parser.add_argument("--test_roi", type=str, default="motor_common_AIT")
    parser.add_argument("--n_components", type=int, default=None)
    parser.add_argument("--n_iterations", type=int, default=100)
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--n_folds", type=int, default=10)
    parser.add_argument("--option", type=str, default="(resp)sound2image")
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--align", type=int, default=1)
    parser.add_argument("--case", type=str, default='whole')
    parser.add_argument("--use_dir", type=str, default='group')
    parser.add_argument("--use_suff", type=str, default='nowm')
    args = parser.parse_args()

    if args.case == 'grid':
        grid_search(args)

    elif args.case == 'condition':
        if args.align:
            run_condition_align(args)
        else:
            run_condition_noalign(args)

    elif args.case == 'cross':
        logging.info('Cross-Modality Decoding Selected')
        if args.align:
            run_cross(args)
        else:
            run_cross_noalign(args)

    elif args.case == 'within' or args.case == 'pre_resp' or args.case == 'late':
        logging.info('Within-Modality Decoding Selected')
        args.test_roi = None
        run_within(args)