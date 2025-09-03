import logging
logger = logging.getLogger(__name__)
from ieeg.decoding.decode import classes_from_labels
import os
import pickle
import numpy as np

def save_results_cms(data, y, normalized, decode_opts):
    # Save cm as a pickle
    cats, _ = classes_from_labels(y)
    result = {
        "data_shape": data.shape,
        "categories": list(cats.keys()),
        "cm": normalized,
        "decode_opts": decode_opts
    }
    
    out_dir = decode_opts['out_dir']
    o_path = os.path.join(out_dir, 'cm')
    os.makedirs(o_path, exist_ok=True)
    cond = decode_opts['epoch']
    elecs = decode_opts['idx']
    var = decode_opts['variance']

    postfix = decode_opts['postfix']

    if var is None:
        fname = f"{cond}-{elecs}-{postfix}-cm.pkl"
    else:
        fname = f"{cond}-{elecs}-{int(var*100)}-cm.pkl"

    with open(os.path.join(o_path, fname), "wb") as f:
        pickle.dump(result, f)


def save_results_cms_old(out_dir, cond, elecs, X, cats, var, cm, win=None):
    # Save cm as a pickle
    result = {
        "condition": cond,
        "elecs": elecs,
        "data_shape": X.shape,
        "categories": list(cats.keys()),
        "variance_explained": var,
        "cm": cm
    }
    if 'sliding_window' in out_dir:
        result["window"] = win

    o_path = os.path.join(out_dir, 'cm')
    os.makedirs(o_path, exist_ok=True)

    with open(os.path.join(o_path, f"{cond}-{elecs}-old-cm.pkl"), "wb") as f:
        pickle.dump(result, f)


def PCA_LDA(X, y, cond, elecs, out_dir, var, window=None, shuffle=False):
    from ieeg.decoding.decode import Decoder
    cats, labels = classes_from_labels(y)
    decoder = Decoder(cats, explained_variance=var, n_splits=5, n_repeats=10, da_type='lda')
    cm = decoder.cv_cm(X.swapaxes(0,1), labels, normalize='true', obs_axs=0, window=window, shuffle=shuffle, average_repetitions=False)

    save_results_cms(out_dir, cond, elecs, X, cats, var, cm, window)
    return cm, cats


def TDCA_SVM(X, y, cond, elecs, out_dir, var, window=None, shuffle=False,
             n_splits=5, n_repeats=10, obs_axs=1):
    from ieeg.calc.oversample import MinimumNaNSplit
    from spatial_filter import TDCA_SVM
    from ieeg.decoding.decode import confusion_matrix
    cats, labels = classes_from_labels(y)

    n_cats = len(cats)
    out_shape = (n_repeats, n_splits, n_cats, n_cats)
    mats = np.zeros(out_shape, dtype=np.int16)

    fold = MinimumNaNSplit(n_splits=n_splits, n_repeats=n_repeats, random_state=None, min_non_nan=1, which='test')

    X = np.nan_to_num(X, nan=1e-10) # trials can't have nans
    X = X.swapaxes(0,obs_axs)

    model = TDCA_SVM(
            variance=var,
            srate=100,
            n_class=4,
        )

    for fold_index, (train_index, test_index) in enumerate(fold.split(X, y)):
        # print(fold_index)
        train_X, train_y = X[train_index].__array__(), y[train_index].__array__()
        test_X, test_y = X[test_index].__array__(), y[test_index].__array__()
    
        # shuffle_y = np.random
        # model.fit(train_X, shuffle_y)

        model.fit(train_X, train_y)
        predicted = model.predict(test_X)
        # print(predicted.shape)
        # print(predicted)
        # print(test_y)
        # acc = model.score(test_X, test_y)
        cm = confusion_matrix(test_y, predicted, labels=np.asarray(list(cats.keys())))
        
        rep = fold_index // n_splits
        fo = fold_index % n_splits

        mats[rep, fo, :, :] = cm

    # Collapse the folds (axis=-3 assumes shape is (repeats, folds, n_cats, n_cats))
    mats = np.sum(mats, axis=-3)  # Now shape is (repeats, n_cats, n_cats)

    divisor = np.sum(mats, axis=-1, keepdims=True)
    normalized = np.divide(mats, divisor, where=divisor != 0)

    save_results_cms(out_dir, cond, elecs, X, cats, var, normalized, window)
    return cm, cats


def PCA_SVM(X, y, cond, elecs, out_dir, var, window=None, shuffle=False,
            n_splits=5, n_repeats=10, obs_axs=1):
    from ieeg.decoding.models import PcaEstimateDecoder
    from ieeg.calc.oversample import MinimumNaNSplit
    from ieeg.decoding.decode import sample_fold, confusion_matrix
    cats, labels = classes_from_labels(y)
    label_cats = np.asarray(list(cats.values()))

    data = X.swapaxes(0,obs_axs) # observations in first axis

    n_cats = len(cats)
    out_shape = (n_repeats, n_splits, n_cats, n_cats)
    mats = np.zeros(out_shape, dtype=np.int16)

    fold = MinimumNaNSplit(n_splits=n_splits, n_repeats=n_repeats, random_state=None, min_non_nan=1, which='test')

    model = PcaEstimateDecoder(explained_variance=var)

    for fold_index, (train_idx, test_idx) in enumerate(fold.split(data, y)):
        x_stacked, y_train, y_test = sample_fold(train_idx, test_idx, data,
                                             labels, label_cats, 0, True,
                                             np)
        x_flat = x_stacked.reshape(x_stacked.shape[0], -1)
        x_train, x_test = (x_flat[:train_idx.shape[0]],
                           x_flat[train_idx.shape[0]:])

        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        cm = confusion_matrix(y_test, pred, labels=label_cats)
        rep = fold_index // n_splits
        fo = fold_index % n_splits

        mats[rep, fo, :, :] = cm
    
    mats = np.sum(mats, axis=-3)  # Now shape is (repeats, n_cats, n_cats)

    divisor = np.sum(mats, axis=-1, keepdims=True)
    normalized = np.divide(mats, divisor, where=divisor != 0)

    save_results_cms(out_dir, cond, elecs, X, cats, var, normalized, window)
    return cm, cats


def linearSVM(data, y, decode_opts, C=1.0):
    from sklearn.svm import SVC

    model = SVC(C=C, kernel='linear')
    normalized = run_cm(model, data, y, decode_opts, n_jobs=1)

    save_results_cms(data, y, normalized, decode_opts)
    return


def augment(x_train, y_train, step, reps, obs_axs=0):
    x_aug = [x_train]
    y_aug = [y_train]

    for _ in range(reps):
        shifted = np.roll(x_train, shift=step, axis=1)
        x_aug.append(shifted)
        y_aug.append(y_train)

    x_cat = np.concatenate(x_aug, axis=obs_axs)
    y_cat = np.concatenate(y_aug)

    return x_cat, y_cat


def run_cm(model, data, y, decode_opts, n_splits=15, n_repeats=10, obs_axs=1, fold=None,
                    fit_fn=None, predict_fn=None, n_jobs=-1):
    """
    Perform repeated cross-validated decoding and return a normalized confusion matrix.

    This function performs decoding using a specified model across multiple cross-validation
    folds and repetitions. It supports optional data augmentation, data flattening,
    parallel computation, and custom fit/predict functions. Each fold produces a confusion
    matrix which is aggregated and normalized at the end.

    Parameters
    ----------
    model : object
        A scikit-learn-style estimator with `.fit()` and `.predict()` methods.

    data : np.ndarray
        Input data of shape (n_observations, ...) along `obs_axs`. Will be reshaped if
        `decode_opts['flatten']` is True.

    y : np.ndarray or list
        Class labels corresponding to each observation in `data`.

    decode_opts : dict
        Dictionary containing decoding options. Must include:
            - decode_opts['flatten'] : bool
                Whether to flatten the input data before decoding.
            - decode_opts['config']['debug'] : bool
                If True, prints debugging info during each fold.
            - decode_opts['augment'] : bool
                If True, augments the input data

    n_splits : int, optional
        Number of cross-validation splits per repetition (default is 5).

    n_repeats : int, optional
        Number of repeated cross-validation runs (default is 10).

    obs_axs : int, optional
        Axis of the input array that corresponds to observations/trials (default is 1).

    fold : sklearn-style splitter or None, optional
        Custom fold splitter. If None, uses MinimumNaNSplit with default settings.

    fit_fn : callable, optional
        Custom function to fit the model, with signature (model, x_train, y_train).
        Defaults to model.fit().

    predict_fn : callable, optional
        Custom function to predict using the model, with signature (model, x_test).
        Defaults to model.predict().

    n_jobs : int, optional
        Number of jobs for parallel processing. -1 uses all available cores (default is -1).

    Returns
    -------
    normalized : np.ndarray
        Normalized confusion matrix of shape (n_classes, n_classes), averaged across folds.
        Each row is normalized by its total number of true samples.
    """
    from ieeg.calc.oversample import MinimumNaNSplit
    from ieeg.decoding.decode import sample_fold, confusion_matrix
    from copy import deepcopy
    from joblib import Parallel, delayed
    debug = decode_opts['config']['debug']
    cats, labels = classes_from_labels(y)
    label_cats = np.asarray(list(cats.values()))
    n_cats = len(cats)
    out_shape = (n_repeats, n_splits, n_cats, n_cats)
    mats = np.zeros(out_shape, dtype=np.int16)

    fold = fold or MinimumNaNSplit(
        n_splits=n_splits, n_repeats=n_repeats, random_state=None, min_non_nan=1, which='test'
    )

    data = data.swapaxes(0, obs_axs)
    fit_fn = fit_fn or (lambda model, x, y: model.fit(x, y))
    predict_fn = predict_fn or (lambda model, x: model.predict(x))

    def process_fold(fold_index, train_idx, test_idx):
        print(f"FOLD {fold_index}")
        local_model = deepcopy(model)

        x_stacked, y_train, y_test = sample_fold(
            train_idx, test_idx, data, labels, label_cats, 0, True, np
        )
        x_train = x_stacked[:len(train_idx)]
        x_test = x_stacked[len(train_idx):]

        # print('splitting data')
        # print(f'.....x_train: {x_train.shape}')

        if decode_opts['flatten']:
            # print('flattening data')
            x_train = x_train.reshape(x_train.shape[0], -1)
            x_test = x_test.reshape(x_test.shape[0], -1)
            # print(f'.....x_train: {x_train.shape}')

        if decode_opts['augment']:
            # print('augmenting data')
            x_train, y_train = augment(x_train, y_train, step=decode_opts['augment']['steps'], reps=decode_opts['augment']['reps'])
            # print(f'.....x_train: {x_train.shape}')

        print(f"FITTING...")
        fit_fn(local_model, x_train, y_train)
        preds = predict_fn(local_model, x_test)

        cm = confusion_matrix(y_test, preds, labels=label_cats)

        if debug:
            print(f"[DEBUG] Fold {fold_index}:")
            print(f"  x_train shape: {x_train.shape}")
            print(f"  x_test shape:  {x_test.shape}")
            print(f"  Confusion matrix:\n{cm}")

        rep, fo = divmod(fold_index, n_splits)
        return rep, fo, cm
    
    folds = list(enumerate(fold.split(data, y)))

    if debug:
        results = [process_fold(i, train_idx, test_idx) for i, (train_idx, test_idx) in folds]
    else:
        results = Parallel(n_jobs=n_jobs)(
            delayed(process_fold)(i, train_idx, test_idx)
            for i, (train_idx, test_idx) in folds
        )

    for rep, fo, cm in results:
        mats[rep, fo, :, :] = cm

    mats = np.sum(mats, axis=-3)
    divisor = np.sum(mats, axis=-1, keepdims=True)
    normalized = np.divide(mats, divisor, where=divisor != 0)
    return normalized


def decode_hyperparams(model, param_grid, X, y, decode_opts, n_folds=15, nIter=10, n_jobs=-1):
    from sklearn.model_selection import StratifiedKFold
    from ieeg.decoding.decode import sample_fold
    from sklearn.model_selection import GridSearchCV
    from sklearn.metrics import balanced_accuracy_score
    import pickle

    X = X.swapaxes(0, 1)

    cats, labels = classes_from_labels(y)
    label_cats = np.asarray(list(cats.values()))

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=1)

    y_pred_all = []
    y_true_all = []
    best_params = []
    accs_all = np.zeros(nIter)
    print(f"Starting {nIter} Iterations...")
    for i in range(nIter):
        # y_pred = cross_val_predict(model, X, y, cv=cv, n_jobs=-1)
        # y_true = y
        y_pred = []
        y_true = []
        for train_idx, test_idx in cv.split(X, y):
            x_stacked, y_train, y_test = sample_fold(train_idx, test_idx, X,
                                                labels, label_cats, 0, True,
                                                np)
            x_flat = x_stacked.reshape(x_stacked.shape[0], -1)
            x_train, x_test = (x_flat[:train_idx.shape[0]],
                            x_flat[train_idx.shape[0]:])

            # x_train = x_train.reshape(x_train.shape[0], -1)
            # x_test = x_test.reshape(x_test.shape[0], -1)

            grid = GridSearchCV(model, param_grid, cv=cv, scoring='balanced_accuracy', n_jobs=n_jobs)
            grid.fit(x_train, y_train)
            y_pred.extend(grid.predict(x_test))
            y_true.extend(y_test)

        
        y_pred_all.append(y_pred)
        y_true_all.append(y_true)
        best_params.append(grid.best_params_)
        score = balanced_accuracy_score(y_true, y_pred)
        print(f'Iteration {i+1}, Balanced Accuracy Score: {score:.4f}')
        accs_all[i] = score

    
    ##### SAVING #####
    results = {
        'y_pred_all': y_pred_all,
        'y_true_all': y_true_all,
        'accs_all': accs_all,
        'best_params': best_params,
        'cats': cats,
        'decode_opts': decode_opts
    }

    out_dir = decode_opts['out_dir']
    o_path = os.path.join(out_dir, 'cm')
    os.makedirs(o_path, exist_ok=True)

    cond = decode_opts['epoch']
    elecs = decode_opts['idx']
    postfix = decode_opts['postfix']
    print(f"Saving {cond} {elecs} results")
    fname = f"{cond}-{elecs}-{postfix}-cm.pkl"
    with open(os.path.join(o_path, fname), "wb") as f:
        pickle.dump(results, f)


def run_cross_decoding_tuning(model, param_grid, data, sig_idx, decode_opts, n_folds=15, nIter=10, n_jobs=-1):
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from decode_helpers import preprocess_conds
    from sklearn.model_selection import GridSearchCV
    from sklearn.preprocessing import StandardScaler

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=1)
    cond1 = decode_opts['cond1']
    cond2 = decode_opts['cond2']
    elecs = decode_opts['elecs']
    cond1_x, cond1_y, cond2_x, cond2_y, cats = preprocess_conds(data, sig_idx, decode_opts)
    
    y_pred_all = []
    y_true_all = []
    best_params = []
    accs_all = np.zeros(nIter)

    print(f"Starting {nIter} Iterations...")
    for i in range(nIter):
        y_pred = []
        y_true = []
        for train_idx, test_idx in cv.split(cond1_x, cond1_y):
            x_train = cond1_x[train_idx]
            y_train = cond1_y[train_idx]

            x_test = cond2_x[test_idx]
            y_test = cond2_y[test_idx]

            # RESHAPE ARRAYS
            x_train_flat = x_train.reshape(x_train.shape[0], -1)
            x_test_flat = x_test.reshape(x_test.shape[0], -1)

            ## TRYING SCALING - FITTING ON EACH
            scaler = StandardScaler().fit(x_train_flat)
            x_train_norm = scaler.transform(x_train_flat)
            scaler = StandardScaler().fit(x_test_flat)
            x_test_norm  = scaler.transform(x_test_flat)
            
            # fit model
            grid = GridSearchCV(model, param_grid, cv=cv, scoring='balanced_accuracy', n_jobs=n_jobs)
            #model.fit(x_train_flat, y_train)
            # grid.fit(x_train_flat, y_train)
            grid.fit(x_train_norm, y_train)
            # y_pred.extend(grid.predict(x_test_flat))
            y_pred.extend(grid.predict(x_test_norm))
            # y_pred.extend(model.predict(x_test_flat))
            y_true.extend(y_test)
        
        y_pred_all.append(y_pred)
        y_true_all.append(y_true)
        best_params.append(grid.best_params_)
        score = balanced_accuracy_score(y_true, y_pred)
        print(f'Iteration {i+1}, Balanced Accuracy Score: {score:.4f}')
        accs_all[i] = score
    
    ##### SAVING #####
    results = {
        'train': cond1,
        'test': cond2,
        'y_pred_all': y_pred_all,
        'y_true_all': y_true_all,
        'accs_all': accs_all,
        'best_params': best_params,
        'cats': cats,
        'decode_opts': decode_opts
    }

    out_dir = decode_opts['out_dir']
    o_path = os.path.join(out_dir, 'cm')
    os.makedirs(o_path, exist_ok=True)

    print(f"SAVING: trained: {cond1}, tested: {cond2}, using: {elecs} results")
    if decode_opts.get('postfix'):
        fname = f"{cond1}-{cond2}-{elecs}-{decode_opts['postfix']}-cm.pkl"
    else:
        fname = f"{cond1}-{cond2}-{elecs}-cm.pkl"
    
    with open(os.path.join(o_path, fname), "wb") as f:
        pickle.dump(results, f)


def run_cross_decoding_base(model, data, sig_idx, decode_opts, n_folds=15, nIter=10, n_jobs=-1):
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from decode_helpers import preprocess_conds
    from sklearn.preprocessing import StandardScaler

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=1)
    cond1 = decode_opts['cond1']
    cond2 = decode_opts['cond2']
    elecs = decode_opts['elecs']
    cond1_x, cond1_y, cond2_x, cond2_y, cats = preprocess_conds(data, sig_idx, decode_opts)
    
    y_pred_all = []
    y_true_all = []
    params = []
    accs_all = np.zeros(nIter)
    print(f"Starting {nIter} Iterations...")
    for i in range(nIter):
        y_pred = []
        y_true = []
        for train_idx, test_idx in cv.split(cond1_x, cond1_y):
            x_train = cond1_x[train_idx]
            y_train = cond1_y[train_idx]

            x_test = cond2_x[test_idx]
            y_test = cond2_y[test_idx]

            # RESHAPE ARRAYS
            x_train_flat = x_train.reshape(x_train.shape[0], -1)
            x_test_flat = x_test.reshape(x_test.shape[0], -1)

            ## TRYING SCALING - FITTING ON EACH
            scaler = StandardScaler().fit(x_train_flat)
            x_train_norm = scaler.transform(x_train_flat)
            scaler = StandardScaler().fit(x_test_flat)
            x_test_norm  = scaler.transform(x_test_flat)
            
            # fit model
            #model.fit(x_train_flat, y_train)
            model.fit(x_train_norm, y_train)
            # y_pred.extend(model.predict(x_test_flat))
            y_pred.extend(model.predict(x_test_norm))
            y_true.extend(y_test)
        
        y_pred_all.append(y_pred)
        y_true_all.append(y_true)
        params.append(model.get_params())
        score = balanced_accuracy_score(y_true, y_pred)
        print(f'Iteration {i+1}, Balanced Accuracy Score: {score:.4f}')
        accs_all[i] = score
    
    ##### SAVING #####
    results = {
        'train': cond1,
        'test': cond2,
        'y_pred_all': y_pred_all,
        'y_true_all': y_true_all,
        'accs_all': accs_all,
        'params': params,
        'cats': cats,
        'decode_opts': decode_opts
    }

    out_dir = decode_opts['out_dir']
    o_path = os.path.join(out_dir, 'cm')
    os.makedirs(o_path, exist_ok=True)

    print(f"SAVING: trained: {cond1}, tested: {cond2}, using: {elecs} results, ACC: {accs_all.mean():.4f}")
    if decode_opts.get('postfix'):
        fname = f"{cond1}-{cond2}-{elecs}-{decode_opts['postfix']}-cm.pkl"
    else:
        fname = f"{cond1}-{cond2}-{elecs}-cm.pkl"
    
    with open(os.path.join(o_path, fname), "wb") as f:
        pickle.dump(results, f)


def make_model_params(algo):
    from sklearn.pipeline import Pipeline
    match algo:
        case 'PCA_LDA':
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
            from sklearn.decomposition import PCA
            model = Pipeline([
                ('pca', PCA()),
                ('lda', LinearDiscriminantAnalysis())
            ])

            #param_grid = {'pca__n_components': np.arange(0.2, 1, 0.1)} 
            param_grid = {'pca__n_components': [0.8]} 

        case 'SVM':
            from sklearn.svm import SVC
            model = SVC(class_weight='balanced')
            param_grid = [{'kernel': ['linear'],'C': [0.1, 1]}]
        
        case 'PCA_SVM':
            from sklearn.decomposition import PCA
            from sklearn.svm import SVC
            model = Pipeline([
                ('pca', PCA()),
                ('svm', SVC(kernel='linear', C=0.1))
            ])
            param_grid = [
                #{'pca__n_components': np.arange(0.2, 1, 0.1)}
                {'pca__n_components': [0.8]}
            ]

    return model, param_grid


def make_model(algo):
    from sklearn.pipeline import Pipeline
    match algo:
        case 'PCA_LDA':
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
            from sklearn.decomposition import PCA
            model = Pipeline([
                ('pca', PCA(n_components=0.8)),
                ('lda', LinearDiscriminantAnalysis())
            ])

        case 'SVM':
            from sklearn.svm import SVC
            model = SVC(class_weight='balanced', kernel='linear', C=0.1)
        
        case 'PCA_SVM':
            from sklearn.decomposition import PCA
            from sklearn.svm import SVC
            model = Pipeline([
                ('pca', PCA(n_components=0.8)),
                ('svm', SVC(kernel='linear', C=0.1))
            ])

    return model


def apply_cca(X1_train, X2_train, X1_test, X2_test, dim, n_components, rearrange_to_svm=True):
        '''Apply CCA to reduce either channels or trials dimension.

        Args
            X1 : np.ndarray
                First dataset of shape (n_trials, n_channels, n_times). Can be sliding windowed data or full epoch
            X2 : np.ndarray
                Second dataset of shape (n_trials, n_channels, n_times). Must match X1 shape.
            train_idx : list or np.ndarray
                Indices for training samples.
            test_idx : list or np.ndarray
                Indices for testing samples.
            dim : str
                Dimension to reduce: 'channels' or 'trials'.
            n_components : int
                Number of CCA components to keep.
        
        Returns
            X1_train_final : np.ndarray
                Transformed training data from X1.
            X2_train_final : np.ndarray
                Transformed training data from X2.
            X1_test_final : np.ndarray
                Transformed testing data from X1.
            X2_test_final : np.ndarray
                Transformed testing data from X2.
        
        '''
        from einops import rearrange
        from sklearn.cross_decomposition import CCA
        print("\Training shapes\n\tX_1: {}\n\tX_2: {}".format(X1_train.shape, X2_train.shape))
        n_trials, n_chans, n_times = X1_train.shape
        print(f"\n\tn_trials: {n_trials}\n\tn_channels: {n_chans}\n\tn_timepoints: {n_times}")

        train_idx = n_trials
        test_idx = X1_test.shape[0]

        # print(f"\nSplitting data into train and test sets with {len(train_idx)} training and {len(test_idx)} testing samples...")
        # X1_train, X1_test, X2_train, X2_test = X1[train_idx], X1[test_idx], X2[train_idx], X2[test_idx]
        print(f"\n\tX_1_train: {X1_train.shape}\n\tX_1_test: {X1_test.shape}\n\tX_2_train: {X2_train.shape}\n\tX_2_test: {X2_test.shape}")

        if dim == 'channels':
            to_cca = 'o c t -> (o t) c'
            to_svm = '(o t) c -> o (t c)'
            to_sliding_svm = '(o t) c -> o c t'
        elif dim == 'trials':
            to_cca = 'o c t -> o (t c)'

        # APPLY REARRANGE PATTERN
        print(f"\nRearranging with pattern: {to_cca}")
        X1_train_flat = rearrange(X1_train, to_cca)
        X2_train_flat = rearrange(X2_train, to_cca)
        X1_test_flat = rearrange(X1_test, to_cca)
        X2_test_flat = rearrange(X2_test, to_cca)
        print(f"\nReshaped\n\tX1_train_flat shape: {X1_train_flat.shape}\n\tX1_test_flat shape: {X1_test_flat.shape}\n\tX2_train_flat shape: {X2_train_flat.shape}\n\tX2_test_flat shape: {X2_test_flat.shape}")


        # FIT AND TRANSFORM WITH CCA
        print(f"\nFitting CCA on {X1_train_flat.shape} and {X2_train_flat.shape} data to reduce {dim} dimension to {n_components}...")
        cca = CCA(n_components=n_components)
        cca.fit(X1_train_flat, X2_train_flat)

        print(f"CCA fit complete.\nTransforming both training and testing data...")
        X1_train_cca, X2_train_cca = cca.transform(X1_train_flat, X2_train_flat)
        X1_test_cca, X2_test_cca = cca.transform(X1_test_flat, X2_test_flat)
        print(f"\nCCA transformed shapes:\n\tX1_train_cca: {X1_train_cca.shape}\n\tX1_test_cca: {X1_test_cca.shape}\n\tX2_train_cca: {X2_train_cca.shape}\n\tX2_test_cca: {X2_test_cca.shape}")

        # REARRANGE FOR SVM IF NEEDED (needed for channel CCA)
        if dim == 'channels' and rearrange_to_svm:
            print(f"\nRearranging with pattern: {to_svm}")
            X1_train_final = rearrange(X1_train_cca, to_svm, t=n_times, o=train_idx)
            X1_test_final = rearrange(X1_test_cca, to_svm, t=n_times, o=test_idx)
            X2_train_final = rearrange(X2_train_cca, to_svm, t=n_times, o=train_idx)
            X2_test_final = rearrange(X2_test_cca, to_svm, t=n_times, o=test_idx)
            print(f"\nFinal shapes for decoding:\n\tX1_train_final: {X1_train_final.shape}\n\tX1_test_final: {X1_test_final.shape}\n\tX2_train_final: {X2_train_final.shape}\n\tX2_test_final: {X2_test_final.shape}")
        
        elif dim == 'channels' and not rearrange_to_svm:
            print(f"\nRearranging with pattern: {to_sliding_svm}")
            X1_train_final = rearrange(X1_train_cca, to_sliding_svm, t=n_times, o=train_idx)
            X1_test_final = rearrange(X1_test_cca, to_sliding_svm, t=n_times, o=test_idx)
            X2_train_final = rearrange(X2_train_cca, to_sliding_svm, t=n_times, o=train_idx)
            X2_test_final = rearrange(X2_test_cca, to_sliding_svm, t=n_times, o=test_idx)
            print(f"\nFinal shapes for decoding:\n\tX1_train_final: {X1_train_final.shape}\n\tX1_test_final: {X1_test_final.shape}\n\tX2_train_final: {X2_train_final.shape}\n\tX2_test_final: {X2_test_final.shape}")

        else:
            X1_train_final = X1_train_cca
            X1_test_final = X1_test_cca
            X2_train_final = X2_train_cca
            X2_test_final = X2_test_cca
        
        print(f"\nRETURNING FINAL SHAPES:\n\tX1_train_final: {X1_train_final.shape}\n\tX1_test_final: {X1_test_final.shape}\n\tX2_train_final: {X2_train_final.shape}\n\tX2_test_final: {X2_test_final.shape}")
        return X1_train_final, X2_train_final, X1_test_final, X2_test_final, cca


def run_cross_decoding_CCA(model, data, sig_idx, decode_opts, n_folds=10, nIter=10):
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from decode_helpers import preprocess_conds
    from joblib import Parallel, delayed
    from decode_helpers import fill_nans

    skip = False if decode_opts['config']['debug'] else False
    msg = 'Skipping decoding' if skip else ''
    print(msg)
    
    np.random.seed(1)

    if skip:
        if 'CCA' not in decode_opts['out_dir']:
            oo, ext = os.path.split(decode_opts['out_dir'])
            out = os.path.split(oo)
            ending = 'CCA_' + out[-1]
            new = os.path.join(out[0], ending, ext)
            decode_opts['out_dir'] = new
        
        out_dir = decode_opts['out_dir']
        o_path = os.path.join(out_dir, 'cm')
        logging.info(f"Saving to: {o_path}")

        return

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True) # , random_state=1)
    cond1 = decode_opts['cond1']
    cond2 = decode_opts['cond2']
    elecs = decode_opts['elecs']
    X1, y1, X2, y2, cats = preprocess_conds(data, sig_idx, decode_opts)

    if decode_opts.get('randomize'):
        x2_orig = X2.copy()
        X2 = np.random.randn(*X2.shape)
        logging.info(f"Shuffling training DATA, using random arbitrary values Confirm that they are different (should be False): {np.array_equal(x2_orig, X2)}")
        del x2_orig

    # saving memory:
    X1 = X1.astype(np.float32)
    X2 = X2.astype(np.float32)

    y_pred_all = []
    y_true_all = []
    params = []
    accs_all = np.zeros(nIter)

    def sample_fold(train_idx, test_idx):
        X1_train, X1_test, X2_train, X2_test = X1[train_idx], X1[test_idx], X2[train_idx], X2[test_idx]
        y1_train, y1_test, y2_train, y2_test = y1[train_idx], y1[test_idx], y2[train_idx], y2[test_idx]

        X1_train = fill_nans(X1_train, y1_train, cats, vers='train')
        X2_train = fill_nans(X2_train, y2_train, cats, vers='train')

        X1_test = fill_nans(X1_test, y1_test, cats, vers='test')
        X2_test = fill_nans(X2_test, y2_test, cats, vers='test')
        
        return X1_train, X2_train, X1_test, X2_test, y1_train, y2_test


    def run_fold(train_idx, test_idx, n_components=10):
        # Prepare data
        # using already reshaped data to limit memory usage
        
        dim = decode_opts.get('cca_dim')
        
        X1_train, X2_train, X1_test, X2_test, y1_train, y2_test = sample_fold(train_idx, test_idx)

        # run cca
        x1_train, x2_train, x1_test, x2_test, cca = apply_cca(X1_train, X2_train, X1_test, X2_test, dim, n_components)

        if decode_opts.get('shuffle'):
            orig = y1_train.copy()
            np.random.shuffle(y1_train)
            logging.info(f"Shuffling training labels for CCA fold, Confirm that they are different (should be False): {np.array_equal(orig, y1_train)}")

        # model
        model.fit(x1_train, y1_train)
        y_pred = model.predict(x2_test)

        return y_pred, y2_test#, cca
    
    # Loop over iterations
    for i in range(nIter):
        logging.info(f"Running iteration {i+1}")
        splits = list(cv.split(X1, y1))
        
        #Parallel execution of folds
        # results = Parallel(n_jobs=n_jobs, backend="threading")(
        #     delayed(run_fold)(train_idx, test_idx)
        #     for train_idx, test_idx in splits
        # )
        results = [run_fold(train_idx, test_idx) for train_idx, test_idx in splits]

        # Collect results
        y_pred_all_iter = []
        y_true_all_iter = []
        # for y_pred, y_true, cca in results:
        #     y_pred_all_iter.extend(y_pred)
        #     y_true_all_iter.extend(y_true)
        #     cca_all.append(cca)

        for y_pred, y_true in results:
            y_pred_all_iter.extend(y_pred)
            y_true_all_iter.extend(y_true)

        score = balanced_accuracy_score(y_true_all_iter, y_pred_all_iter)
        logging.info(f"Iteration {i+1}, Balanced Accuracy: {score:.4f}")

        y_pred_all.append(y_pred_all_iter)
        y_true_all.append(y_true_all_iter)
        accs_all[i] = score

    
    ##### SAVING #####
    results = {
        'train': cond1,
        'test': cond2,
        'elecs': elecs,
        'y_pred_all': y_pred_all,
        'y_true_all': y_true_all,
        'accs_all': accs_all,
        'params': params,
        'cats': cats,
        'decode_opts': decode_opts
    }

    
    if 'CCA' not in decode_opts['out_dir']:
        oo, ext = os.path.split(decode_opts['out_dir'])
        out = os.path.split(oo)
        ending = 'CCA_' + out[-1]
        new = os.path.join(out[0], ending, ext)
        decode_opts['out_dir'] = new
    
    out_dir = decode_opts['out_dir']
    o_path = os.path.join(out_dir, 'cm')
    os.makedirs(o_path, exist_ok=True)

    logging.info(f"SAVING: trained: {cond1}, tested: {cond2}, using: {elecs} results, ACC: {accs_all.mean():.4f}")
    if decode_opts.get('postfix'):
        fname = f"{cond1}-{cond2}-{elecs}-{decode_opts['postfix']}-cm.pkl"
    else:
        fname = f"{cond1}-{cond2}-{elecs}-cm.pkl"
    logging.info(f"Saving results to {os.path.join(o_path, fname)}")
    with open(os.path.join(o_path, fname), "wb") as f:
        pickle.dump(results, f)


# def run_cross_decoding_CCA_each_sliding_win(data, sig_idx, decode_opts, n_folds=10, window_size=10, step_size=1, n_jobs=-1):
#     from sklearn.metrics import balanced_accuracy_score
#     from sklearn.model_selection import StratifiedKFold
#     from decode_helpers import preprocess_conds
#     from joblib import Parallel, delayed
#     from decode_helpers import run_mixup
    
#     np.random.seed(1)
#     params=[]

#     cv = StratifiedKFold(n_splits=n_folds, shuffle=True) # , random_state=1)
#     cond1 = decode_opts['cond1']
#     cond2 = decode_opts['cond2']
#     elecs = decode_opts['elecs']
#     X1, y1, X2, y2, cats = preprocess_conds(data, sig_idx, decode_opts)

#     if decode_opts.get('randomize'):
#         x2_orig = X2.copy()
#         X2 = np.random.randn(*X2.shape)
#         logging.info(f"Shuffling training DATA, using random arbitrary values Confirm that they are different (should be False): {np.array_equal(x2_orig, X2)}")
#         del x2_orig

#     # saving memory:
#     X1 = X1.astype(np.float32)
#     X2 = X2.astype(np.float32)

#     def run_fold(train_idx, test_idx, n_components=10):
#         dim = decode_opts.get('cca_dim')
#         n_trials, n_chans, n_times = X1.shape
#         windows = range(0, n_times - window_size + 1, step_size)

#         # split data
#         X1_train, X1_test, X2_train, X2_test = X1[train_idx], X1[test_idx], X2[train_idx], X2[test_idx]
#         y1_train = y1[train_idx]
#         y2_train = y2[train_idx]
#         y2_test  = y2[test_idx]

#         # run Mixup
#         X1_train = run_mixup(X1_train, y1_train, cats)
#         X2_train = run_mixup(X2_train, y2_train, cats)

#         # Optionally shuffle
#         if decode_opts.get('shuffle'):
#             orig = y1_train.copy()
#             np.random.shuffle(y1_train)
#             logging.info(f"Shuffling labels, same? {np.array_equal(orig, y1_train)}")

#         y_pred_all_win = []
#         y_true_all_win = []
#         accs_all_win   = []

#         for start in windows:
#             end = start + window_size

#             # Slice window
#             X1_train_win = X1_train[:, :, start:end]
#             X2_train_win = X2_train[:, :, start:end]
#             X1_test_win = X1_test[:, :, start:end]
#             X2_test_win = X2_test[:, :, start:end]

#             # Apply CCA
#             x1_train, x2_train, x1_test, x2_test = apply_cca(
#                 X1_train_win, X2_train_win, X1_test_win, X2_test_win, dim, n_components
#             )

#             clf = make_model(decode_opts['config']['algo'])
#             # Train + predict
#             clf.fit(x1_train, y1_train)
#             y_pred = clf.predict(x2_test)

#             acc = balanced_accuracy_score(y2_test, y_pred)

#             # Store results for this window
#             y_pred_all_win.append(y_pred)
#             y_true_all_win.append(y2_test)
#             accs_all_win.append(acc)

#         return y_pred_all_win, y_true_all_win, accs_all_win

#     splits = list(cv.split(X1, y1))

#     logging.info(f"Running Folds")

#     results = Parallel(n_jobs=n_jobs, backend='threading')(
#         delayed(run_fold)(train_idx, test_idx)
#         for train_idx, test_idx in splits
#     )
    
#     y_pred_all = []
#     y_true_all = []
#     accs_all = []

#     for y_pred_win, y_true_win, accs_win in results:
#         y_pred_all.append(y_pred_win)
#         y_true_all.append(y_true_win)
#         accs_all.append(accs_win)

#     n_trials, n_chans, n_times = X1.shape

#     results = {
#         'train': cond1,
#         'test': cond2,
#         'elecs': elecs,
#         'y_pred_all': y_pred_all,   # [folds][windows]
#         'y_true_all': y_true_all,
#         'accs_all': accs_all,       # mean across folds×windows
#         'params': params,
#         'cats': cats,
#         'decode_opts': decode_opts,
#         'windows': list(range(0, n_times-window_size+1, step_size))
#     }

#     if 'CCA' not in decode_opts['out_dir']:
#         oo, ext = os.path.split(decode_opts['out_dir'])
#         out = os.path.split(oo)
#         ending = 'CCA_' + out[-1]
#         new = os.path.join(out[0], ending, ext)
#         decode_opts['out_dir'] = new
    
#     out_dir = decode_opts['out_dir']
#     o_path = os.path.join(out_dir, 'cm')
#     os.makedirs(o_path, exist_ok=True)

#     logging.info(f"\n\nSAVING: trained: {cond1}, tested: {cond2}, using: {elecs} results, ACC: {np.mean(accs_all):.4f}")
#     if decode_opts.get('postfix'):
#         fname = f"{cond1}-{cond2}-{elecs}-{decode_opts['postfix']}-cm.pkl"
#     else:
#         fname = f"{cond1}-{cond2}-{elecs}-cm.pkl"
#     logging.info(f"Saving results to {os.path.join(o_path, fname)}")
#     with open(os.path.join(o_path, fname), "wb") as f:
#         pickle.dump(results, f)


def run_cross_decoding_CCA_sliding_win(data, sig_idx, decode_opts, n_folds=10, window_size=10, step_size=1, n_jobs=-1):
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from decode_helpers import preprocess_conds
    from joblib import Parallel, delayed
    from einops import rearrange
    from decode_helpers import fill_nans
    
    np.random.seed(1)
    params=[]

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True) # , random_state=1)
    cond1 = decode_opts['cond1']
    cond2 = decode_opts['cond2']
    elecs = decode_opts['elecs']
    X1, y1, X2, y2, cats = preprocess_conds(data, sig_idx, decode_opts)

    if decode_opts.get('randomize'):
        x2_orig = X2.copy()
        X2 = np.random.randn(*X2.shape)
        logging.info(f"Shuffling training DATA, using random arbitrary values Confirm that they are different (should be False): {np.array_equal(x2_orig, X2)}")
        del x2_orig

    # saving memory:
    X1 = X1.astype(np.float32)
    X2 = X2.astype(np.float32)

    def sample_fold(train_idx, test_idx):
        X1_train, X1_test, X2_train, X2_test = X1[train_idx], X1[test_idx], X2[train_idx], X2[test_idx]
        y1_train, y1_test, y2_train, y2_test = y1[train_idx], y1[test_idx], y2[train_idx], y2[test_idx]

        X1_train = fill_nans(X1_train, y1_train, cats, vers='train')
        X2_train = fill_nans(X2_train, y2_train, cats, vers='train')

        X1_test = fill_nans(X1_test, y1_test, cats, vers='test')
        X2_test = fill_nans(X2_test, y2_test, cats, vers='test')
        
        return X1_train, X2_train, X1_test, X2_test, y1_train, y2_test


    def run_fold_trial_dim(train_idx, test_idx, n_components=10):
        n_trials, n_chans, n_times = X1.shape
        windows = range(0, n_times - window_size + 1, step_size)

        X1_train, X2_train, X1_test, X2_test, y1_train, y2_test = sample_fold(train_idx, test_idx)

        # Optionally shuffle
        if decode_opts.get('shuffle'):
            orig = y1_train.copy()
            np.random.shuffle(y1_train)
            logging.info(f"Shuffling labels, same? {np.array_equal(orig, y1_train)}")

        y_pred_all_win = []
        y_true_all_win = []
        accs_all_win   = []

        for start in windows:
            end = start + window_size

            # Slice window
            X1_train_win = X1_train[:, :, start:end]
            X2_train_win = X2_train[:, :, start:end]
            X1_test_win = X1_test[:, :, start:end]
            X2_test_win = X2_test[:, :, start:end]

            # Apply CCA
            x1_train, x2_train, x1_test, x2_test, cca = apply_cca(
                X1_train_win, X2_train_win, X1_test_win, X2_test_win, dim, n_components
            )

            clf = make_model(decode_opts['config']['algo'])
            # Train + predict
            clf.fit(x1_train, y1_train)
            y_pred = clf.predict(x2_test)

            acc = balanced_accuracy_score(y2_test, y_pred)

            # Store results for this window
            y_pred_all_win.append(y_pred)
            y_true_all_win.append(y2_test)
            accs_all_win.append(acc)

        return y_pred_all_win, y_true_all_win, accs_all_win, cca

    def run_fold_channel_dim(train_idx, test_idx, n_components=10):
        n_trials, n_chans, n_times = X1.shape
        windows = range(0, n_times - window_size + 1, step_size)

        X1_train, X2_train, X1_test, X2_test, y1_train, y2_test = sample_fold(train_idx, test_idx)

        # Optionally shuffle
        if decode_opts.get('shuffle'):
            orig = y1_train.copy()
            np.random.shuffle(y1_train)
            logging.info(f"Shuffling labels, same? {np.array_equal(orig, y1_train)}")

        y_pred_all_win = []
        y_true_all_win = []
        accs_all_win   = []

        # Apply CCA
        x1_train, x2_train, x1_test, x2_test, cca = apply_cca(
            X1_train, X2_train, X1_test, X2_test, dim, n_components, rearrange_to_svm=False
        )

        for start in windows:
            end = start + window_size

            # Slice window
            X1_train_win = x1_train[:, :, start:end]
            X2_test_win = x2_test[:, :, start:end]
            # X2_win = x2_train[:, :, start:end]

            X1_train_win = rearrange(X1_train_win, 'o c t -> o (c t)')
            X2_test_win = rearrange(X2_test_win, 'o c t -> o (c t)')

            clf = make_model(decode_opts['config']['algo'])
            # Train + predict
            clf.fit(X1_train_win, y1_train)
            y_pred = clf.predict(X2_test_win)

            acc = balanced_accuracy_score(y2_test, y_pred)

            # Store results for this window
            y_pred_all_win.append(y_pred)
            y_true_all_win.append(y2_test)
            accs_all_win.append(acc)

        return y_pred_all_win, y_true_all_win, accs_all_win, cca

    splits = list(cv.split(X1, y1))

    logging.info(f"Running Folds")

    dim = decode_opts.get('cca_dim')
    if dim == 'trials':
        logging.info("Running trial dim")
        run_fold = run_fold_trial_dim
    else:
        logging.info("Running channel dim")
        run_fold = run_fold_channel_dim


    if decode_opts['config']['debug']:
        results = [run_fold(train_idx, test_idx) for train_idx, test_idx in splits]
    else:
        results = Parallel(n_jobs=n_jobs, backend='threading')(
            delayed(run_fold)(train_idx, test_idx)
            for train_idx, test_idx in splits
        )
    
    y_pred_all = []
    y_true_all = []
    accs_all = []
    cca_all = []

    for y_pred_win, y_true_win, accs_win, cca in results:
        y_pred_all.append(y_pred_win)
        y_true_all.append(y_true_win)
        accs_all.append(accs_win)
        cca_all.append(cca)

    n_trials, n_chans, n_times = X1.shape

    results = {
        'train': cond1,
        'test': cond2,
        'elecs': elecs,
        'y_pred_all': y_pred_all,   # [folds][windows]
        'y_true_all': y_true_all,
        'accs_all': accs_all,       # mean across folds×windows
        'cca': cca_all,
        'params': params,
        'cats': cats,
        'decode_opts': decode_opts,
        'windows': list(range(0, n_times-window_size+1, step_size))
    }

    if 'CCA' not in decode_opts['out_dir']:
        oo, ext = os.path.split(decode_opts['out_dir'])
        out = os.path.split(oo)
        ending = 'CCA_' + out[-1]
        new = os.path.join(out[0], ending, ext)
        decode_opts['out_dir'] = new
    
    out_dir = decode_opts['out_dir']
    o_path = os.path.join(out_dir, 'cm')
    os.makedirs(o_path, exist_ok=True)

    logging.info(f"\n\nSAVING: trained: {cond1}, tested: {cond2}, using: {elecs} results, ACC: {np.mean(accs_all):.4f}")
    if decode_opts.get('postfix'):
        fname = f"{cond1}-{cond2}-{elecs}-{decode_opts['postfix']}-cm.pkl"
    else:
        fname = f"{cond1}-{cond2}-{elecs}-cm.pkl"
    logging.info(f"Saving results to {os.path.join(o_path, fname)}")
    with open(os.path.join(o_path, fname), "wb") as f:
        pickle.dump(results, f)