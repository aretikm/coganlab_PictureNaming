from ieeg.decoding.decode import classes_from_labels
import os
import pickle
import numpy as np

def save_results_cms(out_dir, cond, elecs, X, cats, var, cm, win=None):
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

    if var is None:
        fname = f"{cond}-{elecs}-cm.pkl"
    else:
        fname = f"{cond}-{elecs}-{int(var*100)}-cm.pkl"
    
    with open(os.path.join(o_path, fname), "wb") as f:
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


def linearSVM(X, y, cond, elecs, out_dir, var, window=None, shuffle=False,
        n_splits=5, n_repeats=10, obs_axs=1, C=1.0, kernel='linear'):
    from sklearn.svm import SVC
    from ieeg.calc.oversample import MinimumNaNSplit
    from ieeg.decoding.decode import sample_fold, confusion_matrix

    cats, labels = classes_from_labels(y)
    label_cats = np.asarray(list(cats.values()))

    data = X.swapaxes(0, obs_axs)  # observations in first axis
    n_cats = len(cats)
    out_shape = (n_repeats, n_splits, n_cats, n_cats)
    mats = np.zeros(out_shape, dtype=np.int16)

    fold = MinimumNaNSplit(
        n_splits=n_splits, n_repeats=n_repeats,
        random_state=None, min_non_nan=1, which='test'
    )

    model = SVC(C=C, kernel=kernel)

    for fold_index, (train_idx, test_idx) in enumerate(fold.split(data, y)):

        x_train_raw = data[train_idx]
        y_train_raw = labels[train_idx]
        x_test = data[test_idx]
        y_test = labels[test_idx]
        
        if do_augment:
            x_train, y_train = augment_data(x_train_raw, y_train_raw,
                                                    step=augment_step,
                                                    reps=augment_reps,
                                                    obs_axis=0)
        else:
            x_train, y_train = x_train_raw, y_train_raw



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
