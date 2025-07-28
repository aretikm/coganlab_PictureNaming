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
    
    with open(os.path.join(o_path, f"{cond}-{elecs}-{int(var*100)}-cm.pkl"), "wb") as f:
        pickle.dump(result, f)


def PCA_LDA(X, y, cond, elecs, out_dir, var, window=None, shuffle=False):
    from ieeg.decoding.decode import Decoder
    cats, labels = classes_from_labels(y)
    decoder = Decoder(cats, explained_variance=var, n_splits=5, n_repeats=10, da_type='lda')
    cm = decoder.cv_cm(X.swapaxes(0,1), labels, normalize='true', obs_axs=0, window=window, shuffle=shuffle, average_repetitions=False)

    save_results_cms(out_dir, cond, elecs, X, cats, var, cm, window)
    return cm, cats


def TDCA_SVM(X, y, cond, elecs, out_dir, var, window=None, shuffle=False,
             n_splits=5, n_repeats=10, obs_axs=0):
    from ieeg.calc.oversample import MinimumNaNSplit
    from spatial_filter import TDCA_SVM
    from ieeg.decoding.decode import confusion_matrix
    cats, labels = classes_from_labels(y)

    n_cats = len(cats)
    out_shape = (n_repeats, n_splits, n_cats, n_cats)
    mats = np.zeros(out_shape, dtype=np.int16)

    fold = MinimumNaNSplit(n_splits=n_splits, n_repeats=n_repeats, random_state=None, min_non_nan=1, which='test')

    X = np.nan_to_num(X, nan=1e-10) # trials can't have nans
    X = X.swapaxes(0,1)
    for fold_index, (train_index, test_index) in enumerate(fold.split(X, y)):
        # print(fold_index)
        train_X, train_y = X[train_index].__array__(), y[train_index].__array__()
        test_X, test_y = X[test_index].__array__(), y[test_index].__array__()
    
        model = TDCA_SVM(
            variance=var,
            srate=100,
            n_class=4,
        )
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
            n_splits=5, n_repeats=10):
    from ieeg.decoding.models import PcaEstimateDecoder
