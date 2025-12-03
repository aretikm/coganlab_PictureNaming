import os
import sys
if sys.platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
elif sys.platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'

utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Analysis')
sys.path.append(utils)
sys.path.append(analysis)
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from einops import rearrange
from mne.decoding import Vectorizer
from cross_decoder import load_roi_data, sample_fold
from joblib import Parallel, delayed
from tqdm import tqdm
from sklearn.metrics import accuracy_score
from ieeg.calc.oversample import MinimumNaNSplit

class Decoder(BaseEstimator, ClassifierMixin):
    """
    Simple neural decoder for within- or cross-modality classification 
    (no alignment). Can perform spatiotemporal or sliding-window decoding.

    Parameters
    ----------
    estimator : Pipeline
        Scikit-learn compatible pipeline (e.g., Vectorizer + PCA + SVM).
        Must implement `fit` and `predict`.
    decode_type : {'spatiotemporal', 'sliding_window'}, default='spatiotemporal'
        Type of decoding. If 'sliding_window', uses window_size and step_size.
    window_size : int, default=10
        Number of time samples per decoding window (for sliding window).
    step_size : int, default=1
        Step size (samples) between consecutive windows.
    """

    def __init__(self,
                 estimator,
                 decode_type='spatiotemporal',
                 window_size=10,
                 step_size=1):
        self.estimator = estimator
        self.decode_type = decode_type
        self.window_size = window_size
        self.step_size = step_size

    def fit(self, X, y):
        """
        Fit decoder on neural data.

        Parameters
        ----------
        X : ndarray, shape (n_epochs, n_channels, n_times)
            Neural data.
        y : ndarray, shape (n_epochs,)
            Labels.
        """
        if X.ndim != 3:
            raise ValueError("X must be 3D (epochs, channels, time)")

        if self.decode_type == 'spatiotemporal':
            self.estimator.fit(X, y)

        elif self.decode_type == 'sliding_window':
            X_windows = self._window_data(X, self.window_size, self.step_size)
            self.estimators_ = []
            for X_win in X_windows:
                clf = clone(self.estimator)
                clf.fit(X_win, y)
                self.estimators_.append(clf)

        return self

    def predict(self, X):
        """
        Predict labels for neural data.

        Parameters
        ----------
        X : ndarray, shape (n_epochs, n_channels, n_times)
            Neural data.

        Returns
        -------
        preds : ndarray
            Predicted labels.
        """
        if X.ndim != 3:
            raise ValueError("X must be 3D (epochs, channels, time)")

        if self.decode_type == 'spatiotemporal':
            return self.estimator.predict(X)

        elif self.decode_type == 'sliding_window':
            X_windows = self._window_data(X, self.window_size, self.step_size)
            preds = []
            for clf, X_win in zip(self.estimators_, X_windows):
                preds.append(clf.predict(X_win))
            return np.array(preds)

    def _window_data(self, X, window_size, step_size):
        """
        Slice neural data into overlapping or non-overlapping time windows.
        """
        n_epochs, n_channels, n_time = X.shape
        windows = range(0, n_time - window_size + 1, step_size)
        X_windowed = [X[:, :, start:start + window_size] for start in windows]
        return X_windowed

    def score(self, X, y):
        """
        Return accuracy score on provided data.
        """
        from sklearn.metrics import accuracy_score
        preds = self.predict(X)
        if self.decode_type == 'spatiotemporal':
            return accuracy_score(preds, y)
        elif self.decode_type == 'sliding_window':
            # Average accuracy across windows
            scores = np.array([
                accuracy_score(y, y_pred_window)
                for y_pred_window in preds
            ])
            return scores


def cv_predict(
    X,
    y,
    cv,
    decoder,
    n_jobs: int = -1,
    predict_method: str = "predict",
):

    # Only 'predict' is currently supported by CrossDecoder
    if predict_method != "predict":
        raise ValueError("Only 'predict' is supported by CrossDecoder in CV mode.")

    splits = list(cv.split(X, y))
    if len(splits) == 0:
        raise ValueError("CV splitter produced no splits")

    # Pre-allocate output (labels)
    y_pred = np.empty_like(y)

    def one_fold(train_idx, test_idx):
        # Create a fresh CrossDecoder per fold to avoid shared state
        dec = clone(decoder)
        X_tr, X_te, y_tr, y_te = sample_fold(
            X,
            y,
            train_idx,
            test_idx,
        )
        
        dec.fit(X_tr, y_tr)
        pred = dec.predict(X_te)
        return test_idx, pred

    # Run cross-validation with progress bar
    results = Parallel(n_jobs=n_jobs)(
        delayed(one_fold)(tr, te) for tr, te in tqdm(splits, desc="CV folds")
    )

    for te, pred in results:
        y_pred[te] = pred

    return y_pred


def sliding_window_cv_predict(
    X,
    y,
    cv,
    decoder,
    n_jobs=-1
):
    """
    Sliding-window cross-validated predictions for a single dataset.

    Parameters
    ----------
    X : ndarray, shape (n_epochs, n_channels, n_times)
    y : ndarray, shape (n_epochs,)
    cv : cross-validation splitter (e.g., StratifiedKFold)
    decoder : Decoder instance (sliding_window mode)
    n_jobs : int, parallel jobs
    """
    splits = list(cv.split(X, y))
    if len(splits) == 0:
        raise ValueError("CV splitter produced no splits")

    n_epochs, n_channels, n_time = X.shape
    n_windows = (n_time - decoder.window_size) // decoder.step_size + 1
    y_pred = np.zeros((n_windows, n_epochs), dtype=object)

    def one_fold(train_idx, test_idx):
        dec = clone(decoder)
        X_tr, X_te, y_tr, y_te = sample_fold(X, y, train_idx, test_idx)
        dec.fit(X_tr, y_tr)
        pred_windows = dec.predict(X_te)  # (n_windows, n_test)
        return test_idx, pred_windows

    results = Parallel(n_jobs=n_jobs)(
        delayed(one_fold)(tr, te) for tr, te in tqdm(splits, desc="CV folds")
    )

    for te, pred_windows in results:
        y_pred[:, te] = pred_windows

    return y_pred


def cross_domain_cv_score(
    X,
    y,
    cv,
    decoder,
    n_jobs: int = -1,
    predict_method: str = "predict",
):
    """Cross-domain OOF-style predictions on XB: fit on A_train, predict on B_test."""
    
    from sklearn.metrics import accuracy_score
    
    y_pred = cv_predict(
        X,
        y,
        cv,
        decoder,
        n_jobs=n_jobs,
        predict_method=predict_method,
    )
    
    return accuracy_score(y, y_pred)


def sliding_window_cv_score(
    X,
    y,
    cv,
    decoder,
    n_jobs=-1
):
    """Compute per-window accuracy for sliding-window CV."""
    y_pred = sliding_window_cv_predict(X, y, cv, decoder, n_jobs)
    n_windows = y_pred.shape[0]
    scores = np.array([accuracy_score(y, y_pred[w]) for w in range(n_windows)])
    return scores



def permutation_scores(
    X,
    y,
    cross_decoder,
    n_permutations: int = 10,
    n_jobs: int = -1,
    random_state: int = 42,
):
    cv = MinimumNaNSplit(n_splits=10, n_repeats=1)
    splits = list(cv.split(X, y))
    if len(splits) == 0:
        raise ValueError("CV splitter produced no splits")
    
    # Observed
    obs_scores = []
    perm_scores = []
    for tr, te in tqdm(splits, desc="Cross-validation"):
        dec = clone(cross_decoder)
        X_tr, X_te, y_tr, y_te = sample_fold(X, y, tr, te)
        
        dec.fit(X_tr, y_tr)
        observed_score = accuracy_score(dec.predict(X_te), y_te)
        obs_scores.append(observed_score)
        
        # permute
        rng_fold = np.random.RandomState(random_state)
        seeds_fold = rng_fold.randint(0, 2**31 - 1, size=n_permutations)

        def one_perm(seed):
            r = np.random.RandomState(seed)
            y_tr_perm = y_tr.copy()
            r.shuffle(y_tr_perm)
            est_p = clone(dec.estimator)
            est_p.fit(X_tr, y_tr_perm)
            return accuracy_score(est_p.predict(X_te), y_te)

        perm_score = np.asarray(Parallel(n_jobs=n_jobs)(delayed(one_perm)(s) for s in tqdm(seeds_fold, desc="Permutations")))
        
        perm_scores.append(perm_score)
        
    score = np.mean(obs_scores)
    perm_scores = np.stack(perm_scores)
    
    # p-value (greater is better metric)
    p_value = (np.sum(perm_scores.mean(axis=0) >= score) + 1.0) / (n_permutations + 1.0)
    
    return obs_scores, perm_scores, p_value


def sliding_window_permutation_scores(
    X,
    y,
    decoder,
    n_permutations=100,
    n_jobs=-1,
    random_state=42
):
    """Permutation testing for sliding-window CV."""
    cv = MinimumNaNSplit(n_splits=10, n_repeats=1)

    splits = list(cv.split(X, y))
    rng = np.random.RandomState(random_state)

    n_epochs, n_channels, n_time = X.shape
    n_windows = (n_time - decoder.window_size) // decoder.step_size + 1

    obs_scores_all = []
    perm_scores_all = []

    for tr, te in tqdm(splits, desc="CV folds"):
        dec = clone(decoder)
        X_tr, X_te, y_tr, y_te = sample_fold(X, y, tr, te)

        # Observed
        dec.fit(X_tr, y_tr)
        y_pred_windows = dec.predict(X_te)
        obs_scores_fold = np.array([accuracy_score(y_te, y_pred_windows[w]) for w in range(n_windows)])
        obs_scores_all.append(obs_scores_fold)

        # Permutations
        seeds = rng.randint(0, 2**31 - 1, size=n_permutations)

        def one_perm(seed):
            r = np.random.RandomState(seed)
            y_tr_perm = y_tr.copy()
            r.shuffle(y_tr_perm)
            dec_p = clone(decoder)
            dec_p.fit(X_tr, y_tr_perm)
            y_perm_pred = dec_p.predict(X_te)
            return np.array([accuracy_score(y_te, y_perm_pred[w]) for w in range(n_windows)])

        perm_scores_fold = np.stack(
            Parallel(n_jobs=n_jobs)(
                delayed(one_perm)(s) for s in tqdm(seeds, desc="Permutations")
            )
        )
        # perm_scores_fold = np.stack([one_perm(s) for s in seeds])
        perm_scores_all.append(perm_scores_fold)

    obs_scores_all = np.stack(obs_scores_all)      # (n_folds, n_windows)
    perm_scores_all = np.stack(perm_scores_all)    # (n_folds, n_permutations, n_windows)

    # Average across folds
    mean_obs = obs_scores_all.mean(axis=0)         # (n_windows,)
    mean_perm = perm_scores_all.mean(axis=0)      # (n_permutations, n_windows)

    # P-value per window
    p_values = np.array([
        (np.sum(mean_perm[:, w] >= mean_obs[w]) + 1.0) / (n_permutations + 1)
        for w in range(n_windows)
    ])

    return obs_scores_all, perm_scores_all, p_values


def main():
    pass
    

if __name__ == '__main__':
    main()