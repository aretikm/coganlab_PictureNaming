'''
This is a decoder module for neural data analysis.

This decoder is built to be as flexible as possible, allowing for different types of classifiers and different types of input data.

First, it will have a BaseDecoder parent class that defines the basic structure of a decoder. This class will have methods for training, testing, and evaluating the decoder.

Then, it will have 2 specialized subclasses to handle within and cross modality decoding.
'''

import os
import numpy as np
import h5py
from sklearn.pipeline import make_pipeline, Pipeline
from einops import rearrange
from sklearn.base import clone
from joblib import Parallel, delayed
from tqdm import tqdm
import json
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

class BaseDecoder:
    def __init__(self,
                 estimator: Pipeline,
                 window=None,
                 step=None,
                 save_path=None,
                 **kwargs):
        self.estimator = estimator
        self.window = window
        self.step = step
        self.save_path = save_path
        mode='sliding_window' if window is not None else 'spatiotemporal'
        self.metadata = {'mode': mode}

    def fit(self, X, y):
        '''
        Fit the decoder to training data.

        This method supports two decoding modes:

        1. **Spatiotemporal decoding (single-window)**  
        - Triggered when `self.window is None`.  
        - The full time axis is flattened (channels × time), and a single 
            estimator is trained on the resulting 2D array.

        2. **Sliding-window decoding**  
        - Triggered when `self.window` is set.  
        - The time dimension is segmented into overlapping (or non-overlapping) 
            windows using `self.window` as window length and `self.step` as stride.  
        - A separate estimator is trained for each window, enabling temporal 
            decoding dynamics.

        Parameters
        ----------
        X : ndarray, shape (n_trials, n_channels, n_time)
            Neural input data for training.

        y : ndarray, shape (n_trials,)
            Labels for each trial.

        Returns
        -------
        self : object
            The fitted decoder object.

        Notes
        -----
        - In sliding-window mode, `self.estimators_` becomes a list of classifiers 
        (one per window).
        - In spatiotemporal mode, `self.estimator` is trained once on the flattened input.
        - Metadata such as window boundaries, mode, and step size is stored in 
        `self.metadata`.
        '''
        if X.ndim != 3:
            raise ValueError(f"Input data X must be a 3D array of shape (observations (trials), channels/components, time).\nGot X.ndim={X.ndim}, shape: {X.shape}")

        if self.window is not None: # Sliding Window decoding
            self.step = 1 if self.step is None else self.step
            X_windows, window_slices = self._window_data(X, self.window, self.step)
            self.estimators_ = []
            for X_win in X_windows:
                X_win = rearrange(X_win, 'o c t -> o (c t)')
                clf = clone(self.estimator)
                clf.fit(X_win, y)
                self.estimators_.append(clf)


        else: # Windowed (spatiotemporal) decoding
            X_windows = None
            window_slices = None
            X = rearrange(X, 'o c t -> o (c t)')
            self.estimator.fit(X, y)

        self.metadata.update({
            "window": self.window,
            "step": self.step,
            "n_windows": len(X_windows) if X_windows is not None else 1,
            "window_slices": window_slices,
            # "estimator": [(name, est.__class__.__name__) for name, est in self.estimator.steps]
        })

        return self
    
    def predict(self, X):
        '''
        Predict labels for input neural data.

        Handles both decoding modes established during training:

        1. **Spatiotemporal decoding**
        - Returns a 1D array of predictions (n_trials,)
        - Uses the single trained estimator on flattened data.

        2. **Sliding-window decoding**
        - Returns a 2D array of shape (n_windows, n_trials)
        - Each row corresponds to predictions from one temporal window.

        Parameters
        ----------
        X : ndarray, shape (n_trials, n_channels, n_time)
            Neural data to classify.

        Returns
        -------
        preds : ndarray
            - Spatiotemporal mode: shape (n_trials,)
            - Sliding-window mode: shape (n_windows, n_trials)

        Raises
        ------
        ValueError
            If X does not have three dimensions.
        '''
        if X.ndim != 3:
            raise ValueError(f"Input data X must be a 3D array of shape (observations (trials), channels/components, time).\nGot X.ndim={X.ndim}, shape: {X.shape}")
        
        if self.metadata.get("mode") == "sliding_window":
            window = self.metadata.get("window")
            step = self.metadata.get("step")

            # Slice X into windows
            X_windows, _ = self._window_data(X, window, step)
            all_preds = []

            for X_win, clf in zip(X_windows, self.estimators_):
                X_win = rearrange(X_win, 'o c t -> o (c t)')
                preds = clf.predict(X_win)
                all_preds.append(preds)

            return np.array(all_preds)  # shape: n_windows x n_trials

        else:  # spatiotemporal decoding
            X_flat = rearrange(X, 'o c t -> o (c t)')
            preds = self.estimator.predict(X_flat)
            return preds  # shape: n_trials
            
    def score(self, X, y):
        '''
        Compute decoding accuracy.

        For spatiotemporal decoding:
            Returns a single accuracy score.

        For sliding-window decoding:
            Returns a 1D array of accuracies, one per time window.

        Parameters
        ----------
        X : ndarray, shape (n_trials, n_channels, n_time)
            Data to evaluate.

        y : ndarray, shape (n_trials,)
            True labels.

        Returns
        -------
        score : float or ndarray
            - float: spatiotemporal decoding accuracy
            - ndarray of shape (n_windows,): sliding-window accuracies
        '''
        from sklearn.metrics import accuracy_score
        preds = self.predict(X)

        if preds.ndim == 1:
            # Spatiotemporal mode
            return accuracy_score(y, preds)

        else:
            # Sliding-window mode: preds shape = (n_windows, n_trials)
            return np.array([accuracy_score(y, preds[i]) 
                            for i in range(preds.shape[0])])

    def _window_data(self, X, window_size, step_size):
        '''Slice a 3D neural dataset into overlapping or non-overlapping temporal windows.

        This helper function splits input data along the time axis into a series of 
        windows of specified length and step size. Each window retains the original 
        dimensions for epochs and components, producing a list of 3D arrays. 

        Parameters
        ----------
        X : ndarray, shape (n_epochs, n_components, n_time)
            Input neural data. `n_epochs` is the number of trials, 
            `n_components` is the number of channels or CCA components, 
            and `n_time` is the number of time points per trial.
        window_size : int
            Length of each window in samples (number of time points per window).
        step_size : int
            Step size in samples to move the window along the time axis.
            For non-overlapping windows, set `step_size == window_size`.

        Returns
        -------
        X_windowed : list of ndarray
            A list of 3D arrays, each of shape (n_epochs, n_components, window_size),
            corresponding to the slices of `X` along the time axis.

        Notes
        -----
        - The last few time points may be discarded if the total length is not an exact
        multiple of the step size.
        - This function does **not flatten** the windows; flattening should be done
        later if the windows are to be used as input to a 2D classifier.
        '''
            
        n_epochs, n_components, n_time = X.shape
        windows = range(0, n_time - window_size + 1, step_size)

        X_windowed = []
        slices = []
        for start in windows:
            end = start + window_size
            # X_win = X[:, :, start:end]
            X_windowed.append(X[:, :, start:end])
            slices.append((start, end))
        return X_windowed, slices
    
    def save_hdf5(self, filename=None):
        if filename is None:
            filename = self.save_path
        if filename is None:
            raise ValueError("No save path specified.")
        
        self.metadata['filename'] = os.path.basename(filename)
        
        os.makedirs(os.path.dirname(filename), exist_ok=True)

        with h5py.File(filename, 'w') as f:
            meta_grp = f.create_group('metadata')

            # Save each metadata item
            for key, val in self.metadata.items():
                if isinstance(val, (np.integer, np.int64, np.int32)):
                    meta_grp.attrs[key] = int(val)
                elif isinstance(val, (np.floating, np.float64, np.float32)):
                    meta_grp.attrs[key] = float(val)
                elif isinstance(val, (np.bool_, bool)):
                    meta_grp.attrs[key] = bool(val)
                elif isinstance(val, str):
                    meta_grp.attrs[key] = val
                else:
                    try:
                        meta_grp.create_dataset(key, data=np.array(val))
                    except:
                        print(f"Skipping metadata key {key}, unsupported type {type(val)}")
            
            for attr, val in self.__dict__.items():
                if attr == 'metadata':
                    continue
                try:
                    # --- STRING HANDLING ---
                    if isinstance(val, str):
                        dt = h5py.string_dtype('utf-8')
                        f.create_dataset(attr, data=val, dtype=dt)

                    # --- NUMERIC / ND ARRAY HANDLING ---
                    elif isinstance(val, np.ndarray):
                        # Encode string arrays properly
                        if val.dtype.kind in {"U", "S"}:
                            f.create_dataset(attr, data=val.astype("S"))
                        else:
                            f.create_dataset(attr, data=val)

                    # --- PYTHON LISTS ---
                    elif isinstance(val, list):
                        val = np.array(val)
                        f.create_dataset(attr, data=val)

                    # --- PYTHON SCALARS (float, int, bool) ---
                    elif isinstance(val, (float, int, np.integer, np.floating, bool)):
                        f.create_dataset(attr, data=val)
                    elif isinstance(val, (np.bool_, np.integer, np.floating)):
                        val = val.item()
                        f.attrs[attr] = json.dumps(val)
                    # --- FALLBACK: JSON-encode dictionaries, objects, etc ---
                    else:
                        f.attrs[attr] = json.dumps(val)

                except Exception as e:
                    print(f"[WARNING] Could not save attribute '{attr}': {e}")

        print(f"Saved to {filename} (HDF5)")


class WithinModalityDecoder(BaseDecoder):
    '''Decoder for within-modality neural data.
    Handles single-window or sliding window and cross validation'''

    def __init__(self,
                 estimator: Pipeline,
                 window=None,
                 step=None,
                 n_splits=10,
                 n_repeats=50,
                 n_jobs=-1,
                 save_path=None,
                 **kwargs):
        super().__init__(estimator, window, step, save_path, **kwargs)
        self.n_splits = n_splits
        self.n_jobs = n_jobs
        self.n_repeats = n_repeats

        self.metadata.update({
            "n_splits": self.n_splits,
            "n_repeats": self.n_repeats
        })

    def one_fold(self, X, y, tr, te):
        from sklearn.metrics import accuracy_score
        from decode_utils import sample_fold
        
        X_tr, X_te, y_tr, y_te = sample_fold(X, y, tr, te)
        # est = clone(self.estimator)

        super().fit(X_tr, y_tr)
        pred = super().predict(X_te)
        
        if self.metadata.get("mode") == "sliding_window":
            score = np.array([accuracy_score(y_te, pred[i]) 
                            for i in range(pred.shape[0])])
        else:
            score = accuracy_score(y_te, pred)

        return pred, y_te, score

    def run_cv(self, X, y, shuf=False):
        '''Fit the decoder using cross-validation.

        Parameters
        ----------
        X : ndarray, shape (n_trials, n_channels, n_time)
            Neural input data for training.

        y : ndarray, shape (n_trials,)
            Labels for each trial.

        Returns
        -------
        scores : list of float
            List of accuracy scores for each fold.
        '''
        
        from ieeg.calc.oversample import MinimumNaNSplit
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import accuracy_score
        from decode_utils import sample_fold
        
        X = np.asarray(X)
        y = np.asarray(y)

        # cv = MinimumNaNSplit(n_splits=self.n_splits, n_repeats=1)
        cv = StratifiedKFold(n_splits=10)
        splits = list(cv.split(X, y))
        preds = []
        y_trues = []
        fold_accs = []

        def one_fold(tr, te):
            
            X_tr, X_te, y_tr, y_te = sample_fold(X, y, tr, te)
            # est = clone(self.estimator)

            if shuf:
                y_tr = np.random.permutation(y_tr)

            BaseDecoder.fit(self, X_tr, y_tr)
            pred = BaseDecoder.predict(self, X_te)
            
            if self.metadata.get("mode") == "sliding_window":
                score = np.array([accuracy_score(y_te, pred[i]) 
                                for i in range(pred.shape[0])])
            else:
                score = accuracy_score(y_te, pred)

            return pred, y_te, score, self.metadata
        
        # Run cross-validation with progress bar
        results = Parallel(n_jobs=self.n_jobs)(
            delayed(one_fold)(tr, te) for tr, te in splits
        )
        # results = [one_fold(tr, te) for tr, te in tqdm(splits, desc="CV folds")]

        for pred, y_te, acc, metadata in results:
            preds.append(pred)
            y_trues.append(y_te)
            fold_accs.append(acc)

        try:
            self.preds_ = np.array(preds)
        except ValueError:
            self.preds_ = preds  # if preds are of different shapes (e.g. due to NaN folds), keep as list 
        try: 
            self.y_true_ = np.array(y_trues)
        except ValueError:
            self.y_true_ = y_trues  # if y_trues are of different shapes (e.g. due to NaN folds), keep as list
        
        self.fold_accs_ = np.array(fold_accs)
        self.metadata = metadata

        if self.metadata.get("mode") == "sliding_window":
            self.accuracy = np.mean(fold_accs, axis=0)  # mean accuracy per window
        else:
            self.accuracy = np.mean(fold_accs)

        return self.accuracy
    
    def run_iterations(self, X, y, store_key=None, **kwargs):
        preds_all = []
        ytrues_all = []
        fold_accs_all = []
        accs_all = []
        
        for i in tqdm(range(self.n_repeats), desc='Iterations'):
            self.estimator = clone(self.estimator)
            acc = self.run_cv(X, y, **kwargs)

            preds_all.append(self.preds_)
            ytrues_all.append(self.y_true_)
            fold_accs_all.append(self.fold_accs_)
            accs_all.append(acc)
        
        # store under dynamic keys
        if store_key is None:
            self.preds_iterations_ = np.array(preds_all)
            self.y_true_iterations_ = np.array(ytrues_all)
            self.fold_accs_iterations_ = np.array(fold_accs_all)
            self.accs_iterations_ = np.array(accs_all)
        else:
            setattr(self, f'preds_iterations_{store_key}', preds_all)
            setattr(self, f'y_true_iterations_{store_key}', ytrues_all)
            setattr(self, f'fold_accs_iterations_{store_key}', np.array(fold_accs_all))
            setattr(self, f'accs_iterations_{store_key}', np.array(accs_all))

        return np.nanmean(accs_all, axis=0)
    
    def run_sig(self, X, y):
        from decode_utils import time_perm_cluster_sig, gaussian_null_p
        accs_real = self.run_iterations(X, y, store_key='real')
        accs_baseline = self.run_iterations(X, y, shuf=True, store_key='baseline')
        if self.metadata.get("mode") == "sliding_window":
            get_sig = time_perm_cluster_sig
        else:
            get_sig = gaussian_null_p

        mask, p = get_sig(accs_real, self.accs_iterations_baseline)
        self.mask = mask
        self.p = p
        self.accs_real = accs_real
        return accs_real, mask, p
        
            
class CrossModalityDecoder(BaseDecoder):
    '''Decoder for cross-modality neural data.
    Handles single-window or sliding window and cross validation'''
    def __init__(self,
                 estimator: Pipeline,
                 cca=CCA(max_iter=1000),
                 window=None,
                 step=None,
                 n_splits=10,
                 n_repeats=50,
                 n_component=None,
                 n_jobs=-1,
                 save_path=None,
                 param_grid=None,
                 cv_grid=5,
                 grid_scoring='accuracy',
                 **kwargs):
        super().__init__(estimator, window, step, save_path, **kwargs)

        self.aligner_name = cca.__class__.__name__ if cca is not None else None ## COME BACK HERE AND ADD EXCEPTION FOR ZAC'S
        self.cca = cca
        self.n_splits = n_splits
        self.n_jobs = n_jobs
        self.n_repeats = n_repeats
        self.n_component = n_component
        self.param_grid = param_grid
        self.cv_grid = cv_grid
        self.grid_scoring = grid_scoring
        
        self.metadata.update({
            "aligner": self.aligner_name,
            "n_splits": self.n_splits,
            "n_repeats": self.n_repeats,
            "n_component": self.n_component,
            "param_grid": self.param_grid,
            "cv_grid": self.cv_grid,
            "grid_scoring": self.grid_scoring
        })

    def align(self, X1, y1, X2, y2):
        '''Align training and testing data using CCA or other aligner.
        
        X1 and X2 should hold all the data to be aligned (in CV, should be the alignment indices)
        y1 and y2 are the corresponding labels. They are not used directly in the alignment but y1 and y2
        must have the same labels for proper alignment.

        Both X1 and X2 should be of shape (n_trials, n_channels, n_time)
        '''
        if X1.ndim != 3:
            raise ValueError(f"Input data X1 must be a 3D array of shape (observations (trials), channels/components, time).\nGot X1.ndim={X1.ndim}, shape: {X1.shape}")
        if X2.ndim != 3:
            raise ValueError(f"Input data X2 must be a 3D array of shape (observations (trials), channels/components, time).\nGot X2.ndim={X2.ndim}, shape: {X2.shape}")
        if not np.array_equal(y1, y2):
            raise ValueError("Labels y1 and y2 must be the same for alignment.")
        
        if self.cca is None:
            return X1, X2  # No alignment needed

        o1, c1, t1 = X1.shape
        o2, c2, t2 = X2.shape

        # reshape to 2D for PCA - CCA (samples, features) where samples = observations * time
        X1_r = rearrange(X1, 'o c t -> (o t) c')
        X2_r = rearrange(X2, 'o c t -> (o t) c')

        # fit PCA separately on X1 and X2
        self.pca1 = PCA(n_components=0.8)
        self.pca2 = PCA(n_components=0.8)
        X1_pca = self.pca1.fit_transform(X1_r)
        X2_pca = self.pca2.fit_transform(X2_r)

        # if number of components is given, use that. If not, use min rank
        if self.n_component is None: # only need to check if it is None
            rank1 = np.linalg.matrix_rank(X1_pca)
            rank2 = np.linalg.matrix_rank(X2_pca)
            self.n_component = min(rank1, rank2)
        
        # Propagate back to self.metadata
        self.metadata['n_component'] = self.n_component
        
        # Configure Aligner
        self.cca.n_components = self.n_component

        # average trials per token for CCA (for stability)
        # TODO: make this optional
        # X1_pca_3d = rearrange(X1_pca, '(o t) c -> o c t', o=o1, t=t1)
        # X2_pca_3d = rearrange(X2_pca, '(o t) c -> o c t', o=o2, t=t2)
        
        # # should be (tokens, channels/components, time)
        # # for PN, should be (4, channels/components, time)
        # X1_pca_3d = self.avg_per_tokens(X1_pca_3d, y1)
        # X2_pca_3d = self.avg_per_tokens(X2_pca_3d, y2)
        
        # # flatten for CCA
        # X1_pca_2d = rearrange(X1_pca_3d, 'o c t -> (o t) c')
        # X2_pca_2d = rearrange(X2_pca_3d, 'o c t -> (o t) c')


        # Fit aligner
        self.cca.fit(X1_pca, X2_pca)
        
        return X1_pca, X2_pca # these are in the pca space that we aligned with CCA
    
    def transform(self, X1, X2):
        '''Transform data using the fitted aligner.
        
        Both X1 and X2 should be of shape (n_trials, n_channels, n_time)

        Requires both X1 and X2 to get the order correct
        '''
        if self.cca is None:
            return X1, X2  # No alignment needed

        o1, c1, t1 = X1.shape
        o2, c2, t2 = X2.shape

        # reshape to 2D for PCA - CCA (samples, features) where samples = observations * time
        X1_r = rearrange(X1, 'o c t -> (o t) c')
        X2_r = rearrange(X2, 'o c t -> (o t) c')

        X1_pca = self.pca1.transform(X1_r)
        X2_pca = self.pca2.transform(X2_r)

        # Transform data
        X1_aligned, X2_aligned = self.cca.transform(X1_pca, X2_pca)

        # Reshape back to original 3D shape
        X1_aligned = rearrange(X1_aligned, '(o t) c -> o c t', o=o1, t=t1)
        X2_aligned = rearrange(X2_aligned, '(o t) c -> o c t', o=o2, t=t2)

        return X1_aligned, X2_aligned # these are now Aligned

    def avg_per_tokens(self, X, y):
        '''Average the datasets per token
        '''
        tokens = np.unique(y)
        X_avg = []
        for tok in tokens:
            idx = np.where(y == tok)[0]
            X_tok = X[idx]
            avg = X_tok.mean(axis=0)
            X_avg.append(avg)
        
        # creates a new 'trial' axis at position 0
        # trial axis shoul be length of tokens
        X_avg = np.stack(X_avg, axis=0)
        return X_avg


    def fit_and_transform(self, X1, y1, X2, y2):
        '''Align and transform datasets
        '''
        self.align(X1, y1, X2, y2)
        X1_cca, X2_cca = self.transform(X1, X2)
        return X1_cca, X2_cca

    # def run_cv(self, X1, y1, X2, y2, shuf=False):
    #     '''Fit the decoder using cross-validation.

    #     Parameters
    #     ----------
    #     X1, X2 : ndarray, shape (n_trials, n_channels, n_time)
    #         Neural input data for training.

    #     y1, y2 : ndarray, shape (n_trials,)
    #         Labels for each trial.

    #     Returns
    #     -------
    #     scores : list of float
    #         List of accuracy scores for each fold.
    #     '''
    #     from ieeg.calc.oversample import MinimumNaNSplit
    #     from sklearn.metrics import accuracy_score
    #     from decode_utils import sample_fold, stratified_half_split, balance_datasets
    #     from sklearn.model_selection import StratifiedKFold

    #     X1, y1, X2, y2 = balance_datasets(X1, y1, X2, y2)

    #     # cv = MinimumNaNSplit(n_splits=self.n_splits, n_repeats=1)
    #     cv = StratifiedKFold(n_splits=self.n_splits)
    #     splits = list(cv.split(X1, y1))
    #     preds = []
    #     y_trues = []
    #     fold_accs = []
    #     best_params = []
        
    #     # Standard Scaling on each dataset
    #     scaler1 = StandardScaler()
    #     scaler2 = StandardScaler()
        
    #     X1_scaled = rearrange(X1, 'o c t -> o (c t)')
    #     X1_s = scaler1.fit_transform(X1_scaled)
    #     X2_scaled = rearrange(X2, 'o c t -> o (c t)')
    #     X2_s = scaler2.fit_transform(X2_scaled)

    #     X1 = rearrange(X1_s, 'o (c t) -> o c t', t = X1.shape[-1])
    #     X2 = rearrange(X2_s, 'o (c t) -> o c t', t=X2.shape[-1])

    #     def one_fold(tr, te):
    #         # split into training and testing
    #         X1_tr, X1_te, y1_tr, y1_te = sample_fold(X1, y1, tr, te)
    #         X2_tr, X2_te, y2_tr, y2_te = sample_fold(X2, y2, tr, te)

    #         # split training into align and train
    #         X1_align, y1_align, X1_tr_split, y1_tr_split = stratified_half_split(X1_tr, y1_tr)
    #         X2_align, y2_align, X2_tr_split, y2_tr_split = stratified_half_split(X2_tr, y2_tr)

    #         # Align with CCA
    #         self.cca = clone(self.cca) if self.cca is not None else None # reset alignment
    #         try:
    #             X1_pca, X2_pca = self.align(X1_align, y1_align, X2_align, y2_align)
    #         except np.linalg.LinAlgError:
    #             print(f"SVD failed, skipping fold")
    #             # return NaNs for this fold
    #             n_test = len(te)
    #             if self.metadata.get("mode") == "sliding_window":
    #                 nan_pred = np.full((self.metadata["n_windows"], n_test), np.nan)
    #                 nan_acc = np.full(self.metadata["n_windows"], np.nan)
    #             else:
    #                 nan_pred = np.full(n_test, np.nan)
    #                 nan_acc = np.nan

    #             nan_y = np.full(n_test, np.nan)

    #             return nan_pred, nan_y, nan_acc, self.metadata, {}

    #         # X1_pca, X2_pca = self.align(X1_align, y1_align, X2_align, y2_align)

    #         # Transform training and testing splits
    #         X1_tr_cca, _ = self.transform(X1_tr_split, X2_tr_split)
    #         _, X2_te_cca = self.transform(X1_te, X2_te)

    #         # if getting empirical baseline by shuffling labels:
    #         if shuf:
    #             y1_tr_split = np.random.permutation(y1_tr_split)

    #         # Adding grid search before fitting and predicting to find 
    #         # best parameters
    #         fold_best_params = None
    #         if self.param_grid is not None:
                
    #             grid = GridSearchCV(
    #                 estimator=self.estimator,
    #                 param_grid=self.param_grid,
    #                 cv=self.cv_grid,
    #                 scoring=self.grid_scoring,
    #                 n_jobs=self.n_jobs
    #             )
    #             X1_tr_grid = rearrange(X1_tr_cca, 'o c t -> o (c t)')
    #             grid.fit(X1_tr_grid, y1_tr_split)
    #             fold_best_params = grid.best_params_
    #             self.estimator = clone(grid.best_estimator_)

    #         # Use BaseDecoder's fit and predict to handle sliding window
    #         BaseDecoder.fit(self, X1_tr_cca, y1_tr_split)
    #         pred = BaseDecoder.predict(self, X2_te_cca)

    #         # get scores
    #         if self.metadata.get("mode") == "sliding_window":
    #             score = np.array([accuracy_score(y2_te, pred[i]) 
    #                             for i in range(pred.shape[0])])
    #         else:
    #             score = accuracy_score(y2_te, pred)
            
    #         return pred, y2_te, score, self.metadata, fold_best_params

    #     # Run cross-validation with progress bar
    #     results = Parallel(n_jobs=self.n_jobs)(
    #         delayed(one_fold)(tr, te) for tr, te in splits
    #     )
    #     # results = [one_fold(tr, te) for tr, te in tqdm(splits, desc="CV folds")]

    #     results = [r for r in results if r is not None]

    #     for pred, y_te, acc, metadata, fold_best_params in results:
    #         preds.append(pred)
    #         y_trues.append(y_te)
    #         fold_accs.append(acc)
    #         best_params.append(fold_best_params)
        
    #     if not results:
    #         raise RuntimeError("All CV folds failed.")

    #     self.preds_ = np.array(preds)
    #     self.y_true_ = np.array(y_trues)
    #     self.fold_accs_ = np.array(fold_accs)
    #     self.metadata = metadata
    #     self.metadata['best_params'] = best_params

    #     if self.metadata.get("mode") == "sliding_window":
    #         self.accuracy = np.mean(fold_accs, axis=0)  # mean accuracy per window
    #     else:
    #         self.accuracy = np.mean(fold_accs)

    #     return self.accuracy
    def run_cv(self, X1, y1, X2, y2, shuf=False):
        from sklearn.metrics import accuracy_score
        from decode_utils import sample_fold, stratified_half_split, balance_datasets
        from sklearn.model_selection import StratifiedKFold

        X1, y1, X2, y2 = balance_datasets(X1, y1, X2, y2)
        cv = StratifiedKFold(n_splits=self.n_splits, shuffle=True)
        splits = list(cv.split(X1, y1))
        preds, y_trues, fold_accs, best_params = [], [], [], []

        # def one_fold(tr, te):
        #     # split into train and test
        #     X1_tr, X1_te, y1_tr, y1_te = sample_fold(X1, y1, tr, te)
        #     X2_tr, X2_te, y2_tr, y2_te = sample_fold(X2, y2, tr, te)

        #     # ── 1. Scale per modality, fit on train only ──────────────────
        #     scaler1, scaler2 = StandardScaler(), StandardScaler()
        #     X1_tr_f = scaler1.fit_transform(rearrange(X1_tr, 'o c t -> (o t) c'))
        #     X1_te_f = scaler1.transform(rearrange(X1_te,    'o c t -> (o t) c'))
        #     X2_tr_f = scaler2.fit_transform(rearrange(X2_tr, 'o c t -> (o t) c'))
        #     X2_te_f = scaler2.transform(rearrange(X2_te,    'o c t -> (o t) c'))

        #     n_t = X1_tr.shape[-1]
        #     X1_tr = rearrange(X1_tr_f, '(o t) c -> o c t', t=n_t)
        #     X1_te = rearrange(X1_te_f, '(o t) c -> o c t', t=n_t)
        #     X2_tr = rearrange(X2_tr_f, '(o t) c -> o c t', t=X2_tr.shape[-1])
        #     X2_te = rearrange(X2_te_f, '(o t) c -> o c t', t=X2_te.shape[-1])

        #     # ── 2. Three-way split: align / train / test ──────────────────
        #     X1_align, y1_align, X1_tr_split, y1_tr_split = stratified_half_split(X1_tr, y1_tr)
        #     X2_align, y2_align, X2_tr_split, y2_tr_split = stratified_half_split(X2_tr, y2_tr)

        #     # ── 3. Shuffle BEFORE alignment if getting baseline ───────────
        #     if shuf:
        #         y1_align    = np.random.permutation(y1_align)
        #         y1_tr_split = np.random.permutation(y1_tr_split)

        #     # ── 4. PCA with hard cap before CCA ───────────────────────────
        #     # Rule: n_pca << n_align_trials to prevent CCA overfitting
        #     n_align = X1_align.shape[0]
        #     n_pca = min(5, n_align // 5)  # very conservative
        #     n_cca = max(1, n_pca - 1)

        #     self.pca1 = PCA(n_components=n_pca)
        #     self.pca2 = PCA(n_components=n_pca)

        #     X1_align_f = self.pca1.fit_transform(rearrange(X1_align, 'o c t -> (o t) c'))
        #     X2_align_f = self.pca2.fit_transform(rearrange(X2_align, 'o c t -> (o t) c'))

        #     # ── 5. Fit CCA on alignment data ──────────────────────────────
        #     self.cca = clone(self.cca) if self.cca is not None else None
        #     self.cca.n_components = n_cca
        #     try:
        #         self.cca.fit(X1_align_f, X2_align_f)
        #     except np.linalg.LinAlgError:
        #         print("SVD failed, skipping fold")
        #         n_test = len(te)
        #         nan_pred = np.full(n_test, np.nan)
        #         return nan_pred, np.full(n_test, np.nan), np.nan, self.metadata, {}

        #     # ── 6. Transform train and test splits ────────────────────────
        #     X1_tr_cca, _ = self.transform(X1_tr_split, X2_tr_split)
        #     _, X2_te_cca = self.transform(X1_te, X2_te)

        #     # ── 7. Fit and predict ────────────────────────────────────────
        #     BaseDecoder.fit(self, X1_tr_cca, y1_tr_split)
        #     pred = BaseDecoder.predict(self, X2_te_cca)

        #     if self.metadata.get("mode") == "sliding_window":
        #         score = np.array([accuracy_score(y2_te, pred[i])
        #                         for i in range(pred.shape[0])])
        #     else:
        #         score = accuracy_score(y2_te, pred)

        #     return pred, y2_te, score, self.metadata, None
        def one_fold(tr, te):
            # split into train and test
            X1_tr, X1_te, y1_tr, y1_te = sample_fold(X1, y1, tr, te)
            X2_tr, X2_te, y2_tr, y2_te = sample_fold(X2, y2, tr, te)

            # ── 1. Scale per modality, fit on train only ──────────────────
            scaler1, scaler2 = StandardScaler(), StandardScaler()
            X1_tr_f = scaler1.fit_transform(rearrange(X1_tr, 'o c t -> (o t) c'))
            X1_te_f = scaler1.transform(rearrange(X1_te,    'o c t -> (o t) c'))
            X2_tr_f = scaler2.fit_transform(rearrange(X2_tr, 'o c t -> (o t) c'))
            X2_te_f = scaler2.transform(rearrange(X2_te,    'o c t -> (o t) c'))

            n_t = X1_tr.shape[-1]
            X1_tr = rearrange(X1_tr_f, '(o t) c -> o c t', t=n_t)
            X1_te = rearrange(X1_te_f, '(o t) c -> o c t', t=n_t)
            X2_tr = rearrange(X2_tr_f, '(o t) c -> o c t', t=X2_tr.shape[-1])
            X2_te = rearrange(X2_te_f, '(o t) c -> o c t', t=X2_te.shape[-1])

            # ── 2. Shuffle BEFORE alignment if getting baseline ───────────
            if shuf:
                y1_tr = np.random.permutation(y1_tr)

            # ── 3. PCA with hard cap before CCA ───────────────────────────
            n_align = X1_tr.shape[0]
            n_pca = min(5, n_align // 5)
            n_cca = max(1, n_pca - 1)

            self.pca1 = PCA(n_components=n_pca)
            self.pca2 = PCA(n_components=n_pca)

            X1_tr_pca = self.pca1.fit_transform(rearrange(X1_tr, 'o c t -> (o t) c'))
            X2_tr_pca = self.pca2.fit_transform(rearrange(X2_tr, 'o c t -> (o t) c'))

            # ── 4. Fit CCA on all training data ───────────────────────────
            self.cca = clone(self.cca) if self.cca is not None else None
            self.cca.n_components = n_cca
            try:
                self.cca.fit(X1_tr_pca, X2_tr_pca)
            except np.linalg.LinAlgError:
                print("SVD failed, skipping fold")
                n_test = len(te)
                nan_pred = np.full(n_test, np.nan)
                return nan_pred, np.full(n_test, np.nan), np.nan, self.metadata, {}

            # ── 5. Transform train and test ───────────────────────────────
            X1_tr_cca, _ = self.transform(X1_tr, X2_tr)
            _, X2_te_cca = self.transform(X1_te, X2_te)

            # ── 6. Fit and predict ────────────────────────────────────────
            BaseDecoder.fit(self, X1_tr_cca, y1_tr)
            pred = BaseDecoder.predict(self, X2_te_cca)

            if self.metadata.get("mode") == "sliding_window":
                score = np.array([accuracy_score(y2_te, pred[i])
                                for i in range(pred.shape[0])])
            else:
                score = accuracy_score(y2_te, pred)

            return pred, y2_te, score, self.metadata, None

        results = [one_fold(tr, te) for tr, te in tqdm(splits, desc="CV folds")]
        results = [r for r in results if r is not None]

        for pred, y_te, acc, metadata, fp in results:
            preds.append(pred)
            y_trues.append(y_te)
            fold_accs.append(acc)
            best_params.append(fp)

        if not results:
            raise RuntimeError("All CV folds failed.")

        self.preds_      = np.array(preds)
        self.y_true_     = np.array(y_trues)
        self.fold_accs_  = np.array(fold_accs)
        self.metadata    = metadata
        self.metadata['best_params'] = best_params
        self.accuracy    = (np.mean(fold_accs, axis=0)
                            if self.metadata.get("mode") == "sliding_window"
                            else np.mean(fold_accs))
        return self.accuracy
    
    def run_iterations(self, X1, y1, X2, y2, store_key=None, **kwargs):
        preds_all = []
        ytrues_all = []
        fold_accs_all = []
        accs_all = []        
        
        for i in tqdm(range(self.n_repeats), desc='Iterations'):
            self.estimator = clone(self.estimator)
            self.cca = clone(self.cca) if self.cca is not None else None
            acc = self.run_cv(X1, y1, X2, y2, **kwargs)

            preds_all.append(self.preds_)
            ytrues_all.append(self.y_true_)
            fold_accs_all.append(self.fold_accs_)
            accs_all.append(acc)
            # print(f"Iteration {i + 1}: {acc:.3f}")
        
        # store under dynamic keys
        if store_key is None:
            self.preds_iterations_ = np.array(preds_all)
            self.y_true_iterations_ = np.array(ytrues_all)
            self.fold_accs_iterations_ = np.array(fold_accs_all)
            self.accs_iterations_ = np.array(accs_all)
        else:
            setattr(self, f'preds_iterations_{store_key}', np.array(preds_all))
            setattr(self, f'y_true_iterations_{store_key}', np.array(ytrues_all))
            setattr(self, f'fold_accs_iterations_{store_key}', np.array(fold_accs_all))
            setattr(self, f'accs_iterations_{store_key}', np.array(accs_all))

        return np.mean(accs_all, axis=0)
    
    def run_sig(self, X1, y1, X2, y2):
        from decode_utils import time_perm_cluster_sig, gaussian_null_p
        accs_real = self.run_iterations(X1, y1, X2, y2, store_key='real')
        accs_baseline = self.run_iterations(X1, y1, X2, y2, shuf=True, store_key='baseline')

        if self.metadata.get("mode") == "sliding_window":
            get_sig = time_perm_cluster_sig
        else:
            get_sig = gaussian_null_p

        mask, p = get_sig(accs_real, self.accs_iterations_baseline)
        self.mask = mask
        self.p = p
        self.accs_real = accs_real

        return accs_real, mask, p
    

class CrossModalityNoAlignment(BaseDecoder):
    '''Decoder for cross-modality neural data without alignment.
    Handles single-window or sliding window and cross validation'''
    def __init__(self,
                 estimator: Pipeline,
                 window=None,
                 step=None,
                 n_splits=10,
                 n_repeats=50,
                 n_jobs=-1,
                 save_path=None,
                 **kwargs):
        super().__init__(estimator, window, step, save_path, **kwargs)

        self.n_splits = n_splits
        self.n_jobs = n_jobs
        self.n_repeats = n_repeats
        
        self.metadata.update({
            "n_splits": self.n_splits,
            "n_repeats": self.n_repeats
        })

    def run_cv(self, X1, y1, X2, y2, shuf=False):
        '''Fit the decoder using cross-validation.'''
        from ieeg.calc.oversample import MinimumNaNSplit
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import accuracy_score
        from decode_utils import sample_fold, balance_datasets
        
        X1, y1, X2, y2 = balance_datasets(X1, y1, X2, y2)

        # cv = MinimumNaNSplit(n_splits=self.n_splits, n_repeats=1)
        cv = StratifiedKFold(n_splits=self.n_splits)
        splits = list(cv.split(X1, y1))
        preds = []
        y_trues = []
        fold_accs = []

        def one_fold(tr, te):
            # split into training and testing
            X1_tr, X1_te, y1_tr, y1_te = sample_fold(X1, y1, tr, te)
            X2_tr, X2_te, y2_tr, y2_te = sample_fold(X2, y2, tr, te)

            scaler1 = StandardScaler()
            scaler2 = StandardScaler()

            shape1_tr = X1_tr.shape
            shape1_te = X1_te.shape
            shape2_te = X2_te.shape

            X1_tr = scaler1.fit_transform(
                rearrange(X1_tr, 'o c t -> o (c t)')
            ).reshape(shape1_tr)
            X1_te = scaler1.transform(
                rearrange(X1_te, 'o c t -> o (c t)')
            ).reshape(shape1_te)
            X2_tr = scaler2.fit_transform(        # fit on X2 training...
                rearrange(X2_tr, 'o c t -> o (c t)')
            )  # discard X2_tr scaled values
            X2_te = scaler2.transform(            # ...apply to X2 test
                rearrange(X2_te, 'o c t -> o (c t)')
            ).reshape(shape2_te)

            # if getting empirical baseline by shuffling labels:
            if shuf:
                y1_tr = np.random.permutation(y1_tr)

            # Use BaseDecoder's fit and predict to handle sliding window
            BaseDecoder.fit(self, X1_tr, y1_tr)
            pred = BaseDecoder.predict(self, X2_te)

            # get scores
            if self.metadata.get("mode") == "sliding_window":
                score = np.array([accuracy_score(y2_te, pred[i]) 
                                for i in range(pred.shape[0])])
            else:
                score = accuracy_score(y2_te, pred)

            return pred, y2_te, score, self.metadata
        
        # Run cross-validation with progress bar
        # results = Parallel(n_jobs=self.n_jobs)(
        #     delayed(one_fold)(tr, te) for tr, te in splits )
        results = [one_fold(tr, te) for tr, te in tqdm(splits, desc="CV folds")]
        
        for pred, y_te, acc, metadata in results:
            preds.append(pred)
            y_trues.append(y_te)
            fold_accs.append(acc)

        try:
            self.preds_ = np.array(preds)
        except ValueError:
            self.preds_ = preds  # if preds are of different shapes (e.g. due to NaN folds), keep as list   
        
        try: 
            self.y_true_ = np.array(y_trues)
        except ValueError:
            self.y_true_ = y_trues  # if y_trues are of different shapes (e.g. due to NaN folds), keep as list
        
        # self.preds_ = preds
        # self.y_true_ = y_trues
        self.fold_accs_ = np.array(fold_accs)
        self.metadata = metadata

        if self.metadata.get("mode") == "sliding_window":
            self.accuracy = np.mean(fold_accs, axis=0)  # mean accuracy per window
        else:
            self.accuracy = np.mean(fold_accs)
        return self.accuracy
    
    def run_iterations(self, X1, y1, X2, y2, store_key=None, **kwargs):
        preds_all = []
        ytrues_all = []
        fold_accs_all = []
        accs_all = []        
        
        for i in tqdm(range(self.n_repeats), desc='Iterations'):
            self.estimator = clone(self.estimator)
            acc = self.run_cv(X1, y1, X2, y2, **kwargs)

            preds_all.append(self.preds_)
            ytrues_all.append(self.y_true_)
            fold_accs_all.append(self.fold_accs_)
            accs_all.append(acc)
            
        # store under dynamic keys
        if store_key is None:
            self.preds_iterations_ = np.array(preds_all)
            self.y_true_iterations_ = np.array(ytrues_all)
            self.fold_accs_iterations_ = np.array(fold_accs_all)
            self.accs_iterations_ = np.array(accs_all)
        else:
            try: 
                setattr(self, f'preds_iterations_{store_key}', np.array(preds_all))
                setattr(self, f'y_true_iterations_{store_key}', np.array(ytrues_all))
                setattr(self, f'fold_accs_iterations_{store_key}', np.array(fold_accs_all))
                setattr(self, f'accs_iterations_{store_key}', np.array(accs_all))
            except ValueError:
                setattr(self, f'preds_iterations_{store_key}', preds_all)  # if preds are of different shapes (e.g. due to NaN folds), keep as list
                setattr(self, f'y_true_iterations_{store_key}', ytrues_all)  # if y_trues are of different shapes (e.g. due to NaN folds), keep as list
                setattr(self, f'fold_accs_iterations_{store_key}', np.array(fold_accs_all))
                setattr(self, f'accs_iterations_{store_key}', np.array(accs_all))

        return np.nanmean(accs_all, axis=0) 

    def run_sig(self, X1, y1, X2, y2):
        from decode_utils import time_perm_cluster_sig, gaussian_null_p
        accs_real = self.run_iterations(X1, y1, X2, y2, store_key='real')
        accs_baseline = self.run_iterations(X1, y1, X2, y2, shuf=True, store_key='baseline')

        if self.metadata.get("mode") == "sliding_window":
            get_sig = time_perm_cluster_sig
        else:
            get_sig = gaussian_null_p

        mask, p = get_sig(accs_real, self.accs_iterations_baseline)
        self.mask = mask
        self.p = p
        self.accs_real = accs_real

        return accs_real, mask, p


if __name__ == "__main__":
    from sklearn.svm import SVC
    from decode_utils import load_roi_data, sample_fold, plot_data, plot_sw, plot_cm, plot_sw_acc_baseline
    from ieeg.calc.oversample import MinimumNaNSplit
    from sklearn.cross_decomposition import CCA
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler


    root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'
    # X, y = load_roi_data(root, 'sensory_sound', 'stim_sound_LS', tmin=0, tmax=1, use_musc=False)
    
    # BaseDecoder usage and testing
    '''
    cv = MinimumNaNSplit(n_splits=10, n_repeats=1)
    splits = list(cv.split(X, y))
    tr, te = splits[0]

    X_tr, X_te, y_tr, y_te = sample_fold(X, y, tr, te)
    
    # times = np.linspace(-1, 1, X_tr.shape[-1])
    # plot_data(X_tr, y_tr, times)
    # plot_data(X_te, y_te, times)
    
    svm = make_pipeline(SVC(kernel='linear'))
    decoder = BaseDecoder(estimator=svm, window=1, step=1)
    decoder.fit(X_tr, y_tr)
    # preds = decoder.predict(X_te)
    scores = decoder.score(X_te, y_te)
    print("Scores:", scores)

    # plot_sw(preds, y_te, decoder.metadata['window_slices'])
    # plot_cm(preds, y_te)
    '''

    # WithinModalityDecoder usage and testing
    '''
    svm = make_pipeline(SVC(kernel='linear'))
    decoder = WithinModalityDecoder(estimator=svm, n_repeats=3, window=10, step=1)
    accs_real, accs_baseline = decoder.run_sig(X, y)
    plot_sw_acc_baseline(decoder.accs_iterations_real, decoder.accs_iterations_baseline, decoder.metadata['window_slices'])
    # print("Iterations accuracy:", acc)
    # decoder.save_hdf5(os.path.join(root, 'derivatives', 'decoding', 'test.h5'))
    
    # Iterating to get distribution of accuracies
    # accs_all = []
    # for i in range(50):
    #     svm = make_pipeline(SVC(kernel='linear'))
    #     decoder = WithinModalityDecoder(estimator=svm)
    #     acc = decoder.cv_fit(X, y)
    #     accs_all.append(acc)
    #     print(f"Iteration {i+1}: {acc:.3f}")
    # print(f"Mean accuracy: {np.mean(accs_all):.3f} ± {np.std(accs_all):.3f}")
    '''

    # CrossModalityDecoder usage and testing
    X1, y1 = load_roi_data(root, 'SM_common_AIT', 'stim_sound_LS', tmin=-2, tmax=1.5, use_suff='v2')
    X2, y2 = load_roi_data(root, 'SM_common_AIT', 'stim_image_LS', tmin=-2, tmax=1.5, use_suff='v2')

    svm = make_pipeline(
        # PCA(n_components=0.5),
        SVC(kernel='linear')
        )

    # decoder = CrossModalityDecoder(estimator=svm, n_repeats=1)#, window=10, step=1)
    decoder = CrossModalityNoAlignment(
        estimator=svm,
        n_repeats=10,
    )
    acc = decoder.run_iterations(X1, y1, X2, y2)
    acc = decoder.run_cv(X1, y1, X2, y2)
    acc = decoder.run_iterations(X1, y1, X2, y2)
    accs_real = decoder.run_iterations(X1, y1, X2, y2)
    decoder.save_hdf5(os.path.join(root, 'derivatives', 'decoding', 'test.h5'))
    print(acc)


    # decoder = CrossModality(estimator=svm, 
    #                                    n_repeats=1)
    # acc = decoder.run_iterations(X1, y1, X2, y2)


    # Significance testing
    # accs_real, mask, p = decoder.run_sig(X1, y1, X2, y2)
    # print(accs_real)
    # print(accs_baseline)
    # plot_sw_acc_baseline(decoder.accs_iterations_real, decoder.accs_iterations_baseline, decoder.metadata['window_slices'])
    print('Start Testing')