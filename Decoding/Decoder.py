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
            "estimator": [(name, est.__class__.__name__) for name, est in self.estimator.steps]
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
            f.attrs['metadata'] = json.dumps(self.metadata)
            
            for attr in ['preds_', 'y_true_', 'fold_accs_', 'accs_iterations_', 'accs_all', 'accuracy']:
                val = getattr(self, attr, None)
                if val is not None:
                    # If it's a 1D array of strings
                    if isinstance(val, np.ndarray) and val.dtype.kind in {'U','S'}:
                        f.create_dataset(attr, data=np.array(val, dtype='S'))  # fixed-length bytes
                    # If it's a scalar string
                    elif isinstance(val, str):
                        dt = h5py.string_dtype(encoding='utf-8')
                        f.create_dataset(attr, data=val, dtype=dt)
                    # If numeric array
                    else:
                        f.create_dataset(attr, data=val)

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

    def run_cv(self, X, y):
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
        from sklearn.metrics import accuracy_score
        from decode_utils import sample_fold
        
        X = np.asarray(X)
        y = np.asarray(y)

        cv = MinimumNaNSplit(n_splits=self.n_splits, n_repeats=1)
        splits = list(cv.split(X, y))
        preds = []
        y_trues = []
        fold_accs = []

        def one_fold(tr, te):
            
            X_tr, X_te, y_tr, y_te = sample_fold(X, y, tr, te)
            # est = clone(self.estimator)

            BaseDecoder.fit(self, X_tr, y_tr)
            pred = BaseDecoder.predict(self, X_te)
            
            if self.metadata.get("mode") == "sliding_window":
                score = np.array([accuracy_score(y_te, pred[i]) 
                                for i in range(pred.shape[0])])
            else:
                score = accuracy_score(y_te, pred)

            return pred, y_te, score
        
        # Run cross-validation with progress bar
        # results = Parallel(n_jobs=self.n_jobs)(
        #     delayed(one_fold)(tr, te) for tr, te in tqdm(splits, desc="CV folds")
        # )
        results = [one_fold(tr, te) for tr, te in tqdm(splits, desc="CV folds")]

        for pred, y_te, acc in results:
            preds.append(pred)
            y_trues.append(y_te)
            fold_accs.append(acc)

        self.preds_ = np.array(preds)
        self.y_true_ = np.array(y_trues)
        self.fold_accs_ = np.array(fold_accs)

        if self.metadata.get("mode") == "sliding_window":
            self.accuracy = np.mean(fold_accs, axis=0)  # mean accuracy per window
        else:
            self.accuracy = np.mean(fold_accs)

        return self.accuracy
    
    def run_iterations(self, X, y):
        accs_all = []
        for i in range(self.n_repeats):
            self.estimator = clone(self.estimator)
            acc = self.run_cv(X, y)
            accs_all.append(acc)
        
        self.accs_iterations_ = np.array(accs_all)
        self.accs_all = np.mean(self.accs_iterations_, axis=0)
        return self.accs_all
        
            
class CrossModalityDecoder(BaseDecoder):
    '''Decoder for cross-modality neural data.
    Handles single-window or sliding window and cross validation'''
    
    def __init__(self,
                 estimator: Pipeline,
                 aligner=None, # CCA object - Zac's or sklearn's
                 window=None,
                 step=None,
                 n_splits=10,
                 n_repeats=50,
                 n_component=None,
                 n_jobs=-1,
                 save_path=None,
                 **kwargs):
        super().__init__(estimator, window, step, save_path, **kwargs)

        self.aligner_name = aligner.__class__.__name__ if aligner is not None else None ## COME BACK HERE AND ADD EXCEPTION FOR ZAC'S
        self.aligner = aligner
        self.n_splits = n_splits
        self.n_jobs = n_jobs
        self.n_repeats = n_repeats
        self.n_component = n_component
        
        self.metadata.update({
            "aligner": self.aligner_name,
            "n_splits": self.n_splits,
            "n_repeats": self.n_repeats,
            "n_component": self.n_component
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
        
        if self.aligner is None:
            return X1, X2  # No alignment needed

        o1, c1, t1 = X1.shape
        o2, c2, t2 = X2.shape

        # reshape to 2D for CCA (samples, features) where samples = observations * time
        X1_r = rearrange(X1, 'o c t -> (o t) c')
        X2_r = rearrange(X2, 'o c t -> (o t) c')

        # if number of components is given, use that. If not, use min rank
        if self.n_component is None: # only need to check if it is None
            rank1 =np.linalg.matrix_rank(X1_r)
            rank2 = np.linalg.matrix_rank(X2_r)
            self.n_component = min(rank1, rank2)
        
        # Propagate back to self.metadata
        self.metadata['n_component'] = self.n_component
        
        # Configure Aligner
        self.aligner.n_components = self.n_component

        # Fit aligner
        self.aligner.fit(X1_r, X2_r)
        
        return X1, X2 # these are not transformed at all, just fitted
    
    def transform(self, X1, X2):
        '''Transform data using the fitted aligner.
        
        Both X1 and X2 should be of shape (n_trials, n_channels, n_time)

        Requires both X1 and X2 to get the order correct
        '''
        if self.aligner is None:
            return X1, X2  # No alignment needed

        o1, c1, t1 = X1.shape
        o2, c2, t2 = X2.shape

        # reshape to 2D for CCA (samples, features) where samples = observations * time
        X1_r = rearrange(X1, 'o c t -> (o t) c')
        X2_r = rearrange(X2, 'o c t -> (o t) c')

        # Transform data
        X1_aligned, X2_aligned = self.aligner.transform(X1_r, X2_r)

        # Reshape back to original 3D shape
        X1_aligned = rearrange(X1_aligned, '(o t) c -> o c t', o=o1, t=t1)
        X2_aligned = rearrange(X2_aligned, '(o t) c -> o c t', o=o2, t=t2)

        return X1_aligned, X2_aligned # these are now Aligned

    def fit_and_transform(self, X1, y1, X2, y2):
        '''Align and transform datasets
        '''
        self.align(X1, y1, X2, y2)
        X1_cca, X2_cca = self.transform(X1, X2)
        return X1_cca, X2_cca

    def run_cv(self, X1, y1, X2, y2):
        '''Fit the decoder using cross-validation.

        Parameters
        ----------
        X1, X2 : ndarray, shape (n_trials, n_channels, n_time)
            Neural input data for training.

        y1, y2 : ndarray, shape (n_trials,)
            Labels for each trial.

        Returns
        -------
        scores : list of float
            List of accuracy scores for each fold.
        '''
        from ieeg.calc.oversample import MinimumNaNSplit
        from sklearn.metrics import accuracy_score
        from decode_utils import sample_fold, stratified_half_split

        cv = MinimumNaNSplit(n_splits=self.n_splits, n_repeats=1)
        splits = list(cv.split(X1, y1))
        preds = []
        y_trues = []
        fold_accs = []

        def one_fold(tr, te):
            # split into training and testing
            X1_tr, X1_te, y1_tr, y1_te = sample_fold(X1, y1, tr, te)
            X2_tr, X2_te, y2_tr, y2_te = sample_fold(X2, y2, tr, te)

            # split training into align and train
            X1_align, y1_align, X1_tr_split, y1_tr_split = stratified_half_split(X1_tr, y1_tr)
            X2_align, y2_align, X2_tr_split, y2_tr_split = stratified_half_split(X2_tr, y2_tr)

            # Align with CCA
            self.aligner = clone(self.aligner) if self.aligner is not None else None # reset alignment
            self.align(X1_align, y1_align, X2_align, y2_align)

            # Transform training and testing splits
            X1_tr_cca, _ = self.transform(X1_tr_split, X2_tr_split)
            _, X2_te_cca = self.transform(X1_te, X2_te)

            # Use BaseDecoder's fit and predict to handle sliding window
            BaseDecoder.fit(self, X1_tr_cca, y1_tr_split)
            pred = BaseDecoder.predict(self, X2_te_cca)

            # get scores
            if self.metadata.get("mode") == "sliding_window":
                score = np.array([accuracy_score(y2_te, pred[i]) 
                                for i in range(pred.shape[0])])
            else:
                score = accuracy_score(y2_te, pred)
            
            return pred, y2_te, score

        # Run cross-validation with progress bar
        results = Parallel(n_jobs=self.n_jobs)(
            delayed(one_fold)(tr, te) for tr, te in tqdm(splits, desc="CV folds")
        )
        # results = [one_fold(tr, te) for tr, te in tqdm(splits, desc="CV folds")]

        for pred, y_te, acc in results:
            preds.append(pred)
            y_trues.append(y_te)
            fold_accs.append(acc)

        self.preds_ = np.array(preds)
        self.y_true_ = np.array(y_trues)
        self.fold_accs_ = np.array(fold_accs)

        if self.metadata.get("mode") == "sliding_window":
            self.accuracy = np.mean(fold_accs, axis=0)  # mean accuracy per window
        else:
            self.accuracy = np.mean(fold_accs)

        return self.accuracy



if __name__ == "__main__":
    from sklearn.svm import SVC
    from decode_utils import load_roi_data, sample_fold, plot_data, plot_sw, plot_cm
    from ieeg.calc.oversample import MinimumNaNSplit
    from sklearn.cross_decomposition import CCA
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
    decoder = WithinModalityDecoder(estimator=svm, n_repeats=5, window=10, step=1)
    acc = decoder.run_iterations(X, y)
    print("Iterations accuracy:", acc)
    decoder.save_hdf5(os.path.join(root, 'derivatives', 'decoding', 'test.h5'))
    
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

    X1, y1 = load_roi_data(root, 'sensory_sound', 'stim_sound_LS', tmin=0, tmax=1, use_musc=False)
    X2, y2 = load_roi_data(root, 'sensory_image', 'stim_image_LS', tmin=0, tmax=1, use_musc=False)
    svm = make_pipeline(SVC(kernel='linear'))
    cca = CCA()
    decoder = CrossModalityDecoder(estimator=svm, aligner=cca, n_repeats=5, window=10, step=1)
    acc = decoder.run_cv(X1, y1, X2, y2)
    print(acc)
