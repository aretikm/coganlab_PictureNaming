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
        self.metadata = {}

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
            mode = 'sliding_window'
            self.step = 1 if self.step is None else self.step
            X_windows, window_slices = self._window_data(X, self.window, self.step)
            self.estimators_ = []
            for X_win in X_windows:
                X_win = rearrange(X_win, 'o c t -> o (c t)')
                clf = clone(self.estimator)
                clf.fit(X_win, y)
                self.estimators_.append(clf)


        else: # Windowed (spatiotemporal) decoding
            mode = 'spatiotemporal'
            X_windows = None
            window_slices = None
            X = rearrange(X, 'o c t -> o (c t)')
            self.estimator.fit(X, y)

        self.metadata.update({
            "mode": mode,
            "window": self.window,
            "step": self.step,
            "n_windows": len(X_windows) if X_windows is not None else 1,
            "window_slices": window_slices,
            "estimator": self.estimator.steps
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
    

if __name__ == "__main__":
    from sklearn.svm import SVC
    from decode_utils import load_roi_data, sample_fold, plot_data, plot_sw, plot_cm
    from ieeg.calc.oversample import MinimumNaNSplit
    root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'
    X, y = load_roi_data(root, 'sound_SM_AV', 'stim_sound_LS', tmin=0, tmax=1, use_musc=False)
    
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