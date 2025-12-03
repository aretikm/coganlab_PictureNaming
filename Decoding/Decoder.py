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

        if X.ndim != 3:
            raise ValueError(f"Input data X must be a 3D array of shape (observations (trials), channels/components, time).\nGot X.ndim={X.ndim}, shape: {X.shape}")

        if self.window is not None: # Sliding Window decoding
            mode = 'sliding_window'
            self.step = 10 if self.step is None else self.step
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
            "estimator": self.estimator.__class__.__name__
        })

        return self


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
    from data_loader import load_roi_data
    root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'
    X, y = load_roi_data(root, 'sound_SM_AV', 'stim_sound_LS', tmin=0, tmax=1, use_musc=False)
    print(X.shape)


    svm = make_pipeline(SVC(kernel='linear'))
    decoder = BaseDecoder(estimator=svm)#, window=100, step=10)