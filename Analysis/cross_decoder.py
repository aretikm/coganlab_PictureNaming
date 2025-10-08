"""Cross-domain connectivity analysis using CCA-aligned neural decoders.

This module implements cross-domain decoding for neural connectivity analysis,
where a classifier is trained on one brain region (X1) and tested on another
region (X2). The key innovation is using Canonical Correlation Analysis (CCA)
to align the feature spaces between regions before training/testing.

Key Components:
- CrossDecoder: Main class implementing CCA-based cross-domain decoding
- Cross-validation functions: cross_domain_cv_score, cross_domain_cv_predict
- Permutation testing: cross_domain_permutation_scores for statistical validation
- Data utilities: load_roi_data, balance_datasets, sample_fold with mixup augmentation

Typical workflow:
1. Load neural data from two ROIs (regions of interest)
2. Balance datasets to ensure equal trials per class
3. Use CrossDecoder with CCA alignment for cross-domain prediction
4. Validate with permutation testing across CV folds

Example:
    >>> # Load data from two brain regions
    >>> X1, y1 = load_roi_data(bids_root, 'PrGl', 'production', 'highgamma', 'phoneme')
    >>> X2, y2 = load_roi_data(bids_root, 'STGl', 'production', 'highgamma', 'phoneme')
    >>> 
    >>> # Create cross-decoder with CCA alignment
    >>> estimator = make_pipeline(Vectorizer(), StandardScaler(), PCA(0.85), SVC())
    >>> decoder = CrossDecoder(estimator, n_components=5)
    >>> 
    >>> # Evaluate with cross-validation and permutation testing
    >>> obs_scores, perm_scores, p_value = cross_domain_permutation_scores(
    ...     X1, y1, X2, y2, cv, decoder, n_permutations=300
    ... )
"""


import os
import pickle
import argparse
from pathlib import Path
import h5py
import numpy as np
from mne_bids import BIDSPath
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.metrics import get_scorer
from sklearn.base import clone
from mne.decoding import Vectorizer
from sklearn.cross_decomposition import CCA
from einops import rearrange
from joblib import Parallel, delayed
import logging
import sys
from ieeg.calc.fast import mixup
from sklearn.base import BaseEstimator, ClassifierMixin
from ieeg.calc.oversample import MinimumNaNSplit
from tqdm import tqdm
from ieeg.arrays.label import LabeledArray
import json

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def load_roi_data(
    root, 
    roi, 
    epoch_name,
    tmin,
    tmax,
    use_musc
):
    """Load and preprocess neural data from a specific brain region (ROI).
    
    Loads neural time series data from pickle files,
    then crops the temporal window to tmin to tmax seconds relative to epoch type (stimulus/response).
    
    Parameters
    ----------
    root : str or Path
        Root directory of BIDS dataset containing neural data
    roi : str
        Electrodes to use in decoding (e.g., 'stim_sound_LS', 'occipital')
        Must match a dictionar
    epoch_name : str
        Data type (e.g., 'stim_visual_LS', 'stim_sound_LS')
    tmin : float
        Start time of the temporal window in seconds
    tmax : float
        End time of the temporal window in seconds
        
    Returns
    -------
    X : ndarray, shape (n_epochs, n_channels, n_times)
        Neural time series data cropped to [tmin tmax] window
    y : ndarray, shape (n_epochs,)
        Class labels for each epoch
        
    Raises
    ------
    ValueError
        If data is not epoched from -0.5 to 1s
    """
    if use_musc:
        group_type = 'group_WMusc'
    else:
        group_type = 'group'
    logging.info(f'Using stats directory: {group_type}')
    with open(os.path.join(root, 'derivatives', 'stats', group_type, 'sig_indices.json'), 'r') as f:
        sig_idx = json.load(f)
    z_path = os.path.join(root, 'derivatives', 'stats', group_type, 'zscore')
    data = LabeledArray.fromfile(z_path)

    logging.info(f"Data shape: {data.shape}")

    if data.shape[-1] == 150:
        t_start = -0.5         
        t_end = 1.5
        fs = 100
    elif data.shape[-1] == 301:
        t_start = -1
        t_end = 2
        fs = 100
    else:
        raise ValueError('Check shape of input data. Currently calculating timing from -0.5s to 1.5s data or -1s to 2s data only.')
    
    start_idx = int(fs * (tmin - t_start))  # Start at tmin seconds
    end_idx = int(fs * (tmax - t_start))    # End at tmax seconds
    data = data[... , start_idx:end_idx]


    # data = data[... , tmin:tmax]

    chans = [c for c in data.labels[2][list(sig_idx[roi])]] # find the electrodes to use
    data_split = {}
    for stim in data.labels[1]: # iterating through stimuli (apple, duck, umbrella, star) and adding sig chans data to a dict with keys that are stim
        stim_data = data[epoch_name,stim,chans,:,:]

        # shuffle the trial structure
        perm = np.random.permutation(stim_data.shape[1])
        shuffled_data = stim_data[:, perm, :]
        data_split[stim] = shuffled_data

    X_list = []
    y_list = []

    for stim, arr in data_split.items():
        data_np = arr.data  # shape: channels × trials × time
        logging.debug(f"{stim}: {data_np.shape}")
        n_trials = data_np.shape[1]
        
        # Add to the big array list
        X_list.append(data_np)  # will stack along trial axis
        y_list.extend([stim] * n_trials)

    # Stack along trial axis: shape becomes (channels, total_trials, time)
    X = np.concatenate(X_list, axis=1)  # shape: channels × total_trials × time
    X = rearrange(X, 'c o t -> o c t') # rearrange to trials x channels x time
    y = np.array(y_list)                # shape: total_trials
    logging.debug(f"selected data shape: {X.shape}")
    return X, y


def load_condition_data(
    root, 
    roi, 
    epoch_name,
    tmin,
    tmax,
    use_musc=False
    ):
    """Load and preprocess neural data from a specific brain region (ROI).
    
    Loads neural time series data from pickle files,
    then crops the temporal window to tmin to tmax seconds relative to epoch type (stimulus/response).
    
    Parameters
    ----------
    root : str or Path
        Root directory of BIDS dataset containing neural data
    roi : str
        Electrodes to use in decoding (e.g., 'stim_sound_LS', 'occipital')
        Must match a dictionar
    epoch_name : str
        Data type (e.g., 'stim_visual_LS', 'stim_sound_LS')
    tmin : float
        Start time of the temporal window in seconds
    tmax : float
        End time of the temporal window in seconds
        
    Returns
    -------
    X : ndarray, shape (n_epochs, n_channels, n_times)
        Neural time series data cropped to [tmin tmax] window
    y : ndarray, shape (n_epochs,)
        Class labels for each epoch
        
    Raises
    ------
    ValueError
        If data is not epoched from -0.5 to 1s
    """
    if use_musc:
        group_type = 'group_WMusc'
    else:
        group_type = 'group'
    logging.info(f'Using stats directory: {group_type}')
    with open(os.path.join(root, 'derivatives', 'stats', group_type, 'sig_indices.json'), 'r') as f:
        sig_idx = json.load(f)
    z_path = os.path.join(root, 'derivatives', 'stats', group_type, 'zscore')
    data = LabeledArray.fromfile(z_path)

    logging.info(f"Data shape: {data.shape}")

    if data.shape[-1] == 150:
        t_start = -0.5         
        t_end = 1.5
        fs = 100
    elif data.shape[-1] == 301:
        t_start = -1
        t_end = 2
        fs = 100
    else:
        raise ValueError('Check shape of input data. Currently calculating timing from -0.5s to 1.5s data or -1s to 2s data only.')
    
    start_idx = int(fs * (tmin - t_start))  # Start at tmin seconds
    end_idx = int(fs * (tmax - t_start))    # End at tmax seconds
    data = data[... , start_idx:end_idx]


    # data = data[... , tmin:tmax]

    chans = [c for c in data.labels[2][list(sig_idx[roi])]] # find the electrodes to use
    data_split = {'LS': [], 'JL': []}

    for ep in data.labels[0]:
        # print(ep)
        if 'visual' in ep:
            continue
        if (ep.endswith("LS") or ep.endswith("JL")) and (epoch_name in ep):
            for stim in data.labels[1]:
                stim_data = data[ep,stim,chans,:,:]

                # shuffle the trial structure
                perm = np.random.permutation(stim_data.shape[1])
                shuffled_data = stim_data[:, perm, :]
                old_shape = shuffled_data.shape
                shuffled_data = rearrange(shuffled_data, 'c o t -> o c t')
                # print(f"{old_shape} -> {shuffled_data.shape}")
                label = "LS" if ep.endswith("LS") else "JL"
                data_split[label].append(shuffled_data)
                # print("label = ", label, ",", len(data_split[label]))

    X_LS = np.concatenate(data_split['LS'], axis=0)
    X_JL = np.concatenate(data_split["JL"], axis=0)

    X = np.concatenate([X_LS, X_JL], axis=0)
    y = np.array(["LS"] * len(X_LS) + ["JL"] * len(X_JL))
    logging.info(f"X shape: {X.shape}")

    return X, y

    
class CrossDecoder(BaseEstimator, ClassifierMixin):
    """Cross-modality neural decoder with CCA-based feature space alignment.

    This class implements a cross-modality decoder by training
    a classifier on one modality (source) and testing on another (target). The key
    innovation is using Canonical Correlation Analysis (CCA) to find a shared
    representational space between the two modalities before classification.
    
    The workflow is:
    1. (Balance datasets to ensure equal trials per class across modality)
    2. Apply CCA to find maximally correlated components between modality
    3. Transform both modalities' data to the aligned CCA space
    4. Train classifier on source modality's aligned data
    5. Test classifier on target modality's aligned data
    
    This approach tests the hypothesis that information is held in certain
    brain regions in a shared representational space, indicating a semantic (?)
    modality-general network. 

    Parameters
    ----------
    estimator : Pipeline
        Scikit-learn compatible estimator pipeline (e.g., Vectorizer + PCA + SVM).
        Must implement `fit` and `predict` methods.
    n_components : int, default=10
        Number of CCA components to extract. Higher values capture more variance
        but may include noise. Typically 5-20 for neural data.
    random_state : int, default=42
        Random seed for reproducible results.
        
    Attributes
    ----------
    cca : CCA
        Fitted CCA transformer for aligning feature spaces.
    estimator : Pipeline
        Fitted classifier pipeline.
        
    Examples
    --------
    >>> # Create pipeline for neural decoding
    >>> estimator = make_pipeline(
    ...     Vectorizer(),           # Flatten time series
    ...     StandardScaler(),       # Normalize features
    ...     PCA(n_components=0.85), # Dimensionality reduction
    ...     SVC(kernel='linear')    # Linear classifier
    ... )
    >>> 
    >>> # Initialize cross-decoder with CCA alignment
    >>> decoder = CrossDecoder(estimator, n_components=5)
    >>> 
    >>> # Fit on region 1, test on region 2
    >>> decoder.fit(X1, y1, X2, y2)
    >>> predictions = decoder.predict(X2_new)
    """
     
    def __init__(
        self,
        estimator: Pipeline,
        n_components: int = 10, # Number of CCA components
        random_state: int = 42, # Random seed
        decode_type: str = 'spatiotemporal', # What kind of decoding to do
        window_size: int = 10, # only matters if decode_type == 'sliding_window
        step_size: int = 1
    ):
         
        self.n_components = n_components
        self.random_state = random_state
        self.estimator = estimator
        self.decode_type = decode_type
        self.window_size = window_size
        self.step_size = step_size
         
    def fit(self, X1, y1, X2, y2):
        """Fit the cross-modality decoder with CCA alignment.
        
        This method performs the core cross-modality training procedure:
        1. Validates input data dimensions
        2. Balances datasets to have equal trials per class
        3. Fits CCA to find shared representational space
        4. Transforms both datas' data to CCA space
        5. Trains classifier on source data's aligned data

        Parameters
        ----------
        X1 : ndarray, shape (n_epochs, n_channels, n_times)
            Source modality neural data for training the classifier.
            Typically high-gamma power or other neural features.
        y1 : ndarray, shape (n_epochs,)
            Class labels for X1 (e.g., stimulus identity).
        X2 : ndarray, shape (n_epochs, n_channels, n_times)
            Target modality neural data for CCA alignment.
            Must have same temporal structure as X1.
        y2 : ndarray, shape (n_epochs,)
            Class labels for X2. Used only for dataset balancing;
            must correspond to same trials/conditions as y1.

        Returns
        -------
        self : CrossDecoder
            Fitted decoder ready for cross-domain prediction.
            
        Raises
        ------
        ValueError
            If input arrays are not 3D (epochs, channels, times).
        """
        # Validate input dimensions - must be 3D neural time series
        if X1.ndim != 3 or X2.ndim != 3:
            raise ValueError("X1 and X2 must be 3D arrays in (observations, channel, time) format")
        
        # Balance datasets to ensure equal trials per class across regions
        # This is crucial for fair cross-domain comparison
        assert np.array_equal(y1, y2), "Labels must be aligned"
        # Fit CCA and transform both regions to aligned space
        # Output shape: (epoch, component, time) where components are CCA dimensions
        X1_cca, X2_cca = self.fit_and_transform_cca(X1, X2) # probably would add a param here to do this on the trial dimension
        y = y1
        
        if self.decode_type == 'spatiotemporal':    
            # Train classifier on source region's CCA-aligned data
            # This learns the mapping from aligned neural patterns to class labels
            self.estimator.fit(X1_cca, y)
            
        elif self.decode_type == 'sliding_window':
            assert self.window_size is not None and self.step_size is not None, "Must set window and step size for sliding window decoding"

            # get all the time windows
            X1_windows = self._window_data(X1_cca, self.window_size, self.step_size)

            self.estimators_ = []
            # fit estimator on each window and store for later
            for X_win in X1_windows:
                clf = clone(self.estimator)
                clf.fit(X_win, y)
                self.estimators_.append(clf)

        return self
        
    def predict(self, X2):
        """Predict class labels for target modality data.
        
        Transforms target modality data to the CCA-aligned space learned during
        fitting, then applies the trained classifier to make predictions.
        This tests whether information from the source modality can successfully
        decode target region activity.

        Parameters
        ----------
        X2 : ndarray, shape (n_epochs, n_channels, n_times)
            Target region neural data to classify.
            Must have same channel and time structure as training data.

        Returns
        -------
        predicted : ndarray, shape (n_epochs,)
            Predicted class labels for each epoch in X2.
            
        Notes
        -----
        This method requires the decoder to be fitted first. The CCA transformation
        uses the alignment learned during fit() to project X2 into the shared space.
        """
        # Transform target region data to CCA-aligned space
        X2_cca = self.transform_cca(X2)
        
        # Apply trained classifier to make predictions
        if self.decode_type == 'spatiotemporal':
            predicted = self.estimator.predict(X2_cca)
            return predicted
        
        elif self.decode_type == 'sliding_window':
            X2_windows = self._window_data(X2_cca, self.window_size, self.step_size)
            predictions = []

            for clf, X_win in zip(self.estimators_, X2_windows):
                pred = clf.predict(X_win)
                predictions.append(pred)

            return np.array(predictions)
            
    def fit_and_transform_cca(self, X1, X2):
        """Fit CCA alignment and transform both modalities' data.
        
        Canonical Correlation Analysis finds linear combinations of features
        in each domain that are maximally correlated. This creates a shared
        representational space for cross-domain analysis.
        
        The method reshapes 3D neural data (observations, channels, times) to 3D
        (observations, components, times) for CCA fitting, then reshapes back to preserve
        temporal structure.
        
        Parameters
        ----------
        X1 : ndarray, shape (n_epochs, n_channels, n_times)
            Source domain neural data
        X2 : ndarray, shape (n_epochs, n_channels, n_times)  
            Target domain neural data
            
        Returns
        -------
        X1_cca : ndarray, shape (n_epochs, n_components, n_times)
            Source domain data in CCA-aligned space
        X2_cca : ndarray, shape (n_epochs, n_components, n_times)
            Target domain data in CCA-aligned space
            
        Notes
        -----
        CCA is fitted on the concatenated time series across all epochs,
        treating each time point as an independent sample. This captures
        temporal dynamics in the correlation structure.
        """
        # Store original dimensions for reshaping
        n_epochs, n_channels, n_time = X1.shape
        
        # Reshape to 2D for CCA: (samples, features) where samples = epochs × times
        # This treats each time point as an independent observation
        X1 = rearrange(X1, 'epoch channel time -> (epoch time) channel')
        X2 = rearrange(X2, 'epoch channel time -> (epoch time) channel')
        
        # Fit CCA to find maximally correlated linear combinations
        # n_components determines dimensionality of shared space
        components = min(self.n_components, min(X1.shape[-1], X2.shape[-1]))        
        cca = CCA(n_components=components)
        cca.fit(X1, X2)
        self.cca = cca  # Store for later use in predict()
        
        # Transform both regions to CCA-aligned space
        X1_cca, X2_cca = self.cca.transform(X1, X2)
        
        # Reshape back to 3D: (epochs, components, times)
        # Components replace channels as the feature dimension
        X1_cca = rearrange(X1_cca, '(epoch time) component -> epoch component time', epoch=n_epochs)
        X2_cca = rearrange(X2_cca, '(epoch time) component -> epoch component time', epoch=n_epochs)
        
        return X1_cca, X2_cca
    
    def transform_cca(self, X2):
        """Transform target modality data using fitted CCA alignment.
        
        Applies the CCA transformation learned during fit() to new target
        domain data. This projects the data into the shared representational
        space for classification.
        
        Parameters
        ----------
        X2 : ndarray, shape (n_epochs, n_channels, n_times)
            Target domain neural data to transform
            
        Returns
        -------
        X2_cca : ndarray, shape (n_epochs, n_components, n_times)
            Transformed data in CCA-aligned space
            
        Notes
        -----
        This method uses a dummy X1 array since CCA.transform() expects
        both domains, but we only need the X2 transformation. The dummy
        array has the correct feature dimension but random values.
        """
        # Store dimensions and reshape for CCA transformation
        n_epochs, n_channels, n_time = X2.shape
        X2 = rearrange(X2, 'epoch channel time -> (epoch time) channel')
        
        # Create dummy X1 array since CCA.transform() expects both inputs
        # Only the X2 transformation is used, so X1 values don't matter
        X1_dummy = np.random.randn(X2.shape[0], self.cca.x_weights_.shape[0])
        
        # Apply CCA transformation (only X2_cca is meaningful)
        _, X2_cca = self.cca.transform(X1_dummy, X2)
        
        # Reshape back to 3D temporal structure
        X2_cca = rearrange(X2_cca, '(epoch time) component -> epoch component time', epoch=n_epochs)
        
        return X2_cca
    
    def transform_both(self, X1, X2):
        """Transform both modalities into the fitted CCA space.
        
        Unlike fit_and_transform_cca, this does not refit — it uses the
        CCA learned during .fit().
        """
        n_epochs, _, _ = X1.shape

        X1_r = rearrange(X1, 'epoch channel time -> (epoch time) channel')
        X2_r = rearrange(X2, 'epoch channel time -> (epoch time) channel')

        X1_cca, X2_cca = self.cca.transform(X1_r, X2_r)

        X1_cca = rearrange(X1_cca, '(epoch time) component -> epoch component time', epoch=n_epochs)
        X2_cca = rearrange(X2_cca, '(epoch time) component -> epoch component time', epoch=n_epochs)

        return X1_cca, X2_cca


    def _balance_datasets(self, X1, y1, X2, y2):
        """Balance datasets to ensure equal trials per class across domains.
        
        Cross-domain analysis requires balanced datasets to avoid bias.
        This method finds the minimum number of trials per class across
        both domains and subsamples to that number.
        
        Parameters
        ----------
        X1, X2 : ndarray, shape (n_epochs, n_channels, n_times)
            Neural data from source and target domains
        y1, y2 : ndarray, shape (n_epochs,)
            Class labels for each domain
            
        Returns
        -------
        X1_balanced, X2_balanced : ndarray
            Balanced neural data with equal trials per class
        y_balanced : ndarray
            Aligned labels (same for both domains after balancing)
            
        Notes
        -----
        Only classes present in both domains are retained. The method
        ensures that y1_balanced == y2_balanced after balancing.
        """
        # Find classes present in both regions
        unique_classes = np.intersect1d(np.unique(y1), np.unique(y2))
        
        # Balance each class separately
        balanced_data = []
        for cls in unique_classes:
            # Extract trials for this class from both regions
            X1_cls, X2_cls = X1[y1 == cls], X2[y2 == cls]
            y1_cls, y2_cls = y1[y1 == cls], y2[y2 == cls]
            
            # Use minimum number of trials across regions
            min_trials = min(len(X1_cls), len(X2_cls))
            balanced_data.append((X1_cls[:min_trials], X2_cls[:min_trials], 
                               y1_cls[:min_trials], y2_cls[:min_trials]))
        
        # Concatenate balanced data across classes
        X1_balanced = np.concatenate([x1 for x1, _, _, _ in balanced_data])
        X2_balanced = np.concatenate([x2 for _, x2, _, _ in balanced_data])
        y1_balanced = np.concatenate([y1 for _, _, y1, _ in balanced_data])
        y2_balanced = np.concatenate([y2 for _, _, _, y2 in balanced_data])
        
        # Verify labels are aligned after balancing
        assert np.array_equal(y1_balanced, y2_balanced), "Labels must be aligned"
        logger.info(f"Balanced dataset: {len(y1_balanced)} trials total")
        
        return X1_balanced, X2_balanced, y1_balanced
    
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
        for start in windows:
            end = start + window_size
            # X_win = X[:, :, start:end]
            X_windowed.append(X[:, :, start:end])
        return X_windowed


def cross_domain_cv_predict(
    X1,
    y1,
    X2,
    y2,
    cv,
    cross_decoder,
    n_jobs: int = -1,
    predict_method: str = "predict",
):
    """
    Cross-domain OOF-style predictions on XB: fit on A_train, predict on B_test.

    Parameters are analogous to cross_domain_cv_score, with:
    - predict_method: 'predict' | 'predict_proba' | 'decision_function'

    Returns
    - y_pred: array aligned to y (index-wise), containing predictions for XB at test folds.
              For 'predict', shape (n_samples,);
              For 'predict_proba' or 'decision_function', shape (n_samples, n_outputs).
    """
    # Only 'predict' is currently supported by CrossDecoder
    if predict_method != "predict":
        raise ValueError("Only 'predict' is supported by CrossDecoder in CV mode.")

    splits = list(cv.split(X1, y1))
    if len(splits) == 0:
        raise ValueError("CV splitter produced no splits")

    # Pre-allocate output (labels)
    y_pred = np.empty_like(y2)

    def one_fold(train_idx, test_idx):
        # Create a fresh CrossDecoder per fold to avoid shared state
        dec = clone(cross_decoder)
        X1_train, X1_test, y1_train, y1_test = sample_fold(
            X1,
            y1,
            train_idx,
            test_idx,
        )
        X2_train, X2_test, y2_train, y2_test = sample_fold(
            X2,
            y2,
            train_idx,
            test_idx,
        )
        
        dec.fit(
            X1_train,
            y1_train,
            X2_train,
            y2_train,
        )
        pred = dec.predict(X2_test)
        return test_idx, pred

    # Run cross-validation with progress bar
    results = Parallel(n_jobs=n_jobs)(
        delayed(one_fold)(tr, te) for tr, te in tqdm(splits, desc="CV folds")
    )

    for te, pred in results:
        y_pred[te] = pred

    return y_pred


def cross_domain_cv_predict_sliding(
    X1,
    y1,
    X2,
    y2,
    cv,
    cross_decoder,
    n_jobs: int = -1,
    predict_method: str = "predict"
):
    """Cross-domain OOF-style sliding window predictions on XB:
        for each temporal window, fit the classifier on the source domain (A_train)
        and predict on the same window in the target domain (B_test).

        Parameters are analogous to cross_domain_cv_score, with:
        - predict_method: 'predict' | 'predict_proba' | 'decision_function'

        Returns
        - y_pred: array aligned to y (index-wise), containing predictions for XB at test folds.
                For 'predict', shape (n_samples,);
                For 'predict_proba' or 'decision_function', shape (n_samples, n_outputs).
    """
    # Only 'predict' is currently supported by CrossDecoder
    if predict_method != "predict":
        raise ValueError("Only 'predict' is supported by CrossDecoder in CV mode.")

    splits = list(cv.split(X1, y1))
    if len(splits) == 0:
        raise ValueError("CV splitter produced no splits")
    

    def one_fold(train_idx, test_idx):
        dec = clone(cross_decoder)
        X1_train, X1_test, y1_train, y1_test = sample_fold(
            X1,
            y1,
            train_idx,
            test_idx,
        )
        X2_train, X2_test, y2_train, y2_test = sample_fold(
            X2,
            y2,
            train_idx,
            test_idx,
        )

        # Fit the decoder (sliding window mode already handled in decoder)
        dec.fit(X1_train, y1_train, X2_train, y2_train)

        # Predict: now returns (n_windows, n_epochs_in_fold)
        pred_windows = dec.predict(X2_test)
        return test_idx, pred_windows  # keep windows separate
    
    n_epochs, n_components, n_time = X1.shape
    n_windows = (n_time - cross_decoder.window_size) // cross_decoder.step_size + 1
    y_pred = np.zeros((n_windows, n_epochs), dtype=object)

    # run cross-validation with progress bar
    results = Parallel(n_jobs=n_jobs)(
        delayed(one_fold)(tr, te) for tr, te in tqdm(splits, desc="CV folds")
    )

    # results = [one_fold(tr, te) for tr, te in splits]

    for te, pred_windows in results:
        # pred_windows.shape = (n_windows, n_epochs_in_fold)
        y_pred[:, te] = pred_windows
    
    return y_pred


def cross_domain_cv_score(
    X1,
    y1,
    X2,
    y2,
    cv,
    cross_decoder,
    n_jobs: int = -1,
    predict_method: str = "predict",
):
    """Cross-domain OOF-style predictions on XB: fit on A_train, predict on B_test."""
    
    from sklearn.metrics import accuracy_score
    
    y_pred = cross_domain_cv_predict(
        X1,
        y1,
        X2,
        y2,
        cv,
        cross_decoder,
        n_jobs=n_jobs,
        predict_method=predict_method,
    )
    
    return accuracy_score(y2, y_pred)


def cross_domain_cv_score_sliding(
        X1,
        y1,
        X2,
        y2,
        cv,
        cross_decoder,
        n_jobs: int = -1,
        predict_method: str = "predict"
):
    """Cross-domain OOF-style sliding window predictions on XB:
        for each temporal window, fit the classifier on the source domain (A_train)
        and predict on the same window in the target domain (B_test)."""
    from sklearn.metrics import accuracy_score

    # Get OOF predictions: shape (n_windows, n_samples)
    y_pred = cross_domain_cv_predict_sliding(
        X1, y1, X2, y2, cv, cross_decoder,
        n_jobs=n_jobs, predict_method=predict_method
    )

    # Compute accuracy per window
    scores = np.array([
        accuracy_score(y2, y_pred_window)
        for y_pred_window in y_pred
    ])

    return scores
    

def cross_domain_permutation_scores(
    X1,
    y1,
    X2,
    y2,
    cv,
    cross_decoder,
    scoring: str = "accuracy",
    n_permutations: int = 10,
    n_jobs: int = -1,
    random_state: int = 42,
):
    
    scorer = get_scorer(scoring)
    splits = list(cv.split(X1, y1))
    if len(splits) == 0:
        raise ValueError("CV splitter produced no splits")
    
    # Observed
    obs_scores = []
    perm_scores = []
    for tr, te in tqdm(splits, desc="Cross-validation"):
        dec = clone(cross_decoder)
        X1_train, X1_test, y1_train, y1_test = sample_fold(
            X1,
            y1,
            tr,
            te,
        )
        X2_train, X2_test, y2_train, y2_test = sample_fold(
            X2,
            y2,
            tr,
            te,
        )
        
        dec.fit(
            X1_train,
            y1_train,
            X2_train,
            y2_train,
        )
        observed_score = scorer(dec, X2_test, y2_test)
        obs_scores.append(observed_score)
        
        # permute
        X1_train_cca, X2_train_cca = dec.fit_and_transform_cca(X1_train, X2_train)
        X2_test_cca = dec.transform_cca(X2_test)
        
        rng_fold = np.random.RandomState(random_state)
        seeds_fold = rng_fold.randint(0, 2**31 - 1, size=n_permutations)

        def one_perm(seed):
            r = np.random.RandomState(seed)
            y1_train_perm = y1_train.copy()
            r.shuffle(y1_train_perm)
            est_p = clone(dec.estimator)
            est_p.fit(X1_train_cca, y1_train_perm)
            return scorer(est_p, X2_test_cca, y2_test)

        perm_score = np.asarray(Parallel(n_jobs=n_jobs)(delayed(one_perm)(s) for s in tqdm(seeds_fold, desc="Permutations")))
        
        perm_scores.append(perm_score)
        
    score = np.mean(obs_scores)
    perm_scores = np.stack(perm_scores)
    
    # p-value (greater is better metric)
    p_value = (np.sum(perm_scores.mean(axis=0) >= score) + 1.0) / (n_permutations + 1.0)
    
    return obs_scores, perm_scores, p_value



def cross_domain_permutation_scores_flexible(
    X1,
    y1,
    X2,
    y2,
    cv,
    cross_decoder,
    scoring: str = "accuracy",
    n_permutations: int = 10,
    n_jobs: int = -1,
    random_state: int = 42,
    t1_cut=None, t2_cut=None
):
    
    scorer = get_scorer(scoring)
    splits = list(cv.split(X1, y1))
    if len(splits) == 0:
        raise ValueError("CV splitter produced no splits")
    rng_fold = np.random.RandomState(random_state)
    # Observed
    obs_scores = []
    perm_scores = []
    for tr, te in tqdm(splits, desc="Cross-validation"):
        dec = clone(cross_decoder)
        X1_train, X1_test, y1_train, y1_test = sample_fold(X1,y1,tr,te)
        X2_train, X2_test, y2_train, y2_test = sample_fold(X2,y2,tr,te)

        # split full-window data (if given, else fall back to restricted)
        if t1_cut is not None and t2_cut is not None:
            X1_cut_train = X1_train[:,:, t1_cut:t2_cut]
            X2_cut_train = X2_train[:,:, t1_cut:t2_cut]
            X2_cut_test = X2_test[:,:, t1_cut:t2_cut]
        else:
            X1_cut_train, X2_cut_train = X1_train, X2_train
            X2_cut_test = X2_test
        
        # fit CCA on full-window, classifier on restricted window
        dec.fit(X1_train, y1_train, X2_train, y2_train)

        # project restricted window into CCA space
        X1_train_cca, X2_train_cca = dec.transform_both(X1_cut_train, X2_cut_train)
        X2_test_cca = dec.transform_cca(X2_cut_test)

        # --- Observed score ---
        est = clone(dec.estimator)
        est.fit(X1_train_cca, y1_train)
        observed_score = scorer(est, X2_test_cca, y2_test)
        obs_scores.append(observed_score)

        
        seeds_fold = rng_fold.randint(0, 2**31 - 1, size=n_permutations)

        def one_perm(seed):
            r = np.random.RandomState(seed)
            y1_train_perm = y1_train.copy()
            r.shuffle(y1_train_perm)
            est_p = clone(dec.estimator)
            est_p.fit(X1_train_cca, y1_train_perm)
            return scorer(est_p, X2_test_cca, y2_test)

        perm_score = np.asarray(Parallel(n_jobs=n_jobs)(delayed(one_perm)(s) for s in tqdm(seeds_fold, desc="Permutations")))
        
        perm_scores.append(perm_score)
        
    score = np.mean(obs_scores)
    perm_scores = np.stack(perm_scores)
    
    # p-value (greater is better metric)
    p_value = (np.sum(perm_scores.mean(axis=0) >= score) + 1.0) / (n_permutations + 1.0)
    
    return obs_scores, perm_scores, p_value


def cross_domain_sliding_permutation_scores(
    X1,
    y1,
    X2,
    y2,
    cv,
    cross_decoder,
    scoring: str = "accuracy",
    n_permutations: int = 10,
    n_jobs: int = -1,
    random_state: int = 42,
):
    scorer = get_scorer(scoring)
    splits = list(cv.split(X1, y1))
    if len(splits) == 0:
        raise ValueError("CV splitter produced no splits")

    obs_scores = []
    perm_scores = []
    for tr, te in tqdm(splits, desc="Cross-validation"):
        dec = clone(cross_decoder)
        X1_train, X1_test, y1_train, y1_test = sample_fold(X1, y1, tr, te)
        X2_train, X2_test, y2_train, y2_test = sample_fold(X2, y2, tr, te)

        # Fit decoder on training data
        dec.fit(X1_train, y1_train, X2_train, y2_train)


def cross_domain_permutation_scores_sliding(
    X1,
    y1,
    X2,
    y2,
    cv,
    cross_decoder,
    scoring: str = "accuracy",
    n_permutations: int = 10,
    n_jobs: int = -1,
    random_state: int = 42,
):
    """Permutation test for cross-domain sliding-window decoding.
    
    Returns
    -------
    obs_scores : ndarray, shape (n_folds, n_windows)
        Observed accuracy per fold per window.
    perm_scores : ndarray, shape (n_folds, n_permutations, n_windows)
        Permuted accuracy distributions per fold per window.
    p_values : ndarray, shape (n_windows,)
        P-value per window comparing observed vs. permuted distribution.
    """
    from sklearn.metrics import accuracy_score
    splits = list(cv.split(X1, y1))
    if len(splits) == 0:
        raise ValueError("CV splitter produced no splits")

    obs_scores = []
    perm_scores = []

    for tr, te in tqdm(splits, desc="Cross-validation"):
        dec = clone(cross_decoder)
        X1_train, X1_test, y1_train, y1_test = sample_fold(X1, y1, tr, te)
        X2_train, X2_test, y2_train, y2_test = sample_fold(X2, y2, tr, te)

        # Fit decoder on training data
        dec.fit(X1_train, y1_train, X2_train, y2_train)

        # Get windowed predictions on test set
        y_pred_windows = dec.predict(X2_test)  # shape (n_windows, n_test)
        n_windows = y_pred_windows.shape[0]

        # Observed scores per window
        obs_scores_fold = np.array([
            accuracy_score(y2_test, y_pred_windows[w])
            for w in range(n_windows)
        ])
        obs_scores.append(obs_scores_fold)

        X1_train_cca, X2_train_cca = dec.fit_and_transform_cca(X1_train, X2_train)
        X2_test_cca = dec.transform_cca(X2_test)

        # RNG for this fold
        rng_fold = np.random.RandomState(random_state)
        seeds_fold = rng_fold.randint(0, 2**31 - 1, size=n_permutations)

        def one_perm(seed):
            r = np.random.RandomState(seed)
            y1_train_perm = y1_train.copy()
            r.shuffle(y1_train_perm)
            # Predict on test set; returns (n_windows, n_test)
            X1_windows = dec._window_data(X1_train_cca, dec.window_size, dec.step_size)
            X2_windows = dec._window_data(X2_test_cca, dec.window_size, dec.step_size)
            pred_perm = []

            for X1_win, X2_win in zip(X1_windows, X2_windows):
                clf = clone(dec.estimator)
                clf.fit(X1_win, y1_train_perm)
                pred = clf.predict(X2_win)
                pred_perm.append(pred)

             # Convert to array (n_windows, n_epochs_in_fold)
            pred_perm = np.array(pred_perm)
            n_windows = pred_perm.shape[0]
            return np.array([
                accuracy_score(y2_test, pred_perm[w])
                for w in range(n_windows)
            ])

        # Parallel permutation loop → shape (n_permutations, n_windows)
        # perm_scores_fold = np.stack(
        #     Parallel(n_jobs=n_jobs)(
        #         delayed(one_perm)(s) for s in tqdm(seeds_fold, desc="Permutations")
        #     )
        # )
        perm_scores_fold = np.stack([one_perm(s) for s in seeds_fold])
        perm_scores.append(perm_scores_fold)

    # Convert to arrays
    obs_scores = np.stack(obs_scores)  # (n_folds, n_windows)
    perm_scores = np.stack(perm_scores)  # (n_folds, n_permutations, n_windows)

    # Average across folds
    mean_obs = obs_scores.mean(axis=0)  # (n_windows,)
    mean_perm = perm_scores.mean(axis=0)  # (n_permutations, n_windows)

    # p-value per window
    p_values = np.array([
        (np.sum(mean_perm[:, w] >= mean_obs[w]) + 1.0) / (n_permutations + 1.0)
        for w in range(mean_obs.shape[0])
    ])

    return obs_scores, perm_scores, p_values


def drop_nan_epochs(X, y):
    """Drop epochs with NaNs in the data."""
    bad_trials = np.all(np.isnan(X), axis=(1, 2))
    good_trials = ~bad_trials

    logger.info(f"Dropped {bad_trials.sum()} trials with NaNs, keeping {good_trials.sum()} trials")
    return X[good_trials], y[good_trials]


def _balance_datasets(
    X1,
    y1,
    X2,
    y2,
):
    """Balance datasets to have same trials per class."""
    X1, y1 = drop_nan_epochs(X1, y1)
    X2, y2 = drop_nan_epochs(X2, y2)

    unique_classes = np.intersect1d(np.unique(y1), np.unique(y2))
    
    balanced_data = []
    for cls in unique_classes:
        X1_cls, X2_cls = X1[y1 == cls], X2[y2 == cls]
        y1_cls, y2_cls = y1[y1 == cls], y2[y2 == cls]
        
        min_trials = min(len(X1_cls), len(X2_cls))
        balanced_data.append((X1_cls[:min_trials], X2_cls[:min_trials], 
                           y1_cls[:min_trials], y2_cls[:min_trials]))
    
    X1_balanced = np.concatenate([x1 for x1, _, _, _ in balanced_data])
    X2_balanced = np.concatenate([x2 for _, x2, _, _ in balanced_data])
    y1_balanced = np.concatenate([y1 for _, _, y1, _ in balanced_data])
    y2_balanced = np.concatenate([y2 for _, _, _, y2 in balanced_data])
    
    assert np.array_equal(y1_balanced, y2_balanced), "Labels must be aligned"
    
    return X1_balanced, X2_balanced, y1_balanced, y2_balanced


def sample_fold(
    X,
    y,
    train_idx,
    test_idx
):
    """Sample a fold of data for cross-validation."""
    X_, y_ = X.copy(), y.copy()
    X_train, X_test = X_[train_idx], X_[test_idx]
    y_train, y_test = y_[train_idx], y_[test_idx]
    
    unique_classes = np.unique(y_train)
    for cls in unique_classes:
        idx = (y_train == cls)
        # observer axis is the epoch axis
        x_cls = X_train[idx]
        mixup(x_cls, obs_axis=0, rng=42)
        X_train[idx] = x_cls
    
    is_nan_test = np.isnan(X_test)
    if is_nan_test.any():
        X_test[is_nan_test] = np.random.normal(0, 1, int(np.sum(is_nan_test)))
    
    return X_train, X_test, y_train, y_test


def main( # add more arguments if adding more to the parser
    root,
    decode_type, # will need to add something for sliding window
    train_roi,
    test_roi,
    train_epoch,
    test_epoch,
    tminmax,
    n_components,
    n_permutations,
    n_jobs,
    n_folds,
    test_on, # Can make add stuff if I want to start testing on something other than the shared space (like aligning the data to one modality)
    use_musc # Whether or not to use clean data with muscle chans or clean data without
):
    tmin = tminmax[0]
    tmax = tminmax[1]

    # Create estimator pipeline
    estimator = make_pipeline(
        Vectorizer(), 
        StandardScaler(),
        # PCA(n_components=variance, random_state=42),
        SVC(kernel='linear', random_state=42)
    )
    X1, y1 = load_condition_data(root, train_roi, train_epoch, tmin, tmax)
    X2, y2 = load_condition_data(root, test_roi, test_epoch, tmin, tmax)
    # load X1 and X2
    # X1, y1 = load_roi_data(root, train_roi, train_epoch, tmin, tmax, use_musc=use_musc)
    # X2, y2 = load_roi_data(root, test_roi, test_epoch, tmin, tmax, use_musc=use_musc)
    
    # # balance datasets
    # X1, X2, y1, y2 = _balance_datasets(X1, y1, X2, y2)
    
    # cross_decoder = CrossDecoder(
    #     estimator=estimator,
    #     n_components=n_components,
    #     random_state=42,
    # )
    
    # msn = MinimumNaNSplit(n_splits=n_folds, n_repeats=1)

    # if decode_type == 'sliding_window':
    #     print(f"Running Sliding Window")
    #     cross_decoder = CrossDecoder(
    #         estimator=estimator,
    #         n_components=n_components,
    #         random_state=42,
    #         decode_type=decode_type
    #     )
    #     cross_domain_permutation_scores_sliding(
    #         X1,
    #         y1,
    #         X2,
    #         y2,
    #         msn,
    #         cross_decoder
    #     )

    # else:
    #     cross_decoder = CrossDecoder(
    #         estimator=estimator,
    #         n_components=n_components,
    #         random_state=42,
    #     )
    
    #     obs_scores, perm_scores, p_value = cross_domain_permutation_scores(
    #         X1 = X1,
    #         X2 = X2,
    #         y1 = y1,
    #         y2 = y2,
    #         cv = msn,
    #         cross_decoder = cross_decoder,
    #         n_jobs=n_jobs,
    #         n_permutations=n_permutations,
    #     )
    #     print('obs_scores:', np.mean(obs_scores))
    #     print('perm_scores:', np.mean(perm_scores))
    #     print('p_value:', p_value)
        
    # # score = cross_domain_cv_score(
    # #     X1 = X1,
    # #     X2 = X2,
    # #     y1 = y1,
    # #     y2 = y2,
    # #     cv = msn,
    # #     cross_decoder = cross_decoder,
    # #     n_jobs=n_jobs,
    # # )
    
    # cross_decoder.fit(X1, y1, X2, y2)
    
    # # predict
    # predicted = cross_decoder.predict(X2)
    
    # # calculate accuracy
    # accuracy = np.mean(predicted == y2)
    
    return
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str,
                        default="/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS")
    parser.add_argument("--decode_type", type=str, default='spatiotemporal')
    parser.add_argument("--train_roi", type=str, default="SM_common_AIT")
    parser.add_argument("--test_roi", type=str, default="SM_common_AIT")
    parser.add_argument("--train_epoch", type=str, default='stim')
    parser.add_argument("--test_epoch", type=str, default='stim')
    parser.add_argument("--tminmax", type=tuple, default=(-0.5, 1))
    parser.add_argument("--n_components", type=int, default=10)
    parser.add_argument("--n_permutations", type=int, default=300)
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--n_folds", type=int, default=10)
    parser.add_argument("--test_on", type=str, default='shared') # space to test on, by default, test on shared latent space - not implemented
    parser.add_argument("--use_musc", action='store_true', default=False) # whether or not to use muscle chans
    
    args = parser.parse_args()
    main(**vars(args))


    # parser.add_argument("--variance", type=float, default=0.85)

