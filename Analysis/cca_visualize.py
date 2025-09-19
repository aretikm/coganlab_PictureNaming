
import os
from sys import platform
import sys
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'

utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Analysis')
sys.path.append(utils)
sys.path.append(analysis)
import h5py
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import get_scorer
from sklearn.base import clone
from mne.decoding import Vectorizer
from einops import rearrange
from joblib import Parallel, delayed
from cross_decoder import load_roi_data, _balance_datasets
from sklearn.cross_decomposition import CCA
import logging
from ieeg.arrays.label import LabeledArray
import matplotlib.pyplot as plt
import json
import sys
from tqdm import tqdm
from ieeg.calc.fast import mixup
from ieeg.viz.mri import plot_on_average 
from cross_decoder import load_roi_data
from cca_decode import get_times, get_epochs
from group import plot_brain, save_brain_plots
root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'
decoding_root = os.path.join(root, 'derivatives', 'decoding')

def _fill_nan(X, y):
    
    X_, y_ = X.copy(), y.copy()
    
    unique_classes = np.unique(y_)
    
    for cls in unique_classes:
        idx = (y_ == cls)
        # observer axis is the epoch axis
        x_cls = X_[idx]
        mixup(x_cls, obs_axis=0, rng=42)
        X_[idx] = x_cls
    
    return X_


def _get_channel_names(path, roi):
    """
    Load channel names for a given ROI and datatype.

    Parameters
    ----------
    root : str
        Root directory containing your HDF5 files.
    train_roi : str
        Name of the ROI / training region.
    datatype : str
        Data type, e.g., 'stim_sound_LS', 'stim_image_JL', etc.

    Returns
    -------
    ch_names : list of str
        List of channel names in string format.
    """

    data = LabeledArray.fromfile(os.path.join(path, 'mask'))
    with open(os.path.join(path, 'sig_indices.json'), 'r') as f:
        sig_idx = json.load(f)
    roi_idx = sig_idx[roi]
    ch_names = data.labels[1][roi_idx]

    return ch_names, data, sig_idx

group = 'group_WMusc'
path = os.path.join(root, 'derivatives', 'stats', group)
train_roi = 'SM_common_AV'
test_roi = 'SM_common_AV'
decode_type = 'spatiotemporal'
option = '(stim)image2sound'
n_components = 10


train_epoch, test_epoch, suf = get_epochs(option)
tmin, tmax = get_times(decode_type)
X1_, y1_ = load_roi_data(root, train_roi, train_epoch, tmin=tmin, tmax=tmax, use_musc=True)
X2_, y2_ = load_roi_data(root, test_roi, test_epoch, tmin=tmin, tmax=tmax, use_musc=True)


X1_ch_names, data, sig_idx = _get_channel_names(path, train_roi)
X2_ch_names, data, sig_idx = _get_channel_names(path, test_roi)
X1, X2, y1, y2 = _balance_datasets(X1_.copy(), y1_.copy(), X2_.copy(), y2_.copy())
X1 = _fill_nan(X1, y1)
X2 = _fill_nan(X2, y2)
n_epochs, _, n_samples = X1.shape
X1 = rearrange(X1, 'n_epochs n_channels n_samples -> (n_epochs n_samples) n_channels')
X2 = rearrange(X2, 'n_epochs n_channels n_samples -> (n_epochs n_samples) n_channels')
rank_X1 = np.linalg.matrix_rank(X1)
rank_X2 = np.linalg.matrix_rank(X2)
# decide the n_componenet as rank
n_components = min(rank_X1, rank_X2, n_components)


cca = CCA(n_components=n_components)
cca.fit(X1, X2)
W1 = cca.x_weights_
W2 = cca.y_weights_


Cov_X1, Cov_X2 = np.cov(X1.T), np.cov(X2.T)
U = X1 @ W1
V = X2 @ W2
Cov_U, Cov_V = np.cov(U.T), np.cov(V.T)
P1 = Cov_X1 @ W1 @ np.linalg.inv(Cov_U)
P2 = Cov_X2 @ W2 @ np.linalg.inv(Cov_V)
X1_projected, X2_projected = cca.transform(X1, X2)
X1_projected = rearrange(X1_projected, 
                         '(n_epochs n_samples) n_components -> n_epochs n_components n_samples', 
                         n_epochs=n_epochs)
X2_projected = rearrange(X2_projected, 
                         '(n_epochs n_samples) n_components -> n_epochs n_components n_samples', 
                         n_epochs=n_epochs)

correlation = np.array([
    np.corrcoef(
        X1_projected[:, k, :].reshape(-1),
        X2_projected[:, k, :].reshape(-1)
    )[0, 1]
    for k in range(n_components)
])

# loadings_X1 = P1[:, k]   # size n_channels_X1
# loadings_X2 = P2[:, k]   # size n_channels_X2
# # pick a colormap
# cmap = plt.cm.seismic  # red = positive, blue = negative
# norm = plt.Normalize(vmin=-np.max(np.abs(loadings_X1)), vmax=np.max(np.abs(loadings_X1)))
# colors = cmap(norm(loadings_X1))

# # indices of the electrodes to plot (all of them here)
# idx_set = set(range(len(loadings_X1)))

# # build per-channel color list
# cmap = plt.cm.seismic
# norm = plt.Normalize(vmin=-np.max(np.abs(loadings_X1)), vmax=np.max(np.abs(loadings_X1)))
# cond_col = [cmap(norm(val)) for val in loadings_X1]  # list of RGBA

# plot
# fig = plot_brain(data, idx_set, cond_col=cond_col, axis=1)
# save_brain_plots(root, fig, 'common-common-(stim)image2sound', directory='(CCA-SVM)_WMusc')

import numpy as np
import matplotlib.pyplot as plt
import group
from group import plot_on_average_AM
def plot_cca_loadings_pair(P1, P2, k, roi1, roi2, data, color,
                           cmap=plt.cm.seismic, base_size=0.25):
    """
    Plot CCA loadings for component k from both datasets (P1, P2).
    
    Args:
        P1 (ndarray): Loadings matrix for dataset 1, shape (n_channels1, n_components)
        P2 (ndarray): Loadings matrix for dataset 2, shape (n_channels2, n_components)
        k (int): Component index to plot
        data1 (LabeledArray): Electrode metadata for dataset 1
        data2 (LabeledArray): Electrode metadata for dataset 2
        cmap (colormap): Matplotlib colormap
        base_size (float): Minimum marker size
    
    Returns:
        figs (tuple): (fig1, fig2) brain plots for dataset 1 and dataset 2
    """
    def _plot_single(P, k, data, roi, title):
        # loadings for component k
        loadings = P[:, k]

        # normalize for color
        norm = plt.Normalize(vmin=-np.max(np.abs(loadings)), vmax=np.max(np.abs(loadings)))
        cond_col = [cmap(norm(val)) for val in loadings]

        # scale sizes by magnitude
        abs_vals = np.abs(loadings)
        abs_vals = abs_vals / abs_vals.max()
        cond_size = base_size + 1.0 * abs_vals
        

        # all electrodes
        idx_set = set(sig_idx[roi])

        # plot
        fig = plot_brain(data, idx_set, cond_col=color, label_each=None, axis=1, size=cond_size)
        fig.title = title
        return fig

    fig1 = _plot_single(P1, k, data, roi1, f"Dataset 1 (Comp {k})")
    fig2 = _plot_single(P2, k, data, roi2, f"Dataset 2 (Comp {k})")


    return fig1, fig2

k = 0  # first canonical component
fig1, fig2 = plot_cca_loadings_pair(P1, P2, k, 'SM_common_AV', 'SM_common_AV', data, group.get_color('SM'))
