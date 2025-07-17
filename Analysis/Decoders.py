from sys import platform
import sys
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming/Preprocessing/utils/'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming/Preprocessing/utils/'
else:
    directory ='C:\\Users\\akm87.DHE\\Documents\\github\\coganlab_PictureNaming\\Preprocessing\\utils\\'
sys.path.append(directory)

import group as group
import config as config
import preproc_helpers as ph
import pickle
from itertools import product
from ieeg.decoding.models import PcaLdaClassification
from sklearn.pipeline import Pipeline
from ieeg.arrays.label import LabeledArray
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from ieeg.decoding.decode import Decoder, classes_from_labels
from ieeg.calc.fast import mixup
from ieeg.navigate import channel_outlier_marker, trial_ieeg, outliers_to_nan
from ieeg.calc.scaling import rescale
from ieeg.timefreq.utils import crop_pad
from ieeg.timefreq import gamma
from ieeg.mt_filter import line_filter
import mne
import numpy as np
import matplotlib.pyplot as plt
from spatial_filter import TDCA, TDCA_SVM
from sklearn.decomposition import PCA  # For PCA decomposition (PCA - LDA)
from Decode import *
from einops import rearrange

import mne
mne.viz.set_3d_backend('pyvistaqt')
debug = False


def remove_nan_trials(X, y):
    count=0
    mask = ~np.isnan(X.__array__()).any(axis=(1,2))
    count = np.isnan(~mask).sum()
    idx = np.where(mask)[0]  # integer indices of good trials
    
    return X[idx], y[idx], count


def run_decoder(data, algo, variance, crop):
    cats, labels = classes_from_labels(data.labels[0], delim='/', which=1, crop=slice(crop))
    X = data
    y = labels

    fold = MinimumNaNSplit(n_splits=5, n_repeats=10, random_state=None, min_non_nan=1, which='test')
    
    
    match algo:
        case 'PCA_LDA':
            model = Pipeline(
                [
                    ('pca', PCA()), # CHECK INPUTS
                    ('discriminant', ) # FIND LDA
                ]
            )
        case 'TDCA_SVM':
            X_clean, y_clean, count = remove_nan_trials(X, y) # Can't have any nans in any trials
            
            model = TDCA_SVM(
                variance=variance,
                srate=100,
                n_class=4,
            )



    


    




def decode_handler(layout, sub, ep, algo, variance, use_sig_elecs):
    out_dir = os.path.join(layout.root, "derivatives", "decoding", algo, f'var_{variance}', sub) # output directory, saves .png and result .pkls
    cm_dir = os.path.join(out_dir, 'cm')
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cm_dir, exist_ok=True)
    try:
        epochs, t, names = zip(*(ph.zip_epochs(ep)))
        out = load_and_reformat_data(layout, sub, ep) # loads in extracted gamma data from .fif files
        logging.info(f'{sub}: Starting decoding')
        if use_sig_elecs: # use electrodes that are significant in a certain condition as given by grouping
            data, sig_idx = load_idx(layout)
        else: # use all electrodes
            out_dir = os.path.join(out_dir, 'all_elecs')
        cm_dir = os.path.join(out_dir, 'cm') # saving confusion matrices as .pkl in cm dir
        os.makedirs(cm_dir, exist_ok=True)

        accs = []
        for i, o in enumerate(out):
            logging.info(f"{sub}: Starting {algo} with variance {variance}")
            cond = names[i + 1] # start is not in out list
            crop = None if 'text' in cond else -4
            elecs = cond # change later to use different elecs
            
            if 'Start' in o.labels[0][0] or ('resp' in cond and use_sig_elecs): # Don't want to decode start cue
                continue
            
            if use_sig_elecs: # subselect significant electrodes to use
                selected_data = subselect_elecs(data, sig_idx, elecs, sub, o) # actually subselects electrodes
            else:
                selected_data = o

            if selected_data is None:
                logging.info(f"Skipped decoding and plotting for {sub}: {cond}")
                continue

            acc, cm = run_decoder(selected_data, algo, variance, crop)
            accs.append((cond, acc))
            with open(cm_dir / f"{cond}_cm.pkl", "wb") as f:
                pickle.dump(cm, f)

            np.save(out_dir / "accuracies.npy", accs)
            logging.info(f"{sub}: Finished {algo} with variance {variance}")
    
    
    except Exception as e:
        logging.error(f"Failed {sub} - {algo} - var{variance}: {str(e)}")



def main():
    layout = get_data("PictureNaming", root=config.LAB_root)
    ep = ('Stimulus/image', 'Stimulus/text', 'Stimulus/sound')




if __name__ == '__main__':
    main()