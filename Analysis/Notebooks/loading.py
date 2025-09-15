import os

from sys import platform
import sys
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
    root ='/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'
    root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'


utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Analysis')
sys.path.append(utils)
sys.path.append(analysis)
# import preproc_helpers as ph
import group as group
import config as config
import mne
import os
import numpy as np
from ieeg.arrays.label import LabeledArray
import h5py
from ieeg.io import raw_from_layout
import os
from ieeg.io import get_data
from joblib import Parallel, delayed


layout = get_data("PictureNaming", root=config.LAB_root)
# subjects = layout.get(return_type='id', target="subject")
# subjects = [s for s in subjects if s not in config.BAD_PATIENTS]
deriv='cleanWMusc'
def add_chans_to_file(filename, chan_names):
    print(f"NUMBER OF CHANS: {len(chan_names)}")
    with h5py.File(filename, 'a') as f:
        if 'ch_names' in f:
            print(f"Channel names already exist in {filename}.")
        else:
            f.create_dataset(
                'ch_names',
                data=np.array(chan_names, dtype=h5py.string_dtype(encoding='utf-8'))
            )
            print(f"Channel names added to {filename}.")

def process_subject(sub):
    if sub == 'group' or sub in config.BAD_PATIENTS:
        return
    print(f"Processing {sub}...")

    stats_dir = os.path.join(root, 'derivatives', 'stats', sub)
    gamma_dir = os.path.join(root, 'derivatives', 'gamma', sub)
    h5_gamma = os.path.join(gamma_dir, f"{sub}_gamma.h5")
    h5_gamma_perm = os.path.join(stats_dir, f"{sub}_gamma_perm.h5")

    raw = raw_from_layout(
        layout.derivatives[("derivatives/" + deriv)],
        subject=sub, desc=deriv, extension='.edf', preload=False
    )
    good_chs = [ch for ch in raw.ch_names if ch not in raw.info['bads']]

    add_chans_to_file(h5_gamma, good_chs)
    add_chans_to_file(h5_gamma_perm, good_chs)
    print(f"{sub} DONE")


def run_all_subs(subjects):
    [process_subject(sub) for sub in subjects]