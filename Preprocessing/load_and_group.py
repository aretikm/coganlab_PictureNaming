# Pipeline for loading data in, adding channel names to h5 files, and grouping significant channels

import sys
import os

from sys import platform
import sys
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
    root = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'
    root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Analysis')
sys.path.append(utils)
sys.path.append(analysis)
from ieeg.arrays.label import LabeledArray
import json

from group import load_arr_h5, get_sig_dict, save_sig
from plotters import get_conjunctions
import config as config

out_path = os.path.join(root, 'derivatives', 'stats', 'group_WMusc')
os.makedirs(out_path, exist_ok=True)

subjects =['D0077', 'D0079', 'D0081', 'D0084', 'D0085', 'D0086', 'D0088', 'D0090', 'D0093', 'D0094', 'D0096', 'D0100', 'D0101', 'D0102', 'D0105', 'D0106', 'D0107', 'D0108', 'D0119', 'D0121', 'D0122', 'D0123', 'D0125']
conds = ['stim_sound_LS', 'stim_image_LS','stim_text_LS', 'stim_visual_LS',
         'stim_sound_JL', 'stim_image_JL','stim_text_JL', 'stim_visual_JL',
         'resp_sound_LS', 'resp_image_LS','resp_text_LS', 'resp_visual_LS',
         'resp', 'go']

zscore = load_arr_h5(root, subjects, conds, 'zscore', timing=(-1, 2), n_jobs=-1)
out_f = os.path.join(out_path, 'zscore')
zscore.tofile(out_f)
print(f"Conditions Loaded: {zscore.labels[0]}\nData Shape: {zscore.shape}\nTime Range: {zscore.labels[2][0]} to {zscore.labels[2][-1]} s")

# UNCOMMENT TO RELOAD DATA
# mask = load_arr_h5(root, subjects, conds, 'mask', timing=(-1, 2), n_jobs=-1)
# out_f = os.path.join(out_path, 'mask')
# mask.tofile(out_f)


# LOAD DATA FROM group_WMusc FOLDER
# in_f = os.path.join(out_path, 'mask')
# mask = LabeledArray.fromfile(in_f)

# print(f"Conditions Loaded: {mask.labels[0]}\nData Shape: {mask.shape}\nTime Range: {mask.labels[2][0]} to {mask.labels[2][-1]} s")


# combos=[
#     # special ones, before and after certain events
#     ('resp', (-0.5, 0), 'pre_resp'),
#     ('go', (-1, 0), 'pre_go'),
#     ('go', (0, 0.5), 'post_go'),
#     ('stim_sound_LS', (1, 1.5), 'post_aud'),
#     ('stim_image_LS', (1, 1.5), 'post_image'),
#     ('stim_text_LS', (1, 1.5), 'post_text'),
#     ('stim_visual_LS', (1, 1.5), 'post_visual'),

#     # regular ones, around stimulus presentation
#     ('stim_sound_LS', (0, 0.5), 'stim_sound_LS'),
#     ('stim_image_LS', (0, 0.5), 'stim_image_LS'),
#     ('stim_text_LS', (0, 0.5), 'stim_text_LS'),
#     ('stim_visual_LS', (0, 0.5), 'stim_visual_LS'),
#     ('stim_sound_JL', (0, 0.5), 'stim_sound_JL'),
#     ('stim_image_JL', (0, 0.5), 'stim_image_JL'),
#     ('stim_text_JL', (0, 0.5), 'stim_text_JL'),
#     ('stim_visual_JL', (0, 0.5), 'stim_visual_JL'),

#     # regular ones, around response
#     ('resp_sound_LS', (-0.5, 0.5), 'resp_sound_LS'),
#     ('resp_image_LS', (-0.5, 0.5), 'resp_image_LS'),
#     ('resp_text_LS', (-0.5, 0.5), 'resp_text_LS'),
#     ('resp_visual_LS', (-0.5, 0.5), 'resp_visual_LS')
# ]

# out_f = os.path.join(out_path, 'sig_indices.json')
# sig_idx = get_sig_dict(mask, combos)

# sig_all = get_conjunctions(sig_idx)

# save_sig(sig_all, out_f)
# print('Done')