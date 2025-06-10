import logging  # FIGURE OUT LOGGING
import os

logs_dir = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(logs_dir, exist_ok=True)
log_path = os.path.join(logs_dir, "grouping.log")
lev = logging.INFO

# Remove all handlers associated with the root logger object
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

# Set mode='w' to overwrite the log file each time (reset)
file_handler = logging.FileHandler(log_path, mode='w')
file_handler.setLevel(lev)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)
logging.getLogger().addHandler(file_handler)
logging.getLogger().setLevel(lev)

import utils.group as group
import utils.config as config
import utils.preproc_helpers as ph
from utils.plotters import *
import pickle
from ieeg.calc.mat import LabeledArray
from ieeg.io import get_data
import os

import mne
mne.viz.set_3d_backend('pyvistaqt')
debug = False

from itertools import product
# OPTIONS
reload_data = False
check_half_subs = False
print_lengths = True
plot_avg_HG_on_brain = False

# for running many conds
plot_onsets = False
brains = False 
traces = True
histograms = False

# CONDS
epochs = tuple(
            list(map("/".join, product(['Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'Stimulus/visual'], ['ListenSpeak', 'JustListen']))) + 
            list(map("/".join, product(['Response/image', 'Response/text', 'Response/sound', 'Response/visual'], ['ListenSpeak'])))
        )
ep = ph.zip_epochs(epochs)
e, t, names = zip(*ep)
names = list(names)
  # visual resp condition - combines text and image

conds = names.copy()
conds.append("pre_resp")
conds.append("post_go")
conds.extend(['pre_resp', 'post_go', 'post_aud', 'post_image', 'post_text', 'post_visual', 'pre_go'])

layout = get_data("PictureNaming", root=config.LAB_root)
print(layout)

sig = {} # holds the set of significant electrode indices
epo = {} # holds the epoch data for plotting the waveform
stat_path = os.path.join(layout.root, 'derivatives', 'stats', 'group')
if reload_data:
    group.stat_loader_wrapper(layout, conds, stat_path, append=False)

# LOAD THE DATA IN
sig_path = os.path.join(stat_path, 'sig_indices.pkl')
with open(sig_path, 'rb') as f:
    sig = pickle.load(f)

data_path = os.path.join(stat_path, 'data_orig.pkl')
with open(data_path, 'rb') as f:
    data_dict = pickle.load(f)
data_orig = LabeledArray.from_dict(data_dict)

if print_lengths:
    for key in sig.keys():
        print(f"# {key}: {len(sig[key])}")


## MANUAL MUSCLE CHAN REJECTION
#sig = group.manual_muscle_chan_removal(data_orig, sig, mode='some')


##############################################################################################
###################################    SETS   #############################################
##############################################################################################

sig = get_conjunctions(sig)
total = set(range(0, len(data_orig))) # all electrodes. insignificant + significant


print("conjunctions done")

##############################################################################################
###################################    BRAINS   #############################################
##############################################################################################
if brains:
    old=False
    if old:
        plot_sigs(layout,data_orig, sig, total)

        SM_split_conditions(layout, data_orig, sig)
        SM_uniq_conditions(layout, data_orig, sig)
        SM_common_all(layout, data_orig, sig)

        stims_split_conditions(layout, data_orig, sig)

        sensory_split_conditions(layout, data_orig, sig)

        motor_split_conditions(layout, data_orig, sig)
        motor_uniq_conditions(layout, data_orig, sig)
        motor_common_all(layout, data_orig, sig)
        
        resp_split_conditions(layout, data_orig, sig)
        resp_common_all(layout, data_orig, sig)
        
        trial_split_conditions(layout, data_orig, sig)
        trial_uniq_conditions(layout, data_orig, sig)
    delay_split_conditions(layout, data_orig, sig)
    delay_uniq_conditions(layout, data_orig, sig)
    delay_common_all(layout, data_orig, sig)
    pass


##############################################################################################
###################################    TRACES   #############################################
##############################################################################################
if traces:
    for cond in list(names):
        epo[cond] = group.load_stats(layout, 'zscore', cond)
    old=False
    if old:
        # sensory electrodes and motor electrodes in stimulus-aligned and motor-aligned
        plot_sensory_motor(layout, epo, sig)

        # sensorimotor electrodes in stimulus-aligned and motor-aligned
        plot_sensorimotor_sep(layout, epo, sig)

        # unique by modality sensorimotor electrodes in stimulus-aligned and motor-aligned
        plot_sensorimotor_unique(layout, epo, sig)

        # common sensorimotor electrodes in stimulus-aligned and motor-aligned
        plot_sensorimotor_common(layout, epo, sig)

        # split each modality and plot sensory, SM, and motor
        plot_by_modality(layout, epo, sig)

        # split each modality and plot sensory, SM unique, SM common, and motor
        plot_by_modality_2(layout, epo, sig)

        # split by LS and JL
        plot_SM_LS_JL(layout, epo, sig)
        plot_common_v_uniq(layout, epo, sig)
    


##############################################################################################
###########################    AVG HG plotted on brain   #####################################
##############################################################################################
if plot_avg_HG_on_brain:
    # group.spatial_dynamics(layout,sig,epo,sig_conds=['sound_SM', 'image_SM', 'text_SM'],epo_conds=['stim_sound_LS', 'stim_image_LS', 'stim_text_LS'],pre_artic_window=(-0.5,0))
    epo = {}
    epo['resp'] = group.load_stats(layout, 'zscore', 'resp')
    group.spatial_dynamics(layout,sig,epo,sig_conds=['sound_SM', 'image_SM', 'text_SM'],epo_conds=['resp', 'resp', 'resp'],pre_artic_window=(-0.5,0), stat_type='zscore')
    epo_percent = {}
    epo_percent['resp'] = group.load_stats(layout, 'percent', 'resp')
    group.spatial_dynamics(layout,sig,epo_percent,sig_conds=['sound_SM', 'image_SM', 'text_SM'],epo_conds=['resp', 'resp', 'resp'],pre_artic_window=(-0.5,0), stat_type='percent')


if histograms:
    ch_labels_roi,ch_labels_clean = group.chs2atlas(data_orig.labels[0])
    for cond in new_sig.keys():
        roi_counts = group.count_rois(ch_labels_roi, new_sig[cond])
        group.plot_hist(layout, roi_counts, group.get_color(cond), f"{cond}")


##############################################################################################
#####################    Split subs in half to check subs   ##################################
##############################################################################################
if check_half_subs:
    for cond in ['resp_sound_LS', 'resp_image_LS']:
        epo[cond] = group.load_stats(layout, 'zscore', cond)
    chans = data_orig.labels[0] # all channels
    subs = group.get_unique_subs(chans)
    half = int(len(subs) / 2)
    print(f"Going to Half: {half}")
    subjects = list(subs)

    for sub in subjects:
        data_include = group.load_stats(layout, 'mask', 'resp_text_LS', include=[sub])
        data_exclude = group.load_stats(layout, 'mask', 'resp_text_LS', exclude=sub)
        epo_include = group.load_stats(layout, 'zscore', 'resp_text_LS', include=[sub])
        epo_exclude = group.load_stats(layout, 'zscore', 'resp_text_LS', exclude=sub)
        _, _, chans_include = group.sort_onsets(data_include, time_range=(-0.5, 0.5))
        _, _, chans_exclude = group.sort_onsets(data_exclude, time_range=(-0.5, 0.5))

        fig = group.plot_wave(epo['resp_sound_LS'], motor_sound, 'motor_sound', group.get_color('sound'), title='Motor Electrodes')
        group.plot_wave(epo['resp_image_LS'], motor_image, 'motor_image', group.get_color('image'), fig=fig)
        group.plot_wave(epo_include, (chans_include - stim_text - stim_sound), f'sub{sub}-only', group.get_color('text'), fig=fig)
        group.save_wave(layout, fig, f'individual')

        fig = group.plot_wave(epo['resp_sound_LS'], motor_sound, 'motor_sound', group.get_color('sound'), title='Motor Electrodes')
        group.plot_wave(epo['resp_image_LS'], motor_image, 'motor_image', group.get_color('image'), fig=fig)
        group.plot_wave(epo_exclude, (chans_exclude - stim_text - stim_sound), f'sub{sub}-not', group.get_color('text'), fig=fig)
        group.save_wave(layout, fig, f'excluded')

        print(sub)
        print('check')




print("done")

delay_overlaps_modality_brain(layout, data_orig, sig)
delay_overlaps_modality_trace(layout, epo, sig)
delay_traces(layout, epo, sig)