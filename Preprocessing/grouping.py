import logging  # FIGURE OUT LOGGING
import os
import sys
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

import utils.group as group
import utils.config as config
import utils.preproc_helpers as ph
from utils.plotters import *
import pickle
from ieeg.arrays.label import LabeledArray
from itertools import product
from ieeg.io import get_data
import os
import json
import mne
import matplotlib.pyplot as plt
from load_and_group import *
from group import *
# from matplotlib_venn import venn2
debug = False

# from itertools import product
# # OPTIONS
reload_data = False
check_half_subs = False
print_lengths = False
plot_avg_HG_on_brain = False

# for running many conds
plot_onsets = False
brains = False 
traces = True
histograms = False
plot_outliers = False
remove_a1 = False
root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

sig = {} # holds the set of significant electrode indices
epo = {} # holds the epoch data for plotting the waveform
clean_path = os.path.join(root, 'derivatives', 'stats', 'group')
musc_path = os.path.join(root, 'derivatives', 'stats', 'group_WMusc')


# LOAD THE DATA IN
# sig_path = os.path.join(clean_path, 'sig_indices.pkl')
# with open(sig_path, 'rb') as f:
#     sig_clean = pickle.load(f)

# data_path = os.path.join(clean_path, 'data_orig.pkl')
# with open(data_path, 'rb') as f:
#     data_dict = pickle.load(f)
# data = LabeledArray.from_dict(data_dict)

sig = load_sig_idx(clean_path)

mask = load_stats(clean_path, 'mask')
data = mask['stim_sound_LS']
zscore_avg = load_stats(clean_path, 'zscore_avg')

if print_lengths:
    for key in sig.keys():
        print(f"# {key}: {len(sig[key])}")

from plotters import plot_brain
from group import get_color
all_elecs = list(range(0, len(data.labels[0])))
fig = plot_brain(data, all_elecs, (0, 0, 0))
# plot_brain(data, sig['stim_sound_JL'], get_color('sound'), fig=fig)

# from utils.plotters import plot_wave
# mask = load_stats(clean_path, 'mask')
# import matplotlib.pyplot as plt
# idxs = []
# for l in sig['stim_sound_JL']:
#     lab = mask.labels[1][l]
#     if '130' in lab and 'LOMI' in lab:
#         idxs.append(l)

# plot_wave(zscore_avg['stim_sound_JL'], idxs, 'stim_sound_JL', group.get_color('sound'), mask=mask['stim_sound_JL'], plot_individual=True)


ch_labels_roi,ch_labels_clean = group.chs2atlas(data.labels[0], atlas='.a2009s', spl='-')





## MANUAL MUSCLE CHAN REJECTION
#sig = group.manual_muscle_chan_removal(data_orig, sig, mode='some')


##############################################################################################
###################################    SETS   #############################################
##############################################################################################

# total = set(range(0, len(data))) # all electrodes. insignificant + significant

# sound_SM = sig['sound_SM_AV']
# vis_SM = sig['visual_SM_AV']
# common_SM = sig['SM_common_AV']
# fig = group.plot_brain(data, sound_SM, group.get_color('sound'))
# group.plot_brain(data, vis_SM, group.get_color('visual'), fig=fig)
# group.plot_brain(data, common_SM, group.get_color('sensorimotor'), fig=fig)

# fig = group.plot_brain(data, sig['all_elecs'], group.get_color('both'))


print("conjunctions done")
# group.make_venns_SM(root, sig_clean, 'clean')
# group.make_venns_SM(root, sig_musc, 'musc')

########################## TESTING NANLINS BRAIN PLOTTING FUNCTION ##########################
# idx_list = list(sig['SM_common_AIT'])
# labels = data.labels[0][idx_list]
# subs, chans = format_chans(labels, skip=False, split_on='-')
# all_coords = prep_brains(subs, chans)
# plot_brain_nanlin(all_coords, group.get_color('sensorimotor'))

##############################################################################################
###################################    BRAINS   #############################################
##############################################################################################
if brains:
    old=True
    if old:
        plot_sigs(root,data, sig, total)

        # SM_split_conditions(root, data, sig)
        # SM_uniq_conditions(root, data, sig)
        # SM_common_all(root, data, sig)

        # stims_split_conditions(root, data, sig)

        # sensory_split_conditions(root, data, sig)

        # motor_split_conditions(root, data, sig)
        # motor_uniq_conditions(root, data, sig)
        # motor_common_all(root, data, sig)
        
        # resp_split_conditions(root, data, sig)
        # resp_common_all(root, data, sig)
        
        # trial_split_conditions(root, data, sig)
        # trial_uniq_conditions(root, data, sig)
        # delay_split_conditions(root, data, sig)
        # delay_uniq_conditions(root, data, sig)
        # delay_common_all(root, data, sig)
        # delay_overlaps_modality_brain(root, data, sig)
        
    pass


##############################################################################################
###################################    TRACES   #############################################
##############################################################################################
if traces:
    # for cond in list(names):
    #     epo[cond] = group.load_stats(layout, 'zscore', cond)
    epo = zscore_avg

    old=True
    if old:
        # sensory electrodes and motor electrodes in stimulus-aligned and motor-aligned
        plot_sensory_motor(root, epo, sig)

        # sensorimotor electrodes in stimulus-aligned and motor-aligned
        plot_sensorimotor_sep(root, epo, sig)

        # unique by modality sensorimotor electrodes in stimulus-aligned and motor-aligned
        plot_sensorimotor_unique(root, epo, sig)

        # common sensorimotor electrodes in stimulus-aligned and motor-aligned
        plot_sensorimotor_common(root, epo, sig)

        # split each modality and plot sensory, SM, and motor
        plot_by_modality(root, epo, sig)

        # split each modality and plot sensory, SM unique, SM common, and motor
        plot_by_modality_2(root, epo, sig)

        # split by LS and JL
        plot_SM_LS_JL(root, epo, sig)
        plot_common_v_uniq(root, epo, sig)
    
        delay_overlaps_modality_trace(root, epo, sig)
        delay_traces(root, epo, sig)
        plot_delay_common_v_uniq(root, epo, sig)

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
    ch_labels_roi,ch_labels_clean = group.chs2atlas(data.labels[0])
    for cond in sig.keys():
        roi_counts = group.count_rois(ch_labels_roi, sig[cond])
        group.plot_hist(layout, roi_counts, group.get_color(cond), f"{cond}")


get_rois = True
if get_rois:
    path_dir ='/Users/areti/Library/CloudStorage/Box-Box/ECoG_Recon'

    ch_labels_roi,ch_labels_clean = group.chs2atlas(data_orig.labels[0], path_dir=path_dir)
    subjs_s, chans = group.format_chans(data_orig.labels[0], skip=False)
    
    # occipital electrodes
    occipital = []
    for i, ch in enumerate(chans):
        try:
            label = ch_labels_roi[ch]
            if 'LOcC' in label or 'MVOcC' in label:
                occipital.append(i)
        except KeyError as e:
            print(ch)
    sig['occipital'] = set(occipital)

    #VWFA electrodes
    vwfa = []
    for i, ch in enumerate(chans):
        try:
            label = ch_labels_roi[ch]
            if 'FuG' in label or 'LOcC' in label or 'ITG' in label or 'MTG' in label:
                vwfa.append(i)
        except KeyError as e:
            print(ch)
    sig['vwfa'] = set(vwfa)
    


    with open(os.path.join(stat_path, 'sig_indices.pkl'), 'rb') as f:
        existing_sig = pickle.load(f)
    existing_sig.update(sig)
    with open(os.path.join(stat_path, 'sig_indices.pkl'), 'wb') as f:
        pickle.dump(existing_sig, f)



if remove_a1:
    ch_labels_roi,ch_labels_clean = group.chs2atlas(data_orig.labels[0])
    sig_no_a1 = group.remove_A1(data_orig, ch_labels_roi, sig)
    
    do = False
    if do:
        for cond in list(names):
            epo[cond] = group.load_stats(layout, 'zscore', cond)
        plot_sensory_motor(layout, epo, sig_no_a1)

        # sensorimotor electrodes in stimulus-aligned and motor-aligned
        plot_sensorimotor_sep(layout, epo, sig_no_a1)

        # unique by modality sensorimotor electrodes in stimulus-aligned and motor-aligned
        plot_sensorimotor_unique(layout, epo, sig_no_a1)

        # common sensorimotor electrodes in stimulus-aligned and motor-aligned
        plot_sensorimotor_common(layout, epo, sig_no_a1)

        # split each modality and plot sensory, SM, and motor
        plot_by_modality(layout, epo, sig_no_a1)

        # split each modality and plot sensory, SM unique, SM common, and motor
        plot_by_modality_2(layout, epo, sig_no_a1)

        # split by LS and JL
        plot_SM_LS_JL(layout, epo, sig_no_a1)
        plot_common_v_uniq(layout, epo, sig_no_a1)

        delay_overlaps_modality_trace(layout, epo, sig_no_a1)
        delay_traces(layout, epo, sig_no_a1)
        plot_delay_common_v_uniq(layout, epo, sig_no_a1)

    # SM_split_conditions(layout, data_orig, sig_no_a1, directory='no_A1')
    # SM_uniq_conditions(layout, data_orig, sig_no_a1, directory='no_A1')
    # SM_common_all(layout, data_orig, sig_no_a1, directory='no_A1')
    # stims_split_conditions(layout, data_orig, sig_no_a1, directory='no_A1')
    # sensory_split_conditions(layout, data_orig, sig_no_a1, directory='no_A1')


##############################################################################################
#####################    Split subs in half to check subs   ##################################
##############################################################################################
if check_half_subs:
    subs = list(group.get_unique_subs(data_orig.labels[0]))
    subject = subs[2]
    condition = 'resp_image_LS'
    epo_data = group.load_stats(layout, 'zscore', condition)
    for sub in subs:
        # Get all channel labels for this subject
        chan_labels = data_orig.labels[0]
        subject_chan_indices = [i for i, ch in enumerate(chan_labels) if sub in ch]

        # Intersect with significant indices for the condition
        sensory = sig.get('sensory_image', set())
        sm = sig.get('image_SM', set())
        motor = sig.get('motor_image', set())
        delay = sig.get('delay_image_only', set())
        sensory = list(set(subject_chan_indices) & set(sensory))
        sm = list(set(subject_chan_indices) & set(sm))
        motor = list(set(subject_chan_indices) & set(motor))
        delay = list(set(subject_chan_indices) & set(delay))
        # Now plot only these indices
        
        if len(delay) != 0:
            ylim = group.get_ylim([epo_data] * 4, [sensory, sm, motor, delay])
            fig = group.plot_wave(data_epo=epo_data,sig_idx=sensory,cond='sensory',color=group.get_color('stim'), 
                                title=sub + ' - Resp Aligned')
            group.plot_wave(data_epo=epo_data,sig_idx=sm,cond='sm',color=group.get_color('SM'), 
                                fig=fig)
            group.plot_wave(data_epo=epo_data,sig_idx=motor,cond='motor',color=group.get_color('motor'), 
                                fig=fig)
            group.plot_wave(data_epo=epo_data,sig_idx=delay,cond='delay',color=group.get_color('delay'), 
                                fig=fig)


if plot_outliers:
    outliers = set([1760, 1761, 714, 1804, 1581, 1805, 1808, 732])
    group.plot_brain(data_orig, outliers, group.get_color('delay'))
    print("done")

    delay_overlaps_modality_brain(layout, data_orig, sig)
    delay_overlaps_modality_trace(layout, epo, sig)
    delay_traces(layout, epo, sig)