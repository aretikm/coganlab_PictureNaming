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
from ieeg.arrays.label import LabeledArray
from itertools import product
from ieeg.io import get_data
import os

import mne
mne.viz.set_3d_backend('pyvistaqt')
debug = False

# from itertools import product
# # OPTIONS
reload_data = False
check_half_subs = False
print_lengths = True
plot_avg_HG_on_brain = False

# for running many conds
plot_onsets = False
brains = False 
traces = False
histograms = False
plot_outliers = False
remove_a1 = False

# # CONDS
epochs = tuple(
            list(map("/".join, product(['Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'Stimulus/visual'], ['ListenSpeak', 'JustListen']))) + 
            list(map("/".join, product(['Response/image', 'Response/text', 'Response/sound', 'Response/visual'], ['ListenSpeak'])))
        )
ep = ph.zip_epochs(epochs)
e, t, names = zip(*ep)
names = list(names)
#   # visual resp condition - combines text and image

conds = names.copy()
conds.append("pre_resp")
conds.append("post_go")
conds.extend(['pre_resp', 'post_go', 'post_aud', 'post_image', 'post_text', 'post_visual', 'pre_go'])

layout = get_data("PictureNaming", root=config.LAB_root)
# print(layout)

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

load_zscore = False
# if load_zscore == True:
#     subjects = layout.get(return_type='id', target="subject")
#     subjects = [s for s in subjects if s not in config.BAD_PATIENTS]
#     ep = ('Stimulus/image/ListenSpeak', 'Stimulus/text/ListenSpeak', 'Stimulus/sound/ListenSpeak')
#     epochs, t, names = zip(*(ph.zip_epochs(ep)))
#     zscore = group.load_dict(layout, subjects, names, 'zscore')
#     from ieeg.arrays.label import combine
#     zscore = combine(zscore, [0, 3])
#     zscore_array = LabeledArray.from_dict(zscore)
#     times = Decode.get_times('stim')
#     new_time_labels = np.linspace(times[0], times[1], num=len(zscore_array.labels[4]))
#     # Convert to string labels if needed
#     new_time_labels = [float(f"{t:.2f}") for t in new_time_labels]

#     # Assign to axis 4
#     labels = list(zscore_array.labels) 
#     labels[4] = new_time_labels
#     print(labels)

#     trials = [int(l) for l in labels[3]]
#     labels[3] = trials
#     zscore_array.labels = tuple(labels)

#     zscore_path = os.path.join(stat_path, 'zscore')
#     zscore_array.tofile(zscore_path)
    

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
    delay_overlaps_modality_brain(layout, data_orig, sig)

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
    
        delay_overlaps_modality_trace(layout, epo, sig)
        delay_traces(layout, epo, sig)
        plot_delay_common_v_uniq(layout, epo, sig)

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