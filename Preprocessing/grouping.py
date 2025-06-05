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
plot_brains = True #COME BACK 
plot_traces = True
plot_histograms = True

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
if plot_brains:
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

    pass


##############################################################################################
###################################    TRACES   #############################################
##############################################################################################
if plot_traces:
    conds = list(names)
    for cond in conds:
        epo[cond] = group.load_stats(layout, 'zscore', cond)

    epo_list_stim = ['stim_sound_LS', 'stim_image_LS', 'stim_text_LS', 'resp_sound_LS', 'resp_image_LS', 'resp_text_LS']
    sig_list = ['sensory_sound', 'sensory_image', 'sensory_text', 'motor_sound', 'motor_image', 'motor_text']
    color_list = ['sound', 'image', 'text']

    # sensory - stim aligned
    ylim_AIT = group.get_ylim([epo['stim_sound_LS'], epo['stim_image_LS'], epo['stim_text_LS'],
                               epo['resp_sound_LS'], epo['resp_image_LS'], epo['resp_text_LS']],
                               [sensory_sound, sensory_image, sensory_text,
                                motor_sound, motor_image, motor_text])
    fig = group.plot_wave(epo['stim_sound_LS'], sensory_sound, 'sensory_sound_LS', group.get_color('sound'), title='Sensory electrodes', ylim=ylim_AIT)
    group.plot_wave(epo['stim_image_LS'], sensory_image, 'sensory_image_LS', group.get_color('image'), fig=fig)
    group.plot_wave(epo['stim_text_LS'], sensory_text, 'sensory_text_LS', group.get_color('text'), fig=fig)
    group.save_wave(layout, fig, 'sensory_stim_AIT')
    # motor - resp aligneds
    fig = group.plot_wave(epo['resp_sound_LS'], motor_sound, 'motor_sound', group.get_color('sound'), title='Motor Electrodes', ylim = ylim_AIT)
    group.plot_wave(epo['resp_image_LS'], motor_image, 'motor_image', group.get_color('image'), fig=fig)
    group.plot_wave(epo['resp_text_LS'], motor_text, 'motor_text', group.get_color('text'), fig=fig)
    group.save_wave(layout, fig, 'motor_resp_AIT')

    # sensory - stim aligned
    ylim_AV = group.get_ylim([epo['stim_sound_LS'], epo['stim_visual_LS'],
                                   epo['resp_sound_LS'],epo['resp_visual_LS']],
                                   [sensory_sound, sensory_visual, 
                                    motor_sound, motor_visual])
    fig = group.plot_wave(epo['stim_sound_LS'], sensory_sound, 'sensory_sound_LS', group.get_color('sound'), title='Sensory electrodes', ylim=ylim_AV)
    group.plot_wave(epo['stim_visual_LS'], sensory_visual, 'sensory_visual_LS', group.get_color('visual'), fig=fig)
    group.save_wave(layout, fig, 'sensory_stim_AV')
    fig = group.plot_wave(epo['resp_sound_LS'], motor_sound, 'motor_sound', group.get_color('sound'), title='Motor Electrodes', ylim=ylim_AV)
    group.plot_wave(epo['resp_visual_LS'], motor_visual, 'motor_visual', group.get_color('visual'), fig=fig)
    group.save_wave(layout, fig, 'motor_resp_AV')


    # sensorimotor - stim aligned
    ylim_AIT_SM = group.get_ylim([epo['stim_sound_LS'], epo['stim_image_LS'], epo['stim_text_LS'],
                                       epo['resp_sound_LS'], epo['resp_image_LS'], epo['resp_text_LS']],
                                       [sound_SM, image_SM, text_SM,
                                        sound_SM, image_SM, text_SM])
    fig = group.plot_wave(epo['stim_sound_LS'], sound_SM, 'sound SM', group.get_color('sound'), title='SM electrodes', ylim=ylim_AIT_SM)
    group.plot_wave(epo['stim_image_LS'], image_SM, 'image SM', group.get_color('image'), fig=fig)
    group.plot_wave(epo['stim_text_LS'], text_SM, 'text SM', group.get_color('text'), fig=fig)
    group.save_wave(layout, fig, 'SM_stim_AIT')
    # SM - resp aligned
    fig = group.plot_wave(epo['resp_sound_LS'], sound_SM, 'sound_SM_respEpoch', group.get_color('sound'), title="SM electrodes", ylim=ylim_AIT_SM)
    group.plot_wave(epo['resp_image_LS'], image_SM, 'image_SM_respEpoch', group.get_color('image'), fig=fig)
    group.plot_wave(epo['resp_text_LS'], text_SM, 'text_SM_respEpoch', group.get_color('text'), fig=fig)
    group.save_wave(layout, fig, 'SM_resp_AIT')

    # sensorimotor - stim aligned
    ylim_AIT_SM = group.get_ylim([epo['stim_sound_LS'], epo['stim_image_LS'], epo['stim_text_LS'],
                                       epo['resp_sound_LS'], epo['resp_image_LS'], epo['resp_text_LS']],
                                       [sound_SM_uniq, image_SM_uniq, text_SM_uniq,
                                        sound_SM_uniq, image_SM_uniq, text_SM_uniq])
    fig = group.plot_wave(epo['stim_sound_LS'], sound_SM_uniq, 'sound SM_uniq', group.get_color('sound'), title='SM electrodes', ylim=ylim_AIT_SM)
    group.plot_wave(epo['stim_image_LS'], image_SM_uniq, 'image SM_uniq', group.get_color('image'), fig=fig)
    group.plot_wave(epo['stim_text_LS'], text_SM_uniq, 'text SM_uniq', group.get_color('text'), fig=fig)
    group.save_wave(layout, fig, 'SM_stim_uniq_AIT')
    # SM - resp aligned
    fig = group.plot_wave(epo['resp_sound_LS'], sound_SM_uniq, 'sound_SM_uniq_respEpoch', group.get_color('sound'), title="SM electrodes", ylim=ylim_AIT_SM)
    group.plot_wave(epo['resp_image_LS'], image_SM_uniq, 'image_SM_uniq_respEpoch', group.get_color('image'), fig=fig)
    group.plot_wave(epo['resp_text_LS'], text_SM_uniq, 'text_SM_uniq_respEpoch', group.get_color('text'), fig=fig)
    group.save_wave(layout, fig, 'SM_resp_uniq_AIT')

    #not unique AV
    ylim_AV_SM = group.get_ylim([epo['stim_sound_LS'], epo['stim_visual_LS'],
                                 epo['resp_sound_LS'], epo['resp_visual_LS']],
                                [sound_SM, visual_SM,
                                 sound_SM, visual_SM])
    fig = group.plot_wave(epo['stim_sound_LS'], sound_SM, 'sound SM', group.get_color('sound'), title='SM electrodes', ylim=ylim_AV_SM)
    group.plot_wave(epo['stim_visual_LS'], visual_SM, 'visual SM', group.get_color('visual'), fig=fig)
    group.save_wave(layout, fig, 'SM_stim_AV')

    fig = group.plot_wave(epo['resp_sound_LS'], sound_SM, 'sound_SM_respEpoch', group.get_color('sound'), title="SM electrodes", ylim=ylim_AV_SM)
    group.plot_wave(epo['resp_visual_LS'], visual_SM, 'visual_SM_respEpoch', group.get_color('visual'), fig=fig)
    group.save_wave(layout, fig, 'SM_resp_AV')

    # Unique AV
    ylim_AV_SM = group.get_ylim([epo['stim_sound_LS'], epo['stim_visual_LS'],
                                 epo['resp_sound_LS'], epo['resp_visual_LS']],
                                [sound_v_visual_SM, visual_v_sound_SM,
                                 sound_v_visual_SM, visual_v_sound_SM])
    fig = group.plot_wave(epo['stim_sound_LS'], sound_v_visual_SM, 'sound SM_uniq', group.get_color('sound'), title='SM electrodes', ylim=ylim_AV_SM)
    group.plot_wave(epo['stim_visual_LS'], visual_v_sound_SM, 'visual SM_uniq', group.get_color('visual'), fig=fig)
    group.save_wave(layout, fig, 'SM_stim_uniq_AV')

    fig = group.plot_wave(epo['resp_sound_LS'], sound_v_visual_SM, 'sound_SM_uniq_respEpoch', group.get_color('sound'), title="SM electrodes", ylim=ylim_AV_SM)
    group.plot_wave(epo['resp_visual_LS'], visual_v_sound_SM, 'visual_SM_respEpoch', group.get_color('visual'), fig=fig)
    group.save_wave(layout, fig, 'SM_resp_uniq_AV')

    ##### SM_Common electrodes
    ylim_AV_SM_c = group.get_ylim([epo['stim_sound_LS'], epo['stim_visual_LS'],
                                   epo['resp_sound_LS'], epo['resp_visual_LS']],
                                   [SM_common, SM_common,
                                    SM_common, SM_common])
    fig = group.plot_wave(epo['stim_sound_LS'], SM_common, 'SM_common_sound', group.get_color('sound'), title='SM Common, Stimulus Epoch', ylim=ylim_AV_SM_c)
    group.plot_wave(epo['stim_visual_LS'], SM_common, 'SM_common_visual', group.get_color('visual'), fig=fig)
    group.save_wave(layout, fig, "SM_stim_common_AV")
    
    fig=group.plot_wave(epo['resp_sound_LS'], SM_common, 'SM_common_sound', group.get_color('sound'), title='SM Common, Response Epoch', ylim=ylim_AV_SM_c)
    group.plot_wave(epo['resp_visual_LS'], SM_common, 'SM_common_visual', group.get_color('visual'), fig=fig)
    group.save_wave(layout, fig, "SM_resp_common_AV")

    ylim_AIT_SM_c = group.get_ylim([epo['stim_sound_LS'], epo['stim_image_LS'], epo['stim_text_LS'],
                                   epo['resp_sound_LS'], epo['resp_image_LS'], epo['resp_text_LS']],
                                   [SM_common, SM_common, SM_common,
                                    SM_common, SM_common, SM_common])
    fig = group.plot_wave(epo['stim_sound_LS'], SM_common, 'SM_common_sound', group.get_color('sound'), title='SM Common, Stimulus Epoch', ylim=ylim_AIT_SM_c)
    group.plot_wave(epo['stim_image_LS'], SM_common, 'SM_common_image', group.get_color('image'), fig=fig)
    group.plot_wave(epo['stim_text_LS'], SM_common, 'SM_common_text', group.get_color('text'), fig=fig)
    group.save_wave(layout, fig, "SM_stim_common_AIT")
    
    fig=group.plot_wave(epo['resp_sound_LS'], SM_common, 'SM_common_sound', group.get_color('sound'), title='SM Common, Response Epoch', ylim=ylim_AIT_SM_c)
    group.plot_wave(epo['resp_image_LS'], SM_common, 'SM_common_image', group.get_color('image'), fig=fig)
    group.plot_wave(epo['resp_text_LS'], SM_common, 'SM_common_text', group.get_color('text'), fig=fig)
    group.save_wave(layout, fig, "SM_resp_common_AIT")

    ### COMMON VS UNIQ
    ylim = group.get_ylim([epo['stim_sound_LS'], epo['stim_sound_LS'],
                                 epo['resp_sound_LS'], epo['resp_sound_LS']],
                                [SM_common, sound_v_visual_SM,
                                 SM_common, sound_v_visual_SM])
    fig = group.plot_wave(epo['stim_sound_LS'], SM_common, 'SM_common', group.get_color_old('sensorimotor'), title='Stim epoch Sound - Common SM electrodes vs Unique SM electrodes', ylim=ylim)
    group.plot_wave(epo['stim_sound_LS'], sound_v_visual_SM, 'Uniquely sound', group.get_color('sound'), fig=fig)
    group.save_wave(layout, fig, 'stim_common_v_sound')
    fig = group.plot_wave(epo['resp_sound_LS'], SM_common, 'SM_common', group.get_color_old('sensorimotor'), title='Resp epoch Sound - Common SM electrodes vs Unique SM electrodes', ylim=ylim)
    group.plot_wave(epo['resp_sound_LS'], sound_v_visual_SM, 'Uniquely sound', group.get_color('sound'), fig=fig)
    group.save_wave(layout, fig, 'resp_common_v_sound')

    # ylim=group.get_ylim([epo['stim_visual_LS'], epo['stim_visual_LS'],
    #                      epo['resp_visual_LS'], epo['resp_visual_LS']],
    #                      [SM_common, visual_v_sound_SM,
    #                       SM_common, visual_v_sound_SM])
    fig = group.plot_wave(epo['stim_visual_LS'], SM_common, 'SM_common', group.get_color_old('sensorimotor'), title='Stim epoch Visual - Common SM electrodes vs Unique SM electrodes', ylim=ylim)
    group.plot_wave(epo['stim_visual_LS'], visual_v_sound_SM, 'Uniquely visual', group.get_color('visual'), fig=fig)
    group.save_wave(layout, fig, 'stim_common_v_visual')
    fig = group.plot_wave(epo['resp_visual_LS'], SM_common, 'SM_common', group.get_color_old('sensorimotor'), title='Resp epoch Visual - Common SM electrodes vs Unique SM electrodes', ylim=ylim)
    group.plot_wave(epo['resp_visual_LS'], visual_v_sound_SM, 'Uniquely visual', group.get_color('visual'), fig=fig)
    group.save_wave(layout, fig, 'resp_common_v_visual')

    ### SAME EPO, CHANGE THE SIG ELECTRODES
    ylim = group.get_ylim([epo['stim_sound_LS'], epo['stim_sound_LS'], epo['stim_sound_LS'],
                                 epo['resp_sound_LS'], epo['resp_sound_LS'], epo['resp_sound_LS']],
                                [sound_v_visual_SM, visual_v_sound_SM, SM_common,
                                 sound_v_visual_SM, visual_v_sound_SM, SM_common])
    fig = group.plot_wave(epo['stim_sound_LS'], sound_v_visual_SM, 'Uniquely sound', group.get_color('sound'), title='Stim epoch Sound - Uniquely sound, Uniquely visual, common', ylim=ylim)
    group.plot_wave(epo['stim_sound_LS'], visual_v_sound_SM, 'Uniquely visual', group.get_color('visual'), fig=fig)
    group.plot_wave(epo['stim_sound_LS'], SM_common, 'SM_common', group.get_color_old('sensorimotor'), fig=fig)
    group.save_wave(layout, fig, 'stim_epoch_sound')
    fig = group.plot_wave(epo['resp_sound_LS'], sound_v_visual_SM, 'Uniquely sound', group.get_color('sound'), title='Resp epoch Sound - Uniquely sound, Uniquely visual, common', ylim=ylim)
    group.plot_wave(epo['resp_sound_LS'], visual_v_sound_SM, 'Uniquely visual', group.get_color('visual'), fig=fig)
    group.plot_wave(epo['resp_sound_LS'], SM_common, 'SM_common', group.get_color_old('sensorimotor'), fig=fig)
    group.save_wave(layout, fig, 'resp_epoch_sound')

    ylim = group.get_ylim([epo['stim_visual_LS'], epo['stim_visual_LS'], epo['stim_visual_LS'],
                                 epo['resp_visual_LS'], epo['resp_visual_LS'], epo['resp_visual_LS']],
                                [sound_v_visual_SM, visual_v_sound_SM, SM_common,
                                 sound_v_visual_SM, visual_v_sound_SM, SM_common])
    fig = group.plot_wave(epo['stim_visual_LS'], sound_v_visual_SM, 'Uniquely sound', group.get_color('sound'), title='Stim epoch Visual - Uniquely sound, Uniquely visual, common', ylim=ylim)
    group.plot_wave(epo['stim_visual_LS'], visual_v_sound_SM, 'Uniquely visual', group.get_color('visual'), fig=fig)
    group.plot_wave(epo['stim_visual_LS'], SM_common, 'SM_common', group.get_color_old('sensorimotor'), fig=fig)
    group.save_wave(layout, fig, 'stim_epoch_visual')
    fig = group.plot_wave(epo['resp_visual_LS'], sound_v_visual_SM, 'Uniquely sound', group.get_color('sound'), title='Resp epoch Visual - Uniquely sound, Uniquely visual, common', ylim=ylim)
    group.plot_wave(epo['resp_visual_LS'], visual_v_sound_SM, 'Uniquely visual', group.get_color('visual'), fig=fig)
    group.plot_wave(epo['resp_visual_LS'], SM_common, 'SM_common', group.get_color_old('sensorimotor'), fig=fig)
    group.save_wave(layout, fig, 'resp_epoch_visual')


    ###### MODLITY ON SAME PLOT, SPLIT BY CONDITION ###############
    ### AUD
    ylim_aud = group.get_ylim([epo['stim_sound_LS'], epo['stim_sound_LS'], epo['stim_sound_LS'],
                               epo['resp_sound_LS'], epo['resp_sound_LS'], epo['resp_sound_LS']],
                               [sensory_sound, sound_SM, motor_sound,
                                sensory_sound, sound_SM, motor_sound])
    fig = group.plot_wave(epo['stim_sound_LS'], sensory_sound, 'sensory', group.get_color('stim'), title='Auditory Condition', ylim=ylim_aud)
    group.plot_wave(epo['stim_sound_LS'], sound_SM, 'SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['stim_sound_LS'], motor_sound, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'stim_aud')
    fig = group.plot_wave(epo['resp_sound_LS'], sensory_sound, 'sensory', group.get_color('stim'), title='Auditory Condition', ylim=ylim_aud)
    group.plot_wave(epo['resp_sound_LS'], sound_SM, 'SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['resp_sound_LS'], motor_sound, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'resp_aud')

    ylim_aud = group.get_ylim([epo['stim_sound_LS'], epo['stim_sound_LS'], epo['stim_sound_LS'], epo['stim_sound_LS'],
                               epo['resp_sound_LS'], epo['resp_sound_LS'], epo['resp_sound_LS'], epo['resp_sound_LS']],
                               [sensory_sound, sound_v_visual_SM, SM_common, motor_sound,
                                sensory_sound, sound_v_visual_SM, SM_common, motor_sound])
    fig = group.plot_wave(epo['stim_sound_LS'], sensory_sound, 'sensory', group.get_color('stim'), title='Auditory Condition', ylim=ylim_aud)
    group.plot_wave(epo['stim_sound_LS'], sound_v_visual_SM, 'Uniquely Auditory SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['stim_sound_LS'], SM_common, 'Common SM', group.get_color_old('sensorimotor'), fig=fig)
    group.plot_wave(epo['stim_sound_LS'], motor_sound, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'stim_aud')
    fig = group.plot_wave(epo['resp_sound_LS'], sensory_sound, 'sensory', group.get_color('stim'), title='Auditory Condition', ylim=ylim_aud)
    group.plot_wave(epo['resp_sound_LS'], sound_v_visual_SM, 'Uniquely Auditory SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['resp_sound_LS'], motor_sound, 'motor', group.get_color('motor'), fig=fig)
    group.plot_wave(epo['resp_sound_LS'], SM_common, 'Common SM', group.get_color_old('sensorimotor'), fig=fig)
    group.save_wave(layout, fig, 'resp_aud')


    ### IMAGE
    ylim_image = group.get_ylim([epo['stim_image_LS'], epo['stim_image_LS'], epo['stim_image_LS'],
                                 epo['resp_image_LS'], epo['resp_image_LS'], epo['resp_image_LS']],
                                [sensory_image, image_SM, motor_image,
                                 sensory_image, image_SM, motor_image])
    fig = group.plot_wave(epo['stim_image_LS'], sensory_image, 'sensory', group.get_color('stim'), title='Image Condition', ylim=ylim_image)
    group.plot_wave(epo['stim_image_LS'], image_SM, 'SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['stim_image_LS'], motor_image, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'stim_image')

    fig = group.plot_wave(epo['resp_image_LS'], sensory_image, 'sensory', group.get_color('stim'), title='Image Condition', ylim=ylim_image)
    group.plot_wave(epo['resp_image_LS'], image_SM, 'SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['resp_image_LS'], motor_image, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'resp_image')


    ### TEXT
    ylim_text = group.get_ylim([epo['stim_text_LS'], epo['stim_text_LS'], epo['stim_text_LS'],
                                 epo['resp_text_LS'], epo['resp_text_LS'], epo['resp_text_LS']],
                                [sensory_text, text_SM, motor_text,
                                 sensory_text, text_SM, motor_text])
    fig = group.plot_wave(epo['stim_text_LS'], sensory_text, 'sensory', group.get_color('stim'), title='Text Condition', ylim=ylim_text)
    group.plot_wave(epo['stim_text_LS'], text_SM, 'SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['stim_text_LS'], motor_text, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'stim_text')

    fig = group.plot_wave(epo['resp_text_LS'], sensory_text, 'sensory', group.get_color('stim'), title='Text Condition', ylim=ylim_text)
    group.plot_wave(epo['resp_text_LS'], text_SM, 'SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['resp_text_LS'], motor_text, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'resp_text')    

    ### VISUAL
    ylim_visual = group.get_ylim([epo['stim_visual_LS'], epo['stim_visual_LS'], epo['stim_visual_LS'],
                                 epo['resp_visual_LS'], epo['resp_visual_LS'], epo['resp_visual_LS']],
                                [sensory_visual, visual_SM, motor_visual,
                                 sensory_visual, visual_SM, motor_visual])
    fig = group.plot_wave(epo['stim_visual_LS'], sensory_visual, 'sensory', group.get_color('stim'), title='Visual Condition', ylim=ylim_visual)
    group.plot_wave(epo['stim_visual_LS'], visual_SM, 'SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['stim_visual_LS'], motor_visual, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'stim_visual')

    fig = group.plot_wave(epo['resp_visual_LS'], sensory_visual, 'sensory', group.get_color('stim'), title='Visual Condition', ylim=ylim_visual)
    group.plot_wave(epo['resp_visual_LS'], visual_SM, 'SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['resp_visual_LS'], motor_visual, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'resp_visual')
    ylim_visual = group.get_ylim([epo['stim_visual_LS'], epo['stim_visual_LS'], epo['stim_visual_LS'], epo['stim_visual_LS'],
                                 epo['resp_visual_LS'], epo['resp_visual_LS'], epo['resp_visual_LS'], epo['resp_visual_LS']],
                                [sensory_visual, visual_v_sound_SM, SM_common, motor_visual,
                                 sensory_visual, visual_v_sound_SM, SM_common, motor_visual])
    fig = group.plot_wave(epo['stim_visual_LS'], sensory_visual, 'sensory', group.get_color('stim'), title='Visual Condition', ylim=ylim_visual)
    group.plot_wave(epo['stim_visual_LS'], visual_v_sound_SM, 'Uniquely Visual SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['stim_visual_LS'], SM_common, 'Common SM', group.get_color_old('sensorimotor'), fig=fig)
    group.plot_wave(epo['stim_visual_LS'], motor_visual, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'stim_visual')

    fig = group.plot_wave(epo['resp_visual_LS'], sensory_visual, 'sensory', group.get_color('stim'), title='Visual Condition', ylim=ylim_visual)
    group.plot_wave(epo['resp_visual_LS'], visual_v_sound_SM, 'Uniquely Visual SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['resp_visual_LS'], motor_visual, 'motor', group.get_color('motor'), fig=fig)
    group.plot_wave(epo['resp_visual_LS'], SM_common, 'Common SM', group.get_color_old('sensorimotor'), fig=fig)
    group.save_wave(layout, fig, 'resp_visual')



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


if plot_histograms:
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