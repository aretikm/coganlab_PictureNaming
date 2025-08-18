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
import pickle
from ieeg.calc.mat import LabeledArray
from ieeg.io import get_data
import os

import mne
mne.viz.set_3d_backend('pyvistaqt')
debug = False

from itertools import product
# OPTIONS
reload_data = True
check_half_subs = False
print_lengths = True
plot_avg_HG_on_brain = False

# for running many conds
plot_onsets = False
plot_brains = True #COME BACK 
plot_traces = True
plot_histograms = True

# CONDS
epochs = tuple(e for e in ["Response"] + ["GoCue"] + list(map("/".join, product(['Stimulus', 'Response'], ['image', 'text', 'sound'], ['ListenSpeak', 'JustListen']))))
ep = ph.zip_epochs(epochs)
e, t, names = zip(*ep)
names = list(names)
  # visual resp condition - combines text and image

conds = names.copy()
conds.append("pre_resp")
conds.append("post_go")
# conds.append("post_resp")
names.append('stim_visual_LS')  # visual stim condition - combines text and image
names.append('resp_visual_LS')
conds.append('stim_visual_LS')  # visual stim condition - combines text and image
conds.append('resp_visual_LS')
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
##############################################################################################
##############################################################################################
###################################    SETS   #############################################
##############################################################################################
##############################################################################################
##############################################################################################

######## ALL STIMS #################### SHOULD THESE BE & OR |? changed all to OR but changing back to AND - or is not correct
new_sig = {}
stim_sound = sig['stim_sound_LS'] # & sig['stim_sound_JL']  
stim_image = sig['stim_image_LS'] # & sig['stim_image_JL'] 
stim_text = sig['stim_text_LS'] # & sig['stim_text_JL'] 
stim_visual = sig['stim_visual_LS']
new_sig['stim_sound'] = stim_sound
new_sig['stim_image'] = stim_image
new_sig['stim_text'] = stim_text
new_sig['stim_visual'] = stim_visual

#################### SENSORIMOTOR ##########################
pre_artic = sig['post_go'] & sig['pre_resp'] # pre articulation. period after go cue and before response onset
sound_SM = sig['stim_sound_LS'] & pre_artic # sound sensorimotor
image_SM = sig['stim_image_LS'] & pre_artic # image sensorimotor
text_SM = sig['stim_text_LS'] & pre_artic # text sensorimotor
visual_SM = sig['stim_visual_LS'] & pre_artic # visual sensorimotor, where visual is text and image
new_sig['sound_SM'] = sound_SM
new_sig['image_SM'] = image_SM
new_sig['text_SM'] = text_SM
new_sig['visual_SM'] = visual_SM
# visual_SM = pre_artic & (stim_image | stim_text) # visual SM where visual is text OR image

# UNIQUES: electrodes unique to specific modality
sound_SM_uniq = sound_SM.difference(image_SM, text_SM)
image_SM_uniq = image_SM.difference(sound_SM, text_SM)
text_SM_uniq = text_SM.difference(sound_SM, image_SM)
visual_v_sound_SM = visual_SM.difference(sound_SM)
sound_v_visual_SM = sound_SM.difference(visual_SM)
SM_common = sound_SM & visual_SM
SM_all = sound_SM | visual_SM
new_sig['visual_v_sound_SM'] = visual_v_sound_SM
new_sig['sound_v_visual_SM'] = sound_v_visual_SM
new_sig['SM_common'] = SM_common
new_sig['SM_all'] = SM_all
######## ALL ELECS ####################
all_elecs = set()
for key in sig.keys():
    all_elecs |= sig[key]

total = set(range(0, len(data_orig))) # all electrodes. insignificant + significant

#################### SENSORY ##########################
# sensory_sound = stim_sound - sound_SM # - 188 electrodes
sensory_sound = (sig['stim_sound_LS'] & sig['stim_sound_JL']) - sound_SM
# sensory_image = stim_image - image_SM # - 69 electrodes
sensory_image = (sig['stim_image_LS'] & sig['stim_image_JL']) - image_SM
# sensory_text = stim_text - text_SM # - 63 electrodes
sensory_text = (sig['stim_text_LS'] & sig['stim_text_JL']) - text_SM
sensory_visual = stim_visual - visual_SM 
new_sig['sensory_sound'] = sensory_sound
new_sig['sensory_image'] = sensory_image
new_sig['sensory_text'] = sensory_text
new_sig['sensory_visual'] = sensory_visual
#################### MOTOR ########################## - remove sound from these?
#motor_sound = sig['post_resp'] - sensory_sound - sound_SM
motor_sound = sig['resp_sound_LS'] - stim_sound - stim_text
motor_image = sig['resp_image_LS'] - stim_image - stim_sound
motor_text = sig['resp_text_LS'] - stim_text - stim_sound
motor_visual = sig['resp_visual_LS'] - stim_visual - stim_sound - stim_text
# motor_visual = sig['post_resp'] - sensory_visual - visual_SM - stim_sound DO LATER WITH VIS
new_sig['motor_sound'] = motor_sound
new_sig['motor_image'] = motor_image
new_sig['motor_text'] = motor_text
new_sig['motor_visual'] = motor_visual
motor = motor_sound & motor_visual
motor_ait = motor_sound & motor_text & motor_image
new_sig['motor'] = motor
motor_sound_uniq = motor_sound.difference(motor_image, motor_text)
motor_image_uniq = motor_image.difference(motor_sound, motor_text)
motor_text_uniq = motor_text.difference(motor_sound, motor_image)

visual_v_sound_motor = motor_visual.difference(motor_sound)
sound_v_visual_motor = motor_sound.difference(motor_visual)

resp_common_AIT = sig['resp_sound_LS'] & sig['resp_image_LS'] & sig['resp_text_LS']
resp_common_AV = sig['resp_sound_LS'] & sig['resp_visual_LS']

sound_trial = sig['stim_sound_LS'] & sig['resp_sound_LS']
image_trial = sig['stim_image_LS'] & sig['resp_image_LS']
text_trial = sig['stim_text_LS'] & sig['resp_text_LS']
visual_trial = sig['stim_visual_LS'] & sig['resp_visual_LS']

sound_trial_uniq = sound_trial.difference(image_trial, text_trial)
image_trial_uniq = image_trial.difference(sound_trial, text_trial)
text_trial_uniq = text_trial.difference(sound_trial, image_trial)

sound_v_visual_trial = sound_trial.difference(visual_trial)
visual_v_sound_trial = visual_trial.difference(sound_trial)



print("conjunctions done")

##############################################################################################
###################################    BRAINS   #############################################
##############################################################################################
if plot_brains:
    # #################### SENSORIMOTOR ##########################
    fig = group.plot_brain(data_orig, sound_SM, group.get_color('sound'))
    group.save_brain_plots(layout, fig, 'sound_SM')

    fig = group.plot_brain(data_orig, image_SM, group.get_color('image'))
    group.save_brain_plots(layout, fig, 'image_SM')

    fig = group.plot_brain(data_orig, text_SM, group.get_color('text'))
    group.save_brain_plots(layout, fig, 'text_SM')

    fig = group.plot_brain(data_orig, visual_SM, group.get_color('visual'))
    group.save_brain_plots(layout, fig, 'visual_SM')


    # # UNIQUES: electrodes unique to specific modality - plotting all on brain
    fig = group.plot_brain(data_orig, sound_SM_uniq, group.get_color('sound')) 
    group.plot_brain(data_orig, image_SM_uniq, group.get_color('image'), fig=fig) 
    group.plot_brain(data_orig, text_SM_uniq, group.get_color('text'), fig=fig)
    group.save_brain_plots(layout, fig, 'SM_uniqs_AIT')

    # # UNIQUES: plotting sound vs visual
    fig = group.plot_brain(data_orig, sound_v_visual_SM, group.get_color('sound'))
    group.plot_brain(data_orig, visual_v_sound_SM, group.get_color('visual'), fig=fig)
    group.save_brain_plots(layout, fig, 'SM_uniqs_AV')


    # # Common to all sensorimotor conditions
    fig = group.plot_brain(data_orig, SM_common, group.get_color_old('sensorimotor'))
    group.save_brain_plots(layout, fig, 'SM_common')

    fig = group.plot_brain(data_orig, SM_common, group.get_color_old('sensorimotor'))
    group.plot_brain(data_orig, sound_v_visual_SM, group.get_color('sound'), fig=fig)
    group.plot_brain(data_orig, visual_v_sound_SM, group.get_color('visual'), fig=fig)
    group.save_brain_plots(layout, fig, 'SM_uniqs_AV_Common')

    fig = group.plot_brain(data_orig, SM_all, group.get_color('sensorimotor'))
    group.save_brain_plots(layout, fig, 'SM_all')

    # ######## ALL STIMS #################### changed all to OR but changing back to AND
    # fig = group.plot_brain(data_orig, sig['stim_sound_JL'], group.get_color('sound', 0.2))
    # group.plot_brain(data_orig, sig['stim_sound_LS'], group.get_color('stim_sound', 1), fig=fig) #overlay
    # group.plot_brain(data_orig, stim_sound, group.get_color('both'), fig=fig)
    # group.save_brain_plots(layout, fig, 'stim_sound')
    fig = group.plot_brain(data_orig, sig['stim_sound_LS'], group.get_color('sound'))
    group.save_brain_plots(layout, fig, 'stim_sound')

    # fig = group.plot_brain(data_orig, sig['stim_image_JL'], group.get_color('image', 0.2))
    # group.plot_brain(data_orig, sig['stim_image_LS'], group.get_color('image', 1), fig=fig) #overlay
    # group.plot_brain(data_orig, stim_image, group.get_color('both'), fig=fig)
    # group.save_brain_plots(layout, fig, 'stim_image')
    fig = group.plot_brain(data_orig, sig['stim_image_LS'], group.get_color('image'))
    group.save_brain_plots(layout, fig, 'stim_image')

    # fig = group.plot_brain(data_orig, sig['stim_text_JL'], group.get_color('text', 0.2))
    # group.plot_brain(data_orig, sig['stim_text_LS'], group.get_color('text', 1), fig=fig) #overlay
    # group.plot_brain(data_orig, stim_text, group.get_color('both'), fig=fig)
    # group.save_brain_plots(layout, fig, 'stim_text')
    fig = group.plot_brain(data_orig, sig['stim_text_LS'], group.get_color('text'))
    group.save_brain_plots(layout, fig, 'stim_text')

    fig = group.plot_brain(data_orig, sig['stim_visual_LS'], group.get_color('visual'))
    group.save_brain_plots(layout, fig, 'stim_visual')

    fig = group.plot_brain(data_orig, all_elecs, group.get_color('all'))
    group.save_brain_plots(layout, fig, 'sig_elecs')

    fig = group.plot_brain(data_orig, total, group.get_color('all'))
    group.plot_brain(data_orig, all_elecs, group.get_color('both'), fig=fig)
    group.save_brain_plots(layout, fig, 'all_elecs')


    #################### SENSORY ##########################
    fig = group.plot_brain(data_orig, sensory_sound, group.get_color("sound"))
    group.save_brain_plots(layout, fig, 'sensory_sound')

    fig = group.plot_brain(data_orig, sensory_image, group.get_color("image"))
    group.save_brain_plots(layout, fig, 'sensory_image')

    fig = group.plot_brain(data_orig, sensory_text, group.get_color("text"))
    group.save_brain_plots(layout, fig, 'sensory_text')

    fig = group.plot_brain(data_orig, sensory_visual, group.get_color("visual"))
    group.save_brain_plots(layout, fig, 'sensory_visual')

    # #################### MOTOR ##########################
    fig = group.plot_brain(data_orig, motor_sound, group.get_color("sound"))
    group.save_brain_plots(layout, fig, 'motor_sound')

    fig = group.plot_brain(data_orig, motor_image, group.get_color("image"))
    group.save_brain_plots(layout, fig, 'motor_image')

    fig = group.plot_brain(data_orig, motor_text, group.get_color("text"))
    group.save_brain_plots(layout, fig, 'motor_text')

    fig = group.plot_brain(data_orig, motor_visual, group.get_color("visual"))
    group.save_brain_plots(layout, fig, 'motor_visual')

    fig = group.plot_brain(data_orig, motor, group.get_color('motor'))
    group.save_brain_plots(layout, fig, 'motor')

    fig = group.plot_brain(data_orig, motor_sound_uniq, group.get_color('sound')) 
    fig = group.plot_brain(data_orig, motor_image_uniq, group.get_color('image'), fig=fig) 
    fig = group.plot_brain(data_orig, motor_text_uniq, group.get_color('text'), fig=fig)
    group.save_brain_plots(layout, fig, 'motor_uniqs_AIT')

    # # UNIQUES: plotting sound vs visual
    fig = group.plot_brain(data_orig, sound_v_visual_motor, group.get_color('sound'))
    group.plot_brain(data_orig, visual_v_sound_motor, group.get_color('visual'), fig=fig)
    group.save_brain_plots(layout, fig, 'motor_uniqs_AV')


    ### JUST PLOT STRAIGHT UP FROM THE EPOCHS
    fig = group.plot_brain(data_orig, sig['resp_sound_LS'], group.get_color('sound'))
    group.save_brain_plots(layout, fig, 'resp_sound')
    fig = group.plot_brain(data_orig, sig['resp_image_LS'], group.get_color('image'))
    group.save_brain_plots(layout, fig, 'resp_image')
    fig = group.plot_brain(data_orig, sig['resp_text_LS'], group.get_color('text'))
    group.save_brain_plots(layout, fig, 'resp_text')

    fig = group.plot_brain(data_orig, resp_common_AIT, group.get_color('motor'))
    group.save_brain_plots(layout, fig, 'resp_AIT')

    fig = group.plot_brain(data_orig, resp_common_AV, group.get_color('motor'))
    group.save_brain_plots(layout, fig, 'resp_AV')

    fig = group.plot_brain(data_orig, sound_trial, group.get_color('sound'))
    group.save_brain_plots(layout, fig, 'auditory_trial')
    
    fig = group.plot_brain(data_orig, image_trial, group.get_color('image'))
    group.save_brain_plots(layout, fig, 'image_trial')

    fig = group.plot_brain(data_orig, text_trial, group.get_color('text'))
    group.save_brain_plots(layout, fig, 'text_trial')

    fig = group.plot_brain(data_orig, sound_trial_uniq, group.get_color('sound')) 
    fig = group.plot_brain(data_orig, image_trial_uniq, group.get_color('image'), fig=fig) 
    fig = group.plot_brain(data_orig, text_trial_uniq, group.get_color('text'), fig=fig)
    group.save_brain_plots(layout, fig, 'trial_uniqs_AIT')

    fig = group.plot_brain(data_orig, sound_v_visual_trial, group.get_color('sound'))
    fig = group.plot_brain(data_orig, visual_v_sound_trial, group.get_color('visual'), fig=fig) 
    group.save_brain_plots(layout, fig, 'trial_uniqs_AV')
    pass


##############################################################################################
###################################    TRACES   #############################################
##############################################################################################
if plot_traces:
    conds = list(names)
    for cond in conds:
        epo[cond] = group.load_stats(layout, 'zscore', cond)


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