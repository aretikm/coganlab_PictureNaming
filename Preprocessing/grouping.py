import logging # FIGURE OUT LOGGING
logging.basicConfig(filename="grouping.log", level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

import utils.group as group
import utils.config as config
import utils.preproc_helpers as ph

from ieeg.io import get_data
import os

import mne
mne.viz.set_3d_backend('pyvistaqt')

from itertools import product
# for running many conds
plot_onsets = False
plot_brains = False
plot_traces = False
check_half_subs = False
debug = False
print_lengths = True
plot_avg_HG_on_brain = True

sig = {} # holds the set of significant electrode indices
epo = {} # holds the epoch data for plotting the waveform

# all base epochs
epochs = tuple(e for e in ["Response"] + ["GoCue"] + list(map("/".join, product(['Stimulus/image', 'Stimulus/text', 'Stimulus/sound'], ['JustListen', 'ListenSpeak']))))
ep = ph.zip_epochs(epochs)
e, t, names = zip(*ep)

conds = list(names)
conds.append("pre_resp")
# by default, aud, image, and text are all calculated from 0 to 0.5s, so removing these below for now.
# conds.append("post_aud")
# conds.append("post_image")
# conds.append("post_text")
conds.append("post_go")
conds.append("post_resp")

layout = get_data("PictureNaming", root=config.LAB_root)
print(layout)

if not debug:
    for cond in conds:
        logging.info(f"Loading stats for {cond}")

        # data_sig is len significant,
        # sorted_idx is indices in data,
        # chans_idx is indices in LARGE dataset
        if cond == "pre_resp": # 0.5s before resp onset
            data_orig = group.load_stats(layout, 'mask', "resp")
            data, _, chans_idx = group.sort_onsets(data_orig, time_range=(-0.5, 0))
            data_epo = group.load_stats(layout, 'zscore', 'resp')
        elif cond == 'post_resp': # 0 to 1.5 seconds after resp onset - CHANGING TO 0.5
            data_orig = group.load_stats(layout, 'mask', 'resp')
            data, _, chans_idx = group.sort_onsets(data_orig, time_range=(-0.5, 0.5)) # LEYAO'S PAPER USED 0-0.5s
            data_epo = group.load_stats(layout, 'zscore', 'resp')
        elif cond == 'post_resp2': # 0 to 0.5 s
            data_orig = group.load_stats(layout, 'mask', 'resp')
            data, _, chans_idx = group.sort_onsets(data_orig, time_range=(0, 0.5))
            data_epo = group.load_stats(layout, 'zscore', 'resp')
        elif cond == "post_go": # 0.5s before resp onset
            data_orig = group.load_stats(layout, 'mask', "go")
            data, _, chans_idx = group.sort_onsets(data_orig, time_range=(0, 0.5))
            data_epo = group.load_stats(layout, 'zscore', 'go')
        elif cond == "post_aud": # 0.55 second after stimulus onset - JL condition
            # shortest aud stim is 0.55 seconds and I don't want any delay condition
            data_orig = group.load_stats(layout, 'mask', 'stim_sound_LS')
            data, _, chans_idx = group.sort_onsets(data_orig, time_range=(0, 0.55))
            data_epo = group.load_stats(layout, 'zscore', 'stim_sound_LS')
        elif cond == "post_image": # 1 second after stimulus onset - JL condition
            # all images shown for 1 second
            data_orig = group.load_stats(layout, 'mask', 'stim_image_LS')
            data, _, chans_idx = group.sort_onsets(data_orig, time_range=(0,0.55)) # changing to match timing for sound
            data_epo = group.load_stats(layout, 'zscore', 'stim_image_LS')
        elif cond == "post_text": # 1 second after stimulus onset - JL condition
            # all text stim displayed for 1 second
            data_orig = group.load_stats(layout, 'mask', 'stim_text_LS') 
            data, _, chans_idx = group.sort_onsets(data_orig, time_range=(0, 0.55)) # changing to match timing for sound
            data_epo = group.load_stats(layout, 'zscore', 'stim_text_LS')
        else:
            data_orig = group.load_stats(layout, 'mask', cond)
            data, sorted_idx, chans_idx = group.sort_onsets(data_orig)
            data_epo = group.load_stats(layout, 'zscore', cond)
        
        sig[cond] = chans_idx
        epo[cond] = data_epo # some epoch data has NaNs??

        if plot_onsets:
            logging.info(f"Plotting sorted onsets for {cond}")
            group.plot_onsets(layout, data, cond)
        if plot_brains:
            col = group.get_color_old(cond)
            fig = group.plot_brain(data_orig, chans_idx, cond_col=col)
            group.save_brain_plots(layout, fig, cond)
else:
    cond = ''
    data = group.load_stats(layout, 'mask', cond)
    data, sorted_idx, chans_idx = group.sort_onsets(data)


subs = group.get_unique_subs(data.labels[0])

if print_lengths:
    for key in sig.keys():
        print(f"# {key}: {len(sig[key])}")


##############################################################################################
##############################################################################################
##############################################################################################
###################################    SETS   #############################################
##############################################################################################
##############################################################################################
##############################################################################################

######## ALL STIMS #################### SHOULD THESE BE & OR |? changed all to OR but changing back to AND
stim_sound = sig['stim_sound_JL'] & sig['stim_sound_LS']
stim_image = sig['stim_image_JL'] & sig['stim_image_LS']
stim_text = sig['stim_text_JL'] & sig['stim_text_LS']
sig['stim_sound'] = stim_sound
sig['stim_image'] = stim_image
sig['stim_text'] = stim_text
print(f"difference in number of electrodes:\nstim_sound: &: {len(stim_sound)} |: {len(sig['stim_sound_JL'] | sig['stim_sound_LS'])}")
print(f"difference in number of electrodes:\nstim_image: &: {len(stim_image)} |: {len(sig['stim_image_JL'] | sig['stim_image_LS'])}")
print(f"difference in number of electrodes:\nstim_text: &: {len(stim_text)} |: {len(sig['stim_text_JL'] | sig['stim_text_LS'])}")

#################### SENSORIMOTOR ##########################
pre_artic = sig['post_go'] & sig['pre_resp'] # pre articulation. period after go cue and before response onset
sound_SM = stim_sound & pre_artic # sound sensorimotor
image_SM = stim_image & pre_artic # image sensorimotor
text_SM = stim_text & pre_artic # text sensorimotor
sig['sound_SM'] = sound_SM
sig['image_SM'] = image_SM
sig['text_SM'] = text_SM
visual_SM = pre_artic & (stim_image | stim_text) # visual SM where visual is text OR image

# UNIQUES: electrodes unique to specific modality
sound_SM_uniq = sound_SM.difference(image_SM, text_SM)
image_SM_uniq = image_SM.difference(sound_SM, text_SM)
text_SM_uniq = text_SM.difference(sound_SM, image_SM)

sensorimotor_all_conds = sound_SM & image_SM & text_SM

######## ALL ELECS ####################
#all_elecs = sig['resp'] | sig['go'] | sig['stim_image_JL'] | sig['stim_image_LS'] | sig['stim_sound_JL'] | sig['stim_sound_LS'] | sig['stim_text_JL'] | sig['stim_text_LS'] 

#################### SENSORY ##########################
sensory_sound = stim_sound - sound_SM
sensory_image = stim_image - image_SM
sensory_text = stim_text - text_SM
sensory_visual = (stim_image | stim_text) - visual_SM

#################### MOTOR ########################## - remove sound from these?
#motor_sound = sig['post_resp'] - sensory_sound - sound_SM
motor_sound = sig['post_resp'] - stim_sound
motor_image = sig['post_resp'] - stim_image - stim_sound
motor_text = sig['post_resp'] - stim_text - stim_sound
motor_visual = sig['post_resp'] - sensory_visual - visual_SM - stim_sound


# # TRYING OUT SMALLER TIME WINDOW
# motor_sound_short = sig['post_resp2'] - stim_sound
# motor_image_short = sig['post_resp2'] - stim_image - stim_sound
# motor_text_short = sig['post_resp2'] - stim_text - stim_sound
# motor_short = motor_sound & motor_image & motor_text

# messing around with visual motor, using OR vs AND
motor_visual_xor = (motor_image | motor_text) - sensory_sound
motor_xor = motor_sound & motor_visual_xor
motor_sound_uniq_xor = motor_sound - motor_visual_xor
motor_visual_uniq_xor = motor_visual_xor - motor_sound

motor_visual_AND = (motor_image & motor_text) - sensory_sound
motor_and = motor_sound & motor_visual_AND
motor_sound_uniq = motor_sound - motor_visual_AND
motor_visual_uniq = motor_visual_AND - motor_sound


##############################################################################################
###################################    BRAINS   #############################################
##############################################################################################
if plot_brains:
    #################### SENSORIMOTOR ##########################
    # fig = group.plot_brain(data_orig, sound_SM, group.get_color('sound'))
    # group.save_brain_plots(layout, fig, 'sound_SM')

    # fig = group.plot_brain(data_orig, image_SM, group.get_color('image'))
    # group.save_brain_plots(layout, fig, 'image_SM')

    # fig = group.plot_brain(data_orig, text_SM, group.get_color('text'))
    # group.save_brain_plots(layout, fig, 'text_SM')

    # fig = group.plot_brain(data_orig, visual_SM, group.get_color('visual')) # visual_SM is text OR image
    # group.save_brain_plots(layout, fig, 'visual_SM')

    # # UNIQUES: electrodes unique to specific modality - plotting all on brain
    # fig = group.plot_brain(data_orig, sound_SM_uniq, group.get_color('sound')) 
    # fig = group.plot_brain(data_orig, image_SM_uniq, group.get_color('image'), fig=fig) 
    # fig = group.plot_brain(data_orig, text_SM_uniq, group.get_color('text'), fig=fig)
    # group.save_brain_plots(layout, fig, 'SM_uniqs')

    # fig = group.plot_brain(data_orig, sensorimotor_all_conds, group.get_color('SM'))
    # group.save_brain_plots(layout, fig, 'sensorimotor')

    # ######## ALL STIMS #################### changed all to OR but changing back to AND
    # fig = group.plot_brain(data_orig, sig['stim_sound_JL'], group.get_color('sound', 0.2))
    # group.plot_brain(data_orig, sig['stim_sound_LS'], group.get_color('stim_sound', 1), fig=fig) #overlay
    # group.plot_brain(data_orig, stim_sound, group.get_color('both'), fig=fig)
    # group.save_brain_plots(layout, fig, 'stim_sound')

    # fig = group.plot_brain(data_orig, sig['stim_image_JL'], group.get_color('image', 0.2))
    # group.plot_brain(data_orig, sig['stim_image_LS'], group.get_color('image', 1), fig=fig) #overlay
    # group.plot_brain(data_orig, stim_image, group.get_color('both'), fig=fig)
    # group.save_brain_plots(layout, fig, 'stim_image')

    # fig = group.plot_brain(data_orig, sig['stim_text_JL'], group.get_color('text', 0.2))
    # group.plot_brain(data_orig, sig['stim_text_LS'], group.get_color('text', 1), fig=fig) #overlay
    # group.plot_brain(data_orig, stim_text, group.get_color('both'), fig=fig)
    # group.save_brain_plots(layout, fig, 'stim_text')

    # fig = group.plot_brain(data_orig, all_elecs, group.get_color('all'))
    # group.save_brain_plots(layout, fig, 'all_elecs')

    # #################### SENSORY ##########################
    # fig = group.plot_brain(data_orig, sensory_sound, group.get_color("sound"))
    # group.save_brain_plots(layout, fig, 'sensory_sound')

    # fig = group.plot_brain(data_orig, sensory_image, group.get_color("image"))
    # group.save_brain_plots(layout, fig, 'sensory_image')

    # fig = group.plot_brain(data_orig, sensory_text, group.get_color("text"))
    # group.save_brain_plots(layout, fig, 'sensory_text')

    # fig = group.plot_brain(data_orig, sensory_visual, group.get_color("visual"))
    # group.save_brain_plots(layout, fig, 'sensory_visual')

    # #################### MOTOR ##########################
    fig = group.plot_brain(data_orig, motor_sound, group.get_color("sound"))
    group.save_brain_plots(layout, fig, 'motor_sound')

    fig = group.plot_brain(data_orig, motor_image, group.get_color("image"))
    group.save_brain_plots(layout, fig, 'motor_image')

    fig = group.plot_brain(data_orig, motor_text, group.get_color("text"))
    group.save_brain_plots(layout, fig, 'motor_text')

    # shorter time windows
    # fig = group.plot_brain(data_orig, motor_sound_short, group.get_color("sound"))
    # group.save_brain_plots(layout, fig, 'motor_sound_short')

    # fig = group.plot_brain(data_orig, motor_image_short, group.get_color("image"))
    # group.save_brain_plots(layout, fig, 'motor_image_short')

    # fig = group.plot_brain(data_orig, motor_text_short, group.get_color("text"))
    # group.save_brain_plots(layout, fig, 'motor_text_short')

    # fig = group.plot_brain(data_orig, motor_short, group.get_color('motor'))
    # group.save_brain_plots(layout, fig, 'motor_short')

    # # VIS is XOR
    # fig = group.plot_brain(data_orig, motor_visual_xor, group.get_color("visual"))
    # group.save_brain_plots(layout, fig, 'motor_visual_xor')

    # fig = group.plot_brain(data_orig, motor_xor, group.get_color('motor'))
    # group.save_brain_plots(layout, fig, 'motor_xor')

    # # VIS is AND
    # fig = group.plot_brain(data_orig, motor_sound_uniq_xor, group.get_color('sound'))
    # group.plot_brain(data_orig, motor_visual_uniq_xor, group.get_color('visual'), fig=fig)
    # group.save_brain_plots(layout, fig, 'motor_uniqs_xor')

    # fig = group.plot_brain(data_orig, motor_visual_AND, group.get_color("visual"))
    # group.save_brain_plots(layout, fig, 'motor_visual_AND')

    fig = group.plot_brain(data_orig, motor_and, group.get_color('motor'))
    group.save_brain_plots(layout, fig, 'motor_and')

    # fig = group.plot_brain(data_orig, motor_sound_uniq, group.get_color('sound'))
    # group.plot_brain(data_orig, motor_visual_uniq, group.get_color('visual'), fig=fig)
    # group.save_brain_plots(layout, fig, 'motor_uniqs_and')
    pass


##############################################################################################
###################################    TRACES   #############################################
##############################################################################################
if plot_traces:
    # sensory - stim aligned
    fig = group.plot_wave(epo['stim_sound_LS'], sensory_sound, 'sensory_sound_LS', group.get_color('sound'), title='Sensory electrodes')
    # group.plot_wave(epo['stim_sound_JL'], sensory_sound, 'sensory_sound_JL', group.get_color('sound'), line_style='--', fig=fig)
    group.plot_wave(epo['stim_image_LS'], sensory_image, 'sensory_image_LS', group.get_color('image'), fig=fig)
    # group.plot_wave(epo['stim_image_JL'], sensory_image, 'sensory_image_JL', group.get_color('image'), line_style='--', fig=fig)
    group.plot_wave(epo['stim_text_LS'], sensory_text, 'sensory_text_LS', group.get_color('text'), fig=fig)
    # group.plot_wave(epo['stim_text_JL'], sensory_text, 'sensory_text_JL', group.get_color('text'), line_style='--', fig=fig)
    group.save_wave(layout, fig, 'sensory_stim_AIT')

    # sensorimotor - stim aligned
    fig = group.plot_wave(epo['stim_sound_LS'], sound_SM, 'sound SM', group.get_color('sound'), title='SM electrodes')
    group.plot_wave(epo['stim_image_LS'], image_SM, 'image SM', group.get_color('image'), fig=fig)
    group.plot_wave(epo['stim_text_LS'], text_SM, 'text SM', group.get_color('text'), fig=fig)
    group.save_wave(layout, fig, 'SM_stim_AIT')

    # motor - resp aligneds
    fig = group.plot_wave(epo['resp'], motor_sound, 'motor_sound', group.get_color('sound'), title='Motor Electrodes')
    group.plot_wave(epo['resp'], motor_image, 'motor_image', group.get_color('image'), fig=fig)
    group.plot_wave(epo['resp'], motor_text, 'motor_text', group.get_color('text'), fig=fig)
    group.save_wave(layout, fig, 'motor_resp_AIT')

    # # MOTOR SHORT
    # fig = group.plot_wave(epo['resp'], motor_sound_short, 'motor_sound', group.get_color('sound'), title='Motor Electrodes')
    # group.plot_wave(epo['resp'], motor_image_short, 'motor_image', group.get_color('image'), fig=fig)
    # group.plot_wave(epo['resp'], motor_text_short, 'motor_text', group.get_color('text'), fig=fig)
    # group.save_wave(layout, fig, 'motor_resp_AIT_shortwindow')

    # SM - resp aligned
    fig = group.plot_wave(epo['resp'], sound_SM, 'sound_SM_respEpoch', group.get_color('sound'), title="SM electrodes")
    group.plot_wave(epo['resp'], image_SM, 'image_SM_respEpoch', group.get_color('image'), fig=fig)
    group.plot_wave(epo['resp'], text_SM, 'text_SM_respEpoch', group.get_color('text'), fig=fig)
    group.save_wave(layout, fig, 'SM_resp_AIT')


    ###### MODLITY ON SAME PLOT, SPLIT BY CONDITION ###############
    ### AUD
    fig = group.plot_wave(epo['stim_sound_LS'], sensory_sound, 'sensory', group.get_color('stim'), title='Auditory Condition')
    group.plot_wave(epo['stim_sound_LS'], sound_SM, 'SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['stim_sound_LS'], motor_sound, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'stim_aud')

    fig = group.plot_wave(epo['resp'], sensory_sound, 'sensory', group.get_color('stim'), title='Auditory Condition')
    group.plot_wave(epo['resp'], sound_SM, 'SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['resp'], motor_sound, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'resp_aud')


    ### IMAGE
    fig = group.plot_wave(epo['stim_image_LS'], sensory_image, 'sensory', group.get_color('stim'), title='Image Condition')
    group.plot_wave(epo['stim_image_LS'], image_SM, 'SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['stim_image_LS'], motor_image, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'stim_image')

    fig = group.plot_wave(epo['resp'], sensory_image, 'sensory', group.get_color('stim'), title='Image Condition')
    group.plot_wave(epo['resp'], image_SM, 'SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['resp'], motor_image, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'resp_image')


    ### TEXT
    fig = group.plot_wave(epo['stim_text_LS'], sensory_text, 'sensory', group.get_color('stim'), title='Text Condition')
    group.plot_wave(epo['stim_text_LS'], text_SM, 'SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['stim_text_LS'], motor_text, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'stim_text')

    fig = group.plot_wave(epo['resp'], sensory_text, 'sensory', group.get_color('stim'), title='Text Condition')
    group.plot_wave(epo['resp'], text_SM, 'SM', group.get_color('SM'), fig=fig)
    group.plot_wave(epo['resp'], motor_text, 'motor', group.get_color('motor'), fig=fig)
    group.save_wave(layout, fig, 'resp_text')    

    ### VISUAL
    ######### NEED TO FIGURE OUT WHAT EPO TO PLOT. MAYBE COMBINE EPOS FROM VIS? OR MAYBE DO RUN THE TIMEPERM STUFF ON VISUAL AS A CONDITION
    # fig = group.plot_wave(epo[''], sensory_visual, 'sensory', group.get_color('stim'), title='Text Condition')
    # group.plot_wave(epo[''], visual_SM, 'SM', group.get_color('SM'), fig=fig)
    # group.plot_wave(epo[''], motor_visual, 'motor', group.get_color('motor'), fig=fig)
    # group.save_wave(layout, fig, 'stim_visual')

    # fig = group.plot_wave(epo['resp'], sensory_visual, 'sensory', group.get_color('stim'), title='Text Condition')
    # group.plot_wave(epo['resp'], visual_SM, 'SM', group.get_color('SM'), fig=fig)
    # group.plot_wave(epo['resp'], motor_visual, 'motor', group.get_color('motor'), fig=fig)
    # group.save_wave(layout, fig, 'resp_visual')


##############################################################################################
###########################    AVG HG plotted on brain   #####################################
##############################################################################################
if plot_avg_HG_on_brain:
    # group.spatial_dynamics(layout,sig,epo,sig_conds=['sound_SM', 'image_SM', 'text_SM'],epo_conds=['stim_sound_LS', 'stim_image_LS', 'stim_text_LS'],pre_artic_window=(-0.5,0))
    group.spatial_dynamics(layout,sig,epo,sig_conds=['sound_SM', 'image_SM', 'text_SM'],epo_conds=['resp', 'resp', 'resp'],pre_artic_window=(-0.5,0), stat_type='zscore')
    epo_percent = {}
    epo_percent['resp'] = group.load_stats(layout, 'percent', 'resp')
    group.spatial_dynamics(layout,sig,epo_percent,sig_conds=['sound_SM', 'image_SM', 'text_SM'],epo_conds=['resp', 'resp', 'resp'],pre_artic_window=(-0.5,0), stat_type='percent')
##############################################################################################
#####################    Split subs in half to check subs   ##################################
##############################################################################################

if check_half_subs:
    half = int(len(subs) / 2)
    print(f"Going to Half: {half}")
    subjects = list(subs)
    first_subs = subjects[0:half]
    last_subs = subjects[half:]

    # for just the resp epoch rn, getting motor
    data_orig = group.load_stats(layout, 'mask', 'resp')
    data, _, chans_idx = group.sort_onsets(data_orig, time_range=(0, 0.5))

print("done")