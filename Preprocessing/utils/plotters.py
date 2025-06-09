import logging
logger = logging.getLogger(__name__)
# Helper functions for running grouping electrode stuff

try:
    import utils.config as config
    import utils.group as group
except ModuleNotFoundError:
    import sys
    directory ='C:\\Users\\akm87.DHE\\Documents\\github\\coganlab_PictureNaming\\Preprocessing\\utils\\'
    sys.path.append(directory)
    import config as config
    import utils.group as group

def get_conjunctions(sig):
    '''This function does conjunctions to keep this more organized and returns sig

    '''
    all_elecs = set()
    for key in sig.keys():
        all_elecs |= sig[key]

    ##### STIMS #####
    sig['stim_sound'] = sig['stim_sound_LS']
    sig['stim_image'] = sig['stim_image_LS']
    sig['stim_text'] = sig['stim_text_LS']
    sig['stim_visual'] = sig['stim_visual_LS']

    ##### SENSORIMOTOR #####
    sig['pre_artic'] = sig['post_go'] & sig['pre_resp'] # pre articulation. period after go cue and before response onset
    sig['sound_SM'] = sig['stim_sound_LS'] & sig['pre_artic'] # sound sensorimotor
    sig['image_SM'] = sig['stim_image_LS'] & sig['pre_artic'] # image sensorimotor
    sig['text_SM'] = sig['stim_text_LS'] & sig['pre_artic'] # text sensorimotor
    sig['visual_SM'] = sig['stim_visual_LS'] & sig['pre_artic'] # visual sensorimotor, where visual is text and image

    ##### SENSORY #####
    sig['sensory_sound'] = (sig['stim_sound_LS'] & sig['stim_sound_JL']) - sig['sound_SM']
    sig['sensory_image'] = (sig['stim_image_LS'] & sig['stim_image_JL']) - sig['image_SM']
    sig['sensory_text'] = (sig['stim_text_LS'] & sig['stim_text_JL']) - sig['text_SM']
    sig['sensory_visual'] = (sig['stim_visual_LS'] & sig['stim_visual_JL']) - sig['visual_SM']

    #### MOTOR ####
    sig['motor_sound'] = sig['resp_sound_LS'] - sig['stim_sound'] - sig['stim_text']
    sig['motor_image'] = sig['resp_image_LS'] - sig['stim_image'] - sig['stim_sound'] - sig['stim_text']
    sig['motor_text'] = sig['resp_text_LS'] - sig['stim_text'] - sig['stim_sound']
    sig['motor_visual'] = sig['resp_visual_LS'] - sig['stim_visual'] - sig['stim_sound'] - sig['stim_text']

    #### TRIAL ####
    sig['sound_trial'] = sig['stim_sound_LS'] & sig['resp_sound_LS']
    sig['image_trial'] = sig['stim_image_LS'] & sig['resp_image_LS']
    sig['text_trial'] = sig['stim_text_LS'] & sig['resp_text_LS']
    sig['visual_trial'] = sig['stim_visual_LS'] & sig['resp_visual_LS']


    #### UNIQUES #### (SET -)
    # SENSORIMOTOR #
    sig['sound_SM_AIT'] = sig['sound_SM'].difference(sig['image_SM'], sig['text_SM'])
    sig['image_SM_AIT'] = sig['image_SM'].difference(sig['sound_SM'], sig['text_SM'])
    sig['text_SM_AIT'] = sig['text_SM'].difference(sig['sound_SM'], sig['image_SM'])

    sig['visual_SM_AV'] = sig['visual_SM'].difference(sig['sound_SM'])
    sig['sound_SM_AV'] = sig['sound_SM'].difference(sig['visual_SM'])

    # MOTOR # 
    sig['sound_motor_AIT'] = sig['motor_sound'].difference(sig['motor_image'], sig['motor_text'])
    sig['image_motor_AIT'] = sig['motor_image'].difference(sig['motor_sound'], sig['motor_text'])
    sig['text_motor_AIT'] = sig['motor_text'].difference(sig['motor_sound'], sig['motor_image'])

    sig['sound_motor_AV'] = sig['motor_sound'].difference(sig['motor_visual'])
    sig['visual_motor_AV'] = sig['motor_visual'].difference(sig['motor_sound'])

    # TRIAL #
    sig['sound_trial_AIT'] = sig['sound_trial'].difference(sig['image_trial'], sig['text_trial'])
    sig['image_trial_AIT'] = sig['image_trial'].difference(sig['sound_trial'], sig['text_trial'])
    sig['text_trial_AIT'] = sig['text_trial'].difference(sig['sound_trial'], sig['image_trial'])

    sig['sound_trial_AV'] = sig['sound_trial'].difference(sig['visual_trial'])
    sig['visual_trial_AV'] = sig['visual_trial'].difference(sig['sound_trial'])

    #### COMMONS #### (SET &)
    sig['SM_common_AV'] = sig['sound_SM'] & sig['visual_SM']
    sig['SM_common_AIT'] = sig['sound_SM'] & sig['text_SM'] & sig['image_SM']

    sig['motor_common_AV'] = sig['motor_sound'] & sig['motor_visual']
    sig['motor_common_AIT'] = sig['motor_sound'] & sig['motor_image'] & sig['motor_text']

    sig['resp_common_AIT'] = sig['resp_sound_LS'] & sig['resp_image_LS'] & sig['resp_text_LS']
    sig['resp_common_AV'] = sig['resp_sound_LS'] & sig['resp_visual_LS']

    #### ALLS #### (SET |)
    sig['SM_all_AV'] = sig['sound_SM'] | sig['visual_SM']
    sig['SM_all_AIT'] = sig['sound_SM'] | sig['image_SM'] | sig['text_SM']

    sig['motor_all_AV'] = sig['motor_sound'] | sig['motor_visual']
    sig['motor_all_AIT'] = sig['motor_sound'] | sig['motor_text'] | sig['motor_image']

    return sig


##################### PLOT BRAINS #####################
def SM_split_conditions(layout, data_orig, sig):
    # #################### SENSORIMOTOR ##########################
    fig = group.plot_brain(data_orig, sig['sound_SM'], group.get_color('sound'))
    group.save_brain_plots(layout, fig, 'sound_SM')

    fig = group.plot_brain(data_orig, sig['image_SM'], group.get_color('image'))
    group.save_brain_plots(layout, fig, 'image_SM')

    fig = group.plot_brain(data_orig, sig['text_SM'], group.get_color('text'))
    group.save_brain_plots(layout, fig, 'text_SM')

    fig = group.plot_brain(data_orig, sig['visual_SM'], group.get_color('visual'))
    group.save_brain_plots(layout, fig, 'visual_SM')


def SM_uniq_conditions(layout, data_orig, sig):
    # # UNIQUES: electrodes unique to specific modality - plotting all on brain
    fig = group.plot_brain(data_orig, sig['sound_SM_AIT'], group.get_color('sound')) 
    group.plot_brain(data_orig, sig['image_SM_AIT'], group.get_color('image'), fig=fig) 
    group.plot_brain(data_orig, sig['text_SM_AIT'], group.get_color('text'), fig=fig)
    group.save_brain_plots(layout, fig, 'SM_uniqs_AIT')

    # # UNIQUES: plotting sound vs visual
    fig = group.plot_brain(data_orig, sig['sound_SM_AV'], group.get_color('sound'))
    group.plot_brain(data_orig, sig['visual_SM_AV'], group.get_color('visual'), fig=fig)
    group.save_brain_plots(layout, fig, 'SM_uniqs_AV')


def SM_common_all(layout, data_orig, sig):
    # # Common to all sensorimotor conditions
    fig = group.plot_brain(data_orig, sig['SM_common_AV'], group.get_color_old('sensorimotor'))
    group.save_brain_plots(layout, fig, 'SM_common_AV')

    fig = group.plot_brain(data_orig, sig['SM_common_AV'], group.get_color_old('sensorimotor'))
    group.plot_brain(data_orig, sig['sound_SM_AV'], group.get_color('sound'), fig=fig)
    group.plot_brain(data_orig, sig['visual_SM_AV'], group.get_color('visual'), fig=fig)
    group.save_brain_plots(layout, fig, 'SM_uniqs_AV_Common')

    fig = group.plot_brain(data_orig, sig['SM_all'], group.get_color('sensorimotor'))
    group.save_brain_plots(layout, fig, 'SM_all')


def stims_split_conditions(layout, data_orig, sig):
    fig = group.plot_brain(data_orig, sig['stim_sound_LS'], group.get_color('sound'))
    group.save_brain_plots(layout, fig, 'stim_sound')
    
    fig = group.plot_brain(data_orig, sig['stim_image_LS'], group.get_color('image'))
    group.save_brain_plots(layout, fig, 'stim_image')

    fig = group.plot_brain(data_orig, sig['stim_text_LS'], group.get_color('text'))
    group.save_brain_plots(layout, fig, 'stim_text')

    fig = group.plot_brain(data_orig, sig['stim_visual_LS'], group.get_color('visual'))
    group.save_brain_plots(layout, fig, 'stim_visual')


def plot_sigs(layout,data_orig, sig, total):
    fig = group.plot_brain(data_orig, sig['all_elecs'], group.get_color('all'))
    group.save_brain_plots(layout, fig, 'sig_elecs')

    fig = group.plot_brain(data_orig, total, group.get_color('all'))
    group.plot_brain(data_orig, sig['all_elecs'], group.get_color('both'), fig=fig)
    group.save_brain_plots(layout, fig, 'all_elecs')


def sensory_split_conditions(layout, data_orig, sig):
    fig = group.plot_brain(data_orig, sig['sensory_sound'], group.get_color("sound"))
    group.save_brain_plots(layout, fig, 'sensory_sound')

    fig = group.plot_brain(data_orig, sig['sensory_image'], group.get_color("image"))
    group.save_brain_plots(layout, fig, 'sensory_image')

    fig = group.plot_brain(data_orig, sig['sensory_text'], group.get_color("text"))
    group.save_brain_plots(layout, fig, 'sensory_text')

    fig = group.plot_brain(data_orig, sig['sensory_visual'], group.get_color("visual"))
    group.save_brain_plots(layout, fig, 'sensory_visual')


def motor_split_conditions(layout, data_orig, sig):
    fig = group.plot_brain(data_orig, sig['motor_sound'], group.get_color("sound"))
    group.save_brain_plots(layout, fig, 'motor_sound')

    fig = group.plot_brain(data_orig, sig['motor_image'], group.get_color("image"))
    group.save_brain_plots(layout, fig, 'motor_image')

    fig = group.plot_brain(data_orig, sig['motor_text'], group.get_color("text"))
    group.save_brain_plots(layout, fig, 'motor_text')

    fig = group.plot_brain(data_orig, sig['motor_visual'], group.get_color("visual"))
    group.save_brain_plots(layout, fig, 'motor_visual')


def motor_uniq_conditions(layout, data_orig, sig):
    fig = group.plot_brain(data_orig, sig['sound_motor_AIT'], group.get_color('sound')) 
    fig = group.plot_brain(data_orig, sig['image_motor_AIT'], group.get_color('image'), fig=fig) 
    fig = group.plot_brain(data_orig, sig['text_motor_AIT'], group.get_color('text'), fig=fig)
    group.save_brain_plots(layout, fig, 'motor_uniqs_AIT')

    # # UNIQUES: plotting sound vs visual
    fig = group.plot_brain(data_orig, sig['sound_motor_AV'], group.get_color('sound'))
    group.plot_brain(data_orig, sig['visual_motor_AV'], group.get_color('visual'), fig=fig)
    group.save_brain_plots(layout, fig, 'motor_uniqs_AV')


def motor_common_all(layout, data_orig, sig):
    fig = group.plot_brain(data_orig, sig['motor_common_AV'], group.get_color('motor'))
    group.save_brain_plots(layout, fig, 'motor_common_AV')
    fig = group.plot_brain(data_orig, sig['motor_all_AV'], group.get_color('motor'))
    group.save_brain_plots(layout, fig, 'motor_all_AV')

   
def resp_split_conditions(layout, data_orig, sig):
    fig = group.plot_brain(data_orig, sig['resp_sound_LS'], group.get_color('sound'))
    group.save_brain_plots(layout, fig, 'resp_sound')
    fig = group.plot_brain(data_orig, sig['resp_image_LS'], group.get_color('image'))
    group.save_brain_plots(layout, fig, 'resp_image')
    fig = group.plot_brain(data_orig, sig['resp_text_LS'], group.get_color('text'))
    group.save_brain_plots(layout, fig, 'resp_text')
    fig = group.plot_brain(data_orig, sig['resp_visual_LS'], group.get_color('text'))
    group.save_brain_plots(layout, fig, 'resp_visual')


def resp_common_all(layout, data_orig, sig):
    fig = group.plot_brain(data_orig, sig['resp_common_AIT'], group.get_color('motor'))
    group.save_brain_plots(layout, fig, 'resp_AIT')

    fig = group.plot_brain(data_orig, sig['resp_common_AV'], group.get_color('motor'))
    group.save_brain_plots(layout, fig, 'resp_AV')


def trial_split_conditions(layout, data_orig, sig):
    fig = group.plot_brain(data_orig, sig['sound_trial'], group.get_color('sound'))
    group.save_brain_plots(layout, fig, 'auditory_trial')
    
    fig = group.plot_brain(data_orig, sig['image_trial'], group.get_color('image'))
    group.save_brain_plots(layout, fig, 'image_trial')

    fig = group.plot_brain(data_orig, sig['text_trial'], group.get_color('text'))
    group.save_brain_plots(layout, fig, 'text_trial')
    
    fig = group.plot_brain(data_orig, sig['visual_trial'], group.get_color('text'))
    group.save_brain_plots(layout, fig, 'visual_trial')


def trial_uniq_conditions(layout, data_orig, sig):
    fig = group.plot_brain(data_orig, sig['sound_trial_AIT'], group.get_color('sound')) 
    fig = group.plot_brain(data_orig, sig['image_trial_AIT'], group.get_color('image'), fig=fig) 
    fig = group.plot_brain(data_orig, sig['text_trial_AIT'], group.get_color('text'), fig=fig)
    group.save_brain_plots(layout, fig, 'trial_uniqs_AIT')

    fig = group.plot_brain(data_orig, sig['sound_trial_AV'], group.get_color('sound'))
    fig = group.plot_brain(data_orig, sig['visual_trial_AV'], group.get_color('visual'), fig=fig) 
    group.save_brain_plots(layout, fig, 'trial_uniqs_AV')


##################### PLOT TRACES #####################
def plot_traces_helper(epo_dict, sig_list, cond_suffixes, layout,
                       title_stim='Sensory Electrodes', title_resp='Motor Electrodes',
                       fig_title=None, labels=None, colors=None):
    """
    Plot stim and resp aligned traces for a given list of condition suffixes.
    The epo_dict dictionary actually holds the data. The cond_suffixes list takes in the
    suffixes and adds 'stim' or 'resp' to the beginning to be able to find them in epo_dict.
    The sig_list should be the significant indices that I want to plot from the epochs. It
    should be 2x the length of the cond_suffixes list since cond_suffixes will use every string and add 'stim'
    or 'resp' to it.

    Args:
        epo_dict: dict mapping conditions keys (like 'stim_sound_LS') to LabeledArray object
        sig_list: list of significant indices
            - should be 2x length of cond_suffixes
            - order will dictate what idx are plotted on which plots
            - first half of idx will go on stim aligned plot, second on resp aligned plot
        cond_suffixes: list of strings like ['sound_LS', 'image_LS']
            - should be .5x length of sig_list
        layout: used for save_wave
        title_stim: plot title for stimulus aligned figure
        title_resp: plot title for response aligned figure
        fig_title: optional name for file to save figure to 
        labels: optional list of strings to use as line labels.
            - same length as sig_list
            - same order as sig_list
        colors: optional list of strings to use as colors for plotting
            - same length and order as sig_list and labels
    """
    import re

    assert len(sig_list) == 2 * len(cond_suffixes), "Need exactly 2 times the number of cond_suffixes for sig_list"
    if labels is not None:
        assert len(labels) == len(sig_list), 'Labels must be same length as sig_list'
    if colors is not None:
        assert len(colors) == len(cond_suffixes), 'Colors must be same length as cond_suffixes'

    # create the keys that I will use to index in epo_dict to get epochs
    stim_keys = [f'stim_{suffix}' for suffix in cond_suffixes]
    resp_keys = [f'resp_{suffix}' for suffix in cond_suffixes]

    # get epochs
    stim_epos = [epo_dict[k] for k in stim_keys]
    resp_epos = [epo_dict[k] for k in resp_keys]

    # get the sig indices to plot on each figure
    half = len(cond_suffixes)
    stim_sig = sig_list[:half]
    resp_sig = sig_list[half:]

    # get labels if passed in
    stim_labels = labels[:half] if labels else stim_keys
    resp_labels = labels[half:] if labels else resp_keys

    # get colors if passed in
    stim_colors = colors if colors else [group.get_color(re.search(r'(sound|image|text)', k).group(1)) for k in stim_keys]
    resp_colors = stim_colors
    
    # get shared ylim
    ylim = group.get_ylim(stim_epos + resp_epos, stim_sig + resp_sig)

    # plot stim_aligned
    fig_stim = None
    for i, key in enumerate(stim_keys):
        fig_stim = group.plot_wave(data_epo=epo_dict[key],
                                   sig_idx=stim_sig[i],
                                   cond=stim_labels[i],
                                   color=stim_colors[i], 
                                   fig=fig_stim,
                                   title=title_stim, 
                                   ylim=ylim)
        
    if fig_title is None:
        fig_title = '_'.join([c.split('_')[0] for c in cond_suffixes])
    group.save_wave(layout, fig_stim, 'stim_' + fig_title)

    fig_resp = None
    for i, key in enumerate(resp_keys):
        fig_resp = group.plot_wave(data_epo=epo_dict[key],
                                   sig_idx=resp_sig[i],
                                   cond=resp_labels[i],
                                   color=resp_colors[i],
                                   fig=fig_resp,
                                   title=title_resp,
                                   ylim=ylim)
    
    group.save_wave(layout, fig_stim, 'resp_' + fig_title)
    

