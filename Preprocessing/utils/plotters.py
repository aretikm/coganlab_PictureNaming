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
        if type(sig[key]) is not set:
            sig[key] = set(sig[key])
        all_elecs |= sig[key]
    sig['all_elecs'] = all_elecs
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

    #### DELAY ####
    sig['sound_delay'] = sig['post_aud'] & sig['pre_go']
    sig['image_delay'] = sig['post_image'] & sig['pre_go']
    sig['text_delay'] = sig['post_text'] & sig['pre_go']
    sig['visual_delay'] = sig['post_visual'] & sig['pre_go']


    #### UNIQUES #### (SET -)
    # STIM #
    sig['stim_sound_AIT'] = sig['stim_sound_LS'].difference(sig['stim_image_LS'], sig['stim_text_LS'])
    sig['stim_image_AIT'] = sig['stim_image_LS'].difference(sig['stim_sound_LS'], sig['stim_text_LS'])
    sig['stim_text_AIT'] = sig['stim_text_LS'].difference(sig['stim_sound_LS'], sig['stim_image_LS'])
    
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

    # DELAY #
    sig['sound_delay_AIT'] = sig['sound_delay'].difference(sig['image_delay'], sig['text_delay'])
    sig['image_delay_AIT'] = sig['image_delay'].difference(sig['sound_delay'], sig['text_delay'])
    sig['text_delay_AIT'] = sig['text_delay'].difference(sig['sound_delay'], sig['image_delay'])

    sig['sound_delay_AV'] = sig['sound_delay'].difference(sig['visual_delay'])
    sig['visual_delay_AV'] = sig['visual_delay'].difference(sig['sound_delay'])

    #### COMMONS #### (SET &)
    sig['SM_common_AV'] = sig['sound_SM'] & sig['visual_SM']
    sig['SM_common_AIT'] = sig['sound_SM'] & sig['text_SM'] & sig['image_SM']

    sig['motor_common_AV'] = sig['motor_sound'] & sig['motor_visual']
    sig['motor_common_AIT'] = sig['motor_sound'] & sig['motor_image'] & sig['motor_text']

    sig['resp_common_AIT'] = sig['resp_sound_LS'] & sig['resp_image_LS'] & sig['resp_text_LS']
    sig['resp_common_AV'] = sig['resp_sound_LS'] & sig['resp_visual_LS']

    sig['delay_common_AIT'] = sig['sound_delay'] & sig['image_delay'] & sig['text_delay']
    sig['delay_common_AV'] = sig['sound_delay'] & sig['visual_delay']

    #### ALLS #### (SET |)
    sig['SM_all_AV'] = sig['sound_SM'] | sig['visual_SM']
    sig['SM_all_AIT'] = sig['sound_SM'] | sig['image_SM'] | sig['text_SM']

    sig['motor_all_AV'] = sig['motor_sound'] | sig['motor_visual']
    sig['motor_all_AIT'] = sig['motor_sound'] | sig['motor_text'] | sig['motor_image']

    sig['delay_all_AIT'] = sig['sound_delay'] | sig['image_delay'] | sig['text_delay']
    sig['delay_all_AV'] = sig['sound_delay'] | sig['visual_delay']


    #### DELAY COMPARISONS ####
    # not split by common and unique
    sig['delay_SM_sound'] = sig['sound_delay'] & sig['sound_SM']
    sig['delay_motor_sound'] = sig['sound_delay'] & sig['motor_sound']
    sig['delay_sensory_sound'] = sig['sound_delay'] & sig['sensory_sound']
    sig['delay_sound_only'] = sig['sound_delay'].difference(sig['delay_SM_sound'], sig['delay_motor_sound'], sig['delay_sensory_sound'])


    sig['delay_SM_image'] = sig['image_delay'] & sig['image_SM']
    sig['delay_motor_image'] = sig['image_delay'] & sig['motor_image']
    sig['delay_sensory_image'] = sig['image_delay'] & sig['sensory_image']
    sig['delay_image_only'] = sig['image_delay'].difference(sig['delay_SM_image'], sig['delay_motor_image'], sig['delay_sensory_image'])

    sig['delay_SM_text'] = sig['text_delay'] & sig['text_SM']
    sig['delay_motor_text'] = sig['text_delay'] & sig['motor_text']
    sig['delay_sensory_text'] = sig['text_delay'] & sig['sensory_text']
    sig['delay_text_only'] = sig['text_delay'].difference(sig['delay_SM_text'], sig['delay_motor_text'], sig['delay_sensory_text'])

    sig['delay_SM_visual'] = sig['visual_delay'] & sig['visual_SM']
    sig['delay_motor_visual'] = sig['visual_delay'] & sig['motor_visual']
    sig['delay_sensory_visual'] = sig['visual_delay'] & sig['sensory_visual']
    sig['delay_visual_only'] = sig['visual_delay'].difference(sig['delay_SM_visual'], sig['delay_motor_visual'], sig['delay_sensory_visual'])

    #split by common and unique
    sig['delay_SM_sound_A'] = sig['sound_delay'] & sig['sound_SM_AV']
    sig['delay_SM_common_A'] = sig['sound_delay'] & sig['SM_common_AV'] 
    sig['delay_sound_only_A'] = sig['sound_delay'].difference(sig['delay_SM_sound_A'], sig['delay_SM_common_A'], sig['delay_motor_sound'], sig['delay_sensory_sound'])

    sig['delay_SM_visual_V'] = sig['visual_delay'] & sig['visual_SM_AV']
    sig['delay_SM_common_V'] = sig['visual_delay'] & sig['SM_common_AV'] 
    sig['delay_visual_only_v'] = sig['visual_delay'].difference(sig['delay_SM_visual_V'], sig['delay_SM_common_V'], sig['delay_motor_visual'], sig['delay_sensory_visual'])
    
    sig['pre_motor_sound'] = sig['resp_sound_pre'] - sig['sensory_sound'] - sig['sensory_text']
    sig['pre_motor_image'] = sig['resp_image_pre'] - sig['sensory_image'] - sig['stim_text_LS'] - sig['sensory_sound']
    sig['pre_motor_text'] = sig['resp_text_pre'] - sig['sensory_text'] - sig['sensory_sound']

    sig['pre_motor_all'] = sig['pre_motor_sound'] | sig['pre_motor_image'] | sig['pre_motor_text']
    sig['pre_motor_common'] = sig['pre_motor_sound'] & sig['pre_motor_image'] & sig['pre_motor_text']

    return sig


##################### PLOT BRAINS #####################
def SM_split_conditions(layout, data_orig, sig, directory=None):
    # #################### SENSORIMOTOR ##########################
    fig = group.plot_brain(data_orig, sig['sound_SM'], group.get_color('sound'))
    group.save_brain_plots(layout, fig, 'sound_SM', directory)

    fig = group.plot_brain(data_orig, sig['image_SM'], group.get_color('image'))
    group.save_brain_plots(layout, fig, 'image_SM', directory)

    fig = group.plot_brain(data_orig, sig['text_SM'], group.get_color('text'))
    group.save_brain_plots(layout, fig, 'text_SM', directory)

    fig = group.plot_brain(data_orig, sig['visual_SM'], group.get_color('visual'))
    group.save_brain_plots(layout, fig, 'visual_SM', directory)


def SM_uniq_conditions(layout, data_orig, sig, directory=None):
    # # UNIQUES: electrodes unique to specific modality - plotting all on brain
    fig = group.plot_brain(data_orig, sig['sound_SM_AIT'], group.get_color('sound')) 
    group.plot_brain(data_orig, sig['image_SM_AIT'], group.get_color('image'), fig=fig) 
    group.plot_brain(data_orig, sig['text_SM_AIT'], group.get_color('text'), fig=fig)
    group.save_brain_plots(layout, fig, 'SM_uniqs_AIT', directory)

    # # UNIQUES: plotting sound vs visual
    fig = group.plot_brain(data_orig, sig['sound_SM_AV'], group.get_color('sound'))
    group.plot_brain(data_orig, sig['visual_SM_AV'], group.get_color('visual'), fig=fig)
    group.save_brain_plots(layout, fig, 'SM_uniqs_AV', directory)


def SM_common_all(layout, data_orig, sig, directory=None):
    # # Common to all sensorimotor conditions
    fig = group.plot_brain(data_orig, sig['SM_common_AV'], group.get_color_old('sensorimotor'))
    group.save_brain_plots(layout, fig, 'SM_common_AV', directory)

    fig = group.plot_brain(data_orig, sig['SM_common_AV'], group.get_color_old('sensorimotor'))
    group.plot_brain(data_orig, sig['sound_SM_AV'], group.get_color('sound'), fig=fig)
    group.plot_brain(data_orig, sig['visual_SM_AV'], group.get_color('visual'), fig=fig)
    group.save_brain_plots(layout, fig, 'SM_uniqs_AV_Common', directory)

    fig = group.plot_brain(data_orig, sig['SM_all_AV'], group.get_color('sensorimotor'))
    group.save_brain_plots(layout, fig, 'SM_all', directory)


def stims_split_conditions(layout, data_orig, sig, directory=None):
    fig = group.plot_brain(data_orig, sig['stim_sound_LS'], group.get_color('sound'))
    group.save_brain_plots(layout, fig, 'stim_sound', directory)
    
    fig = group.plot_brain(data_orig, sig['stim_image_LS'], group.get_color('image'))
    group.save_brain_plots(layout, fig, 'stim_image', directory)

    fig = group.plot_brain(data_orig, sig['stim_text_LS'], group.get_color('text'))
    group.save_brain_plots(layout, fig, 'stim_text', directory)

    fig = group.plot_brain(data_orig, sig['stim_visual_LS'], group.get_color('visual'))
    group.save_brain_plots(layout, fig, 'stim_visual', directory)


def plot_sigs(layout,data_orig, sig, total):
    fig = group.plot_brain(data_orig, sig['all_elecs'], group.get_color('all'))
    group.save_brain_plots(layout, fig, 'sig_elecs')

    fig = group.plot_brain(data_orig, total, group.get_color('all'))
    group.plot_brain(data_orig, sig['all_elecs'], group.get_color('both'), fig=fig)
    group.save_brain_plots(layout, fig, 'all_elecs')


def sensory_split_conditions(layout, data_orig, sig, directory=None):
    fig = group.plot_brain(data_orig, sig['sensory_sound'], group.get_color("sound"))
    group.save_brain_plots(layout, fig, 'sensory_sound', directory)

    fig = group.plot_brain(data_orig, sig['sensory_image'], group.get_color("image"))
    group.save_brain_plots(layout, fig, 'sensory_image', directory)

    fig = group.plot_brain(data_orig, sig['sensory_text'], group.get_color("text"))
    group.save_brain_plots(layout, fig, 'sensory_text', directory)

    fig = group.plot_brain(data_orig, sig['sensory_visual'], group.get_color("visual"))
    group.save_brain_plots(layout, fig, 'sensory_visual', directory)


def motor_split_conditions(layout, data_orig, sig, directory=None):
    fig = group.plot_brain(data_orig, sig['motor_sound'], group.get_color("sound"))
    group.save_brain_plots(layout, fig, 'motor_sound', directory)

    fig = group.plot_brain(data_orig, sig['motor_image'], group.get_color("image"))
    group.save_brain_plots(layout, fig, 'motor_image', directory)

    fig = group.plot_brain(data_orig, sig['motor_text'], group.get_color("text"))
    group.save_brain_plots(layout, fig, 'motor_text', directory)

    fig = group.plot_brain(data_orig, sig['motor_visual'], group.get_color("visual"))
    group.save_brain_plots(layout, fig, 'motor_visual', directory)


def motor_uniq_conditions(layout, data_orig, sig, directory=None):
    fig = group.plot_brain(data_orig, sig['sound_motor_AIT'], group.get_color('sound')) 
    fig = group.plot_brain(data_orig, sig['image_motor_AIT'], group.get_color('image'), fig=fig) 
    fig = group.plot_brain(data_orig, sig['text_motor_AIT'], group.get_color('text'), fig=fig)
    group.save_brain_plots(layout, fig, 'motor_uniqs_AIT', directory)

    # # UNIQUES: plotting sound vs visual
    fig = group.plot_brain(data_orig, sig['sound_motor_AV'], group.get_color('sound'))
    group.plot_brain(data_orig, sig['visual_motor_AV'], group.get_color('visual'), fig=fig)
    group.save_brain_plots(layout, fig, 'motor_uniqs_AV', directory)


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


def delay_split_conditions(layout, data_orig, sig):
    fig = group.plot_brain(data_orig, sig['sound_delay'], group.get_color("sound"))
    group.save_brain_plots(layout, fig, 'delay_sound')

    fig = group.plot_brain(data_orig, sig['image_delay'], group.get_color("image"))
    group.save_brain_plots(layout, fig, 'delay_image')

    fig = group.plot_brain(data_orig, sig['text_delay'], group.get_color("text"))
    group.save_brain_plots(layout, fig, 'delay_text')

    fig = group.plot_brain(data_orig, sig['visual_delay'], group.get_color("visual"))
    group.save_brain_plots(layout, fig, 'delay_visual')


def delay_uniq_conditions(layout, data_orig, sig):
    fig = group.plot_brain(data_orig, sig['sound_delay_AIT'], group.get_color('sound')) 
    fig = group.plot_brain(data_orig, sig['image_delay_AIT'], group.get_color('image'), fig=fig) 
    fig = group.plot_brain(data_orig, sig['text_delay_AIT'], group.get_color('text'), fig=fig)
    group.save_brain_plots(layout, fig, 'delay_uniqs_AIT')

    # # UNIQUES: plotting sound vs visual
    fig = group.plot_brain(data_orig, sig['sound_delay_AV'], group.get_color('sound'))
    group.plot_brain(data_orig, sig['visual_delay_AV'], group.get_color('visual'), fig=fig)
    group.save_brain_plots(layout, fig, 'delay_uniqs_AV')


def delay_common_all(layout, data_orig, sig):
    fig = group.plot_brain(data_orig, sig['delay_common_AIT'], group.get_color('delay'))
    group.save_brain_plots(layout, fig, 'delay_common_AIT')

    fig = group.plot_brain(data_orig, sig['delay_common_AV'], group.get_color('delay'))
    group.save_brain_plots(layout, fig, 'delay_common_AV')

    fig = group.plot_brain(data_orig, sig['delay_all_AIT'], group.get_color('delay'))
    group.save_brain_plots(layout, fig, 'delay_all_AIT')

    fig = group.plot_brain(data_orig, sig['delay_all_AV'], group.get_color('delay'))
    group.save_brain_plots(layout, fig, 'delay_all_AV')

    fig = group.plot_brain(data_orig, sig['delay_all_AV'], group.get_color('delay', value=0.2))
    group.plot_brain(data_orig, sig['delay_common_AV'], group.get_color('delay'), fig=fig)
    group.save_brain_plots(layout, fig, 'delay_common_all_overlay_AV')

    fig = group.plot_brain(data_orig, sig['delay_all_AIT'], group.get_color('delay', value=0.2))
    group.plot_brain(data_orig, sig['delay_common_AIT'], group.get_color('delay'), fig=fig)
    group.save_brain_plots(layout, fig, 'delay_common_all_overlay_AIT')

    fig = group.plot_brain(data_orig, sig['delay_common_AV'], group.get_color('both'))
    group.plot_brain(data_orig, sig['sound_delay_AV'], group.get_color('sound'), fig=fig)
    group.plot_brain(data_orig, sig['visual_delay_AV'], group.get_color('visual'), fig=fig)
    group.save_brain_plots(layout, fig, 'delay_uniqs_AV_Common')


##################### PLOT TRACES #####################
def plot_traces(layout, epo_dict, sig_list, cond_suffixes,
                title_stim='Sensory Electrodes', title_resp='Motor Electrodes',
                fig_title=None, labels=None, colors=None, ylim=None, xlim=None,
                plot_resp=True, directory=None, plot_individual=False):
    """
    Plot stim and resp aligned traces for a given list of condition suffixes.
    The epo_dict dictionary actually holds the data. The cond_suffixes list takes in the
    suffixes and adds 'stim' or 'resp' to the beginning to be able to find them in epo_dict.
    The sig_list should be the significant indices that I want to plot from the epochs. It
    should be 2x the length of the cond_suffixes list since cond_suffixes will use every string and add 'stim'
    or 'resp' to it.

    Args:
        layout: used for save_wave
        epo_dict: dict mapping conditions keys (like 'stim_sound_LS') to LabeledArray object
        sig_list: list of significant indices
            - should be 2x length of cond_suffixes
            - order will dictate what idx are plotted on which plots
            - first half of idx will go on stim aligned plot, second on resp aligned plot
        cond_suffixes: suffixes of epochs to plot
            - list of strings like ['sound_LS', 'image_LS']
            - should be .5x length of sig_list
        title_stim: plot title for stimulus aligned figure
        title_resp: plot title for response aligned figure
        fig_title: optional name for file to save figure to 
        labels: optional list of strings to use as line labels.
            - same length and order as cond_suffixes
        colors: optional list of strings to use as colors for plotting
            - same length and order as cond_suffixes and labels
    """
    import re

    assert len(sig_list) == 2 * len(cond_suffixes), "Need exactly 2 times the number of cond_suffixes for sig_list"
    if labels is not None:
        assert len(labels) == len(cond_suffixes), 'Labels must be same length as sig_list'
    if colors is not None:
        assert len(colors) == len(cond_suffixes), 'Colors must be same length as cond_suffixes'

    # create the keys that I will use to index in epo_dict to get epochs
    stim_keys = [f'stim_{suffix}' for suffix in cond_suffixes]
    resp_keys = [f'resp_{suffix}' for suffix in cond_suffixes]

    # get epochs
    stim_epos = [epo_dict[k] for k in stim_keys]
    if plot_resp:
        resp_epos = [epo_dict[k] for k in resp_keys]

    # get the sig indices to plot on each figure
    half = len(cond_suffixes)
    stim_sig = sig_list[:half]

    if plot_resp:
        resp_sig = sig_list[half:]

    # get labels if passed in
    stim_labels = labels if labels else stim_keys
    resp_labels = stim_labels

    # get colors if passed in
    stim_colors = colors if colors else [group.get_color(re.search(r'(sound|image|text|visual)', k).group(1)) for k in stim_keys]
    resp_colors = stim_colors
    
    # get shared ylim
    if ylim is None:
        if plot_resp:
            ylim = group.get_ylim(stim_epos + resp_epos, stim_sig + resp_sig)
        else:
            ylim = group.get_ylim(stim_epos, stim_sig)
    
    # plot stim_aligned
    fig_stim = None
    for i, key in enumerate(stim_keys):
        fig_stim = group.plot_wave(data_epo=epo_dict[key],
                                   sig_idx=stim_sig[i],
                                   cond=stim_labels[i],
                                   color=stim_colors[i], 
                                   fig=fig_stim,
                                   title=title_stim + ' - Stim Aligned', 
                                   ylim=ylim, xlim=(-0.5, 1),
                                   plot_individual=plot_individual)
        
    if fig_title is None:
        fig_title = '_'.join([c.split('_')[0] for c in cond_suffixes])
    group.save_wave(layout, fig_stim, 'stim_' + fig_title, directory=directory)

    fig_resp = None
    if plot_resp:
        for i, key in enumerate(resp_keys):
            fig_resp = group.plot_wave(data_epo=epo_dict[key],
                                    sig_idx=resp_sig[i],
                                    cond=resp_labels[i],
                                    color=resp_colors[i],
                                    fig=fig_resp,
                                    title=title_resp + ' - Resp Aligned',
                                    ylim=ylim, xlim=(-1,1),
                                    plot_individual=plot_individual)
        
        group.save_wave(layout, fig_resp, 'resp_' + fig_title, directory=directory)

    return ylim
    

def plot_sensory_motor(layout, epo, sig):
    cond_suffixes=['sound_LS', 'image_LS', 'text_LS']
    sig_list=[sig['sensory_sound'], sig['sensory_image'], sig['sensory_text'], sig['motor_sound'], sig['motor_image'], sig['motor_text']]
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=sig_list,
                cond_suffixes=cond_suffixes,
                title_stim='Sensory Electrodes',
                title_resp='Motor Electrodes',
                fig_title='AIT')
    
    cond_suffixes=['sound_LS', 'visual_LS']
    sig_list=[sig['sensory_sound'], sig['sensory_visual'], sig['motor_sound'], sig['motor_visual']]
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=sig_list,
                cond_suffixes=cond_suffixes,
                title_stim='Sensory Electrodes',
                title_resp='Motor Electrodes',
                fig_title='AV')


def plot_sensorimotor_sep(layout, epo, sig):
    cond_suffixes=['sound_LS', 'image_LS', 'text_LS']
    sig_list=[sig['sound_SM'], sig['image_SM'], sig['text_SM'], sig['sound_SM'], sig['image_SM'], sig['text_SM']]
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=sig_list,
                cond_suffixes=cond_suffixes,
                title_stim='SM Electrodes',
                title_resp='SM Electrodes',
                fig_title='SM_AIT')
    
    cond_suffixes=['sound_LS', 'visual_LS']
    sig_list=[sig['sound_SM'], sig['visual_SM'], sig['sound_SM'], sig['visual_SM']]
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=sig_list,
                cond_suffixes=cond_suffixes,
                title_stim='SM Electrodes',
                title_resp='SM Electrodes',
                fig_title='SM_AV')
    

def plot_sensorimotor_unique(layout, epo, sig):
    cond_suffixes=['sound_LS', 'image_LS', 'text_LS']
    sig_list=[sig['sound_SM_AIT'], sig['image_SM_AIT'], sig['text_SM_AIT'], sig['sound_SM_AIT'], sig['image_SM_AIT'], sig['text_SM_AIT']]
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=sig_list,
                cond_suffixes=cond_suffixes,
                title_stim='SM Electrodes',
                title_resp='SM Electrodes',
                labels=['Unique Aud SM', 'Unique Image SM', 'Unique Text SM'],
                fig_title='SM_uniq_AIT')
    
    cond_suffixes=['sound_LS', 'visual_LS']
    sig_list=[sig['sound_SM_AV'], sig['visual_SM_AV'], sig['sound_SM_AV'], sig['visual_SM_AV']]
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=sig_list,
                cond_suffixes=cond_suffixes,
                title_stim='SM Electrodes',
                title_resp='SM Electrodes',
                labels=['Unique Aud SM', 'Unique Visual SM'],
                fig_title='SM_uniq_AV')
    

def plot_sensorimotor_common(layout, epo, sig):
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['SM_common_AIT']] * 6,  # 3 per condition (stim + resp)
                cond_suffixes=['sound_LS', 'image_LS', 'text_LS'], 
                title_stim='Common SM electrodes',
                title_resp='Common SM electrodes',
                fig_title='SM_common_AIT', 
                labels=['Common SM sound epoch', 'Common SM image epoch', 'Common SM text epoch']
                )
    
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['SM_common_AV']] * 4,  # 3 per condition (stim + resp)
                cond_suffixes=['sound_LS', 'visual_LS'], 
                title_stim='Common SM electrodes',
                title_resp='Common SM electrodes',
                fig_title='SM_common_AV', 
                labels=['Common SM sound epoch', 'Common SM visual epoch']
                )


def plot_common_v_uniq(layout, epo, sig):
    ylim_sound = plot_traces(layout=layout,
                        epo_dict=epo,
                        sig_list=[sig['SM_common_AV'], sig['sound_SM_AV'], sig['SM_common_AV'], sig['sound_SM_AV']],
                        cond_suffixes=['sound_LS', 'sound_LS'],  # same condition, used twice (common vs unique)
                        title_stim='Sound - Common vs Unique SM electrodes, LS condition',
                        title_resp='Sound - Common vs Unique SM electrodes',
                        fig_title='common_v_uniq_A_LS',
                        labels=['SM_common', 'Uniquely sound'],
                        colors=[group.get_color_old('sensorimotor'), group.get_color('sound')])
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['SM_common_AV'], sig['sound_SM_AV']] * 2,
                cond_suffixes=['sound_JL', 'sound_JL'],  
                title_stim='Sound - Common vs Unique SM electrodes, JL Condition',
                title_resp='Sound - Common vs Unique SM electrodes',
                fig_title='common_v_uniq_A_JL',
                labels=['SM_common', 'Uniquely sound'],
                colors=[group.get_color_old('sensorimotor'), group.get_color('sound')],
                plot_resp=False,
                ylim=ylim_sound)
                     
    ylim_visual = plot_traces(layout=layout,
                            epo_dict=epo,
                            sig_list=[sig['SM_common_AV'], sig['visual_SM_AV'], sig['SM_common_AV'], sig['visual_SM_AV']],
                            cond_suffixes=['visual_LS', 'visual_LS'],  # same condition, used twice (common vs unique)
                            title_stim='Visual - Common vs Unique SM electrodes, LS condition',
                            title_resp='Visual - Common vs Unique SM electrodes',
                            fig_title='common_v_uniq_V_LS',
                            labels=['SM_common', 'Uniquely visual'],
                            colors=[group.get_color_old('sensorimotor'), group.get_color('visual')],
                            )
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['SM_common_AV'], sig['visual_SM_AV']] * 2,
                cond_suffixes=['visual_JL', 'visual_JL'], 
                title_stim='Visual - Common vs Unique SM electrodes, JL condition',
                title_resp='Visual - Common vs Unique SM electrodes',
                fig_title='common_v_uniq_V_JL',
                labels=['SM_common', 'Uniquely visual'],
                colors=[group.get_color_old('sensorimotor'), group.get_color('visual')],
                plot_resp=False,
                ylim=ylim_visual
            )
    

def plot_by_modality(layout, epo, sig):
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_sound'], sig['sound_SM'], sig['motor_sound']] * 2,
                cond_suffixes=['sound_LS'] * 3,  # same condition, repeated 3 times
                title_stim='Auditory Condition',
                title_resp='Auditory Condition',
                fig_title='sound',
                labels=['sensory', 'SM', 'motor'],
                colors=[group.get_color('stim'), group.get_color('SM'), group.get_color('motor')]
            )
    
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_image'], sig['image_SM'], sig['motor_image']] * 2,
                cond_suffixes=['image_LS'] * 3,  # same condition, repeated 3 times
                title_stim='Image Condition',
                title_resp='Image Condition',
                fig_title='image',
                labels=['sensory', 'SM', 'motor'],
                colors=[group.get_color('stim'), group.get_color('SM'), group.get_color('motor')]
            )
    
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_text'], sig['text_SM'], sig['motor_text']] * 2,
                cond_suffixes=['text_LS'] * 3,  # same condition, repeated 3 times
                title_stim='Text Condition',
                title_resp='Text Condition',
                fig_title='text',
                labels=['sensory', 'SM', 'motor'],
                colors=[group.get_color('stim'), group.get_color('SM'), group.get_color('motor')]
            )
    
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_visual'], sig['visual_SM'], sig['motor_visual']] * 2,
                cond_suffixes=['visual_LS'] * 3,  # same condition, repeated 3 times
                title_stim='Visual Condition',
                title_resp='Visual Condition',
                fig_title='visual',
                labels=['sensory', 'SM', 'motor'],
                colors=[group.get_color('stim'), group.get_color('SM'), group.get_color('motor')]
            )


def plot_by_modality_2(layout, epo, sig):
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_sound'], sig['sound_SM_AV'], sig['SM_common_AV'], sig['motor_sound']] * 2,
                cond_suffixes=['sound_LS'] * 4,
                title_stim='Auditory Condition',
                title_resp='Auditory Condition',
                fig_title='sound',
                labels=['sensory', 'Unique', 'common', 'motor'],
                colors=[group.get_color('stim'), group.get_color('SM'), group.get_color_old('sensorimotor'), group.get_color('motor')]
                )
    
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_visual'], sig['visual_SM_AV'], sig['SM_common_AV'], sig['motor_visual']] * 2,
                cond_suffixes=['visual_LS'] * 4,
                title_stim='Visual Condition',
                title_resp='Visual Condition',
                fig_title='visual',
                labels=['sensory', 'Unique', 'common', 'motor'],
                colors=[group.get_color('stim'), group.get_color('SM'), group.get_color_old('sensorimotor'), group.get_color('motor')]
                )
    

def plot_SM_LS_JL(layout, epo, sig):
    ylim = plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['SM_common_AV']] * 4,
                cond_suffixes=['sound_LS', 'sound_JL'],
                title_stim='Common SM electrodes - Sound LS vs JL',
                title_resp='Common SM electrodes - Sound LS vs JL',
                fig_title='sound_AV_LS_JL',
                labels=['SM common - LS epoch', 'SM common - JL epoch'],
                colors=[group.get_color('LS'), group.get_color('JL')],
                plot_resp=False
                )
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['SM_common_AV']] * 4,
                cond_suffixes=['visual_LS', 'visual_JL'],
                title_stim='Common SM electrodes - Visual LS vs JL',
                title_resp='Common SM electrodes - Visual LS vs JL',
                fig_title='visual_AV_LS_JL',
                labels=['SM common - LS epoch', 'SM common - JL epoch'],
                colors=[group.get_color('LS'), group.get_color('JL')],
                plot_resp=False,
                ylim=ylim
                )
    ylim=plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sound_SM_AV']] * 4,
                cond_suffixes=['sound_LS', 'sound_JL'],
                title_stim='Unique SM electrodes - Sound LS vs JL',
                title_resp='Unique SM electrodes - Sound LS vs JL',
                fig_title='sound_unique_AV_LS_JL',
                labels=['SM unique - LS epoch', 'SM unique - JL epoch'],
                colors=[group.get_color('LS'), group.get_color('JL')],
                plot_resp=False
                )
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['visual_SM_AV']] * 4,
                cond_suffixes=['visual_LS', 'visual_JL'],
                title_stim='Unique SM electrodes - Visual LS vs JL',
                title_resp='Unique SM electrodes - Visual LS vs JL',
                fig_title='visual_unique_AV_LS_JL',
                labels=['SM unique - LS epoch', 'SM unique - JL epoch'],
                colors=[group.get_color('LS'), group.get_color('JL')],
                plot_resp=False,
                ylim=ylim
                )
    
    ylim = plot_traces(layout=layout,
                       epo_dict=epo,
                       sig_list = [sig['sound_SM']] * 4,
                       cond_suffixes = ['sound_LS', 'sound_JL'],
                       title_stim='All Sound SM electrodes - LS vs JL',
                       title_resp='All Sound SM electrodes - LS vs JL',
                       fig_title='sound_SM_LS_JL',
                       labels=['sound SM - LS', 'sound SM - JL'],
                       colors=[group.get_color('LS'), group.get_color('JL')],
                       plot_resp=False
                       )
    plot_traces(layout=layout,
                       epo_dict=epo,
                       sig_list = [sig['visual_SM']] * 4,
                       cond_suffixes = ['visual_LS', 'visual_JL'],
                       title_stim='All Visual SM electrodes - LS vs JL',
                       title_resp='All Visual SM electrodes - LS vs JL',
                       fig_title='visual_SM_LS_JL',
                       labels=['visual SM - LS', 'visual SM - JL'],
                       colors=[group.get_color('LS'), group.get_color('JL')],
                       plot_resp=False
                       )


########## DELAYS ################

def delay_overlaps_modality_brain(layout, data_orig, sig):
    # sound
    val = 1
    fig = group.plot_brain(data_orig, sig['sound_delay'], group.get_color('delay', value=val))
    group.plot_brain(data_orig, sig['delay_SM_sound'], group.get_color('SM'), fig=fig)
    group.plot_brain(data_orig, sig['delay_motor_sound'], group.get_color('motor'), fig=fig)
    group.plot_brain(data_orig, sig['delay_sensory_sound'], group.get_color('stim'), fig=fig)
    group.save_brain_plots(layout, fig, 'delay_SM_motor_A_1', directory='delay')

    fig = group.plot_brain(data_orig, sig['sound_delay'], group.get_color('delay', value=val))
    group.plot_brain(data_orig, sig['delay_SM_sound_A'], group.get_color('SM'), fig=fig)
    group.plot_brain(data_orig, sig['delay_SM_common_A'], group.get_color_old('sensorimotor'), fig=fig)
    group.plot_brain(data_orig, sig['delay_motor_sound'], group.get_color('motor'), fig=fig)
    group.plot_brain(data_orig, sig['delay_sensory_sound'], group.get_color('stim'), fig=fig)
    group.save_brain_plots(layout, fig, 'delay_SM_motor_A_2', directory='delay')
    
    # image
    fig = group.plot_brain(data_orig, sig['image_delay'], group.get_color('delay', value=val))
    group.plot_brain(data_orig, sig['delay_SM_image'], group.get_color('SM'), fig=fig)
    group.plot_brain(data_orig, sig['delay_motor_image'], group.get_color('motor'), fig=fig)
    # group.plot_brain(data_orig, sig['delay_sensory_image'], group.get_color('stim'), fig=fig)
    group.save_brain_plots(layout, fig, 'delay_SM_motor_I_1', directory='delay')

    text
    fig = group.plot_brain(data_orig, sig['text_delay'], group.get_color('delay', value=val))
    group.plot_brain(data_orig, sig['delay_SM_text'], group.get_color('SM'), fig=fig)
    group.plot_brain(data_orig, sig['delay_motor_text'], group.get_color('motor'), fig=fig)
    # group.plot_brain(data_orig, sig['delay_sensory_text'], group.get_color('stim'), fig=fig)
    group.save_brain_plots(layout, fig, 'delay_SM_motor_T_1', directory='delay')

    # visual
    fig = group.plot_brain(data_orig, sig['visual_delay'], group.get_color('delay', value=val))
    group.plot_brain(data_orig, sig['delay_SM_visual'], group.get_color('SM'), fig=fig)
    group.plot_brain(data_orig, sig['delay_motor_visual'], group.get_color('motor'), fig=fig)
    group.plot_brain(data_orig, sig['delay_sensory_visual'], group.get_color('stim'), fig=fig)
    group.save_brain_plots(layout, fig, 'delay_SM_motor_V_1', directory='delay')

    fig = group.plot_brain(data_orig, sig['visual_delay'], group.get_color('delay', value=val))
    group.plot_brain(data_orig, sig['delay_SM_visual_V'], group.get_color('SM'), fig=fig)
    group.plot_brain(data_orig, sig['delay_SM_common_V'], group.get_color_old('sensorimotor'), fig=fig)
    group.plot_brain(data_orig, sig['delay_motor_visual'], group.get_color('motor'), fig=fig)
    group.plot_brain(data_orig, sig['delay_sensory_visual'], group.get_color('stim'), fig=fig)
    group.save_brain_plots(layout, fig, 'delay_SM_motor_V_2', directory='delay')


def delay_overlaps_modality_trace(layout, epo, sig):
    # sound
    val = 1
    # sound
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['delay_sound_only'], sig['delay_SM_sound'], sig['delay_motor_sound'], sig['delay_sensory_sound']] * 2,
                cond_suffixes=['sound_LS'] * 4,  
                title_stim='Auditory Condition, Delay Electrodes only',
                title_resp='Auditory Condition, Delay Electrodes only',
                fig_title='delay_SM_motor_A_1',
                labels=['sound delay only', 'delay + SM', 'delay + motor', 'delay + sensory'],
                colors=[group.get_color('delay', value=val), group.get_color('SM'), group.get_color('motor'), group.get_color('stim')],
                directory='delay/delay_SM_motor_A_1'
            )
    
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['delay_sound_only'], sig['delay_SM_sound'], sig['delay_motor_sound']] * 2,
                cond_suffixes=['sound_LS'] * 3,  
                title_stim='Auditory Condition, Delay Electrodes only',
                title_resp='Auditory Condition, Delay Electrodes only',
                fig_title='delay_SM_motor_A_1_noSens',
                labels=['sound delay only', 'delay + SM', 'delay + motor'],
                colors=[group.get_color('delay', value=val), group.get_color('SM'), group.get_color('motor')],
                directory='delay/delay_SM_motor_A_1'
            )
    
    
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['delay_sound_only'], sig['delay_SM_sound_A'], sig['delay_SM_common_A'], sig['delay_motor_sound'], sig['delay_sensory_sound']] * 2,
                cond_suffixes=['sound_LS'] * 5,  
                title_stim='Auditory Condition, Delay Electrodes only',
                title_resp='Auditory Condition, Delay Electrodes only',
                fig_title='delay_SM_motor_A_2',
                labels=['sound delay only', 'delay + SM Unique to A', 'delay + SM Common to A and V', 'delay + motor', 'delay + sensory'],
                colors=[group.get_color('delay', value=val), group.get_color('SM'), group.get_color_old('sensorimotor'), group.get_color('motor'), group.get_color('stim')],
                directory='delay/delay_SM_motor_A_2'
            )
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['delay_sound_only'], sig['delay_SM_sound_A'], sig['delay_SM_common_A'], sig['delay_motor_sound']] * 2,
                cond_suffixes=['sound_LS'] * 4,  
                title_stim='Auditory Condition, Delay Electrodes only',
                title_resp='Auditory Condition, Delay Electrodes only',
                fig_title='delay_SM_motor_A_2_noSens',
                labels=['sound delay only', 'delay + SM Unique to A', 'delay + SM Common to A and V', 'delay + motor'],
                colors=[group.get_color('delay', value=val), group.get_color('SM'), group.get_color_old('sensorimotor'), group.get_color('motor')],
                directory='delay/delay_SM_motor_A_2'
            )
    
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['delay_sound_only'], sig['delay_SM_common_A'], sig['delay_motor_sound']] * 2,
                cond_suffixes=['sound_LS'] * 3,  
                title_stim='Auditory Condition, Delay Electrodes only',
                title_resp='Auditory Condition, Delay Electrodes only',
                fig_title='delay_SM_motor_A_2_noSensnoU',
                labels=['sound delay only', 'delay + SM Common to A and V', 'delay + motor'],
                colors=[group.get_color('delay', value=val), group.get_color_old('sensorimotor'), group.get_color('motor')],
                directory='delay/delay_SM_motor_A_2'
            )
    
    # visual
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['delay_visual_only'], sig['delay_SM_visual'], sig['delay_motor_visual'], sig['delay_sensory_visual']] * 2,
                cond_suffixes=['visual_LS'] * 4,  
                title_stim='Visual Condition, Delay Electrodes only',
                title_resp='Visual Condition, Delay Electrodes only',
                fig_title='delay_SM_motor_V_1',
                labels=['visual delay only', 'delay + SM', 'delay + motor', 'delay + sensory'],
                colors=[group.get_color('delay', value=val), group.get_color('SM'), group.get_color('motor'), group.get_color('stim')],
                directory='delay/delay_SM_motor_V_1'
            )
    
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['delay_visual_only'], sig['delay_SM_visual'], sig['delay_motor_visual']] * 2,
                cond_suffixes=['visual_LS'] * 3,  
                title_stim='Visual Condition, Delay Electrodes only',
                title_resp='Visual Condition, Delay Electrodes only',
                fig_title='delay_SM_motor_V_1_noSens',
                labels=['visual delay only', 'delay + SM', 'delay + motor'],
                colors=[group.get_color('delay', value=val), group.get_color('SM'), group.get_color('motor')],
                directory='delay/delay_SM_motor_V_1'
            )
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['delay_visual_only'], sig['delay_SM_visual_V'], sig['delay_SM_common_V'], sig['delay_motor_visual'], sig['delay_sensory_visual']] * 2,
                cond_suffixes=['visual_LS'] * 5,  
                title_stim='Visual Condition, Delay Electrodes only',
                title_resp='Visual Condition, Delay Electrodes only',
                fig_title='delay_SM_motor_V_2',
                labels=['visual delay only', 'delay + SM Unique to V', 'delay + SM Common to A and V', 'delay + motor', 'delay + sensory'],
                colors=[group.get_color('delay', value=val), group.get_color('SM'), group.get_color_old('sensorimotor'), group.get_color('motor'), group.get_color('stim')],
                directory='delay/delay_SM_motor_V_2'
            )
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['delay_visual_only'], sig['delay_SM_visual_V'], sig['delay_SM_common_V'], sig['delay_motor_visual']] * 2,
                cond_suffixes=['visual_LS'] * 4,  
                title_stim='Visual Condition, Delay Electrodes only',
                title_resp='Visual Condition, Delay Electrodes only',
                fig_title='delay_SM_motor_V_2_noSens',
                labels=['visual delay only', 'delay + SM Unique to V', 'delay + SM Common to A and V', 'delay + motor'],
                colors=[group.get_color('delay', value=val), group.get_color('SM'), group.get_color_old('sensorimotor'), group.get_color('motor')],
                directory='delay/delay_SM_motor_V_2'
            )
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['delay_visual_only'], sig['delay_SM_common_V'], sig['delay_motor_visual']] * 2,
                cond_suffixes=['visual_LS'] * 3,  
                title_stim='Visual Condition, Delay Electrodes only',
                title_resp='Visual Condition, Delay Electrodes only',
                fig_title='delay_SM_motor_V_2_noSensnoU',
                labels=['visual delay only', 'delay + SM Common to A and V', 'delay + motor'],
                colors=[group.get_color('delay', value=val), group.get_color_old('sensorimotor'), group.get_color('motor')],
                directory='delay/delay_SM_motor_V_2'
            )


def delay_traces(layout, epo, sig):
    val=1
    # Sound
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_sound'], sig['sound_SM'], sig['motor_sound'], sig['sound_delay']] * 2,
                cond_suffixes=['sound_LS'] * 4,
                title_stim='Auditory Condition',
                title_resp='Auditory Condition',
                fig_title='sound_wDelay',
                labels=['sensory', 'SM', 'motor', 'delay'],
                colors=[group.get_color('stim'), group.get_color('SM'), group.get_color('motor'), group.get_color('delay', value=val)]
            )
    
    # Sound - AV
    plot_traces(layout=layout,
                    epo_dict=epo,
                    sig_list=[sig['sensory_sound'], sig['sound_SM_AV'], sig['SM_common_AV'], sig['motor_sound'], sig['sound_delay']] * 2,
                    cond_suffixes=['sound_LS'] * 5,
                    title_stim='Auditory Condition',
                    title_resp='Auditory Condition',
                    fig_title='sound_uniq_common_wDelay',
                    labels=['sensory', 'Unique', 'common', 'motor', 'delay'],
                    colors=[group.get_color('stim'), group.get_color('SM'), group.get_color_old('sensorimotor'), group.get_color('motor'), group.get_color('delay', value=val)]
                    )
    
    # sound - AV - only delay elecs
    plot_traces(layout=layout,
                    epo_dict=epo,
                    sig_list=[sig['sensory_sound'], sig['sound_SM_AV'], sig['SM_common_AV'], sig['motor_sound'], sig['delay_sound_only_A']] * 2,
                    cond_suffixes=['sound_LS'] * 5,
                    title_stim='Auditory Condition',
                    title_resp='Auditory Condition',
                    fig_title='sound_uniq_common_wOnlyDelay',
                    labels=['sensory', 'Unique', 'common', 'motor', 'ONLY delay'],
                    colors=[group.get_color('stim'), group.get_color('SM'), group.get_color_old('sensorimotor'), group.get_color('motor'), group.get_color('delay', value=val)]
                    )
    
    # Visual
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_visual'], sig['visual_SM'], sig['motor_visual'], sig['visual_delay']] * 2,
                cond_suffixes=['visual_LS'] * 4,
                title_stim='Visual Condition',
                title_resp='Visual Condition',
                fig_title='visual_wDelay',
                labels=['sensory', 'SM', 'motor', 'delay'],
                colors=[group.get_color('stim'), group.get_color('SM'), group.get_color('motor'), group.get_color('delay', value=val)]
            )
    
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_visual'], sig['visual_SM_AV'], sig['SM_common_AV'], sig['motor_visual'], sig['visual_delay']] * 2,
                cond_suffixes=['visual_LS'] * 5,
                title_stim='Visual Condition',
                title_resp='Visual Condition',
                fig_title='visual_uniq_common_wDelay',
                labels=['sensory', 'Unique', 'common', 'motor', 'delay'],
                colors=[group.get_color('stim'), group.get_color('SM'), group.get_color_old('sensorimotor'), group.get_color('motor'), group.get_color('delay', value=val)]
            )
    
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_visual'], sig['visual_SM_AV'], sig['SM_common_AV'], sig['motor_visual'], sig['delay_visual_only_v']] * 2,
                cond_suffixes=['visual_LS'] * 5,
                title_stim='Visual Condition',
                title_resp='Visual Condition',
                fig_title='visual_uniq_common_wOnlyDelay',
                labels=['sensory', 'Unique', 'common', 'motor', 'ONLY delay'],
                colors=[group.get_color('stim'), group.get_color('SM'), group.get_color_old('sensorimotor'), group.get_color('motor'), group.get_color('delay', value=val)]
            )





    # Image
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_image'], sig['image_SM'], sig['motor_image'], sig['delay_image_only']] * 2,
                cond_suffixes=['image_LS'] * 4,
                title_stim='Image Condition',
                title_resp='Image Condition',
                fig_title='image_wDelay',
                labels=['sensory', 'SM', 'motor', 'delay'],
                colors=[group.get_color('stim'), group.get_color('SM'), group.get_color('motor'), group.get_color('delay', value=val)]
            )

    # Text
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_text'], sig['text_SM'], sig['motor_text'], sig['delay_text_only']] * 2,
                cond_suffixes=['text_LS'] * 4,
                title_stim='Text Condition',
                title_resp='Text Condition',
                fig_title='text_wDelay',
                labels=['sensory', 'SM', 'motor', 'delay'],
                colors=[group.get_color('stim'), group.get_color('SM'), group.get_color('motor'), group.get_color('delay', value=val)]
            )

    
def plot_delay_common_v_uniq(layout, epo, sig):
    ylim_sound = plot_traces(layout=layout,
                        epo_dict=epo,
                        sig_list=[sig['delay_common_AV'], sig['sound_delay_AV']] * 2,
                        cond_suffixes=['sound_LS', 'sound_LS'],  # same condition, used twice (common vs unique)
                        title_stim='Delay Sound - Common vs Unique SM electrodes, LS condition',
                        title_resp='Delay Sound - Common vs Unique SM electrodes',
                        fig_title='delay_common_v_uniq_A_LS',
                        labels=['Delay common', 'Uniquely sound'],
                        colors=[group.get_color('delay'), group.get_color('sound')])
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['delay_common_AV'], sig['sound_delay_AV']] * 2,
                cond_suffixes=['sound_JL', 'sound_JL'],  
                title_stim='Delay Sound - Common vs Unique SM electrodes, JL Condition',
                title_resp='Delay Sound - Common vs Unique SM electrodes',
                fig_title='delay_common_v_uniq_A_JL',
                labels=['Delay common', 'Uniquely sound'],
                colors=[group.get_color('delay'), group.get_color('sound')],
                plot_resp=False,
                ylim=ylim_sound)
                     
    ylim_visual = plot_traces(layout=layout,
                            epo_dict=epo,
                            sig_list=[sig['delay_common_AV'], sig['visual_delay_AV']] * 2,
                            cond_suffixes=['visual_LS', 'visual_LS'],  # same condition, used twice (common vs unique)
                            title_stim='Delay Visual - Common vs Unique SM electrodes, LS condition',
                            title_resp='Delay Visual - Common vs Unique SM electrodes',
                            fig_title='delay_common_v_uniq_V_LS',
                            labels=['Delay common', 'Uniquely visual'],
                            colors=[group.get_color('delay'), group.get_color('visual')],
                            )
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['delay_common_AV'], sig['visual_delay_AV']] * 2,
                cond_suffixes=['visual_JL', 'visual_JL'], 
                title_stim='Delay Visual - Common vs Unique SM electrodes, JL condition',
                title_resp='Delay Visual - Common vs Unique SM electrodes',
                fig_title='delay_common_v_uniq_V_JL',
                labels=['Delay common', 'Uniquely visual'],
                colors=[group.get_color('delay'), group.get_color('visual')],
                plot_resp=False,
                ylim=ylim_visual
            )
    

def plot_individual_traces(layout, epo, sig):
    outliers = []
    fig, o = group.plot_wave(data_epo=epo['resp_text_LS'],
                                   sig_idx=sig['delay_text_only'],
                                   cond='delay text only',
                                   color=group.get_color('delay'), 
                                   title='delay text individual traces - Resp Aligned', 
                                  plot_individual=True)
    outliers += o
    group.save_wave(layout, fig, 'resp_text_individual', directory='subject_level')
    fig, o = group.plot_wave(data_epo=epo['resp_image_LS'],
                                   sig_idx=sig['delay_image_only'],
                                   cond='delay image only',
                                   color=group.get_color('delay'), 
                                   title='delay image individual traces - Resp Aligned', 
                                  plot_individual=True)
    outliers += o
    group.save_wave(layout, fig, 'resp_image_individual', directory='subject_level')
    fig, o = group.plot_wave(data_epo=epo['resp_visual_LS'],
                                   sig_idx=sig['delay_visual_only'],
                                   cond='delay visual only',
                                   color=group.get_color('delay'), 
                                   title='delay visual individual traces - Resp Aligned', 
                                  plot_individual=True)
    outliers += o
    group.save_wave(layout, fig, 'resp_visual_individual', directory='subject_level')
    return outliers
    