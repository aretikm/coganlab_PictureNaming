import logging
logger = logging.getLogger(__name__)
# Helper functions for running grouping electrode stuff

try:
    import utils.config as config
    from utils.group import *
except ModuleNotFoundError:
    import sys
    directory ='C:\\Users\\akm87.DHE\\Documents\\github\\coganlab_PictureNaming\\Preprocessing\\utils\\'
    sys.path.append(directory)
    import config as config
    from utils.group import *


# PLOT GAMMA MASKS

def plot_mask(root, subjects):
    from matplotlib import pyplot as plt
    import numpy as np
    import h5py
    for sub in subjects:
        stat_root = os.path.join(root, 'derivatives', 'stats', sub)
        h5_file = os.path.join(stat_root, f'{sub}_gamma_perm.h5')
        with h5py.File(h5_file, "r") as f:
            for cond in f.keys():
                print("Condition:", cond)

                mask = f[cond]['mask'][:]
                times = f[cond]['times'][:]
                ch_names = f[cond]['ch_names'][:]
                if ch_names.dtype.kind == 'S':
                    ch_names = np.array([c.decode('utf-8') for c in ch_names])



                # Find indices for time window [-1, 1]
                if 'resp' in cond or 'go' in cond:
                    start_idx = np.searchsorted(times, -1)
                    end_idx = np.searchsorted(times, 2)
                else:
                    start_idx = np.searchsorted(times, -0.5)
                    end_idx = np.searchsorted(times, 2)

                # Slice mask and times
                mask_window = mask[:, start_idx:end_idx]
                times_window = times[start_idx:end_idx]

                # --- sort channels by first activation time ---
                first_onsets = []

                for row in mask_window:
                    active_idx = np.where(row > 0)[0]
                    if len(active_idx) > 0:
                        first_onsets.append(active_idx[0])
                    else:
                        first_onsets.append(np.inf)  # no activation → push to bottom

                first_onsets = np.array(first_onsets)
                sort_order = np.argsort(first_onsets)

                mask_window = mask_window[sort_order, :]
                ch_names = ch_names[sort_order]

                fig, ax = plt.subplots()
                ax.imshow(mask_window, cmap='Reds', aspect='auto')

                # Y axis (channels)
                ax.set_yticks(range(len(ch_names)))
                ax.set_yticklabels(ch_names)

                # X axis (times)
                ax.set_xticks(range(0, len(times_window), 20))  # adjust spacing if needed
                ax.set_xticklabels(np.round(times_window[::20], 2))

                # Zero line
                if -1 <= 0 <= 1:
                    zero_idx = np.searchsorted(times_window, 0)
                    ax.axvline(x=zero_idx, color='black', linestyle='--', linewidth=1)

                plt.title(cond)
                fig.savefig(os.path.join(stat_root, f'{sub}_{cond}_mask.png'))
                plt.close(fig)


def plot_onsets(layout, data_inp, cond):
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    times = data_inp.labels[1]
    times = np.array([float(i) for i in times])

    chans = data_inp.labels[0] # all channels
    data = data_inp.__array__() # data mask, array is in chans x time format

    num_chans = len(chans)
    num_times = len(times)
    ch_gap = max(1, num_chans//20)
    time_gap = max(1, num_times//10)

    plt.figure(figsize=(15, 15))
    fig, ax = plt.subplots()
    ax.imshow(data, cmap="Reds")
    uniq = len(get_unique_subs(chans))
    ax.set_title(f"{cond}: {len(chans)} Sig channels from {uniq} subjects")

    chan_names = chans[::ch_gap]
    ax.set_yticks(range(0,len(chan_names)*ch_gap,ch_gap))
    ax.set_yticklabels(chan_names)

    time_stamps = [round(t, 3) for t in times[::time_gap]]
    ax.set_xticks(range(0,len(time_stamps)*time_gap,time_gap))
    ax.set_xticklabels(time_stamps)

    try:
        zero_time_index = np.where(times == 0)[0][0]
        ax.axvline(x=zero_time_index, color='black', linestyle='--', linewidth=1)
    except Exception as e:
        print('no zero time found')


    save_path = os.path.join(layout.root, "derivatives", "grouped", "onsets")
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    file_dir = os.path.join(save_path, f'{cond}_onsets.png')
    fig.savefig(file_dir)

##################### PLOT BRAINS #####################
def plot_brain(data, idx_set, cond_col, fig=None, label_each=None, axis=0, size=0.25, alpha=0.3, split_on='-', wm=False):
    '''Plots electrodes on brains
    Args:
        data (LabeledArray): ALL channels, not just significant ones. This is what idx_set indexes into
        idx_set (set): Set of significant electrodes. Indices correspond to large
                dataset (LabeledArray) that holds ALL electrodes
        cond_col (tuple): rgb color for electrodes eg. (0,0,0) = black, (1,1,1)=white
        fig (Brain): figure to plot on - this is how to plot electrodes from dif
                conditions on top of one another

    Returns:
        fig (Brain): brain plot with electrodes. Can be passed into plot_brain
                again to plot electrodes from a different condition on top
    '''
    from ieeg.viz.mri import plot_on_average
    idx_list = list(idx_set)
    labels = data.labels[axis][idx_list]
    subs, chans = format_chans(labels, skip2=True, split_on=split_on)

    logging.info(f"Subs: {subs}\n\nChans: {chans}")
    
    if fig is not None: # can pass in a figure to plot electrodes on top of
        plot_on_average_AM(subs, picks=chans, fig=fig, hemi='both', color=cond_col, size=size, transparency=alpha, label_every=label_each, rm_wm=wm)
    else:
        try:
            fig = plot_on_average_AM(subs, picks=chans, hemi='both', color=cond_col, size=size, transparency=alpha, label_every=label_each, rm_wm=wm)
        except TypeError:
            fig = plot_on_average_AM(subs, picks=chans, hemi='rh', color=cond_col, size=size, transparency=alpha, label_every=label_each, rm_wm=wm)
    return fig


def prep_brains(sigs, picks, rm_wm=False, subj_dir=None, title=None):
    from ieeg.viz.mri import get_sub_dir, plot_subj, subject_to_info, pick_no_wm, gen_labels, _group_channels
    from ieeg.viz.mri import force2frame
    import pandas as pd
    
    subj_dir = get_sub_dir(subj_dir)

    if isinstance(sigs, Iterable):
        sigs = {get_sub_AM(v): v for v in sigs}
    
    all_channel_name = []
    for subj, inst in sigs.items():
        if isinstance(inst, mne.Info):
            new = inst.copy()
        elif isinstance(inst, Signal):
            new = inst.info.copy()
        elif isinstance(inst, str):
            new = subject_to_info(subj)
            new['subject_info'] = dict(his_id=f"sub-{inst}")
        else:
            raise TypeError(type(inst))
        sigs[subj] = new
        for ch in new.ch_names:
            all_channel_name.append(f"{subj}-{ch}")

    if picks is None:
        picks = all_channel_name
    elif isinstance(picks[0], int):
        picks = [all_channel_name[p] for p in picks]
    elif isinstance(picks[0], str):
        if len(sigs) == 1 and not picks[0].startswith(list(sigs.keys())[0]):
            picks = [subj + '-' + p for p in picks]
        picks_in = [p in all_channel_name for p in picks]
        assert all(picks_in), (f"Channel not found: "
                               f"{picks[picks_in.index(False)]}")
    else:
        raise TypeError(f"picks must be list of str or int, not "
                        f"{type(picks[0])}")

    all_coords = []
    for subj, new in sigs.items():

        to_fsaverage = mne.read_talxfm(subj, subj_dir)
        trans = mne.transforms.Transform(fro='head', to='mri',
                                            trans=to_fsaverage['trans'])
        
        pick_gen = (p.split('-') for p in picks)
        these_picks = [p[1] for p in pick_gen if p[0] == subj]

        if rm_wm:
            these_picks = pick_no_wm(these_picks, gen_labels(
                new, subj, subj_dir, picks=new.ch_names))

        if len(these_picks) == 0:
            continue

        info = new

        if title is not None:
            mne.viz.set_3d_title(fig, title, size=40)
        if these_picks is None:
            these_picks = info.ch_names
        if isinstance(these_picks[0], str):
            these_picks = mne.pick_channels(info.ch_names, these_picks)

        info: mne.Info = mne.pick_info(info, these_picks)

        montage = info.get_montage()
        force2frame(montage, trans.from_str)
        montage.apply_trans(trans)
        pos_m = montage.get_positions()['ch_pos']
        cord_df = pd.DataFrame(pos_m).T
        cord_df.columns = ['x', 'y', 'z']
        cord_df[['x','y','z']] *= 1000
        # add subject column
        cord_df['subject'] = subj

        all_coords.append(cord_df)

    return pd.concat(all_coords, ignore_index=True)


def plot_brain_nanlin(all_coords, cond_col, fig=None, label_each=None, axis=0, size=0.25, alpha=0.3, split_on='-', cm=1):# Pial version - speak_hga
    from IPython.display import display
    from PIL import Image
    import numpy as np
    import pyvista as pv
    import matplotlib.pyplot as plt
    from mne.viz import Brain
    from scipy.spatial import cKDTree
    import matplotlib.colors as mcolors

    from ieeg.viz.mri import get_sub_dir
    recon_dir = get_sub_dir(None)

    # 创建Brain对象 - pial surface
    lh_brain = Brain(
        "fsaverage", subjects_dir=recon_dir, surf="pial",
        hemi="lh", background="white", show=False,
        cortex=(0.9, 0.9, 0.9), alpha=0.4, size=(600*cm, 600*cm)
    )
    rh_brain = Brain(
        "fsaverage", subjects_dir=recon_dir, surf="pial",
        hemi="rh", background="white", show=False,
        cortex=(0.9, 0.9, 0.9), alpha=0.4, size=(600*cm, 600*cm)
    )

    cord = all_coords[['x', 'y', 'z']].values
    # hga_values = speak_hga['peak_HGA'].values

    mask_lh = cord[:, 0] < 0
    mask_rh = cord[:, 0] > 0

    # # 设置 colormap 和归一化
    cmap = cond_col
    # vmin, vmax = 0, np.percentile(hga_values, 95)
    # norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    # 点大小映射参数
    # size_min, size_max = 10, 30
    size=1

    # def hga_to_size(hga, vmin, vmax, size_min, size_max):
    #     normalized = np.clip((hga - vmin) / (vmax - vmin), 0, 1)
    #     return size_min + normalized * (size_max - size_min)

    # 加载 pial 表面数据
    lh_pial_path = f"{recon_dir}/fsaverage/surf/lh.pial"
    lh_coords_pial, _ = mne.read_surface(lh_pial_path)
    lh_tree = cKDTree(lh_coords_pial)

    rh_pial_path = f"{recon_dir}/fsaverage/surf/rh.pial"
    rh_coords_pial, _ = mne.read_surface(rh_pial_path)
    rh_tree = cKDTree(rh_coords_pial)

    # def add_electrodes_with_size(brain, coords, hga_vals, cmap, norm, size_min, size_max):
    #     for i in range(len(coords)):
    #         pt = coords[i:i+1]
    #         hga = hga_vals[i]
    #         color = cmap(norm(hga))[:3]
    #         size = hga_to_size(hga, vmin, vmax, size_min, size_max)
            
    #         cloud = pv.PolyData(pt)
    #         brain._renderer.plotter.add_mesh(
    #             cloud,
    #             render_points_as_spheres=True,
    #             point_size=size,
    #             color=color,
    #             lighting=False,
    #             smooth_shading=False,
    #             opacity=1,
    #         )

    def add_electrodes_without_size(brain, coords, size):
        for i in range(len(coords)):
            pt = coords[i:i+1]
            # hga = hga_vals[i]
            # color = cmap(norm(hga))[:3]
            # size = hga_to_size(hga, vmin, vmax, size_min, size_max)
            
            cloud = pv.PolyData(pt)
            brain._renderer.plotter.add_mesh(
                cloud,
                render_points_as_spheres=True,
                point_size=size,
                color=cond_col,
                lighting=False,
                smooth_shading=False,
                opacity=1,
            )

    # 处理左半球电极 - 投影到 pial 表面
    if mask_lh.any():
        lh_cord = cord[mask_lh]
        # lh_hga = hga_values[mask_lh]
        _, lh_indices = lh_tree.query(lh_cord)
        lh_cord_on_pial = lh_coords_pial[lh_indices]
        
        print(f"左半球: {len(lh_cord)} 电极 (pial)")
        add_electrodes_without_size(lh_brain, lh_cord_on_pial, size)

    # 处理右半球电极 - 投影到 pial 表面
    if mask_rh.any():
        rh_cord = cord[mask_rh]
        # rh_hga = hga_values[mask_rh]
        _, rh_indices = rh_tree.query(rh_cord)
        rh_cord_on_pial = rh_coords_pial[rh_indices]
        
        print(f"右半球: {len(rh_cord)} 电极 (pial)")
        add_electrodes_without_size(rh_brain, rh_cord_on_pial, size)

    for brain in (lh_brain, rh_brain):
        brain.show_view(view="lateral", distance=400)
        brain._renderer.plotter.window_size = [1400, 1400]

    # 绘图
    fig, axes = plt.subplots(1, 2, figsize=(16*cm, 8*cm))
    axes[0].imshow(lh_brain.screenshot(mode="rgb"))
    axes[0].axis("off")

    axes[1].imshow(rh_brain.screenshot(mode="rgb"))
    axes[1].axis("off")

    lh_brain.close()
    rh_brain.close()

    # plt.savefig('../figs/papers/fig1/fig1_HGA_productiononly_production.png', dpi=300, bbox_inches='tight')
    plt.tight_layout()
    plt.show()


def SM_split_conditions(layout, data_orig, sig, directory=None):
    # #################### SENSORIMOTOR ##########################
    fig = plot_brain(data_orig, sig['SM_sound'], get_color('sound'))
    save_brain_plots(layout, fig, 'SM_sound', directory)

    fig = plot_brain(data_orig, sig['SM_image'], get_color('image'))
    save_brain_plots(layout, fig, 'SM_image', directory)

    fig = plot_brain(data_orig, sig['SM_text'], get_color('text'))
    save_brain_plots(layout, fig, 'SM_text', directory)

    fig = plot_brain(data_orig, sig['SM_visual'], get_color('visual'))
    save_brain_plots(layout, fig, 'SM_visual', directory)


def SM_uniq_conditions(layout, data_orig, sig, directory=None):
    # # UNIQUES: electrodes unique to specific modality - plotting all on brain
    fig = plot_brain(data_orig, sig['SM_sound_AIT'], get_color('sound')) 
    plot_brain(data_orig, sig['SM_image_AIT'], get_color('image'), fig=fig) 
    plot_brain(data_orig, sig['SM_text_AIT'], get_color('text'), fig=fig)
    save_brain_plots(layout, fig, 'SM_uniqs_AIT', directory)

    # # UNIQUES: plotting sound vs visual
    fig = plot_brain(data_orig, sig['SM_sound_AV'], get_color('sound'))
    plot_brain(data_orig, sig['SM_visual_AV'], get_color('visual'), fig=fig)
    save_brain_plots(layout, fig, 'SM_uniqs_AV', directory)


def SM_common_all(layout, data_orig, sig, directory=None):
    # # Common to all sensorimotor conditions
    fig = plot_brain(data_orig, sig['SM_common_AV'], get_color('sensorimotor'))
    save_brain_plots(layout, fig, 'SM_common_AV', directory)

    fig = plot_brain(data_orig, sig['SM_common_AV'], get_color('sensorimotor'))
    plot_brain(data_orig, sig['SM_sound_AV'], get_color('sound'), fig=fig)
    plot_brain(data_orig, sig['SM_visual_AV'], get_color('visual'), fig=fig)
    save_brain_plots(layout, fig, 'SM_uniqs_AV_Common', directory)

    fig = plot_brain(data_orig, (set(sig['SM_common_AV'])|(set(sig['SM_sound_AV']))|set(sig['SM_visual_AV'])), get_color('sensorimotor'))
    save_brain_plots(layout, fig, 'SM_all', directory)


def stims_split_conditions(layout, data_orig, sig, directory=None):
    fig = plot_brain(data_orig, sig['stim_sound_LS'], get_color('sound'))
    save_brain_plots(layout, fig, 'stim_sound', directory)
    
    fig = plot_brain(data_orig, sig['stim_image_LS'], get_color('image'))
    save_brain_plots(layout, fig, 'stim_image', directory)

    fig = plot_brain(data_orig, sig['stim_text_LS'], get_color('text'))
    save_brain_plots(layout, fig, 'stim_text', directory)

    fig = plot_brain(data_orig, sig['stim_visual_LS'], get_color('visual'))
    save_brain_plots(layout, fig, 'stim_visual', directory)


def plot_sigs(layout,data_orig, sig):
    fig = plot_brain(data_orig, sig['all_elecs'], get_color('all'))
    save_brain_plots(layout, fig, 'sig_elecs')

    total = set(range(0, len(data_orig))) 

    fig = plot_brain(data_orig, total, get_color('all'))
    plot_brain(data_orig, sig['all_elecs'], get_color('both'), fig=fig)
    save_brain_plots(layout, fig, 'all_elecs')


def sensory_split_conditions(layout, data_orig, sig, directory=None):
    fig = plot_brain(data_orig, sig['sensory_sound'], get_color("sound"))
    save_brain_plots(layout, fig, 'sensory_sound', directory)

    fig = plot_brain(data_orig, sig['sensory_image'], get_color("image"))
    save_brain_plots(layout, fig, 'sensory_image', directory)

    fig = plot_brain(data_orig, sig['sensory_text'], get_color("text"))
    save_brain_plots(layout, fig, 'sensory_text', directory)

    fig = plot_brain(data_orig, sig['sensory_visual'], get_color("visual"))
    save_brain_plots(layout, fig, 'sensory_visual', directory)


def motor_split_conditions(layout, data_orig, sig, directory=None):
    fig = plot_brain(data_orig, sig['motor_sound'], get_color("sound"))
    save_brain_plots(layout, fig, 'motor_sound', directory)

    fig = plot_brain(data_orig, sig['motor_image'], get_color("image"))
    save_brain_plots(layout, fig, 'motor_image', directory)

    fig = plot_brain(data_orig, sig['motor_text'], get_color("text"))
    save_brain_plots(layout, fig, 'motor_text', directory)

    fig = plot_brain(data_orig, sig['motor_visual'], get_color("visual"))
    save_brain_plots(layout, fig, 'motor_visual', directory)


def motor_uniq_conditions(layout, data_orig, sig, directory=None):
    fig = plot_brain(data_orig, sig['motor_sound_AIT'], get_color('sound')) 
    fig = plot_brain(data_orig, sig['motor_image_AIT'], get_color('image'), fig=fig) 
    fig = plot_brain(data_orig, sig['motor_text_AIT'], get_color('text'), fig=fig)
    save_brain_plots(layout, fig, 'motor_uniqs_AIT', directory)

    # # UNIQUES: plotting sound vs visual
    fig = plot_brain(data_orig, sig['motor_sound_AV'], get_color('sound'))
    plot_brain(data_orig, sig['motor_visual_AV'], get_color('visual'), fig=fig)
    save_brain_plots(layout, fig, 'motor_uniqs_AV', directory)


def motor_common_all(layout, data_orig, sig):
    fig = plot_brain(data_orig, sig['motor_common_AV'], get_color('motor'))
    save_brain_plots(layout, fig, 'motor_common_AV')
    fig = plot_brain(data_orig, sig['motor_all_AV'], get_color('motor'))
    save_brain_plots(layout, fig, 'motor_all_AV')

   
def resp_split_conditions(layout, data_orig, sig):
    fig = plot_brain(data_orig, sig['resp_sound_LS'], get_color('sound'))
    save_brain_plots(layout, fig, 'resp_sound')
    fig = plot_brain(data_orig, sig['resp_image_LS'], get_color('image'))
    save_brain_plots(layout, fig, 'resp_image')
    fig = plot_brain(data_orig, sig['resp_text_LS'], get_color('text'))
    save_brain_plots(layout, fig, 'resp_text')
    fig = plot_brain(data_orig, sig['resp_visual_LS'], get_color('text'))
    save_brain_plots(layout, fig, 'resp_visual')


def resp_common_all(layout, data_orig, sig):
    fig = plot_brain(data_orig, sig['resp_common_AIT'], get_color('motor'))
    save_brain_plots(layout, fig, 'resp_AIT')

    fig = plot_brain(data_orig, sig['resp_common_AV'], get_color('motor'))
    save_brain_plots(layout, fig, 'resp_AV')


def trial_split_conditions(layout, data_orig, sig):
    fig = plot_brain(data_orig, sig['sound_trial'], get_color('sound'))
    save_brain_plots(layout, fig, 'auditory_trial')

    fig = plot_brain(data_orig, sig['image_trial'], get_color('image'))
    save_brain_plots(layout, fig, 'image_trial')

    fig = plot_brain(data_orig, sig['text_trial'], get_color('text'))
    save_brain_plots(layout, fig, 'text_trial')

    fig = plot_brain(data_orig, sig['visual_trial'], get_color('text'))
    save_brain_plots(layout, fig, 'visual_trial')


def trial_uniq_conditions(layout, data_orig, sig):
    fig = plot_brain(data_orig, sig['sound_trial_AIT'], get_color('sound')) 
    fig = plot_brain(data_orig, sig['image_trial_AIT'], get_color('image'), fig=fig) 
    fig = plot_brain(data_orig, sig['text_trial_AIT'], get_color('text'), fig=fig)
    save_brain_plots(layout, fig, 'trial_uniqs_AIT')

    fig = plot_brain(data_orig, sig['sound_trial_AV'], get_color('sound'))
    fig = plot_brain(data_orig, sig['visual_trial_AV'], get_color('visual'), fig=fig) 
    save_brain_plots(layout, fig, 'trial_uniqs_AV')


def delay_split_conditions(layout, data_orig, sig):
    fig = plot_brain(data_orig, sig['sound_delay'], get_color("sound"))
    save_brain_plots(layout, fig, 'delay_sound')

    fig = plot_brain(data_orig, sig['image_delay'], get_color("image"))
    save_brain_plots(layout, fig, 'delay_image')

    fig = plot_brain(data_orig, sig['text_delay'], get_color("text"))
    save_brain_plots(layout, fig, 'delay_text')

    fig = plot_brain(data_orig, sig['visual_delay'], get_color("visual"))
    save_brain_plots(layout, fig, 'delay_visual')


def delay_uniq_conditions(layout, data_orig, sig):
    fig = plot_brain(data_orig, sig['sound_delay_AIT'], get_color('sound')) 
    fig = plot_brain(data_orig, sig['image_delay_AIT'], get_color('image'), fig=fig) 
    fig = plot_brain(data_orig, sig['text_delay_AIT'], get_color('text'), fig=fig)
    save_brain_plots(layout, fig, 'delay_uniqs_AIT')

    # # UNIQUES: plotting sound vs visual
    fig = plot_brain(data_orig, sig['sound_delay_AV'], get_color('sound'))
    plot_brain(data_orig, sig['visual_delay_AV'], get_color('visual'), fig=fig)
    save_brain_plots(layout, fig, 'delay_uniqs_AV')


def delay_common_all(layout, data_orig, sig):
    fig = plot_brain(data_orig, sig['delay_common_AIT'], get_color('delay'))
    save_brain_plots(layout, fig, 'delay_common_AIT')

    fig = plot_brain(data_orig, sig['delay_common_AV'], get_color('delay'))
    save_brain_plots(layout, fig, 'delay_common_AV')

    fig = plot_brain(data_orig, sig['delay_all_AIT'], get_color('delay'))
    save_brain_plots(layout, fig, 'delay_all_AIT')

    fig = plot_brain(data_orig, sig['delay_all_AV'], get_color('delay'))
    save_brain_plots(layout, fig, 'delay_all_AV')

    fig = plot_brain(data_orig, sig['delay_all_AV'], get_color('delay', value=0.2))
    plot_brain(data_orig, sig['delay_common_AV'], get_color('delay'), fig=fig)
    save_brain_plots(layout, fig, 'delay_common_all_overlay_AV')

    fig = plot_brain(data_orig, sig['delay_all_AIT'], get_color('delay', value=0.2))
    plot_brain(data_orig, sig['delay_common_AIT'], get_color('delay'), fig=fig)
    save_brain_plots(layout, fig, 'delay_common_all_overlay_AIT')

    fig = plot_brain(data_orig, sig['delay_common_AV'], get_color('both'))
    plot_brain(data_orig, sig['sound_delay_AV'], get_color('sound'), fig=fig)
    plot_brain(data_orig, sig['visual_delay_AV'], get_color('visual'), fig=fig)
    save_brain_plots(layout, fig, 'delay_uniqs_AV_Common')


def plot_wave(data_epo, sig_idx, cond, color, line_style=None, 
             fig=None, title=None, ylim=None, xlim=None, plot_individual=False, 
             indiv_color='tab20',
             font_s=10, location='upper right', mask=None):
    ''' Function plots the mean waveform (plus SEM shading) for a specific condition using only the significant electrodes
    If plot_individual=True, also plots each channel's trace.
    data_epo is already z-scored (already baseline corrected - subtracting mean of baseline period then dividing by standard deviation of baseline)
             - so, not baseline correcting again in plotting
             - data is z-scored relative to the -0.5 to 0 second baseline before start cue
    
    line_style (str): to plot line as dotted or dashed, optional

    fig (figure): optionally plot on the same figure
    '''
        
    import numpy as np
    import matplotlib.pyplot as plt
    import os

    if fig is None:
        fig, ax = plt.subplots(figsize=(10,4))
    else:
        ax = fig

    times = data_epo.labels[1]
    times = [float(i) for i in times]

    chans = data_epo.labels[0]
    data = data_epo.__array__()

    # select significant channels
    data_selected = np.full(np.shape(data), np.nan)
    for i in sig_idx:
        data_selected[i] = data[i]
    outliers = []
    # Plot individual traces if requested
    if plot_individual:
        sig_idx = list(sig_idx)
        if indiv_color == 'tab20':
            cmap = plt.get_cmap('tab20', len(sig_idx))
        else:
            cmap = plt.get_cmap(indiv_color)

        for idx, i in enumerate(sig_idx):
            bar_height = 0.02
            y_start = 0.99
            gap=0.005

            y_start = i*(bar_height + gap)
            y_end = y_start + bar_height

            trace = data[i]
            # Only label if above threshold (if threshold is set)
            label_threshold=2.5
            if mask is not None:
                sig = mask[i].__array__()
                ax.fill_between(times, y_start, y_end, where=sig, color=cmap(idx), alpha=0.3)
            if label_threshold is not None and np.nanmax(trace) > label_threshold:
                outliers.append(i)
                label = f"{chans[i]}"
            else:
                label = None
            ax.plot(
                times, trace,
                color=cmap(idx),
                alpha=0.7,
                linewidth=1,
                label=label
            )

    # compute mean and SEM
    mean_wave = np.nanmean(data_selected, axis=0)
    sem_wave = np.nanstd(data_selected, axis=0) / np.sqrt(np.sum(~np.isnan(data_selected), axis=0))

    tick_labels = [t for t in times if t % 0.25 == 0]

    # Plot mean and SEM
    ax.plot(times, mean_wave, label=cond + " - " + str(len(sig_idx)) + " electrodes", color=color, linestyle=line_style, linewidth=2)
    if not plot_individual:
        ax.fill_between(times, mean_wave - sem_wave, mean_wave + sem_wave, color=color, alpha=0.1)

    ax.set_xlabel('Time (s)')
    ax.set_xticks(tick_labels)
    ax.axvline(x=0, color='k', linestyle='--', linewidth=1)
    ax.set_ylabel('Z-scored High Gamma Power')
    ax.legend(fontsize=font_s, loc=location)

    # Remove top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_linewidth(1)
    ax.spines['left'].set_linewidth(1)

    if title:
        ax.set_title(title)

    if ylim:
        ax.set_ylim(ylim)
        #ax.set_ylim((-0.1, 1.75))
    
    if xlim:
        ax.set_xlim(xlim)

    if len(outliers) != 0:
        return fig, outliers
    return fig, ax


def get_ylim(epo_list, sig):
    ''' Get y-limits for plotting waveforms based on the data in epo1 and epo_2
    '''
    import numpy as np
    min_val = None
    max_val = None
    for i, epo in enumerate(epo_list):
        dat = epo.__array__()
        curr_sig = sig[i]
        selected = np.full(np.shape(dat), np.nan)
        for k in curr_sig:
            selected[k] = dat[k]
        mean = np.nanmean(selected, axis=0)
        curr_min = np.nanmin(mean)
        curr_max = np.nanmax(mean)
        if i == 0:
            min_val = curr_min
            max_val = curr_max
            continue
        if curr_min < min_val:
            min_val = curr_min
        if curr_max > max_val:
            max_val = curr_max
        
    # Set y-limits to be 10% above and below the min and max
    ylim = (min_val - 0.1 * abs(min_val), max_val + 0.1 * abs(max_val))
    return ylim


def plot_hist(layout, roi_counts, color, cond, directory=None):
    # for plotting ROIs
    import matplotlib.pyplot as plt
    import os
    save_dir = os.path.join(layout.root, 'derivatives', 'grouped', 'histograms')

    if directory is not None:
        save_dir = os.path.join(save_dir, directory)
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, f'{cond}_histogram.png')
    plt.figure(figsize=(15, 6))
    # Sort the values by their count in descending order
    sorted_values = sorted(roi_counts.items(), key=lambda x: x[1], reverse=True)
    x_labels = [item[0] for item in sorted_values]
    y_counts = [item[1] for item in sorted_values]
    # Create the bar plot
    bars = plt.bar([item[0] for item in sorted_values], [item[1] for item in sorted_values],color=color)
    plt.xlabel('BN Atlas labels', fontsize=10)
    plt.ylabel('Number of Electrodes', fontsize=10)
    plt.xticks(fontsize=15, rotation=45, ha='right')
    plt.yticks(fontsize=10)

    # Annotate counts on top of bars
    for bar, count in zip(bars, y_counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(count),
            ha='center',
            va='bottom',
            fontsize=8
        )
    plt.title(f'Electrode Counts per ROI for {cond}', fontsize=20)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()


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
    stim_colors = colors if colors else [get_color(re.search(r'(sound|image|text|visual)', k).group(1)) for k in stim_keys]
    resp_colors = stim_colors
    
    # get shared ylim
    if ylim is None:
        if plot_resp:
            ylim = get_ylim(stim_epos + resp_epos, stim_sig + resp_sig)
        else:
            ylim = get_ylim(stim_epos, stim_sig)
    
    # plot stim_aligned
    fig_stim = None
    for i, key in enumerate(stim_keys):
        fig_stim = plot_wave(data_epo=epo_dict[key],
                                   sig_idx=stim_sig[i],
                                   cond=stim_labels[i],
                                   color=stim_colors[i], 
                                   fig=fig_stim,
                                   title=title_stim + ' - Stim Aligned', 
                                   ylim=ylim, xlim=(-0.5, 1),
                                   plot_individual=plot_individual)
        
    if fig_title is None:
        fig_title = '_'.join([c.split('_')[0] for c in cond_suffixes])
    save_wave(layout, fig_stim, 'stim_' + fig_title, directory=directory)

    fig_resp = None
    if plot_resp:
        for i, key in enumerate(resp_keys):
            fig_resp = plot_wave(data_epo=epo_dict[key],
                                    sig_idx=resp_sig[i],
                                    cond=resp_labels[i],
                                    color=resp_colors[i],
                                    fig=fig_resp,
                                    title=title_resp + ' - Resp Aligned',
                                    ylim=ylim, xlim=(-1,1),
                                    plot_individual=plot_individual)
        
        save_wave(layout, fig_resp, 'resp_' + fig_title, directory=directory)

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
    sig_list=[sig['SM_sound'], sig['SM_image'], sig['SM_text'], sig['SM_sound'], sig['SM_image'], sig['SM_text']]
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=sig_list,
                cond_suffixes=cond_suffixes,
                title_stim='SM Electrodes',
                title_resp='SM Electrodes',
                fig_title='SM_AIT')

    cond_suffixes=['sound_LS', 'visual_LS']
    sig_list=[sig['SM_sound_AV'], sig['SM_visual_AV'], sig['SM_sound_AV'], sig['SM_visual_AV']]
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=sig_list,
                cond_suffixes=cond_suffixes,
                title_stim='SM Electrodes',
                title_resp='SM Electrodes',
                fig_title='SM_AV')
    

def plot_sensorimotor_unique(layout, epo, sig):
    cond_suffixes=['sound_LS', 'image_LS', 'text_LS']
    sig_list=[sig['SM_sound_AIT'], sig['SM_image_AIT'], sig['SM_text_AIT'], sig['SM_sound_AIT'], sig['SM_image_AIT'], sig['SM_text_AIT']]
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=sig_list,
                cond_suffixes=cond_suffixes,
                title_stim='SM Electrodes',
                title_resp='SM Electrodes',
                labels=['Unique Aud SM', 'Unique Image SM', 'Unique Text SM'],
                fig_title='SM_uniq_AIT')

    cond_suffixes=['sound_LS', 'visual_LS']
    sig_list=[sig['SM_sound_AV'], sig['SM_visual_AV'], sig['SM_sound_AV'], sig['SM_visual_AV']]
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
                        sig_list=[sig['SM_common_AV'], sig['SM_sound_AV'], sig['SM_common_AV'], sig['SM_sound_AV']],
                        cond_suffixes=['sound_LS', 'sound_LS'],  # same condition, used twice (common vs unique)
                        title_stim='Sound - Common vs Unique SM electrodes, LS condition',
                        title_resp='Sound - Common vs Unique SM electrodes',
                        fig_title='common_v_uniq_A_LS',
                        labels=['SM_common', 'Uniquely sound'],
                        colors=[get_color('sensorimotor'), get_color('sound')])
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['SM_common_AV'], sig['SM_sound_AV']] * 2,
                cond_suffixes=['sound_JL', 'sound_JL'],  
                title_stim='Sound - Common vs Unique SM electrodes, JL Condition',
                title_resp='Sound - Common vs Unique SM electrodes',
                fig_title='common_v_uniq_A_JL',
                labels=['SM_common', 'Uniquely sound'],
                colors=[get_color('sensorimotor'), get_color('sound')],
                plot_resp=False,
                ylim=ylim_sound)
                        
    ylim_visual = plot_traces(layout=layout,
                            epo_dict=epo,
                            sig_list=[sig['SM_common_AV'], sig['SM_visual_AV'], sig['SM_common_AV'], sig['SM_visual_AV']],
                            cond_suffixes=['visual_LS', 'visual_LS'],  # same condition, used twice (common vs unique)
                            title_stim='Visual - Common vs Unique SM electrodes, LS condition',
                            title_resp='Visual - Common vs Unique SM electrodes',
                            fig_title='common_v_uniq_V_LS',
                            labels=['SM_common', 'Uniquely visual'],
                            colors=[get_color('sensorimotor'), get_color('visual')],
                            )
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['SM_common_AV'], sig['SM_visual_AV']] * 2,
                cond_suffixes=['visual_JL', 'visual_JL'], 
                title_stim='Visual - Common vs Unique SM electrodes, JL condition',
                title_resp='Visual - Common vs Unique SM electrodes',
                fig_title='common_v_uniq_V_JL',
                labels=['SM_common', 'Uniquely visual'],
                colors=[get_color('sensorimotor'), get_color('visual')],
                plot_resp=False,
                ylim=ylim_visual
            )
    

def plot_by_modality(layout, epo, sig):
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_sound'], sig['SM_sound'], sig['motor_sound']] * 2,
                cond_suffixes=['sound_LS'] * 3,  # same condition, repeated 3 times
                title_stim='Auditory Condition',
                title_resp='Auditory Condition',
                fig_title='sound',
                labels=['sensory', 'SM', 'motor'],
                colors=[get_color('stim'), get_color('SM'), get_color('motor')]
            )

    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_image'], sig['SM_image'], sig['motor_image']] * 2,
                cond_suffixes=['image_LS'] * 3,  # same condition, repeated 3 times
                title_stim='Image Condition',
                title_resp='Image Condition',
                fig_title='image',
                labels=['sensory', 'SM', 'motor'],
                colors=[get_color('stim'), get_color('SM'), get_color('motor')]
            )

    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_text'], sig['SM_text'], sig['motor_text']] * 2,
                cond_suffixes=['text_LS'] * 3,  # same condition, repeated 3 times
                title_stim='Text Condition',
                title_resp='Text Condition',
                fig_title='text',
                labels=['sensory', 'SM', 'motor'],
                colors=[get_color('stim'), get_color('SM'), get_color('motor')]
            )

    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_visual'], sig['SM_visual'], sig['motor_visual']] * 2,
                cond_suffixes=['visual_LS'] * 3,  # same condition, repeated 3 times
                title_stim='Visual Condition',
                title_resp='Visual Condition',
                fig_title='visual',
                labels=['sensory', 'SM', 'motor'],
                colors=[get_color('stim'), get_color('SM'), get_color('motor')]
            )


def plot_by_modality_2(layout, epo, sig):
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_sound'], sig['SM_sound_AV'], sig['SM_common_AV'], sig['motor_sound']] * 2,
                cond_suffixes=['sound_LS'] * 4,
                title_stim='Auditory Condition',
                title_resp='Auditory Condition',
                fig_title='sound',
                labels=['sensory', 'Unique', 'common', 'motor'],
                colors=[get_color('stim'), get_color('SM'), get_color('sensorimotor'), get_color('motor')]
                )

    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_visual'], sig['SM_visual_AV'], sig['SM_common_AV'], sig['motor_visual']] * 2,
                cond_suffixes=['visual_LS'] * 4,
                title_stim='Visual Condition',
                title_resp='Visual Condition',
                fig_title='visual',
                labels=['sensory', 'Unique', 'common', 'motor'],
                colors=[get_color('stim'), get_color('SM'), get_color('sensorimotor'), get_color('motor')]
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
                colors=[get_color('LS'), get_color('JL')],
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
                colors=[get_color('LS'), get_color('JL')],
                plot_resp=False,
                ylim=ylim
                )
    ylim=plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['SM_sound_AV']] * 4,
                cond_suffixes=['sound_LS', 'sound_JL'],
                title_stim='Unique SM electrodes - Sound LS vs JL',
                title_resp='Unique SM electrodes - Sound LS vs JL',
                fig_title='sound_unique_AV_LS_JL',
                labels=['SM unique - LS epoch', 'SM unique - JL epoch'],
                colors=[get_color('LS'), get_color('JL')],
                plot_resp=False
                )
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['SM_visual_AV']] * 4,
                cond_suffixes=['visual_LS', 'visual_JL'],
                title_stim='Unique SM electrodes - Visual LS vs JL',
                title_resp='Unique SM electrodes - Visual LS vs JL',
                fig_title='visual_unique_AV_LS_JL',
                labels=['SM unique - LS epoch', 'SM unique - JL epoch'],
                colors=[get_color('LS'), get_color('JL')],
                plot_resp=False,
                ylim=ylim
                )

    ylim = plot_traces(layout=layout,
                        epo_dict=epo,
                        sig_list = [sig['SM_sound']] * 4,
                        cond_suffixes = ['sound_LS', 'sound_JL'],
                        title_stim='All Sound SM electrodes - LS vs JL',
                        title_resp='All Sound SM electrodes - LS vs JL',
                        fig_title='sound_SM_LS_JL',
                        labels=['sound SM - LS', 'sound SM - JL'],
                        colors=[get_color('LS'), get_color('JL')],
                        plot_resp=False
                        )
    plot_traces(layout=layout,
                        epo_dict=epo,
                        sig_list = [sig['SM_visual']] * 4,
                        cond_suffixes = ['visual_LS', 'visual_JL'],
                        title_stim='All Visual SM electrodes - LS vs JL',
                        title_resp='All Visual SM electrodes - LS vs JL',
                        fig_title='visual_SM_LS_JL',
                        labels=['visual SM - LS', 'visual SM - JL'],
                        colors=[get_color('LS'), get_color('JL')],
                        plot_resp=False
                        )


########## DELAYS ################

def delay_overlaps_modality_brain(layout, data_orig, sig):
    # sound
    val = 1
    fig = plot_brain(data_orig, sig['sound_delay'], get_color('delay', value=val))
    plot_brain(data_orig, sig['delay_SM_sound'], get_color('SM'), fig=fig)
    plot_brain(data_orig, sig['delay_motor_sound'], get_color('motor'), fig=fig)
    plot_brain(data_orig, sig['delay_sensory_sound'], get_color('stim'), fig=fig)
    save_brain_plots(layout, fig, 'delay_SM_motor_A_1', directory='delay')

    fig = plot_brain(data_orig, sig['sound_delay'], get_color('delay', value=val))
    plot_brain(data_orig, sig['delay_SM_sound_A'], get_color('SM'), fig=fig)
    plot_brain(data_orig, sig['delay_SM_common_A'], get_color_old('sensorimotor'), fig=fig)
    plot_brain(data_orig, sig['delay_motor_sound'], get_color('motor'), fig=fig)
    plot_brain(data_orig, sig['delay_sensory_sound'], get_color('stim'), fig=fig)
    save_brain_plots(layout, fig, 'delay_SM_motor_A_2', directory='delay')
    
    # image
    fig = plot_brain(data_orig, sig['image_delay'], get_color('delay', value=val))
    plot_brain(data_orig, sig['delay_SM_image'], get_color('SM'), fig=fig)
    plot_brain(data_orig, sig['delay_motor_image'], get_color('motor'), fig=fig)
    # plot_brain(data_orig, sig['delay_sensory_image'], get_color('stim'), fig=fig)
    save_brain_plots(layout, fig, 'delay_SM_motor_I_1', directory='delay')

    text
    fig = plot_brain(data_orig, sig['text_delay'], get_color('delay', value=val))
    plot_brain(data_orig, sig['delay_SM_text'], get_color('SM'), fig=fig)
    plot_brain(data_orig, sig['delay_motor_text'], get_color('motor'), fig=fig)
    # plot_brain(data_orig, sig['delay_sensory_text'], get_color('stim'), fig=fig)
    save_brain_plots(layout, fig, 'delay_SM_motor_T_1', directory='delay')

    # visual
    fig = plot_brain(data_orig, sig['visual_delay'], get_color('delay', value=val))
    plot_brain(data_orig, sig['delay_SM_visual'], get_color('SM'), fig=fig)
    plot_brain(data_orig, sig['delay_motor_visual'], get_color('motor'), fig=fig)
    plot_brain(data_orig, sig['delay_sensory_visual'], get_color('stim'), fig=fig)
    save_brain_plots(layout, fig, 'delay_SM_motor_V_1', directory='delay')

    fig = plot_brain(data_orig, sig['visual_delay'], get_color('delay', value=val))
    plot_brain(data_orig, sig['delay_SM_visual_V'], get_color('SM'), fig=fig)
    plot_brain(data_orig, sig['delay_SM_common_V'], get_color_old('sensorimotor'), fig=fig)
    plot_brain(data_orig, sig['delay_motor_visual'], get_color('motor'), fig=fig)
    plot_brain(data_orig, sig['delay_sensory_visual'], get_color('stim'), fig=fig)
    save_brain_plots(layout, fig, 'delay_SM_motor_V_2', directory='delay')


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
                colors=[get_color('delay', value=val), get_color('SM'), get_color('motor'), get_color('stim')],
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
                colors=[get_color('delay', value=val), get_color('SM'), get_color('motor')],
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
                colors=[get_color('delay', value=val), get_color('SM'), get_color_old('sensorimotor'), get_color('motor'), get_color('stim')],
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
                colors=[get_color('delay', value=val), get_color('SM'), get_color_old('sensorimotor'), get_color('motor')],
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
                colors=[get_color('delay', value=val), get_color_old('sensorimotor'), get_color('motor')],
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
                colors=[get_color('delay', value=val), get_color('SM'), get_color('motor'), get_color('stim')],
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
                colors=[get_color('delay', value=val), get_color('SM'), get_color('motor')],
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
                colors=[get_color('delay', value=val), get_color('SM'), get_color_old('sensorimotor'), get_color('motor'), get_color('stim')],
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
                colors=[get_color('delay', value=val), get_color('SM'), get_color_old('sensorimotor'), get_color('motor')],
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
                colors=[get_color('delay', value=val), get_color_old('sensorimotor'), get_color('motor')],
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
                colors=[get_color('stim'), get_color('SM'), get_color('motor'), get_color('delay', value=val)]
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
                    colors=[get_color('stim'), get_color('SM'), get_color_old('sensorimotor'), get_color('motor'), get_color('delay', value=val)]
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
                    colors=[get_color('stim'), get_color('SM'), get_color_old('sensorimotor'), get_color('motor'), get_color('delay', value=val)]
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
                colors=[get_color('stim'), get_color('SM'), get_color('motor'), get_color('delay', value=val)]
            )
    
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_visual'], sig['visual_SM_AV'], sig['SM_common_AV'], sig['motor_visual'], sig['visual_delay']] * 2,
                cond_suffixes=['visual_LS'] * 5,
                title_stim='Visual Condition',
                title_resp='Visual Condition',
                fig_title='visual_uniq_common_wDelay',
                labels=['sensory', 'Unique', 'common', 'motor', 'delay'],
                colors=[get_color('stim'), get_color('SM'), get_color_old('sensorimotor'), get_color('motor'), get_color('delay', value=val)]
            )
    
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['sensory_visual'], sig['visual_SM_AV'], sig['SM_common_AV'], sig['motor_visual'], sig['delay_visual_only_v']] * 2,
                cond_suffixes=['visual_LS'] * 5,
                title_stim='Visual Condition',
                title_resp='Visual Condition',
                fig_title='visual_uniq_common_wOnlyDelay',
                labels=['sensory', 'Unique', 'common', 'motor', 'ONLY delay'],
                colors=[get_color('stim'), get_color('SM'), get_color_old('sensorimotor'), get_color('motor'), get_color('delay', value=val)]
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
                colors=[get_color('stim'), get_color('SM'), get_color('motor'), get_color('delay', value=val)]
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
                colors=[get_color('stim'), get_color('SM'), get_color('motor'), get_color('delay', value=val)]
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
                        colors=[get_color('delay'), get_color('sound')])
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['delay_common_AV'], sig['sound_delay_AV']] * 2,
                cond_suffixes=['sound_JL', 'sound_JL'],  
                title_stim='Delay Sound - Common vs Unique SM electrodes, JL Condition',
                title_resp='Delay Sound - Common vs Unique SM electrodes',
                fig_title='delay_common_v_uniq_A_JL',
                labels=['Delay common', 'Uniquely sound'],
                colors=[get_color('delay'), get_color('sound')],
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
                            colors=[get_color('delay'), get_color('visual')],
                            )
    plot_traces(layout=layout,
                epo_dict=epo,
                sig_list=[sig['delay_common_AV'], sig['visual_delay_AV']] * 2,
                cond_suffixes=['visual_JL', 'visual_JL'], 
                title_stim='Delay Visual - Common vs Unique SM electrodes, JL condition',
                title_resp='Delay Visual - Common vs Unique SM electrodes',
                fig_title='delay_common_v_uniq_V_JL',
                labels=['Delay common', 'Uniquely visual'],
                colors=[get_color('delay'), get_color('visual')],
                plot_resp=False,
                ylim=ylim_visual
            )
    

def plot_individual_traces(layout, epo, sig):
    outliers = []
    fig, o = plot_wave(data_epo=epo['resp_text_LS'],
                                   sig_idx=sig['delay_text_only'],
                                   cond='delay text only',
                                   color=get_color('delay'), 
                                   title='delay text individual traces - Resp Aligned', 
                                  plot_individual=True)
    outliers += o
    save_wave(layout, fig, 'resp_text_individual', directory='subject_level')
    fig, o = plot_wave(data_epo=epo['resp_image_LS'],
                                   sig_idx=sig['delay_image_only'],
                                   cond='delay image only',
                                   color=get_color('delay'), 
                                   title='delay image individual traces - Resp Aligned', 
                                  plot_individual=True)
    outliers += o
    save_wave(layout, fig, 'resp_image_individual', directory='subject_level')
    fig, o = plot_wave(data_epo=epo['resp_visual_LS'],
                                   sig_idx=sig['delay_visual_only'],
                                   cond='delay visual only',
                                   color=get_color('delay'), 
                                   title='delay visual individual traces - Resp Aligned', 
                                  plot_individual=True)
    outliers += o
    save_wave(layout, fig, 'resp_visual_individual', directory='subject_level')
    return outliers
    