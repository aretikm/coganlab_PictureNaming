import numpy as np
import pandas as pd
import pyvista as pv
import nibabel as nib
from scipy.spatial.distance import cdist
from einops import rearrange
from sys import platform
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import sys
import os
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
    ROOT = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'
    ROOT = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

preproc = os.path.join(directory, 'Preprocessing')
utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Decoding')
sys.path.append(preproc)
sys.path.append(utils)
sys.path.append(analysis)
import re
from decode_utils import sample_fold, load_roi_data, plot_on_average_AM


##### GET COORDINATES FOR ELECTRODES #####
def _parse_channel(ch):
    subj, label = ch.split('-')
    if '107' in subj:
        subj = 'D107B'
    elif '139' in subj:
        subj = 'D139A'
    else:
        subj = subj[0] + subj[1:].lstrip('0')
    return subj, label


def get_coor(chs, method='individual'):
    """
    Given channels like ['D23-RASF1', ...], return a dataframe of 3D
    coordinates per electrode. method: 'individual' | 'group' | 'ras'.
    Requires ieeg/mne utilities importable in your environment.
    """
    import mne
    from ieeg.viz.mri import subject_to_info, force2frame, get_sub_dir  # noqa: F401

    parsed = {}
    for ch in chs:
        subj, label = _parse_channel(ch)
        parsed.setdefault(subj, []).append(label)

    print(parsed.keys())
    df_coords = pd.DataFrame(columns=['subj', 'label', 'x', 'y', 'z'])
    HOME = os.path.expanduser("~")

    for subj, labels in parsed.items():
        coord_map = {}

        if method == 'individual':
            trans = mne.transforms.Transform(fro='head', to='mri')
        elif method == 'group':
            to_fsaverage = mne.read_talxfm(subj, get_sub_dir())
            trans = mne.transforms.Transform(fro='head', to='mri', trans=to_fsaverage['trans'])
        elif method == 'ras':
            path = os.path.join(HOME, f"Box\\ECoG_Recon\\{subj}\\elec_recon\\{subj}_elec_locations_RAS.txt")
            try:
                with open(path, 'r') as f:
                    lines = f.readlines()
            except FileNotFoundError:
                print(f"Warning: File not found for subject {subj}")
                continue
            for line in lines:
                parts = line.strip().split()
                label = parts[0] + parts[1]
                try:
                    x, y, z = map(float, parts[2:5])
                    coord_map[label] = (x, y, z)
                except ValueError:
                    continue

        if method in ('individual', 'group'):
            info = subject_to_info(subj)
            montage = info.get_montage()
            force2frame(montage, trans.from_str)
            montage.apply_trans(trans)
            coord_map = {k: v for k, v in montage.get_positions()['ch_pos'].items()}

        for label in labels:
            if label in coord_map:
                x, y, z = coord_map[label]
                if method in ('individual', 'group'):
                    x, y, z = 1000 * x, 1000 * y, 1000 * z
                df_coords.loc[len(df_coords)] = [subj, label, x, y, z]
            else:
                print(f"Warning: Label {label} not found for subject {subj}")
                df_coords.loc[len(df_coords)] = [subj, label, np.nan, np.nan, np.nan]

    return df_coords


###### DENSITY PLOTTING ######
def load_fsaverage_mesh(subjects_dir, hemi, surf='pial'):
    """Returns (vertices, faces) for use as a real PyVista mesh."""
    path = os.path.join(subjects_dir, 'fsaverage', 'surf', f'{hemi}.{surf}')
    verts, faces = nib.freesurfer.read_geometry(path)
    faces_pv = np.hstack([np.full((faces.shape[0], 1), 3), faces]).astype(np.int64)
    return verts, faces_pv


def compute_density(electrode_coords_mm, electrode_values, surf_verts_mm,
                     bandwidth=15.0, max_distance=30.0):
    """Value-weighted Gaussian density on surface vertices."""
    electrode_coords_mm = np.asarray(electrode_coords_mm, dtype=float)
    electrode_values = np.asarray(electrode_values, dtype=float)
    n_v = surf_verts_mm.shape[0]

    if len(electrode_coords_mm) == 0:
        shape = (n_v,) if electrode_values.ndim == 1 else (n_v, electrode_values.shape[0])
        return np.full(shape, np.nan)

    distances = cdist(surf_verts_mm, electrode_coords_mm)
    mask = distances.min(axis=1) < max_distance
    kernel = np.exp(-distances ** 2 / (2 * bandwidth ** 2))
    kernel[~mask] = 0.0

    if electrode_values.ndim == 1:
        density = kernel @ electrode_values
        density[~mask] = np.nan
    else:
        density = kernel @ electrode_values.T
        density[~mask, :] = np.nan

    return density


def plot_network_coverage_rgb(chans_list, colors, labels=None,
                               bandwidth=10.0, max_distance=24.0,
                               base_gray=(0.99, 0.99, 0.99),
                               n_show=None):
    """
    chans_list : list of channel-name lists, one per network
    colors     : list of (r, g, b) tuples, one per network, same length as chans_list
    labels     : optional list of legend labels, same length as chans_list
    """
    from ieeg.viz.mri import get_sub_dir

    assert len(chans_list) == len(colors), "chans_list and colors must be the same length"
    if labels is None:
        labels = [f'Network {i+1}' for i in range(len(chans_list))]

    if n_show is not None:
        chans_list = chans_list[:n_show]
        colors = colors[:n_show]
        labels = labels[:n_show]

    subj_dir = get_sub_dir()

    def hemi_density(chans, verts):
        coords = get_coor(chans, method='group')
        pos = coords[['x', 'y', 'z']].dropna().values
        vals = np.ones(len(pos))
        return compute_density(pos, vals, verts, bandwidth=bandwidth, max_distance=max_distance)

    def composite_rgb(dens_list, colors, base_gray=(0.99, 0.99, 0.99), sharpness=4.0):
        dens_list = [np.nan_to_num(d, nan=0.0) for d in dens_list]
        norms = [d / d.max() if d.max() > 0 else d for d in dens_list]
        norms_sharp = [n ** sharpness for n in norms]  # >1 suppresses weak contributions

        total = np.sum(norms_sharp, axis=0)
        strength = np.clip(np.sum(norms, axis=0), 0, 1)[:, None]  # keep original strength for gray falloff

        n_verts = len(dens_list[0])
        blend = np.zeros((n_verts, 3))
        nz = total > 0
        weighted_sum = np.zeros((n_verts, 3))
        for norm_sharp, color in zip(norms_sharp, colors):
            weighted_sum[nz] += np.outer(norm_sharp[nz], color)
        blend[nz] = weighted_sum[nz] / total[nz, None]

        rgb = np.array(base_gray) * (1 - strength) + blend * strength
        return np.clip(rgb, 0, 1)

    plotter = pv.Plotter(off_screen=True) 

    for hemi in ('lh', 'rh'):
        verts, faces_pv = load_fsaverage_mesh(subj_dir, hemi, surf='pial')
        dens_list = [hemi_density(chans, verts) for chans in chans_list]
        rgb = composite_rgb(dens_list, colors)
        # dens_list = [hemi_density(chans, verts) for chans in chans_list]
        # rgb = composite_rgb_categorical(dens_list, colors)

        mesh = pv.PolyData(verts, faces_pv)
        mesh["colors"] = (rgb * 255).astype(np.uint8)

        plotter.add_mesh(mesh, scalars="colors", rgb=True, smooth_shading=True,
                            ambient=0.5, diffuse=0.6, specular=0.0)

    plotter.background_color = 'white'

    def rgb_to_hex(rgb):
        return '#{:02x}{:02x}{:02x}'.format(*(int(round(c * 255)) for c in rgb))

    legend_entries = [[label, rgb_to_hex(color)] for label, color in zip(labels, colors)]

    plotter.add_legend(
        labels=legend_entries,
        bcolor='white',
        face='rectangle',
        size=(0.18, 0.12),
        loc='lower right',
    )

    big_lab = "-".join([l.replace(" ", "_") for l in labels])
    save_to = os.path.join(ROOT, 'derivatives', 'grouped', 'density', f'{int(bandwidth)}bw_{int(max_distance)}md', big_lab)
    os.makedirs(save_to, exist_ok=True)

    plotter.camera_position = 'yz'
    plotter.render()

    plotter.screenshot(os.path.join(save_to, f"{big_lab}_rh.png"))

    plotter.camera.position = (
        -plotter.camera.position[0],
        plotter.camera.position[1],
        plotter.camera.position[2],
    )
    plotter.render()
    plotter.screenshot(os.path.join(save_to, f"{big_lab}_lh.png"))

    return plotter


def plot_network_coverage_medial(
    chans_list, colors, labels=None,
    bandwidth=10.0, max_distance=24.0,
    base_gray=(0.99, 0.99, 0.99),
    n_show=None
):
    """
    Plot density coverage on the medial surface of each hemisphere.
    Uses the same Gaussian density and RGB blending as the lateral plot.
    """

    from ieeg.viz.mri import get_sub_dir

    assert len(chans_list) == len(colors)

    if labels is None:
        labels = [f'Network {i+1}' for i in range(len(chans_list))]

    if n_show is not None:
        chans_list = chans_list[:n_show]
        colors = colors[:n_show]
        labels = labels[:n_show]

    subj_dir = get_sub_dir()

    def hemi_density(chans, verts):
        coords = get_coor(chans, method='group')
        pos = coords[['x', 'y', 'z']].dropna().values
        vals = np.ones(len(pos))

        return compute_density(
            pos, vals, verts,
            bandwidth=bandwidth,
            max_distance=max_distance
        )

    def composite_rgb(dens_list, colors, sharpness=4.0):

        dens_list = [
            np.nan_to_num(d, nan=0.0)
            for d in dens_list
        ]

        norms = [
            d / d.max() if d.max() > 0 else d
            for d in dens_list
        ]

        norms_sharp = [n ** sharpness for n in norms]

        total = np.sum(norms_sharp, axis=0)

        strength = np.clip(
            np.sum(norms, axis=0), 0, 1
        )[:, None]

        n_verts = len(dens_list[0])
        blend = np.zeros((n_verts, 3))

        nz = total > 0

        weighted_sum = np.zeros((n_verts, 3))

        for norm_sharp, color in zip(norms_sharp, colors):
            weighted_sum[nz] += np.outer(
                norm_sharp[nz], color
            )

        blend[nz] = weighted_sum[nz] / total[nz, None]

        rgb = (
            np.array(base_gray) * (1 - strength)
            + blend * strength
        )

        return np.clip(rgb, 0, 1)

    # Save directory
    big_lab = "-".join([
        l.replace(" ", "_") for l in labels
    ])

    save_to = os.path.join(
        ROOT,
        'derivatives',
        'grouped',
        'density',
        f'{int(bandwidth)}bw_{int(max_distance)}md',
        big_lab
    )
    print("Saving medial plots to:", save_to)

    os.makedirs(save_to, exist_ok=True)

    plotters = {}

    # Plot each hemisphere separately
    for hemi in ('lh', 'rh'):

        verts, faces_pv = load_fsaverage_mesh(
            subj_dir, hemi, surf='pial'
        )

        dens_list = [
            hemi_density(chans, verts)
            for chans in chans_list
        ]

        rgb = composite_rgb(dens_list, colors)

        mesh = pv.PolyData(verts, faces_pv)
        mesh["colors"] = (rgb * 255).astype(np.uint8)

        plotter = pv.Plotter(
            off_screen=True,
            window_size=(1600, 1000)
        )

        plotter.add_mesh(
            mesh,
            scalars="colors",
            rgb=True,
            smooth_shading=True,
            ambient=0.5,
            diffuse=0.6,
            specular=0.0
        )

        plotter.background_color = 'white'

        # Legend
        def rgb_to_hex(rgb):
            return '#{:02x}{:02x}{:02x}'.format(
                *(int(round(c * 255)) for c in rgb)
            )

        legend_entries = [
            [label, rgb_to_hex(color)]
            for label, color in zip(labels, colors)
        ]

        plotter.add_legend(
            labels=legend_entries,
            bcolor='white',
            face='rectangle',
            size=(0.18, 0.12),
            loc='lower right'
        )

        # Medial camera
        center = np.array(mesh.center)

        if hemi == 'lh':
            direction = np.array([1, 0, 0])
        else:
            direction = np.array([-1, 0, 0])

        camera_pos = center + 300 * direction

        plotter.camera_position = [
            camera_pos,
            center,
            (0, 0, 1)
        ]

        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = 95

        plotter.render()

        plotter.screenshot(
            os.path.join(
                save_to,
                f"{big_lab}_{hemi}_medial.png"
            )
        )
        filename = os.path.join(save_to, f"{big_lab}_{hemi}_medial.png")
        print(f"Saved {hemi}: {os.path.isfile(filename)}")

        plotters[hemi] = plotter

    return plotters


def plot_network_coverage_individual(
    chans_list, colors, labels=None,
    bandwidth=10.0, max_distance=24.0,
    base_gray=(0.99, 0.99, 0.99)
):
    from ieeg.viz.mri import get_sub_dir

    assert len(chans_list) == len(colors)

    if labels is None:
        labels = [f'Network {i+1}' for i in range(len(chans_list))]

    subj_dir = get_sub_dir()

    def hemi_density(chans, verts):
        coords = get_coor(chans, method='group')
        pos = coords[['x', 'y', 'z']].dropna().values
        vals = np.ones(len(pos))

        return compute_density(
            pos, vals, verts,
            bandwidth=bandwidth,
            max_distance=max_distance
        )

    def density_to_rgb(density, color):
        density = np.nan_to_num(density, nan=0.0)

        norm = density / density.max() if density.max() > 0 else density

        strength = np.clip(norm, 0, 1)[:, None]

        rgb = (
            np.array(base_gray) * (1 - strength)
            + np.array(color) * strength
        )

        return np.clip(rgb, 0, 1)

    save_to = os.path.join(
        ROOT, 'derivatives', 'grouped', 'density',
        f'{int(bandwidth)}bw_{int(max_distance)}md',
        'individual'
    )
    os.makedirs(save_to, exist_ok=True)
    # print(save_to)

    plotters = {}

    for i, (chans, color, label) in enumerate(zip(chans_list, colors, labels)):

        print(f'Plotting {label}')

        plotter = pv.Plotter(off_screen=True)

        for hemi in ('lh', 'rh'):

            verts, faces_pv = load_fsaverage_mesh(
                subj_dir, hemi, surf='pial'
            )

            density = hemi_density(chans, verts)
            rgb = density_to_rgb(density, color)

            mesh = pv.PolyData(verts, faces_pv)
            mesh['colors'] = (rgb * 255).astype(np.uint8)

            plotter.add_mesh(
                mesh,
                scalars='colors',
                rgb=True,
                smooth_shading=True,
                ambient=0.5,
                diffuse=0.6,
                specular=0.0
            )

        plotter.background_color = 'white'

        label_clean = label.replace(' ', '_')

        plotter.camera_position = 'yz'
        plotter.render()

        plotter.screenshot(
            os.path.join(save_to, f'{label_clean}_rh.png')
        )

        plotter.camera.position = (
            -plotter.camera.position[0],
            plotter.camera.position[1],
            plotter.camera.position[2]
        )

        plotter.render()

        plotter.screenshot(
            os.path.join(save_to, f'{label_clean}_lh.png')
        )

        plotters[label] = plotter

    return plotters


##### CHANNEL IMPORTANCE STUFF ##### 
def get_channel_importance(output, time_agg='mean', baseline_window=None, use_null=False):
    """
    Collapse a decoder's per-fold importance (folds x channels x time) into
    a single (time x channels) array, averaged across folds.

    Normalization is applied in this priority order:
      1. If use_null=True and output contains 'null_mean'/'null_std'
         (from svm_decoder with compute_null=True), z-score against the
         label-shuffled null: (real - null_mean) / null_std.
      2. Else if baseline_window is given, z-score against that window's
         own mean/std per channel.
      3. Else return raw (unnormalized) importance.

    Parameters
    ----------
    baseline_window : tuple (start_idx, stop_idx) into the time axis.
        Only used as a fallback when null stats aren't present in `output`.
    use_null : bool
        Set False to force baseline-window (or raw) normalization even if
        null stats are available -- useful for side-by-side comparison.
    """
    importance_stack = np.stack(output["importance"])
    mean_importance = importance_stack.mean(axis=0)  # channels x time

    # if use_null and "null_mean" in output and "null_std" in output:
    #     null_std_safe = np.where(output["null_std"] == 0, np.finfo(float).eps, output["null_std"])
    #     mean_importance = (mean_importance - output["null_mean"]) / null_std_safe

    # elif baseline_window is not None:
    #     b0, b1 = baseline_window
    #     baseline = mean_importance[:, b0:b1]
    #     mu = baseline.mean(axis=1, keepdims=True)
    #     sd = baseline.std(axis=1, keepdims=True)
    #     sd[sd == 0] = np.finfo(float).eps
    #     mean_importance = (mean_importance - mu) / sd

    return rearrange(mean_importance, 'c t -> t c')


def align_importance_to_coords(chans, coords_df, values):
    """Reorder/filter coords_df to match `values` aligned to `chans`."""
    key_to_val = {_parse_channel(ch): v for ch, v in zip(chans, values)}
    coords_df = coords_df.copy()
    coords_df['val'] = coords_df.apply(
        lambda r: key_to_val.get((r['subj'], r['label']), np.nan), axis=1
    )
    return coords_df.dropna(subset=['x', 'y', 'z', 'val']).reset_index(drop=True)


def importance_to_colors(values, cmap_name, vmin=None, vmax=None):
    values = np.asarray(values)
    vmin = values.min() if vmin is None else vmin
    vmax = values.max() if vmax is None else vmax
    norm_ = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.get_cmap(cmap_name)
    rgba = cmap(norm_(values))
    return [tuple(c[:3]) for c in rgba]


def plot_importance_on_brain(
    channel_names, importance_values,
    cmap_name='Blues', vmin=None, vmax=None,
    fixed_size=0.35, surface='pial', transparency=0.35,
    draw_cbar=False, fig=None,
):
    """Plot per-electrode importance values on the average brain surface.

    Requires `plot_on_average_AM` to be importable from your viz utils.
    """
    channel_names = np.asarray(channel_names)
    importance_values = np.asarray(importance_values)
    subj_prefix = np.array([ch.split('-')[0] for ch in channel_names])

    vmin = importance_values.min() if vmin is None else vmin
    vmax = importance_values.max() if vmax is None else vmax

    for subj in np.unique(subj_prefix):
        mask = subj_prefix == subj
        picks = [ch.split('-', 1)[1] for ch in channel_names[mask]]
        colors = importance_to_colors(importance_values[mask], cmap_name, vmin, vmax)
        subj_clean = re.sub(r"^D0*", "D", subj)

        fig = plot_on_average_AM(  # noqa: F821 -- provided by your viz module
            sigs=subj_clean,
            picks=picks,
            size=fixed_size,
            color=colors,
            hemi='split',
            surface=surface,
            fig=fig,
            transparency=transparency,
        )

    if draw_cbar:
        fig_cbar, ax = plt.subplots(figsize=(1, 4))
        norm_ = mcolors.Normalize(vmin=vmin, vmax=vmax)
        cb = plt.colorbar(cm.ScalarMappable(norm=norm_, cmap=cmap_name), cax=ax)
        cb.set_label("Channel importance")
        plt.show()
        return fig, fig_cbar

    return fig



def plot_significance_raster(sig_mask, channel_names=None, times=None,
                               sort_by='first_onset', figsize=None,
                               linewidth=3, color='#1f77b4', ax=None):
    """
    Plot channel x time significance as horizontal line segments,
    one row per channel.

    Parameters
    ----------
    sig_mask : ndarray, channels x time (bool)
        From cluster_permutation_test_channels(...)["sig_mask"].
    channel_names : list of str, optional
        Used for y-tick labels. If None, channels are labeled by index.
    times : ndarray, optional
        Time values (same length as sig_mask.shape[1]) for the x-axis,
        e.g. np.linspace(tmin, tmax, n_time). If None, uses sample indices.
    sort_by : 'first_onset' | 'n_significant' | None
        'first_onset' -- channels with earliest significant timepoint first.
        'n_significant' -- channels with the most significant time first.
        None -- keep original channel order.
    """
    n_channels, n_time = sig_mask.shape
    times = np.arange(n_time) if times is None else np.asarray(times)
    channel_names = (
        [str(i) for i in range(n_channels)] if channel_names is None
        else list(channel_names)
    )

    # --- ordering ---
    if sort_by == 'first_onset':
        first_onset = np.array([
            np.argmax(row) if row.any() else n_time
            for row in sig_mask
        ])
        order = np.argsort(first_onset)
    elif sort_by == 'n_significant':
        order = np.argsort(sig_mask.sum(axis=1))[::-1]
    else:
        order = np.arange(n_channels)

    if figsize is None:
        figsize = (10, max(3, n_channels * 0.12))
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    for row_idx, c in enumerate(order):
        row = sig_mask[c]
        if not row.any():
            continue
        # find contiguous True runs
        diff = np.diff(row.astype(int))
        starts = np.where(diff == 1)[0] + 1
        stops = np.where(diff == -1)[0] + 1
        if row[0]:
            starts = np.r_[0, starts]
        if row[-1]:
            stops = np.r_[stops, n_time]

        for s, e in zip(starts, stops):
            ax.hlines(row_idx, times[s], times[min(e, n_time - 1)],
                        linewidth=linewidth)#, color=color)

    ax.set_yticks(range(n_channels))
    ax.set_yticklabels([channel_names[c] for c in order], fontsize=6)
    ax.set_ylim(-1, n_channels)
    ax.set_xlabel("Time")
    ax.set_ylabel("Channel")
    ax.set_title("Cluster-corrected significant activation channel x time")
    ax.set_xlim(times[0], times[-1])

    return fig, ax


def plot_heatmaps(channel_importance, masked_importance, null_importance, time):
    '''
    channel_importance = get_channel_importance(ST_results)
    null_importance = ST_results['null_importance']
    '''
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(channel_importance.T, extent=[time[0], time[-1], 0, channel_importance.shape[1]], origin='lower', aspect='auto')
    ax[2].imshow(masked_importance.T, extent=[time[0], time[-1], 0, channel_importance.shape[1]], origin='lower', aspect='auto')
    ax[1].imshow(null_importance.mean(axis=0),extent=[time[0], time[-1], 0, channel_importance.shape[1]], origin='lower', aspect='auto')
    ax[0].set_title('Raw (Haufe Transformed) Channel Importance')
    ax[2].set_title('Masked Channel Importance')
    ax[1].set_title('Shuffled Channel Importance')
    return fig, ax


if __name__ == "__main__":
    import os
    from group import get_color
    ROOT = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

    _, _, chans_A = load_roi_data(ROOT, 'sensory_sound_AIT', 'stim_sound_LS', tmin=0, tmax=0.1, use_suff='v2', return_chans=True)
    _, _, chans_B = load_roi_data(ROOT, 'sensory_image_AIT', 'stim_sound_LS', tmin=0, tmax=0.1, use_suff='v2', return_chans=True)
    _, _, chans_C = load_roi_data(ROOT, 'motor_common_AIT', 'stim_sound_LS', tmin=0, tmax=0.1, use_suff='v2', return_chans=True)
    _, _, chans_D = load_roi_data(ROOT, 'SM_common_AIT', 'stim_sound_LS', tmin=0, tmax=0.1, use_suff='v2', return_chans=True)

    plot_list = [chans_A, chans_B, chans_C, chans_D]
    labs = ['Auditory Perception', 'Visual Perception', 'Production', 'P+P']
    color_list = [get_color('sound'), get_color('image'), get_color('text'), get_color('sensorimotor')]
    
    plotter = plot_network_coverage_rgb(plot_list, color_list, labels=labs,
                                        bandwidth=8.0, max_distance=12.0)

    # for n in range(1, 5):
    #     plot_network_coverage_rgb(
    #         plot_list,
    #         color_list,
    #         labels=labs,
    #         bandwidth=8.0,
    #         max_distance=20.0,
    #         n_show=n
    #     )
    # for n in range(1, 5):
    #     plot_network_coverage_medial(
    #         plot_list,
    #         color_list,
    #         labels=labs,
    #         bandwidth=8.0,
    #         max_distance=20.0,
    #         n_show=n
    #     )

    # plotters = plot_network_coverage_individual(
    #     plot_list,
    #     color_list,
    #     labels=labs,
    #     bandwidth=8.0,
    #     max_distance=20.0
    # )

    print('pause')