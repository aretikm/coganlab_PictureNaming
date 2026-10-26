import logging

logger = logging.getLogger(__name__)

import os
import sys
from bids import BIDSLayout  # pybids


def test_logger():
    logger.info("TESTTESTTESTEST")


def get_bids_layout(task_name, task_v):
    '''Gets a BIDS layout

    Does all the layout stuff and returns the layout
    Args:
        task_name (str): for example, 'PictureNaming'
        task_v (float or str): for example, 1.3, BIDS task version 
    '''
    HOME = os.path.expanduser("~")
    LAB_root = os.path.join(HOME, "Box", "CoganLab")
    PN_path = os.path.join(LAB_root, ("BIDS-" + str(task_v) + "_" + task_name), "BIDS")

    # print("PN path: {}".format(PN_path))
    # layout is a lightweight container for all files in a BIDS directory
    layout = BIDSLayout(PN_path, derivatives=True)
    print(layout)
    return layout


def line_filter_wrapper(layout, sub, good=None, deriv_folder='clean', njobs: int = -1):
    ''' Perform line filtering

    Function takes a BIDS layout and subject ID
    and returns True if line filtering was successful

    Currently, line filtering done on 60 hz line noise and
    also looks at (?) all freqs

    Args:
        layout: BIDSLayout
        sub (str): subject to do
    '''
    from ieeg.io import raw_from_layout, save_derivative
    from ieeg.mt_filter import line_filter
    print("Line Filtering Subject: {}".format(sub))
    if good is None:
        raw = raw_from_layout(layout, subject=sub, extension='.edf', preload=True)
    else:
        raw = good
    line_filter(raw, mt_bandwidth=10., n_jobs=njobs, copy=False, verbose=10,
        filter_length='700ms', freqs=[60], notch_widths=20)
    # line_filter(raw, mt_bandwidth=10., n_jobs=njobs, copy=False, verbose=10,
    #     filter_length='700ms', freqs=None,
    #     notch_widths=20)

    PN_path = layout.root
    print(PN_path)

    # Check if derivatives folder exists and create if not
    if not os.path.exists(os.path.join(PN_path, "derivatives")):
        os.mkdir(os.path.join(PN_path, "derivatives"))
        os.mkdir(os.path.join(PN_path, "derivatives", deriv_folder))
    elif not os.path.exists(os.path.join(PN_path, "derivatives", deriv_folder)):
        os.mkdir(os.path.join(PN_path, "derivatives", deriv_folder))

    # save the data
    save_derivative(raw, layout, deriv_folder, True)
    logger.info(f"Sub {sub} line filtered")
    return True


def load_data_wrapper(layout, sub, deriv, car, mark_chans, crop_empty=False):
    '''Loads data based on subject and derivative

    Args:
        layout: BIDSLayout
        sub (str): subject id
        deriv (str): derivative to load from (ex. "clean")
        car (bool): Performs common average referencing if true
        mark_chans (bool): Runs channel_outlier_marker if true
            This only needs to be done once per patient
    '''
    from ieeg.io import raw_from_layout, update
    from ieeg.navigate import crop_empty_data, channel_outlier_marker
    from ieeg.io import update
    logging.debug("Loading raw data for subject {}".format(sub))
    raw = raw_from_layout(layout.derivatives[("derivatives/" + deriv)],
                          subject=sub, desc=deriv,
                          extension='.edf', preload=False)
    if "Trigger" in raw.ch_names:
        raw.drop_channels(["Trigger"])

    if crop_empty:
        good = crop_empty_data(raw, )
    else:
        good = raw
    if mark_chans:
        raw.info['bads'] = channel_outlier_marker(good, 3, 2)
        update(raw, layout, "auto-detected from channel_outlier_marker")
        
    
    print("Dropping bad channels: {}".format(raw.info['bads']))
    good.drop_channels(raw.info['bads'])
    
    good.load_data(verbose='INFO')

    if car:
        ch_type = raw.get_channel_types(only_data_chs=True)[0]
        good.set_eeg_reference(ref_channels="average", ch_type=ch_type)
        logging.debug(f"{sub}: Common Average Referencing")
    
    logging.info(f"{sub} data loaded")
    return good

def zip_epochs(epochs):
    """
    Returns a zip object of (epoch, times, name) tuples.
    'visual' is split into 'Stimulus/image' and 'Stimulus/text' with appropriate names.
    StimulusOffset epochs mirror Stimulus epochs but use STIMOFF_WINDOW.
    """
    special_cases = {
        'StartCue': {'times': (-1, 1),  'name': 'start'},
        'GoCue':    {'times': (-4, 4),  'name': 'go'},
        'Response': {'times': (-4, 4),  'name': 'resp'},
    }
    out_epochs, t_s, names = [], [], []

    for epoch in epochs:
        if epoch in special_cases:
            case = special_cases[epoch]
            out_epochs.append(epoch)
            t_s.append(case['times'])
            names.append(case['name'])

        # ── StimulusOffset: visual (image + text combined) ──────────────────
        elif 'visual' in epoch and 'StimulusOffset' in epoch:
            cond = "stimoff_visual"
            cond += "_JL" if "JustListen" in epoch else "_LS"
            if "JustListen" in epoch:
                out_epochs.append(['StimulusOffset/image/JustListen', 'StimulusOffset/text/JustListen'])
            else:
                out_epochs.append(['StimulusOffset/image/ListenSpeak', 'StimulusOffset/text/ListenSpeak'])
            t_s.append((-2,2))
            names.append(cond)

        # ── StimulusOffset: specific modality ───────────────────────────────
        elif 'StimulusOffset' in epoch:
            n = epoch.split('/')[1]   # 'image', 'text', or 'sound'
            cond = f"stimoff_{n}"
            if 'JustListen' in epoch:
                cond += '_JL'
                out_epochs.append(epoch)
            elif 'ListenSpeak' in epoch:
                cond += '_LS'
                out_epochs.append(epoch)
            else:
                # no condition suffix — pool both
                out_epochs.append([f'StimulusOffset/{n}/JustListen', f'StimulusOffset/{n}/ListenSpeak'])
            t_s.append((-2,2))
            names.append(cond)

        # ── Stimulus: visual (image + text combined) ─────────────────────────
        elif 'visual' in epoch and 'Stimulus' in epoch:
            n = epoch.split('/')[1]
            cond = f"stim_{n}"
            cond += "_JL" if "JustListen" in epoch else "_LS"
            if "JustListen" in epoch:
                out_epochs.append(['Stimulus/image/JustListen', 'Stimulus/text/JustListen'])
            else:
                out_epochs.append(['Stimulus/image/ListenSpeak', 'Stimulus/text/ListenSpeak'])
            t_s.append((-4, 5))
            names.append(cond)

        elif 'visual' in epoch and 'Response' in epoch:
            n = epoch.split('/')[1]
            cond = f"resp_{n}"
            cond += "_JL" if "JustListen" in epoch else "_LS"
            if "JustListen" in epoch:
                out_epochs.append(['Response/image/JustListen', 'Response/text/JustListen'])
            else:
                out_epochs.append(['Response/image/ListenSpeak', 'Response/text/ListenSpeak'])
            t_s.append((-4, 4))
            names.append(cond)

        elif 'visual' in epoch and 'GoCue' in epoch:
            n = epoch.split('/')[1]
            cond = f"go_{n}"
            cond += "_JL" if "JustListen" in epoch else "_LS"
            if "JustListen" in epoch:
                out_epochs.append(['GoCue/image/JustListen', 'GoCue/text/JustListen'])
            else:
                out_epochs.append(['GoCue/image/ListenSpeak', 'GoCue/text/ListenSpeak'])
            t_s.append((-4, 4))
            names.append(cond)

        # ── Stimulus: specific modality ──────────────────────────────────────
        elif "Stimulus" in epoch:
            n = epoch.split('/')[1]
            cond = f"stim_{n}"
            if 'JustListen' in epoch:
                cond += '_JL'
                out_epochs.append(epoch)
            elif 'ListenSpeak' in epoch:
                cond += '_LS'
                out_epochs.append(epoch)
            else:
                out_epochs.append([f'Stimulus/{n}/JustListen', f'Stimulus/{n}/ListenSpeak'])
            t_s.append((-4, 5))
            names.append(cond)

        elif "Response" in epoch:
            n = epoch.split('/')[1]
            cond = f"resp_{n}"
            if 'JustListen' in epoch:
                cond += '_JL'
            elif 'ListenSpeak' in epoch:
                cond += '_LS'
            out_epochs.append(epoch)
            t_s.append((-4, 4))
            names.append(cond)

        elif "GoCue" in epoch:
            n = epoch.split('/')[1]
            cond = f"go_{n}"
            if 'JustListen' in epoch:
                cond += '_JL'
            elif 'ListenSpeak' in epoch:
                cond += '_LS'
            out_epochs.append(epoch)
            t_s.append((-4, 4))
            names.append(cond)

        elif "Cue" in epoch:
            t_s.append((-4, 4))
            out_epochs.append(["StartCue/JustListen", "StartCue/ListenSpeak"])
            names.append("startcue")

    print(f"Epochs: {out_epochs}, Times: {t_s}, Conds: {names}")
    return zip(out_epochs, t_s, names)


def plot_specs(root, sub, good, ep):
    '''Wrapper function to plot spectrograms without rerunning multitaper and wavelet.
    Can add param to plot only one or the other later.
    '''
    epochs = zip_epochs(ep)
    epoch, t, names = zip(*epochs) #unzips into epoch, t, and name
    plot_chans(root, sub, conds=names, spec_type='wavelet', good=good)
    #plot_chans(layout, sub, conds=names, spec_type='multitaper')


def plot_chans(root, sub, conds, spec_type, good=None, njobs: int = -1):
    '''Plots channel grids

    Args:
        conds (list of str): names of conds to plot - matches 'names' in zipped object
        spec_type (str): wavelet or multitaper
    '''
    import mne.time_frequency
    import matplotlib.pyplot as plt
    from ieeg.io import get_bad_chans
    from ieeg.viz.ensemble import chan_grid
    from ieeg.viz.parula import parula_map
    if type(root) is not str:
        root = root.root

    for cond in conds:
        filename = os.path.join(root, 'derivatives', 'spec', spec_type, sub, f'{cond}-tfr.h5')
        spec = mne.time_frequency.read_tfrs(filename)
        if good:
            fnames = [os.path.relpath(f, root) for f in good.filenames]
            spec.info['description'] = "files: " + ",".join(fnames)
        # info_file = os.path.join(layout.root, spec.info['subject_info']['files'][0])
        # load the first file back out
        desc = spec.info['description']
        if desc.startswith("files:"):
            fnames = desc.replace("files: ", "").split(",")
            info_file = os.path.join(root, fnames[0])
            # info_file = info_file.replace(" ", "")
            all_bad = get_bad_chans(info_file)
            print(all_bad)
        else:
            raise ValueError("No filenames found in info['description']")
        # all_bad = get_bad_chans(info_file)
        spec.info.update(bads=[b for b in all_bad if b in spec.ch_names])

        if spec_type == 'wavelet':
            figs = chan_grid(spec, size=(20,10),
                                vlim=(-2, 2), cmap=parula_map,
                                show=False, yscale="log")
        elif spec_type == 'multitaper':
            figs = chan_grid(spec, size=(20, 10),
                             vlim=(0.7, 1.4), cmap=parula_map,
                             show=False)
        fig_path = os.path.join(root, 'derivatives', 'spec', spec_type, sub, 'figs')
        if not os.path.exists(fig_path):
            os.makedirs(fig_path)

        for i, f in enumerate(figs):
            f.savefig(os.path.join(fig_path, f'{sub}_{cond}_{i + 1}.jpg'), bbox_inches='tight')
            plt.close(f)
    
    return True


def run_wavelet_spec(root, sub, good, ep, plot, njobs: int = -1):
    '''Creates wavelet spectrogram trf files and plots (optional)
    based on inputted zip object

    Args:
        good (rawEDF): data file of clean data
        epochs (zip object): conditions to process
        plot (bool): plots and saves figs if True
    '''
    from ieeg.navigate import trial_ieeg, outliers_to_nan
    from ieeg.timefreq.utils import crop_pad, wavelet_scaleogram
    from ieeg.calc.scaling import rescale
    import numpy as np
    import mne

    if type(root) is not str:
        root = root.root
    logging.info(f"{sub}: Running Wavelet")
    save_dir = os.path.join(root, 'derivatives', 'spec', 'wavelet', sub)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    epochs = zip_epochs(ep)
    for epoch, t, name in epochs:
        times = [None, None]
        times[0] = t[0] - 0.5
        times[1] = t[1] + 0.5

        trials = trial_ieeg(good, epoch, times, preload=True)
        outliers_to_nan(trials, outliers=10)
        spec = wavelet_scaleogram(trials, n_jobs=njobs, decim=int(
            good.info['sfreq'] / 100))
        crop_pad(spec, "0.5s")
        if name == "start":
            base = spec.copy().crop(-0.5, 0)

        spec_a = rescale(spec, base, copy=True, mode='ratio').average(
            lambda x: np.nanmean(x, axis=0), copy=True
        )

        spec_a._data = np.log10(spec_a._data) * 20
        # using layout.root below here
        fnames = [os.path.relpath(f, root) for f in good.filenames]
        # spec_a.info['subject_info']['files'] = tuple(fnames)
        spec_a.info['description'] = "files: " + ",".join(fnames)
        spec_a.info['bads'] = good.info['bads']
        filename = os.path.join(save_dir, f'{name}-tfr.h5')
        mne.time_frequency.write_tfrs(filename, spec_a, overwrite=True)

    if plot:
        epochs = zip_epochs(ep)
        epoch, t, names = zip(*epochs) #unzips into epoch, t, and name
        check = plot_chans(root, sub, conds=names, spec_type='wavelet')


def run_multitaper_spec(root, sub, good, ep, plot, njobs: int = -1):
    '''Creates multitaper spectrogram trf files and plots (optional)
    based on inputted zip object

    Args:
        good (rawEDF): data file of clean data
        epochs (zip object): conditions to process
        plot (bool): plots and saves figs if True
    '''
    from ieeg.navigate import trial_ieeg, outliers_to_nan
    from ieeg.timefreq.utils import crop_pad, wavelet_scaleogram
    from ieeg.calc.scaling import rescale
    import numpy as np
    import mne
    if type(root) is not str:
        root = root.root
    logging.info(f"{sub}: Running Multitaper")
    save_dir = os.path.join(root, 'derivatives', 'spec', 'multitaper', sub)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    epochs = zip_epochs(ep)
    for epoch, t, name in epochs:
        times = [None, None]
        times[0] = t[0] - 0.5
        times[1] = t[1] + 0.5

        trials = trial_ieeg(good, epoch, times, preload=True)
        outliers_to_nan(trials, outliers=10)
        freq = np.linspace(0.5, 200, num=80)
        kwargs = dict(average=False, n_jobs=njobs, freqs=freq, return_itc=False,
                            n_cycles=freq/2, time_bandwidth=4,
                            # n_fft=int(trials.info['sfreq'] * 2.75),
                            decim=20, )
                            # adaptive=True)
        spectra = trials.compute_tfr(method="multitaper",  **kwargs)
        del trials
        crop_pad(spectra, "0.5s")
        if name == "start":
            base = spectra.average(lambda x: np.nanmean(x, axis=0), copy=True)
            base = base.crop(-0.5, 0) # try a baseline before timepoint 0? check notes

        spectra = spectra.average(lambda x: np.nanmean(x, axis=0), copy=True)
        rescale(spectra._data, base._data, mode='ratio', axis=-1)

        fnames = [os.path.relpath(f, root) for f in good.filenames]
        spectra.info['subject_info']['files'] = tuple(fnames)
        spectra.info['bads'] = good.info['bads']
        filename = os.path.join(save_dir, f'{name}-tfr.h5')
        mne.time_frequency.write_tfrs(filename, spectra, overwrite=True)
    
    if plot:
        epochs = zip_epochs(ep)
        epoch, t, names = zip(*epochs) #unzips into epoch, t, and name
        check = plot_chans(root, sub, conds=names, spec_type='multitaper')

def run_multitaper_spec(
    root,
    sub,
    good,
    ep,
    plot,
    njobs=-1,
    baseline_epoch="StartCue",
    baseline_t=(-1, 1),
    baseline_window=(-0.5, 0),
    f_low=10,
    f_high=200,
    window=0.25,
    step=0.05,
    time_bandwidth=5,
):
    """
    Creates baseline-normalized multitaper spectrogram TFR files
    and optionally plots them.

    Parameters
    ----------
    root : str or layout
        Project root.

    sub : str
        Subject ID.

    good : mne.Raw
        Preprocessed iEEG data.

    ep
        Epoch definitions passed to zip_epochs().

    plot : bool
        If True, plot saved spectrograms.

    njobs : int
        Number of parallel jobs.

    baseline_epoch : str
        Event used to define the baseline.

    baseline_t : tuple
        Epoch extracted around the baseline event.

    baseline_window : tuple
        Portion of baseline_t used to calculate baseline PSD.

    f_low, f_high : float
        Frequency range in Hz.

    window : float
        Multitaper window duration in seconds.

    step : float
        Desired time step in seconds.

    time_bandwidth : float
        Multitaper time-bandwidth product.
    """

    import os
    import logging
    import numpy as np
    import mne

    from ieeg.navigate import trial_ieeg, outliers_to_nan
    from ieeg.timefreq.utils import crop_pad

    # --------------------------------------------------
    # Setup
    # --------------------------------------------------

    if type(root) is not str:
        root = root.root

    logging.info(f"{sub}: Running Multitaper")

    save_dir = os.path.join(
        root,
        "derivatives",
        "spec",
        "multitaper",
        sub
    )

    os.makedirs(save_dir, exist_ok=True)

    # Frequency grid
    freqs = np.arange(
        f_low,
        f_high + 1,
        2
    )

    # Constant-duration window at every frequency
    n_cycles = freqs * window

    # Convert desired step size to decimation factor
    decim = round(
        good.info["sfreq"] * step
    )

    logging.info(
        f"{sub}: sfreq={good.info['sfreq']} Hz, "
        f"window={window * 1000:.0f} ms, "
        f"decim={decim}, "
        f"actual step="
        f"{decim / good.info['sfreq'] * 1000:.2f} ms"
    )

    # ==================================================
    # BASELINE
    # ==================================================

    base_trials = trial_ieeg(
        good,
        baseline_epoch,
        baseline_t,
        preload=True
    )

    outliers_to_nan(
        base_trials,
        outliers=10
    )

    base_spec = base_trials.compute_tfr(
        method="multitaper",
        freqs=freqs,
        n_cycles=n_cycles,
        time_bandwidth=time_bandwidth,
        average=False,
        return_itc=False,
        decim=decim,
        n_jobs=njobs,
    )

    # Keep only desired baseline period
    base_spec.crop(
        tmin=baseline_window[0],
        tmax=baseline_window[1]
    )

    # base_spec.data:
    # trials × channels × frequencies × time
    #
    # Average across trials AND baseline time:
    # channels × frequencies
    baseline_psd = np.nanmean(
        base_spec.data,
        axis=(0, 3)
    )

    # trials × channels × frequencies × time
    # broadcasting shape
    baseline_psd = baseline_psd[
        np.newaxis, :, :, np.newaxis
    ]

    del base_trials
    del base_spec

    # ==================================================
    # EPOCHS
    # ==================================================

    epochs = zip_epochs(ep)

    for epoch, t, name in epochs:

        logging.info(
            f"{sub}: Multitaper - {name}"
        )

        # Padding for edge effects
        times = (
            t[0] - 0.5,
            t[1] + 0.5
        )

        trials = trial_ieeg(
            good,
            epoch,
            times,
            preload=True
        )

        outliers_to_nan(
            trials,
            outliers=10
        )

        spectra = trials.compute_tfr(
            method="multitaper",
            freqs=freqs,
            n_cycles=n_cycles,
            time_bandwidth=time_bandwidth,
            average=False,
            return_itc=False,
            decim=decim,
            n_jobs=njobs,
        )

        del trials

        # Remove padding
        crop_pad(
            spectra,
            "0.5s"
        )

        # ----------------------------------------------
        # Baseline normalization
        # ----------------------------------------------

        # Divide each trial by average baseline PSD
        ratio = (
            spectra.data
            / baseline_psd
        )

        # Average normalized power across trials
        mean_ratio = np.nanmean(
            ratio,
            axis=0
        )

        # Power ratio -> dB
        db = (
            10
            * np.log10(mean_ratio)
        )

        # ----------------------------------------------
        # Create averaged TFR
        # ----------------------------------------------

        spectra_avg = spectra.average(
            lambda x: np.nanmean(
                x,
                axis=0
            ),
            copy=True
        )

        spectra_avg._data = db

        # ----------------------------------------------
        # Metadata
        # ----------------------------------------------

        fnames = [
            os.path.relpath(f, root)
            for f in good.filenames
        ]

        spectra_avg.info["description"] = (
            "files: " + ",".join(fnames)
        )

        spectra_avg.info["bads"] = (
            good.info["bads"]
        )

        # ----------------------------------------------
        # Save
        # ----------------------------------------------

        filename = os.path.join(
            save_dir,
            f"{name}-tfr.h5"
        )

        mne.time_frequency.write_tfrs(
            filename,
            spectra_avg,
            overwrite=True
        )

        del spectra
        del spectra_avg
        del ratio
        del mean_ratio
        del db


def run_gamma_perm(root, sub, good, ep, base_epoch: str = 'start', base_time: tuple = (-0.5, 0), plot: bool = False, njobs: int = -1):
    from ieeg.calc import stats, scaling
    import mne
    import numpy as np
    logging.info(f"{sub}: Running Gamma")
    if type(root) is not str:
        root = root.root
    epochs = zip_epochs(ep)
    out = extract_gamma(good, epochs, sub)

    # base = out[0].copy().crop(-0.5, 0)
    base = out[base_epoch].copy().crop(base_time[0], base_time[1])
    # run time cluster stats
    save_dir = os.path.join(root, 'derivatives', 'stats', sub)
    gamma_dir = os.path.join(root, 'derivatives', 'gamma', sub)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    if not os.path.exists(gamma_dir):
        os.makedirs(gamma_dir)

    nperm = 20000 # permutation parameters
    mask = dict() # mask is a bool array marking time points where significant cluster was found
    data = []
    sig2 = base.get_data(copy=True)
    sig2 = sig2.astype(np.float16)
    epochs = zip_epochs(ep)
    count = 0
    logging.debug("{}: Starting Permutation testing".format(sub))
    for ep, t, name in epochs:
        if name == base_epoch:
            continue
        epoch = out[name]
        times = [None, None]
        times[0] = t[0] - 0.5
        times[1] = t[1] + 0.5
        logging.debug(f"{sub}: cond: {name}, times: {times}, nperm: {nperm}, n_jobs: {njobs}, arrays converted to dtype16, plot: {plot}")
        sig1 = epoch.get_data(tmin=times[0], tmax=times[1], copy=True)
        sig1 = sig1.astype(np.float16)
        logging.debug(f"{sub}: Starting time perm")
        # time-perm: test whether signal is greater than baseline, one-tailed t-test
        mask[name], p_act = stats.time_perm_cluster(
            sig1, sig2, p_thresh=0.05, axis=0, n_perm=nperm, n_jobs=njobs, ignore_adjacency=1
        )
        logging.debug(f"{sub}: Creating Epoch Mask")
        # epoch_mask holds significance mask over time
        #       - stores which time points have significant differences between conditions
        #       - plotting mask - visualize sig time windows in gamma band
        #       - mask saved as .fif
        epoch_mask = mne.EvokedArray(mask[name], epoch.average().info, tmin=t[0])

        if plot:
            logging.debug(f"{sub}: plotting gamma mask")
            plot_gamma_mask(mask[name], epoch_mask, gamma_dir, f'{name}.jpg')

        power = scaling.rescale(epoch, base, 'mean', copy=True).crop(*t)
        z_score = scaling.rescale(epoch, base, 'zscore', copy=True).crop(*t) 
        percent = scaling.rescale(epoch, base, 'percent', copy=True).crop(*t)

        # calculate the p-value
        p_vals = mne.EvokedArray(p_act, epoch_mask.info, tmin=t[0])

        data.append((name, epoch_mask.copy(), power.copy(), z_score.copy(), percent.copy(), p_vals.copy()))
        count += 1
    logging.debug(f"{sub}: Saving stats")
    for tag, epoch_mask, power, z_score, percent, p_vals in data:
        power.save(save_dir + f"/{tag}_v_{base_epoch}_power_wMusc-epo.fif", overwrite=True,fmt='double')
        z_score.save(save_dir + f"/{tag}_v_{base_epoch}_zscore_wMusc-epo.fif", overwrite=True,fmt='double')
        epoch_mask.save(save_dir + f"/{tag}_v_{base_epoch}_mask_wMusc-ave.fif", overwrite=True)
        p_vals.save(save_dir + f"/{tag}_v_{base_epoch}_pval_wMusc-ave.fif", overwrite=True)
        percent.save(save_dir + f"/{tag}_v_{base_epoch}_percent_wMusc-epo.fif", overwrite=True, fmt='double')
    
    base.save(save_dir + f"/{base_epoch}-epo.fif", overwrite=True)

    del data


def rescale_array(epoch_data, base_data, mode='zscore'):
    import numpy as np
    # Compute baseline across trials and time (axis=(0,2)), keep channels
    if mode == 'mean':
        baseline_mean = np.nanmean(base_data, axis=(0,2), keepdims=True)  # shape: (1, channels, 1)
        return epoch_data / baseline_mean
    elif mode == 'zscore':
        bmean = np.nanmean(base_data, axis=(0,2), keepdims=True)
        bstd = np.nanstd(base_data, axis=(0,2), keepdims=True)
        return (epoch_data - bmean) / bstd
    elif mode == 'percent':
        bmean = np.nanmean(base_data, axis=(0,2), keepdims=True)
        return (epoch_data - bmean) / bmean * 100
    else:
        raise ValueError(f"Unknown mode {mode}")


def run_gamma_perm_parallel(root, sub, base_epoch: str = 'start', base_time: tuple = (-0.5, 0), plot: bool = False, njobs: int = -1, nperm: int = 1000):
    from ieeg.calc import stats, scaling
    import mne
    import numpy as np
    import h5py
    from joblib import Parallel, delayed

    if type(root) is not str:
        root = root.root

    logging.info(f"{sub}: Running Gamma (HDF5 precomputed)")
    save_dir = os.path.join(root, 'derivatives', 'stats', sub)
    os.makedirs(save_dir, exist_ok=True)
    h5_save_file = os.path.join(save_dir, f"{sub}_gamma_perm.h5")

    gamma_dir = os.path.join(root, 'derivatives', 'gamma', sub)
    h5_gamma_file = os.path.join(gamma_dir, f"{sub}_gamma.h5")

    # --- Load gamma HDF5
    with h5py.File(h5_gamma_file, "r") as f:
        cond_names = list(f.keys())
        # baseline array
        base_data = f[base_epoch]["data"][:]
        times_full = f[base_epoch]["times"][:]
        sfreq = f[base_epoch].attrs["sfreq"]

        ch_names = np.array(f[base_epoch]["ch_names"][:], dtype="S")

    logging.info(f"Cond names: {cond_names}")

    def process_epoch(name):
        if name == base_epoch:
            return None # skip baseline

        with h5py.File(h5_gamma_file, "r") as f:
            sig1 = f[name]["data"][:]
            times = f[name]["times"][:]
            events = f[name]["events"][:]
            event_ids = f[name]["event_ids"][:]
            event_labels = np.array(f[name]["event_labels"][:], dtype="S")
        
        # crop baseline to -0.5 to 0 s
        t0_idx = np.searchsorted(times_full, base_time[0])
        t1_idx = np.searchsorted(times_full, base_time[1])
        base = base_data[:, :, t0_idx:t1_idx]

        logging.info(f"Base shape: {base.shape}\n{name} shape: {sig1.shape}")

        logging.info(f"{sub}: starting time perm")

        # Permutation test
        mask, p_act = stats.time_perm_cluster(
            sig1, base, p_thresh=0.05, axis=0, n_perm=nperm, n_jobs=1, ignore_adjacency=1
        )

        # Rescale measures
        power = rescale_array(sig1, base, mode='mean')   # assumes helper for arrays 
        zscore = rescale_array(sig1, base, mode='zscore') # SHOULD BE USING THIS TO CHECK FOR SIGNIFICANT CHANNELS?
        percent = rescale_array(sig1, base, mode='percent')

        return {
            "cond": name,
            "times": times,
            "mask": mask.astype(np.int8),
            "power": power,
            "zscore": zscore,
            "percent": percent,
            "pvals": p_act.astype(np.float32),
            "events": events,
            "event_ids": event_ids,
            "event_labels": event_labels
        }
    
    # --- Run in parallel
    results = Parallel(n_jobs=njobs)(
        delayed(process_epoch)(name)
        for name in cond_names
    )
    results = [r for r in results if r is not None]

     # --- Save everything in one HDF5 file
    with h5py.File(h5_save_file, "w") as f:

        for res in results:
            grp = f.create_group(res["cond"])
            grp.create_dataset("times", data=res["times"])
            grp.create_dataset("mask", data=res["mask"], compression="gzip")
            grp.create_dataset("power", data=res["power"], compression="gzip")
            grp.create_dataset("zscore", data=res["zscore"], compression="gzip")
            grp.create_dataset("percent", data=res["percent"], compression="gzip")
            grp.create_dataset("pvals", data=res["pvals"], compression="gzip")
            grp.create_dataset("events", data=res["events"])
            grp.create_dataset("event_ids", data=res["event_ids"])
            grp.create_dataset("event_labels", data=res["event_labels"])
            grp.create_dataset("ch_names", data=ch_names)
        
    
    logging.info(f"{sub}: Gamma permutation results saved to {h5_save_file}")


def run_gamma_perm_parallel_stimoffset(root, sub, base_epoch: str = 'start', base_time: tuple = (-0.5, 0),
                                       njobs: int = -1, nperm: int = 1000):
    """
    Runs the permutation/stats pipeline only for StimulusOffset conditions,
    appending results to the existing subject stats .h5 file without
    touching previously computed conditions.
    """
    from ieeg.calc import stats, scaling
    import numpy as np
    import h5py
    from joblib import Parallel, delayed

    if type(root) is not str:
        root = root.root

    logging.info(f"{sub}: Running Gamma stats for StimulusOffset conditions only")
    save_dir = os.path.join(root, 'derivatives', 'stats', sub)
    os.makedirs(save_dir, exist_ok=True)
    h5_save_file = os.path.join(save_dir, f"{sub}_gamma_perm.h5")

    gamma_dir = os.path.join(root, 'derivatives', 'gamma', sub)
    h5_gamma_file = os.path.join(gamma_dir, f"{sub}_gamma.h5")

    if not os.path.exists(h5_gamma_file):
        raise FileNotFoundError(f"No gamma file found for {sub} at {h5_gamma_file}")

    # --- Load gamma HDF5, restrict to StimulusOffset conditions
    with h5py.File(h5_gamma_file, "r") as f:
        all_cond_names = list(f.keys())
        cond_names = [n for n in all_cond_names if n.startswith("stimoff_")]

        if not cond_names:
            logging.warning(
                f"{sub}: No 'stimoff_' conditions found in {h5_gamma_file}. "
                f"Available: {all_cond_names}"
            )
            return

        # baseline array (must already exist as a condition in the gamma file)
        base_data = f[base_epoch]["data"][:]
        times_full = f[base_epoch]["times"][:]
        ch_names = np.array(f[base_epoch]["ch_names"][:], dtype="S")

    logging.info(f"{sub}: StimulusOffset cond names to process: {cond_names}")

    # --- Skip conditions already present in the stats file
    if os.path.exists(h5_save_file):
        with h5py.File(h5_save_file, "r") as f:
            existing = set(f.keys())
        skip = [c for c in cond_names if c in existing]
        if skip:
            logging.info(f"{sub}: Already have stats for {skip}, skipping those.")
        cond_names = [c for c in cond_names if c not in existing]

    if not cond_names:
        logging.info(f"{sub}: Nothing new to process — all StimulusOffset stats already saved.")
        return

    def process_epoch(name):
        with h5py.File(h5_gamma_file, "r") as f:
            sig1 = f[name]["data"][:]
            times = f[name]["times"][:]
            events = f[name]["events"][:]
            event_ids = f[name]["event_ids"][:]
            event_labels = np.array(f[name]["event_labels"][:], dtype="S")

        t0_idx = np.searchsorted(times_full, base_time[0])
        t1_idx = np.searchsorted(times_full, base_time[1])
        base = base_data[:, :, t0_idx:t1_idx]

        logging.info(f"Base shape: {base.shape}\n{name} shape: {sig1.shape}")
        logging.info(f"{sub}: starting time perm for {name}")

        mask, p_act = stats.time_perm_cluster(
            sig1, base, p_thresh=0.05, axis=0, n_perm=nperm, n_jobs=1, ignore_adjacency=1
        )

        power = rescale_array(sig1, base, mode='mean')
        zscore = rescale_array(sig1, base, mode='zscore')
        percent = rescale_array(sig1, base, mode='percent')

        return {
            "cond": name,
            "times": times,
            "mask": mask.astype(np.int8),
            "power": power,
            "zscore": zscore,
            "percent": percent,
            "pvals": p_act.astype(np.float32),
            "events": events,
            "event_ids": event_ids,
            "event_labels": event_labels
        }

    results = Parallel(n_jobs=njobs)(
        delayed(process_epoch)(name) for name in cond_names
    )
    results = [r for r in results if r is not None]

    # --- Append to existing stats file (mode='a'); create if it doesn't exist
    with h5py.File(h5_save_file, "a") as f:
        for res in results:
            if res["cond"] in f:
                logging.warning(f"{sub}: {res['cond']} already in stats file, skipping save.")
                continue
            grp = f.create_group(res["cond"])
            grp.create_dataset("times", data=res["times"])
            grp.create_dataset("mask", data=res["mask"], compression="gzip")
            grp.create_dataset("power", data=res["power"], compression="gzip")
            grp.create_dataset("zscore", data=res["zscore"], compression="gzip")
            grp.create_dataset("percent", data=res["percent"], compression="gzip")
            grp.create_dataset("pvals", data=res["pvals"], compression="gzip")
            grp.create_dataset("events", data=res["events"])
            grp.create_dataset("event_ids", data=res["event_ids"])
            grp.create_dataset("event_labels", data=res["event_labels"])
            grp.create_dataset("ch_names", data=ch_names)

    logging.info(f"{sub}: StimulusOffset gamma permutation results appended to {h5_save_file}")


def run_gamma_perm_single(root, sub, cond, base_epoch: str = 'start', base_time: tuple = (-0.5, 0), plot: bool = False, njobs: int = -1, nperm: int = 1000):
    from ieeg.calc import stats, scaling
    import mne
    import numpy as np
    import h5py
    from joblib import Parallel, delayed

    if type(root) is not str:
        root = root.root
    logging.info(f"{sub}: Running Gamma perm for {cond}")
    # logging.info(f"{sub}: Running Gamma (HDF5 precomputed)")
    save_dir = os.path.join(root, 'derivatives', 'stats', sub)
    os.makedirs(save_dir, exist_ok=True)
    h5_save_file = os.path.join(save_dir, f"{sub}_gamma_perm.h5")

    gamma_dir = os.path.join(root, 'derivatives', 'gamma', sub)
    h5_gamma_file = os.path.join(gamma_dir, f"{sub}_gamma.h5")

    # --- Load gamma HDF5
    with h5py.File(h5_gamma_file, "r") as f:
        cond_names = list(f.keys())
        # baseline array
        base_data = f[base_epoch]["data"][:]
        times_full = f[base_epoch]["times"][:]
        sfreq = f[base_epoch].attrs["sfreq"]

        ch_names = np.array(f[base_epoch]["ch_names"][:], dtype="S")

        if cond not in f:
            raise ValueError(f"{cond} not found in {h5_gamma_file}")
        if base_epoch not in f:
            raise ValueError(f"{base_epoch} not found in {h5_gamma_file}")
        
        sig1 = f[cond]["data"][:]
        times = f[cond]["times"][:]

        events = f[cond]["events"][:]
        event_ids = f[cond]["event_ids"][:]
        event_labels = np.array(f[cond]["event_labels"][:], dtype="S")

    logging.info(f"Cond names: {cond_names}")

    
    # crop baseline to -0.5 to 0 s
    t0_idx = np.searchsorted(times_full, base_time[0])
    t1_idx = np.searchsorted(times_full, base_time[1])
    base = base_data[:, :, t0_idx:t1_idx]

    logging.info(f"Base shape: {base.shape}\n{cond} shape: {sig1.shape}")

    logging.info(f"{sub}: starting time perm")

    # Permutation test
    mask, p_act = stats.time_perm_cluster(
        sig1, base, p_thresh=0.05, axis=0, n_perm=nperm, n_jobs=1, ignore_adjacency=1
    )

    # Rescale measures
    power = rescale_array(sig1, base, mode='mean')   # assumes helper for arrays 
    zscore = rescale_array(sig1, base, mode='zscore') # SHOULD BE USING THIS TO CHECK FOR SIGNIFICANT CHANNELS?
    percent = rescale_array(sig1, base, mode='percent')

    # --- Run in parallel
    # results = Parallel(n_jobs=njobs)(
    #     delayed(process_epoch)(name)
    #     for name in cond_names
    # )
    # results = [r for r in results if r is not None]

     # --- Save everything in one HDF5 file
    with h5py.File(h5_save_file, "a") as f:
        grp = f.create_group(cond)
        grp.create_dataset("times", data=times)
        grp.create_dataset("mask", data=mask, compression="gzip")
        grp.create_dataset("power", data=power, compression="gzip")
        grp.create_dataset("zscore", data=zscore, compression="gzip")
        grp.create_dataset("percent", data=percent, compression="gzip")
        grp.create_dataset("pvals", data=p_act.astype(np.float32), compression="gzip")
        grp.create_dataset("events", data=events)
        grp.create_dataset("event_ids", data=event_ids)
        grp.create_dataset("event_labels", data=event_labels)
        grp.create_dataset("ch_names", data=ch_names)
        
    
    logging.info(f"{sub}: Gamma permutation results saved to {h5_save_file}")



def extract_gamma(root, good, ep, sub, njobs: int = -1, save_dir=None, mode='a'):
    from ieeg.navigate import trial_ieeg, outliers_to_nan
    from ieeg.timefreq import gamma, utils
    import h5py
    import numpy as np

    if type(root) is not str:
        root = root.root
    # out = []
    out = {}
    epochs = zip_epochs(ep)
    # High Gamma filter and epoching
    for epoch, t, name in epochs:
        logging.debug(f"{sub}: Extracting Gamma for {name}")
        times = [None, None]
        times[0] = t[0] - 0.5
        times[1] = t[1] + 0.5

        trials = trial_ieeg(good, epoch, times, preload=True)
        outliers_to_nan(trials, outliers=10)

        gamma.extract(trials, copy=False, n_jobs=njobs)
        utils.crop_pad(trials, "0.5s")
        trials.resample(100)
        trials.filenames = good.filenames
        #out.append(trials)
        out[name] = trials
    logging.info(f"{sub}: Gamma extraction done")

    save_dir = os.path.join(root, 'derivatives', 'gamma', sub)
    os.makedirs(save_dir, exist_ok=True)
    h5_file = os.path.join(save_dir, f"{sub}_gamma.h5")

    with h5py.File(h5_file, mode) as f:
        for name, trials in out.items():
            try:
                grp = f.require_group(name)
                grp.create_dataset("data", data=trials.get_data().astype(np.float32),
                                    compression="gzip", chunks=True)
                grp.create_dataset("times", data=trials.times)
                grp.create_dataset("ch_names", data=np.array(trials.info["ch_names"], dtype="S"))
                grp.create_dataset("events", data=trials.events[:,2])
                grp.create_dataset("event_ids", data=np.array(list(trials.event_id.values())))
                grp.create_dataset("event_labels", data=np.array([str(k) for k in trials.event_id.keys()], dtype="S"))
                grp.attrs["sfreq"] = trials.info["sfreq"]
                grp.attrs["n_channels"] = trials.info["nchan"]
            except ValueError as e:
                logging.error(f"ERROR data already stored, not saving {name} for {sub}: {e}")
    logging.info(f"{sub}: Gamma saved to {h5_file}")


def extract_gamma_stimoffset(layout, good, sub, njobs: int = -1):
    """
    Appends only StimulusOffset epochs to an existing subject gamma .h5 file.
    The h5 must already exist (run extract_gamma first).
    """
    from ieeg.io import get_data
    import os

    root = layout if type(layout) is str else layout.root

    h5_file = os.path.join(root, 'derivatives', 'gamma', sub, f"{sub}_gamma.h5")
    if not os.path.exists(h5_file):
        raise FileNotFoundError(
            f"No existing gamma file found for {sub} at {h5_file}. "
            f"Run extract_gamma first."
        )

    ep = (
        'StimulusOffset/image/ListenSpeak',
        'StimulusOffset/image/JustListen',
        'StimulusOffset/text/ListenSpeak',
        'StimulusOffset/text/JustListen',
        'StimulusOffset/sound/ListenSpeak',
        'StimulusOffset/sound/JustListen',
    )

    logging.info(f"{sub}: Appending StimulusOffset gamma to {h5_file}")
    extract_gamma(root, good, ep, sub, njobs=njobs, mode='a')
    logging.info(f"{sub}: Done Appending StimulusOffset gamma to {h5_file}")




def extract_gamma_continuous(layout, raw, sub, njobs: int = -1):
    from ieeg.navigate import trial_ieeg, outliers_to_nan
    from ieeg.timefreq import gamma, utils
    import h5py
    import numpy as np
    from ieeg.calc.scaling import rescale
    import mne
    from einops import rearrange
    from ieeg.io import save_derivative

    gamma.extract(raw, copy=False, n_jobs=-1)
    raw._data = raw._data.astype(np.float64)

    raw.resample(sfreq=100, n_jobs=-1)

    events, event_id = mne.events_from_annotations(raw)
    baseline_events = [
        e for e in event_id.keys()
        if e.startswith('StartCue/')
    ]
    # baseline epoch, fixed time window (-0.5s to 0s), adding extra 0.5s padding
    baseline_epoch = trial_ieeg(
        raw,
        event=baseline_events,
        times=[-0.5, 0],
        preload=True,
    )

    n_trials, n_channels, n_time = baseline_epoch._data.shape
    logger.info("Baseline epoch shape: %s", baseline_epoch._data.shape)
    baseline_data = rearrange(baseline_epoch._data, "n_trials n_channels n_time -> n_channels (n_trials n_time)")
    logger.info("Baseline data shape: %s", baseline_data.shape)

    rescale(raw._data, baseline_data, mode='zscore', copy=False)

    raw._data = raw._data.astype(np.float32)

    save_derivative(
        raw,
        layout,
        "continuousHG",
        True,
        format='BrainVision',
    )
    return


def add_start_cue(layout, good, sub):
    # import preproc_helpers as ph
    ep = ('StartCue', 'Cue')
    epochs, t, names = zip(*(zip_epochs(ep)))

    print(f"Processing {sub}...")
    extract_gamma(layout, good, ep, sub)
    print(f"Extracted gamma for {sub}... Now gamma perm")
    run_gamma_perm_single(layout.root, sub, 'startcue')
    print(f"Done with {sub}.")    


def plot_gamma_mask(mask, epoch_mask, gamma_dir, fname):
    from matplotlib import pyplot as plt
    import numpy as np
    fig, ax = plt.subplots()
    ax.imshow(mask, cmap='Reds')
    channel_names = epoch_mask.ch_names[::5]
    ax.set_yticks(range(0, len(channel_names)*5, 5))
    ax.set_yticklabels(channel_names)
    time_stamps = epoch_mask.times[::20]
    ax.set_xticks(range(0, len(time_stamps)*20, 20))
    ax.set_xticklabels(time_stamps)
    try:
        zero_time_index = np.where(epoch_mask.times == 0)[0][0]
        ax.axvline(x=zero_time_index, color='black', linestyle='--', linewidth=1)
    except Exception as e:
        print('No zero time found')
    fig.savefig(os.path.join(gamma_dir, fname), dpi=300)
    plt.close(fig)



if __name__ == "__main__":
    # testing funcs
    from itertools import product
    from ieeg.io import get_data
    import config as config
    # layout = get_data("PictureNaming", root=config.LAB_root)
    sub='D0077'
    ep = ('StartCue', 'Cue')
    epochs, t, names = zip(*(zip_epochs(ep)))
    # good = load_data_wrapper(layout, sub, deriv='clean', car=True, mark_chans=False)
    root = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
    run_gamma_perm_single(root, sub, 'startcue')

    