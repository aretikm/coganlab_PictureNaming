import os
HOME = os.path.expanduser("~")
import numpy as np

from ieeg.io import raw_from_layout
import sys
# directory =f'{HOME}/Documents/github/coganlab_PictureNaming/Preprocessing/utils/'
directory =f'{HOME}/scripts/coganlab_PictureNaming/Preprocessing/utils/'
sys.path.append(directory)
directory =f'{HOME}/scripts/coganlab_PictureNaming/Preprocessing/'
sys.path.append(directory)
from ieeg.io import get_data, raw_from_layout, save_derivative
import mne
from ieeg.mt_filter import line_filter
from ieeg.navigate import crop_empty_data, outliers_to_nan, trial_ieeg, channel_outlier_marker
import preproc_helpers as ph
import config as config

def get_multitaper_specs(
    good,
    epochs,
    baseline_epoch="StartCue",
    baseline_t=(-1, 1),
    baseline_window=(-0.5, 0),
    f_low=10,
    f_high=200,
    njobs=-1,
    window=0.25
):
    import numpy as np
    from ieeg.navigate import trial_ieeg, outliers_to_nan
    from ieeg.timefreq.utils import crop_pad

    # --------------------------------------------------
    # Parameters matching paper
    # --------------------------------------------------

    freqs = np.arange(f_low, f_high + 1, 2)

    # 500-ms window at every frequency
    n_cycles = freqs * window

    # ~50-ms step
    decim = round(good.info["sfreq"] * 0.05)

    print(
        f"sfreq = {good.info['sfreq']} Hz | "
        f"decim = {decim} | "
        f"actual step = {decim / good.info['sfreq'] * 1000:.2f} ms"
    )

    # --------------------------------------------------
    # BASELINE
    # --------------------------------------------------

    base_trials = trial_ieeg(
        good,
        baseline_epoch,
        baseline_t,
        preload=True
    )

    outliers_to_nan(base_trials, outliers=10)

    base_spec = base_trials.compute_tfr(
        method="multitaper",
        freqs=freqs,
        n_cycles=n_cycles,
        time_bandwidth=5,
        average=False,
        return_itc=False,
        decim=decim,
        n_jobs=njobs,
    )

    # Select only -0.5 to 0 s
    base_spec.crop(
        tmin=baseline_window[0],
        tmax=baseline_window[1]
    )

    # Average across BOTH trials and baseline time
    #
    # base_spec.data:
    # trials × channels × frequencies × time
    #
    # baseline_psd:
    # channels × frequencies
    baseline_psd = np.nanmean(
        base_spec.data,
        axis=(0, 3)
    )

    # Add dimensions so it broadcasts across
    # trials and time
    baseline_psd = baseline_psd[
        np.newaxis, :, :, np.newaxis
    ]

    # --------------------------------------------------
    # EPOCHS
    # --------------------------------------------------

    specs = {}

    for label, (epoch, t) in epochs.items():

        # 500-ms padding for edge effects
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

        outliers_to_nan(trials, outliers=10)

        spec = trials.compute_tfr(
            method="multitaper",
            freqs=freqs,
            n_cycles=n_cycles,
            time_bandwidth=5,
            average=False,
            return_itc=False,
            decim=decim,
            n_jobs=njobs,
        )

        # Remove padding
        crop_pad(spec, "0.5s")

        # --------------------------------------------------
        # Baseline normalize EACH trial
        # --------------------------------------------------

        ratio = spec.data / baseline_psd

        # --------------------------------------------------
        # Average normalized power across trials
        # --------------------------------------------------

        mean_ratio = np.nanmean(
            ratio,
            axis=0
        )

        # --------------------------------------------------
        # Power ratio -> dB
        # --------------------------------------------------

        db = 10 * np.log10(mean_ratio)

        # Convert the trial-wise TFR object into an
        # averaged TFR object, then replace its data
        spec_avg = spec.average(
            lambda x: np.nanmean(x, axis=0),
            copy=True
        )

        spec_avg._data = db

        specs[label] = spec_avg

    return specs



sub = sys.argv[1]

# ---------------------------------------
# Load layout
# ---------------------------------------

print(f"Running subject: {sub}")
layout = get_data(
    "PictureNaming",
    root=config.LAB_root
)

print(layout)

# ---------------------------------------
# Load clean data
# ---------------------------------------

raw = raw_from_layout(
    layout.derivatives["derivatives/clean"],
    subject=sub,
    extension=".edf",
    preload=False
)

if "Trigger" in raw.ch_names:
    raw.drop_channels(["Trigger"])


# ---------------------------------------
# Crop empty data / identify bad channels
# ---------------------------------------

good = crop_empty_data(raw)

raw.info["bads"] = channel_outlier_marker(
    good,
    3,
    2
)

print(
    "Dropping bad channels: {}".format(
        raw.info["bads"]
    )
)

good.drop_channels(
    raw.info["bads"]
)



# ---------------------------------------
# Load + CAR
# ---------------------------------------

good.load_data(
    verbose="INFO"
)

ch_type = raw.get_channel_types(
    only_data_chs=True
)[0]

good.set_eeg_reference(
    ref_channels="average",
    ch_type=ch_type
)


# ---------------------------------------
# Epochs
# ---------------------------------------
epochs = {
    "Stim_sound": ("Stimulus/sound/ListenSpeak", (-1, 1)),
    "Stim_image": ("Stimulus/image/ListenSpeak", (-1, 1)),
    "Response": ("Response/sound/ListenSpeak", (-1, 1)),
    "GoCue": ("GoCue/sound/ListenSpeak", (-1, 1))
}


# ---------------------------------------
# Multitaper
# ---------------------------------------

# Number of CPUs allocated by SLURM
njobs = int(
    os.environ.get(
        "SLURM_CPUS_PER_TASK",
        1
    )
)

specs_mt = get_multitaper_specs(
    good,
    epochs,
    njobs=njobs
)

# ---------------------------------------
# Save
# ---------------------------------------

save_dir = os.path.join(
    layout.root,
    "derivatives",
    "spec",
    "multitaper",
    sub
)

os.makedirs(
    save_dir,
    exist_ok=True
)

for label, spec in specs_mt.items():

    filename = os.path.join(
        save_dir,
        f"{label}-tfr.h5"
    )

    print(f"Saving {filename}")

    spec.save(
        filename,
        overwrite=True
    )


print(f"Finished {sub}")