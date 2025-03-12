import os
import sys
from bids import BIDSLayout  # pybids
import logging
try:
    import utils.preproc_helpers as ph
except ModuleNotFoundError:
    import preproc_helpers as ph
import mne


BAD_PATIENTS = ['D0075', 'D0076', 'D0081', 'D0082', 'D0090', 'D0092', 'D0103', 'D115'] #check excel



def get_suffix(do_type):
    allowed = ["zscore", "power", "pval", "mask"]
    if do_type not in allowed:
        print("Do type must be one of the following: {}".format(allowed))
    
    suffix = do_type

    if do_type == "power" or do_type == "zscore":
        suffix += "-epo.fif"
    else:
        suffix += "-ave.fif"
    
    match do_type:
        case "zscore":
            fif_read = lambda f: mne.read_epochs(f, False, preload=True)
        case "power":
            fif_read = lambda f: mne.read_epochs(f, False, preload=True)
        case "pval":
            fif_read = mne.read_evokeds
        case "mask":
            fif_read = mne.read_evokeds

    return fif_read, suffix


def remove_zeros(sub):
    spl = sub.replace("D", "")
    id = spl.lstrip('0')
    if id == "107":
        id = '107A'
    out = "D" + id
    return out


def replace_value(x):
    if x[0:4] == 'LPUL':
        num = x[4:]
        return ('LPULV' + str(num))
    return x


def get_all_data(layout, subjects, cond):
    ''' Given a condition, returns the data mask and all channels for all subjects
    '''
    import numpy as np
    all_chans = []
    all_data = []

    for i, sub in enumerate(subjects):
        ''' For each subject, extract channel names and data
        '''
        sub_path = os.path.join(layout.root, "derivatives", "stats", sub)
        fif_read, suffix = get_suffix("mask")
        
        file_dir = os.path.join(sub_path, f'{cond}_{suffix}')
        orig_data = fif_read(file_dir)

        data = orig_data[0].data
        chans = orig_data[0].ch_names
        
        labeled_chans = [(sub, ch) for ch in chans]
        all_data.append(data)
        all_chans.extend(labeled_chans)
        if i == 0:
            times = orig_data[0].times
    data = np.concatenate(all_data, axis=0)
    return times, data, all_chans


def get_activation_onsets(data, all_chans, times, window_length):
    '''Finds channels that are significant for at least {window_length}
    seconds long and returns a dataframe of the signficant data sorted by
    onset time.
    '''
    import pandas as pd
    import numpy as np
    # effective cluster defined as 0.2 seconds
    # window_length in seconds
    fs = 1/(times[1] - times[0])  # sampling frequency
    win = int(window_length * fs) # number of samples in window length

    sig_dat = []
    sig_chans = []
    sig_chans_idx = []
    sig_onsets = []

    onsets = {}  # holds starting time of signficance for channel
    for ch_idx, ch in enumerate(all_chans):
        ch_name = ch
        ch_data = data[ch_idx]
        found = False

        for start_idx in range(len(ch_data) - win + 1):
            win_data = ch_data[start_idx:start_idx + win]  # search for significant cluster

            if np.all(win_data == 1):
                onsets[ch_name] = times[start_idx]
                found = True

                sig_dat.append(data[ch_idx])
                sig_chans.append(ch_name)
                sig_chans_idx.append(ch_idx)
                sig_onsets.append(onsets[ch_name])
                break
        if not found:
            onsets[ch_name] = None

    sig_dat = np.array(sig_dat)

    # Sort from shortest to longest onsets
    sorted_idx  = np.argsort(np.array(sig_onsets))
    sig_dat_sorted = [sig_dat[i] for i in sorted_idx]
    sig_chans_sorted = [sig_chans[i] for i in sorted_idx]
    sig_onsets_sorted = [sig_onsets[i] for i in sorted_idx]
    subs = [x[0] for x in sig_chans_sorted]
    chans = [x[1] for x in sig_chans_sorted]

    format_sub = []
    for sub in subs:
        sub_format = remove_zeros(sub)
        format_sub.append(sub_format)

    sorted_df = pd.DataFrame({"Subject": subs,
                              "Channel": chans,
                              "sorted_idx": sorted_idx,
                              "sig_data_sorted": sig_dat_sorted,
                              "sig_chans_sorted": sig_chans_sorted,
                              "sig_onsets_sorted": sig_onsets_sorted,
                              "Formatted_sub": format_sub})
    return sorted_df


def plot_onsets(layout, cond, sorted_df, times):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import os
    # plot onsets
    plt.figure(figsize=(2^15, 2^15))
    fig, ax = plt.subplots()
    ax.imshow(sorted_df["sig_data_sorted"], cmap='Reds')


    ch_gap = 20
    time_gap = 50
    chan_names = sorted_df["sig_chans_sorted"][::ch_gap]
    ax.set_yticks(range(0,len(chan_names)*ch_gap,ch_gap))
    ax.set_yticklabels(chan_names)
    time_stamps=times[::time_gap]
    ax.set_xticks(range(0,len(time_stamps)*time_gap,time_gap))
    ax.set_xticklabels(time_stamps)

    try:
        zero_time_index = np.where(times == 0)[0][0]
        ax.axvline(x=zero_time_index, color='black', linestyle='--', linewidth=1)
    except Exception as e:
        print('no zero time found')

    ax.set_title(f"{cond}: Significant Onsets")

    save_path = os.path.join(layout.root, "derivatives", "grouped")
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    file_dir = os.path.join(save_path, f'{cond}_activation_onsets.png')
    fig.savefig(file_dir)


def plot_grouped_electrodes(sorted_df, same_color, cond):
    '''Plotting grouped significant electrodes on average brain
    removing 107 rn trying to figure out how to plot
    '''
    import numpy as np
    from ieeg.viz.mri import plot_on_average

    uniq_subs = sorted_df['Subject'].unique().tolist()

    round = 0
    for i, sub in enumerate(uniq_subs):
        if "107" in sub:
            continue
        sub_format = remove_zeros(sub)
        if same_color:
            col = get_color(cond)
        else:
            col = (np.random.random(), np.random.random(), np.random.random())
        result = sorted_df.loc[sorted_df["Subject"] == sub, "Channel"].tolist()
        if '91' in sub:
            result = list(map(replace_value, result))

        if '85' in sub:
            for i in range(len(result)):
                ch = [result[i]]
                plot_on_average([sub_format], picks=ch, fig=fig, color=col, hemi="both", size = 0.25, transparency=0.3)
            continue

        if round == 0:
            fig = plot_on_average([sub_format], picks=result, color=col, hemi="both", size = 0.25, transparency=0.3)
            round += 1
        else:
            plot_on_average([sub_format], picks=result, fig=fig, color=col, hemi="both", size = 0.25, transparency=0.3)


def get_color(cond):
    if "aud" in cond:
        return (0, .5, 0) # green