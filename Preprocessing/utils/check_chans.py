import mne.time_frequency
from ieeg.viz.ensemble import chan_grid
from ieeg.viz.parula import parula_map
from ieeg.io import get_data, update, get_bad_chans
import os
import matplotlib.pyplot as plt
from bids import BIDSLayout 


print("Finished loading packages")
print("_______Setting paths________")
# paths
HOME = os.path.expanduser("~")
LAB_root = os.path.join(HOME, "Box", "CoganLab")
PN_path = os.path.join(LAB_root, "BIDS-1.3_PictureNaming", "BIDS")
print(PN_path)

# layout is a lightweight container for all files in a BIDS directory
layout = BIDSLayout(PN_path, derivatives=True)
print(layout)

subjects = layout.get(return_type="id", target="subject")

print("_________________paths and layout set_______________")

subjects = ['D0091']
not_done = []

for sub in subjects:
    if '75' in sub or '76' in sub:
        continue
    try:
        spec_type = 'wavelet'
        if spec_type == 'wavelet':
            #conds = ["start", "stim_vis", "stim_text", "stim_aud", "go", "resp"] #WAVELET
            #conds = ["resp", "stim_aud", "stim_vis"]
            conds=['resp', 'stim_sound_LS', 'stim_image_LS']
        elif spec_type == 'multitaper':
            conds = ["start", "stim_vis", "stim_text", "stim_aud", "go", "resp"]
        for cond in conds:
            filename = os.path.join(layout.root, 'derivatives', 'spec', spec_type, sub, f'{cond}-tfr.h5')
            spec = mne.time_frequency.read_tfrs(filename)
            info_file = os.path.join(layout.root, spec.info['subject_info']['files'][0])
            all_bad = get_bad_chans(info_file)
            print(all_bad)
            spec.info.update(bads=[b for b in all_bad if b in spec.ch_names])
            import matplotlib as mpl
            if spec_type == 'wavelet':
                figs = chan_grid(spec, size=(20, 10),
                                    vlim=(-2, 2),
                                    cmap=parula_map, show=False, yscale="log")
            elif spec_type == 'multitaper':
                #figs = spec.plot(vmin=0.7, vmax=1.4, cmap=parula_map, show=False)
                figs = chan_grid(spec, size=(20, 10), vlim=(0.7, 1.4),
                                 cmap=parula_map, show=False)
            fig_path = os.path.join(layout.root, 'derivatives', 'spec', spec_type, sub, 'figs')
            if not os.path.exists(fig_path):
                os.makedirs(fig_path)
            
            for i, f in enumerate(figs):
                f.savefig(os.path.join(fig_path, f'{sub}_{cond}_{i + 1}.jpg'), bbox_inches='tight')
                plt.close(f)
    except:
        not_done.append(sub)

print("_____________________SUBJECTS NOT COMPLETED________________")
print(not_done) 