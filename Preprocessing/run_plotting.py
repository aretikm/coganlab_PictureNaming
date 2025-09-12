import os
import argparse
from itertools import product
import utils.preproc_helpers as ph
import utils.config as config
from ieeg.io import get_data, update
from ieeg.io import raw_from_layout
from ieeg.navigate import channel_outlier_marker


layout = get_data("PictureNaming", root=config.LAB_root)
print(f"Layout: {layout}")

SUBJECTS=['D0077','D0079', 'D0081', 'D0084', 'D0085', 'D0086', 'D0088', 'D0090', 'D0093', 'D0094', 'D0096', 'D0101', 'D0102', 'D0105', 'D0106', 'D0107', 'D0108', 'D0119', 'D0121', 'D0122', 'D0123', 'D0125']

ep = ("StartCue", 'Stimulus/image','Stimulus/sound', 'Response')
epochs = ph.zip_epochs(ep)
epoch, t, names = zip(*epochs) #unzips into epoch, t, and name
deriv = 'cleanWMusc'

for sub in SUBJECTS:
    print("Loading raw data")
    raw = raw_from_layout(layout.derivatives[("derivatives/" + deriv)],
                          subject=sub, desc=deriv,
                          extension='.edf', preload=False)

    if "Trigger" in raw.ch_names:
        raw.drop_channels(["Trigger"])
    
    print("marking chans as bad")
    raw.info['bads'] = channel_outlier_marker(raw, 3, 2)
    update(raw, layout, "auto-detected from channel_outlier_marker")

    print("Done updating")

    for cond in names:
        print(f"PLOTTING {cond}")
        filename = os.path.join(layout.root, 'derivatives', 'spec', spec_type, sub, f'{cond}-tfr.h5')
        # loading spec
        spec = mne.time_frequency.read_tfrs(filename)
        fnames = [os.path.relpath(f, layout.root) for f in raw.filenames]
        spec.info['description'] = "files: " + ",".join(fnames)

        spec.info.update(bads=[b for b in raw.info['bads'] if b in spec.ch_names])

        figs = chan_grid(spec, size=(20,10),
                             vlim=(-2, 2), cmap=parula_map,
                             show=False, yscale="log")

        fig_path = os.path.join(layout.root, 'derivatives', 'spec', spec_type, sub, 'figs')
        if not os.path.exists(fig_path):
            os.makedirs(fig_path)
        for i, f in enumerate(figs):
            f.savefig(os.path.join(fig_path, f'{sub}_{cond}_{i + 1}.jpg'), bbox_inches='tight')
            plt.close(f)

        print(f"Done with {sub}: {cond}")
    print(f"All done with {sub}")