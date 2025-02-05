import os
from bids import BIDSLayout 
from ieeg.io import raw_from_layout
from ieeg.navigate import crop_empty_data, channel_outlier_marker
from ieeg.io import update

HOME = os.path.expanduser("~")
LAB_root = os.path.join(HOME, "Box", "CoganLab")
PN_path = os.path.join(LAB_root, "BIDS-1.3_PictureNaming", "BIDS")

print("PN path: {}".format(PN_path))

# layout is a lightweight container for all files in a BIDS directory
#layout = get_data("PictureNaming", root=LAB_root)
layout = BIDSLayout(PN_path, derivatives=True)
print(layout)

sub = 'D0085'

raw = raw_from_layout(layout.derivatives["derivatives/clean"], subject=sub, desc="clean", extension = '.edf')
good = crop_empty_data(raw, )
all_bads = channel_outlier_marker(good, 3, 2)
good.info.update(bads=[b for b in all_bads if b in good.ch_names])
update(good, layout, "channel outlier marked")