import group as group
import config as config
import preproc_helpers as ph

from ieeg.io import get_data

layout = get_data("PictureNaming", root=config.LAB_root)
print(layout)

# data_orig = group.load_stats(layout, 'mask', "resp")
# ch_labels_roi,ch_labels_clean = group.chs2atlas(data_orig.labels[0])
