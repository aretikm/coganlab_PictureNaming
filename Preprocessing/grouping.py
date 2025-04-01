import logging # FIGURE OUT LOGGING
logging.basicConfig(filename="grouping.log", level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

import utils.group as group
import utils.config as config
from ieeg.io import get_data


layout = get_data("PictureNaming", root=config.LAB_root)
print(layout)

data = group.load_stats(layout, 'mask', 'stim_sound')

#data_out, sorted_idx, chans_all_idx = group.sort_onsets(data)
#print(chans_all_idx) 

group.get_unique_subs(data)