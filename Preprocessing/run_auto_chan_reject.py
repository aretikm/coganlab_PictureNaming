import sys
import os
from sys import platform

if platform == 'linux':
    directory = '/hpc/home/akm87/scripts/coganlab_PictureNaming'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory = 'C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'

utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Analysis')

sys.path.append(utils)
sys.path.append(analysis)

from ieeg.io import raw_from_layout, update
import config
from ieeg.navigate import channel_outlier_marker
from ieeg.io import get_data

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--sub', required=True, help='Subject ID, e.g., D0118')
parser.add_argument('--deriv', required=True, help='Derivative string for the data')
args = parser.parse_args()

print("DONE IMPORTING")

layout = get_data("PictureNaming", root=config.LAB_root)
print(layout)

sub = args.sub
deriv = args.deriv

raw = raw_from_layout(layout.derivatives[("derivatives/" + deriv)],
                      subject=sub,
                      desc=deriv,
                      extension='.edf',
                      preload=False)
raw.info['bads'] = channel_outlier_marker(raw, 3, 2)
update(raw, layout, "auto-detected from channel_outlier_marker")
print(f"Finished processing {sub}")
