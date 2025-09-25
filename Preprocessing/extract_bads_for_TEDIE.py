import pandas as pd
import os
from scipy.io import savemat

in_dir = r'C:\Users\akm87\Box\CoganLab\BIDS-1.3_PictureNaming\BIDS\derivatives\clean\sub-D0088\ieeg'
out_dir = r'C:\Users\akm87\Box\CoganLab\TEDIE\Patient88'

df = pd.read_csv(os.path.join(in_dir, 'sub-D0088_task-PictureNaming_acq-01_run-01_desc-clean_channels.tsv'), sep="\t")
good_chans = df.loc[df['status'] == 'good', 'name'].tolist()
savemat('good_chans.mat', {'good_chans': good_chans})