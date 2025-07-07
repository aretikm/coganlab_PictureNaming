import sys
directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming/Preprocessing/utils/'
sys.path.append(directory)
import preproc_helpers as ph
import group as group
import config as config

from ieeg.io import get_data
print('Imported modules')

layout = get_data("PictureNaming", root=config.LAB_root)
print("Got Layout")
sub = 'D0096'

ep = tuple(e for e in ["StartCue"] + list(map("/".join, product(["Stimulus", "GoCue/ListenSpeak", "Response"], ["image", "sound", "text"]))))


print('Loading data')
good = ph.load_data_wrapper(layout, sub, deriv="clean", car=True, mark_chans=False)

epochs = ph.zip_epochs(ep)
out = ph.extract_gamma(good, epochs, sub)
print(out)

print('\n\n\n')
print(type(out))