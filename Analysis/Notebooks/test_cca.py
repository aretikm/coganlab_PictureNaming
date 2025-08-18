import os

from sys import platform
import sys
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'

utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Analysis')
sys.path.append(utils)
sys.path.append(analysis)


from Decoders import *
from decode_helpers import *
root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

from sklearn.cross_decomposition import CCA
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold


decode_opts = {
    'config': {
        'root': root,
        'algo': 'SVM',
        'flatten': True,
        'hypertune': False
    },
    'augment': False,  # {'steps': 1, 'reps': 1},
    'flatten': True,
    'cond1': 'stim_sound_LS',
    'cond2': 'stim_image_LS',
    'elecs': 'SM_all_AIT'
}

data, sig_idx = load_data(root, 'zscore', name='stim')
all_elecs = set()
for key in sig_idx.keys():
        if key == 'stim_visual_JL':
                continue
        all_elecs |= sig_idx[key]

sig_idx['all_elecs'] = all_elecs

X_1, y_1, X_2, y_2, cats = preprocess_conds(data, sig_idx, decode_opts)
print(X_1.shape, y_1.shape, X_2.shape, y_2.shape)

cv = StratifiedKFold(n_splits=10, shuffle=True)
model = make_model(decode_opts['config']['algo'])
print(model)

nIter=1
y_pred_all = []
y_true_all = []
best_params = []
accs_all = np.zeros(nIter)

cca = CCA(n_components=10)
svm = SVC(C=0.1, kernel='linear')

for i in range(nIter):
    y_pred = []
    y_true = []
    for train_idx, test_idx in cv.split(X_1, y_1):
        x_train = X_1[train_idx]
        y_train = y_1[train_idx]

        x_2_train = X_2[train_idx]
        y_2_train = y_2[train_idx]

        x_test = X_2[test_idx]
        y_test = y_2[test_idx]

        # RESHAPE ARRAYS
        x_train_flat = x_train.reshape(x_train.shape[0], -1)
        x_train_2_flat = x_2_train.reshape(x_2_train.shape[0], -1)
        x_test_flat = x_test.reshape(x_test.shape[0], -1)

        print(x_train_flat.shape, x_train_2_flat.shape, x_test_flat.shape)

        x_train_cca, x_2_train_cca = cca.fit_transform(x_train_flat, x_train_2_flat)
        print(x_train_cca.shape, x_2_train_cca.shape)

        # svm.fit(x_train_cca, y_train)

        x_test_cca = cca.transform(x_test_flat)[1]
        print(x_test_cca.shape)

