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
#root = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

from sklearn.cross_decomposition import CCA
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
import time
import numpy as np
np.random.seed(42)  # For reproducibility

print("imports Done")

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
#root = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

from sklearn.cross_decomposition import CCA
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
import time
import numpy as np
np.random.seed(42)  # For reproducibility

print("imports Done")
cond1 = decode_opts['cond1']
cond2 = decode_opts['cond2']
elecs = decode_opts['elecs']
print("Loading data...")
data, sig_idx = load_data(root, 'zscore', name='stim')
all_elecs = set()
for key in sig_idx.keys():
        if key == 'stim_visual_JL':
                continue
        all_elecs |= sig_idx[key]

sig_idx['all_elecs'] = all_elecs
X_1, y_1, X_2_og, y_2, cats = preprocess_conds(data, sig_idx, decode_opts)
print("\tX1: {}\n\ty1: {}\n\tX2: {}\n\ty2: {}".format(X_1.shape, y_1.shape, X_2_og.shape, y_2.shape))

print("...Data loaded")

# REPLACE X2 WITH COMPLETELY RANDOM DATA
X_2 = np.random.rand(*X_2_og.shape)  # Random data with the same shape as X_2
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)
model = make_model(decode_opts['config']['algo'])
print(f"Model: {model}")

# saving memory:
X_1 = X_1.astype(np.float32)
X_2 = X_2.astype(np.float32)

X_1r = X_1.reshape(X_1.shape[0], -1)
X_2r = X_2.reshape(X_2.shape[0], -1)
print(f"Checking data shapes: X_1r: {X_1r.shape}, X_2r: {X_2r.shape}, y_1: {y_1.shape}, y_2: {y_2.shape}")
y_pred_all = []
y_true_all = []
params = []
def run_fold(train_idx, test_idx, n_components=10, C=0.1):
        # Prepare data
        # using already reshaped data to limit memory usage
        x_1_train, x_2_train = X_1r[train_idx], X_2r[train_idx]
        x_1_test, x_2_test = X_1r[test_idx], X_2r[test_idx]
        y_1_train = y_1[train_idx]
        y_2_test = y_2[test_idx]

        orig = y_1_train.copy()
        if decode_opts.get('shuffle'):
            np.random.shuffle(y_1_train)
            print(f"Shuffling training labels for CCA fold, Confirm that they are different (should be False): {np.array_equal(orig, y_1_train)}")


        # CCA
        cca = CCA(n_components=n_components)
        cca.fit(x_1_train, x_2_train)
        x_1_train_cca, x_2_train_cca = cca.transform(x_1_train, x_2_train)
        x_1_test_cca, x_2_test_cca = cca.transform(x_1_test, x_2_test)

        # model
        model.fit(x_1_train_cca, y_1_train)
        y_pred = model.predict(x_2_test_cca)

        return y_pred, y_2_test


# Loop over iterations
splits = list(cv.split(X_1, y_1))

results = [run_fold(train_idx, test_idx) for train_idx, test_idx in splits]

# Collect results
y_pred_all_iter = []
y_true_all_iter = []
for y_pred, y_true in results:
    y_pred_all_iter.extend(y_pred)
    y_true_all_iter.extend(y_true)

score = balanced_accuracy_score(y_true_all_iter, y_pred_all_iter)
print(f"Balanced Accuracy: {score:.4f}")

y_pred_all.append(y_pred_all_iter)
y_true_all.append(y_true_all_iter)
accs_all = score


results = {
        'train': cond1,
        'test': cond2,
        'y_pred_all': y_pred_all,
        'y_true_all': y_true_all,
        'accs_all': accs_all,
        'params': params,
        'cats': cats,
        'decode_opts': decode_opts
    }


out_dir = decode_opts['out_dir']
print(f"Saving results to {out_dir}")

o_path = os.path.join(out_dir, 'cm')
os.makedirs(o_path, exist_ok=True)
print(f"SAVING: trained: {cond1}, tested: {cond2}, using: {elecs} results, ACC: {accs_all.mean():.4f}")

fname = f"{cond1}-{cond2}-{elecs}-{decode_opts['postfix']}-cm.pkl"

with open(os.path.join(o_path, fname), "wb") as f:
    pickle.dump(results, f)

