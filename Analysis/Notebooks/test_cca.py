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
root = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'

from sklearn.cross_decomposition import CCA
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
import time

print("imports Done")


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
    'elecs': 'SM_all_AIT',
    'out_dir': os.path.join(root, 'derivatives', 'decoding', 'cross_modality', 'CCA_SVM')
}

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

X_1, y_1, X_2, y_2, cats = preprocess_conds(data, sig_idx, decode_opts)
print("\tX1: {}\n\ty1: {}\n\tX2: {}\n\ty2: {}".format(X_1.shape, y_1.shape, X_2.shape, y_2.shape))

print("...Data loaded")

cv = StratifiedKFold(n_splits=10, shuffle=True)
model = make_model(decode_opts['config']['algo'])
print(f"Model: {model}")

nIter=5
y_pred_all = []
y_true_all = []
params = []
accs_all = np.zeros(nIter)
from joblib import Parallel, delayed
N_JOBS = -1  # use all CPUs

def run_fold(train_idx, test_idx, X_1, X_2, y_1, y_2, n_components=10, C=0.1):
    # Prepare data
    x_1_train = X_1[train_idx].reshape(len(train_idx), -1)
    x_2_train = X_2[train_idx].reshape(len(train_idx), -1)
    y_1_train = y_1[train_idx]
    
    x_1_test = X_1[test_idx].reshape(len(test_idx), -1)
    x_2_test = X_2[test_idx].reshape(len(test_idx), -1)
    y_2_test = y_2[test_idx]

    # CCA
    cca = CCA(n_components=n_components)
    cca.fit(x_1_train, x_2_train)
    x_1_train_cca, x_1_train_cca = cca.transform(x_1_train, x_2_train)
    x_1_test_cca, x_2_test_cca = cca.transform(x_1_test, x_2_test)

    # SVM
    svm = SVC(C=C, kernel='linear')
    svm.fit(x_1_train_cca, y_1_train)
    y_pred = svm.predict(x_2_test_cca)

    return y_pred, y_2_test


# Loop over iterations
for i in range(nIter):
    print(f"Running iteration {i+1}")
    splits = list(cv.split(X_1, y_1))
    
    # Parallel execution
    results = Parallel(n_jobs=N_JOBS)(
        delayed(run_fold)(train_idx, test_idx, X_1, X_2, y_1, y_2)
        for train_idx, test_idx in splits
    )

    # Collect results
    y_pred_all_iter = []
    y_true_all_iter = []
    for y_pred, y_true in results:
        y_pred_all_iter.extend(y_pred)
        y_true_all_iter.extend(y_true)

    score = balanced_accuracy_score(y_true_all_iter, y_pred_all_iter)
    print(f"Iteration {i+1}, Balanced Accuracy: {score:.4f}")

    y_pred_all.append(y_pred_all_iter)
    y_true_all.append(y_true_all_iter)
    accs_all[i] = score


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

fname = f"{cond1}-{cond2}-{elecs}-cm.pkl"

with open(os.path.join(o_path, fname), "wb") as f:
    pickle.dump(results, f)
