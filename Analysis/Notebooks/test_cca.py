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

cca = CCA(n_components=10)
svm = SVC(C=0.1, kernel='linear')

print("Starting Iterations...")
for i in range(nIter):
    print(f"Running iteration: {i+1}")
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

        print(f"Flattened Shapes:\n\tX1 train: {x_train_flat.shape}\n\tX2 train: {x_train_2_flat.shape}\n\tX2 test: {x_test_flat.shape}")

        print("Fitting CCA...")
        x_train_cca, x_2_train_cca = cca.fit_transform(x_train_flat, x_train_2_flat)
        print("CCA fit, Transforming test data...")
        x_test_cca = cca.transform(x_test_flat)[1]
        print("CCA transformation complete")
        print(f"Transformed Shapes:\n\tX1 train CCA: {x_train_cca.shape}\n\tX2 train CCA: {x_2_train_cca.shape}\n\tX2 test CCA: {x_test_cca.shape}")


        print("Fitting SVM...")
        svm.fit(x_train_cca, y_train)
        print("SVM fit complete, making predictions...")
        y_pred = svm.predict(x_test_cca)
        y_true.extend(y_test)
    
    y_pred_all.append(y_pred)
    y_true_all.append(y_true)
    params.append(svm.get_params())
    score = balanced_accuracy_score(y_true, y_pred)
    print(f'Iteration {i+1}, Balanced Accuracy Score: {score:.4f}')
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
