"""
Single-run, step-through version of the shared-latent-space spatiotemporal
CCA decode.

This is NOT parallelized and does NOT loop over repeats/conditions/ROI
pairs -- it runs ONE train/test split for ONE roi pair + epoch pair, so you
can step through it line by line in a debugger / notebook and inspect every
intermediate array. It mirrors exactly what `run_cca_decode_shared_latent`
in cca_ST_shared_latent_parallel.py does inside a single CV fold.

Everything you'd want to plot (PCA'd data, canonical variates, predictions)
is left sitting in a plain variable -- nothing is hidden inside a function
you'd have to reach into.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from einops import rearrange
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.svm import SVC

from sys import platform
import sys
if platform == 'linux':
    directory = '/hpc/home/akm87/scripts/coganlab_PictureNaming'
    root = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory = 'C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'
    root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

preproc = os.path.join(directory, 'Preprocessing')
utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Decoding')
sys.path.append(preproc)
sys.path.append(utils)
sys.path.append(analysis)
from decode_utils import load_roi_data, sample_fold


# ===========================================================================
# 0. Settings -- edit these and re-run.
# ===========================================================================
tmin, tmax = 0, 1
pca_var = 0.3            # PCA: keep components explaining this fraction of variance
max_cca_components = 10  # cap on shared-latent-space dimensionality
test_size = 0.2          # fraction of trials held out for testing
random_state = 0         # controls the train/test split

roi1, epoch1 = 'SM_common_AIT', 'stim_sound_LS'   # "domain A"
roi2, epoch2 = 'SM_common_AIT', 'stim_image_LS'   # "domain B"


# ===========================================================================
# 1. Load data.
# X1, X2 have shape (trials, channels, time); y1, y2 are the trial labels.
# Trials are assumed paired across domains (same stimuli, different
# ROI/epoch), so we can use one shared train/test split for both.
# ===========================================================================
X1, y1 = load_roi_data(root, roi1, epoch1, tmin=tmin, tmax=tmax, use_suff='v2')
X2, y2 = load_roi_data(root, roi2, epoch2, tmin=tmin, tmax=tmax, use_suff='v2')

print(f'Domain A ({roi1}, {epoch1}): X1 shape = {X1.shape}')
print(f'Domain B ({roi2}, {epoch2}): X2 shape = {X2.shape}')
assert X1.shape[0] == X2.shape[0], 'Domains must have the same number of (paired) trials'


# ===========================================================================
# 2. Train/test split. One split, shared across both domains since trials
# are paired. Swap in `stratified_half_split` / a CV fold here if you want
# to match the parallel pipeline exactly instead of a single held-out split.
# ===========================================================================
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=0)
tr_idx, te_idx = next(cv.split(X1, y1))

X1_tr, X1_te, y1_tr, y1_te = sample_fold(X1, y1, tr_idx, te_idx)
X2_tr, X2_te, y2_tr, y2_te = sample_fold(X2, y2, tr_idx, te_idx)

n_time = X1_tr.shape[-1]


# ===========================================================================
# 3. PCA per domain, fit on train only, applied to (obs*time, chan) rows so
# each channel-timepoint gets its own PCA loading.
# ===========================================================================
X1_tr_flat = rearrange(X1_tr, 'o c t -> (o t) c')
X2_tr_flat = rearrange(X2_tr, 'o c t -> (o t) c')
X1_te_flat = rearrange(X1_te, 'o c t -> (o t) c')
X2_te_flat = rearrange(X2_te, 'o c t -> (o t) c')

pca1 = PCA(n_components=pca_var).fit(X1_tr_flat)
pca2 = PCA(n_components=pca_var).fit(X2_tr_flat)

print(f'PCA domain A: {pca1.n_components_} components kept')
print(f'PCA domain B: {pca2.n_components_} components kept')

X1_tr_pca = pca1.transform(X1_tr_flat)
X2_tr_pca = pca2.transform(X2_tr_flat)
X1_te_pca = pca1.transform(X1_te_flat)
X2_te_pca = pca2.transform(X2_te_flat)

# back to (trials, components * time) -- this is the "spatiotemporal" part:
# channel(now PC)-by-time gets flattened into one feature vector per trial.
X1_tr_pca = rearrange(X1_tr_pca, '(o t) c -> o (c t)', t=n_time)
X2_tr_pca = rearrange(X2_tr_pca, '(o t) c -> o (c t)', t=n_time)
X1_te_pca = rearrange(X1_te_pca, '(o t) c -> o (c t)', t=n_time)
X2_te_pca = rearrange(X2_te_pca, '(o t) c -> o (c t)', t=n_time)


# ===========================================================================
# 4. Fit ONE CCA on the training data of both domains. This single fit
# defines the shared latent space -- everything downstream (both decoding
# directions, any plots) uses projections from THIS SAME `cca` object.
# ===========================================================================
n_comp = min(pca1.n_components_, pca2.n_components_, max_cca_components)
cca = CCA(n_components=n_comp)
cca.fit(X1_tr_pca, X2_tr_pca)

print(f'Shared latent space: {n_comp} canonical components')
# print('Per-component train canonical correlations:',
#       np.round([np.corrcoef(cca.x_scores_[:, i], cca.y_scores_[:, i])[0, 1]
#                 for i in range(n_comp)], 3))


# ===========================================================================
# 5. Project everything -- train and test, both domains -- into that same
# shared latent space. Z1_* comes from domain A's rotation, Z2_* from
# domain B's rotation, but both rotations were learned jointly in step 4.
# ===========================================================================
Z1_tr, Z2_tr = cca.transform(X1_tr_pca, X2_tr_pca)
Z1_te, Z2_te = cca.transform(X1_te_pca, X2_te_pca)


# ===========================================================================
# 6. Decode direction A -> B: train an SVM on domain-A's latent train
# scores, test it on domain-B's latent test scores.
# ===========================================================================
svm_a_to_b = SVC(kernel='linear')
svm_a_to_b.fit(Z1_tr, y1_tr)
pred_a_to_b = svm_a_to_b.predict(Z2_te)
acc_a_to_b = accuracy_score(y2_te, pred_a_to_b)
print(f'\nDirection A -> B ({roi1}/{epoch1} -> {roi2}/{epoch2}): acc = {acc_a_to_b:.3f}')


# ===========================================================================
# 7. Decode direction B -> A: train an SVM on domain-B's latent train
# scores, test it on domain-A's latent test scores. SAME cca fit as above.
# ===========================================================================
svm_b_to_a = SVC(kernel='linear')
svm_b_to_a.fit(Z2_tr, y2_tr)
pred_b_to_a = svm_b_to_a.predict(Z1_te)
acc_b_to_a = accuracy_score(y1_te, pred_b_to_a)
print(f'Direction B -> A ({roi2}/{epoch2} -> {roi1}/{epoch1}): acc = {acc_b_to_a:.3f}')


# ===========================================================================
# 8. Plot. Two simple panels:
#   (left)  bar chart of the two decoding directions' accuracy
#   (right) the shared latent space itself: canonical component 1 vs 2,
#           test-set points from both domains overlaid (circle = domain A,
#           triangle = domain B), colored by true label. If the CCA is doing
#           its job, same-label points from BOTH domains should cluster
#           together in this space even though the SVMs were only trained
#           on one domain at a time.
# ===========================================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

axes[0].bar(['A -> B', 'B -> A'], [acc_a_to_b, acc_b_to_a], color=['#4C72B0', '#DD8452'])
axes[0].axhline(1 / len(np.unique(y1)), color='k', linestyle='--', linewidth=1, label='chance')
axes[0].set_ylim(0, 1)
axes[0].set_ylabel('Accuracy')
axes[0].set_title('Decoding accuracy, shared latent space')
axes[0].legend()

if n_comp >= 2:
    labels = np.unique(y1)
    cmap = plt.get_cmap('tab10')
    label_to_color = {lab: cmap(i % 10) for i, lab in enumerate(labels)}

    for lab in labels:
        m_a = y1_te == lab
        m_b = y2_te == lab
        axes[1].scatter(Z1_te[m_a, 0], Z1_te[m_a, 1], marker='o',
                         color=label_to_color[lab], label=f'{lab} (domain A)', alpha=0.8)
        axes[1].scatter(Z2_te[m_b, 0], Z2_te[m_b, 1], marker='^',
                         color=label_to_color[lab], label=f'{lab} (domain B)', alpha=0.8)

    axes[1].set_xlabel('Canonical component 1')
    axes[1].set_ylabel('Canonical component 2')
    axes[1].set_title('Shared latent space (test set)')
    axes[1].legend(fontsize=7, ncol=2)
else:
    axes[1].text(0.5, 0.5, 'Need >= 2 canonical components to scatter-plot',
                 ha='center', va='center')

fig.tight_layout()
fig.savefig('cca_shared_latent_explore.png', dpi=150)
print("\nSaved figure to cca_shared_latent_explore.png")
plt.show()


# ===========================================================================
# Optional: confusion matrices, if you want to see which classes are
# getting confused in each direction.
# ===========================================================================
print('\nConfusion matrix, A -> B:\n', confusion_matrix(y2_te, pred_a_to_b))
print('\nConfusion matrix, B -> A:\n', confusion_matrix(y1_te, pred_b_to_a))