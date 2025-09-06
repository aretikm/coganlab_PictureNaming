import logging
logger = logging.getLogger(__name__)
from ieeg.decoding.decode import classes_from_labels
import os
import pickle
import numpy as np


def make_model_params(algo):
    from sklearn.pipeline import Pipeline
    match algo:
        case 'PCA_LDA':
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
            from sklearn.decomposition import PCA
            model = Pipeline([
                ('pca', PCA()),
                ('lda', LinearDiscriminantAnalysis())
            ])

            #param_grid = {'pca__n_components': np.arange(0.2, 1, 0.1)} 
            param_grid = {'pca__n_components': [0.8]} 

        case 'SVM':
            from sklearn.svm import SVC
            model = SVC(class_weight='balanced')
            param_grid = [{'kernel': ['linear'],'C': [0.1, 1]}]
        
        case 'PCA_SVM':
            from sklearn.decomposition import PCA
            from sklearn.svm import SVC
            model = Pipeline([
                ('pca', PCA()),
                ('svm', SVC(kernel='linear', C=0.1))
            ])
            param_grid = [
                #{'pca__n_components': np.arange(0.2, 1, 0.1)}
                {'pca__n_components': [0.8]}
            ]

    return model, param_grid


def make_model(algo):
    from sklearn.pipeline import Pipeline
    match algo:
        case 'PCA_LDA':
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
            from sklearn.decomposition import PCA
            model = Pipeline([
                ('pca', PCA(n_components=0.8)),
                ('lda', LinearDiscriminantAnalysis())
            ])

        case 'SVM':
            from sklearn.svm import SVC
            model = SVC(class_weight='balanced', kernel='linear', C=0.1)
        
        case 'PCA_SVM':
            from sklearn.decomposition import PCA
            from sklearn.svm import SVC
            model = Pipeline([
                ('pca', PCA(n_components=0.8)),
                ('svm', SVC(kernel='linear', C=0.1))
            ])

    return model


def run_cross_decoding_base(model, data, sig_idx, decode_opts, n_folds=15, nIter=10, n_jobs=-1):
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from decode_helpers import preprocess_conds
    from sklearn.preprocessing import StandardScaler

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=1)
    cond1 = decode_opts['cond1']
    cond2 = decode_opts['cond2']
    elecs = decode_opts['elecs']
    cond1_x, cond1_y, cond2_x, cond2_y, cats = preprocess_conds(data, sig_idx, decode_opts)
    
    y_pred_all = []
    y_true_all = []
    params = []
    accs_all = np.zeros(nIter)
    print(f"Starting {nIter} Iterations...")
    for i in range(nIter):
        y_pred = []
        y_true = []
        for train_idx, test_idx in cv.split(cond1_x, cond1_y):
            x_train = cond1_x[train_idx]
            y_train = cond1_y[train_idx]

            x_test = cond2_x[test_idx]
            y_test = cond2_y[test_idx]

            # RESHAPE ARRAYS
            x_train_flat = x_train.reshape(x_train.shape[0], -1)
            x_test_flat = x_test.reshape(x_test.shape[0], -1)

            ## TRYING SCALING - FITTING ON EACH
            scaler = StandardScaler().fit(x_train_flat)
            x_train_norm = scaler.transform(x_train_flat)
            scaler = StandardScaler().fit(x_test_flat)
            x_test_norm  = scaler.transform(x_test_flat)
            
            # fit model
            #model.fit(x_train_flat, y_train)
            model.fit(x_train_norm, y_train)
            # y_pred.extend(model.predict(x_test_flat))
            y_pred.extend(model.predict(x_test_norm))
            y_true.extend(y_test)
        
        y_pred_all.append(y_pred)
        y_true_all.append(y_true)
        params.append(model.get_params())
        score = balanced_accuracy_score(y_true, y_pred)
        print(f'Iteration {i+1}, Balanced Accuracy Score: {score:.4f}')
        accs_all[i] = score
    
    ##### SAVING #####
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
    o_path = os.path.join(out_dir, 'cm')
    os.makedirs(o_path, exist_ok=True)

    print(f"SAVING: trained: {cond1}, tested: {cond2}, using: {elecs} results, ACC: {accs_all.mean():.4f}")
    if decode_opts.get('postfix'):
        fname = f"{cond1}-{cond2}-{elecs}-{decode_opts['postfix']}-cm.pkl"
    else:
        fname = f"{cond1}-{cond2}-{elecs}-cm.pkl"
    
    with open(os.path.join(o_path, fname), "wb") as f:
        pickle.dump(results, f)




def apply_cca(X1_train, X2_train, X1_test, X2_test, dim, n_components, rearrange_to_svm=True):
        '''Apply CCA to reduce either channels or trials dimension.

        Args
            X1 : np.ndarray
                First dataset of shape (n_trials, n_channels, n_times). Can be sliding windowed data or full epoch
            X2 : np.ndarray
                Second dataset of shape (n_trials, n_channels, n_times). Must match X1 shape.
            train_idx : list or np.ndarray
                Indices for training samples.
            test_idx : list or np.ndarray
                Indices for testing samples.
            dim : str
                Dimension to reduce: 'channels' or 'trials'.
            n_components : int
                Number of CCA components to keep.
        
        Returns
            X1_train_final : np.ndarray
                Transformed training data from X1.
            X2_train_final : np.ndarray
                Transformed training data from X2.
            X1_test_final : np.ndarray
                Transformed testing data from X1.
            X2_test_final : np.ndarray
                Transformed testing data from X2.
        
        '''
        from einops import rearrange
        from sklearn.cross_decomposition import CCA
        print("\Training shapes\n\tX_1: {}\n\tX_2: {}".format(X1_train.shape, X2_train.shape))
        n_trials, n_chans, n_times = X1_train.shape
        print(f"\n\tn_trials: {n_trials}\n\tn_channels: {n_chans}\n\tn_timepoints: {n_times}")

        train_idx = n_trials
        test_idx = X1_test.shape[0]

        # print(f"\nSplitting data into train and test sets with {len(train_idx)} training and {len(test_idx)} testing samples...")
        # X1_train, X1_test, X2_train, X2_test = X1[train_idx], X1[test_idx], X2[train_idx], X2[test_idx]
        print(f"\n\tX_1_train: {X1_train.shape}\n\tX_1_test: {X1_test.shape}\n\tX_2_train: {X2_train.shape}\n\tX_2_test: {X2_test.shape}")

        if dim == 'channels':
            to_cca = 'o c t -> (o t) c'
            to_svm = '(o t) c -> o (t c)'
            to_sliding_svm = '(o t) c -> o c t'
        elif dim == 'trials':
            to_cca = 'o c t -> o (t c)'

        # APPLY REARRANGE PATTERN
        print(f"\nRearranging with pattern: {to_cca}")
        X1_train_flat = rearrange(X1_train, to_cca)
        X2_train_flat = rearrange(X2_train, to_cca)
        X1_test_flat = rearrange(X1_test, to_cca)
        X2_test_flat = rearrange(X2_test, to_cca)
        print(f"\nReshaped\n\tX1_train_flat shape: {X1_train_flat.shape}\n\tX1_test_flat shape: {X1_test_flat.shape}\n\tX2_train_flat shape: {X2_train_flat.shape}\n\tX2_test_flat shape: {X2_test_flat.shape}")


        # FIT AND TRANSFORM WITH CCA
        print(f"\nFitting CCA on {X1_train_flat.shape} and {X2_train_flat.shape} data to reduce {dim} dimension to {n_components}...")
        cca = CCA(n_components=n_components)
        cca.fit(X1_train_flat, X2_train_flat)

        print(f"CCA fit complete.\nTransforming both training and testing data...")
        X1_train_cca, X2_train_cca = cca.transform(X1_train_flat, X2_train_flat)
        X1_test_cca, X2_test_cca = cca.transform(X1_test_flat, X2_test_flat)
        print(f"\nCCA transformed shapes:\n\tX1_train_cca: {X1_train_cca.shape}\n\tX1_test_cca: {X1_test_cca.shape}\n\tX2_train_cca: {X2_train_cca.shape}\n\tX2_test_cca: {X2_test_cca.shape}")

        # REARRANGE FOR SVM IF NEEDED (needed for channel CCA)
        if dim == 'channels' and rearrange_to_svm:
            print(f"\nRearranging with pattern: {to_svm}")
            X1_train_final = rearrange(X1_train_cca, to_svm, t=n_times, o=train_idx)
            X1_test_final = rearrange(X1_test_cca, to_svm, t=n_times, o=test_idx)
            X2_train_final = rearrange(X2_train_cca, to_svm, t=n_times, o=train_idx)
            X2_test_final = rearrange(X2_test_cca, to_svm, t=n_times, o=test_idx)
            print(f"\nFinal shapes for decoding:\n\tX1_train_final: {X1_train_final.shape}\n\tX1_test_final: {X1_test_final.shape}\n\tX2_train_final: {X2_train_final.shape}\n\tX2_test_final: {X2_test_final.shape}")
        
        elif dim == 'channels' and not rearrange_to_svm:
            print(f"\nRearranging with pattern: {to_sliding_svm}")
            X1_train_final = rearrange(X1_train_cca, to_sliding_svm, t=n_times, o=train_idx)
            X1_test_final = rearrange(X1_test_cca, to_sliding_svm, t=n_times, o=test_idx)
            X2_train_final = rearrange(X2_train_cca, to_sliding_svm, t=n_times, o=train_idx)
            X2_test_final = rearrange(X2_test_cca, to_sliding_svm, t=n_times, o=test_idx)
            print(f"\nFinal shapes for decoding:\n\tX1_train_final: {X1_train_final.shape}\n\tX1_test_final: {X1_test_final.shape}\n\tX2_train_final: {X2_train_final.shape}\n\tX2_test_final: {X2_test_final.shape}")

        else:
            X1_train_final = X1_train_cca
            X1_test_final = X1_test_cca
            X2_train_final = X2_train_cca
            X2_test_final = X2_test_cca
        
        print(f"\nRETURNING FINAL SHAPES:\n\tX1_train_final: {X1_train_final.shape}\n\tX1_test_final: {X1_test_final.shape}\n\tX2_train_final: {X2_train_final.shape}\n\tX2_test_final: {X2_test_final.shape}")
        return X1_train_final, X2_train_final, X1_test_final, X2_test_final, cca


def run_cross_decoding_CCA(model, data, sig_idx, decode_opts, n_folds=10, nIter=1, n_jobs=3):
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from decode_helpers import preprocess_conds
    from joblib import Parallel, delayed
    from decode_helpers import fill_nans

    skip = False if decode_opts['config']['debug'] else False
    msg = 'Skipping decoding' if skip else ''
    print(msg)
    
    np.random.seed(1)

    if skip:
        if 'CCA' not in decode_opts['out_dir']:
            oo, ext = os.path.split(decode_opts['out_dir'])
            out = os.path.split(oo)
            ending = 'CCA_' + out[-1]
            new = os.path.join(out[0], ending, ext)
            decode_opts['out_dir'] = new
        
        out_dir = decode_opts['out_dir']
        o_path = os.path.join(out_dir, 'cm')
        logging.info(f"Saving to: {o_path}")

        return

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=1)
    cond1 = decode_opts['cond1']
    cond2 = decode_opts['cond2']
    elecs = decode_opts['elecs']
    X1, y1, X2, y2, cats = preprocess_conds(data, sig_idx, decode_opts)

    if decode_opts.get('randomize'):
        x2_orig = X2.copy()
        X2 = np.random.randn(*X2.shape)
        logging.info(f"Shuffling training DATA, using random arbitrary values Confirm that they are different (should be False): {np.array_equal(x2_orig, X2)}")
        del x2_orig

    # saving memory:
    X1 = X1.astype(np.float32)
    X2 = X2.astype(np.float32)

    y_pred_all = []
    y_true_all = []
    params = []
    accs_all = np.zeros(nIter)

    def sample_fold(train_idx, test_idx):
        X1_train, X1_test, X2_train, X2_test = X1[train_idx], X1[test_idx], X2[train_idx], X2[test_idx]
        y1_train, y1_test, y2_train, y2_test = y1[train_idx], y1[test_idx], y2[train_idx], y2[test_idx]

        X1_train = fill_nans(X1_train, y1_train, cats, vers='train')
        X2_train = fill_nans(X2_train, y2_train, cats, vers='train')

        X1_test = fill_nans(X1_test, y1_test, cats, vers='test')
        X2_test = fill_nans(X2_test, y2_test, cats, vers='test')
        
        return X1_train, X2_train, X1_test, X2_test, y1_train, y2_test


    def run_fold(train_idx, test_idx, n_components=10):
        # Prepare data
        # using already reshaped data to limit memory usage
        
        dim = decode_opts.get('cca_dim')
        
        X1_train, X2_train, X1_test, X2_test, y1_train, y2_test = sample_fold(train_idx, test_idx)

        # run cca
        x1_train, x2_train, x1_test, x2_test, cca = apply_cca(X1_train, X2_train, X1_test, X2_test, dim, n_components)
        
        if dim == 'trials':
            cca = None

        if decode_opts.get('shuffle'):
            orig = y1_train.copy()
            np.random.shuffle(y1_train)
            logging.info(f"Shuffling training labels for CCA fold, Confirm that they are different (should be False): {np.array_equal(orig, y1_train)}")

        # model
        model.fit(x1_train, y1_train)
        y_pred = model.predict(x2_test)

        del X1_train, X2_train, X1_test, X2_test, x1_train, x2_train, x1_test, x2_test

        return y_pred, y2_test, cca
    
    # Loop over iterations
    for i in range(nIter):
        logging.info(f"Running iteration {i+1}")
        splits = list(cv.split(X1, y1))
        
        # Parallel execution of folds
        # results = Parallel(n_jobs=n_jobs, backend="threading")(
        #     delayed(run_fold)(train_idx, test_idx)
        #     for train_idx, test_idx in splits
        # )
        results = [run_fold(train_idx, test_idx) for train_idx, test_idx in splits]

        # Collect results
        y_pred_all_iter = []
        y_true_all_iter = []
        cca_all = []
        for y_pred, y_true, cca in results:
            y_pred_all_iter.extend(y_pred)
            y_true_all_iter.extend(y_true)
            cca_all.append(cca)

        # for y_pred, y_true in results:
        #     y_pred_all_iter.extend(y_pred)
        #     y_true_all_iter.extend(y_true)

        score = balanced_accuracy_score(y_true_all_iter, y_pred_all_iter)
        logging.info(f"Iteration {i+1}, Balanced Accuracy: {score:.4f}")

        y_pred_all.append(y_pred_all_iter)
        y_true_all.append(y_true_all_iter)
        accs_all[i] = score

    
    ##### SAVING #####
    results = {
        'train': cond1,
        'test': cond2,
        'elecs': elecs,
        'y_pred_all': y_pred_all,
        'y_true_all': y_true_all,
        'accs_all': accs_all,
        'params': params,
        'cca': cca_all,
        'cats': cats,
        'decode_opts': decode_opts
    }

    
    if 'CCA' not in decode_opts['out_dir']:
        oo, ext = os.path.split(decode_opts['out_dir'])
        out = os.path.split(oo)
        ending = 'CCA_' + out[-1]
        new = os.path.join(out[0], ending, ext)
        decode_opts['out_dir'] = new
    
    out_dir = decode_opts['out_dir']
    o_path = os.path.join(out_dir, 'cm')
    os.makedirs(o_path, exist_ok=True)

    logging.info(f"SAVING: trained: {cond1}, tested: {cond2}, using: {elecs} results, ACC: {np.mean(accs_all):.4f}")
    if decode_opts.get('postfix'):
        fname = f"{cond1}-{cond2}-{elecs}-{decode_opts['postfix']}-cm.pkl"
    else:
        fname = f"{cond1}-{cond2}-{elecs}-cm.pkl"
    logging.info(f"Saving results to {os.path.join(o_path, fname)}")
    with open(os.path.join(o_path, fname), "wb") as f:
        pickle.dump(results, f)


def run_cross_decoding_CCA_sliding_win(data, sig_idx, decode_opts, n_folds=10, window_size=10, step_size=1, n_jobs=-1):
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from decode_helpers import preprocess_conds
    from joblib import Parallel, delayed
    from einops import rearrange
    from decode_helpers import fill_nans
    
    np.random.seed(1)
    params=[]

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=1)
    cond1 = decode_opts['cond1']
    cond2 = decode_opts['cond2']
    elecs = decode_opts['elecs']
    X1, y1, X2, y2, cats = preprocess_conds(data, sig_idx, decode_opts)

    if decode_opts.get('randomize'):
        x2_orig = X2.copy()
        X2 = np.random.randn(*X2.shape)
        logging.info(f"Shuffling training DATA, using random arbitrary values Confirm that they are different (should be False): {np.array_equal(x2_orig, X2)}")
        del x2_orig

    # saving memory:
    X1 = X1.astype(np.float32)
    X2 = X2.astype(np.float32)

    def sample_fold(train_idx, test_idx):
        X1_train, X1_test, X2_train, X2_test = X1[train_idx], X1[test_idx], X2[train_idx], X2[test_idx]
        y1_train, y1_test, y2_train, y2_test = y1[train_idx], y1[test_idx], y2[train_idx], y2[test_idx]

        X1_train = fill_nans(X1_train, y1_train, cats, vers='train')
        X2_train = fill_nans(X2_train, y2_train, cats, vers='train')

        X1_test = fill_nans(X1_test, y1_test, cats, vers='test')
        X2_test = fill_nans(X2_test, y2_test, cats, vers='test')
        
        return X1_train, X2_train, X1_test, X2_test, y1_train, y2_test


    def run_fold_trial_dim(train_idx, test_idx, n_components=10):
        n_trials, n_chans, n_times = X1.shape
        windows = range(0, n_times - window_size + 1, step_size)

        X1_train, X2_train, X1_test, X2_test, y1_train, y2_test = sample_fold(train_idx, test_idx)

        # Optionally shuffle
        if decode_opts.get('shuffle'):
            orig = y1_train.copy()
            np.random.shuffle(y1_train)
            logging.info(f"Shuffling labels, same? {np.array_equal(orig, y1_train)}")

        y_pred_all_win = []
        y_true_all_win = []
        accs_all_win   = []

        for start in windows:
            end = start + window_size

            # Slice window
            X1_train_win = X1_train[:, :, start:end]
            X2_train_win = X2_train[:, :, start:end]
            X1_test_win = X1_test[:, :, start:end]
            X2_test_win = X2_test[:, :, start:end]

            # Apply CCA
            x1_train, x2_train, x1_test, x2_test, _ = apply_cca(
                X1_train_win, X2_train_win, X1_test_win, X2_test_win, dim, n_components
            )
            cca = None # For trial dim, not saving CCA

            clf = make_model(decode_opts['config']['algo'])
            # Train + predict
            clf.fit(x1_train, y1_train)
            y_pred = clf.predict(x2_test)

            acc = balanced_accuracy_score(y2_test, y_pred)

            # Store results for this window
            y_pred_all_win.append(y_pred)
            y_true_all_win.append(y2_test)
            accs_all_win.append(acc)

        return y_pred_all_win, y_true_all_win, accs_all_win, cca

    def run_fold_channel_dim(train_idx, test_idx, n_components=10):
        n_trials, n_chans, n_times = X1.shape
        windows = range(0, n_times - window_size + 1, step_size)

        X1_train, X2_train, X1_test, X2_test, y1_train, y2_test = sample_fold(train_idx, test_idx)

        # Optionally shuffle
        if decode_opts.get('shuffle'):
            orig = y1_train.copy()
            np.random.shuffle(y1_train)
            logging.info(f"Shuffling labels, same? {np.array_equal(orig, y1_train)}")

        y_pred_all_win = []
        y_true_all_win = []
        accs_all_win   = []

        # Apply CCA
        x1_train, x2_train, x1_test, x2_test, cca = apply_cca(
            X1_train, X2_train, X1_test, X2_test, dim, n_components, rearrange_to_svm=False
        )

        for start in windows:
            end = start + window_size

            # Slice window
            X1_train_win = x1_train[:, :, start:end]
            X2_test_win = x2_test[:, :, start:end]
            # X2_win = x2_train[:, :, start:end]

            X1_train_win = rearrange(X1_train_win, 'o c t -> o (c t)')
            X2_test_win = rearrange(X2_test_win, 'o c t -> o (c t)')

            clf = make_model(decode_opts['config']['algo'])
            # Train + predict
            clf.fit(X1_train_win, y1_train)
            y_pred = clf.predict(X2_test_win)

            acc = balanced_accuracy_score(y2_test, y_pred)

            # Store results for this window
            y_pred_all_win.append(y_pred)
            y_true_all_win.append(y2_test)
            accs_all_win.append(acc)

        return y_pred_all_win, y_true_all_win, accs_all_win, cca

    splits = list(cv.split(X1, y1))

    logging.info(f"Running Folds")

    dim = decode_opts.get('cca_dim')
    if dim == 'trials':
        logging.info("Running trial dim")
        run_fold = run_fold_trial_dim
    else:
        logging.info("Running channel dim")
        run_fold = run_fold_channel_dim


    if decode_opts['config']['debug']:
        results = [run_fold(train_idx, test_idx) for train_idx, test_idx in splits]
    else:
        results = Parallel(n_jobs=n_jobs, backend='threading')(
            delayed(run_fold)(train_idx, test_idx)
            for train_idx, test_idx in splits
        )
    
    y_pred_all = []
    y_true_all = []
    accs_all = []
    cca_all = []

    for y_pred_win, y_true_win, accs_win, cca in results:
        y_pred_all.append(y_pred_win)
        y_true_all.append(y_true_win)
        accs_all.append(accs_win)
        cca_all.append(cca)

    n_trials, n_chans, n_times = X1.shape

    results = {
        'train': cond1,
        'test': cond2,
        'elecs': elecs,
        'y_pred_all': y_pred_all,   # [folds][windows]
        'y_true_all': y_true_all,
        'accs_all': accs_all,       # mean across folds×windows
        'cca': cca_all,
        'params': params,
        'cats': cats,
        'decode_opts': decode_opts,
        'windows': list(range(0, n_times-window_size+1, step_size))
    }

    if 'CCA' not in decode_opts['out_dir']:
        oo, ext = os.path.split(decode_opts['out_dir'])
        out = os.path.split(oo)
        ending = 'CCA_' + out[-1]
        new = os.path.join(out[0], ending, ext)
        decode_opts['out_dir'] = new
    
    out_dir = decode_opts['out_dir']
    o_path = os.path.join(out_dir, 'cm')
    os.makedirs(o_path, exist_ok=True)

    logging.info(f"\n\nSAVING: trained: {cond1}, tested: {cond2}, using: {elecs} results, ACC: {np.mean(accs_all):.4f}")
    if decode_opts.get('postfix'):
        fname = f"{cond1}-{cond2}-{elecs}-{decode_opts['postfix']}-cm.pkl"
    else:
        fname = f"{cond1}-{cond2}-{elecs}-cm.pkl"
    logging.info(f"Saving results to {os.path.join(o_path, fname)}")
    with open(os.path.join(o_path, fname), "wb") as f:
        pickle.dump(results, f)