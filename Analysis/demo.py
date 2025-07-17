from spatial_filter import TDCA, TDCA_SVM
from sklearn.model_selection import StratifiedKFold

# load data

X = data (n_trial, n_channels, n_times)
y = (n_trial)


fold = StratifiedKFold(n_splits=5, shuffle=True,random_state=45)

accs = []
for fold_index, (train_index, test_index) in enumerate(fold.split(X, y)):

    train_X = X[train_index], y[train_index]
    test_X = X[test_index], y[test_index]
    model = TDCA(
        variance=0.5,
        srate=250,
        n_class=4,
    )
    model.fit(train_X, y)
    predicted = model.predict(test_X)
    acc = model.score(test_X, y)



