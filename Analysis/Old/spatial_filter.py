import numpy as np
from sklearn.metrics import accuracy_score
import math

class TDCA():

    def __init__(self,
                  n_components=1,
                  n_band=1,
                  n_class=40,
                  srate=250,
                  shifts=0,
                  step=0,
                  variance=0.8
                  ):

        self.n_components = n_components
        self.n_band = n_band
        self.n_class = n_class
        self.srate = srate
        self.shifts = shifts
        self.step = step
        self.variance = variance

    def fit(self, X, y):

        self._classes = np.unique(y)
        self.filters = []
        self.evokeds = []
        self.epochNUM, self.channelNUM, N = X.shape

        X_ = self.augmentation(X)

        X_ = np.transpose(X_, axes=(1, 0, -2, -1))

        augumentX = []

        for fbX in X_:

            augumentClass = []

            for classINX in self._classes:

                this_class_data = fbX[y == classINX]

                augumentEpoch = []

                for epoch in this_class_data:

                    augumentEpoch.append(epoch)

                augumentClass.append(np.stack(augumentEpoch))

            augumentX.append(augumentClass)

        self.computer_tdca_weight(augumentX)

        self.evokeds = self.get_evoked(X,y)

        self.patterns_ = self.get_pattern(X)

        return self

    def get_evoked(self, X, y=None):

        """
        Parameters
        ----------
        X : array, shape (n_epochs, n_channels, n_times)
            The data.

        Returns
        -------
        X : ndarray
            shape is (n_epochs, n_sources, n_times).
        """

        fbed_X = self.augmentation(X)

        if y is None:
            y = np.arange(X.shape[0])
        n_class = len(np.unique(y))

        enhanced = np.zeros((n_class, self.n_band, self.n_components, fbed_X.shape[-1]))

        for conditionINX,condition in enumerate(np.unique(y)):
            classEvoked = fbed_X[y==condition].mean(axis=0)
            for fbINX,(fb,f) in enumerate(zip(classEvoked,self.filters)):
                enhance = fb.T.dot(f)
                # enhance = preprocessing.minmax_scale(enhance)
                enhanced[conditionINX,fbINX] = enhance.T
        # reshape
        # enhanced = np.reshape(enhanced,(n_class,self.n_band,-1))
        enhanced = enhanced - np.mean(enhanced,axis=-1,keepdims=True)
        self.enhanced = enhanced

        return enhanced

    def transform(self,X):

        X_ = []
        for x in X:
            for filter in self.filters:
                x_ = filter.T.dot(x)
                X_.append(x_)

        X_ = np.stack(X_)

        return X_

    def predict(self, X):

        if len(X.shape) < 3:
            X = np.expand_dims(X, axis=0)

        result = []

        X = self.augmentation(X)

        self.rho = np.zeros((X.shape[0], self.n_class))

        for epochINX, epoch in enumerate(X):

            r = np.zeros((self.n_band, self.n_components, self.n_class))

            for (classINX, evoked) in zip(np.arange(self.n_class), self.evokeds):

                for fbINX, (fbEvoked, fbEpoch, filter) in enumerate(zip(evoked, epoch, self.filters)):

                    for componentINX, (comEvoked, comFilter) in enumerate(zip(fbEvoked, filter.T)):

                        rtemp = np.corrcoef((
                            np.dot(fbEpoch.T, comFilter).reshape(-1),
                            comEvoked
                        ))
                        r[fbINX, componentINX ,classINX] = rtemp[0, 1]
            r = np.sum(r,axis=1)
            self.rho[epochINX] = r
            target = np.nanargmax(r)
            result.append(self._classes[target])

        return np.stack(result)


    def computer_tdca_weight(self, augmentX):

        augmentEvoked = []
        for fbs in augmentX:
            augmentEvoked.append([con.mean(axis=0) for con in fbs])
        # augmentEvoked: 5*40*9*478
        augmentEvoked = np.stack(augmentEvoked)

        for (fbEvoked, fbEpochs) in zip(augmentEvoked, augmentX):
            # norm
            # fbEvoked:40*9*478; fbEpochs:40*9*478
            fbEvoked = fbEvoked-np.mean(fbEvoked, axis=-1, keepdims=True)
            fbEvokedFeature = np.mean(fbEvoked, axis=0, keepdims=True)
            betwClass = fbEvoked-fbEvokedFeature
            betwClass = np.concatenate(betwClass, axis=1)
            # norm
            fbEpochs = [
                this_class-np.mean(this_class, axis=-1, keepdims=True) for this_class in fbEpochs
            ]
            allClassEvoked = [
                this_class-np.mean(this_class, axis=0, keepdims=True) for this_class in fbEpochs
            ]

            nchn = np.shape(fbEvoked)[1]
            allClassEvoked = [np.transpose(this_class, axes=(
                1, 2, 0)) for this_class in allClassEvoked]
            allClassEvoked = [np.reshape(
                this_class, (nchn, -1), order='F') for this_class in allClassEvoked]
            allClassEvoked = np.hstack(allClassEvoked)

            Hb = betwClass/math.sqrt(self.n_class)
            Hw = allClassEvoked/math.sqrt(self.epochNUM)
            self.Hb = Hb
            self.Hw = Hw
            Sb = np.dot(Hb, Hb.T)
            # Sw = np.dot(Hw, Hw.T)+0.001*np.eye(Hw.shape[0])
            Sw = np.dot(Hw, Hw.T)

            reg = 1e-6 * np.eye(Sw.shape[0])

            C = np.linalg.inv((Sw+reg)).dot(Sb)
            eig, W = np.linalg.eig(C)

            eig = np.real(eig)  # Keep only real part of eigenvalues
            sort_idx = np.argsort(eig)[::-1]  # Get indices for sorting in descending order
            eig = eig[sort_idx]
            W = np.real(W[:, sort_idx])
            self.eig = eig
            # get the number of component to explain % of variance
            explained_variance_ratio = eig / np.sum(eig)
            cumulative_variance = np.cumsum(explained_variance_ratio)
            self.n_components = np.argmax(cumulative_variance >= self.variance) + 1  # +1 because Python is 0-indexed

            # W = W * np.sign(W[np.argmax(abs(W),axis=0)])
            W = W[:, :self.n_components]

            self.filters.append(W)

        self.eig = eig

        return

    def augmentation(self, X):

        augmentX = []
        for epoch in X:
            fbedEpoch = []
            for fbINX in range(self.n_band):
                fbEpoch = epoch[np.newaxis,:,:]
                # fbedEpoch.append(fbEpoch)
                copies = []
                for shift in np.arange(-self.shifts, self.shifts+1):
                    fbcopy = np.roll(fbEpoch, shift*self.step, axis=-1)
                    copies.append(fbcopy)
                # concatenate on the chn dimension, shape (chn*nshifts, time)
                fbedEpoch.append(np.concatenate(copies, axis=1))
            fbedEpoch = np.concatenate(fbedEpoch, axis=-1)
            augmentX.append(fbedEpoch)

        augmentX = np.stack(augmentX)
        # augX in shape (epoch, fb, channel, time)
        # the head and end of the shifted signal is not valid
        if self.shifts > 0:
            crop = int(self.shifts*self.step)
            augmentX = augmentX[..., crop:-crop]
        return augmentX

    def fit_transform(self, X, y):

        return self.fit(X, y).transform(X)

    def score(self, X, y):

        return accuracy_score(y, self.predict(X))

    def get_pattern(self, X):

        # X is in shape (n_trial, n_channel, n_time)

        n_trials, n_channel, n_time = np.shape(X)
        X_reshaped = X.transpose(0, 2, 1).reshape(-1, n_channel)
        pattern = np.cov(X_reshaped, rowvar=False).dot(self.filters[0])

        return pattern.T


class TDCA_SVM(TDCA):
    """
    Temporal Dependency Component Analysis (TDCA) with Support Vector Machine (SVM) classifier.
    Extends the base TDCA class by replacing the correlation-based prediction with an SVM classifier.
    """

    def __init__(self, n_components=1, n_band=1, n_class=40, srate=250,
                 shifts=0, step=0, variance=0.8, C=0.1, kernel='linear'):
        """
        Initialize TDCA_SVM.

        Parameters
        ----------
        n_components : int, optional
            Number of components to keep, by default 1
        n_band : int, optional
            Number of frequency bands, by default 1
        n_class : int, optional
            Number of classes, by default 40
        srate : int, optional
            Sampling rate, by default 250
        shifts : int, optional
            Number of shifts for data augmentation, by default 0
        step : int, optional
            Step size for shifting, by default 0
        variance : float, optional
            Percentage of variance to keep when choosing components, by default 0.8
        **svm_params : dict
            Additional parameters to pass to the SVM classifier
        """
        super().__init__(n_components=n_components, n_band=n_band, n_class=n_class,
                        srate=srate, shifts=shifts, step=step, variance=variance)
        self.C = C
        self.kernel = kernel

        self.clf = None

    def fit(self, X, y):
        """
        Fit the TDCA model and train the SVM classifier.

        Parameters
        ----------
        X : array, shape (n_epochs, n_channels, n_times)
            Training data
        y : array, shape (n_epochs,)
            Target values

        Returns
        -------
        self : object
            Returns self.
        """
        # First fit the TDCA model (parent class)
        super().fit(X, y)

        # Transform the training data
        X_transformed = self.transform(X)

        # Reshape for SVM (flatten the time dimension)
        n_samples, n_components, n_times = X_transformed.shape
        X_svm = X_transformed.reshape(n_samples, -1)

        # Apply feature scaling
        # from sklearn.preprocessing import StandardScaler
        # self.scaler = StandardScaler()
        # X_svm_scaled = self.scaler.fit_transform(X_svm)

        # Train SVM classifier
        from sklearn.svm import SVC
        self.clf = SVC(C=self.C, kernel=self.kernel)
        self.clf.fit(X_svm, y)

        return self

    def predict(self, X):
        """
        Predict using the TDCA-SVM model.

        Parameters
        ----------
        X : array, shape (n_epochs, n_channels, n_times)
            The input data.

        Returns
        -------
        y_pred : array, shape (n_epochs,)
            The predicted classes.
        """
        if len(X.shape) < 3:
            X = np.expand_dims(X, axis=0)

        # Transform the data using TDCA
        X_transformed = self.transform(X)

        # Reshape for SVM
        n_samples, n_components, n_times = X_transformed.shape
        X_svm = X_transformed.reshape(n_samples, -1)

        # Apply the same scaling as in fit
        # X_svm_scaled = self.scaler.transform(X_svm)

        # Predict using SVM
        return self.clf.predict(X_svm)

    def score(self, X, y):
        """
        Return the mean accuracy on the given test data and labels.

        Parameters
        ----------
        X : array, shape (n_epochs, n_channels, n_times)
            Test samples.
        y : array, shape (n_epochs,)
            True labels for X.

        Returns
        -------
        score : float
            Mean accuracy of self.predict(X) wrt. y.
        """
        if self.clf is None:
            raise RuntimeError("The model has not been fitted yet. Call 'fit' first.")

        X_transformed = self.transform(X)
        n_samples, n_components, n_times = X_transformed.shape
        X_svm = X_transformed.reshape(n_samples, -1)

        return self.clf.score(X_svm, y)