from abc import ABC, abstractmethod

from sklearn.base import BaseEstimator, TransformerMixin


class FeatureExtractionClass(ABC, TransformerMixin, BaseEstimator):
    """Base of the feature classes: epochs (trials, bands, channels, samples) -> (trials, numbers)

    sampling_rate: in Hz
    tmin: time of the first sample of the epochs, in seconds relative to the cue
    window: (start, stop) of the part the features come from, in seconds relative to the cue
    bands: positions of the bands to keep; None keeps all
    channels: indices of the channels to keep; None keeps all
    """

    def __init__(self, sampling_rate, tmin, window, bands=None, channels=None):
        self.sampling_rate = sampling_rate
        self.tmin = tmin
        self.window = window
        self.bands = bands
        self.channels = channels

    def fit(self, X, y=None):
        return self

    @abstractmethod
    def transform(self, X):
        raise NotImplementedError()

    def select(self, X):
        """The bands and channels of X that this class uses"""
        if self.bands is not None:
            X = X[:, list(self.bands)]
        if self.channels is not None:
            X = X[..., list(self.channels), :]
        return X

    def take_window(self, X, window):
        """Samples of X from window = (start, stop), in seconds relative to the cue"""
        start, stop = window
        first = round((start - self.tmin) * self.sampling_rate)
        last = round((stop - self.tmin) * self.sampling_rate)
        return X[..., first:last]
