from preprocessing.reference import covariance, own_trial_whiteners

from .feature_extraction_class import FeatureExtractionClass


class SlowPotentialFeatures(FeatureExtractionClass):
    """Mean voltage per channel in consecutive time windows, relative to a baseline period

    The first band is the slow signal. If fixation is given, the slow signal is whitened
    by the covariance of the second band in that period.
    """

    def __init__(
        self,
        sampling_rate,
        tmin,
        window,
        window_length,
        baseline,
        fixation=None,
        bands=None,
        channels=None,
    ):
        super().__init__(sampling_rate, tmin, window, bands, channels)
        self.window_length = window_length
        self.baseline = baseline
        self.fixation = fixation

    def transform(self, X):
        X = self.select(X)
        slow = X[:, 0]
        slow = slow - self.take_window(slow, self.baseline).mean(axis=-1, keepdims=True)
        if self.fixation is not None:
            fixation = self.take_window(X[:, 1], self.fixation)
            slow = own_trial_whiteners(covariance(fixation), fixation.shape[-1]) @ slow
        cue = self.take_window(slow, self.window)
        return window_means(cue, round(self.window_length * self.sampling_rate))


def window_means(X, window_samples):
    """Mean of each full window of window_samples along the last axis, one row per trial"""
    n_windows = X.shape[-1] // window_samples
    windows = X[..., : n_windows * window_samples].reshape(
        *X.shape[:-1], n_windows, window_samples
    )
    return windows.mean(axis=-1).reshape(len(X), -1)
