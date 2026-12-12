import numpy as np
from pyriemann.geometry.base import logm
from pyriemann.geometry.tangentspace import upper

from preprocessing.reference import covariance, own_trial_whiteners, shrink, whiten

from .feature_extraction_class import FeatureExtractionClass


class TangentSpaceFeatures(FeatureExtractionClass):
    """Tangent space of the band covariances (Barachant et al. 2012)

    The reference of each trial is its own fixation period: (start, stop) in seconds relative to the cue.
    """

    def __init__(
        self, sampling_rate, tmin, window, fixation, bands=None, channels=None
    ):
        super().__init__(sampling_rate, tmin, window, bands, channels)
        self.fixation = fixation

    def transform(self, X):
        X = self.select(X)
        cue = self.take_window(X, self.window)
        fixation = self.take_window(X, self.fixation)
        features = [
            tangent_vectors(cue[:, band], fixation[:, band])
            for band in range(X.shape[1])
        ]
        return np.hstack(features)


def tangent_vectors(cue, fixation):
    """One vector per trial from (trials, channels, samples) of the cue and fixation period"""
    whiteners = own_trial_whiteners(covariance(fixation), fixation.shape[-1])
    whitened = whiten(covariance(cue), whiteners)
    return upper(logm(shrink(whitened, cue.shape[-1])))
