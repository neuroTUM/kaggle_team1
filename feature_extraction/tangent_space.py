import numpy as np
from pyriemann.geometry.base import logm
from pyriemann.geometry.tangentspace import upper

from preprocessing.reference import (
    covariance,
    own_trial_whiteners,
    recenter,
    shrink,
    whiten,
)

from .feature_extraction_class import FeatureExtractionClass


class TangentSpaceFeatures(FeatureExtractionClass):
    """Tangent space of the band covariances (Barachant et al. 2012)

    The reference of each trial is its own fixation period: (start, stop) in seconds relative to the cue.

    recenter: test-time normalization. The trials of one transform() call are treated as one
    recording: per band, their Riemannian mean is moved to the identity before the tangent
    space. It uses no labels, so test recordings are normalized by their own trials.
    """

    def __init__(
        self,
        sampling_rate,
        tmin,
        window,
        fixation,
        bands=None,
        channels=None,
        recenter=False,
    ):
        super().__init__(sampling_rate, tmin, window, bands, channels)
        self.fixation = fixation
        self.recenter = recenter

    def transform(self, X):
        X = self.select(X)
        cue = self.take_window(X, self.window)
        fixation = self.take_window(X, self.fixation)
        features = [
            tangent_vectors(cue[:, band], fixation[:, band], self.recenter)
            for band in range(X.shape[1])
        ]
        return np.hstack(features)


def tangent_vectors(cue, fixation, recenter_matrices=False):
    """One vector per trial from (trials, channels, samples) of the cue and fixation period"""
    whiteners = own_trial_whiteners(covariance(fixation), fixation.shape[-1])
    whitened = shrink(whiten(covariance(cue), whiteners), cue.shape[-1])
    if recenter_matrices:
        whitened = recenter(whitened)
    return upper(logm(whitened))
