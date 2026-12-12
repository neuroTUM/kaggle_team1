"""Covariance matrices of trials and whitening of a trial by its own fixation period"""

import numpy as np
from pyriemann.geometry.base import invsqrtm
from pyriemann.geometry.mean import mean_riemann


def covariance(trials):
    """Covariance per trial of (trials, channels, samples)"""
    centred = trials - trials.mean(axis=-1, keepdims=True)
    return centred @ np.swapaxes(centred, -1, -2) / trials.shape[-1]


def shrink(matrices, n_samples):
    """Oracle approximating shrinkage (Chen et al. 2010) towards a multiple of the identity"""
    size = matrices.shape[-1]
    mean_square = np.mean(matrices**2, axis=(-2, -1))
    mean_variance = np.trace(matrices, axis1=-2, axis2=-1) / size
    numerator = mean_square + mean_variance**2
    denominator = (n_samples + 1) * (mean_square - mean_variance**2 / size)
    safe = np.where(denominator == 0, 1.0, denominator)
    amount = np.where(denominator == 0, 1.0, np.minimum(numerator / safe, 1.0))
    identity_part = (amount * mean_variance)[..., None, None] * np.eye(size)
    return (1 - amount)[..., None, None] * matrices + identity_part


def own_trial_whiteners(fixation_matrices, n_samples):
    """Inverse square root of each trial's shrunk fixation covariance

    n_samples is the length of the fixation period.
    """
    return invsqrtm(shrink(fixation_matrices, n_samples))


def whiten(matrices, whiteners):
    """W C W for every covariance matrix C and its whitening matrix W"""
    return whiteners @ matrices @ whiteners


def recenter(matrices):
    """Move the Riemannian mean of a set of covariance matrices to the identity (Zanini et al. 2018)

    The mean is computed from the matrices themselves, without labels, so it can be applied
    to unlabeled test trials. Pass the trials of one recording (or subject) at a time.
    """
    return whiten(matrices, invsqrtm(mean_riemann(matrices)))
