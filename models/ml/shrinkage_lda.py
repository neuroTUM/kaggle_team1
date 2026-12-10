import numpy as np
from sklearn.covariance import ledoit_wolf

REST = 0
MOVE = 1


class ShrinkageLDA:
    """Linear discriminant analysis with a shrunk shared covariance (Ledoit and Wolf 2004)

    y holds REST or MOVE per trial. The score of a trial is the log-odds of move
    against rest: positive means move.
    """

    def fit(self, X, y):
        is_move = y == MOVE
        mean_rest = X[~is_move].mean(axis=0)
        mean_move = X[is_move].mean(axis=0)
        own_class_mean = np.where(is_move[:, None], mean_move, mean_rest)
        centred = X - own_class_mean
        scale = np.sqrt((centred**2).mean(axis=0))
        scale[scale == 0] = 1.0
        correlation, _ = ledoit_wolf(centred / scale, assume_centered=True)
        covariance = correlation * np.outer(scale, scale)
        self.weights_ = np.linalg.solve(covariance, mean_move - mean_rest)
        self.offset_ = -self.weights_ @ (mean_rest + mean_move) / 2
        return self

    def decision_function(self, X):
        return X @ self.weights_ + self.offset_

    def predict(self, X):
        return np.where(self.decision_function(X) > 0, MOVE, REST)
