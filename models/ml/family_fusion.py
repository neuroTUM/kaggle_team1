import numpy as np

from .shrinkage_lda import MOVE, REST, ShrinkageLDA


class FamilyFusion:
    """One ShrinkageLDA per feature family, scores added with a weight per family

    weights: family name -> weight. Features are a dict: family name -> (trials, numbers)
    """

    def __init__(self, weights):
        self.weights = dict(weights)

    def fit(self, features, y):
        self.models_ = {name: ShrinkageLDA().fit(X, y) for name, X in features.items()}
        return self

    def decision_function(self, features):
        return sum(
            self.weights[name] * model.decision_function(features[name])
            for name, model in self.models_.items()
        )

    def predict(self, features):
        return np.where(self.decision_function(features) > 0, MOVE, REST)
