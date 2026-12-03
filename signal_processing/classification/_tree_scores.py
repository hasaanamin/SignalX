"""Single-row evaluation of the pinned numeric multiclass tree format."""

import numpy as np
from scipy.special import softmax


class NumericHistogramScores:
    """Pack numeric trees once to avoid one Python call per tree at inference."""

    @classmethod
    def from_estimator(cls, estimator):
        # This is an optimization for the pinned scikit-learn checkpoint.
        # A different estimator, categorical splits or an unfamiliar format
        # continue through the estimator's own public inference method.
        predictors = getattr(estimator, "_predictors", None)
        if not predictors or len(predictors[0]) != len(estimator.classes_) or len(estimator.classes_) < 3:
            return None
        records = [predictor.nodes for group in predictors for predictor in group]
        required = {"value", "feature_idx", "num_threshold", "left", "right", "depth", "is_leaf", "is_categorical"}
        if (not all(record.dtype.names and required <= set(record.dtype.names) for record in records)
                or any(record["is_categorical"].any() for record in records)):
            return None
        return cls(records, estimator._baseline_prediction, len(estimator.classes_))

    def __init__(self, records, baseline, class_count):
        nodes = np.concatenate(records)
        lengths = [len(record) for record in records]
        self.roots = np.cumsum([0, *lengths[:-1]], dtype=np.intp)
        offsets = np.repeat(self.roots, lengths)
        leaf = nodes["is_leaf"].astype(bool)
        indices = np.arange(len(nodes))
        self.left = np.where(leaf, indices, offsets + nodes["left"])
        self.right = np.where(leaf, indices, offsets + nodes["right"])
        self.feature = np.where(leaf, 0, nodes["feature_idx"])
        self.cutoffs = nodes["num_threshold"].copy()
        self.values = nodes["value"].copy()
        self.depth = int(nodes["depth"].max())
        self.baseline = np.asarray(baseline, dtype=float).reshape(1, class_count).copy()
        self.class_count = class_count

    def predict(self, feature_row):
        active = self.roots
        for _ in range(self.depth):
            active = np.where(feature_row[self.feature[active]] <= self.cutoffs[active],
                              self.left[active], self.right[active])
        # Prefixing the baseline retains the trained iteration/addition order.
        leaves = self.values[active].reshape(-1, self.class_count)
        logits = np.add.accumulate(np.concatenate((self.baseline, leaves)), axis=0)[-1]
        return softmax(logits)
