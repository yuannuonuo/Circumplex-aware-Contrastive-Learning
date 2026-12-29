"""Label space of the 19 refined Schwartz values and its circular geometry.

The labels in data/ are written with an en dash (U+2013), not with a hyphen.
"""
import numpy as np

# Order on the value circle. The index is the class id, so distances on the circle follow from the ids.
CIRCULAR_ORDER = [
    "Self-direction–thought", "Self-direction–action", "Stimulation", "Hedonism",
    "Achievement", "Power–dominance", "Power–resources", "Face",
    "Security–personal", "Security–societal", "Tradition", "Conformity–rules", "Conformity–interpersonal", "Humility",
    "Benevolence–dependability", "Benevolence–caring", "Universalism–concern", "Universalism–nature", "Universalism–tolerance",
]
# 19 classes
NUM_CLASSES = len(CIRCULAR_ORDER)
# Label text -> class id
LABEL2ID = {v: i for i, v in enumerate(CIRCULAR_ORDER)}

# The four higher-order dimensions.
HIGHER_ORDER = {
    "Openness-to-change": CIRCULAR_ORDER[0:4],
    "Self-enhancement": CIRCULAR_ORDER[4:8],
    "Conservation": CIRCULAR_ORDER[8:14],
    "Self-transcendence": CIRCULAR_ORDER[14:19],
}
# Class id -> higher-order dimension
ID2GROUP = {LABEL2ID[v]: g for g, vs in HIGHER_ORDER.items() for v in vs}


def circular_distance_matrix(num_classes=NUM_CLASSES):
    """Arc distance d(i, j) between every pair of values, from 0 to 9."""
    # The shorter way around the circle
    i = np.arange(num_classes)
    d = np.abs(i[:, None] - i[None, :])
    return np.minimum(d, num_classes - d)


def circular_soft_labels(num_classes=NUM_CLASSES, sigma=2.0, alpha=0.85):
    """Circular soft labels. Row y is the target distribution of an instance with value y.

    The true value keeps the mass alpha. The rest is spread over the other values by a Gaussian of the arc distance.
    """
    d = circular_distance_matrix(num_classes).astype(np.float64)
    # Gaussian of the arc distance, without the true value
    w = np.exp(-d ** 2 / (2 * sigma ** 2))
    np.fill_diagonal(w, 0)
    # The other values share the mass 1 - alpha
    w *= (1 - alpha) / w.sum(axis=1, keepdims=True)
    np.fill_diagonal(w, alpha)
    return w.astype(np.float32)


def effective_number_weights(counts, beta=0.999):
    """Class weights from the effective number of samples (Cui et al., 2019), normalized to mean 1."""
    # w_c = (1 - beta) / (1 - beta^n_c)
    w = (1 - beta) / (1 - np.power(beta, np.asarray(counts, dtype=np.float64)))
    return w / w.mean()
