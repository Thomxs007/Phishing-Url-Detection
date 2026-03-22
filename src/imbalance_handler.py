import numpy as np
from sklearn.utils.class_weight import compute_class_weight


class ImbalanceHandlingError(Exception):
    """Raised when class imbalance handling fails."""
    pass


def compute_weights(y: np.ndarray) -> dict:
    """
    Compute class weights for imbalanced datasets.

    Parameters
    ----------
    y : np.ndarray
        Array of labels (0 = benign, 1 = phishing)

    Returns
    -------
    dict
        Class weights usable in sklearn models
    """

    if y is None or len(y) == 0:
        raise ImbalanceHandlingError("Empty label array provided")

    unique_classes = np.unique(y)

    if not set(unique_classes).issubset({0, 1}):
        raise ImbalanceHandlingError(
            f"Unexpected class labels found: {unique_classes}"
        )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=y
    )

    class_weight_dict = dict(zip(unique_classes, weights))

    return class_weight_dict


# =========================
# Local Verification
# =========================

if __name__ == "__main__":
    # Example label distribution similar to your dataset
    y_test = np.array([0] * 135 + [1] * 101)

    weights = compute_weights(y_test)

    print("✅ Class weights computed successfully")
    print("Weights:", weights)
