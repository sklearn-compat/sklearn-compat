import numpy as np

from sklearn_compat.utils._array_api import array_device


def test_array_device():
    """Check that `array_device` works on every supported scikit-learn version."""
    X = np.asarray([1, 2, 3])
    assert array_device(X) == array_device(X)
