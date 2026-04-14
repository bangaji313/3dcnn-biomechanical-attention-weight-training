import numpy as np

from src.preprocessing.skeleton_preprocess import preprocess_skeleton


def test_preprocess_shape():
    x = np.random.rand(10, 33, 3).astype(np.float32)
    y = preprocess_skeleton(x)
    assert y.shape == (64, 33, 3)
    assert y.dtype == np.float32


def test_preprocess_nan_safe():
    x = np.random.rand(10, 33, 3).astype(np.float32)
    x[:, :, :] = np.nan
    y = preprocess_skeleton(x)
    assert y.shape == (64, 33, 3)
    # if everything is NaN, output should remain NaN (not crash)
    assert np.isnan(y).all()
