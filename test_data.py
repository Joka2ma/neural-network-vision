import numpy as np
from data import (
    generate_blank,
    generate_horizontal_line,
    generate_image_dataset,
)


def test_generate_blank_returns_8x8_zeros():
    img = generate_blank()
    assert isinstance(img, np.ndarray)
    assert img.shape == (8, 8)
    assert np.all(img == 0)


def test_generate_horizontal_line_shape_and_values():
    img = generate_horizontal_line()
    assert isinstance(img, np.ndarray)
    assert img.shape == (8, 8)
    # Only 0s and 1s should exist
    assert set(np.unique(img)).issubset({0, 1})
    # Exactly one row of 8 ones should be filled
    assert np.sum(img) == 8
    row_sums = np.sum(img, axis=1)
    assert np.count_nonzero(row_sums == 8) == 1
    assert np.count_nonzero(row_sums == 0) == 7


def test_generate_horizontal_line_randomness():
    # Generate multiple images and check that not all lines appear on the exact same row
    rows_selected = {
        np.argmax(np.sum(generate_horizontal_line(), axis=1))
        for _ in range(30)
    }
    assert len(rows_selected) > 1


def test_generate_image_dataset_default_shapes():
    X, y = generate_image_dataset()
    # Default is 100 samples per class * 2 classes = 200
    assert isinstance(X, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert X.shape == (200, 64)
    assert y.shape == (200,)


def test_generate_image_dataset_custom_samples_and_labels():
    X, y = generate_image_dataset(samples_per_class=5)
    assert X.shape == (10, 64)
    assert y.shape == (10,)

    # Check class balance (5 of label 0, 5 of label 1)
    unique, counts = np.unique(y, return_counts=True)
    assert list(unique) == [0, 1]
    assert list(counts) == [5, 5]

    # Verify each sample matches its label when reshaped back to 8x8
    for img_flat, label in zip(X, y):
        img = img_flat.reshape(8, 8)
        if label == 0:
            assert np.sum(img) == 0
        elif label == 1:
            assert np.sum(img) == 8
