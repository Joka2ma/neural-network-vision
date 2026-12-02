import numpy as np
from data import (
    generate_blank,
    generate_horizontal_line,
    generate_vertical_line,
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
    assert set(np.unique(img)).issubset({0, 1})
    assert np.sum(img) == 8
    row_sums = np.sum(img, axis=1)
    assert np.count_nonzero(row_sums == 8) == 1
    assert np.count_nonzero(row_sums == 0) == 7


def test_generate_horizontal_line_randomness():
    rows_selected = {
        np.argmax(np.sum(generate_horizontal_line(), axis=1))
        for _ in range(30)
    }
    assert len(rows_selected) > 1


def test_generate_vertical_line_shape_and_values():
    img = generate_vertical_line()
    assert isinstance(img, np.ndarray)
    assert img.shape == (8, 8)
    assert set(np.unique(img)).issubset({0, 1})
    assert np.sum(img) == 8
    col_sums = np.sum(img, axis=0)
    assert np.count_nonzero(col_sums == 8) == 1
    assert np.count_nonzero(col_sums == 0) == 7


def test_generate_vertical_line_randomness():
    cols_selected = {
        np.argmax(np.sum(generate_vertical_line(), axis=0))
        for _ in range(30)
    }
    assert len(cols_selected) > 1


def test_generate_image_dataset_default_shapes():
    X, y = generate_image_dataset()
    # Default is 100 samples per class * 3 classes = 300
    assert isinstance(X, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert X.shape == (300, 64)
    assert y.shape == (300,)


def test_generate_image_dataset_custom_samples_and_labels():
    X, y = generate_image_dataset(samples_per_class=5)
    assert X.shape == (15, 64)
    assert y.shape == (15,)

    # Check class balance (5 each for labels 0, 1, 2)
    unique, counts = np.unique(y, return_counts=True)
    assert list(unique) == [0, 1, 2]
    assert list(counts) == [5, 5, 5]

    # Verify each sample matches its label when reshaped back to 8x8
    for img_flat, label in zip(X, y):
        img = img_flat.reshape(8, 8)
        if label == 0:
            assert np.sum(img) == 0
        elif label == 1:
            assert np.count_nonzero(np.sum(img, axis=1) == 8) == 1
        elif label == 2:
            assert np.count_nonzero(np.sum(img, axis=0) == 8) == 1
