import numpy as np
from PIL import Image

import image_classifier as ic


def test_pretty_label():
    assert ic.pretty_label("Corn_(maize)___Northern_Leaf_Blight") == "Corn (maize) - Northern Leaf Blight"
    assert ic.pretty_label("Tomato___healthy") == "Tomato - healthy"


def test_softmax_is_stable_for_large_logits():
    p = ic.softmax(np.array([[1000.0, 1001.0, 999.0]]))
    assert np.all(np.isfinite(p)) and np.isclose(p.sum(), 1.0)


def test_preprocess_shape():
    arr = ic.preprocess_image(Image.new("RGB", (640, 480), "green"))
    assert arr.shape == (1, 3, 224, 224) and arr.dtype == np.float32
