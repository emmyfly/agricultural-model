"""Plant disease classifier (ONNX model trained on PlantVillage, 224x224 RGB input)."""
import json
import os

import numpy as np
from PIL import Image, UnidentifiedImageError

import config

MODEL_PATH = os.path.join(config.MODEL_DIR, "plant_disease_model.onnx")
CLASSES_PATH = os.path.join(config.MODEL_DIR, "plant_disease_classes.json")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_session = None
_classes = None


class ClassifierUnavailable(RuntimeError):
    """The model files or onnxruntime are missing."""


def is_available():
    return os.path.exists(MODEL_PATH) and os.path.exists(CLASSES_PATH)


def load_model():
    global _session, _classes
    if _session is None:
        if not is_available():
            raise ClassifierUnavailable(
                f"Model files not found in {config.MODEL_DIR}. "
                "Expected plant_disease_model.onnx and plant_disease_classes.json (see README)."
            )
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ClassifierUnavailable("onnxruntime is not installed: pip install onnxruntime") from e
        _session = ort.InferenceSession(MODEL_PATH)
        with open(CLASSES_PATH, encoding="utf-8") as f:
            _classes = json.load(f)
    return _session, _classes


def preprocess_image(image):
    image = image.convert("RGB").resize((224, 224))
    arr = (np.asarray(image, dtype=np.float32) / 255.0 - MEAN) / STD
    return np.expand_dims(arr.transpose(2, 0, 1), 0).astype(np.float32)


def softmax(logits):
    shifted = logits - np.max(logits, axis=-1, keepdims=True)  # avoids overflow in exp
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def pretty_label(label):
    """'Corn_(maize)___Northern_Leaf_Blight' -> 'Corn (maize) - Northern Leaf Blight'"""
    crop, _, disease = label.partition("___")
    crop = crop.replace("_", " ").strip()
    disease = disease.replace("_", " ").strip()
    return f"{crop} - {disease}" if disease else crop


def classify_image(image_source):
    """Classify a file path or file-like object. Returns (raw_label, confidence 0-1)."""
    session, classes = load_model()
    try:
        image = Image.open(image_source)
        image.load()
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError("The uploaded file is not a readable image.") from e
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: preprocess_image(image)})
    probs = softmax(outputs[0])[0]
    idx = int(np.argmax(probs))
    label = classes[str(idx)] if isinstance(classes, dict) else classes[idx]
    return label, float(probs[idx])


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        label, conf = classify_image(sys.argv[1])
        print(f"Disease: {pretty_label(label)}")
        print(f"Confidence: {conf:.2%}")
    else:
        print("Usage: python image_classifier.py <image_path>")
