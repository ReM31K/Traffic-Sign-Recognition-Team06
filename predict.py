import os
import json
from pathlib import Path
from functools import lru_cache

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "gtsrb_cnn.h5"
LABELS_PATH = BASE_DIR / "class_labels.json"

IMAGE_SIZE = (32, 32)
NUM_CLASSES = 43


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )

    if model.input_shape[1:] != (32, 32, 3):
        raise ValueError("Unexpected model input shape.")

    if model.output_shape[-1] != NUM_CLASSES:
        raise ValueError("Unexpected number of output classes.")

    return model


@lru_cache(maxsize=1)
def load_class_labels():
    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        labels = json.load(file)

    if set(labels) != {str(i) for i in range(NUM_CLASSES)}:
        raise ValueError("Expected labels for all 43 classes.")

    return labels



def preprocess_image(image):

    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL image.")

    image = ImageOps.exif_transpose(image)

    image_array = np.asarray(image)
    image_tensor = tf.convert_to_tensor(image_array)

    if image_tensor.shape.rank == 2:
        image_tensor = tf.expand_dims(image_tensor, axis=-1)

    channels = image_tensor.shape[-1]

    if channels == 1:
        image_tensor = tf.image.grayscale_to_rgb(image_tensor)
    elif channels == 4:
        image_tensor = image_tensor[..., :3]
    elif channels != 3:
        raise ValueError("Unsupported image format.")

    image_tensor = tf.cast(image_tensor, tf.float32)

    image_tensor = tf.image.resize(
        image_tensor,
        IMAGE_SIZE
    )

    return tf.expand_dims(image_tensor, axis=0)



def predict_image(image):
    model = load_model()
    labels = load_class_labels()

    processed_image = preprocess_image(image)

    probabilities = model.predict(
        processed_image,
        verbose=0
    )[0]

    top_indices = np.argsort(probabilities)[::-1][:3]

    top3 = []

    for index in top_indices:
        class_id = int(index)

        top3.append({
            "class_id": class_id,
            "class_name": labels[str(class_id)],
            "confidence": float(probabilities[class_id])
        })

    best_prediction = top3[0]

    return {
        "class_id": best_prediction["class_id"],
        "class_name": best_prediction["class_name"],
        "confidence": best_prediction["confidence"],
        "top3": top3
    }
