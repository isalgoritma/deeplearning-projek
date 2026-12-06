from __future__ import annotations

from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import TypedDict

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow import keras

from app_pages.common import (
    CLASS_NAMES_EN,
    CONFIG,
    EN_TO_ID,
    LAST_CONV,
    MODEL_PATHS,
    GROUPS,
)


IMAGE_SIZE = int(CONFIG["IMG"])
PREPS = {
    "MobileNetV2": keras.applications.mobilenet_v2.preprocess_input,
    "ResNet50": keras.applications.resnet50.preprocess_input,
}


class TopPrediction(TypedDict):
    class_name: str
    label: str
    confidence: float


class Prediction(TypedDict):
    probabilities: np.ndarray
    top1: str
    label: str
    confidence: float
    top3: list[TopPrediction]
    group: str
    ms: float
    cam: np.ndarray
    overlay: np.ndarray


@st.cache_resource(show_spinner=False)
def _load_model_and_grad_model(arch: str) -> tuple[keras.Model, keras.Model]:
    if arch not in MODEL_PATHS:
        raise ValueError(f"Arsitektur model tidak dikenal: {arch}")
    model_path = MODEL_PATHS[arch]
    if not model_path.is_file():
        raise FileNotFoundError(f"Berkas model tidak ditemukan: {model_path}")

    model = keras.models.load_model(model_path, compile=False)
    grad_model = keras.Model(
        model.inputs,
        [model.get_layer(LAST_CONV[arch]).output, model.output],
    )
    warmup = tf.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=tf.float32)
    warm_conv, warm_predictions = grad_model([warmup], training=False)
    warm_conv.numpy()
    warm_predictions.numpy()
    return model, grad_model


def _image_bytes(data: bytes | bytearray | memoryview | Image.Image) -> bytes:
    if isinstance(data, Image.Image):
        buffer = BytesIO()
        data.save(buffer, format="PNG")
        return buffer.getvalue()
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    raise TypeError("Gambar harus berupa bytes atau PIL.Image.Image.")


def predict(
    arch: str, data_bytes_atau_PIL: bytes | bytearray | memoryview | Image.Image
) -> Prediction:
    if arch not in PREPS:
        raise ValueError(f"Arsitektur model tidak dikenal: {arch}")

    image_data = _image_bytes(data_bytes_atau_PIL)
    img = tf.io.decode_image(image_data, channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    raw = tf.cast(tf.round(img), tf.uint8).numpy()
    x = PREPS[arch](raw.astype("float32"))[None]

    model, grad_model = _load_model_and_grad_model(arch)
    started = perf_counter()
    predictions = model(x, training=False)
    probabilities = predictions.numpy()[0]
    inference_ms = (perf_counter() - started) * 1000

    with tf.GradientTape() as tape:
        conv, grad_predictions = grad_model([x], training=False)
        class_idx = int(tf.argmax(grad_predictions[0]))
        score = grad_predictions[:, class_idx]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(
        tf.reduce_sum(conv * weights[:, None, None, :], axis=-1)
    )[0].numpy()
    cam = cam / (cam.max() + 1e-8)

    resized_cam = cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE))
    heat = cv2.applyColorMap(
        np.uint8(255 * resized_cam), cv2.COLORMAP_JET
    )[..., ::-1]
    overlay = np.uint8(0.6 * raw + 0.4 * heat)

    order = np.argsort(probabilities)[::-1]
    top_index = int(order[0])
    top1 = CLASS_NAMES_EN[top_index]
    top3: list[TopPrediction] = [
        {
            "class_name": CLASS_NAMES_EN[int(index)],
            "label": EN_TO_ID[CLASS_NAMES_EN[int(index)]],
            "confidence": float(probabilities[int(index)]),
        }
        for index in order[:3]
    ]

    return {
        "probabilities": probabilities,
        "top1": top1,
        "label": EN_TO_ID[top1],
        "confidence": float(probabilities[top_index]),
        "top3": top3,
        "group": GROUPS[top1],
        "ms": inference_ms,
        "cam": cam,
        "overlay": overlay,
    }
