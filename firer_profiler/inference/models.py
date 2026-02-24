"""NN model registry and loader.

Supported model keys
--------------------
``resnet50``
    Keras ``ResNet50`` feature extractor with a binary classification head.
    If a ``.keras`` / ``SavedModel`` path is supplied via *model_path*, that
    file is loaded instead.
``mobilenet``
    Keras ``MobileNetV2`` backbone with a binary classification head.
``efficientnet``
    Keras ``EfficientNetB0`` backbone with a binary classification head.
``custom``
    Arbitrary saved model – *model_path* is required.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
SUPPORTED_MODELS: list[str] = ["resnet50", "mobilenet", "efficientnet", "custom"]

# Input size expected by each built-in backbone
_BACKBONE_INPUT_SIZE: dict[str, tuple[int, int]] = {
    "resnet50": (224, 224),
    "mobilenet": (224, 224),
    "efficientnet": (224, 224),
    "custom": (32, 32),  # default; overridden when a saved model is loaded
}


def get_input_size(model_type: str) -> tuple[int, int]:
    """Return the ``(width, height)`` input size for *model_type*."""
    return _BACKBONE_INPUT_SIZE.get(model_type, (32, 32))


def load_model(model_type: str, model_path: str | None = None):
    """Load and return a Keras model for bullet-hole classification.

    Parameters
    ----------
    model_type:
        One of :data:`SUPPORTED_MODELS`.  Case-insensitive.
    model_path:
        Path to a previously saved Keras model (``SavedModel`` directory or
        ``.keras`` file).  When provided for a built-in key, the saved weights
        are loaded from this path instead of constructing the default head.
        **Required** when *model_type* is ``"custom"``.

    Returns
    -------
    A compiled ``tf.keras.Model`` instance.
    """
    model_type = model_type.lower()
    if model_type not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unknown model type '{model_type}'. "
            f"Choose from: {', '.join(SUPPORTED_MODELS)}"
        )

    if model_type == "custom" and model_path is None:
        raise ValueError(
            "model_type='custom' requires --model-path to be specified."
        )

    if model_path is not None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model path not found: {model_path}")

    import tensorflow as tf  # deferred import – heavy dependency

    # ------------------------------------------------------------------
    # Path-based loading (takes precedence for every model type)
    # ------------------------------------------------------------------
    if model_path is not None:
        logger.info("Loading saved model from: %s", model_path)
        model = tf.keras.models.load_model(str(Path(model_path)))
        logger.info("Model loaded successfully.")
        return model


    # ------------------------------------------------------------------
    # Build a lightweight inference head on top of a Keras application
    # ------------------------------------------------------------------
    logger.info("Building '%s' backbone with classification head …", model_type)
    input_shape = (*get_input_size(model_type), 3)
    inputs = tf.keras.Input(shape=input_shape, name="input")

    if model_type == "resnet50":
        from tensorflow.keras.applications import ResNet50
        from tensorflow.keras.applications.resnet import preprocess_input

        backbone = ResNet50(
            weights="imagenet", include_top=False, input_tensor=inputs
        )
        preprocessor = preprocess_input
    elif model_type == "mobilenet":
        from tensorflow.keras.applications import MobileNetV2
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        backbone = MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_tensor=inputs,
            alpha=0.35,
        )
        preprocessor = preprocess_input
    elif model_type == "efficientnet":
        from tensorflow.keras.applications import EfficientNetB0
        from tensorflow.keras.applications.efficientnet import preprocess_input

        backbone = EfficientNetB0(
            weights="imagenet", include_top=False, input_tensor=inputs
        )
        preprocessor = preprocess_input
    else:
        raise ValueError(f"Unhandled model_type: {model_type}")  # pragma: no cover

    backbone.trainable = False

    x = backbone.output
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="fc1")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="bullet_prob")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"bhc_{model_type}")
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    logger.info(
        "Model '%s' built (%d total params).",
        model_type,
        model.count_params(),
    )
    # Store the preprocessor so the pipeline can retrieve it
    model._bhc_preprocessor = preprocessor  # type: ignore[attr-defined]
    model._bhc_input_size = get_input_size(model_type)  # type: ignore[attr-defined]
    return model
