"""Grad-CAM explainability helpers for Keras CNN models (no OpenCV dependency)."""

from __future__ import annotations

from typing import Any


def find_last_conv_layer(model: Any) -> str:
    """Return the name of the last Conv2D-like layer in a Keras model."""
    for layer in reversed(model.layers):
        if "conv2d" in layer.__class__.__name__.lower():
            return layer.name
    raise ValueError("No Conv2D layer found in model for Grad-CAM.")


def apply_heatmap_colormap(heatmap):
    """Map a normalized [0, 1] 2D heatmap to an RGB uint8 array (jet-like ramp)."""
    import numpy as np

    h = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def overlay_heatmap(image_source: Any, heatmap, alpha: float = 0.42):
    """Overlay a normalized [0, 1] heatmap onto an input image and return a PIL Image."""
    import numpy as np
    from PIL import Image

    if isinstance(image_source, Image.Image):
        base = image_source.convert("RGB")
    else:
        base = Image.open(image_source).convert("RGB")

    color_map = apply_heatmap_colormap(heatmap)
    heat_img = Image.fromarray(color_map).resize(base.size, Image.Resampling.BILINEAR)

    base_arr = np.asarray(base, dtype=np.float32)
    heat_arr = np.asarray(heat_img, dtype=np.float32)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    blended = np.clip((1.0 - alpha) * base_arr + alpha * heat_arr, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def compute_gradcam_heatmap(
    model: Any,
    input_batch: Any,
    class_index: int | None = None,
    layer_name: str | None = None,
):
    """Compute a normalized [0, 1] Grad-CAM heatmap for ``input_batch``."""
    import numpy as np
    import tensorflow as tf

    target_layer = layer_name or find_last_conv_layer(model)
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(target_layer).output, model.outputs[0]],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(input_batch, training=False)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        raise RuntimeError("Could not compute gradients for Grad-CAM.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 0:
        heatmap = heatmap / max_val
    return np.asarray(heatmap, dtype=np.float32)


def generate_gradcam_overlay(
    image_source: Any,
    model: Any,
    input_batch: Any,
    class_index: int | None = None,
    alpha: float = 0.42,
):
    """Compute Grad-CAM and return an RGB PIL overlay image."""
    heatmap = compute_gradcam_heatmap(model, input_batch, class_index=class_index)
    return overlay_heatmap(image_source, heatmap, alpha=alpha)
