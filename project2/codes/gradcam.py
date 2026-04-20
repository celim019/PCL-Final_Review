"""
gradcam.py
----------
Grad-CAM and Grad-CAM++ implementation for explainability.

Grad-CAM highlights the regions in the input image that most influenced
the model's binary (fake/real) prediction.

References:
  • Selvaraju et al. (2017) — "Grad-CAM: Visual Explanations from Deep Networks"
  • Chattopadhay et al. (2018) — "Grad-CAM++: Improved Visual Explanations"
"""

import os
import numpy as np
import cv2
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Optional


# ─── Grad-CAM Core ────────────────────────────────────────────────────────────

def get_gradcam_heatmap(
    model       : tf.keras.Model,
    img_array   : np.ndarray,
    last_conv_layer_name : str,
    pred_index  : Optional[int] = None,
    method      : str = 'gradcam',   # 'gradcam' or 'gradcam++'
) -> np.ndarray:
    """
    Compute a Grad-CAM (or Grad-CAM++) heatmap for a single image.

    Args:
        model                : Trained Keras model.
        img_array            : Shape (1, H, W, 3), values in [0, 1].
        last_conv_layer_name : Name of the last convolutional layer in the backbone.
        pred_index           : Class index to explain (None = argmax of softmax/sigmoid).
        method               : 'gradcam' or 'gradcam++'.

    Returns:
        heatmap : np.ndarray, shape (h, w), values in [0, 1].
    """
    # Build a sub-model that outputs:
    #   1. The feature maps of the last conv layer
    #   2. The final model predictions
    grad_model = tf.keras.models.Model(
        inputs  = model.inputs,
        outputs = [
            model.get_layer(last_conv_layer_name).output,
            model.output,
        ],
    )

    with tf.GradientTape() as tape:
        # Cast and watch input
        img_tensor = tf.cast(img_array, tf.float32)
        conv_outputs, predictions = grad_model(img_tensor, training=False)

        # Binary classification: output shape is (1, 1)
        # We explain the positive class (real) by default
        if pred_index is None:
            pred_index = 0   # Only one output neuron for binary
        loss = predictions[:, pred_index]

    # Gradients of the class score w.r.t. the conv feature maps
    grads = tape.gradient(loss, conv_outputs)   # Shape: (1, h, w, C)

    # ── Standard Grad-CAM ─────────────────────────────────────────────────────
    if method == 'gradcam':
        # Global average pool the gradients over spatial dims → importance weights
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))   # Shape: (C,)

        conv_outputs = conv_outputs[0]   # Shape: (h, w, C)

        # Weight each channel by its importance
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]   # Shape: (h, w, 1)
        heatmap = tf.squeeze(heatmap)

    # ── Grad-CAM++ ────────────────────────────────────────────────────────────
    elif method == 'gradcam++':
        # Second-order derivative approximation of importance weights
        grads_val = grads[0]                   # (h, w, C)
        conv_out  = conv_outputs[0]            # (h, w, C)

        # Alpha weights (equation 19 from the Grad-CAM++ paper)
        grad_sq  = tf.square(grads_val)
        grad_cub = tf.pow(grads_val, 3)

        # Denominator: 2 * grad² + sum(conv_out * grad³) per channel
        denom = (2.0 * grad_sq +
                 tf.reduce_sum(conv_out, axis=(0, 1), keepdims=True) * grad_cub)
        denom = tf.where(denom == 0, tf.ones_like(denom), denom)

        alpha  = grad_sq / denom                         # (h, w, C)
        weights = tf.reduce_sum(
            alpha * tf.nn.relu(grads_val), axis=(0, 1)  # (C,)
        )

        heatmap = tf.reduce_sum(conv_out * weights, axis=-1)   # (h, w)

    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'gradcam' or 'gradcam++'.")

    # ── Normalise to [0, 1] ───────────────────────────────────────────────────
    heatmap = tf.nn.relu(heatmap).numpy()
    heatmap_max = np.max(heatmap)
    if heatmap_max > 0:
        heatmap /= heatmap_max

    return heatmap


# ─── Heatmap overlay ──────────────────────────────────────────────────────────

def overlay_heatmap_on_image(
    heatmap   : np.ndarray,
    img_array : np.ndarray,
    alpha     : float = 0.4,
    colormap  : int   = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Resize heatmap to match the image, apply a colormap, and blend.

    Args:
        heatmap   : Shape (h, w), values in [0, 1].
        img_array : Shape (H, W, 3), values in [0, 1].
        alpha     : Blending factor for the heatmap overlay.
        colormap  : OpenCV colormap constant.

    Returns:
        superimposed_img : np.ndarray, shape (H, W, 3), uint8, values [0, 255].
    """
    H, W = img_array.shape[:2]

    # Accept either [0,1] floats or [0,255] pixel arrays.
    if img_array.max() > 1.0:
        img_vis = (img_array / 255.0).astype(np.float32)
    else:
        img_vis = img_array

    # Resize heatmap to input image size
    heatmap_resized = cv2.resize(heatmap, (W, H))

    # Convert to 0–255 uint8
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    # Apply colour map → BGR
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)

    # Convert original image to BGR uint8
    img_uint8 = np.uint8(255 * img_vis)
    img_bgr   = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)

    # Overlay
    superimposed = cv2.addWeighted(img_bgr, 1 - alpha, heatmap_colored, alpha, 0)

    # Back to RGB
    superimposed_rgb = cv2.cvtColor(superimposed, cv2.COLOR_BGR2RGB)
    return superimposed_rgb


# ─── Auto-detect last conv layer ─────────────────────────────────────────────

def find_last_conv_layer(model: tf.keras.Model) -> str:
    """
    Walk model layers in reverse and return the name of the last
    convolutional layer in the backbone (works for EfficientNet & ResNet).
    """
    # For nested models (backbone inside outer model), search recursively
    for layer in reversed(model.layers):
        # Check if this layer is itself a model (e.g. backbone sub-model)
        if hasattr(layer, 'layers'):
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, (
                    tf.keras.layers.Conv2D,
                    tf.keras.layers.DepthwiseConv2D,
                )):
                    # Build full layer name accessible from grad_model
                    # We need the name within the sub-model
                    return sub_layer.name
        elif isinstance(layer, (
            tf.keras.layers.Conv2D,
            tf.keras.layers.DepthwiseConv2D,
        )):
            return layer.name

    raise ValueError("No convolutional layer found in the model.")


def find_backbone_last_conv(model: tf.keras.Model, backbone_name: str) -> str:
    """
    A more robust helper: get the name of the last conv layer
    in the named backbone sub-model.

    Args:
        model         : Full Keras model.
        backbone_name : e.g. 'efficientnetb0' or 'resnet50'.

    Returns:
        Layer name string (to use with model.get_layer(...)).
    """
    backbone = model.get_layer(backbone_name)

    last_conv_name = None
    for layer in backbone.layers:
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
            last_conv_name = layer.name

    if last_conv_name is None:
        raise ValueError(f"No Conv2D found in backbone '{backbone_name}'.")

    # Grad-CAM needs to access it through the full outer model.
    # Since the backbone is a sub-model, we return a wrapper that extracts
    # from the backbone's output — but the easiest approach is to build
    # a grad_model directly from the backbone. Return the backbone + layer name.
    return backbone_name, last_conv_name


# ─── Grad-CAM for nested models (EfficientNet / ResNet inside outer model) ───

def get_gradcam_nested(
    model         : tf.keras.Model,
    img_array     : np.ndarray,
    backbone_name : str,
    conv_layer    : str,
    method        : str = 'gradcam',
) -> np.ndarray:
    """
    Grad-CAM for models where the backbone is a nested sub-model.
    This handles EfficientNetB0 / ResNet50 embedded inside our outer model.

    Args:
        model         : Full outer model.
        img_array     : (1, 224, 224, 3) preprocessed image.
        backbone_name : Name of backbone layer (e.g. 'efficientnetb0').
        conv_layer    : Name of the target conv layer inside the backbone.
        method        : 'gradcam' or 'gradcam++'.

    Returns:
        heatmap : (h, w) float32 in [0, 1].
    """
    backbone = model.get_layer(backbone_name)

    # Use the backbone output tensor from the OUTER graph. Accessing a nested
    # internal layer tensor directly can disconnect the graph in Functional models.
    target_feature_maps = backbone.get_output_at(0)

    # Build a model: outer input -> target feature maps + final prediction
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[target_feature_maps, model.output],
    )

    with tf.GradientTape() as tape:
        img_tensor = tf.cast(img_array, tf.float32)
        conv_outputs, predictions = grad_model(img_tensor, training=False)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)

    if method == 'gradcam':
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1)

    elif method == 'gradcam++':
        grads_val = grads[0]
        conv_out  = conv_outputs[0]
        grad_sq   = tf.square(grads_val)
        grad_cub  = tf.pow(grads_val, 3)
        denom = (2.0 * grad_sq +
                 tf.reduce_sum(conv_out, axis=(0, 1), keepdims=True) * grad_cub)
        denom  = tf.where(denom == 0, tf.ones_like(denom), denom)
        alpha  = grad_sq / denom
        weights = tf.reduce_sum(alpha * tf.nn.relu(grads_val), axis=(0, 1))
        heatmap = tf.reduce_sum(conv_out * weights, axis=-1)

    heatmap = tf.nn.relu(heatmap).numpy()
    hmax = np.max(heatmap)
    if hmax > 0:
        heatmap /= hmax

    return heatmap


# ─── Visualise Grad-CAM for a batch of images ─────────────────────────────────

def visualise_gradcam_batch(
    model         : tf.keras.Model,
    image_paths   : list,
    class_names   : list,
    backbone_name : str,   # 'efficientnetb0' or 'resnet50'
    conv_layer    : str,   # last conv layer name inside backbone
    output_dir    : str  = 'outputs',
    method        : str  = 'gradcam',
    model_name    : str  = 'model',
    image_size    : tuple = (224, 224),
):
    """
    Generate and save Grad-CAM heatmap visualisations for a list of images.

    For each image, creates a 3-panel figure:
      [Original]  [Heatmap only]  [Overlay]

    Args:
        model         : Trained Keras model.
        image_paths   : List of file paths to images.
        class_names   : ['fake', 'real'].
        backbone_name : Backbone sub-model name.
        conv_layer    : Last conv layer inside backbone.
        output_dir    : Where to save PNG files.
        method        : 'gradcam' or 'gradcam++'.
        model_name    : Used for file naming.
        image_size    : (H, W) for resizing.
    """
    os.makedirs(output_dir, exist_ok=True)
    gradcam_dir = os.path.join(output_dir, f'gradcam_{method}_{model_name}')
    os.makedirs(gradcam_dir, exist_ok=True)

    for i, img_path in enumerate(image_paths):
        # ── Load and preprocess ───────────────────────────────────────────────
        img = tf.keras.preprocessing.image.load_img(img_path, target_size=image_size)
        img_array = tf.keras.preprocessing.image.img_to_array(img)   # [0, 255]
        img_input = np.expand_dims(img_array, axis=0)
        img_vis   = img_array / 255.0

        # ── Predict ───────────────────────────────────────────────────────────
        prob      = model.predict(img_input, verbose=0)[0][0]
        pred_cls  = class_names[int(prob >= 0.5)]
        conf      = prob if prob >= 0.5 else 1 - prob

        # ── Grad-CAM heatmap ──────────────────────────────────────────────────
        heatmap = get_gradcam_nested(
            model, img_input, backbone_name, conv_layer, method=method
        )
        overlay = overlay_heatmap_on_image(heatmap, img_vis, alpha=0.45)

        # ── Plot ──────────────────────────────────────────────────────────────
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        fname = os.path.splitext(os.path.basename(img_path))[0]

        axes[0].imshow(img_vis)
        axes[0].set_title('Original Image', fontsize=11)
        axes[0].axis('off')

        axes[1].imshow(heatmap, cmap='jet')
        axes[1].set_title(f'{method.upper()} Heatmap', fontsize=11)
        axes[1].axis('off')

        axes[2].imshow(overlay)
        title_colour = 'green' if pred_cls == 'real' else 'red'
        axes[2].set_title(
            f'Overlay\nPred: {pred_cls.upper()} ({conf:.1%})',
            fontsize=11,
            color=title_colour,
            fontweight='bold',
        )
        axes[2].axis('off')

        # Colorbar on heatmap
        sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(0, 1))
        sm.set_array([])
        plt.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.04)

        fig.suptitle(
            f"{method.upper()} Explanation — {fname}",
            fontsize=12,
            fontweight='bold',
        )
        plt.tight_layout()

        save_path = os.path.join(gradcam_dir, f"{fname}_{method}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"[GradCAM] {method.upper()} saved → {save_path}  "
              f"| Pred: {pred_cls} ({conf:.2%})")

    print(f"\n[GradCAM] All {len(image_paths)} heatmaps saved in {gradcam_dir}")


# ─── Side-by-side Grad-CAM vs Grad-CAM++ ─────────────────────────────────────

def compare_methods(
    model         : tf.keras.Model,
    img_path      : str,
    class_names   : list,
    backbone_name : str,
    conv_layer    : str,
    output_dir    : str  = 'outputs',
    model_name    : str  = 'model',
    image_size    : tuple = (224, 224),
):
    """
    Generate a 4-panel comparison: Original | Grad-CAM | Grad-CAM++ | GC++ Overlay.
    """
    os.makedirs(output_dir, exist_ok=True)

    img = tf.keras.preprocessing.image.load_img(img_path, target_size=image_size)
    img_array = tf.keras.preprocessing.image.img_to_array(img)   # [0, 255]
    img_input = np.expand_dims(img_array, axis=0)
    img_vis   = img_array / 255.0

    prob     = model.predict(img_input, verbose=0)[0][0]
    pred_cls = class_names[int(prob >= 0.5)]
    conf     = prob if prob >= 0.5 else 1 - prob

    heatmap_gc   = get_gradcam_nested(model, img_input, backbone_name, conv_layer, 'gradcam')
    heatmap_gcpp = get_gradcam_nested(model, img_input, backbone_name, conv_layer, 'gradcam++')

    overlay_gc   = overlay_heatmap_on_image(heatmap_gc,   img_vis)
    overlay_gcpp = overlay_heatmap_on_image(heatmap_gcpp, img_vis)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    panels = [
        (img_vis,        'Original Image', 'gray'),
        (overlay_gc,     'Grad-CAM Overlay', 'steelblue'),
        (heatmap_gcpp,   'Grad-CAM++ Raw',  'purple'),
        (overlay_gcpp,   'Grad-CAM++ Overlay', 'purple'),
    ]

    for ax, (img_data, title, colour) in zip(axes, panels):
        if img_data.ndim == 2:
            ax.imshow(img_data, cmap='jet')
        else:
            ax.imshow(img_data)
        ax.set_title(title, fontsize=10, color=colour, fontweight='bold')
        ax.axis('off')

    fig.suptitle(
        f"Grad-CAM vs Grad-CAM++  |  Pred: {pred_cls.upper()} ({conf:.1%})",
        fontsize=12, fontweight='bold',
    )
    plt.tight_layout()

    fname     = os.path.splitext(os.path.basename(img_path))[0]
    save_path = os.path.join(output_dir, f"{model_name}_{fname}_gradcam_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[GradCAM] Comparison saved → {save_path}")
