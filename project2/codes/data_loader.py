"""
data_loader.py
--------------
Handles all data loading, preprocessing, and augmentation for the
deepfake detection project.

Dataset expected structure:
    dataset/
        real/   <- real face images
        fake/   <- AI-generated / deepfake images
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt


# ─── Constants ────────────────────────────────────────────────────────────────
IMAGE_SIZE   = (224, 224)   # EfficientNetB0 / ResNet50 default input size
BATCH_SIZE   = 32
SEED         = 42


def get_data_generators(dataset_dir: str, val_split: float = 0.2):
    """
    Build train and validation data generators with augmentation.

    Args:
        dataset_dir : Path to the root dataset folder (contains real/ and fake/).
        val_split   : Fraction of data to use for validation (default 20 %).

    Returns:
        train_gen   : Augmented training generator.
        val_gen     : Validation generator (no augmentation, only rescaling).
        class_names : List of class labels ['fake', 'real'] (alphabetical order).
    """

    # ── Training augmentation ──────────────────────────────────────────────────
    # We keep augmentation mild so the model learns real facial features
    # rather than artifacts introduced by heavy transforms.
    train_datagen = ImageDataGenerator(
        validation_split   = val_split,
        horizontal_flip    = True,           # Random L/R mirror
        rotation_range     = 5,              # Keep augmentation mild to retain artifacts
    )

    # ── Validation — only rescale, no augmentation ────────────────────────────
    val_datagen = ImageDataGenerator(validation_split=val_split)

    # ── Build generators ──────────────────────────────────────────────────────
    train_gen = train_datagen.flow_from_directory(
        dataset_dir,
        target_size  = IMAGE_SIZE,
        batch_size   = BATCH_SIZE,
        class_mode   = 'binary',       # 0 = fake, 1 = real  (alphabetical)
        subset       = 'training',
        seed         = SEED,
        shuffle      = True,
    )

    val_gen = val_datagen.flow_from_directory(
        dataset_dir,
        target_size  = IMAGE_SIZE,
        batch_size   = BATCH_SIZE,
        class_mode   = 'binary',
        subset       = 'validation',
        seed         = SEED,
        shuffle      = False,          # Keep order for evaluation
    )

    class_names = list(train_gen.class_indices.keys())
    print(f"\n[DataLoader] Classes found : {train_gen.class_indices}")
    print(f"[DataLoader] Training   samples : {train_gen.samples}")
    print(f"[DataLoader] Validation samples : {val_gen.samples}")

    return train_gen, val_gen, class_names


def get_class_weights(train_gen):
    """
    Compute class weights to handle imbalanced datasets.
    Returns a dict suitable for Keras model.fit(class_weight=...).
    """
    from sklearn.utils.class_weight import compute_class_weight

    labels = train_gen.classes
    unique_classes = np.unique(labels)
    counts = np.bincount(labels)

    # Skip class weights when class balance is already close; this often improves
    # stability versus over-correcting with weighted loss.
    imbalance_ratio = counts.max() / max(1, counts.min())
    if imbalance_ratio < 1.3:
        print(f"[DataLoader] Class balance is near-even (ratio={imbalance_ratio:.2f}); skipping class weights.")
        return None

    weights = compute_class_weight('balanced', classes=unique_classes, y=labels)
    class_weight_dict = dict(zip(unique_classes, weights))
    print(f"[DataLoader] Class weights : {class_weight_dict}")
    return class_weight_dict


def load_single_image(image_path: str) -> np.ndarray:
    """
    Load and preprocess a single image for inference / Grad-CAM.

    Returns:
        img_array : Shape (1, 224, 224, 3), values in [0, 255].
    """
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=IMAGE_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)   # Add batch dimension
    return img_array


def preview_augmentations(dataset_dir: str, n_samples: int = 8, save_path: str = None):
    """
    Display a grid of augmented training samples.
    Useful for sanity-checking the augmentation pipeline.
    """
    train_gen, _, class_names = get_data_generators(dataset_dir)
    images, labels = next(train_gen)

    fig, axes = plt.subplots(2, n_samples // 2, figsize=(16, 6))
    fig.suptitle("Augmented Training Samples", fontsize=14, fontweight='bold')

    for i, ax in enumerate(axes.flat):
        if i >= n_samples:
            break
        ax.imshow(images[i])
        label_str = class_names[int(labels[i])]
        ax.set_title(label_str, fontsize=10,
                     color='green' if label_str == 'real' else 'red')
        ax.axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[DataLoader] Augmentation preview saved → {save_path}")
    plt.show()
    plt.close()
