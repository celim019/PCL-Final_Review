"""
model.py
--------
Defines the deepfake-detection CNN models.

Two architectures are provided:
  • EfficientNetB0  (recommended — better accuracy, lighter)
  • ResNet50        (bonus — for comparison)

Strategy:
  1. Load pretrained backbone (ImageNet weights).
  2. Freeze backbone initially — train only the custom head.
  3. After a few epochs, unfreeze top layers for fine-tuning.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, regularizers
from tensorflow.keras.applications import EfficientNetB0, ResNet50


# ─── Hyper-parameters ─────────────────────────────────────────────────────────
LEARNING_RATE  = 1e-4
FINE_TUNE_LR   = 1e-5     # Lower LR used during fine-tuning phase
DROPOUT_RATE   = 0.4
L2_REG         = 1e-4


def _build_head(base_output, name_prefix: str) -> tf.keras.Model:
    """
    Shared classification head appended on top of any backbone.

    Architecture:
        GlobalAveragePooling2D
        → BatchNorm → Dense(256, relu, L2) → Dropout
        → BatchNorm → Dense(64,  relu, L2) → Dropout
        → Dense(1, sigmoid)   ← binary output (fake=0, real=1)
    """
    x = layers.GlobalAveragePooling2D(name=f"{name_prefix}_gap")(base_output)

    x = layers.BatchNormalization(name=f"{name_prefix}_bn1")(x)
    x = layers.Dense(
        256,
        activation='relu',
        kernel_regularizer=regularizers.l2(L2_REG),
        name=f"{name_prefix}_dense1",
    )(x)
    x = layers.Dropout(DROPOUT_RATE, name=f"{name_prefix}_drop1")(x)

    x = layers.BatchNormalization(name=f"{name_prefix}_bn2")(x)
    x = layers.Dense(
        64,
        activation='relu',
        kernel_regularizer=regularizers.l2(L2_REG),
        name=f"{name_prefix}_dense2",
    )(x)
    x = layers.Dropout(DROPOUT_RATE / 2, name=f"{name_prefix}_drop2")(x)

    output = layers.Dense(1, activation='sigmoid', name=f"{name_prefix}_output")(x)
    return output


# ─── EfficientNetB0 ───────────────────────────────────────────────────────────

def build_efficientnet(input_shape=(224, 224, 3), frozen: bool = True) -> tf.keras.Model:
    """
    Build EfficientNetB0-based deepfake detector.

    Args:
        input_shape : (H, W, C) — default 224×224×3.
        frozen      : If True, backbone weights are frozen (Phase 1 training).

    Returns:
        Compiled Keras model.
    """
    # ── Backbone ──────────────────────────────────────────────────────────────
    base = EfficientNetB0(
        weights      = 'imagenet',
        include_top  = False,
        input_shape  = input_shape,
    )
    base.trainable = not frozen   # Freeze backbone for Phase 1

    # ── Full model ────────────────────────────────────────────────────────────
    inputs  = tf.keras.Input(shape=input_shape, name='input_image')
    x       = base(inputs, training=False)   # training=False keeps BN in inference mode when frozen
    outputs = _build_head(x, name_prefix='eff')

    model = models.Model(inputs, outputs, name='EfficientNetB0_Deepfake')

    _compile_model(model, lr=LEARNING_RATE)

    print(f"\n[Model] EfficientNetB0 built  |  frozen={frozen}  |  params={model.count_params():,}")
    return model


def unfreeze_efficientnet(model: tf.keras.Model, fine_tune_from_layer: int = 100) -> tf.keras.Model:
    """
    Unfreeze top layers of the EfficientNetB0 backbone for fine-tuning.

    Args:
        model              : The compiled model returned by build_efficientnet().
        fine_tune_from_layer : Unfreeze all backbone layers AFTER this index.
                               Lower value = more layers unfrozen.
    Returns:
        Re-compiled model ready for fine-tuning.
    """
    backbone = model.get_layer('efficientnetb0')
    backbone.trainable = True

    # Keep early feature-extraction layers frozen — only update deep layers
    for layer in backbone.layers[:fine_tune_from_layer]:
        layer.trainable = False

    trainable_count = sum(1 for l in backbone.layers if l.trainable)
    print(f"[Model] EfficientNet fine-tune: {trainable_count} backbone layers unfrozen")

    _compile_model(model, lr=FINE_TUNE_LR)
    return model


# ─── ResNet50 ─────────────────────────────────────────────────────────────────

def build_resnet(input_shape=(224, 224, 3), frozen: bool = True) -> tf.keras.Model:
    """
    Build ResNet50-based deepfake detector (for comparison with EfficientNet).

    ResNet50 requires inputs pre-processed with tf.keras.applications.resnet.preprocess_input.
    Our data loader provides raw pixels in [0, 255], so we apply preprocess_input
    directly inside the model graph.
    """
    # ── Backbone ──────────────────────────────────────────────────────────────
    base = ResNet50(
        weights     = 'imagenet',
        include_top = False,
        input_shape = input_shape,
    )
    base.trainable = not frozen

    # ── Full model ────────────────────────────────────────────────────────────
    inputs = tf.keras.Input(shape=input_shape, name='input_image')

    # Apply official ResNet preprocessing (RGB->BGR + ImageNet channel centering)
    x = tf.keras.applications.resnet.preprocess_input(inputs)

    x       = base(x, training=False)
    outputs = _build_head(x, name_prefix='res')

    model = models.Model(inputs, outputs, name='ResNet50_Deepfake')

    _compile_model(model, lr=LEARNING_RATE)

    print(f"\n[Model] ResNet50 built  |  frozen={frozen}  |  params={model.count_params():,}")
    return model


def unfreeze_resnet(model: tf.keras.Model, fine_tune_from_layer: int = 80) -> tf.keras.Model:
    """Unfreeze top layers of the ResNet50 backbone for fine-tuning."""
    backbone = model.get_layer('resnet50')
    backbone.trainable = True

    for layer in backbone.layers[:fine_tune_from_layer]:
        layer.trainable = False

    trainable_count = sum(1 for l in backbone.layers if l.trainable)
    print(f"[Model] ResNet fine-tune: {trainable_count} backbone layers unfrozen")

    _compile_model(model, lr=FINE_TUNE_LR)
    return model


# ─── Shared compile helper ────────────────────────────────────────────────────

def _compile_model(model: tf.keras.Model, lr: float):
    """Compile with Adam + binary cross-entropy."""
    model.compile(
        optimizer = optimizers.Adam(learning_rate=lr),
        loss      = 'binary_crossentropy',
        metrics   = [
            'accuracy',
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
        ],
    )


def model_summary(model: tf.keras.Model):
    """Print a concise model summary."""
    model.summary(line_length=90)
    trainable     = sum(tf.size(w).numpy() for w in model.trainable_weights)
    non_trainable = sum(tf.size(w).numpy() for w in model.non_trainable_weights)
    print(f"\nTrainable params     : {trainable:,}")
    print(f"Non-trainable params : {non_trainable:,}")
