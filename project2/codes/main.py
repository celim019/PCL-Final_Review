"""
main.py
-------
Orchestrates the entire deepfake detection pipeline:

  1. Load & augment data
  2. Build model(s)
  3. Two-phase training (feature extraction → fine-tuning)
  4. Evaluate (accuracy, precision, recall, F1, AUC, confusion matrix, ROC)
  5. Grad-CAM / Grad-CAM++ explainability heatmaps
  6. (Optional) Compare EfficientNetB0 vs ResNet50

Usage:
    python main.py --dataset dataset/ --model efficientnet
    python main.py --dataset dataset/ --model both         # compare both architectures
    python main.py --dataset dataset/ --model efficientnet --gradcam_only outputs/efficientnetb0_deepfake_final.h5
"""

import argparse
import os
import glob
import random

import tensorflow as tf

from data_loader import get_data_generators, get_class_weights
from model import (
    build_efficientnet, unfreeze_efficientnet,
    build_resnet,       unfreeze_resnet,
    model_summary,
)
from train import train_model
from evaluate import evaluate_model, compare_models
from gradcam import (
    find_backbone_last_conv,
    visualise_gradcam_batch,
    compare_methods,
)

# ─── Default configuration ────────────────────────────────────────────────────
DATASET_DIR   = 'dataset'
OUTPUT_DIR    = 'outputs'
PHASE1_EPOCHS = 15
PHASE2_EPOCHS = 10
N_GRADCAM     = 6     # Number of images to explain with Grad-CAM


# ─── Helpers ──────────────────────────────────────────────────────────────────

def pick_sample_images(dataset_dir: str, n: int = 6) -> list:
    """
    Randomly pick n/2 real and n/2 fake images from the dataset.
    Returns a flat list of image paths.
    """
    real_dir = os.path.join(dataset_dir, 'real')
    fake_dir = os.path.join(dataset_dir, 'fake')

    extensions = ('*.jpg', '*.jpeg', '*.png', '*.webp')

    def gather(folder):
        paths = []
        for ext in extensions:
            paths.extend(glob.glob(os.path.join(folder, ext)))
        return paths

    real_imgs = random.sample(gather(real_dir), min(n // 2, len(gather(real_dir))))
    fake_imgs = random.sample(gather(fake_dir), min(n // 2, len(gather(fake_dir))))
    return real_imgs + fake_imgs


def run_pipeline(
    dataset_dir  : str,
    model_choice : str,          # 'efficientnet', 'resnet', or 'both'
    output_dir   : str  = OUTPUT_DIR,
    phase1_epochs: int  = PHASE1_EPOCHS,
    phase2_epochs: int  = PHASE2_EPOCHS,
    gradcam_only : str  = None,  # Path to a saved .h5 — skip training, run Grad-CAM only
    steps_per_epoch: int = None,
    validation_steps: int = None,
):
    os.makedirs(output_dir, exist_ok=True)

    # ── 1. Data ───────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 1: DATA LOADING & AUGMENTATION")
    print("="*60)

    train_gen, val_gen, class_names = get_data_generators(dataset_dir)
    class_weights = get_class_weights(train_gen)

    # ── Grad-CAM only mode (skip training) ────────────────────────────────────
    if gradcam_only:
        print(f"\n[Main] Grad-CAM only mode — loading model from {gradcam_only}")
        model = tf.keras.models.load_model(gradcam_only)

        backbone_name = 'efficientnetb0' if 'efficient' in gradcam_only.lower() else 'resnet50'
        _, conv_layer = find_backbone_last_conv(model, backbone_name)

        sample_imgs = pick_sample_images(dataset_dir, N_GRADCAM)
        visualise_gradcam_batch(
            model, sample_imgs, class_names,
            backbone_name, conv_layer,
            output_dir=output_dir, method='gradcam',
            model_name=backbone_name,
        )
        visualise_gradcam_batch(
            model, sample_imgs, class_names,
            backbone_name, conv_layer,
            output_dir=output_dir, method='gradcam++',
            model_name=backbone_name,
        )
        if sample_imgs:
            compare_methods(
                model, sample_imgs[0], class_names,
                backbone_name, conv_layer,
                output_dir=output_dir, model_name=backbone_name,
            )
        return

    results = {}

    # ── 2/3/4. Train + Evaluate each chosen model ─────────────────────────────
    model_choices = (['efficientnet', 'resnet'] if model_choice == 'both'
                     else [model_choice])

    for arch in model_choices:
        print("\n" + "#"*60)
        print(f"  ARCHITECTURE: {arch.upper()}")
        print("#"*60)

        # ── Build ────────────────────────────────────────────────────────────
        print("\n[Main] STEP 2: MODEL BUILDING")
        if arch == 'efficientnet':
            model        = build_efficientnet(frozen=True)
            unfreeze_fn  = unfreeze_efficientnet
            model_name   = 'efficientnetb0_deepfake'
            backbone_name= 'efficientnetb0'
        else:
            model        = build_resnet(frozen=True)
            unfreeze_fn  = unfreeze_resnet
            model_name   = 'resnet50_deepfake'
            backbone_name= 'resnet50'

        model_summary(model)

        # ── Train ────────────────────────────────────────────────────────────
        print("\n[Main] STEP 3: TRAINING")
        history_p1, history_p2 = train_model(
            model,
            train_gen, val_gen,
            model_name    = model_name,
            phase1_epochs = phase1_epochs,
            phase2_epochs = phase2_epochs,
            class_weights = class_weights,
            output_dir    = output_dir,
            unfreeze_fn   = unfreeze_fn,
            steps_per_epoch = steps_per_epoch,
            validation_steps = validation_steps,
        )

        # ── Evaluate ─────────────────────────────────────────────────────────
        print("\n[Main] STEP 4: EVALUATION")
        metrics = evaluate_model(
            model, val_gen, class_names,
            model_name = model_name,
            output_dir = output_dir,
        )
        results[arch] = metrics

        # ── Grad-CAM ─────────────────────────────────────────────────────────
        print("\n[Main] STEP 5: GRAD-CAM EXPLAINABILITY")
        _, conv_layer = find_backbone_last_conv(model, backbone_name)
        sample_imgs   = pick_sample_images(dataset_dir, N_GRADCAM)

        if sample_imgs:
            # Standard Grad-CAM
            visualise_gradcam_batch(
                model, sample_imgs, class_names,
                backbone_name, conv_layer,
                output_dir = output_dir,
                method     = 'gradcam',
                model_name = model_name,
            )

            # Grad-CAM++
            visualise_gradcam_batch(
                model, sample_imgs, class_names,
                backbone_name, conv_layer,
                output_dir = output_dir,
                method     = 'gradcam++',
                model_name = model_name,
            )

            # Side-by-side comparison on first image
            compare_methods(
                model, sample_imgs[0], class_names,
                backbone_name, conv_layer,
                output_dir = output_dir,
                model_name = model_name,
            )
        else:
            print("[Main] WARNING: No sample images found for Grad-CAM visualisation.")

    # ── BONUS: Compare architectures ──────────────────────────────────────────
    if model_choice == 'both' and len(results) == 2:
        print("\n[Main] BONUS: Comparing EfficientNetB0 vs ResNet50 …")
        compare_models(results['efficientnet'], results['resnet'], output_dir)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  PIPELINE COMPLETE")
    print("="*60)
    for arch, m in results.items():
        print(f"  {arch.upper():15s}  "
              f"Acc={m['accuracy']:.4f}  "
              f"F1={m['f1_score']:.4f}  "
              f"AUC={m['auc']:.4f}")
    print(f"\n  All outputs saved in → {os.path.abspath(output_dir)}/")


# ─── CLI entry point ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='Deepfake Detection — Training & Explainability')
    p.add_argument('--dataset',      default=DATASET_DIR,
                   help='Path to dataset root (must contain real/ and fake/ sub-folders)')
    p.add_argument('--model',        default='efficientnet',
                   choices=['efficientnet', 'resnet', 'both'],
                   help='Which architecture to use')
    p.add_argument('--output_dir',   default=OUTPUT_DIR,
                   help='Directory to save all outputs')
    p.add_argument('--phase1_epochs',type=int, default=PHASE1_EPOCHS,
                   help='Epochs for frozen-backbone training (Phase 1)')
    p.add_argument('--phase2_epochs',type=int, default=PHASE2_EPOCHS,
                   help='Epochs for fine-tuning (Phase 2). Set 0 to skip.')
    p.add_argument('--gradcam_only', default=None,
                   help='Path to a saved .h5 model to skip training and only run Grad-CAM')
    p.add_argument('--steps_per_epoch', type=int, default=None,
                   help='Max training iterations per epoch (e.g., 22 or 23).')
    p.add_argument('--validation_steps', type=int, default=None,
                   help='Max validation iterations per epoch. Default uses full validation set.')
    p.add_argument('--seed',         type=int, default=42)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    # Reproducibility
    import random as _random
    import numpy as _np
    _random.seed(args.seed)
    _np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    # Optional: limit GPU memory growth
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[Main] GPU(s) detected: {[g.name for g in gpus]}")
    else:
        print("[Main] No GPU detected — running on CPU (training will be slower).")

    run_pipeline(
        dataset_dir   = args.dataset,
        model_choice  = args.model,
        output_dir    = args.output_dir,
        phase1_epochs = args.phase1_epochs,
        phase2_epochs = args.phase2_epochs,
        gradcam_only  = args.gradcam_only,
        steps_per_epoch = args.steps_per_epoch,
        validation_steps = args.validation_steps,
    )
