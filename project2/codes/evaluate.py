"""
evaluate.py
-----------
Comprehensive evaluation of the trained deepfake detection model.

Generates:
  • Accuracy, Precision, Recall, F1-score (classification report)
  • Confusion matrix (normalised heatmap)
  • ROC curve with AUC score
  • Per-class sample grid (correct vs incorrect predictions)
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_score,
    recall_score,
    f1_score,
)


OUTPUT_DIR = 'outputs'


# ─── Main evaluation entry point ─────────────────────────────────────────────

def evaluate_model(
    model,
    val_gen,
    class_names : list,
    model_name  : str = 'deepfake_model',
    output_dir  : str = OUTPUT_DIR,
) -> dict:
    """
    Run full evaluation pipeline on the validation generator.

    Args:
        model       : Trained Keras model.
        val_gen     : Validation generator (shuffle=False).
        class_names : ['fake', 'real'] (alphabetical from generator).
        model_name  : Used for naming output files.
        output_dir  : Where to save plots.

    Returns:
        metrics dict containing accuracy, precision, recall, f1, auc.
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── Collect predictions ───────────────────────────────────────────────────
    print(f"\n[Evaluate] Running inference on {val_gen.samples} validation images …")
    val_gen.reset()   # Rewind to beginning (important when shuffle=False)

    y_proba = model.predict(val_gen, verbose=1)   # Shape: (N, 1)
    y_pred  = (y_proba >= 0.5).astype(int).flatten()
    y_true  = val_gen.classes

    # ── Metrics ───────────────────────────────────────────────────────────────
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print("\n" + "="*55)
    print("  CLASSIFICATION REPORT")
    print("="*55)
    print(report)

    prec = precision_score(y_true, y_pred)
    rec  = recall_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred)
    acc  = np.mean(y_true == y_pred)

    fpr, tpr, _ = roc_curve(y_true, y_proba.flatten())
    roc_auc     = auc(fpr, tpr)

    metrics = {
        'accuracy' : acc,
        'precision': prec,
        'recall'   : rec,
        'f1_score' : f1,
        'auc'      : roc_auc,
    }

    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-score  : {f1:.4f}")
    print(f"  ROC-AUC   : {roc_auc:.4f}")
    print("="*55)

    # ── Plots ─────────────────────────────────────────────────────────────────
    _plot_confusion_matrix(y_true, y_pred, class_names, model_name, output_dir)
    _plot_roc_curve(fpr, tpr, roc_auc, model_name, output_dir)
    _plot_prediction_samples(model, val_gen, class_names, model_name, output_dir)

    # Save metrics text report
    report_path = os.path.join(output_dir, f"{model_name}_metrics.txt")
    with open(report_path, 'w') as f:
        f.write(report)
        f.write(f"\nROC-AUC: {roc_auc:.4f}\n")
    print(f"[Evaluate] Metrics saved → {report_path}")

    return metrics


# ─── Confusion Matrix ─────────────────────────────────────────────────────────

def _plot_confusion_matrix(y_true, y_pred, class_names, model_name, output_dir):
    """Plot a normalised confusion matrix heatmap."""
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)   # Normalise by row

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f'Confusion Matrix — {model_name}', fontsize=13, fontweight='bold')

    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        ['Counts', 'Normalised'],
        ['d', '.2%'],
    ):
        sns.heatmap(
            data,
            annot      = True,
            fmt        = fmt,
            cmap       = 'Blues',
            xticklabels= class_names,
            yticklabels= class_names,
            ax         = ax,
            cbar       = True,
            linewidths = 0.5,
        )
        ax.set_title(title)
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{model_name}_confusion_matrix.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Evaluate] Confusion matrix saved → {save_path}")


# ─── ROC Curve ────────────────────────────────────────────────────────────────

def _plot_roc_curve(fpr, tpr, roc_auc, model_name, output_dir):
    """Plot the Receiver Operating Characteristic curve."""
    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(fpr, tpr, color='steelblue', lw=2,
            label=f'ROC Curve (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1, label='Random Classifier')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'ROC Curve — {model_name}', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)

    # Mark the "elbow" point (closest to top-left corner)
    optimal_idx = np.argmax(tpr - fpr)
    ax.scatter(fpr[optimal_idx], tpr[optimal_idx],
               marker='*', color='crimson', s=200, zorder=5,
               label=f'Optimal threshold')
    ax.legend(loc='lower right', fontsize=10)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{model_name}_roc_curve.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Evaluate] ROC curve saved → {save_path}")


# ─── Sample Predictions Grid ──────────────────────────────────────────────────

def _plot_prediction_samples(model, val_gen, class_names, model_name, output_dir,
                              n_samples: int = 10):
    """
    Show a grid of sample predictions split into correct / incorrect columns.
    Each cell shows image, true label (green/red) and predicted probability.
    """
    val_gen.reset()
    images, labels = next(val_gen)
    probs = model.predict(images, verbose=0).flatten()
    preds = (probs >= 0.5).astype(int)

    correct_idx   = np.where(preds == labels.astype(int))[0][:n_samples // 2]
    incorrect_idx = np.where(preds != labels.astype(int))[0][:n_samples // 2]

    def _plot_row(axes, indices, row_title):
        for k, idx in enumerate(indices):
            if k >= len(axes):
                break
            ax = axes[k]
            ax.imshow(images[idx])
            true_cls = class_names[int(labels[idx])]
            pred_cls = class_names[int(preds[idx])]
            colour   = 'green' if true_cls == pred_cls else 'red'
            ax.set_title(
                f"True: {true_cls}\nPred: {pred_cls} ({probs[idx]:.2f})",
                fontsize=8, color=colour,
            )
            ax.axis('off')
        # Hide unused axes
        for k in range(len(indices), len(axes)):
            axes[k].axis('off')

    n_cols = max(len(correct_idx), len(incorrect_idx))
    if n_cols == 0:
        return

    fig, axes_grid = plt.subplots(2, n_cols, figsize=(n_cols * 2.5, 6))
    fig.suptitle(f'Sample Predictions — {model_name}', fontsize=12, fontweight='bold')

    if n_cols == 1:
        axes_grid = axes_grid.reshape(2, 1)

    _plot_row(axes_grid[0], correct_idx,   'Correct')
    _plot_row(axes_grid[1], incorrect_idx, 'Incorrect')

    axes_grid[0][0].set_ylabel('Correct', fontsize=10, color='green', fontweight='bold')
    axes_grid[1][0].set_ylabel('Incorrect', fontsize=10, color='red', fontweight='bold')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{model_name}_sample_predictions.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Evaluate] Sample predictions saved → {save_path}")


# ─── Compare two models ───────────────────────────────────────────────────────

def compare_models(metrics_eff: dict, metrics_res: dict, output_dir: str = OUTPUT_DIR):
    """
    Bar chart comparing EfficientNet vs ResNet50 on key metrics.
    """
    metric_keys = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
    eff_vals = [metrics_eff[k] for k in metric_keys]
    res_vals = [metrics_res[k] for k in metric_keys]

    x = np.arange(len(metric_keys))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, eff_vals, width, label='EfficientNetB0', color='steelblue', alpha=0.85)
    bars2 = ax.bar(x + width/2, res_vals, width, label='ResNet50',        color='darkorange', alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([k.replace('_', ' ').title() for k in metric_keys])
    ax.set_ylim([0, 1.1])
    ax.set_ylabel('Score')
    ax.set_title('EfficientNetB0 vs ResNet50 — Deepfake Detection', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)

    # Annotate bars
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    save_path = os.path.join(output_dir, 'model_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Evaluate] Model comparison chart saved → {save_path}")
