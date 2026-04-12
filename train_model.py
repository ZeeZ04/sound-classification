"""
Training Script for Sound Classification Model.
Trains a CNN on ESC-50 spectrograms with proper logging, callbacks, and evaluation.

Usage:
    python train_model.py model_v5
    python train_model.py model_v5 --epochs 20 --batch-size 32
    python train_model.py model_v6 --model-type transfer --base vgg16 --epochs 30
    python train_model.py model_v6 --model-type transfer --base efficientnet --augment
"""

import sys
import os
import pickle
import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# TensorFlow imports
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing import image
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, 
    TensorBoard, CSVLogger
)

# Local imports
from model_architecture import get_model, DEFAULT_INPUT_SHAPE
from logger_config import setup_logging, get_logger, log_exceptions


# ============================================================================
# Configuration
# ============================================================================

# Paths
MODEL_FOLDER = Path("./models")
BASE_FOLDER = Path("./ESC-50-master")
ESC_AUDIO_DIR = BASE_FOLDER / "sounds"
ESC_SPECTROGRAM_DIR = BASE_FOLDER / "spectrograms"
LABELS_FILE = Path("./mylabels.txt")
LOGS_DIR = Path("./logs")
TRAINING_LOGS_DIR = LOGS_DIR / "training"

# Training defaults
DEFAULT_EPOCHS = 30
DEFAULT_BATCH_SIZE = 32
DEFAULT_TEST_SPLIT = 0.2
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_TRANSFER_LEARNING_RATE = 1e-4
RANDOM_STATE = 42

# Initialize logging
setup_logging()
logger = get_logger(__name__)


# ============================================================================
# Data Loading
# ============================================================================

def get_spectrogram_path(category: str, base_dir: Path = ESC_SPECTROGRAM_DIR) -> Path:
    """Get the spectrogram directory path for a category."""
    return base_dir / category


@log_exceptions()
def load_spectrograms_for_category(
    category_code: int,
    category_name: str,
    target_size: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    spectrogram_base_dir: Path = ESC_SPECTROGRAM_DIR,
) -> Tuple[List[np.ndarray], List[int]]:
    """
    Load spectrogram images for a single category.

    Args:
        category_code: Numeric label for the category
        category_name: Name of the sound category
        target_size: Target image dimensions (H, W, C)
        spectrogram_base_dir: Base directory containing category subdirectories

    Returns:
        Tuple of (spectrograms list, labels list)
    """
    spectrograms = []
    labels = []

    spectrogram_path = get_spectrogram_path(category_name, base_dir=spectrogram_base_dir)
    
    if not spectrogram_path.exists():
        logger.warning(f"Spectrogram directory not found: {spectrogram_path}")
        return spectrograms, labels
    
    png_files = list(spectrogram_path.glob("*.png"))
    
    if not png_files:
        logger.warning(f"No PNG files found in {spectrogram_path}")
        return spectrograms, labels
    
    logger.info(f"Loading {len(png_files)} spectrograms for '{category_name}' (code: {category_code})")
    
    for file_path in png_files:
        try:
            img = image.load_img(str(file_path), target_size=target_size[:2])
            img_array = image.img_to_array(img)
            spectrograms.append(img_array)
            labels.append(category_code)
        except Exception as e:
            logger.error(f"Failed to load {file_path}: {e}")
            continue
    
    return spectrograms, labels


@log_exceptions()
def load_all_data(
    labels_dict: Dict[int, str],
    spectrogram_base_dir: Path = ESC_SPECTROGRAM_DIR,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load all spectrogram data for all categories.

    Args:
        labels_dict: Dictionary mapping category codes to category names
        spectrogram_base_dir: Base directory containing category subdirectories

    Returns:
        Tuple of (X data array, y labels array)
    """
    all_spectrograms = []
    all_labels = []

    logger.info(f"Loading data for {len(labels_dict)} categories from {spectrogram_base_dir}...")

    for category_code, category_name in labels_dict.items():
        spectrograms, labels = load_spectrograms_for_category(
            category_code, category_name, spectrogram_base_dir=spectrogram_base_dir,
        )
        all_spectrograms.extend(spectrograms)
        all_labels.extend(labels)
    
    logger.info(f"Total samples loaded: {len(all_labels)}")
    
    if not all_spectrograms:
        raise ValueError("No data loaded! Check that spectrograms exist.")
    
    X = np.array(all_spectrograms)
    y = np.array(all_labels)
    
    return X, y


def load_labels() -> Dict[int, str]:
    """Load category labels from pickle file."""
    if not LABELS_FILE.exists():
        raise FileNotFoundError(
            f"Labels file not found: {LABELS_FILE}\n"
            "Run prepare_data.py first to generate labels."
        )
    
    with open(LABELS_FILE, "rb") as f:
        labels = pickle.load(f)
    
    logger.info(f"Loaded {len(labels)} category labels")
    return labels


# ============================================================================
# Training
# ============================================================================

def create_callbacks(
    model_name: str,
    model_folder: Path
) -> List[tf.keras.callbacks.Callback]:
    """
    Create training callbacks for checkpointing, early stopping, etc.
    
    Args:
        model_name: Name for the model (used in filenames)
        model_folder: Directory to save checkpoints
    
    Returns:
        List of Keras callbacks
    """
    callbacks = []
    
    # Ensure directories exist
    model_folder.mkdir(parents=True, exist_ok=True)
    TRAINING_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Model checkpoint - save best model
    checkpoint_path = model_folder / f"{model_name}_best.keras"
    callbacks.append(ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor='val_accuracy',
        mode='max',
        save_best_only=True,
        verbose=1
    ))
    
    # 2. Early stopping - prevent overfitting
    callbacks.append(EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True,
        verbose=1
    ))
    
    # 3. Learning rate reduction on plateau
    callbacks.append(ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    ))
    
    # 4. TensorBoard logging
    tensorboard_dir = TRAINING_LOGS_DIR / "tensorboard" / model_name
    callbacks.append(TensorBoard(
        log_dir=str(tensorboard_dir),
        histogram_freq=1
    ))
    
    # 5. CSV Logger for training history
    csv_path = TRAINING_LOGS_DIR / f"{model_name}_history.csv"
    callbacks.append(CSVLogger(
        str(csv_path),
        separator=',',
        append=False
    ))
    
    return callbacks


@log_exceptions()
def train_model(
    model_name: str,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = None,
    test_split: float = DEFAULT_TEST_SPLIT,
    model_type: str = 'custom',
    base: str = 'vgg16',
    augment: bool = False,
    data_dir: Optional[str] = None,
    use_class_weight: bool = False,
    fine_tune: bool = False,
    warmup_epochs: int = 10,
    fine_tune_layers: int = 20,
    fine_tune_lr: float = 1e-5,
    resume: Optional[str] = None,
    initial_epoch: int = 0,
) -> Tuple[tf.keras.Model, dict]:
    """
    Train the sound classification model.

    Args:
        model_name: Name for saving the model
        epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Initial learning rate (auto-set per model type if None)
        test_split: Fraction of data for validation
        model_type: 'custom' for CNN or 'transfer' for pretrained backbone
        base: Backbone for transfer learning ('vgg16' or 'efficientnet')
        augment: Whether to apply data augmentation
        data_dir: Custom spectrogram directory (default: ESC-50-master/spectrograms)
        use_class_weight: Compute and apply balanced class weights

    Returns:
        Tuple of (trained model, training history)
    """
    # Auto-set learning rate based on model type if not explicitly provided
    if learning_rate is None:
        learning_rate = DEFAULT_TRANSFER_LEARNING_RATE if model_type == 'transfer' else DEFAULT_LEARNING_RATE

    logger.info("=" * 60)
    logger.info(f"Starting training: {model_name}")
    logger.info(f"Model type: {model_type}" + (f" ({base})" if model_type == 'transfer' else ""))
    logger.info(f"Epochs: {epochs}, Batch size: {batch_size}, LR: {learning_rate}")
    if augment:
        logger.info("Data augmentation: ENABLED")
    if use_class_weight:
        logger.info("Class weighting: ENABLED (balanced)")
    logger.info("=" * 60)

    # Resolve spectrogram directory
    spectrogram_base_dir = Path(data_dir) if data_dir else ESC_SPECTROGRAM_DIR

    if model_type == 'transfer' and batch_size > 16:
        logger.warning(f"Batch size {batch_size} may cause OOM with transfer models. Consider 16 or 8.")

    # Load labels and data
    labels_dict = load_labels()
    num_classes = len(labels_dict)

    X, y = load_all_data(labels_dict, spectrogram_base_dir=spectrogram_base_dir)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        stratify=y,
        test_size=test_split,
        random_state=RANDOM_STATE
    )

    logger.info(f"Training samples: {len(X_train)}, Validation samples: {len(X_test)}")

    # Compute balanced class weights if requested
    class_weight_dict = None
    if use_class_weight:
        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(y_train)
        weights = compute_class_weight('balanced', classes=classes, y=y_train)
        class_weight_dict = dict(zip(classes.astype(int), weights))
        logger.info(f"Class weights: min={min(weights):.3f}, max={max(weights):.3f}, "
                     f"mean={np.mean(weights):.3f}")

    # Normalize pixel values
    # Transfer models have preprocessing baked in (expects raw [0, 255])
    # Custom models need manual normalization to [0, 1]
    if model_type == 'custom':
        X_train_norm = X_train / 255.0
        X_test_norm = X_test / 255.0
    else:
        X_train_norm = X_train.astype('float32')
        X_test_norm = X_test.astype('float32')

    # Apply data augmentation to training data
    if augment:
        from data_augmentation import get_augmentation_model
        augmentation = get_augmentation_model()
        logger.info("Applying data augmentation to training data...")
        X_train_norm = augmentation(X_train_norm, training=True).numpy()

    # One-hot encode labels
    y_train_encoded = to_categorical(y_train, num_classes=num_classes)
    y_test_encoded = to_categorical(y_test, num_classes=num_classes)

    # Create or resume model
    if resume:
        from model_architecture_transfer import EfficientNetPreprocessing, VGG16Preprocessing
        logger.info(f"Resuming from saved model: {resume}")
        model = tf.keras.models.load_model(resume, custom_objects={
            'EfficientNetPreprocessing': EfficientNetPreprocessing,
            'VGG16Preprocessing': VGG16Preprocessing,
        })
        logger.info(f"Loaded model, resuming from epoch {initial_epoch}")
    elif model_type == 'transfer':
        from model_architecture_transfer import get_transfer_model
        model = get_transfer_model(
            base=base,
            num_classes=num_classes,
            learning_rate=learning_rate,
        )
    else:
        model = get_model(
            num_classes=num_classes,
            learning_rate=learning_rate,
        )

    logger.info("Model architecture:")
    model.summary(print_fn=logger.info)

    # Two-stage transfer learning with fine-tuning
    if fine_tune and model_type == 'transfer':
        # Stage 1: Frozen backbone warm-up
        logger.info("=" * 60)
        logger.info(f"Stage 1: Warm-up with frozen backbone ({warmup_epochs} epochs)")
        logger.info("=" * 60)

        warmup_callbacks = create_callbacks(f"{model_name}_warmup", MODEL_FOLDER)
        history_warmup = model.fit(
            X_train_norm, y_train_encoded,
            validation_data=(X_test_norm, y_test_encoded),
            batch_size=batch_size,
            epochs=warmup_epochs,
            callbacks=warmup_callbacks,
            class_weight=class_weight_dict,
            verbose=1
        )

        # Stage 2: Unfreeze top backbone layers and fine-tune
        from model_architecture_transfer import prepare_for_fine_tuning
        model = prepare_for_fine_tuning(
            model,
            num_layers_to_unfreeze=fine_tune_layers,
            learning_rate=fine_tune_lr,
        )

        fine_tune_epochs = epochs - warmup_epochs
        logger.info("=" * 60)
        logger.info(f"Stage 2: Fine-tuning top {fine_tune_layers} layers ({fine_tune_epochs} epochs, LR={fine_tune_lr})")
        logger.info("=" * 60)

        fine_tune_callbacks = create_callbacks(model_name, MODEL_FOLDER)
        history_ft = model.fit(
            X_train_norm, y_train_encoded,
            validation_data=(X_test_norm, y_test_encoded),
            batch_size=batch_size,
            epochs=epochs,
            initial_epoch=warmup_epochs,
            callbacks=fine_tune_callbacks,
            class_weight=class_weight_dict,
            verbose=1
        )

        # Combine histories for plotting
        combined_history = {}
        for key in history_warmup.history:
            combined_history[key] = history_warmup.history[key] + history_ft.history[key]
        history_ft.history = combined_history
        history = history_ft

    else:
        # Standard single-stage training
        callbacks = create_callbacks(model_name, MODEL_FOLDER)

        logger.info("Starting training...")
        history = model.fit(
            X_train_norm, y_train_encoded,
            validation_data=(X_test_norm, y_test_encoded),
            batch_size=batch_size,
            epochs=epochs,
            initial_epoch=initial_epoch,
            callbacks=callbacks,
            class_weight=class_weight_dict,
            verbose=1
        )

    # Save final model
    final_model_path = MODEL_FOLDER / f"{model_name}.keras"
    model.save(str(final_model_path))
    logger.info(f"Saved final model to: {final_model_path}")

    # Evaluate and generate reports
    evaluate_model(model, X_test_norm, y_test, labels_dict, model_name)

    # Plot training history
    plot_training_history(history, model_name)

    return model, history.history


# ============================================================================
# Evaluation
# ============================================================================

@log_exceptions()
def evaluate_model(
    model: tf.keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    labels_dict: Dict[int, str],
    model_name: str
) -> Dict:
    """
    Evaluate model and generate classification report.
    
    Args:
        model: Trained Keras model
        X_test: Test features
        y_test: Test labels (not one-hot encoded)
        labels_dict: Category labels dictionary
        model_name: Name for saving reports
    
    Returns:
        Dictionary with evaluation metrics
    """
    logger.info("Evaluating model...")
    
    # Predictions
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Classification report
    class_names = [labels_dict[i] for i in sorted(labels_dict.keys())]
    report = classification_report(
        y_test, y_pred,
        target_names=class_names,
        output_dict=True
    )
    
    # Log summary metrics
    logger.info(f"Test Accuracy: {report['accuracy']:.4f}")
    logger.info(f"Macro F1-Score: {report['macro avg']['f1-score']:.4f}")
    logger.info(f"Weighted F1-Score: {report['weighted avg']['f1-score']:.4f}")
    
    # Save classification report
    report_path = MODEL_FOLDER / f"{model_name}_classification_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved classification report to: {report_path}")
    
    # Print text report
    text_report = classification_report(y_test, y_pred, target_names=class_names)
    logger.info(f"\nClassification Report:\n{text_report}")
    
    # Confusion matrix
    plot_confusion_matrix(y_test, y_pred, class_names, model_name)
    
    return report


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    model_name: str
) -> None:
    """Generate and save confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    
    # For many classes, use a larger figure
    n_classes = len(class_names)
    fig_size = max(10, n_classes * 0.3)
    
    plt.figure(figsize=(fig_size, fig_size))
    
    # Normalize for better visualization with many classes
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(
        cm_normalized,
        annot=n_classes <= 20,  # Only show numbers for small matrices
        fmt='.2f' if n_classes <= 20 else '',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        square=True
    )
    
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    cm_path = MODEL_FOLDER / f"{model_name}_confusion_matrix.png"
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved confusion matrix to: {cm_path}")


def plot_training_history(history: tf.keras.callbacks.History, model_name: str) -> None:
    """Generate and save training history plots."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy plot
    axes[0].plot(history.history['accuracy'], label='Training', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss plot
    axes[1].plot(history.history['loss'], label='Training', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validation', linewidth=2)
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(f'Training History - {model_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    history_path = MODEL_FOLDER / f"{model_name}_training_history.png"
    plt.savefig(history_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved training history plot to: {history_path}")


# ============================================================================
# Main
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train Sound Classification Model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        'model_name',
        type=str,
        help='Name for the model (e.g., model_v5)'
    )
    
    parser.add_argument(
        '--epochs', '-e',
        type=int,
        default=DEFAULT_EPOCHS,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--batch-size', '-b',
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help='Training batch size'
    )
    
    parser.add_argument(
        '--learning-rate', '-lr',
        type=float,
        default=None,
        help=f'Initial learning rate (default: {DEFAULT_LEARNING_RATE} for custom, {DEFAULT_TRANSFER_LEARNING_RATE} for transfer)'
    )
    
    parser.add_argument(
        '--test-split',
        type=float,
        default=DEFAULT_TEST_SPLIT,
        help='Fraction of data for validation'
    )

    parser.add_argument(
        '--model-type',
        type=str,
        choices=['custom', 'transfer'],
        default='custom',
        help='Model type: custom CNN or transfer learning'
    )

    parser.add_argument(
        '--base',
        type=str,
        choices=['vgg16', 'efficientnet'],
        default='vgg16',
        help='Backbone for transfer learning'
    )

    parser.add_argument(
        '--augment',
        action='store_true',
        help='Enable data augmentation during training'
    )

    parser.add_argument(
        '--data-dir',
        type=str,
        default=None,
        help=f'Directory containing category spectrogram subdirectories (default: {ESC_SPECTROGRAM_DIR})'
    )

    parser.add_argument(
        '--class-weight',
        action='store_true',
        help='Compute and apply balanced class weights for imbalanced data'
    )

    parser.add_argument(
        '--fine-tune',
        action='store_true',
        help='Two-stage transfer learning: warm up head, then fine-tune top backbone layers'
    )

    parser.add_argument(
        '--warmup-epochs',
        type=int,
        default=10,
        help='Epochs for frozen backbone warm-up (used with --fine-tune)'
    )

    parser.add_argument(
        '--fine-tune-layers',
        type=int,
        default=20,
        help='Number of backbone layers to unfreeze during fine-tuning'
    )

    parser.add_argument(
        '--fine-tune-lr',
        type=float,
        default=1e-5,
        help='Learning rate for fine-tuning stage'
    )

    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to a saved .keras model to resume training from (skips model creation)'
    )

    parser.add_argument(
        '--initial-epoch',
        type=int,
        default=0,
        help='Epoch to resume from (use with --resume to continue training)'
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    try:
        model, history = train_model(
            model_name=args.model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            test_split=args.test_split,
            model_type=args.model_type,
            base=args.base,
            augment=args.augment,
            data_dir=args.data_dir,
            use_class_weight=args.class_weight,
            fine_tune=args.fine_tune,
            warmup_epochs=args.warmup_epochs,
            fine_tune_layers=args.fine_tune_layers,
            fine_tune_lr=args.fine_tune_lr,
            resume=args.resume,
            initial_epoch=args.initial_epoch,
        )
        
        logger.info("=" * 60)
        logger.info("Training completed successfully!")
        logger.info(f"Best validation accuracy: {max(history['val_accuracy']):.4f}")
        logger.info("=" * 60)
        
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()
